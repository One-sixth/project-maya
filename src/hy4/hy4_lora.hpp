// src/hy4/hy4_lora.hpp - Hy4-flash LoRA GGUF adapter loader and CPU oracle (no CUDA/ggml dependency).
//
// Format: GGUF v3 adapter with `general.architecture=hy_v4_flash`, `general.type=adapter`,
// `adapter.type=lora`, and rank 1..64 F32 pairs named `blk.<layer>.<writer>.weight.lora_{a,b}`
// where writer is one of `attn_output`, `ffn_routed_up`, `ffn_down_shexp`.  GGUF dims put ne[0]
// first: lora_a is [K, R] (input side), lora_b is [R, E] (output side); R is read from shape and
// must be uniform across pairs.  r>1 adapters must declare `adapter.lora.rank` and
// `adapter.lora.target`; rank-1 adapters without them stay fully compatible with legacy files.
//
// `adapter.lora.alpha=0.0` is llama.cpp's sentinel for "skip alpha/rank scaling": the effective
// strength is `adapter_scale` (default 1.0), NOT zero.  Non-zero alpha multiplies by alpha/rank.
// The forward delta is an ADD on the writer's output: y += scale * (x @ a) @ b, which is not
// equivalent to the project-out performed by hy4_cvec.hpp.
#pragma once

#ifndef XXH_INLINE_ALL
#define XXH_INLINE_ALL
#endif
#include <xxhash.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../../include/maya/artifact/gguf_reader.hpp"

namespace hy4 {

using maya::GgufFile;
using maya::MetaType;
using maya::MetaValue;

enum class LoraWriter : int { AttnOutput = 0, FfnRoutedUp = 1, FfnDownShexp = 2 };

struct LoraEntry {
    int layer = -1;
    LoraWriter writer = LoraWriter::AttnOutput;
    uint64_t K = 0, E = 0, R = 1;
    // Pointers into LoraFile::file_'s read-only mmap; valid only while that LoraFile lives.
    const float* a = nullptr;              // [K, R]
    const float* b = nullptr;              // [R, E]
};

// Plain CPU reference for the CUDA kernel `k::lora_add`: y[T,E] += scale * (x[T,K] . a[K]) * b[E].
// `scale == 0` leaves y bit-for-bit unchanged; no scratch, no allocation.
inline void lora_add_cpu(float* y, const float* x, const float* a, const float* b,
                         int T, uint64_t K, uint64_t E, float scale) {
    if (!std::isfinite(scale) || scale == 0.0f || T <= 0 || K == 0 || E == 0 ||
        y == nullptr || x == nullptr || a == nullptr || b == nullptr) return;
    for (int t = 0; t < T; ++t) {
        const float* xt = x + (size_t) t * K;
        float* yt = y + (size_t) t * E;
        float dot = 0.0f;
        for (uint64_t k = 0; k < K; ++k) dot += xt[k] * a[k];
        const float s = scale * dot;
        for (uint64_t d = 0; d < E; ++d) yt[d] += s * b[d];
    }
}

// CPU reference for rank R (2..64): y[T,E] += scale * (x[T,K] @ a[K,R]) @ b[R,E].
// Uses the GPU's 4-way strided K reduction then fixed 4-way tree sum, and the same rank accumulation order.
inline void lora_add_r_cpu(float* y, const float* x, const float* a, const float* b,
                           int T, uint64_t K, uint64_t E, int R, float scale) {
    if (!std::isfinite(scale) || scale == 0.0f || T <= 0 || K == 0 || E == 0 || R <= 0 ||
        y == nullptr || x == nullptr || a == nullptr || b == nullptr) return;
    std::vector<float> h((size_t) T * R, 0.0f);
    for (int t = 0; t < T; ++t) {
        const float* xt = x + (size_t) t * K;
        for (int j = 0; j < R; ++j) {
            const float* ac = a + j;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint64_t k = 0; k < K; ++k) acc[k & 3] += xt[k] * ac[k * (size_t) R];
            h[(size_t) t * R + j] = scale * ((acc[0] + acc[1]) + (acc[2] + acc[3]));
        }
        float* yt = y + (size_t) t * E;
        for (uint64_t e = 0; e < E; ++e) {
            float s = 0.0f;
            for (int j = 0; j < R; ++j) s += h[(size_t) t * R + j] * b[(size_t) j * E + e];
            yt[e] += s;
        }
    }
}

struct LoraFile {
    bool loaded = false;
    float scale = 1.0f;
    double alpha = 0.0;
    int rank = 1;
    std::string digest;                    // 32 hex (XXH3-128 over the adapter payload)
    std::string tag;                       // " lora=1:<digest>:scale=...:mode=lora_add:pairs=..."
    std::string notes;
    std::vector<LoraEntry> entries;

    void clear() {
        loaded = false; scale = 1.0f; alpha = 0.0; rank = 1;
        digest.clear(); tag.clear(); notes.clear(); entries.clear(); file_.reset();
    }

    const LoraEntry* find(int layer, LoraWriter writer) const {
        if (!loaded) return nullptr;
        for (const auto& e : entries)
            if (e.layer == layer && e.writer == writer) return &e;
        return nullptr;
    }

    size_t payload_bytes() const {
        size_t n = 0;
        for (const auto& e : entries) n += (size_t) (e.K + e.E) * (size_t) e.R * sizeof(float);
        return n;
    }

    // `want_scale` is the --lora-scale value (1.0 by default); 0 disables the effect.
    // `want_E` is the model's n_embd (3072 for Hy4-flash); mismatched lora_b output dims are rejected.
    // `strict_geometry` enforces Hy4-flash's per-writer lora_a input dims and layer ranges (on for the real model).
    // `want_layers` is the model's n_layer (42 for Hy4.1-flash); legacy callers default to 42.
    bool load(const std::string& path, float want_scale, std::string& err,
              uint64_t want_E = 3072, bool strict_geometry = true, int want_layers = 42) {
        clear();
        if (!std::isfinite(want_scale) || want_scale < 0.0f) {
            err = "lora: scale must be finite and >= 0";
            return false;
        }
        try {
            file_ = std::make_shared<GgufFile>(path);
        } catch (const std::exception& e) {
            err = std::string("lora: ") + e.what();
            return false;
        }
        const GgufFile& f = *file_;
        if (f.version() != 3) {
            err = "lora: unsupported GGUF version " + std::to_string(f.version()) + " (expected 3)";
            return false;
        }
        const MetaValue* arch = f.get("general.architecture");
        const MetaValue* kind = f.get("general.type");
        const MetaValue* atype = f.get("adapter.type");
        if (!arch || arch->type != MetaType::STRING || arch->s != "hy_v4_flash" ||
            !kind || kind->type != MetaType::STRING || kind->s != "adapter" ||
            !atype || atype->type != MetaType::STRING || atype->s != "lora") {
            err = "lora: expected GGUF adapter (general.architecture=hy_v4_flash, general.type=adapter, adapter.type=lora)";
            return false;
        }
        const MetaValue* am = f.get("adapter.lora.alpha");
        if (!am) { err = "lora: missing adapter.lora.alpha"; return false; }
        switch (am->type) {
        case MetaType::F32: case MetaType::F64: alpha = am->f; break;
        case MetaType::U8: case MetaType::U16: case MetaType::U32: case MetaType::U64:
        case MetaType::BOOL: alpha = (double) am->u; break;
        case MetaType::I8:  alpha = (double) (int8_t) am->u; break;
        case MetaType::I16: alpha = (double) (int16_t) am->u; break;
        case MetaType::I32: alpha = (double) (int32_t) am->u; break;
        case MetaType::I64: alpha = (double) (int64_t) am->u; break;
        default: err = "lora: adapter.lora.alpha is not numeric"; return false;
        }
        if (!std::isfinite(alpha) || alpha < 0.0) {
            err = "lora: adapter.lora.alpha must be finite and >= 0"; return false;
        }
        // Optional rank >= 2 metadata (required for r>1 adapters; legacy rank-1 files need neither).
        int want_rank = 0;
        if (const MetaValue* rm = f.get("adapter.lora.rank")) {
            if (!rm->is_num() || !std::isfinite(rm->num())) {
                err = "lora: adapter.lora.rank is not numeric"; return false;
            }
            double rd = rm->num();
            if (rd < 1.0 || rd > 64.0 || rd != (double)(int64_t) rd) {
                err = "lora: adapter.lora.rank must be an integer in 1..64"; return false;
            }
            want_rank = (int) rd;
        }
        unsigned want_writers = 0;
        if (const MetaValue* tm = f.get("adapter.lora.target")) {
            std::vector<std::string> tnames;
            if (tm->type == MetaType::STRING) {
                std::string cur;
                for (char c : tm->s) {
                    if (c == ',' || c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                        if (!cur.empty()) { tnames.push_back(cur); cur.clear(); }
                    } else cur.push_back(c);
                }
                if (!cur.empty()) tnames.push_back(cur);
            } else if (tm->type == MetaType::ARRAY && tm->elem == MetaType::STRING) {
                for (const auto& it : tm->items) tnames.push_back(it.s);
            } else {
                err = "lora: adapter.lora.target must be a string or string array"; return false;
            }
            for (const auto& t : tnames) {
                unsigned bit = 0;
                if (t == "attn_output" || t == "self_attn.o_proj" || t == "o_proj") bit = 1u;
                else if (t == "ffn_routed_up" || t == "mlp.routed_expert_up_proj" || t == "routed_expert_up_proj") bit = 2u;
                else if (t == "ffn_down_shexp" || t == "mlp.shared_experts.down_proj") bit = 4u;
                else { err = "lora: unknown adapter.lora.target " + t; return false; }
                want_writers |= bit;
            }
            if (want_writers == 0) { err = "lora: empty adapter.lora.target"; return false; }
        }

        // Parse every tensor name: blk.<il>.<writer>.weight.lora_{a,b}.
        struct RawPair {
            int layer = -1;
            LoraWriter writer = LoraWriter::AttnOutput;
            uint64_t K = 0, E = 0;
            uint64_t a_R = 0, b_R = 0, R = 0;
            const float* a = nullptr;
            const float* b = nullptr;
            bool has_a = false, has_b = false;
        };
        std::map<std::pair<int, int>, RawPair> by_key;
        std::vector<const float*> payloads;
        std::vector<size_t> payload_elems;
        bool rank_is_set = false;
        const uint64_t data_bytes = f.file_size() - f.data_start();
        for (const auto& t : f.tensors()) {
            const std::string& n = t.name;
            const size_t dot1 = n.find('.');
            if (dot1 == std::string::npos || n.compare(0, dot1, "blk") != 0) {
                err = "lora: unexpected tensor name " + n; return false;
            }
            const size_t dot2 = n.find('.', dot1 + 1);
            if (dot2 == std::string::npos) { err = "lora: bad tensor name " + n; return false; }
            int layer = -1;
            try { layer = std::stoi(n.substr(dot1 + 1, dot2 - dot1 - 1)); }
            catch (...) { err = "lora: bad layer in " + n; return false; }
            if (layer < 0 || layer > 127) { err = "lora: layer out of range in " + n; return false; }
            const size_t wpos = dot2 + 1;
            const size_t dot3 = n.find('.', wpos);
            if (dot3 == std::string::npos) { err = "lora: bad tensor name " + n; return false; }
            const std::string wname = n.substr(wpos, dot3 - wpos);
            LoraWriter writer;
            if (wname == "attn_output") writer = LoraWriter::AttnOutput;
            else if (wname == "ffn_routed_up") writer = LoraWriter::FfnRoutedUp;
            else if (wname == "ffn_down_shexp") writer = LoraWriter::FfnDownShexp;
            else { err = "lora: unsupported writer " + wname + " in " + n; return false; }
            const std::string suffix = ".weight.lora_";
            if (n.compare(dot3, suffix.size(), suffix) != 0) {
                err = "lora: bad suffix in " + n; return false;
            }
            const std::string side = n.substr(dot3 + suffix.size());
            const bool is_a = side == "a", is_b = side == "b";
            if (!is_a && !is_b) { err = "lora: bad side in " + n; return false; }
            if (t.type != 0) { err = "lora: expected F32 tensor " + n; return false; }
            const uint64_t elems = t.elements();
            if (t.offset > data_bytes || elems > (data_bytes - t.offset) / sizeof(float)) {
                err = "lora: tensor data out of bounds in " + n; return false;
            }
            const float* ptr = reinterpret_cast<const float*>(f.tensor_data(t));
            for (uint64_t i = 0; i < elems; ++i) {
                if (!std::isfinite(ptr[i])) { err = "lora: non-finite value in " + n; return false; }
            }
            payloads.push_back(ptr);
            payload_elems.push_back((size_t) elems);
            auto& p = by_key[{(int) writer, layer}];
            p.layer = layer; p.writer = writer;
            if (is_a) {
                if (p.has_a) { err = "lora: duplicate lora_a for " + n; return false; }
                if (t.shape.size() < 2 || t.shape[0] == 0 || t.shape[1] == 0 ||
                    elems != t.shape[0] * t.shape[1]) {
                    err = "lora: bad lora_a shape in " + n; return false;
                }
                for (size_t i = 2; i < t.shape.size(); ++i)
                    if (t.shape[i] != 1) { err = "lora: lora_a trailing dims > 1 in " + n; return false; }
                p.K = t.shape[0]; p.a_R = t.shape[1]; p.a = ptr; p.has_a = true;
            } else {
                if (p.has_b) { err = "lora: duplicate lora_b for " + n; return false; }
                if (t.shape.size() < 2 || t.shape[0] == 0 || t.shape[1] == 0 ||
                    elems != t.shape[0] * t.shape[1]) {
                    err = "lora: bad lora_b shape in " + n; return false;
                }
                for (size_t i = 2; i < t.shape.size(); ++i)
                    if (t.shape[i] != 1) { err = "lora: lora_b trailing dims > 1 in " + n; return false; }
                p.b_R = t.shape[0]; p.E = t.shape[1]; p.b = ptr; p.has_b = true;
            }
        }
        if (by_key.empty()) { err = "lora: adapter has no lora_a/lora_b pairs"; return false; }
        unsigned seen_writers = 0;
        for (auto& kv : by_key) {
            auto& p = kv.second;
            if (!p.has_a || !p.has_b) {
                err = "lora: unpaired lora_a/lora_b at layer " + std::to_string(p.layer); return false;
            }
            if (p.a_R != p.b_R) {
                err = "lora: lora_a/lora_b rank mismatch at layer " + std::to_string(p.layer); return false;
            }
            p.R = p.a_R;
            if (p.R < 1 || p.R > 64) {
                err = "lora: rank must be 1..64 at layer " + std::to_string(p.layer); return false;
            }
            if (!rank_is_set) { rank = (int) p.R; rank_is_set = true; }
            else if (rank != (int) p.R) { err = "lora: non-uniform rank across pairs"; return false; }
            if (want_rank != 0 && rank != want_rank) {
                err = "lora: adapter.lora.rank " + std::to_string(want_rank) + " != shape rank " +
                      std::to_string(rank);
                return false;
            }
            if (rank > 1 && want_rank == 0) {
                err = "lora: r>1 adapter must declare adapter.lora.rank"; return false;
            }
            if (p.E != want_E) {
                err = "lora: lora_b output dim " + std::to_string(p.E) + " != " + std::to_string(want_E);
                return false;
            }
            if (strict_geometry) {
                const int last = want_layers - 1;
                bool ok = false;
                if (p.writer == LoraWriter::AttnOutput)
                    ok = (p.layer >= 0 && p.layer <= last) && (p.K == 8192 || p.K == 16384);
                else
                    ok = (p.layer >= 1 && p.layer <= last) && p.K == 1536;
                if (!ok) {
                    err = "lora: unexpected geometry at layer " + std::to_string(p.layer) +
                          " writer " + std::to_string((int) p.writer) + " K=" + std::to_string(p.K);
                    return false;
                }
            }
            seen_writers |= 1u << (int) p.writer;
            entries.push_back({p.layer, p.writer, p.K, p.E, p.R, p.a, p.b});
        }
        if (rank > 1 && want_writers == 0) {
            err = "lora: r>1 adapter must declare adapter.lora.target"; return false;
        }
        if (want_writers != 0 && want_writers != seen_writers) {
            err = "lora: adapter.lora.target does not match tensor writers"; return false;
        }
        scale = (alpha != 0.0) ? (float) ((double) want_scale * alpha / (double) rank) : want_scale;
        if (!std::isfinite(scale)) { err = "lora: effective scale overflows float"; return false; }
        XXH128_hash_t h = XXH3_128bits_withSeed(nullptr, 0, 0x9e3779b97f4a7c15ULL);
        if (rank > 1) h = XXH3_128bits_withSeed(&rank, sizeof rank, 0x9e3779b97f4a7c15ULL);
        for (size_t i = 0; i < payloads.size(); ++i)
            h = XXH3_128bits_withSeed(payloads[i], payload_elems[i] * sizeof(float), h.low64 ^ h.high64);
        if (rank > 1) {
            for (const auto& e : entries) {
                uint64_t quad[4] = {(uint64_t) e.layer, (uint64_t) e.writer, e.K, e.E};
                h = XXH3_128bits_withSeed(quad, sizeof quad, h.low64 ^ h.high64);
            }
        }
        char hex[33];
        std::snprintf(hex, sizeof hex, "%016llx%016llx",
                      (unsigned long long) h.low64, (unsigned long long) h.high64);
        digest = hex;
        char sc[32];
        std::snprintf(sc, sizeof sc, "%.9g", (double) scale);
        tag = (rank == 1)
            ? (std::string(" lora=1:") + digest + ":scale=" + sc +
               ":mode=lora_add:pairs=" + std::to_string(entries.size()))
            : (std::string(" lora=1:") + digest + ":scale=" + sc +
               ":mode=lora_add_r:r=" + std::to_string(rank) + ":pairs=" + std::to_string(entries.size()));
        if (alpha == 0.0) notes = "alpha=0 is llama.cpp's sentinel: strength uses --lora-scale (default 1.0)";
        loaded = true;
        return true;
    }

    // Apply one writer's LoRA add on CPU; returns false when that (layer, writer) has no adapter.
    bool apply_cpu(float* y, const float* x, int T, int layer, LoraWriter writer) const {
        const LoraEntry* e = find(layer, writer);
        if (!e) return false;
        if (e->R == 1) lora_add_cpu(y, x, e->a, e->b, T, e->K, e->E, scale);
        else lora_add_r_cpu(y, x, e->a, e->b, T, e->K, e->E, (int) e->R, scale);
        return true;
    }

private:
    std::shared_ptr<GgufFile> file_;        // owns the mmap backing a/b pointers
};

// Packed device-table layout: one flat F32 buffer holding every entry's a[K] then b[E],
// copied to each GPU so lora_add needs only (layer, writer) -> (off_a, off_b) lookup.
struct LoraSlot {
    int layer = -1;
    LoraWriter writer = LoraWriter::AttnOutput;
    uint64_t K = 0, E = 0;
    int R = 1;
    size_t off_a = 0, off_b = 0;
};
inline std::vector<LoraSlot> lora_layout(const LoraFile& f, std::vector<float>& host) {
    host.clear();
    std::vector<LoraSlot> slots;
    if (!f.loaded) return slots;
    for (const auto& e : f.entries) {
        LoraSlot s;
        s.layer = e.layer; s.writer = e.writer; s.K = e.K; s.E = e.E; s.R = (int) e.R;
        s.off_a = host.size();
        host.insert(host.end(), e.a, e.a + (size_t) e.K * (size_t) e.R);
        s.off_b = host.size();
        host.insert(host.end(), e.b, e.b + (size_t) e.R * (size_t) e.E);
        slots.push_back(s);
    }
    return slots;
}

// Cache-identity suffix contract (v1.2.43, fixed order):
//   base + optional(" ablate=...") + optional(" cvec=...") + optional(" lora=...") + optional(" swatail=none")
// `ablate` is the mainline GGUF refusal ablation; `cvec` is reserved for the independent Hy4 multi-point
// control vector (M2); `lora` is this adapter's LoRA-add tag.  All three are orthogonal and may be on together.
// With both ablate and lora off the identity is byte-identical to stock v1.2.43 (old caches keep matching).
inline std::string ctrl_combined_tag(const char* ablate_tag, const char* cvec_tag, const char* lora_tag) {
    const std::string a = ablate_tag ? ablate_tag : "";
    const std::string c = cvec_tag ? cvec_tag : "";
    const std::string l = lora_tag ? lora_tag : "";
    return a + c + l;
}

// Strict parser for the fixed suffix order above.  Returns false for unknown, duplicate or out-of-order suffixes.
// Every output pointer is optional; absent suffixes are left empty / false.
inline bool split_ctrl_identity(const std::string& ex_id, const std::string& base,
                                std::string* ablate_out, std::string* cvec_out, std::string* lora_out,
                                bool* swatail_out) {
    if (ex_id.compare(0, base.size(), base) != 0) return false;
    std::string rem = ex_id.substr(base.size());
    if (ablate_out) ablate_out->clear();
    if (cvec_out) cvec_out->clear();
    if (lora_out) lora_out->clear();
    if (swatail_out) *swatail_out = false;
    auto take = [&](const char* key, std::string* out) -> bool {
        const size_t n = std::strlen(key);
        if (rem.compare(0, n, key) != 0) return false;
        const size_t sp = rem.find(' ', 1);
        const std::string seg = (sp == std::string::npos) ? rem : rem.substr(0, sp);
        if (out) *out += seg;
        rem = (sp == std::string::npos) ? std::string() : rem.substr(sp);
        return true;
    };
    if (rem.compare(0, 8, " ablate=") == 0 && !take(" ablate=", ablate_out)) return false;
    if (rem.compare(0, 6, " cvec=") == 0 && !take(" cvec=", cvec_out)) return false;
    if (rem.compare(0, 6, " lora=") == 0 && !take(" lora=", lora_out)) return false;
    if (rem == " swatail=none") {
        if (swatail_out) *swatail_out = true;
        return true;
    }
    return rem.empty();
}

} // namespace hy4
