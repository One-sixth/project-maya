// src/hy4/hy4_ablate.hpp - Hy4 per-layer abliteration GGUF loader (no CUDA dependency).
//
// Opt-in format: GGUF v3 with `hy4.ablate.per_layer=1` and `general.architecture=controlvector`.
// Tensors: `direction.N` F32 [hidden] (1-based unit directions), `hy4.ablate.alpha` F32 [n_layer]
// (taper scaled by strength in the engine per-layer taper), optional `hy4.ablate.snr` F32 [n_layer].
// Metadata: `hy4.ablate.n_layer`, `.hidden`, `.pre_norm` (project before rmsnorm),
// `.norm_preserve` (input-channel column-norm preservation), `.strength`, `.layer_min/.layer_max`.
//
// Files without `hy4.ablate.per_layer` go through the unchanged legacy mm3::ablate::load path.
#pragma once

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../../include/maya/artifact/gguf_reader.hpp"

namespace hy4::ablate {

using maya::GgufFile;
using maya::MetaType;
using maya::MetaValue;

struct PerLayer {
    bool loaded = false;
    int n_layer = 0;
    int hidden = 0;
    int pre_norm = 0;
    int norm_preserve = 0;
    float strength = 1.0f;
    std::vector<float> dir;       // [n_layer * hidden], unit length per layer
    std::vector<float> alpha;     // [n_layer], taper scaled by strength in the engine taper
    std::string what;
    std::shared_ptr<GgufFile> file_;

    void clear() {
        loaded = false; n_layer = 0; hidden = 0; pre_norm = 0; norm_preserve = 0;
        strength = 1.0f; dir.clear(); alpha.clear(); what.clear(); file_.reset();
    }
};

inline bool meta_u32(const GgufFile& f, const char* key, int64_t& out) {
    const MetaValue* v = f.get(key);
    if (!v || !v->is_num() || !std::isfinite(v->num())) return false;
    double d = v->num();
    if (d < 0.0 || d > 2147483647.0 || d != (double)(int64_t) d) return false;
    out = (int64_t) d;
    return true;
}

/// True only when the file explicitly opts into the Hy4 per-layer format.
inline bool is_per_layer(const std::string& path) {
    try {
        GgufFile f(path);
        if (f.version() != 3) return false;
        int64_t flag = 0;
        return meta_u32(f, "hy4.ablate.per_layer", flag) && flag == 1;
    } catch (...) {
        return false;
    }
}

inline bool load(const std::string& path, int want_layers, int want_dim, float override_strength,
                 PerLayer& out, std::string& err) {
    out.clear();
    try {
        out.file_ = std::make_shared<GgufFile>(path);
    } catch (const std::exception& e) {
        err = "hy4 ablate: " + std::string(e.what());
        return false;
    }
    const GgufFile& f = *out.file_;
    if (f.version() != 3) { err = "hy4 ablate: unsupported GGUF version"; return false; }
    const MetaValue* arch = f.get("general.architecture");
    if (!arch || arch->type != MetaType::STRING || arch->s != "controlvector") {
        err = "hy4 ablate: expected general.architecture=controlvector"; return false;
    }
    int64_t flag = 0;
    if (!meta_u32(f, "hy4.ablate.per_layer", flag) || flag != 1) {
        err = "hy4 ablate: missing hy4.ablate.per_layer=1"; return false;
    }
    int64_t nl = 0, hd = 0, pn = 0, np = 0;
    if (!meta_u32(f, "hy4.ablate.n_layer", nl) || nl != want_layers) {
        err = "hy4 ablate: n_layer != " + std::to_string(want_layers); return false;
    }
    if (!meta_u32(f, "hy4.ablate.hidden", hd) || hd != want_dim) {
        err = "hy4 ablate: hidden != " + std::to_string(want_dim); return false;
    }
    if (meta_u32(f, "hy4.ablate.pre_norm", pn) && (pn == 0 || pn == 1)) out.pre_norm = (int) pn;
    if (meta_u32(f, "hy4.ablate.norm_preserve", np) && (np == 0 || np == 1)) out.norm_preserve = (int) np;
    double strength = 1.0;
    if (const MetaValue* sm = f.get("hy4.ablate.strength")) {
        if (!sm->is_num() || !std::isfinite(sm->num()) || sm->num() <= 0.0) {
            err = "hy4 ablate: invalid hy4.ablate.strength"; return false;
        }
        strength = sm->num();
    }
    out.strength = (override_strength > 0.0f) ? override_strength : (float) strength;
    if (!std::isfinite(out.strength) || out.strength <= 0.0f) {
        err = "hy4 ablate: invalid strength"; return false;
    }
    const uint64_t data_bytes = f.file_size() - f.data_start();
    auto read_f32 = [&](const char* name, std::vector<float>& dst, uint64_t expect) -> bool {
        const maya::TensorInfo* t = f.find(name);
        if (!t) { err = "hy4 ablate: missing tensor " + std::string(name); return false; }
        if (t->type != 0 || t->elements() != expect || t->offset > data_bytes ||
            expect > (data_bytes - t->offset) / sizeof(float)) {
            err = "hy4 ablate: bad tensor " + std::string(name); return false;
        }
        const float* p = reinterpret_cast<const float*>(f.tensor_data(*t));
        dst.assign(p, p + expect);
        for (float v : dst) if (!std::isfinite(v)) {
            err = "hy4 ablate: non-finite value in " + std::string(name); return false;
        }
        return true;
    };
    out.dir.resize((size_t) nl * (size_t) hd);
    for (int l = 0; l < nl; ++l) {
        std::vector<float> v;
        if (!read_f32(("direction." + std::to_string(l + 1)).c_str(), v, (uint64_t) hd)) return false;
        double n2 = 0.0;
        for (float x : v) n2 += (double) x * (double) x;
        double nrm = std::sqrt(n2) + 1e-8;
        for (int e = 0; e < hd; ++e) out.dir[(size_t) l * hd + e] = (float) ((double) v[e] / nrm);
    }
    if (!read_f32("hy4.ablate.alpha", out.alpha, (uint64_t) nl)) return false;
    for (float a : out.alpha) if (a < 0.0f || !std::isfinite(a * out.strength)) {
        err = "hy4 ablate: invalid alpha"; return false;
    }
    out.n_layer = (int) nl;
    out.hidden = (int) hd;
    out.loaded = true;
    char buf[256];
    std::snprintf(buf, sizeof buf, " direction.1..%d, pre_norm=%d, col_norm=%d, strength %.3g",
                  out.n_layer, out.pre_norm, out.norm_preserve, (double) out.strength);
    out.what = "hy4 per-layer abliteration: " + path + buf;
    return true;
}

}  // namespace hy4::ablate
