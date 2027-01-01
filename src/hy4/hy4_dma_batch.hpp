// src/hy4/hy4_dma_batch.hpp - opt-in batched H2D DMA submission (US-004, Strata P0-3 STRATA_DMA_BATCH).
//
// Default off: HY4_DMA_BATCH=0 keeps every copy on the exact baseline cudaMemcpy path.
// HY4_DMA_BATCH=1 submits independent H2D copies via CUDA 13.x cudaMemcpyBatchAsync
// with cudaMemcpySrcAccessOrderStream; =2 additionally sets
// cudaMemcpyFlagPreferOverlapWithCompute (CUDA >= 13.4).
// Only available on CUDA >= 13.0 and !MAYA_USE_HIP; older toolchains / HIP compile
// the per-copy fallback and never call the batch API.
//
// Contract (fail-closed, byte-identical to the per-copy baseline):
//   * immutable pinned source: real slot_load callers use PinnedRestoreBuf so the
//     contiguous restore buffer is cudaHostAlloc-backed when the gate is on; if
//     pinned allocation fails they degrade to the original pageable std::vector
//     and slot_load falls back to per-copy cudaMemcpy;
//   * short-lived pageable tag vectors are staged into a small pinned arena,
//     reused only after the DMA stream has completed;
//   * disjoint destinations within one batch, at most kMaxBatch copies per
//     batch; overlapping destinations are split into ordered batches on the
//     same stream so sequential visibility is preserved;
//   * any CUDA error aborts the operation (no ready signal) rather than
//     silently falling back to individual copies.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#if !defined(MAYA_USE_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000
#define HY4_DMA_BATCH_AVAILABLE 1
#endif

namespace hy4 {

class DmaBatch {
public:
    static constexpr std::size_t kMaxBatch = 128;
    static constexpr std::size_t kArenaBytes = 4u << 20;

    static int mode() {
#if defined(HY4_DMA_BATCH_AVAILABLE)
        static const int m = []() -> int {
            const char* e = std::getenv("HY4_DMA_BATCH");
            return e ? std::atoi(e) : 0;
        }();
        return m < 0 ? 0 : m;
#else
        return 0;
#endif
    }

    static bool enabled() { return mode() != 0; }

    // `host_base`/`host_bytes` is the immutable host buffer the bulk of the copies
    // read from; it must be pinned for batching to engage.
    DmaBatch(const void* host_base, std::size_t host_bytes, bool want)
        : host_base_(static_cast<const uint8_t*>(host_base)),
          host_end_(host_base ? static_cast<const uint8_t*>(host_base) + host_bytes : nullptr) {
#if defined(HY4_DMA_BATCH_AVAILABLE)
        if (!want || mode() == 0 || host_base == nullptr || host_bytes == 0) return;
        cudaPointerAttributes a{};
        const cudaError_t aq = cudaPointerGetAttributes(&a, host_base);
        if (aq != cudaSuccess) (void) cudaGetLastError();
        const bool pinned = aq == cudaSuccess && a.type == cudaMemoryTypeHost;
        if (!pinned) return;   // pageable source: exact baseline path
        if (cudaHostAlloc(reinterpret_cast<void**>(&arena_), kArenaBytes, cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            arena_ = nullptr;
            return;
        }
        ready_ = true;
#else
        (void) host_base;
        (void) host_bytes;
        (void) want;
#endif
    }

    DmaBatch(const DmaBatch&) = delete;
    DmaBatch& operator=(const DmaBatch&) = delete;

    ~DmaBatch() {
        if (ready_ && !failed_ && !groups_.empty()) (void) flush();
        for (Group& g : groups_) {
            if (g.stream) {
                int cur = 0;
                const bool got = cudaGetDevice(&cur) == cudaSuccess;
                if (got) (void) cudaSetDevice(g.dev);
                (void) cudaStreamSynchronize(g.stream);
                (void) cudaStreamDestroy(g.stream);
                if (got) (void) cudaSetDevice(cur);
            }
        }
        if (arena_) (void) cudaFreeHost(arena_);
    }

    bool on() const { return ready_ && !failed_; }

    bool add(int dev, void* dst, const void* src, std::size_t bytes) {
        if (!on()) return true;
        if (bytes == 0) return true;
        const uint8_t* s = static_cast<const uint8_t*>(src);
        const bool in_host = s >= host_base_ && s + bytes <= host_end_;
        if (!in_host) {
            // Only short-lived pageable vectors (tag/htag/hidx) are staged;
            // anything too large would defeat the bounded arena.
            if (bytes > kArenaBytes) {
                failed_ = true;
                return false;
            }
            if (arena_used_ + bytes > kArenaBytes) {
                if (!flush()) return false;
                arena_used_ = 0;
            }
            std::memcpy(arena_ + arena_used_, src, bytes);
            s = arena_ + arena_used_;
            arena_used_ += bytes;
        }
        Group* g = group_for(dev);
        if (!g) {
            failed_ = true;
            return false;
        }
        g->copies.push_back(Copy{dst, s, bytes});
        return true;
    }

    // Submit and synchronise all pending batches.  False on any CUDA error:
    // fail-closed, so the caller discards the partly written cache state.
    bool flush() {
        if (failed_) return false;
        for (Group& g : groups_) {
            if (!flush_group(g)) {
                failed_ = true;
                return false;
            }
        }
        arena_used_ = 0;
        return true;
    }

private:
    struct Copy {
        void* dst;
        const void* src;
        std::size_t bytes;
    };
    struct Group {
        int dev = -2;
        cudaStream_t stream = nullptr;
        std::vector<Copy> copies;
    };

    Group* group_for(int dev) {
        for (Group& g : groups_)
            if (g.dev == dev) return &g;
        int cur = 0;
        if (cudaGetDevice(&cur) != cudaSuccess) return nullptr;
        Group g;
        g.dev = dev;
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void) cudaSetDevice(cur);
            return nullptr;
        }
        const cudaError_t e = cudaStreamCreateWithFlags(&g.stream, cudaStreamNonBlocking);
        (void) cudaSetDevice(cur);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        groups_.push_back(std::move(g));
        return &groups_.back();
    }

    static bool disjoint(const std::vector<std::pair<uintptr_t, uintptr_t>>& used,
                         uintptr_t d0, std::size_t bytes) {
        const uintptr_t d1 = d0 + bytes;
        for (const auto& u : used)
            if (d0 < u.second && u.first < d1) return false;
        return true;
    }

    bool submit(const Group& g, void* const* dsts, const void* const* srcs,
                const std::size_t* sizes, std::size_t n) {
#if defined(HY4_DMA_BATCH_AVAILABLE)
        cudaMemcpyAttributes attr{};
        attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
#if CUDART_VERSION >= 13040
        if (mode() == 2) attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;
#endif
        std::size_t first = 0;
        const cudaError_t e = cudaMemcpyBatchAsync(dsts, srcs, sizes, n, &attr, &first, 1, g.stream);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::fprintf(stderr, "hy4 dma batch: cudaMemcpyBatchAsync failed (%s)\n", cudaGetErrorString(e));
            }
            return false;
        }
        return true;
#else
        // Compiled out on HIP / CUDA < 13.0; never reached because ready_ is false.
        (void) g;
        for (std::size_t i = 0; i < n; ++i)
            if (cudaMemcpy(dsts[i], srcs[i], sizes[i], cudaMemcpyHostToDevice) != cudaSuccess) return false;
        return true;
#endif
    }

    bool flush_group(Group& g) {
        if (g.copies.empty()) return true;
        int cur = 0;
        const bool got_cur = cudaGetDevice(&cur) == cudaSuccess;
        if (!got_cur || cudaSetDevice(g.dev) != cudaSuccess) {
            if (got_cur) (void) cudaSetDevice(cur);
            return false;
        }
        std::vector<void*> dsts;
        std::vector<const void*> srcs;
        std::vector<std::size_t> sizes;
        std::vector<std::pair<uintptr_t, uintptr_t>> used;
        dsts.reserve(kMaxBatch);
        srcs.reserve(kMaxBatch);
        sizes.reserve(kMaxBatch);
        used.reserve(kMaxBatch);
        bool ok = true;
        for (const Copy& c : g.copies) {
            const uintptr_t d0 = reinterpret_cast<uintptr_t>(c.dst);
            if (dsts.size() == kMaxBatch || !disjoint(used, d0, c.bytes)) {
                if (!submit(g, dsts.data(), srcs.data(), sizes.data(), dsts.size())) {
                    ok = false;
                    break;
                }
                dsts.clear();
                srcs.clear();
                sizes.clear();
                used.clear();
            }
            dsts.push_back(c.dst);
            srcs.push_back(c.src);
            sizes.push_back(c.bytes);
            used.emplace_back(d0, d0 + c.bytes);
        }
        if (ok && !dsts.empty())
            ok = submit(g, dsts.data(), srcs.data(), sizes.data(), dsts.size());
        if (ok) {
            const cudaError_t se = cudaStreamSynchronize(g.stream);
            if (se != cudaSuccess) {
                (void) cudaGetLastError();
                ok = false;
            }
        }
        g.copies.clear();
        (void) cudaSetDevice(cur);
        return ok;
    }

    const uint8_t* host_base_ = nullptr;
    const uint8_t* host_end_ = nullptr;
    uint8_t* arena_ = nullptr;
    std::size_t arena_used_ = 0;
    std::vector<Group> groups_;
    bool ready_ = false;
    bool failed_ = false;
};

// Contiguous host buffer for slot_load: pinned (cudaHostAlloc) when the gate is on,
// falling back to pageable std::vector on gate-off or allocation failure so that
// the exact baseline cudaMemcpy path remains usable with zero pinned budget change.
class PinnedRestoreBuf {
public:
    explicit PinnedRestoreBuf(bool want_pinned)
        : want_(want_pinned && DmaBatch::enabled()) {}

    PinnedRestoreBuf(const PinnedRestoreBuf&) = delete;
    PinnedRestoreBuf& operator=(const PinnedRestoreBuf&) = delete;

    ~PinnedRestoreBuf() {
        if (pinned_ && data_) (void) cudaFreeHost(data_);
    }

    bool resize(std::size_t n, bool zero = false) {
        if (want_) {
            if (pinned_ && cap_ >= n) {
                size_ = n;
                if (zero) std::memset(data_, 0, n);
                return true;
            }
            if (pinned_) {
                (void) cudaFreeHost(data_);
                data_ = nullptr;
                cap_ = 0;
                pinned_ = false;
            }
            void* p = nullptr;
            if (cudaHostAlloc(&p, n, cudaHostAllocPortable) == cudaSuccess) {
                data_ = static_cast<uint8_t*>(p);
                cap_ = n;
                size_ = n;
                pinned_ = true;
                if (!vec_.empty()) {
                    vec_.clear();
                    vec_.shrink_to_fit();
                }
                if (zero) std::memset(data_, 0, n);
                return true;
            }
            (void) cudaGetLastError();
            data_ = nullptr;
            cap_ = 0;
            pinned_ = false;   // degrade to the original pageable path
        }
        vec_.resize(n);
        size_ = n;
        if (zero) std::memset(vec_.data(), 0, n);
        return false;
    }

    uint8_t* data() { return pinned_ ? data_ : vec_.data(); }
    const uint8_t* data() const { return pinned_ ? data_ : vec_.data(); }
    std::size_t size() const { return size_; }
    bool pinned() const { return pinned_; }

private:
    bool want_ = false;
    bool pinned_ = false;
    uint8_t* data_ = nullptr;
    std::size_t cap_ = 0;
    std::size_t size_ = 0;
    std::vector<uint8_t> vec_;
};

}  // namespace hy4
