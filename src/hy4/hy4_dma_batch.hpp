// src/hy4/hy4_dma_batch.hpp - opt-in batched H2D DMA submission (US-004, Strata P0-3 STRATA_DMA_BATCH).
//
// Default off: HY4_DMA_BATCH=0 keeps every copy on the exact baseline cudaMemcpy path.
// HY4_DMA_BATCH=1 submits independent H2D copies via CUDA 13.x cudaMemcpyBatchAsync
// with cudaMemcpySrcAccessOrderStream; =2 additionally sets
// cudaMemcpyFlagPreferOverlapWithCompute (CUDA >= 13.4).
//
// Contract (fail-closed, byte-identical to the per-copy baseline):
//   * immutable pinned source: the caller's host buffer must already be pinned
//     (e.g. cudaHostAlloc short-snap ring); pageable sources fall back to the
//     baseline path instead of pinning host memory behind the caller's back;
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

    // `host_base`/`host_bytes` is the immutable host buffer the bulk of the copies
    // read from; it must be pinned for batching to engage.
    DmaBatch(const void* host_base, std::size_t host_bytes, bool want)
        : host_base_(static_cast<const uint8_t*>(host_base)), host_end_(static_cast<const uint8_t*>(host_base) + host_bytes) {
#if defined(HY4_DMA_BATCH_AVAILABLE)
        if (!want || mode() == 0 || host_base == nullptr || host_bytes == 0) return;
        cudaPointerAttributes a{};
#if CUDART_VERSION >= 13000
        const cudaError_t aq = cudaPointerGetAttributes(&a, host_base);
#else
        const cudaError_t aq = cudaPointerGetAttributes(host_base, &a);
#endif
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
                if (cudaGetDevice(&cur) == cudaSuccess) cudaSetDevice(g.dev);
                (void) cudaStreamSynchronize(g.stream);
                (void) cudaStreamDestroy(g.stream);
                if (cudaGetDevice(&cur) == cudaSuccess) cudaSetDevice(cur);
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
            // Immutable pinned source check: only small pageable vectors (tag/htag/hidx)
            // are staged; anything too large would defeat the bounded arena.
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
        if (cudaSetDevice(dev) != cudaSuccess) return nullptr;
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
        cudaMemcpyAttributes attr{};
        attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
#if HY4_DMA_BATCH_AVAILABLE && CUDART_VERSION >= 13040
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
    }

    bool flush_group(Group& g) {
        if (g.copies.empty()) return true;
        int cur = 0;
        if (cudaGetDevice(&cur) != cudaSuccess) return false;
        if (cudaSetDevice(g.dev) != cudaSuccess) return false;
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

}  // namespace hy4
