//
// nvmtl_shared_vram.hpp
// NVMTLDriver
//
// VRAM working-copy state and SSE4.2 CRC32C page-diffing for MTLStorageModeShared buffers.
// Keeps CPU reads/writes in cached system RAM while giving the GPU full GDDR6 VRAM bandwidth
// via inline Copy Engine prologue uploads and write-only epilogue downloads.
//

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

static constexpr size_t kNVMTLSwcPageSize = 4096u;
static constexpr size_t kNVMTLSwcMaxRanges = 16u;

struct NVMTLSwcRange {
    size_t lo;
    size_t hi;
};

#if defined(__x86_64__)
static inline bool nvmtl_swc_has_sse42() {
    static int cached = -1;
    if (cached < 0) {
        unsigned eax = 1u, ebx = 0u, ecx = 0u, edx = 0u;
        __asm__ volatile("cpuid" : "+a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx));
        cached = static_cast<int>((ecx >> 20) & 1u);
    }
    return cached != 0;
}

__attribute__((target("sse4.2"))) static inline uint64_t nvmtl_swc_hash_sse42(const void *p, size_t n) {
    const auto *b = static_cast<const uint8_t *>(p);
    uint64_t h0 = 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(n);
    uint64_t h1 = 0xBF58476D1CE4E5B9ull ^ static_cast<uint64_t>(n);
    uint64_t h2 = 0x94D049BB133111EBull ^ static_cast<uint64_t>(n);
    uint64_t h3 = 0xD6E8FEB86659FD93ull ^ static_cast<uint64_t>(n);
    while (n >= 32u) {
        uint64_t v0, v1, v2, v3;
        std::memcpy(&v0, b, 8u);
        std::memcpy(&v1, b + 8u, 8u);
        std::memcpy(&v2, b + 16u, 8u);
        std::memcpy(&v3, b + 24u, 8u);
        h0 = __builtin_ia32_crc32di(h0, v0);
        h1 = __builtin_ia32_crc32di(h1, v1);
        h2 = __builtin_ia32_crc32di(h2, v2);
        h3 = __builtin_ia32_crc32di(h3, v3);
        b += 32u;
        n -= 32u;
    }
    h0 = (h0 ^ (h2 << 32)) * 0xFF51AFD7ED558CCDull;
    h1 = (h1 ^ (h3 << 32)) * 0xC4CEB9FE1A85EC53ull;
    uint64_t h = h0 ^ ((h1 << 29) | (h1 >> 35)) ^ (h0 >> 32);
    while (n >= 8u) {
        uint64_t v;
        std::memcpy(&v, b, 8u);
        h = __builtin_ia32_crc32di(h, v);
        b += 8u;
        n -= 8u;
    }
    if (n > 0u) {
        uint64_t v = 0u;
        std::memcpy(&v, b, n);
        h = __builtin_ia32_crc32di(h, v);
    }
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
    return h ^ (h >> 31);
}
#endif

static inline uint64_t nvmtl_swc_hash_page(const void *p, size_t n) {
#if defined(__x86_64__)
    if (nvmtl_swc_has_sse42()) {
        return nvmtl_swc_hash_sse42(p, n);
    }
#endif
    const auto *b = static_cast<const uint8_t *>(p);
    uint64_t h0 = 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(n);
    uint64_t h1 = 0xBF58476D1CE4E5B9ull ^ static_cast<uint64_t>(n);
    uint64_t h2 = 0x94D049BB133111EBull ^ static_cast<uint64_t>(n);
    uint64_t h3 = 0xD6E8FEB86659FD93ull ^ static_cast<uint64_t>(n);
    while (n >= 32u) {
        uint64_t v0, v1, v2, v3;
        std::memcpy(&v0, b, 8u);
        std::memcpy(&v1, b + 8u, 8u);
        std::memcpy(&v2, b + 16u, 8u);
        std::memcpy(&v3, b + 24u, 8u);
        h0 = (h0 ^ v0) * 0xFF51AFD7ED558CCDull;
        h0 ^= h0 >> 32;
        h1 = (h1 ^ v1) * 0xC4CEB9FE1A85EC53ull;
        h1 ^= h1 >> 32;
        h2 = (h2 ^ v2) * 0x9E3779B97F4A7C15ull;
        h2 ^= h2 >> 32;
        h3 = (h3 ^ v3) * 0xBF58476D1CE4E5B9ull;
        h3 ^= h3 >> 32;
        b += 32u;
        n -= 32u;
    }
    uint64_t h = h0 ^ ((h1 << 13) | (h1 >> 51)) ^ ((h2 << 29) | (h2 >> 35)) ^ ((h3 << 47) | (h3 >> 17));
    while (n >= 8u) {
        uint64_t v;
        std::memcpy(&v, b, 8u);
        h = (h ^ v) * 0xFF51AFD7ED558CCDull;
        h ^= h >> 32;
        b += 8u;
        n -= 8u;
    }
    if (n > 0u) {
        uint64_t v = 0u;
        std::memcpy(&v, b, n);
        h = (h ^ v) * 0xFF51AFD7ED558CCDull;
        h ^= h >> 32;
    }
    h *= 0xC4CEB9FE1A85EC53ull;
    h ^= h >> 29;
    return h;
}

struct NVMTLSharedVramState {
    std::mutex lock;
    std::vector<uint64_t> hashes;
    size_t size = 0u;
    size_t pages = 0u;
    uint32_t inflightWriteCbs = 0u;
    uint64_t writeSeq = 0u;
    bool vramValid = false;

    explicit NVMTLSharedVramState(size_t byteSize)
        : size(byteSize), pages((byteSize + kNVMTLSwcPageSize - 1u) / kNVMTLSwcPageSize) {
        hashes.resize(pages, 0u);
    }

    size_t pageEnd(size_t p) const {
        const size_t e = (p + 1u) * kNVMTLSwcPageSize;
        return e > size ? size : e;
    }

    void retakeLocked(const void *host) {
        if (!host || pages == 0u) {
            return;
        }
        const auto *base = static_cast<const uint8_t *>(host);
#ifdef __APPLE__
        if (pages >= 512u) {
            constexpr size_t kChunks = 4u;
            const size_t per = (pages + kChunks - 1u) / kChunks;
            uint64_t *hptr = hashes.data();
            const size_t totalPages = pages;
            const size_t totalSize = size;
            dispatch_apply(kChunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t c) {
                const size_t lo = c * per;
                const size_t hi = (lo + per < totalPages) ? (lo + per) : totalPages;
                for (size_t i = lo; i < hi; ++i) {
                    const size_t off = i * kNVMTLSwcPageSize;
                    const size_t end = (off + kNVMTLSwcPageSize > totalSize) ? totalSize : (off + kNVMTLSwcPageSize);
                    hptr[i] = nvmtl_swc_hash_page(base + off, end - off);
                }
            });
            return;
        }
#endif
        for (size_t i = 0u; i < pages; ++i) {
            const size_t off = i * kNVMTLSwcPageSize;
            hashes[i] = nvmtl_swc_hash_page(base + off, pageEnd(i) - off);
        }
    }

    size_t collectDirtyRangesLocked(const void *host, NVMTLSwcRange *out, size_t maxRanges) {
        if (!host || pages == 0u || maxRanges == 0u) {
            return 0u;
        }
        if (!vramValid) {
            retakeLocked(host);
            vramValid = true;
            out[0] = NVMTLSwcRange {0u, size};
            return 1u;
        }
        const auto *base = static_cast<const uint8_t *>(host);
        size_t n = 0u;
#ifdef __APPLE__
        if (pages >= 512u && maxRanges <= kNVMTLSwcMaxRanges) {
            constexpr size_t kChunks = 4u;
            const size_t per = (pages + kChunks - 1u) / kChunks;
            NVMTLSwcRange local[kChunks][kNVMTLSwcMaxRanges];
            size_t localN[kChunks] = {0u, 0u, 0u, 0u};
            NVMTLSwcRange (*const localP)[kNVMTLSwcMaxRanges] = local;
            size_t *const localNP = localN;
            uint64_t *hptr = hashes.data();
            const size_t totalPages = pages;
            const size_t totalSize = size;
            dispatch_apply(kChunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t c) {
                const size_t p0 = c * per;
                const size_t p1 = (p0 + per < totalPages) ? (p0 + per) : totalPages;
                size_t ln = 0u;
                for (size_t i = p0; i < p1; ++i) {
                    const size_t lo = i * kNVMTLSwcPageSize;
                    const size_t hi = (lo + kNVMTLSwcPageSize > totalSize) ? totalSize : (lo + kNVMTLSwcPageSize);
                    const uint64_t h = nvmtl_swc_hash_page(base + lo, hi - lo);
                    if (h == hptr[i]) {
                        continue;
                    }
                    hptr[i] = h;
                    if (ln > 0u && localP[c][ln - 1u].hi == lo) {
                        localP[c][ln - 1u].hi = hi;
                    } else if (ln < maxRanges) {
                        localP[c][ln++] = NVMTLSwcRange {lo, hi};
                    } else {
                        localP[c][ln - 1u].hi = hi;
                    }
                }
                localNP[c] = ln;
            });
            for (size_t c = 0u; c < kChunks; ++c) {
                for (size_t k = 0u; k < localN[c]; ++k) {
                    const size_t lo = local[c][k].lo;
                    const size_t hi = local[c][k].hi;
                    if (n > 0u && out[n - 1u].hi == lo) {
                        out[n - 1u].hi = hi;
                    } else if (n < maxRanges) {
                        out[n++] = NVMTLSwcRange {lo, hi};
                    } else {
                        out[n - 1u].hi = hi;
                    }
                }
            }
            return n;
        }
#endif
        for (size_t i = 0u; i < pages; ++i) {
            const size_t lo = i * kNVMTLSwcPageSize;
            const size_t hi = pageEnd(i);
            const uint64_t h = nvmtl_swc_hash_page(base + lo, hi - lo);
            if (h == hashes[i]) {
                continue;
            }
            hashes[i] = h;
            if (n > 0u && out[n - 1u].hi == lo) {
                out[n - 1u].hi = hi;
            } else if (n < maxRanges) {
                out[n++] = NVMTLSwcRange {lo, hi};
            } else {
                out[n - 1u].hi = hi;
            }
        }
        return n;
    }
};

struct NVMTLManagedDirtyState {
    std::mutex lock;
    std::atomic<bool> hasPending {false};
    size_t length = 0u;
    NVMTLSwcRange ranges[kNVMTLSwcMaxRanges] {};
    size_t count = 0u;
    bool dirtyAll = false;
    bool needsZeroInit = false;

    explicit NVMTLManagedDirtyState(size_t byteSize, bool initDirtyAll, bool initZero)
        : hasPending(initDirtyAll || initZero), length(byteSize), dirtyAll(initDirtyAll), needsZeroInit(initZero) {}

    void markDirty(size_t lo, size_t hi) {
        if (lo >= length) {
            return;
        }
        if (hi > length) {
            hi = length;
        }
        if (hi <= lo) {
            return;
        }
        std::lock_guard<std::mutex> g(lock);
        hasPending.store(true, std::memory_order_release);
        if (lo == 0u && hi >= length) {
            dirtyAll = true;
            needsZeroInit = false;
            count = 0u;
            return;
        }
        if (dirtyAll) {
            return;
        }
        size_t i = 0u;
        while (i < count && ranges[i].hi < lo) {
            ++i;
        }
        size_t mLo = lo;
        size_t mHi = hi;
        size_t j = i;
        while (j < count && ranges[j].lo <= mHi) {
            if (ranges[j].lo < mLo) {
                mLo = ranges[j].lo;
            }
            if (ranges[j].hi > mHi) {
                mHi = ranges[j].hi;
            }
            ++j;
        }
        const size_t removed = j - i;
        if (removed == 0u && count >= kNVMTLSwcMaxRanges) {
            dirtyAll = true;
            needsZeroInit = false;
            count = 0u;
            return;
        }
        if (removed > 1u) {
            std::memmove(&ranges[i + 1u], &ranges[j], (count - j) * sizeof(NVMTLSwcRange));
            count -= (removed - 1u);
        } else if (removed == 0u) {
            std::memmove(&ranges[i + 1u], &ranges[i], (count - i) * sizeof(NVMTLSwcRange));
            count += 1u;
        }
        ranges[i] = NVMTLSwcRange {mLo, mHi};
        if (count == 1u && ranges[0].lo == 0u && ranges[0].hi >= length) {
            dirtyAll = true;
            needsZeroInit = false;
            count = 0u;
        }
    }

    size_t takeDirtyRanges(NVMTLSwcRange *out, size_t maxOut, bool *outNeedZeroFill) {
        std::lock_guard<std::mutex> g(lock);
        hasPending.store(false, std::memory_order_release);
        if (outNeedZeroFill) {
            *outNeedZeroFill = needsZeroInit;
        }
        needsZeroInit = false;
        if (dirtyAll) {
            dirtyAll = false;
            count = 0u;
            if (length > 0u && maxOut > 0u) {
                out[0] = NVMTLSwcRange {0u, length};
                return 1u;
            }
            return 0u;
        }
        if (count == 0u || maxOut == 0u) {
            return 0u;
        }
        if (count <= maxOut) {
            const size_t n = count;
            std::memcpy(out, ranges, n * sizeof(NVMTLSwcRange));
            count = 0u;
            return n;
        }
        out[0] = NVMTLSwcRange {ranges[0].lo, ranges[count - 1u].hi};
        count = 0u;
        return 1u;
    }

    void restoreDirtyRanges(const NVMTLSwcRange *in, size_t n, bool hadZeroFill) {
        if (hadZeroFill) {
            std::lock_guard<std::mutex> g(lock);
            needsZeroInit = true;
            hasPending.store(true, std::memory_order_release);
        }
        for (size_t i = 0u; i < n; ++i) {
            markDirty(in[i].lo, in[i].hi);
        }
    }
};
