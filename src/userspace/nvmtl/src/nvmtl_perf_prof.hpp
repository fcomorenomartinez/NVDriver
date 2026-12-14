#pragma once
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mach/mach_time.h>

struct NVMTLPerfProf {
    std::atomic<uint64_t> newBufManagedCnt {0}, newBufManagedBytes {0}, newBufManagedNs {0};
    std::atomic<uint64_t> newBufPrivateCnt {0}, newBufPrivateBytes {0}, newBufPrivateNs {0};
    std::atomic<uint64_t> newBufSharedCnt {0}, newBufSharedBytes {0}, newBufSharedNs {0};
    std::atomic<uint64_t> deallocManagedCnt {0}, deallocManagedNs {0};
    std::atomic<uint64_t> didModifyCnt {0}, didModifyBytes {0}, didModifyNs {0};
    std::atomic<uint64_t> syncResCnt {0}, syncResBytes {0}, syncResNs {0};
    std::atomic<uint64_t> commitCnt {0}, commitNs {0};
    std::atomic<uint64_t> dispatchCnt {0}, gdqChainCnt {0}, fullBarrierCnt {0}, warBarrierCnt {0};
    std::atomic<uint64_t> compEncCnt {0}, blitEncCnt {0};
    bool enabled {false};
    const char *path {nullptr};
    mach_timebase_info_data_t tb {1, 1};

    NVMTLPerfProf() {
        const char *p = std::getenv("NVMTL_PROF");
        if (p && *p) {
            enabled = true;
            path = p;
            mach_timebase_info(&tb);
        }
    }

    inline uint64_t nowNs() const {
        return (mach_absolute_time() * tb.numer) / tb.denom;
    }

    ~NVMTLPerfProf() {
        if (!enabled || !path) return;
        FILE *f = std::fopen(path, "a");
        if (!f) return;
        std::fprintf(f,
            "=== NVMTL_PROF ===\n"
            "newBufManaged: cnt=%llu bytes=%.1fMB ms=%.2f\n"
            "newBufPrivate: cnt=%llu bytes=%.1fMB ms=%.2f\n"
            "newBufShared:  cnt=%llu bytes=%.1fMB ms=%.2f\n"
            "deallocManaged:cnt=%llu ms=%.2f\n"
            "didModifyRange:cnt=%llu bytes=%.1fMB ms=%.2f\n"
            "syncResource:  cnt=%llu bytes=%.1fMB ms=%.2f\n"
            "commit:        cnt=%llu ms=%.2f\n"
            "encoders:      comp=%llu blit=%llu\n"
            "dispatches:    total=%llu gdqChain=%llu fullBar=%llu warBar=%llu\n",
            (unsigned long long)newBufManagedCnt.load(), newBufManagedBytes.load() / 1048576.0, newBufManagedNs.load() / 1e6,
            (unsigned long long)newBufPrivateCnt.load(), newBufPrivateBytes.load() / 1048576.0, newBufPrivateNs.load() / 1e6,
            (unsigned long long)newBufSharedCnt.load(), newBufSharedBytes.load() / 1048576.0, newBufSharedNs.load() / 1e6,
            (unsigned long long)deallocManagedCnt.load(), deallocManagedNs.load() / 1e6,
            (unsigned long long)didModifyCnt.load(), didModifyBytes.load() / 1048576.0, didModifyNs.load() / 1e6,
            (unsigned long long)syncResCnt.load(), syncResBytes.load() / 1048576.0, syncResNs.load() / 1e6,
            (unsigned long long)commitCnt.load(), commitNs.load() / 1e6,
            (unsigned long long)compEncCnt.load(), (unsigned long long)blitEncCnt.load(),
            (unsigned long long)dispatchCnt.load(), (unsigned long long)gdqChainCnt.load(),
            (unsigned long long)fullBarrierCnt.load(), (unsigned long long)warBarrierCnt.load());
        std::fclose(f);
    }
};

inline NVMTLPerfProf &nvmtl_perf_prof() {
    static NVMTLPerfProf sProf;
    return sProf;
}
