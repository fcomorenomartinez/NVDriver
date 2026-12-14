//
// NVMTLCommandQueue.mm
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#import "nvmtl_internal.hpp"
#import "nvmtl_perf_prof.hpp"
#import "nvmtl_shared_vram.hpp"

#include <algorithm>
#include <cstring>
#include <memory>

static constexpr size_t kCmdBufPushBytes = 16u * 1024u;
static constexpr size_t kCmdBufPushBytesMid = 64u * 1024u;
static constexpr size_t kCmdBufPushBytesLarge = 256u * 1024u;
static constexpr size_t kTransientSlabMid = 256u * 1024u;
static constexpr size_t kTransientSlabLarge = 1024u * 1024u;
static constexpr size_t kTransientSlabXLarge = 4u * 1024u * 1024u;

static MTLIOAccelCommandBufferStorage *resolveCmdBufStorage(MTLIOAccelCommandBuffer *cb) {
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    if (abi->ivarCmdBufStorage >= 0) {
        const uint8_t *raw = reinterpret_cast<const uint8_t *>((__bridge const void *)cb);
        MTLIOAccelCommandBufferStorage *s =
            *reinterpret_cast<MTLIOAccelCommandBufferStorage *const *>(raw + abi->ivarCmdBufStorage);
        if (s) {
            return s;
        }
    }
    if ([cb respondsToSelector:@selector(commandBufferStorage)]) {
        MTLIOAccelCommandBufferStorage *s = [cb commandBufferStorage];
        if (s) {
            return s;
        }
    }
    return nullptr;
}

static void *extractResourceInfoPtr(id resource) {
    if (!resource) {
        return nullptr;
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    static Class sResCls = objc_lookUpClass("MTLIOAccelResource");
    if (abi->ivarResourceRes >= 0 && sResCls && [resource isKindOfClass:sResCls]) {
        uint8_t *raw = reinterpret_cast<uint8_t *>((__bridge void *)resource);
        return raw + abi->ivarResourceRes + kNVMTLResourceInfoOff;
    }
    return nullptr;
}

static uint32_t extractResourceId(id resource) {
    void *resInfo = extractResourceInfoPtr(resource);
    if (!resInfo) {
        return 0u;
    }
    uint32_t resId = 0u;
    memcpy(&resId, static_cast<const uint8_t *>(resInfo) + 0x10u, sizeof(resId));
    return resId;
}

static size_t alignUpQueue(size_t val, size_t align) { return (val + align - 1u) & ~(align - 1u); }

// One command buffer can contain multiple submissions. On failure none may run without the prologue.
static void patchGpfifoPackets(
    uint8_t *start, size_t bytes, const std::vector<size_t> &offsets, bool cancel, uint32_t flags) {
    const uint32_t value = cancel ? 0u : flags;
    for (size_t offset : offsets) {
        if (offset > bytes || bytes - offset < 16u) {
            continue;
        }
        uint32_t type;
        memcpy(&type, start + offset, sizeof(type));
        if (type == NVMTL_KERNEL_CMD_GPFIFO_SUBMIT) {
            memcpy(start + offset + (cancel ? 8u : 12u), &value, sizeof(value));
        }
    }
}

@implementation NVMTLCommandQueue {
    NVMTLDevice *_nvDevice;
    BOOL _isAsyncCopyQueue;
    BOOL _hasUsedGraphicsEngine;
    std::mutex _queueLock;
    std::mutex _slmLock;
    std::mutex _residencyLock;
    NSMutableSet<NVMTLResidencySet *> *_residencySets;
    std::atomic<uint32_t> _residencySetCount;
    BOOL _channelInitialized;
    uint64_t _channelResetGen;
    uint64_t _shaderCacheGen;
    uint64_t _ticCacheGen;
    uint64_t _tscCacheGen;
    uint64_t _syncedDescSeq;
    BOOL _computeChannelInitialized;
    uint64_t _computeChannelResetGen;
    uint64_t _computeShaderCacheGen;
    uint64_t _computeTicCacheGen;
    uint64_t _computeTscCacheGen;
    uint64_t _computeSyncedDescSeq;
    NSMutableArray<NVMTLBuffer *> *_slmBuffers;
    NVMTLBuffer *_activeSlmBuffer;
    uint64_t _activeSlmGpuVa;
    uint64_t _activeSlmSizeBytes;
    uint64_t _activeSlmBytesPerTpc;
    uint32_t _activeSlmBytesPerWarp;
    uint64_t _boundSlmGpuVa;
    uint64_t _boundSlmSizeBytes;
    uint64_t _boundSlmBytesPerTpc;
    uint32_t _boundSlmBytesPerWarp;
    uint64_t _boundComputeSlmGpuVa;
    uint64_t _boundComputeSlmSizeBytes;
    uint64_t _boundComputeSlmBytesPerTpc;
    uint32_t _boundComputeSlmBytesPerWarp;
}

- (NVMTLDevice *)nvDevice {
    return _nvDevice;
}
- (BOOL)isAsyncCopyQueue {
    return _isAsyncCopyQueue;
}
- (BOOL)hasUsedGraphicsEngine {
    return __atomic_load_n(&_hasUsedGraphicsEngine, __ATOMIC_ACQUIRE);
}
- (uint64_t)syncedDescSeq {
    return __atomic_load_n(&_hasUsedGraphicsEngine, __ATOMIC_ACQUIRE)
               ? __atomic_load_n(&_syncedDescSeq, __ATOMIC_ACQUIRE)
               : __atomic_load_n(&_computeSyncedDescSeq, __ATOMIC_ACQUIRE);
}
- (BOOL)channelInitialized {
    const BOOL isComputeOnly = !__atomic_load_n(&_hasUsedGraphicsEngine, __ATOMIC_ACQUIRE);
    const BOOL chInit = isComputeOnly ? __atomic_load_n(&_computeChannelInitialized, __ATOMIC_ACQUIRE)
                                      : __atomic_load_n(&_channelInitialized, __ATOMIC_ACQUIRE);
    const uint64_t chResetGen = isComputeOnly ? __atomic_load_n(&_computeChannelResetGen, __ATOMIC_ACQUIRE)
                                              : __atomic_load_n(&_channelResetGen, __ATOMIC_ACQUIRE);
    return chInit && (chResetGen == _nvDevice.liveChannelResetGeneration);
}
- (BOOL)activeChannelReadyForInlineBlitLocked {
    const BOOL isComputeOnly = !__atomic_load_n(&_hasUsedGraphicsEngine, __ATOMIC_ACQUIRE);
    const BOOL chInit = isComputeOnly ? _computeChannelInitialized : _channelInitialized;
    const uint64_t chResetGen = isComputeOnly ? _computeChannelResetGen : _channelResetGen;
    return chInit && (chResetGen == _nvDevice.liveChannelResetGeneration);
}

- (void)initQueueCommonStateWithDevice:(NVMTLDevice *)device asyncCopy:(BOOL)asyncCopy {
    _nvDevice = device;
    _isAsyncCopyQueue = asyncCopy;
    _hasUsedGraphicsEngine = NO;
    _residencySets = [[NSMutableSet alloc] init];
    _residencySetCount.store(0u, std::memory_order_relaxed);
    _channelInitialized = NO;
    _channelResetGen = device.channelResetGeneration;
    _shaderCacheGen = 0u;
    _ticCacheGen = 0u;
    _tscCacheGen = 0u;
    _syncedDescSeq = 0u;
    _computeChannelInitialized = NO;
    _computeChannelResetGen = device.channelResetGeneration;
    _computeShaderCacheGen = 0u;
    _computeTicCacheGen = 0u;
    _computeTscCacheGen = 0u;
    _computeSyncedDescSeq = 0u;
    _slmBuffers = [[NSMutableArray alloc] initWithCapacity:2];
    _activeSlmBuffer = nil;
    _activeSlmGpuVa = 0u;
    _activeSlmSizeBytes = 0u;
    _activeSlmBytesPerTpc = 0u;
    _activeSlmBytesPerWarp = 0u;
    _boundSlmGpuVa = 0u;
    _boundSlmSizeBytes = 0u;
    _boundSlmBytesPerTpc = 0u;
    _boundSlmBytesPerWarp = 0u;
    _boundComputeSlmGpuVa = 0u;
    _boundComputeSlmSizeBytes = 0u;
    _boundComputeSlmBytesPerTpc = 0u;
    _boundComputeSlmBytesPerWarp = 0u;
}

- (void)addResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0)) {
    id unwrapped = nvmtlUnwrapProxy(residencySet);
    if (!unwrapped || ![unwrapped isKindOfClass:[NVMTLResidencySet class]]) {
        return;
    }
    std::lock_guard<std::mutex> lock(_residencyLock);
    [_residencySets addObject:static_cast<NVMTLResidencySet *>(unwrapped)];
    _residencySetCount.store(static_cast<uint32_t>(_residencySets.count), std::memory_order_release);
}

- (void)addResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                   count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    if (!residencySets || count == 0u) {
        return;
    }
    std::lock_guard<std::mutex> lock(_residencyLock);
    for (NSUInteger i = 0u; i < count; ++i) {
        id unwrapped = nvmtlUnwrapProxy(residencySets[i]);
        if (unwrapped && [unwrapped isKindOfClass:[NVMTLResidencySet class]]) {
            [_residencySets addObject:static_cast<NVMTLResidencySet *>(unwrapped)];
        }
    }
    _residencySetCount.store(static_cast<uint32_t>(_residencySets.count), std::memory_order_release);
}

- (void)removeResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0)) {
    id unwrapped = nvmtlUnwrapProxy(residencySet);
    if (!unwrapped || ![unwrapped isKindOfClass:[NVMTLResidencySet class]]) {
        return;
    }
    std::lock_guard<std::mutex> lock(_residencyLock);
    [_residencySets removeObject:static_cast<NVMTLResidencySet *>(unwrapped)];
    _residencySetCount.store(static_cast<uint32_t>(_residencySets.count), std::memory_order_release);
}

- (void)removeResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                      count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    if (!residencySets || count == 0u) {
        return;
    }
    std::lock_guard<std::mutex> lock(_residencyLock);
    for (NSUInteger i = 0u; i < count; ++i) {
        id unwrapped = nvmtlUnwrapProxy(residencySets[i]);
        if (unwrapped && [unwrapped isKindOfClass:[NVMTLResidencySet class]]) {
            [_residencySets removeObject:static_cast<NVMTLResidencySet *>(unwrapped)];
        }
    }
    _residencySetCount.store(static_cast<uint32_t>(_residencySets.count), std::memory_order_release);
}

- (void)addInternalResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0)) {
    [self addResidencySet:residencySet];
}
- (void)addInternalResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                           count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    [self addResidencySets:residencySets count:count];
}
- (void)removeInternalResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0)) {
    [self removeResidencySet:residencySet];
}
- (void)removeInternalResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                              count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    [self removeResidencySets:residencySets count:count];
}

- (BOOL)hasResidencySets {
    return _residencySetCount.load(std::memory_order_acquire) != 0u;
}

- (NSArray<NVMTLResidencySet *> *)residencySetsSnapshot NS_RETURNS_RETAINED {
    if (_residencySetCount.load(std::memory_order_acquire) == 0u) {
        return @[];
    }
    std::lock_guard<std::mutex> lock(_residencyLock);
    return _residencySets.count ? [_residencySets allObjects] : @[];
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device maxCommandBufferCount:(NSUInteger)maxCommandBufferCount {
    if (!device) {
        return nil;
    }
    NSUInteger count = maxCommandBufferCount ? maxCommandBufferCount : 64u;
    self = [super initWithDevice:device maxCommandBufferCount:count];
    if (!self) {
        return nil;
    }
    [self initQueueCommonStateWithDevice:device asyncCopy:NO];
    return self;
}

- (nullable instancetype)initAsyncCopyQueueWithDevice:(NVMTLDevice *)device
                                maxCommandBufferCount:(NSUInteger)maxCommandBufferCount {
    self = [self initWithDevice:device maxCommandBufferCount:maxCommandBufferCount];
    if (self) {
        _isAsyncCopyQueue = YES;
    }
    return self;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(nullable MTLCommandQueueDescriptor *)descriptor API_AVAILABLE(macos(15.0)) {
    if (!device) {
        return nil;
    }
    if (descriptor && [MTLIOAccelCommandQueue instancesRespondToSelector:@selector(initWithDevice:descriptor:)]) {
        self = [super initWithDevice:device descriptor:descriptor];
        if (!self) {
            return nil;
        }
        [self initQueueCommonStateWithDevice:device asyncCopy:NO];
        return self;
    }
    NSUInteger count = descriptor ? descriptor.maxCommandBufferCount : 64u;
    return [self initWithDevice:device maxCommandBufferCount:(count ? count : 64u)];
}

- (nullable NVMTLBuffer *)activeSlmBuffer {
    std::lock_guard<std::mutex> lock(_slmLock);
    return _activeSlmBuffer;
}

- (NVMTLSlmAllocation)ensureSlmForBytesPerLane:(uint32_t)slmBytesPerLane crsBytesPerWarp:(uint32_t)crsBytesPerWarp {
    NVMTLSlmAllocation out {};
    if (!_nvDevice || _isAsyncCopyQueue) {
        return out;
    }
    uint64_t needPerWarp = 0u;
    uint64_t needPerTpc = 0u;
    uint64_t needTotal = 0u;
    if (!nvmtl_compute_slm_layout(
            _nvDevice.hwInfo, slmBytesPerLane, crsBytesPerWarp, &needPerWarp, &needPerTpc, &needTotal)) {
        return out;
    }

    {
        std::lock_guard<std::mutex> lock(_slmLock);
        if (_activeSlmBuffer && _activeSlmGpuVa != 0u && needTotal <= _activeSlmSizeBytes) {
            if (needPerTpc > _activeSlmBytesPerTpc) {
                _activeSlmBytesPerTpc = needPerTpc;
            }
            if (needPerWarp > _activeSlmBytesPerWarp) {
                _activeSlmBytesPerWarp = static_cast<uint32_t>(needPerWarp);
            }
            out.buffer = _activeSlmBuffer;
            out.gpuVa = _activeSlmGpuVa;
            out.sizeBytes = _activeSlmSizeBytes;
            out.bytesPerTpc = _activeSlmBytesPerTpc;
            out.bytesPerWarp = _activeSlmBytesPerWarp;
            out.valid = true;
            return out;
        }
    }

    static constexpr size_t kMinQueueSlmBytes = 2u * 1024u * 1024u;
    const size_t wantBytes = (needTotal > kMinQueueSlmBytes) ? static_cast<size_t>(needTotal) : kMinQueueSlmBytes;
    const size_t slmAllocBytes = alignUpQueue(wantBytes, 2u * 1024u * 1024u);
    NVMTLBuffer *newBuf = [[NVMTLBuffer alloc] initWithDevice:_nvDevice
                                                       length:static_cast<NSUInteger>(slmAllocBytes)
                                                      options:MTLResourceStorageModePrivate
                                                        bytes:nullptr
                                                       noCopy:NO
                                                  deallocator:nil];
    if (!newBuf || [newBuf gpuAddress] == 0u) {
        return out;
    }

    std::lock_guard<std::mutex> lock(_slmLock);
    if (_activeSlmBuffer && _activeSlmGpuVa != 0u && needTotal <= _activeSlmSizeBytes) {
        if (needPerTpc > _activeSlmBytesPerTpc) {
            _activeSlmBytesPerTpc = needPerTpc;
        }
        if (needPerWarp > _activeSlmBytesPerWarp) {
            _activeSlmBytesPerWarp = static_cast<uint32_t>(needPerWarp);
        }
        out.buffer = _activeSlmBuffer;
        out.gpuVa = _activeSlmGpuVa;
        out.sizeBytes = _activeSlmSizeBytes;
        out.bytesPerTpc = _activeSlmBytesPerTpc;
        out.bytesPerWarp = _activeSlmBytesPerWarp;
        out.valid = true;
        return out;
    }

    [_slmBuffers addObject:newBuf];
    _activeSlmBuffer = newBuf;
    _activeSlmGpuVa = [newBuf gpuAddress];
    _activeSlmSizeBytes = slmAllocBytes;
    if (needPerTpc > _activeSlmBytesPerTpc) {
        _activeSlmBytesPerTpc = needPerTpc;
    }
    if (needPerWarp > _activeSlmBytesPerWarp) {
        _activeSlmBytesPerWarp = static_cast<uint32_t>(needPerWarp);
    }

    out.buffer = _activeSlmBuffer;
    out.gpuVa = _activeSlmGpuVa;
    out.sizeBytes = _activeSlmSizeBytes;
    out.bytesPerTpc = _activeSlmBytesPerTpc;
    out.bytesPerWarp = _activeSlmBytesPerWarp;
    out.valid = true;
    return out;
}

- (BOOL)emitQueuePrologueLockedIntoSlice:(NVMTLGpuSlabAlloc)slice
                      reqSlmBytesPerLane:(uint32_t)slmBytesPerLane
                      reqCrsBytesPerWarp:(uint32_t)crsBytesPerWarp
                     usedComputeOrRender:(BOOL)usedComputeOrRender
                      usedGraphicsEngine:(BOOL)usedGraphicsEngine
                          needSysmemRead:(BOOL)needSysmemRead
                              cmdBufForSwc:(nullable NVMTLCommandBuffer *)swcCmdBuf
                                outEntry:(NVMTLGpfifoWireEntry *)outEntry
                             outHasEntry:(BOOL *)outHasEntry
                         outCopiedSysmem:(BOOL *)outCopiedSysmem
                        outIsComputeOnly:(nullable BOOL *)outIsComputeOnly {
    if (outHasEntry) {
        *outHasEntry = NO;
    }
    if (outCopiedSysmem) {
        *outCopiedSysmem = NO;
    }
    if (outIsComputeOnly) {
        *outIsComputeOnly = NO;
    }
    if (!outEntry || !outHasEntry || !slice.valid || !slice.cpuPtr || slice.gpuVa == 0u) {
        return NO;
    }

    NVMTLPushBuf prologue {};
    nvmtl_push_init(&prologue, static_cast<uint32_t *>(slice.cpuPtr), slice.size / sizeof(uint32_t), slice.gpuVa);

    BOOL copiedSysmem = NO;
    if (_isAsyncCopyQueue || !usedComputeOrRender) {
        if (swcCmdBuf) {
            BOOL swcCopied = NO;
            if (![swcCmdBuf emitSwcPrologueUploadsIntoPushBuf:&prologue
                                                isComputeOnly:NO
                                                  isAsyncCopy:YES
                                              outCopiedSysmem:&swcCopied]) {
                return NO;
            }
            if (swcCopied) {
                copiedSysmem = YES;
            }
        }
        if (outCopiedSysmem) {
            *outCopiedSysmem = copiedSysmem;
        }
        size_t dw = nvmtl_push_dwords(&prologue);
        if (dw > 0u) {
            outEntry->gpu_va = slice.gpuVa;
            outEntry->dword_count = static_cast<uint32_t>(dw);
            outEntry->flags = copiedSysmem ? NVMTL_GPFIFO_FLAG_SYNC : 0u;
            *outHasEntry = YES;
        }
        return YES;
    }

    if (usedGraphicsEngine) {
        __atomic_store_n(&_hasUsedGraphicsEngine, YES, __ATOMIC_RELEASE);
    }
    const BOOL isComputeOnly = !__atomic_load_n(&_hasUsedGraphicsEngine, __ATOMIC_ACQUIRE);
    if (outIsComputeOnly) {
        *outIsComputeOnly = isComputeOnly;
    }

    NVMTLSlmAllocation slm = [self ensureSlmForBytesPerLane:slmBytesPerLane crsBytesPerWarp:crsBytesPerWarp];
    if (!slm.valid && (slmBytesPerLane > 0u || crsBytesPerWarp > 0u)) {
        return NO;
    }

    BOOL &chInit = isComputeOnly ? _computeChannelInitialized : _channelInitialized;
    uint64_t &chResetGen = isComputeOnly ? _computeChannelResetGen : _channelResetGen;
    uint64_t &shCacheGen = isComputeOnly ? _computeShaderCacheGen : _shaderCacheGen;
    uint64_t &ticCacheGen = isComputeOnly ? _computeTicCacheGen : _ticCacheGen;
    uint64_t &tscCacheGen = isComputeOnly ? _computeTscCacheGen : _tscCacheGen;
    uint64_t &syncDescSeq = isComputeOnly ? _computeSyncedDescSeq : _syncedDescSeq;
    uint64_t &bSlmVa = isComputeOnly ? _boundComputeSlmGpuVa : _boundSlmGpuVa;
    uint64_t &bSlmSize = isComputeOnly ? _boundComputeSlmSizeBytes : _boundSlmSizeBytes;
    uint64_t &bSlmPerTpc = isComputeOnly ? _boundComputeSlmBytesPerTpc : _boundSlmBytesPerTpc;
    uint32_t &bSlmPerWarp = isComputeOnly ? _boundComputeSlmBytesPerWarp : _boundSlmBytesPerWarp;

    const uint64_t devResetGen = _nvDevice.liveChannelResetGeneration;
    const uint64_t devShaderGen = _nvDevice.shaderSlabGeneration;
    const uint64_t devTicGen = _nvDevice.ticPoolGeneration;
    const uint64_t devTscGen = _nvDevice.tscPoolGeneration;
    const BOOL needInit = (!chInit || chResetGen != devResetGen);
    const BOOL needIcache = (needInit || shCacheGen != devShaderGen);
    BOOL needTic = (needInit || ticCacheGen != devTicGen);
    BOOL needTsc = (needInit || tscCacheGen != devTscGen);
    const BOOL needSlm = (!needInit &&
                          slm.valid &&
                          (bSlmVa != slm.gpuVa ||
                           bSlmSize < slm.sizeBytes ||
                           bSlmPerTpc < slm.bytesPerTpc ||
                           bSlmPerWarp < slm.bytesPerWarp));

    std::vector<NVMTLDescCopySpan> descSpans;
    uint64_t newDescSeq = syncDescSeq;
    BOOL touchedTic = NO;
    BOOL touchedTsc = NO;
    [_nvDevice collectDescCopySpansSinceSeq:(needInit ? 0u : syncDescSeq)
                                   outSpans:&descSpans
                                  outNewSeq:&newDescSeq
                              outTouchedTic:&touchedTic
                              outTouchedTsc:&touchedTsc];
    // 32-byte TIC/TSC entries share 128-byte THC/TSC cache lines; invalidate without WFI when uploading new entries.
    if (touchedTic)
        needTic = YES;
    if (touchedTsc)
        needTsc = YES;

    if (needInit) {
        const bool initOk = isComputeOnly ? nvmtl_emit_compute_channel_init(_nvDevice.hwInfo,
                                                                            &prologue,
                                                                            _nvDevice.ticPoolGpuVa,
                                                                            _nvDevice.ticPoolCapacity,
                                                                            _nvDevice.tscPoolGpuVa,
                                                                            _nvDevice.tscPoolCapacity,
                                                                            0u,
                                                                            0u)
                                          : nvmtl_emit_channel_init(_nvDevice.hwInfo,
                                                                    &prologue,
                                                                    _nvDevice.ticPoolGpuVa,
                                                                    _nvDevice.ticPoolCapacity,
                                                                    _nvDevice.tscPoolGpuVa,
                                                                    _nvDevice.tscPoolCapacity,
                                                                    _nvDevice.zeroPageGpuVa,
                                                                    _nvDevice.drawCb0GpuVa,
                                                                    0u,
                                                                    0u);
        if (!initOk) {
            return NO;
        }
        if (slm.valid) {
            const bool slmOk =
                isComputeOnly
                    ? nvmtl_emit_slm_state_compute(
                          _nvDevice.hwInfo, &prologue, slm.gpuVa, slm.sizeBytes, slm.bytesPerTpc)
                    : nvmtl_emit_slm_state(
                          _nvDevice.hwInfo, &prologue, slm.gpuVa, slm.sizeBytes, slm.bytesPerTpc, slm.bytesPerWarp);
            if (!slmOk) {
                return NO;
            }
        }
    } else if (needSlm) {
        const bool slmOk =
            isComputeOnly
                ? nvmtl_emit_slm_state_compute(_nvDevice.hwInfo, &prologue, slm.gpuVa, slm.sizeBytes, slm.bytesPerTpc)
                : nvmtl_emit_slm_state(
                      _nvDevice.hwInfo, &prologue, slm.gpuVa, slm.sizeBytes, slm.bytesPerTpc, slm.bytesPerWarp);
        if (!slmOk) {
            return NO;
        }
    }

    if (!descSpans.empty()) {
        const uint64_t descSrcBase = _nvDevice.descShadowGpuVa;
        const uint64_t descDstBase = _nvDevice.descVramGpuVa;
        for (const auto &s : descSpans) {
            if (!nvmtl_emit_copy_buffer(
                    _nvDevice.hwInfo, &prologue, descSrcBase + s.offset, descDstBase + s.offset, s.size)) {
                return NO;
            }
        }
        if (!nvmtl_emit_copy_barrier(_nvDevice.hwInfo, &prologue)) {
            return NO;
        }
        if (!_nvDevice.descUsesBar1 &&
            (!_nvDevice.hasUncachedWcSysmem || !_nvDevice.descShadowBuffer.isWriteCombinedSysmem)) {
            copiedSysmem = YES;
        }
    }

    if (swcCmdBuf) {
        BOOL swcCopied = NO;
        if (![swcCmdBuf emitSwcPrologueUploadsIntoPushBuf:&prologue
                                            isComputeOnly:isComputeOnly
                                              isAsyncCopy:NO
                                          outCopiedSysmem:&swcCopied]) {
            return NO;
        }
        if (swcCopied) {
            copiedSysmem = YES;
        }
    }

    // Invalidate SKED and SM L1 data/const/texture caches without WFI on compute/render CB prologues
    // so back-to-back VRAM CBs, WC sysmem updates, and reused QMD/CB0 slots never read stale lines.
    const bool invalSked = true;
    const bool invalData = true;
    const bool invalConst = true;
    const bool proOk =
        isComputeOnly
            ? nvmtl_emit_cb_prologue_compute(
                  _nvDevice.hwInfo, &prologue, invalSked, invalData, invalConst, needIcache, needTic, needTsc)
            : nvmtl_emit_cb_prologue(
                  _nvDevice.hwInfo, &prologue, invalSked, invalData, invalConst, needIcache, needTic, needTsc);
    if (!proOk || prologue.overflowed) {
        return NO;
    }

    if (needInit) {
        __atomic_store_n(&chInit, YES, __ATOMIC_RELEASE);
        __atomic_store_n(&chResetGen, devResetGen, __ATOMIC_RELEASE);
        if (slm.valid) {
            bSlmVa = slm.gpuVa;
            bSlmSize = slm.sizeBytes;
            bSlmPerTpc = slm.bytesPerTpc;
            bSlmPerWarp = slm.bytesPerWarp;
        } else {
            bSlmVa = 0u;
            bSlmSize = 0u;
            bSlmPerTpc = 0u;
            bSlmPerWarp = 0u;
        }
    } else if (needSlm) {
        bSlmVa = slm.gpuVa;
        bSlmSize = slm.sizeBytes;
        bSlmPerTpc = slm.bytesPerTpc;
        bSlmPerWarp = slm.bytesPerWarp;
    }
    shCacheGen = devShaderGen;
    ticCacheGen = devTicGen;
    tscCacheGen = devTscGen;
    __atomic_store_n(&syncDescSeq, newDescSeq, __ATOMIC_RELEASE);
    if (outCopiedSysmem) {
        *outCopiedSysmem = copiedSysmem;
    }

    size_t dw = nvmtl_push_dwords(&prologue);
    if (dw > 0u) {
        outEntry->gpu_va = slice.gpuVa;
        outEntry->dword_count = static_cast<uint32_t>(dw);
        // Kernel prologue already executes L2_SYSMEM_INVALIDATE in PFIFO order; avoid redundant
        // GPFIFO SYNC_WAIT pipeline drains on every sysmem-reading WindowServer command buffer.
        (void)needSysmemRead;
        outEntry->flags = copiedSysmem ? NVMTL_GPFIFO_FLAG_SYNC : 0u;
        *outHasEntry = YES;
    }
    return YES;
}

- (void)submitCommandBuffers:(const id<MTLCommandBuffer> _Nonnull *_Nonnull)commandBuffers count:(NSUInteger)count {
    std::lock_guard<std::mutex> lock(_queueLock);
    for (NSUInteger i = 0u; i < count; ++i) {
        id cb = nvmtlUnwrapProxy(commandBuffers[i]);
        if (cb && [cb isKindOfClass:[NVMTLCommandBuffer class]]) {
            NVMTLCommandBuffer *nvCb = static_cast<NVMTLCommandBuffer *>(cb);
            (void)[nvCb prepareForHardwareSubmissionLockedOnQueue:self];
        }
    }
    if (count > 0u) {
        [super submitCommandBuffers:commandBuffers count:count];
    }
}

- (nullable id<MTLCommandBuffer>)commandBuffer {
    return static_cast<id<MTLCommandBuffer>>([[NVMTLCommandBuffer alloc] initWithQueue:self
                                                                    retainedReferences:YES
                                                                  synchronousDebugMode:NO]);
}

- (nullable id<MTLCommandBuffer>)commandBufferWithUnretainedReferences {
    return static_cast<id<MTLCommandBuffer>>([[NVMTLCommandBuffer alloc] initWithQueue:self
                                                                    retainedReferences:NO
                                                                  synchronousDebugMode:NO]);
}

- (nullable id<MTLCommandBuffer>)commandBufferWithDescriptor:(MTLCommandBufferDescriptor *)descriptor {
    BOOL retained = descriptor ? descriptor.retainedReferences : YES;
    return static_cast<id<MTLCommandBuffer>>([[NVMTLCommandBuffer alloc] initWithQueue:self
                                                                    retainedReferences:retained
                                                                  synchronousDebugMode:NO]);
}

@end

enum class NVMTLEncoderKind : uint8_t {
    None = 0,
    Render,
    Compute,
    Blit,
};

struct NVMTLTrackedResSlot {
    const void *ptr;
    uint8_t access;
};

static constexpr uint32_t kNVMTLTrackedResCacheSize = 64u;
static constexpr uint32_t kNVMTLPendingRenderRtMax = 64u;

struct NVMTLRenderRtRange {
    uint64_t start;
    uint64_t end;
    uint64_t attVa;
    uint32_t attFormat;
    uint16_t attMip;
    uint16_t attSlice;
    uint8_t attSlot;
    uint8_t attComp;
};

struct NVMTLSwcTrackedBuf {
    NVMTLBuffer *__unsafe_unretained buf;
    uint8_t access;
    bool pendingDownload;
    bool didDownload;
    bool countedWrite;
    uint64_t writeSeq;
};

@implementation NVMTLCommandBuffer {
    NVMTLDevice *_nvDevice;
    NVMTLCommandQueue *_nvQueue;
    BOOL _retainedRefs;
    BOOL _segmentActive;
    BOOL _hasEncodedWork;
    BOOL _usedComputeOrRender;
    BOOL _usedNonCopyEngine;
    BOOL _usedGraphicsEngine;
    BOOL _needSysmemRead;
    BOOL _needSysmemWrite;
    BOOL _pbOverflowError;
    BOOL _computePipelineError;
    NSString *_replayErrorMessage;
    BOOL _hasBindlessOrUnknownWrite;
    std::atomic<bool> _hadExternalEventSignal;
    NVMTLEncoderKind _lastEncoderKind;
    std::mutex _releaseLock;
    BOOL _resourcesReleased;
    std::atomic<bool> _countedInFlight;
    NSMutableArray *_retainedObjects;
    NSMutableArray<NVMTLResidencySet *> *_cbResidencySets;
    BOOL _trackedResidencySets;
    NSMutableArray<NVMTLBuffer *> *_transientSlabs;
    uint8_t *_curSlabCpu;
    uint64_t _curSlabGpu;
    size_t _curSlabCap;
    size_t _curSlabCursor;
    NVMTLGpuSlabAlloc _pushSlab;
    NVMTLGpuSlabAlloc _prologueSlice;
    std::vector<size_t> _gpfifoPacketByteOffsets;
    NVMTLPushBuf _pb;
    size_t _flushedDwords;
    std::vector<NVMTLGpfifoWireEntry> _pendingGpfifo;
    std::vector<uint32_t> _deferredFreeTicSlots;
    std::vector<uint32_t> _deferredFreeTscSlots;
    uint32_t _reqSlmBytesPerLane;
    uint32_t _reqCrsBytesPerWarp;
    NVMTLComputeHazardState _computeHazardState;
    NVMTLRenderRtRange _pendingRenderRtRanges[kNVMTLPendingRenderRtMax];
    uint32_t _pendingRenderRtCount;
    BOOL _pendingRenderHazardAll;
    uint32_t _lastBoundColorCount;
    BOOL _renderPassSkipCacheInval;
    uint64_t _blitByteVolume;
    NVMTLTrackedResSlot _trackedResCache[kNVMTLTrackedResCacheSize];
    std::vector<NVMTLSwcTrackedBuf> _swcTracked;
    std::vector<__unsafe_unretained NVMTLBuffer *> _managedDirtyTracked;
    std::vector<__unsafe_unretained NVMTLBuffer *> _managedWatched;
    NSMutableArray<NVMTLBuffer *> *_swcRetained;
}

- (NVMTLDevice *)nvDevice {
    return _nvDevice;
}
- (NVMTLCommandQueue *)nvQueue {
    return _nvQueue;
}
- (BOOL)needSysmemWrite {
    return _needSysmemWrite;
}
- (NVMTLPushBuf *)pushBuffer {
    if (!_pb.base) {
        [self allocateFreshPushSlab];
    }
    return &_pb;
}
- (void)markNeedsSysmemWrite {
    _needSysmemWrite = YES;
}
- (void)markComputePipelineError {
    _computePipelineError = YES;
}
- (void)markPushBufferError {
    _pbOverflowError = YES;
}
- (void)markReplayError:(NSString *)message {
    if (!_replayErrorMessage) {
        _replayErrorMessage = message ? [message copy] : @"Metal 4 command replay error";
    }
}
- (void)markHasBindlessOrUnknownWrite {
    _hasBindlessOrUnknownWrite = YES;
}
- (void)markSignaledExternalEvent {
    _hadExternalEventSignal.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> lock(_releaseLock);
    for (const auto &entry : _swcTracked) {
        if (!entry.buf || (entry.access & kNVMTLResAccessWrite) == 0u) {
            continue;
        }
        NVMTLSharedVramState *st = entry.buf.swcState;
        if (!st) {
            continue;
        }
        std::lock_guard<std::mutex> g(st->lock);
        st->vramValid = false;
    }
}
- (void)deferFreeTscSlot:(uint32_t)slot {
    if (slot != 0u) {
        std::lock_guard<std::mutex> lock(_releaseLock);
        if (!_resourcesReleased) {
            _deferredFreeTscSlots.push_back(slot);
        }
    }
}
- (void)markUsedNonCopyEngine {
    _usedNonCopyEngine = YES;
    _usedComputeOrRender = YES;
}
- (void)markUsedGraphicsEngine {
    _usedGraphicsEngine = YES;
    _usedNonCopyEngine = YES;
    _usedComputeOrRender = YES;
}
- (NVMTLComputeHazardState *)computeHazardState {
    return &_computeHazardState;
}
- (void)resetComputeHazardState {
    _computeHazardState.resetAll();
}
- (void)recordRenderWrittenVa:(uint64_t)va
                         size:(uint64_t)size
                        attVa:(uint64_t)attVa
                       format:(uint32_t)format
                          mip:(uint32_t)mip
                        slice:(uint32_t)slice
                         slot:(uint8_t)slot
                   compressed:(BOOL)compressed {
    if (va == 0u || _pendingRenderHazardAll) {
        return;
    }
    const uint64_t span = size ? size : 1ull;
    const uint64_t end = (UINT64_MAX - va >= span) ? (va + span) : UINT64_MAX;
    const uint16_t mip16 = static_cast<uint16_t>(mip);
    const uint16_t slice16 = static_cast<uint16_t>(slice);
    const uint8_t comp8 = compressed ? 1u : 0u;
    for (uint32_t i = 0u; i < _pendingRenderRtCount; ++i) {
        const NVMTLRenderRtRange &r = _pendingRenderRtRanges[i];
        if (r.start == va && r.end == end && r.attVa == attVa && r.attFormat == format && r.attMip == mip16 &&
            r.attSlice == slice16 && r.attSlot == slot && r.attComp == comp8) {
            return;
        }
    }
    if (_pendingRenderRtCount < kNVMTLPendingRenderRtMax) {
        _pendingRenderRtRanges[_pendingRenderRtCount++] = {va, end, attVa, format, mip16, slice16, slot, comp8};
    } else {
        _pendingRenderHazardAll = YES;
    }
}
- (void)markPendingRenderHazardAll {
    _pendingRenderHazardAll = YES;
}
- (void)resetPendingRenderHazards {
    _pendingRenderRtCount = 0u;
    _pendingRenderHazardAll = NO;
}
- (BOOL)flushPendingRenderHazardForAttachmentVa:(uint64_t)va
                                           size:(uint64_t)size
                                          attVa:(uint64_t)attVa
                                         format:(uint32_t)format
                                            mip:(uint32_t)mip
                                          slice:(uint32_t)slice
                                           slot:(uint8_t)slot
                                     compressed:(BOOL)compressed
                                        pushBuf:(nullable NVMTLPushBuf *)pb {
    if (va == 0u || (!_pendingRenderHazardAll && _pendingRenderRtCount == 0u)) {
        return NO;
    }
    bool needFlush = _pendingRenderHazardAll ? true : false;
    if (!needFlush) {
        const uint64_t span = size ? size : 1ull;
        const uint64_t end = (UINT64_MAX - va >= span) ? (va + span) : UINT64_MAX;
        const uint16_t mip16 = static_cast<uint16_t>(mip);
        const uint16_t slice16 = static_cast<uint16_t>(slice);
        const uint8_t comp8 = compressed ? 1u : 0u;
        for (uint32_t i = 0u; i < _pendingRenderRtCount; ++i) {
            const NVMTLRenderRtRange &r = _pendingRenderRtRanges[i];
            if (va < r.end && end > r.start) {
                const bool exactSameTarget = (r.start == va && r.end == end && r.attVa == attVa &&
                                              r.attFormat == format && r.attMip == mip16 && r.attSlice == slice16 &&
                                              r.attSlot == slot && r.attComp == comp8);
                if (!exactSameTarget) {
                    needFlush = true;
                    break;
                }
            }
        }
    }
    if (!needFlush) {
        return NO;
    }
    NVMTLPushBuf *targetPb = pb ? pb : [self ensurePushSpaceDwords:16u];
    nvmtl_emit_render_stage_barrier(
        _nvDevice.hwInfo, targetPb, NVMTL_STAGE_BIT_FRAGMENT, NVMTL_STAGE_BIT_VERTEX | NVMTL_STAGE_BIT_FRAGMENT);
    _pendingRenderRtCount = 0u;
    _pendingRenderHazardAll = NO;
    return YES;
}
- (BOOL)flushPendingRenderHazardForVa:(uint64_t)va size:(uint64_t)size pushBuf:(nullable NVMTLPushBuf *)pb {
    if (va == 0u || (!_pendingRenderHazardAll && _pendingRenderRtCount == 0u)) {
        return NO;
    }
    const bool fullHazard = _pendingRenderHazardAll ? true : false;
    bool hit = fullHazard;
    if (!hit) {
        const uint64_t span = size ? size : 1ull;
        const uint64_t end = (UINT64_MAX - va >= span) ? (va + span) : UINT64_MAX;
        for (uint32_t i = 0u; i < _pendingRenderRtCount; ++i) {
            if (va < _pendingRenderRtRanges[i].end && end > _pendingRenderRtRanges[i].start) {
                hit = true;
                break;
            }
        }
    }
    if (!hit) {
        return NO;
    }
    NVMTLPushBuf *targetPb = pb ? pb : [self ensurePushSpaceDwords:16u];
    if (fullHazard) {
        nvmtl_emit_render_stage_barrier(
            _nvDevice.hwInfo, targetPb, NVMTL_STAGE_BIT_FRAGMENT, NVMTL_STAGE_BIT_VERTEX | NVMTL_STAGE_BIT_FRAGMENT);
    } else {
        nvmtl_emit_rop_to_tex_barrier(_nvDevice.hwInfo, targetPb);
    }
    _pendingRenderRtCount = 0u;
    _pendingRenderHazardAll = NO;
    return YES;
}
- (BOOL)flushAllPendingRenderHazardsOnPushBuf:(nullable NVMTLPushBuf *)pb {
    if (!_pendingRenderHazardAll && _pendingRenderRtCount == 0u) {
        return NO;
    }
    NVMTLPushBuf *targetPb = pb ? pb : [self ensurePushSpaceDwords:16u];
    nvmtl_emit_render_stage_barrier(
        _nvDevice.hwInfo, targetPb, NVMTL_STAGE_BIT_FRAGMENT, NVMTL_STAGE_BIT_VERTEX | NVMTL_STAGE_BIT_FRAGMENT);
    _pendingRenderRtCount = 0u;
    _pendingRenderHazardAll = NO;
    return YES;
}
- (uint32_t)lastBoundColorCount {
    return _lastBoundColorCount;
}
- (void)setLastBoundColorCount:(uint32_t)count {
    _lastBoundColorCount = count > NVMTL_MAX_COLOR_TARGETS ? NVMTL_MAX_COLOR_TARGETS : count;
}
- (BOOL)consumeRenderPassSkipCacheInvalidate {
    const BOOL skip = _renderPassSkipCacheInval;
    _renderPassSkipCacheInval = NO;
    return skip;
}
- (void)addBlitBytes:(uint64_t)bytes {
    if (UINT64_MAX - _blitByteVolume < bytes) {
        _blitByteVolume = UINT64_MAX;
    } else {
        _blitByteVolume += bytes;
    }
}

- (void)useResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0)) {
    id unwrapped = nvmtlUnwrapProxy(residencySet);
    if (!unwrapped || ![unwrapped isKindOfClass:[NVMTLResidencySet class]]) {
        return;
    }
    if (!_cbResidencySets) {
        _cbResidencySets = [[NSMutableArray alloc] initWithCapacity:4];
    }
    [_cbResidencySets addObject:static_cast<NVMTLResidencySet *>(unwrapped)];
}

- (void)useResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                   count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    if (!residencySets || count == 0u) {
        return;
    }
    if (!_cbResidencySets) {
        _cbResidencySets = [[NSMutableArray alloc] initWithCapacity:count];
    }
    for (NSUInteger i = 0u; i < count; ++i) {
        id unwrapped = nvmtlUnwrapProxy(residencySets[i]);
        if (unwrapped && [unwrapped isKindOfClass:[NVMTLResidencySet class]]) {
            [_cbResidencySets addObject:static_cast<NVMTLResidencySet *>(unwrapped)];
        }
    }
}

- (void)useInternalResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0)) {
    [self useResidencySet:residencySet];
}
- (void)useInternalResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                           count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    [self useResidencySets:residencySets count:count];
}

- (NVMTLPushBuf *)ensurePushSpaceDwords:(size_t)needDwords {
    if (!_pb.base || _pb.overflowed || static_cast<size_t>(_pb.limit - _pb.cur) < needDwords) {
        [self flushPushBufferToGpfifoWithSync:NO];
        if (!_pb.base || _pb.overflowed || static_cast<size_t>(_pb.limit - _pb.cur) < needDwords) {
            [self allocateFreshPushSlab];
        }
    }
    return &_pb;
}

- (void)allocateFreshPushSlab {
    const NSUInteger slabCount = _transientSlabs.count;
    const size_t pushBytes = (slabCount >= 2u)   ? kCmdBufPushBytesLarge
                             : (slabCount >= 1u) ? kCmdBufPushBytesMid
                                                 : kCmdBufPushBytes;
    _pushSlab = [self allocTransientBytes:pushBytes align:256u];
    _flushedDwords = 0u;
    if (_pushSlab.valid && _pushSlab.cpuPtr && _pushSlab.gpuVa != 0u) {
        nvmtl_push_init(
            &_pb, static_cast<uint32_t *>(_pushSlab.cpuPtr), _pushSlab.size / sizeof(uint32_t), _pushSlab.gpuVa);
    } else {
        _pbOverflowError = YES;
        nvmtl_push_init(&_pb, nullptr, 0u, 0u);
    }
}

- (nullable instancetype)initWithQueue:(NVMTLCommandQueue *)queue
                    retainedReferences:(BOOL)retainedReferences
                  synchronousDebugMode:(BOOL)synchronousDebugMode {
    if (!queue) {
        return nil;
    }
    self = [super initWithQueue:queue retainedReferences:retainedReferences synchronousDebugMode:synchronousDebugMode];
    if (!self) {
        return nil;
    }

    _nvQueue = queue;
    _nvDevice = queue.nvDevice;
    _retainedRefs = retainedReferences;
    if (_retainedRefs) {
        _retainedObjects = [[NSMutableArray alloc] initWithCapacity:32];
    }
    _transientSlabs = [[NSMutableArray alloc] initWithCapacity:4];
    _curSlabCpu = nullptr;
    _curSlabGpu = 0u;
    _curSlabCap = 0u;
    _curSlabCursor = 0u;
    _reqSlmBytesPerLane = 0u;
    _reqCrsBytesPerWarp = 0u;
    _resourcesReleased = NO;
    _countedInFlight.store(false, std::memory_order_relaxed);
    _usedNonCopyEngine = NO;
    _usedGraphicsEngine = NO;
    _trackedResidencySets = NO;
    _needSysmemRead = NO;
    _needSysmemWrite = NO;
    _pbOverflowError = NO;
    _computePipelineError = NO;
    _replayErrorMessage = nil;
    _hasBindlessOrUnknownWrite = NO;
    _hadExternalEventSignal.store(false, std::memory_order_relaxed);
    _pendingRenderRtCount = 0u;
    _pendingRenderHazardAll = NO;
    _lastBoundColorCount = NVMTL_MAX_COLOR_TARGETS;
    _renderPassSkipCacheInval = NO;
    _blitByteVolume = 0u;
    memset(_trackedResCache, 0, sizeof(_trackedResCache));

    return self;
}

- (void)completeSwcDownloadsWithError:(BOOL)hasError {
    std::vector<NVMTLSwcTrackedBuf> done;
    NSMutableArray<NVMTLBuffer *> *retained = nil;
    {
        std::lock_guard<std::mutex> lock(_releaseLock);
        if (_swcTracked.empty() && _managedDirtyTracked.empty() && _managedWatched.empty() && !_swcRetained) {
            return;
        }
        done.swap(_swcTracked);
        _managedDirtyTracked.clear();
        _managedWatched.clear();
        retained = _swcRetained;
        _swcRetained = nil;
    }
    for (const auto &entry : done) {
        if (!entry.countedWrite || !entry.buf) {
            continue;
        }
        NVMTLSharedVramState *st = entry.buf.swcState;
        if (!st) {
            continue;
        }
        std::lock_guard<std::mutex> g(st->lock);
        if (st->inflightWriteCbs > 0u) {
            st->inflightWriteCbs--;
        }
        const bool skipRetake = hasError || _hadExternalEventSignal.load(std::memory_order_acquire);
        if (skipRetake) {
            if (st->writeSeq == entry.writeSeq || hasError) {
                st->vramValid = false;
            }
        } else if (st->inflightWriteCbs == 0u) {
            st->retakeLocked([entry.buf contents]);
        }
    }
    [retained removeAllObjects];
    retained = nil;
}

- (void)promoteLateDirtyManagedBuffers {
    if (_managedWatched.empty()) {
        return;
    }
    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    for (NVMTLBuffer *buf : _managedWatched) {
        if (!buf || !buf.managedState || !buf.managedState->hasPending.load(std::memory_order_acquire)) {
            continue;
        }
        bool found = false;
        for (NVMTLBuffer *m : _managedDirtyTracked) {
            if (m == buf) {
                found = true;
                break;
            }
        }
        if (!found) {
            if (storage) {
                [self ensureSegmentBegunWithStorage:storage];
                [self addResourceToActiveSegment:buf storage:storage access:kNVMTLResAccessRead];
            }
            if (!_retainedRefs) {
                if (!_swcRetained) {
                    _swcRetained = [[NSMutableArray alloc] initWithCapacity:8u];
                }
                [_swcRetained addObject:buf];
            }
            _managedDirtyTracked.push_back(buf);
        }
    }
    _managedWatched.clear();
}

- (void)trackManagedSysmemWrite:(NVMTLBuffer *)buffer {
    if (!buffer) {
        return;
    }
    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    if (storage) {
        [self ensureSegmentBegunWithStorage:storage];
        [self addResourceToActiveSegment:buffer storage:storage access:kNVMTLResAccessWrite];
    }
    if (!_retainedRefs) {
        if (!_swcRetained) {
            _swcRetained = [[NSMutableArray alloc] initWithCapacity:8u];
        }
        [_swcRetained addObject:buffer];
    }
    _needSysmemWrite = YES;
}

- (BOOL)emitSwcPrologueUploadsIntoPushBuf:(NVMTLPushBuf *)pb
                            isComputeOnly:(BOOL)isComputeOnly
                              isAsyncCopy:(BOOL)isAsyncCopy
                          outCopiedSysmem:(BOOL *)outCopiedSysmem {
    if (outCopiedSysmem) {
        *outCopiedSysmem = NO;
    }
    if (!pb || (_swcTracked.empty() && _managedDirtyTracked.empty())) {
        return YES;
    }
    bool anyVramTouched = false;
    bool anyCopiedSysmem = false;
    bool emittedPreCopyWfi = false;
    auto ensurePreCopyWfi = [&]() -> bool {
        if (isAsyncCopy || emittedPreCopyWfi) {
            return true;
        }
        // Drain prior 3D/Compute readers before SUBC_COPY overwrites SWC/Managed VRAM working copies.
        if (!nvmtl_emit_wfi_before_copy(_nvDevice.hwInfo, pb, isComputeOnly ? true : false)) {
            return false;
        }
        emittedPreCopyWfi = true;
        return true;
    };
    for (auto &entry : _swcTracked) {
        NVMTLBuffer *buf = entry.buf;
        if (!buf) {
            continue;
        }
        NVMTLBuffer *vram = buf.swcVramCopy;
        NVMTLSharedVramState *st = buf.swcState;
        if (!vram || !st) {
            continue;
        }
        const uint64_t sysVa = buf.sysmemGpuAddress;
        const uint64_t vramVa = [vram gpuAddress];
        const void *host = [buf contents];
        if (!sysVa || !vramVa || !host) {
            continue;
        }
        std::lock_guard<std::mutex> g(st->lock);
        const bool skipUpload = (st->inflightWriteCbs > 0u && st->vramValid);
        if (!skipUpload) {
            const size_t totalDw = (pb->limit > pb->cur) ? static_cast<size_t>(pb->limit - pb->cur) : 0u;
            const size_t remDw = (totalDw > 56u) ? (totalDw - 56u) : 0u;
            const size_t availCopies = remDw / 16u;
            const size_t maxR = (availCopies >= 4u) ? std::min<size_t>(kNVMTLSwcMaxRanges, availCopies) : 1u;
            NVMTLSwcRange ranges[kNVMTLSwcMaxRanges];
            const size_t n = st->collectDirtyRangesLocked(host, ranges, maxR);
            for (size_t i = 0u; i < n; ++i) {
                const size_t len = ranges[i].hi - ranges[i].lo;
                if (len == 0u) {
                    continue;
                }
                if (!ensurePreCopyWfi() ||
                    !nvmtl_emit_copy_buffer(_nvDevice.hwInfo, pb, sysVa + ranges[i].lo, vramVa + ranges[i].lo, len)) {
                    st->vramValid = false;
                    return NO;
                }
                anyVramTouched = true;
                anyCopiedSysmem = true;
            }
        }
        if (entry.didDownload && !entry.countedWrite) {
            st->inflightWriteCbs++;
            st->writeSeq++;
            entry.writeSeq = st->writeSeq;
            entry.countedWrite = true;
        }
    }
    for (NVMTLBuffer *buf : _managedDirtyTracked) {
        if (!buf) {
            continue;
        }
        NVMTLBuffer *vram = buf.managedVramCopy;
        NVMTLManagedDirtyState *st = buf.managedState;
        if (!vram || !st) {
            continue;
        }
        const uint64_t sysVa = buf.sysmemGpuAddress;
        const uint64_t vramVa = [vram gpuAddress];
        const uint64_t bufLen = static_cast<uint64_t>([buf length]);
        if (!sysVa || !vramVa || bufLen == 0u) {
            continue;
        }
        const size_t totalDw = (pb->limit > pb->cur) ? static_cast<size_t>(pb->limit - pb->cur) : 0u;
        const size_t remDw = (totalDw > 72u) ? (totalDw - 72u) : 0u;
        const size_t availCopies = remDw / 16u;
        const size_t maxR = (availCopies >= 4u) ? std::min<size_t>(kNVMTLSwcMaxRanges, availCopies) : 1u;
        NVMTLSwcRange ranges[kNVMTLSwcMaxRanges];
        bool needZeroFill = false;
        const size_t n = st->takeDirtyRanges(ranges, maxR, &needZeroFill);
        if (needZeroFill) {
            if (!ensurePreCopyWfi() || !nvmtl_emit_fill_buffer(_nvDevice.hwInfo, pb, vramVa, bufLen, 0u)) {
                st->restoreDirtyRanges(ranges, n, true);
                return NO;
            }
            anyVramTouched = true;
            if (n > 0u && !nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb)) {
                st->restoreDirtyRanges(ranges, n, false);
                return NO;
            }
        }
        for (size_t i = 0u; i < n; ++i) {
            const size_t len = ranges[i].hi - ranges[i].lo;
            if (len == 0u) {
                continue;
            }
            if (!ensurePreCopyWfi() ||
                !nvmtl_emit_copy_buffer(_nvDevice.hwInfo, pb, sysVa + ranges[i].lo, vramVa + ranges[i].lo, len)) {
                st->restoreDirtyRanges(&ranges[i], n - i, false);
                return NO;
            }
            anyVramTouched = true;
            anyCopiedSysmem = true;
        }
    }
    if (anyVramTouched) {
        if (!nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb)) {
            return NO;
        }
        if (anyCopiedSysmem && outCopiedSysmem) {
            *outCopiedSysmem = YES;
        }
    }
    return YES;
}

- (void)emitSwcEpilogueDownloads {
    if (!_hasEncodedWork || _swcTracked.empty()) {
        return;
    }
    bool anyWrite = false;
    for (const auto &entry : _swcTracked) {
        if ((entry.access & kNVMTLResAccessWrite) != 0u && entry.pendingDownload && entry.buf && entry.buf.swcVramCopy) {
            anyWrite = true;
            break;
        }
    }
    if (!anyWrite) {
        return;
    }
    NVMTLPushBuf *pb = [self ensurePushSpaceDwords:32u];
    if (_lastEncoderKind == NVMTLEncoderKind::Blit) {
        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
    } else if (_lastEncoderKind == NVMTLEncoderKind::Compute) {
        nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, true, true, false, false);
    } else {
        nvmtl_emit_barrier(_nvDevice.hwInfo, pb);
    }
    for (auto &entry : _swcTracked) {
        if ((entry.access & kNVMTLResAccessWrite) == 0u || !entry.pendingDownload || !entry.buf) {
            continue;
        }
        NVMTLBuffer *vram = entry.buf.swcVramCopy;
        if (!vram) {
            continue;
        }
        const uint64_t vramVa = [vram gpuAddress];
        const uint64_t sysVa = entry.buf.sysmemGpuAddress;
        const uint64_t len = static_cast<uint64_t>([entry.buf length]);
        if (vramVa && sysVa && len > 0u) {
            pb = [self ensurePushSpaceDwords:24u];
            nvmtl_emit_copy_buffer(_nvDevice.hwInfo, pb, vramVa, sysVa, len);
            entry.didDownload = true;
            _needSysmemWrite = YES;
        }
        entry.pendingDownload = false;
    }
    nvmtl_emit_copy_barrier(_nvDevice.hwInfo, [self ensurePushSpaceDwords:16u]);
    _computeHazardState.resetAll();
}

- (void)releaseTransientAndRetainedResources {
    [self completeSwcDownloadsWithError:YES];
    NSMutableArray<NVMTLBuffer *> *slabs = nil;
    std::vector<uint32_t> tics;
    std::vector<uint32_t> tscs;
    NSMutableArray *retained = nil;
    NSMutableArray *resSets = nil;
    NVMTLDevice *dev = nil;
    {
        std::lock_guard<std::mutex> lock(_releaseLock);
        if (_resourcesReleased) {
            return;
        }
        _resourcesReleased = YES;
        dev = _nvDevice;
        slabs = _transientSlabs;
        _transientSlabs = nil;
        tics.swap(_deferredFreeTicSlots);
        tscs.swap(_deferredFreeTscSlots);
        retained = _retainedObjects;
        _retainedObjects = nil;
        resSets = _cbResidencySets;
        _cbResidencySets = nil;
        _pendingGpfifo.clear();
        _gpfifoPacketByteOffsets.clear();
        _curSlabCpu = nullptr;
        _curSlabGpu = 0u;
        _curSlabCap = 0u;
        _curSlabCursor = 0u;
        memset(_trackedResCache, 0, sizeof(_trackedResCache));
    }
    // Drain collections explicitly outside _releaseLock so tracked GPU resources are freed immediately
    // even if a container is retained by an outer autoreleasepool.
    [retained removeAllObjects];
    retained = nil;
    [resSets removeAllObjects];
    resSets = nil;
    if (dev) {
        if (slabs.count > 0u) {
            [dev recycleTransientSlabs:slabs];
        }
        for (uint32_t slot : tics) {
            [dev freeTicSlot:slot];
        }
        for (uint32_t slot : tscs) {
            [dev freeTscSlot:slot];
        }
        if (_countedInFlight.exchange(false, std::memory_order_acq_rel)) {
            [dev commandBufferDidComplete];
        }
    }
    [slabs removeAllObjects];
    slabs = nil;
}

- (void)didCompleteWithStartTime:(unsigned long long)startTime
                         endTime:(unsigned long long)endTime
                           error:(nullable NSError *)error {
    // Retake Shared-VRAM page hashes after GPU epilogue copy-back completes, before waking CPU waiters.
    const BOOL anyErr = (error != nil || _pbOverflowError || _computePipelineError || _replayErrorMessage != nil);
    [self completeSwcDownloadsWithError:anyErr];
    // Release retained resources and recycle transient slabs upon GPU completion so completed
    // command buffers parked in an undrained autoreleasepool do not pin VRAM or host RAM.
    [self releaseTransientAndRetainedResources];
    NSError *effError = error;
    if (!effError && _replayErrorMessage) {
        effError = [NSError errorWithDomain:MTLCommandBufferErrorDomain
                                       code:MTLCommandBufferErrorInternal
                                   userInfo:@{NSLocalizedDescriptionKey : _replayErrorMessage}];
    }
    if (!effError && _pbOverflowError) {
        effError = [NSError
            errorWithDomain:MTLCommandBufferErrorDomain
                       code:MTLCommandBufferErrorInternal
                   userInfo:@{NSLocalizedDescriptionKey : @"Command buffer pushbuffer allocation or overflow error"}];
    }
    if (!effError && _computePipelineError) {
        effError =
            [NSError errorWithDomain:MTLCommandBufferErrorDomain
                                code:MTLCommandBufferErrorInternal
                            userInfo:@{NSLocalizedDescriptionKey : @"No valid compute pipeline variant for dispatch"}];
    }
    _computePipelineError = NO;
    _replayErrorMessage = nil;
    [super didCompleteWithStartTime:startTime endTime:endTime error:effError];
}

- (void)dealloc {
    [self releaseTransientAndRetainedResources];
}

- (NVMTLGpuSlabAlloc)allocTransientBytes:(size_t)size align:(size_t)align {
    NVMTLGpuSlabAlloc out {};
    if (size == 0u || !_nvDevice) {
        return out;
    }
    if (align < 16u) {
        align = 16u;
    }

    size_t off = (_curSlabCursor + align - 1u) & ~(align - 1u);
    if (!_curSlabCpu || _curSlabGpu == 0u || off + size > _curSlabCap) {
        // Count the command buffer as active before acquiring a slab so concurrent completions
        // do not drop active CB count to zero and evict the BAR1 slab pool mid-burst.
        if (!_countedInFlight.exchange(true, std::memory_order_acq_rel)) {
            [_nvDevice commandBufferDidCommit];
        }
        const NSUInteger slabCount = _transientSlabs.count;
        size_t reqBytes = size;
        if (slabCount >= 3u && reqBytes < kTransientSlabXLarge) {
            reqBytes = kTransientSlabXLarge;
        } else if (slabCount >= 2u && reqBytes < kTransientSlabLarge) {
            reqBytes = kTransientSlabLarge;
        } else if (slabCount == 1u && reqBytes < kTransientSlabMid) {
            reqBytes = kTransientSlabMid;
        }
        NVMTLBuffer *slab = [_nvDevice acquireTransientSlabMinBytes:reqBytes];
        if (!slab) {
            _pbOverflowError = YES;
            return out;
        }
        const BOOL slabUncached = (slab.isBar1Vram || (_nvDevice.hasUncachedWcSysmem && slab.isWriteCombinedSysmem));
        if (!slabUncached) {
            _needSysmemRead = YES;
        }
        [_transientSlabs addObject:slab];
        if (_segmentActive) {
            MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
            if (storage) {
                [self addResourceToActiveSegment:slab storage:storage access:kNVMTLResAccessRead];
            }
        }
        _curSlabCpu = static_cast<uint8_t *>([slab contents]);
        _curSlabGpu = [slab gpuAddress];
        _curSlabCap = [slab length];
        _curSlabCursor = 0u;
        off = 0u;
    }

    _curSlabCursor = off + size;
    out.gpuVa = _curSlabGpu + off;
    out.cpuPtr = _curSlabCpu + off;
    out.size = size;
    out.valid = true;
    return out;
}

- (void)adoptTransientSlabs:(NSArray<NVMTLBuffer *> *)slabs {
    if (!slabs || slabs.count == 0u) {
        return;
    }
    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    if (storage) {
        [self ensureSegmentBegunWithStorage:storage];
    }
    for (NVMTLBuffer *slab in slabs) {
        if (!slab.isBar1Vram && (!_nvDevice.hasUncachedWcSysmem || !slab.isWriteCombinedSysmem)) {
            _needSysmemRead = YES;
        }
        [_transientSlabs addObject:slab];
        if (storage) {
            [self addResourceToActiveSegment:slab storage:storage access:kNVMTLResAccessRead];
        }
    }
}

- (void)deferFreeTicSlot:(uint32_t)slot {
    if (slot != 0u) {
        _deferredFreeTicSlots.push_back(slot);
    }
}

- (void)ensureSlmForBytesPerLane:(uint32_t)slmBytesPerLane crsBytesPerWarp:(uint32_t)crsBytesPerWarp {
    if (slmBytesPerLane > _reqSlmBytesPerLane) {
        _reqSlmBytesPerLane = slmBytesPerLane;
    }
    if (crsBytesPerWarp > _reqCrsBytesPerWarp) {
        _reqCrsBytesPerWarp = crsBytesPerWarp;
    }
    NVMTLSlmAllocation slm = [_nvQueue ensureSlmForBytesPerLane:_reqSlmBytesPerLane
                                                crsBytesPerWarp:_reqCrsBytesPerWarp];
    if (slm.valid && slm.buffer) {
        MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
        if (storage) {
            [self ensureSegmentBegunWithStorage:storage];
            [self addResourceToActiveSegment:slm.buffer storage:storage access:kNVMTLResAccessWrite];
        }
    }
}

- (void)addResourceToActiveSegment:(nullable id)resource
                           storage:(MTLIOAccelCommandBufferStorage *)storage
                            access:(uint32_t)access {
    if (!resource || !storage) {
        return;
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    NVIOAccelResListAddFn addFn = abi->resourceListAddResourceNoThreshold ? abi->resourceListAddResourceNoThreshold
                                                                          : abi->resourceListAddResource;
    if (!addFn) {
        return;
    }
    void *resInfo = extractResourceInfoPtr(resource);
    if (resInfo) {
        void *resList = reinterpret_cast<uint8_t *>(storage) + kNVMTLStorageResourceListOff;
        // IOAccelResourceFlags: bit 0 = WRITE (0x1), bit 1 = READ (0x2).
        uint32_t usage = access ? (access & 0x3u) : kNVMTLResAccessRead;
        (void)addFn(resList, resInfo, usage);
    }
}

- (void)trackHeap:(nullable id<MTLHeap>)heap access:(uint32_t)access {
    if (!heap) {
        return;
    }
    if (_retainedRefs && _retainedObjects) {
        [_retainedObjects addObject:heap];
    }
    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    if (!storage) {
        return;
    }
    [self ensureSegmentBegunWithStorage:storage];
    if ([heap isKindOfClass:[NVMTLHeap class]]) {
        NVMTLHeap *nvHeap = static_cast<NVMTLHeap *>(heap);
        if (nvHeap.backingResource) {
            [self addResourceToActiveSegment:nvHeap.backingResource storage:storage access:access];
            if (!nvHeap.isVramBacked) {
                if ((access & kNVMTLResAccessRead) &&
                    !(nvHeap.isWriteCombinedSysmem && _nvDevice.hasUncachedWcSysmem)) {
                    _needSysmemRead = YES;
                }
                if (access & kNVMTLResAccessWrite)
                    _needSysmemWrite = YES;
            }
        }
        NSArray<NVMTLTexture *> *extraBackings = [nvHeap depthPteBackingsSnapshot];
        for (NVMTLTexture *bk in extraBackings) {
            [self addResourceToActiveSegment:bk storage:storage access:access];
        }
    }
}

- (void)trackResource:(nullable id)resource access:(uint32_t)access {
    resource = nvmtlUnwrapProxy(resource);
    if (!resource) {
        return;
    }
    const uint8_t reqAcc = static_cast<uint8_t>(access ? (access & 0x3u) : kNVMTLResAccessRead);
    const void *rawPtr = (__bridge const void *)resource;
    const uintptr_t bits = reinterpret_cast<uintptr_t>(rawPtr);
    const uint32_t slot = static_cast<uint32_t>(((bits >> 4) ^ (bits >> 11)) & (kNVMTLTrackedResCacheSize - 1u));
    const bool sameSlotPtr = (_segmentActive && _trackedResCache[slot].ptr == rawPtr);
    if (sameSlotPtr && (_trackedResCache[slot].access & reqAcc) == reqAcc) {
        return;
    }
    const uint8_t mergedAcc = sameSlotPtr ? static_cast<uint8_t>(_trackedResCache[slot].access | reqAcc) : reqAcc;

    if (_retainedRefs && _retainedObjects && !sameSlotPtr) {
        [_retainedObjects addObject:resource];
    }
    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    if (!storage) {
        return;
    }
    [self ensureSegmentBegunWithStorage:storage];

    static Class sClsBuf = [NVMTLBuffer class];
    static Class sClsTex = [NVMTLTexture class];
    static Class sClsHeap = [NVMTLHeap class];
    static Class sClsIcb = [NVMTLIndirectCommandBuffer class];
    static Class sClsVft = [NVMTLVisibleFunctionTable class];
    static Class sClsCsb = [NVMTLCounterSampleBuffer class];

    if ([resource isKindOfClass:sClsBuf]) {
        NVMTLBuffer *buf = static_cast<NVMTLBuffer *>(resource);
        if (buf.parentHeap) {
            [self trackHeap:static_cast<id<MTLHeap>>(buf.parentHeap) access:reqAcc];
        } else if (buf.swcVramCopy) {
            [self addResourceToActiveSegment:buf storage:storage access:reqAcc];
            [self addResourceToActiveSegment:buf.swcVramCopy storage:storage access:reqAcc];
            bool found = false;
            for (auto &entry : _swcTracked) {
                if (entry.buf == buf) {
                    entry.access |= reqAcc;
                    if (reqAcc & kNVMTLResAccessWrite) {
                        entry.pendingDownload = true;
                    }
                    found = true;
                    break;
                }
            }
            if (!found) {
                if (!_swcRetained) {
                    _swcRetained = [[NSMutableArray alloc] initWithCapacity:8u];
                }
                [_swcRetained addObject:buf];
                _swcTracked.push_back(NVMTLSwcTrackedBuf {
                    buf,
                    reqAcc,
                    (reqAcc & kNVMTLResAccessWrite) != 0u,
                    false,
                    false,
                    0u,
                });
            }
        } else if (buf.managedVramCopy) {
            [self addResourceToActiveSegment:buf.managedVramCopy storage:storage access:reqAcc];
            if (!_retainedRefs && !sameSlotPtr) {
                if (!_swcRetained) {
                    _swcRetained = [[NSMutableArray alloc] initWithCapacity:8u];
                }
                [_swcRetained addObject:buf];
            }
            NVMTLManagedDirtyState *st = buf.managedState;
            if (st && st->hasPending.load(std::memory_order_acquire)) {
                [self addResourceToActiveSegment:buf storage:storage access:kNVMTLResAccessRead];
                bool found = false;
                for (NVMTLBuffer *m : _managedDirtyTracked) {
                    if (m == buf) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    _managedDirtyTracked.push_back(buf);
                }
            } else if (!sameSlotPtr) {
                _managedWatched.push_back(buf);
            }
        } else {
            [self addResourceToActiveSegment:buf storage:storage access:reqAcc];
            if (!buf.isVramBacked) {
                if ((reqAcc & kNVMTLResAccessRead) && !(buf.isWriteCombinedSysmem && _nvDevice.hasUncachedWcSysmem)) {
                    _needSysmemRead = YES;
                }
                if (reqAcc & kNVMTLResAccessWrite)
                    _needSysmemWrite = YES;
            }
        }
    } else if ([resource isKindOfClass:sClsTex]) {
        NVMTLTexture *tex = static_cast<NVMTLTexture *>(resource);
        NVMTLTexture *root = tex.rootTexture;
        if (root.backingBuffer && !root.usesLinearShadow) {
            [self trackResource:root.backingBuffer access:reqAcc];
        } else if (root.parentHeap) {
            [self trackHeap:static_cast<id<MTLHeap>>(root.parentHeap) access:reqAcc];
            if (root.depthPteBacking) {
                [self addResourceToActiveSegment:root.depthPteBacking storage:storage access:reqAcc];
            }
        } else {
            [self addResourceToActiveSegment:root storage:storage access:reqAcc];
            if (root.subRectShadowTex) {
                [self addResourceToActiveSegment:root.subRectShadowTex storage:storage access:reqAcc];
            }
            if (!root.isVramBacked) {
                if ((reqAcc & kNVMTLResAccessRead) && !(root.isWriteCombinedSysmem && _nvDevice.hasUncachedWcSysmem)) {
                    _needSysmemRead = YES;
                }
                if (reqAcc & kNVMTLResAccessWrite)
                    _needSysmemWrite = YES;
            }
        }
    } else if ([resource isKindOfClass:sClsHeap]) {
        [self trackHeap:static_cast<id<MTLHeap>>(resource) access:reqAcc];
    } else if ([resource isKindOfClass:sClsIcb]) {
        NVMTLIndirectCommandBuffer *icb = static_cast<NVMTLIndirectCommandBuffer *>(resource);
        if (icb.backingBuffer) {
            [self trackResource:icb.backingBuffer access:reqAcc];
        }
    } else if ([resource isKindOfClass:sClsVft]) {
        NVMTLVisibleFunctionTable *vft = static_cast<NVMTLVisibleFunctionTable *>(resource);
        if (vft.backingBuffer) {
            [self trackResource:vft.backingBuffer access:reqAcc];
        }
    } else if ([resource isKindOfClass:sClsCsb]) {
        NVMTLCounterSampleBuffer *csb = static_cast<NVMTLCounterSampleBuffer *>(resource);
        if (csb.backingBuffer) {
            [self trackResource:csb.backingBuffer access:reqAcc];
        }
    } else {
        [self addResourceToActiveSegment:resource storage:storage access:reqAcc];
        if (reqAcc & kNVMTLResAccessRead)
            _needSysmemRead = YES;
        if (reqAcc & kNVMTLResAccessWrite)
            _needSysmemWrite = YES;
    }

    if (_segmentActive) {
        _trackedResCache[slot].ptr = rawPtr;
        _trackedResCache[slot].access = mergedAcc;
    }
}

- (void)trackRawResource:(nullable id)resource access:(uint32_t)access {
    if (!resource) {
        return;
    }
    if (_retainedRefs && _retainedObjects) {
        [_retainedObjects addObject:resource];
    }
    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    if (!storage) {
        return;
    }
    [self ensureSegmentBegunWithStorage:storage];
    [self addResourceToActiveSegment:resource storage:storage access:access];
}

- (void)trackResource:(nullable id)resource {
    [self trackResource:resource access:kNVMTLResAccessReadWrite];
}

- (void)ensureSegmentBegunWithStorage:(MTLIOAccelCommandBufferStorage *)storage {
    if (_segmentActive || !storage) {
        return;
    }
    void *start = nullptr;
    void *cur = nullptr;
    void *end = nullptr;
    if ([self respondsToSelector:@selector(getCurrentKernelCommandBufferStart:current:end:)]) {
        [self getCurrentKernelCommandBufferStart:&start current:&cur end:&end];
    } else {
        uint8_t *raw = reinterpret_cast<uint8_t *>(storage);
        cur = *reinterpret_cast<void **>(raw + kNVMTLStorageKernelCmdCurOff);
    }
    if ([self respondsToSelector:@selector(beginSegment:)]) {
        [self beginSegment:cur];
        _segmentActive = YES;
    } else {
        const NVMTLDynamicABI *abi = nvmtl_get_abi();
        if (abi->beginSegment) {
            abi->beginSegment(storage, cur);
            _segmentActive = YES;
        }
    }
    if (_segmentActive) {
        if (_nvDevice.descVramBuffer) {
            const uint32_t descAcc = _nvDevice.descUsesBar1 ? kNVMTLResAccessRead : kNVMTLResAccessReadWrite;
            [self addResourceToActiveSegment:_nvDevice.descVramBuffer storage:storage access:descAcc];
        }
        if (_nvDevice.descShadowBuffer) {
            [self addResourceToActiveSegment:_nvDevice.descShadowBuffer storage:storage access:kNVMTLResAccessRead];
        }
        NVMTLBuffer *slmBuf = [_nvQueue activeSlmBuffer];
        if (slmBuf) {
            [self addResourceToActiveSegment:slmBuf storage:storage access:kNVMTLResAccessWrite];
        }
        for (NVMTLBuffer *slab in _transientSlabs) {
            [self addResourceToActiveSegment:slab storage:storage access:kNVMTLResAccessRead];
        }
    }
}

- (void)finishActiveSegmentWithStorage:(MTLIOAccelCommandBufferStorage *)storage {
    if (!_segmentActive || !storage) {
        return;
    }
    if ([self respondsToSelector:@selector(endCurrentSegment)]) {
        [self endCurrentSegment];
    } else {
        const NVMTLDynamicABI *abi = nvmtl_get_abi();
        if (abi->endSegment) {
            abi->endSegment(storage);
        }
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    if (abi->getSegmentListPointers && abi->growSegmentList) {
        void *segStart = nullptr;
        void *segCur = nullptr;
        void *segEnd = nullptr;
        abi->getSegmentListPointers(storage, &segStart, &segCur, &segEnd);
        if (segCur &&
            segEnd &&
            static_cast<size_t>(static_cast<uint8_t *>(segEnd) - static_cast<uint8_t *>(segCur)) <= 0x3ffu) {
            abi->growSegmentList(storage);
        }
    }
    _segmentActive = NO;
    memset(_trackedResCache, 0, sizeof(_trackedResCache));
}

- (void)flushPushBufferToGpfifoWithSync:(BOOL)sync {
    if (!_pb.base) {
        return;
    }
    if (_pb.overflowed) {
        _pbOverflowError = YES;
        [self allocateFreshPushSlab];
        return;
    }
    size_t totalDw = nvmtl_push_dwords(&_pb);
    if (totalDw <= _flushedDwords || _pb.gpu_va == 0u) {
        return;
    }

    size_t pendingDw = totalDw - _flushedDwords;
    NVMTLGpfifoWireEntry entry {};
    entry.gpu_va = _pb.gpu_va + static_cast<uint64_t>(_flushedDwords) * sizeof(uint32_t);
    entry.dword_count = static_cast<uint32_t>(pendingDw);
    entry.flags = sync ? NVMTL_GPFIFO_FLAG_SYNC : 0u;
    _pendingGpfifo.push_back(entry);

    _flushedDwords = totalDw;
    _computeHazardState.gdqHeadVa = 0u;
    if (_pb.limit - _pb.cur < 4096) {
        [self allocateFreshPushSlab];
    }
}

- (void)appendIndirectPushGpuVa:(uint64_t)gpuVa dwordCount:(uint32_t)dwords syncWait:(BOOL)syncWait {
    if (gpuVa == 0u || dwords == 0u) {
        return;
    }
    [self flushPushBufferToGpfifoWithSync:NO];
    // Split into chunks under the 21-bit GP_ENTRY1 dword count field limit.
    static constexpr uint32_t kMaxChunkDw = 0x100000u;
    uint32_t rem = dwords;
    uint64_t curVa = gpuVa;
    BOOL first = YES;
    while (rem > 0u) {
        uint32_t chunk = (rem > kMaxChunkDw) ? kMaxChunkDw : rem;
        NVMTLGpfifoWireEntry entry {};
        entry.gpu_va = curVa;
        entry.dword_count = chunk;
        entry.flags = (first && syncWait) ? NVMTL_GPFIFO_FLAG_SYNC : 0u;
        _pendingGpfifo.push_back(entry);
        curVa += static_cast<uint64_t>(chunk) * sizeof(uint32_t);
        rem -= chunk;
        first = NO;
    }
}

- (void *)writeKernelCommandPacket:(const void *)bytes
                              size:(size_t)size
                           storage:(MTLIOAccelCommandBufferStorage *)storage {
    if (!bytes || size == 0u || !storage) {
        return nullptr;
    }
    if ([self respondsToSelector:@selector(_reserveKernelCommandBufferSpace:)]) {
        void *dst = [self _reserveKernelCommandBufferSpace:size];
        if (dst) {
            memcpy(dst, bytes, size);
            return dst;
        }
        return nullptr;
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    uint8_t *raw = reinterpret_cast<uint8_t *>(storage);
    void **curSlot = reinterpret_cast<void **>(raw + kNVMTLStorageKernelCmdCurOff);
    void **endSlot = reinterpret_cast<void **>(raw + kNVMTLStorageKernelCmdEndOff);
    uint8_t *cur = static_cast<uint8_t *>(*curSlot);
    uint8_t *end = static_cast<uint8_t *>(*endSlot);

    if ((!cur || !end || static_cast<size_t>(end - cur) < size) && abi->growKernelCommandBuffer) {
        uint32_t growBytes = (size > 1024u) ? static_cast<uint32_t>(size) : 1024u;
        abi->growKernelCommandBuffer(storage, growBytes);
        cur = static_cast<uint8_t *>(*curSlot);
        end = static_cast<uint8_t *>(*endSlot);
    }
    if (cur && end && static_cast<size_t>(end - cur) >= size) {
        memcpy(cur, bytes, size);
        *curSlot = cur + size;
        return cur;
    }
    return nullptr;
}

- (void)emitKernelSyncPacketForRawResource:(id)rawResource
                                        op:(uint32_t)op
                                     flags:(uint32_t)flags
                                     slice:(uint32_t)slice
                                     level:(uint32_t)level
                                    offset:(uint64_t)offset
                                    length:(uint64_t)length
                                   storage:(MTLIOAccelCommandBufferStorage *)storage {
    if (!rawResource || !storage) {
        return;
    }
    if (_retainedRefs && _retainedObjects) {
        [_retainedObjects addObject:rawResource];
    }
    const uint32_t access = (op == NVMTL_SYNC_OP_SYS_TO_VID) ? kNVMTLResAccessWrite : kNVMTLResAccessRead;
    [self addResourceToActiveSegment:rawResource storage:storage access:access];
    const uint32_t resId = extractResourceId(rawResource);
    if (resId == 0u) {
        return;
    }
    uint8_t pkt[48] {};
    const size_t pktSize =
        nvmtl_encode_sync_resource_kernel_cmd(pkt, sizeof(pkt), resId, op, flags, slice, level, offset, length);
    if (pktSize > 0u) {
        (void)[self writeKernelCommandPacket:pkt size:pktSize storage:storage];
    }
}

- (void)encodeKernelSyncResource:(id)rawResource
                              op:(uint32_t)op
                           flags:(uint32_t)flags
                           slice:(uint32_t)slice
                           level:(uint32_t)level
                          offset:(uint64_t)offset
                          length:(uint64_t)length {
    if (!rawResource) {
        return;
    }
    [self flushPendingGpfifoToStorage];
    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    if (!storage) {
        return;
    }
    [self ensureSegmentBegunWithStorage:storage];
    [self emitKernelSyncPacketForRawResource:rawResource
                                          op:op
                                       flags:flags
                                       slice:slice
                                       level:level
                                      offset:offset
                                      length:length
                                     storage:storage];
    _hasEncodedWork = YES;
    _computeHazardState.resetAll();
}

- (void)trackPendingResidencySets {
    if (_trackedResidencySets) {
        return;
    }
    _trackedResidencySets = YES;
    static Class sClsBuf = [NVMTLBuffer class];
    auto trackSet = ^(NVMTLResidencySet *rs) {
        if (!rs) {
            return;
        }
        for (id rawAlloc in [rs committedAllocationsSnapshot]) {
            id alloc = nvmtlUnwrapProxy(rawAlloc);
            if (!alloc) {
                continue;
            }
            uint32_t acc = kNVMTLResAccessReadWrite;
            // If an encoder already tracked an SWC buffer with exact read-only reflection access and
            // no bindless/unresolved raw VA writes occurred in this CB, avoid spuriously upgrading it
            // to Write (which would trigger redundant VRAM->sysmem downloads of read-only inputs).
            if (!_hasBindlessOrUnknownWrite && [alloc isKindOfClass:sClsBuf]) {
                NVMTLBuffer *b = static_cast<NVMTLBuffer *>(alloc);
                if (b.swcVramCopy) {
                    for (const auto &e : _swcTracked) {
                        if (e.buf == b) {
                            acc = e.access;
                            break;
                        }
                    }
                }
            }
            [self trackResource:alloc access:acc];
        }
    };
    if ([_nvDevice hasActiveResidencySets]) {
        NSArray<NVMTLResidencySet *> *dSets = [_nvDevice activeResidencySetsSnapshot];
        for (NVMTLResidencySet *rs in dSets) {
            trackSet(rs);
        }
    }
    if ([_nvQueue hasResidencySets]) {
        NSArray<NVMTLResidencySet *> *qSets = [_nvQueue residencySetsSnapshot];
        for (NVMTLResidencySet *rs in qSets) {
            trackSet(rs);
        }
    }
    if (_cbResidencySets) {
        for (NVMTLResidencySet *rs in _cbResidencySets) {
            trackSet(rs);
        }
    }
}

- (void)flushPendingGpfifoToStorage {
    [self flushPushBufferToGpfifoWithSync:NO];
    if (_pendingGpfifo.empty()) {
        return;
    }

    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    if (!storage) {
        return;
    }
    [self ensureSegmentBegunWithStorage:storage];
    [self trackPendingResidencySets];

    // Reserve entry[0] in the first GPFIFO packet so submitCommandBuffers:count: patches the queue
    // prologue in strict hardware submission order (including enqueued / out-of-order commits).
    const BOOL needsGraphicsInit = (_usedGraphicsEngine && !_nvQueue.hasUsedGraphicsEngine);
    const BOOL activeChInit = (!needsGraphicsInit && _nvQueue.channelInitialized);
    const BOOL reservePrologueSlot = _gpfifoPacketByteOffsets.empty();
    if (reservePrologueSlot && !_prologueSlice.valid) {
        const size_t minSwcPro = (!_swcTracked.empty() || _managedDirtyTracked.size() > 4u)
                                     ? 16384u
                                     : (!_managedDirtyTracked.empty() ? 2048u : 0u);
        const size_t basePro =
            (activeChInit && _nvDevice.descWriteSeq == _nvQueue.syncedDescSeq) ? 1024u : 8192u;
        const size_t proBytes = (minSwcPro > basePro) ? minSwcPro : basePro;
        _prologueSlice = [self allocTransientBytes:proBytes align:256u];
    }

    if (_usedComputeOrRender && !_nvQueue.isAsyncCopyQueue) {
        if (!_nvDevice.descVramBuffer &&
            _nvDevice.descShadowBuffer &&
            (!_nvDevice.hasUncachedWcSysmem || !_nvDevice.descShadowBuffer.isWriteCombinedSysmem)) {
            _needSysmemRead = YES;
        }
        if (!_nvDevice.descUsesBar1 &&
            _nvDevice.descVramBuffer &&
            (!activeChInit || _nvDevice.descWriteSeq > _nvQueue.syncedDescSeq)) {
            [self addResourceToActiveSegment:_nvDevice.descVramBuffer storage:storage access:kNVMTLResAccessWrite];
            if (!_nvDevice.hasUncachedWcSysmem || !_nvDevice.descShadowBuffer.isWriteCombinedSysmem) {
                _needSysmemRead = YES;
            }
        }
        NVMTLSlmAllocation slm = [_nvQueue ensureSlmForBytesPerLane:_reqSlmBytesPerLane
                                                    crsBytesPerWarp:_reqCrsBytesPerWarp];
        if (slm.valid && slm.buffer) {
            [self addResourceToActiveSegment:slm.buffer storage:storage access:kNVMTLResAccessWrite];
        }
    }

    const size_t batchCount = _pendingGpfifo.size() + (reservePrologueSlot ? 1u : 0u);
    NVMTLGpfifoWireEntry stackBatch[16];
    std::vector<NVMTLGpfifoWireEntry> heapBatch;
    NVMTLGpfifoWireEntry *batchPtr = stackBatch;
    if (batchCount > 16u) {
        heapBatch.resize(batchCount);
        batchPtr = heapBatch.data();
    }
    size_t bIdx = 0u;
    if (reservePrologueSlot) {
        batchPtr[bIdx++] = NVMTLGpfifoWireEntry {};
    }
    if (!_pendingGpfifo.empty()) {
        memcpy(batchPtr + bIdx, _pendingGpfifo.data(), _pendingGpfifo.size() * sizeof(NVMTLGpfifoWireEntry));
    }
    _pendingGpfifo.clear();

    uint32_t submitFlags = NVMTL_SUBMIT_FLAG_EXPLICIT_COH;
    if (_needSysmemRead) {
        submitFlags |= NVMTL_SUBMIT_FLAG_SYSMEM_READ;
    }
    if (_needSysmemWrite) {
        submitFlags |= NVMTL_SUBMIT_FLAG_SYSMEM_WRITE;
    }
    static constexpr uint64_t kInlineSmallBlitMaxBytes = 1ULL << 20;
    const BOOL inlineSmallBlit = !_nvQueue.isAsyncCopyQueue &&
                                 !_usedNonCopyEngine &&
                                 _hasEncodedWork &&
                                 _nvQueue.channelInitialized &&
                                 _blitByteVolume < kInlineSmallBlitMaxBytes;
    if (_nvQueue.isAsyncCopyQueue || (!_usedNonCopyEngine && _hasEncodedWork && !inlineSmallBlit)) {
        submitFlags |= NVMTL_SUBMIT_FLAG_ASYNC_COPY;
    } else if (inlineSmallBlit && !_nvQueue.hasUsedGraphicsEngine) {
        submitFlags |= NVMTL_SUBMIT_FLAG_COMPUTE_ONLY;
    }

    const size_t pktCap = 16u + batchCount * sizeof(NVMTLGpfifoWireEntry);
    uint8_t stackPkt[512];
    std::vector<uint8_t> heapPkt;
    uint8_t *pktPtr = stackPkt;
    if (pktCap > sizeof(stackPkt)) {
        heapPkt.resize(pktCap, 0u);
        pktPtr = heapPkt.data();
    }
    size_t pktSize = nvmtl_encode_gpfifo_kernel_cmd_flags(
        pktPtr, pktCap, batchPtr, static_cast<uint32_t>(batchCount), submitFlags);
    if (pktSize == 0u) {
        return;
    }

    void *writtenDst = [self writeKernelCommandPacket:pktPtr size:pktSize storage:storage];

    if (writtenDst) {
        void *cmdStart = nullptr;
        void *cmdCur = nullptr;
        void *cmdEnd = nullptr;
        if ([self respondsToSelector:@selector(getCurrentKernelCommandBufferStart:current:end:)]) {
            [self getCurrentKernelCommandBufferStart:&cmdStart current:&cmdCur end:&cmdEnd];
        } else {
            uint8_t *raw = reinterpret_cast<uint8_t *>(storage);
            cmdStart = *reinterpret_cast<void **>(raw + kNVMTLStorageKernelCmdStartOff);
        }
        if (cmdStart && static_cast<uint8_t *>(writtenDst) >= static_cast<uint8_t *>(cmdStart)) {
            const size_t pktOff =
                static_cast<size_t>(static_cast<uint8_t *>(writtenDst) - static_cast<uint8_t *>(cmdStart));
            _gpfifoPacketByteOffsets.push_back(pktOff);
        }
    }
}

- (BOOL)prepareForHardwareSubmissionLockedOnQueue:(NVMTLCommandQueue *)queue {
    if (_gpfifoPacketByteOffsets.empty() || !queue) {
        return YES;
    }

    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    if (!storage) {
        return NO;
    }
    void *cmdStart = nullptr;
    void *cmdCur = nullptr;
    void *cmdEnd = nullptr;
    if ([self respondsToSelector:@selector(getCurrentKernelCommandBufferStart:current:end:)]) {
        [self getCurrentKernelCommandBufferStart:&cmdStart current:&cmdCur end:&cmdEnd];
    } else {
        uint8_t *raw = reinterpret_cast<uint8_t *>(storage);
        cmdStart = *reinterpret_cast<void **>(raw + kNVMTLStorageKernelCmdStartOff);
        cmdCur = *reinterpret_cast<void **>(raw + kNVMTLStorageKernelCmdCurOff);
    }
    if (!cmdStart || !cmdCur || static_cast<uint8_t *>(cmdCur) <= static_cast<uint8_t *>(cmdStart)) {
        return NO;
    }
    const size_t totalBytes = static_cast<size_t>(static_cast<uint8_t *>(cmdCur) - static_cast<uint8_t *>(cmdStart));
    const size_t first = _gpfifoPacketByteOffsets.front();
    auto *start = static_cast<uint8_t *>(cmdStart);
    if (first > totalBytes || totalBytes - first < 16u + sizeof(NVMTLGpfifoWireEntry)) {
        _pbOverflowError = YES;
        patchGpfifoPackets(start, totalBytes, _gpfifoPacketByteOffsets, true, 0u);
        return NO;
    }
    uint8_t *pkt = start + first;
    uint32_t pktType = 0u;
    uint32_t entryCount = 0u;
    memcpy(&pktType, pkt, sizeof(pktType));
    memcpy(&entryCount, pkt + 8u, sizeof(entryCount));
    if (_pbOverflowError ||
        pktType != NVMTL_KERNEL_CMD_GPFIFO_SUBMIT ||
        entryCount == 0u ||
        entryCount > (totalBytes - first - 16u) / sizeof(NVMTLGpfifoWireEntry)) {
        _pbOverflowError = YES;
        patchGpfifoPackets(start, totalBytes, _gpfifoPacketByteOffsets, true, 0u);
        return NO;
    }

    const BOOL needsGraphicsInit = (_usedGraphicsEngine && !queue.hasUsedGraphicsEngine);
    const BOOL needsLargeChPro =
        (needsGraphicsInit || ![queue activeChannelReadyForInlineBlitLocked] || _nvDevice.descWriteSeq != queue.syncedDescSeq);
    const size_t wantProBytes = (!_swcTracked.empty() || _managedDirtyTracked.size() > 4u)
                                    ? 16384u
                                    : (needsLargeChPro ? 8192u : (!_managedDirtyTracked.empty() ? 2048u : 1024u));
    if (_prologueSlice.size < wantProBytes &&
        (!_swcTracked.empty() || !_managedDirtyTracked.empty() || needsLargeChPro)) {
        // Channel reset, descriptor burst, or late SWC buffer raced after encode: carve a larger prologue slice
        // from the already-tracked transient slab if room remains so recovery succeeds in 1 CB.
        const size_t off = (_curSlabCursor + 255u) & ~static_cast<size_t>(255u);
        if (_curSlabCpu && _curSlabGpu != 0u && off + wantProBytes <= _curSlabCap) {
            _prologueSlice.cpuPtr = _curSlabCpu + off;
            _prologueSlice.gpuVa = _curSlabGpu + off;
            _prologueSlice.size = wantProBytes;
            _prologueSlice.valid = true;
            _curSlabCursor = off + wantProBytes;
        }
    }

    NVMTLGpuSlabAlloc proSlice = _prologueSlice;
    NVMTLGpfifoWireEntry proEntry {};
    BOOL hasPro = NO;
    BOOL copiedSysmem = NO;
    BOOL isComputeOnly = NO;
    if (![queue emitQueuePrologueLockedIntoSlice:proSlice
                              reqSlmBytesPerLane:_reqSlmBytesPerLane
                              reqCrsBytesPerWarp:_reqCrsBytesPerWarp
                             usedComputeOrRender:_usedComputeOrRender
                              usedGraphicsEngine:_usedGraphicsEngine
                                  needSysmemRead:_needSysmemRead
                                      cmdBufForSwc:self
                                        outEntry:&proEntry
                                     outHasEntry:&hasPro
                                 outCopiedSysmem:&copiedSysmem
                                outIsComputeOnly:&isComputeOnly]) {
        // Fail closed so a compute/render CB never runs without valid channel init or SLM state.
        _pbOverflowError = YES;
        patchGpfifoPackets(start, totalBytes, _gpfifoPacketByteOffsets, true, 0u);
        return NO;
    }

    uint32_t submitFlags = NVMTL_SUBMIT_FLAG_EXPLICIT_COH;
    if (_needSysmemRead || copiedSysmem) {
        submitFlags |= NVMTL_SUBMIT_FLAG_SYSMEM_READ;
    }
    if (_needSysmemWrite) {
        submitFlags |= NVMTL_SUBMIT_FLAG_SYSMEM_WRITE;
    }
    static constexpr uint64_t kInlineSmallBlitMaxBytes = 1ULL << 20;
    const BOOL inlineSmallBlit = !queue.isAsyncCopyQueue &&
                                 !_usedNonCopyEngine &&
                                 _hasEncodedWork &&
                                 [queue activeChannelReadyForInlineBlitLocked] &&
                                 _blitByteVolume < kInlineSmallBlitMaxBytes;
    if (queue.isAsyncCopyQueue || (!_usedNonCopyEngine && _hasEncodedWork && !inlineSmallBlit)) {
        submitFlags |= NVMTL_SUBMIT_FLAG_ASYNC_COPY;
    } else if (isComputeOnly || (inlineSmallBlit && !queue.hasUsedGraphicsEngine)) {
        submitFlags |= NVMTL_SUBMIT_FLAG_COMPUTE_ONLY;
    }
    patchGpfifoPackets(start, totalBytes, _gpfifoPacketByteOffsets, false, submitFlags);

    // Drain x86-64 Write-Combining fill buffers before exposing pushbuf/QMD/CB0 addresses to the GPU.
#if defined(__x86_64__)
    __builtin_ia32_sfence();
#endif
    std::atomic_thread_fence(std::memory_order_release);

    if (hasPro) {
        memcpy(pkt + 16u, &proEntry, sizeof(proEntry));
    } else if (entryCount > 1u && (submitFlags & NVMTL_SUBMIT_FLAG_SYSMEM_READ) != 0u) {
        NVMTLGpfifoWireEntry firstWork {};
        memcpy(&firstWork, pkt + 16u + sizeof(NVMTLGpfifoWireEntry), sizeof(firstWork));
        firstWork.flags |= NVMTL_GPFIFO_FLAG_SYNC;
        std::atomic_thread_fence(std::memory_order_release);
        memcpy(pkt + 16u + sizeof(NVMTLGpfifoWireEntry), &firstWork, sizeof(firstWork));
    }
    return YES;
}

- (nullable id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:
    (MTLRenderPassDescriptor *)renderPassDescriptor {
    _renderPassSkipCacheInval = NO;
    if (_hasEncodedWork) {
        if (_lastEncoderKind == NVMTLEncoderKind::Render) {
            if (_pendingRenderHazardAll) {
                NVMTLPushBuf *pb = [self ensurePushSpaceDwords:16u];
                nvmtl_emit_render_stage_barrier(
                    _nvDevice.hwInfo, pb, NVMTL_STAGE_BIT_FRAGMENT, NVMTL_STAGE_BIT_VERTEX | NVMTL_STAGE_BIT_FRAGMENT);
                [self resetPendingRenderHazards];
            }
            _renderPassSkipCacheInval = YES;
        } else if (_lastEncoderKind == NVMTLEncoderKind::Blit) {
            NVMTLPushBuf *pb = [self ensurePushSpaceDwords:24u];
            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
            nvmtl_emit_render_stage_barrier(
                _nvDevice.hwInfo, pb, 0u, NVMTL_STAGE_BIT_VERTEX | NVMTL_STAGE_BIT_FRAGMENT);
            [self resetPendingRenderHazards];
            _renderPassSkipCacheInval = YES;
        } else {
            NVMTLPushBuf *pb = [self ensurePushSpaceDwords:24u];
            nvmtl_emit_barrier(_nvDevice.hwInfo, pb);
            [self resetPendingRenderHazards];
            _renderPassSkipCacheInval = YES;
        }
    }
    _computeHazardState.resetAll();
    _hasEncodedWork = YES;
    _usedComputeOrRender = YES;
    _usedNonCopyEngine = YES;
    _usedGraphicsEngine = YES;
    _lastEncoderKind = NVMTLEncoderKind::Render;
    NVMTLRenderCommandEncoder *enc = [[NVMTLRenderCommandEncoder alloc] initWithCommandBuffer:self
                                                                                   descriptor:renderPassDescriptor];
    if (enc && [self respondsToSelector:@selector(setCurrentCommandEncoder:)]) {
        [self setCurrentCommandEncoder:enc];
    }
    return static_cast<id<MTLRenderCommandEncoder>>(enc);
}

- (void)prepareTransitionToComputeWithDispatchType:(MTLDispatchType)dispatchType {
    if (!_hasEncodedWork) {
        return;
    }
    if (_lastEncoderKind == NVMTLEncoderKind::Compute) {
        if (_computeHazardState.hasDispatched &&
            (dispatchType == MTLDispatchTypeConcurrent || _computeHazardState.anyUnknownWrite)) {
            NVMTLPushBuf *pb = [self ensurePushSpaceDwords:24u];
            const bool invTex = _computeHazardState.wroteAnyTex || _computeHazardState.anyUnknownWrite;
            const bool invConst =
                _computeHazardState.dirtyConstUnknown || !_computeHazardState.dirtyConstBufRanges.empty();
            nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, true, true, invTex, invConst);
            _computeHazardState.resetAfterBarrier(invConst);
        }
        return;
    }
    NVMTLPushBuf *pb = [self ensurePushSpaceDwords:24u];
    if (_lastEncoderKind == NVMTLEncoderKind::Blit) {
        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
        nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, false, true, true, true);
    } else {
        nvmtl_emit_barrier(_nvDevice.hwInfo, pb);
    }
    [self resetPendingRenderHazards];
    _computeHazardState.resetAll();
}

- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoder {
    return [self computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
}

- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)dispatchType {
    if (__builtin_expect(nvmtl_perf_prof().enabled, 0)) {
        nvmtl_perf_prof().compEncCnt.fetch_add(1u, std::memory_order_relaxed);
    }
    [self prepareTransitionToComputeWithDispatchType:dispatchType];
    _hasEncodedWork = YES;
    _usedComputeOrRender = YES;
    _usedNonCopyEngine = YES;
    _lastEncoderKind = NVMTLEncoderKind::Compute;
    NVMTLComputeCommandEncoder *enc = [[NVMTLComputeCommandEncoder alloc] initWithCommandBuffer:self
                                                                                   dispatchType:dispatchType];
    if (enc && [self respondsToSelector:@selector(setCurrentCommandEncoder:)]) {
        [self setCurrentCommandEncoder:enc];
    }
    return static_cast<id<MTLComputeCommandEncoder>>(enc);
}

- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoderWithDescriptor:
    (MTLComputePassDescriptor *)computePassDescriptor {
    const MTLDispatchType dt = computePassDescriptor ? computePassDescriptor.dispatchType : MTLDispatchTypeSerial;
    [self prepareTransitionToComputeWithDispatchType:dt];
    _hasEncodedWork = YES;
    _usedComputeOrRender = YES;
    _usedNonCopyEngine = YES;
    _lastEncoderKind = NVMTLEncoderKind::Compute;
    NVMTLComputeCommandEncoder *enc = [[NVMTLComputeCommandEncoder alloc] initWithCommandBuffer:self
                                                                                     descriptor:computePassDescriptor];
    if (enc && [self respondsToSelector:@selector(setCurrentCommandEncoder:)]) {
        [self setCurrentCommandEncoder:enc];
    }
    return static_cast<id<MTLComputeCommandEncoder>>(enc);
}

- (nullable id<MTLBlitCommandEncoder>)blitCommandEncoder {
    return [self blitCommandEncoderWithDescriptor:nil];
}

- (nullable id<MTLBlitCommandEncoder>)blitCommandEncoderWithDescriptor:(MTLBlitPassDescriptor *)blitPassDescriptor {
    if (__builtin_expect(nvmtl_perf_prof().enabled, 0)) {
        nvmtl_perf_prof().blitEncCnt.fetch_add(1u, std::memory_order_relaxed);
    }
    if (_hasEncodedWork) {
        NVMTLPushBuf *pb = [self ensurePushSpaceDwords:24u];
        if (_lastEncoderKind == NVMTLEncoderKind::Blit) {
            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
        } else if (_lastEncoderKind == NVMTLEncoderKind::Compute) {
            nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, true, true, false, false);
        } else {
            nvmtl_emit_barrier(_nvDevice.hwInfo, pb);
        }
    }
    [self resetPendingRenderHazards];
    _computeHazardState.resetAll();
    _hasEncodedWork = YES;
    _lastEncoderKind = NVMTLEncoderKind::Blit;
    NVMTLBlitCommandEncoder *enc = [[NVMTLBlitCommandEncoder alloc] initWithCommandBuffer:self
                                                                               descriptor:blitPassDescriptor];
    if (enc && [self respondsToSelector:@selector(setCurrentCommandEncoder:)]) {
        [self setCurrentCommandEncoder:enc];
    }
    return static_cast<id<MTLBlitCommandEncoder>>(enc);
}

- (nullable id<MTLParallelRenderCommandEncoder>)parallelRenderCommandEncoderWithDescriptor:
    (MTLRenderPassDescriptor *)renderPassDescriptor {
    if (!renderPassDescriptor) {
        return nil;
    }
    if (_hasEncodedWork) {
        NVMTLPushBuf *pb = [self ensurePushSpaceDwords:24u];
        if (_lastEncoderKind == NVMTLEncoderKind::Blit) {
            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
        }
        nvmtl_emit_barrier(_nvDevice.hwInfo, pb);
    }
    [self resetPendingRenderHazards];
    _lastBoundColorCount = NVMTL_MAX_COLOR_TARGETS;
    _renderPassSkipCacheInval = NO;
    _computeHazardState.resetAll();
    _hasEncodedWork = YES;
    _usedComputeOrRender = YES;
    _usedNonCopyEngine = YES;
    _usedGraphicsEngine = YES;
    _lastEncoderKind = NVMTLEncoderKind::Render;
    NVMTLParallelRenderCommandEncoder *enc =
        [[NVMTLParallelRenderCommandEncoder alloc] initWithCommandBuffer:self
                                                    renderPassDescriptor:renderPassDescriptor];
    if (enc && [self respondsToSelector:@selector(setCurrentCommandEncoder:)]) {
        [self setCurrentCommandEncoder:enc];
    }
    return static_cast<id<MTLParallelRenderCommandEncoder>>(enc);
}

- (nullable id<MTLResourceStateCommandEncoder>)resourceStateCommandEncoder {
    return nil;
}

- (void)commitEncoder {
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    [super commitEncoder];
}

- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    // Track residency sets BEFORE SWC/Managed epilogue sync so resources made resident via
    // device/queue/command-buffer residency sets participate in prologue upload and epilogue download.
    [self trackPendingResidencySets];
    [self promoteLateDirtyManagedBuffers];
    [self emitSwcEpilogueDownloads];
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    [self markSignaledExternalEvent];
    [super encodeSignalEvent:event value:value];
}

- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value {
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    [self resetPendingRenderHazards];
    _computeHazardState.resetAll();
    [super encodeWaitForEvent:event value:value];
}

- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value timeout:(unsigned int)timeout {
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    [self resetPendingRenderHazards];
    _computeHazardState.resetAll();
    [super encodeWaitForEvent:event value:value timeout:timeout];
}

- (void)encodeConditionalAbortEvent:(id<MTLEvent>)event {
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    [self resetPendingRenderHazards];
    _computeHazardState.resetAll();
    [super encodeConditionalAbortEvent:event];
}

- (void)presentDrawable:(id<MTLDrawable>)drawable {
    [self flushPendingGpfifoToStorage];
    if (drawable && _retainedRefs && _retainedObjects) {
        [_retainedObjects addObject:drawable];
    }
    [super presentDrawable:drawable];
}

- (void)commitAndReset {
    [self trackPendingResidencySets];
    [self promoteLateDirtyManagedBuffers];
    [self emitSwcEpilogueDownloads];
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    [super commitAndReset];
}

- (void)commit {
    NVMTLPerfProf &prof = nvmtl_perf_prof();
    const uint64_t t0 = __builtin_expect(prof.enabled, 0) ? prof.nowNs() : 0ull;
    [self trackPendingResidencySets];
    [self promoteLateDirtyManagedBuffers];
    [self emitSwcEpilogueDownloads];
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    if (_nvDevice && !_countedInFlight.exchange(true, std::memory_order_acq_rel)) {
        [_nvDevice commandBufferDidCommit];
    }
    [super commit];
    if (__builtin_expect(prof.enabled, 0)) {
        prof.commitCnt.fetch_add(1u, std::memory_order_relaxed);
        prof.commitNs.fetch_add(prof.nowNs() - t0, std::memory_order_relaxed);
    }
}

- (void)nvEncodeTimestampAtVa:(uint64_t)reportVa backingRes:(nullable id)res barrier:(BOOL)barrier {
    if (reportVa == 0u) {
        return;
    }
    if (res) {
        [self trackResource:res access:kNVMTLResAccessWrite];
    }
    nvmtl_emit_timestamp_copy(_nvDevice.hwInfo, [self ensurePushSpaceDwords:16u], reportVa, barrier ? true : false);
}

- (void)nvEncodeResolveTimestampsFromVa:(uint64_t)srcVa
                                   toVa:(uint64_t)dstVa
                                  count:(uint32_t)count
                             backingRes:(nullable id)srcRes {
    if (srcVa == 0u || dstVa == 0u || count == 0u) {
        return;
    }
    [self markUsedGraphicsEngine];
    if (srcRes) {
        [self trackResource:srcRes access:kNVMTLResAccessRead];
    }
    NVMTLPushBuf *pb = [self ensurePushSpaceDwords:32u];
    nvmtl_emit_barrier(_nvDevice.hwInfo, pb);
    nvmtl_emit_resolve_timestamps(_nvDevice.hwInfo, pb, srcVa, dstVa, count);
}

@end
