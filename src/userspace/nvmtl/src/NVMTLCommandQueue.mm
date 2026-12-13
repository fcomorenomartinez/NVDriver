//
// NVMTLCommandQueue.mm
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#import "nvmtl_internal.hpp"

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
    return __atomic_load_n(&_hasUsedGraphicsEngine, __ATOMIC_ACQUIRE)
               ? __atomic_load_n(&_channelInitialized, __ATOMIC_ACQUIRE)
               : __atomic_load_n(&_computeChannelInitialized, __ATOMIC_ACQUIRE);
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
    if (!residencySet || ![residencySet isKindOfClass:[NVMTLResidencySet class]]) {
        return;
    }
    std::lock_guard<std::mutex> lock(_residencyLock);
    [_residencySets addObject:static_cast<NVMTLResidencySet *>(residencySet)];
    _residencySetCount.store(static_cast<uint32_t>(_residencySets.count), std::memory_order_release);
}

- (void)addResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                   count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    if (!residencySets || count == 0u) {
        return;
    }
    std::lock_guard<std::mutex> lock(_residencyLock);
    for (NSUInteger i = 0u; i < count; ++i) {
        if (residencySets[i] && [residencySets[i] isKindOfClass:[NVMTLResidencySet class]]) {
            [_residencySets addObject:static_cast<NVMTLResidencySet *>(residencySets[i])];
        }
    }
    _residencySetCount.store(static_cast<uint32_t>(_residencySets.count), std::memory_order_release);
}

- (void)removeResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0)) {
    if (!residencySet || ![residencySet isKindOfClass:[NVMTLResidencySet class]]) {
        return;
    }
    std::lock_guard<std::mutex> lock(_residencyLock);
    [_residencySets removeObject:static_cast<NVMTLResidencySet *>(residencySet)];
    _residencySetCount.store(static_cast<uint32_t>(_residencySets.count), std::memory_order_release);
}

- (void)removeResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                      count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    if (!residencySets || count == 0u) {
        return;
    }
    std::lock_guard<std::mutex> lock(_residencyLock);
    for (NSUInteger i = 0u; i < count; ++i) {
        if (residencySets[i] && [residencySets[i] isKindOfClass:[NVMTLResidencySet class]]) {
            [_residencySets removeObject:static_cast<NVMTLResidencySet *>(residencySets[i])];
        }
    }
    _residencySetCount.store(static_cast<uint32_t>(_residencySets.count), std::memory_order_release);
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
        chResetGen = devResetGen;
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
        outEntry->flags = (copiedSysmem || needSysmemRead) ? NVMTL_GPFIFO_FLAG_SYNC : 0u;
        *outHasEntry = YES;
    }
    return YES;
}

- (void)submitCommandBuffers:(const id<MTLCommandBuffer> _Nonnull *_Nonnull)commandBuffers count:(NSUInteger)count {
    std::lock_guard<std::mutex> lock(_queueLock);
    for (NSUInteger i = 0u; i < count; ++i) {
        id<MTLCommandBuffer> cb = commandBuffers[i];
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
    uint64_t _blitByteVolume;
    NVMTLTrackedResSlot _trackedResCache[kNVMTLTrackedResCacheSize];
}

- (NVMTLDevice *)nvDevice {
    return _nvDevice;
}
- (NVMTLCommandQueue *)nvQueue {
    return _nvQueue;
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
- (void)addBlitBytes:(uint64_t)bytes {
    if (UINT64_MAX - _blitByteVolume < bytes) {
        _blitByteVolume = UINT64_MAX;
    } else {
        _blitByteVolume += bytes;
    }
}

- (void)useResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0)) {
    if (!residencySet || ![residencySet isKindOfClass:[NVMTLResidencySet class]]) {
        return;
    }
    if (!_cbResidencySets) {
        _cbResidencySets = [[NSMutableArray alloc] initWithCapacity:4];
    }
    [_cbResidencySets addObject:static_cast<NVMTLResidencySet *>(residencySet)];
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
        if (residencySets[i] && [residencySets[i] isKindOfClass:[NVMTLResidencySet class]]) {
            [_cbResidencySets addObject:static_cast<NVMTLResidencySet *>(residencySets[i])];
        }
    }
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
    _blitByteVolume = 0u;
    memset(_trackedResCache, 0, sizeof(_trackedResCache));

    return self;
}

- (void)releaseTransientAndRetainedResources {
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
    // Release retained resources and recycle transient slabs upon GPU completion so completed
    // command buffers parked in an undrained autoreleasepool do not pin VRAM or host RAM.
    [self releaseTransientAndRetainedResources];
    NSError *effError = error;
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
    }
}

- (void)trackResource:(nullable id)resource access:(uint32_t)access {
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

    if (!_trackedResidencySets) {
        _trackedResidencySets = YES;
        if ([_nvQueue hasResidencySets]) {
            NSArray<NVMTLResidencySet *> *qSets = [_nvQueue residencySetsSnapshot];
            for (NVMTLResidencySet *rs in qSets) {
                for (id alloc in [rs committedAllocationsSnapshot]) {
                    [self trackResource:alloc access:kNVMTLResAccessReadWrite];
                }
            }
        }
        if (_cbResidencySets) {
            for (NVMTLResidencySet *rs in _cbResidencySets) {
                for (id alloc in [rs committedAllocationsSnapshot]) {
                    [self trackResource:alloc access:kNVMTLResAccessReadWrite];
                }
            }
        }
    }

    // Reserve entry[0] in the first GPFIFO packet so submitCommandBuffers:count: patches the queue
    // prologue in strict hardware submission order (including enqueued / out-of-order commits).
    const BOOL reservePrologueSlot = _gpfifoPacketByteOffsets.empty();
    if (reservePrologueSlot && !_prologueSlice.valid) {
        const size_t proBytes =
            (_nvQueue.channelInitialized && _nvDevice.descWriteSeq == _nvQueue.syncedDescSeq) ? 1024u : 8192u;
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
            (!_nvQueue.channelInitialized || _nvDevice.descWriteSeq > _nvQueue.syncedDescSeq)) {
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

    NVMTLGpfifoWireEntry proEntry {};
    BOOL hasPro = NO;
    BOOL copiedSysmem = NO;
    BOOL isComputeOnly = NO;
    if (![queue emitQueuePrologueLockedIntoSlice:_prologueSlice
                              reqSlmBytesPerLane:_reqSlmBytesPerLane
                              reqCrsBytesPerWarp:_reqCrsBytesPerWarp
                             usedComputeOrRender:_usedComputeOrRender
                              usedGraphicsEngine:_usedGraphicsEngine
                                  needSysmemRead:_needSysmemRead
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
    if (_hasEncodedWork) {
        NVMTLPushBuf *pb = [self ensurePushSpaceDwords:24u];
        if (_lastEncoderKind == NVMTLEncoderKind::Blit) {
            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
        }
        nvmtl_emit_barrier(_nvDevice.hwInfo, pb);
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
    _computeHazardState.resetAll();
}

- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoder {
    return [self computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
}

- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)dispatchType {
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
    // Flush and close any open vendor segment before MTLIOAccelCommandBuffer emits its own event segment.
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    [super encodeSignalEvent:event value:value];
}

- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value {
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    _computeHazardState.resetAll();
    [super encodeWaitForEvent:event value:value];
}

- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value timeout:(unsigned int)timeout {
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    _computeHazardState.resetAll();
    [super encodeWaitForEvent:event value:value timeout:timeout];
}

- (void)encodeConditionalAbortEvent:(id<MTLEvent>)event {
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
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
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    [super commitAndReset];
}

- (void)commit {
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    if (_nvDevice && !_countedInFlight.exchange(true, std::memory_order_acq_rel)) {
        [_nvDevice commandBufferDidCommit];
    }
    [super commit];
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
