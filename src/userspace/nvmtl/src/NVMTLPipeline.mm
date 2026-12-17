//
// NVMTLPipeline.mm
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#import "nvmtl_internal.hpp"
#import <objc/message.h>

#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <unordered_set>

static MTLFunctionType toMtlFunctionType(NVAirStage stage) {
    switch (stage) {
    case NVAIR_STAGE_VERTEX:
        return MTLFunctionTypeVertex;
    case NVAIR_STAGE_FRAGMENT:
        return MTLFunctionTypeFragment;
    case NVAIR_STAGE_COMPUTE:
        return MTLFunctionTypeKernel;
    case NVAIR_STAGE_OBJECT:
        return static_cast<MTLFunctionType>(6);
    case NVAIR_STAGE_MESH:
        return static_cast<MTLFunctionType>(7);
    default:
        return MTLFunctionTypeKernel;
    }
}

static NVMTLBlendOp toHwBlendOp(MTLBlendOperation op) {
    switch (op) {
    case MTLBlendOperationSubtract:
        return NVMTL_BLEND_OP_SUBTRACT;
    case MTLBlendOperationReverseSubtract:
        return NVMTL_BLEND_OP_REVERSE_SUBTRACT;
    case MTLBlendOperationMin:
        return NVMTL_BLEND_OP_MIN;
    case MTLBlendOperationMax:
        return NVMTL_BLEND_OP_MAX;
    case MTLBlendOperationAdd:
    default:
        return NVMTL_BLEND_OP_ADD;
    }
}

static NVMTLBlendFactor toHwBlendFactor(MTLBlendFactor f) {
    switch (f) {
    case MTLBlendFactorZero:
        return NVMTL_BLEND_ZERO;
    case MTLBlendFactorOne:
        return NVMTL_BLEND_ONE;
    case MTLBlendFactorSourceColor:
        return NVMTL_BLEND_SRC_COLOR;
    case MTLBlendFactorOneMinusSourceColor:
        return NVMTL_BLEND_ONE_MINUS_SRC_COLOR;
    case MTLBlendFactorSourceAlpha:
        return NVMTL_BLEND_SRC_ALPHA;
    case MTLBlendFactorOneMinusSourceAlpha:
        return NVMTL_BLEND_ONE_MINUS_SRC_ALPHA;
    case MTLBlendFactorDestinationColor:
        return NVMTL_BLEND_DST_COLOR;
    case MTLBlendFactorOneMinusDestinationColor:
        return NVMTL_BLEND_ONE_MINUS_DST_COLOR;
    case MTLBlendFactorDestinationAlpha:
        return NVMTL_BLEND_DST_ALPHA;
    case MTLBlendFactorOneMinusDestinationAlpha:
        return NVMTL_BLEND_ONE_MINUS_DST_ALPHA;
    case MTLBlendFactorSourceAlphaSaturated:
        return NVMTL_BLEND_SRC_ALPHA_SATURATE;
    case MTLBlendFactorBlendColor:
        return NVMTL_BLEND_BLEND_COLOR;
    case MTLBlendFactorOneMinusBlendColor:
        return NVMTL_BLEND_ONE_MINUS_BLEND_COLOR;
    case MTLBlendFactorBlendAlpha:
        return NVMTL_BLEND_BLEND_ALPHA;
    case MTLBlendFactorOneMinusBlendAlpha:
        return NVMTL_BLEND_ONE_MINUS_BLEND_ALPHA;
    case MTLBlendFactorSource1Color:
        return NVMTL_BLEND_SRC1_COLOR;
    case MTLBlendFactorOneMinusSource1Color:
        return NVMTL_BLEND_ONE_MINUS_SRC1_COLOR;
    case MTLBlendFactorSource1Alpha:
        return NVMTL_BLEND_SRC1_ALPHA;
    case MTLBlendFactorOneMinusSource1Alpha:
        return NVMTL_BLEND_ONE_MINUS_SRC1_ALPHA;
    default:
        return NVMTL_BLEND_ONE;
    }
}

@protocol NVMTLFunctionBitcodeSPI <NSObject>
@optional
- (nullable id)bitcodeData;
- (nullable id)precompiledOutput;
- (nullable id)reflectionData;
- (nullable id)functionConstantValues;
@end

@protocol NVMTLFunctionConstantValuesSPI <NSObject>
@optional
- (nullable NSArray *)newIndexedConstantArray;
- (nullable NSArray *)newNamedConstantArray;
@end

@protocol NVMTLConstantValueEntrySPI <NSObject>
@optional
- (NSUInteger)index;
- (nullable NSString *)name;
- (MTLDataType)dataType;
- (nullable const void *)data;
@end

static uint32_t functionConstantByteSize(MTLDataType dt) {
    switch (dt) {
    case MTLDataTypeBool:
    case MTLDataTypeChar:
    case MTLDataTypeUChar:
        return 1u;
    case MTLDataTypeBool2:
    case MTLDataTypeChar2:
    case MTLDataTypeUChar2:
    case MTLDataTypeShort:
    case MTLDataTypeUShort:
    case MTLDataTypeHalf:
        return 2u;
    case MTLDataTypeBool3:
    case MTLDataTypeChar3:
    case MTLDataTypeUChar3:
        return 3u;
    case MTLDataTypeBool4:
    case MTLDataTypeChar4:
    case MTLDataTypeUChar4:
    case MTLDataTypeShort2:
    case MTLDataTypeUShort2:
    case MTLDataTypeHalf2:
    case MTLDataTypeInt:
    case MTLDataTypeUInt:
    case MTLDataTypeFloat:
        return 4u;
    case MTLDataTypeShort3:
    case MTLDataTypeUShort3:
    case MTLDataTypeHalf3:
        return 6u;
    case MTLDataTypeShort4:
    case MTLDataTypeUShort4:
    case MTLDataTypeHalf4:
    case MTLDataTypeInt2:
    case MTLDataTypeUInt2:
    case MTLDataTypeFloat2:
    case MTLDataTypeLong:
    case MTLDataTypeULong:
        return 8u;
    case MTLDataTypeInt3:
    case MTLDataTypeUInt3:
    case MTLDataTypeFloat3:
        return 12u;
    case MTLDataTypeInt4:
    case MTLDataTypeUInt4:
    case MTLDataTypeFloat4:
    case MTLDataTypeLong2:
    case MTLDataTypeULong2:
        return 16u;
    default:
        return 4u;
    }
}

static std::vector<NVAirFunctionConstant> extractFunctionConstants(MTLFunctionConstantValues *constantValues,
                                                                   id<MTLFunction> _Nullable fn) {
    std::vector<NVAirFunctionConstant> out;
    if (!constantValues) {
        return out;
    }
    id<NVMTLFunctionConstantValuesSPI> fcv =
        static_cast<id<NVMTLFunctionConstantValuesSPI>>(static_cast<id>(constantValues));

    if ([constantValues respondsToSelector:@selector(newIndexedConstantArray)]) {
        NSArray *indexed = [fcv newIndexedConstantArray];
        for (id item in indexed) {
            id<NVMTLConstantValueEntrySPI> entry = static_cast<id<NVMTLConstantValueEntrySPI>>(item);
            if (![item respondsToSelector:@selector(index)] ||
                ![item respondsToSelector:@selector(dataType)] ||
                ![item respondsToSelector:@selector(data)]) {
                continue;
            }
            const void *ptr = [entry data];
            if (!ptr) {
                continue;
            }
            uint32_t sz = functionConstantByteSize([entry dataType]);
            if (sz > sizeof(NVAirFunctionConstant::data)) {
                sz = sizeof(NVAirFunctionConstant::data);
            }
            NVAirFunctionConstant fc {};
            fc.index = static_cast<uint32_t>([entry index]);
            fc.byte_size = sz;
            memcpy(fc.data, ptr, sz);
            out.push_back(fc);
        }
    }

    if (fn &&
        [constantValues respondsToSelector:@selector(newNamedConstantArray)] &&
        [fn respondsToSelector:@selector(functionConstantsDictionary)]) {
        NSDictionary<NSString *, MTLFunctionConstant *> *dict = [fn functionConstantsDictionary];
        NSArray *named = [fcv newNamedConstantArray];
        for (id item in named) {
            id<NVMTLConstantValueEntrySPI> entry = static_cast<id<NVMTLConstantValueEntrySPI>>(item);
            if (![item respondsToSelector:@selector(name)] ||
                ![item respondsToSelector:@selector(dataType)] ||
                ![item respondsToSelector:@selector(data)]) {
                continue;
            }
            NSString *cname = [entry name];
            const void *ptr = [entry data];
            MTLFunctionConstant *meta = cname ? dict[cname] : nil;
            if (!meta || !ptr) {
                continue;
            }
            uint32_t sz = functionConstantByteSize([entry dataType]);
            if (sz > sizeof(NVAirFunctionConstant::data)) {
                sz = sizeof(NVAirFunctionConstant::data);
            }
            NVAirFunctionConstant fc {};
            fc.index = static_cast<uint32_t>(meta.index);
            fc.byte_size = sz;
            memcpy(fc.data, ptr, sz);
            out.push_back(fc);
        }
    }

    return out;
}

MTLComputePipelineReflection *_Nullable NVMTLBuildComputePipelineReflection(NVMTLDevice *device,
                                                                            id<MTLFunction> computeFunction,
                                                                            MTLPipelineOption options) {
    computeFunction = static_cast<id<MTLFunction>>(nvmtlUnwrapProxy(computeFunction));
    if (!device || !computeFunction) {
        return nil;
    }
    if ((options & (MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo)) == 0) {
        return nil;
    }
    if (![computeFunction respondsToSelector:@selector(reflectionData)]) {
        if ([computeFunction isKindOfClass:[NVMTLFunction class]]) {
            return static_cast<MTLComputePipelineReflection *>(
                [static_cast<NVMTLFunction *>(computeFunction) reflectionWithOptions:options]);
        }
        return nil;
    }
    id<NVMTLFunctionBitcodeSPI> spi = static_cast<id<NVMTLFunctionBitcodeSPI>>(computeFunction);
    id rdata = [spi reflectionData];
    if (!rdata) {
        return nil;
    }
    Class rCls = objc_lookUpClass("MTLComputePipelineReflectionInternal");
    SEL initSel = sel_registerName("initWithSerializedData:device:options:flags:");
    if (!rCls || ![rCls instancesRespondToSelector:initSel]) {
        return nil;
    }
    using InitFn = id (*)(id, SEL, id, id, NSUInteger, uint64_t);
    id obj = reinterpret_cast<InitFn>(objc_msgSend)(
        [rCls alloc], initSel, rdata, device, static_cast<NSUInteger>(options), 0ull);
    return static_cast<MTLComputePipelineReflection *>(obj);
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wdeprecated-implementations"

// Matches MTLRenderPipelineReflectionInternal::_flags bit layout.
static constexpr uint64_t kNVMTLRenderUsageFragWritesDepth = (1ull << 2);
static constexpr uint64_t kNVMTLRenderUsageVertRegSpill = (1ull << 3);
static constexpr uint64_t kNVMTLRenderUsageFragRegSpill = (1ull << 4);
static constexpr uint64_t kNVMTLRenderUsageVertWritesPointSize = (1ull << 7);

// Matches MTLComputePipelineReflectionInternal::_flags bit layout.
static constexpr uint64_t kNVMTLComputeUsageKernelRegSpill = (1ull << 0);
static constexpr uint64_t kNVMTLComputeUsageTgBarrier = (1ull << 1);

@interface NVMTLReflectionStructType : MTLStructType
@end

@implementation NVMTLReflectionStructType
- (MTLDataType)dataType {
    return MTLDataTypeStruct;
}
- (NSArray<MTLStructMember *> *)members {
    return @[];
}
- (nullable MTLStructMember *)memberByName:(NSString *)name {
    (void)name;
    return nil;
}
@end

@interface NVMTLReflectionPointerType : MTLPointerType
- (instancetype)initWithAccess:(MTLArgumentAccess)access
                     alignment:(NSUInteger)alignment
                      dataSize:(NSUInteger)dataSize
              isConstantBuffer:(BOOL)isConstantBuffer;
@end

@implementation NVMTLReflectionPointerType {
    MTLArgumentAccess _access;
    NSUInteger _alignment;
    NSUInteger _dataSize;
    BOOL _isConstantBuffer;
    NVMTLReflectionStructType *_elemStruct;
}

- (instancetype)initWithAccess:(MTLArgumentAccess)access
                     alignment:(NSUInteger)alignment
                      dataSize:(NSUInteger)dataSize
              isConstantBuffer:(BOOL)isConstantBuffer {
    self = [super init];
    if (!self) {
        return nil;
    }
    _access = access;
    _alignment = alignment;
    _dataSize = dataSize;
    _isConstantBuffer = isConstantBuffer;
    _elemStruct = [[NVMTLReflectionStructType alloc] init];
    return self;
}

- (MTLDataType)dataType {
    return MTLDataTypePointer;
}
- (MTLDataType)elementType {
    return MTLDataTypeStruct;
}
- (MTLArgumentAccess)access {
    return _access;
}
- (NSUInteger)alignment {
    return _alignment;
}
- (NSUInteger)dataSize {
    return _dataSize;
}
- (BOOL)elementIsArgumentBuffer {
    return NO;
}
- (BOOL)isConstantBuffer {
    return _isConstantBuffer;
}
- (nullable MTLStructType *)elementStructType {
    return _elemStruct;
}
- (nullable MTLArrayType *)elementArrayType {
    return nil;
}
- (nullable MTLType *)elementTypeDescription {
    return _elemStruct;
}
@end

@interface NVMTLReflectionTextureReferenceType : MTLTextureReferenceType
- (instancetype)initWithAccess:(MTLArgumentAccess)access
               textureDataType:(MTLDataType)textureDataType
                   textureType:(MTLTextureType)textureType
                isDepthTexture:(BOOL)isDepthTexture;
@end

@implementation NVMTLReflectionTextureReferenceType {
    MTLArgumentAccess _access;
    MTLDataType _textureDataType;
    MTLTextureType _textureType;
    BOOL _isDepthTexture;
}

- (instancetype)initWithAccess:(MTLArgumentAccess)access
               textureDataType:(MTLDataType)textureDataType
                   textureType:(MTLTextureType)textureType
                isDepthTexture:(BOOL)isDepthTexture {
    self = [super init];
    if (!self) {
        return nil;
    }
    _access = access;
    _textureDataType = textureDataType;
    _textureType = textureType;
    _isDepthTexture = isDepthTexture;
    return self;
}

- (MTLDataType)dataType {
    return MTLDataTypeTexture;
}
- (MTLDataType)textureDataType {
    return _textureDataType;
}
- (MTLTextureType)textureType {
    return _textureType;
}
- (MTLArgumentAccess)access {
    return _access;
}
- (BOOL)isDepthTexture {
    return _isDepthTexture;
}
@end

@interface NVMTLReflectionArgument : MTLArgument
- (instancetype)initWithAirBinding:(const NVAirBinding *)binding;
- (instancetype)initInactiveBuffer:(NSUInteger)index;
@end

@implementation NVMTLReflectionArgument {
    NSString *_name;
    MTLArgumentType _type;
    MTLArgumentAccess _access;
    NSUInteger _index;
    NSUInteger _arrayLength;
    NSUInteger _bufferDataSize;
    NSUInteger _alignment;
    BOOL _inactive;
    MTLTextureType _textureType;
    BOOL _isDepthTexture;
    BOOL _isConstantBuffer;
    MTLDataType _textureDataType;
    NVMTLReflectionPointerType *_pointerType;
    NVMTLReflectionTextureReferenceType *_textureRefType;
}

- (instancetype)initWithAirBinding:(const NVAirBinding *)binding {
    self = [super init];
    if (!self) {
        return nil;
    }
    _name = (binding && binding->name[0] != '\0') ? [NSString stringWithUTF8String:binding->name] : @"";
    _alignment = binding && binding->alignment ? binding->alignment : 16u;
    _textureType = binding && binding->texture_dimension == 3   ? MTLTextureType3D
                   : binding && binding->texture_dimension == 1 ? MTLTextureType1D
                                                                : MTLTextureType2D;
    _index = binding ? static_cast<NSUInteger>(binding->slot) : 0u;
    _arrayLength = (binding && binding->array_size > 1u) ? static_cast<NSUInteger>(binding->array_size) : 0u;
    _bufferDataSize = binding ? static_cast<NSUInteger>(binding->elem_size) : 0u;
    _isDepthTexture = (binding && binding->is_depth_texture) ? YES : NO;
    _isConstantBuffer = (binding && binding->kind == NVAIR_BINDING_BUFFER && binding->address_space == 2u) ? YES : NO;
    if (binding && binding->tex_data_type == 1u) {
        _textureDataType = MTLDataTypeInt;
    } else if (binding && binding->tex_data_type == 2u) {
        _textureDataType = MTLDataTypeUInt;
    } else {
        _textureDataType = MTLDataTypeFloat;
    }
    if (!binding) {
        _type = MTLArgumentTypeBuffer;
        _access = MTLArgumentAccessReadOnly;
        _pointerType = [[NVMTLReflectionPointerType alloc] initWithAccess:_access
                                                                alignment:_alignment
                                                                 dataSize:_bufferDataSize
                                                         isConstantBuffer:_isConstantBuffer];
        return self;
    }
    switch (binding->kind) {
    case NVAIR_BINDING_TEXTURE:
        _type = MTLArgumentTypeTexture;
        break;
    case NVAIR_BINDING_SAMPLER:
        _type = MTLArgumentTypeSampler;
        break;
    case NVAIR_BINDING_THREADGROUP:
        _type = MTLArgumentTypeThreadgroupMemory;
        break;
    case NVAIR_BINDING_BUFFER:
    case NVAIR_BINDING_INDIRECT_BUFFER:
    default:
        _type = MTLArgumentTypeBuffer;
        break;
    }
    switch (binding->access) {
    case NVAIR_ACCESS_WRITE:
        _access = MTLArgumentAccessWriteOnly;
        break;
    case NVAIR_ACCESS_READ_WRITE:
        _access = MTLArgumentAccessReadWrite;
        break;
    case NVAIR_ACCESS_READ:
    case NVAIR_ACCESS_SAMPLE:
    default:
        _access = MTLArgumentAccessReadOnly;
        break;
    }
    if (_type == MTLArgumentTypeBuffer) {
        _pointerType = [[NVMTLReflectionPointerType alloc] initWithAccess:_access
                                                                alignment:_alignment
                                                                 dataSize:_bufferDataSize
                                                         isConstantBuffer:_isConstantBuffer];
    } else if (_type == MTLArgumentTypeTexture) {
        _textureRefType = [[NVMTLReflectionTextureReferenceType alloc] initWithAccess:_access
                                                                      textureDataType:_textureDataType
                                                                          textureType:_textureType
                                                                       isDepthTexture:_isDepthTexture];
    }
    return self;
}

- (instancetype)initInactiveBuffer:(NSUInteger)index {
    self = [self initWithAirBinding:nullptr];
    if (self) {
        _index = index;
        _inactive = YES;
    }
    return self;
}

- (NSString *)name {
    return _name;
}
- (MTLArgumentType)type {
    return _type;
}
- (MTLArgumentAccess)access {
    return _access;
}
- (NSUInteger)index {
    return _index;
}
- (BOOL)isActive {
    return !_inactive;
}
- (BOOL)isUsed {
    return !_inactive;
}
- (BOOL)isArgument {
    return YES;
}
- (NSUInteger)arrayLength {
    return _arrayLength;
}
- (NSUInteger)bufferAlignment {
    return _alignment;
}
- (NSUInteger)bufferDataSize {
    return _bufferDataSize;
}
- (MTLDataType)bufferDataType {
    return MTLDataTypeStruct;
}
- (nullable MTLStructType *)bufferStructType {
    return _pointerType ? _pointerType.elementStructType : nil;
}
- (nullable MTLPointerType *)bufferPointerType {
    return _pointerType;
}
- (nullable MTLType *)dataTypeDescription {
    if (_pointerType) {
        return _pointerType;
    }
    return _textureRefType;
}
- (NSUInteger)threadgroupMemoryAlignment {
    return _alignment;
}
- (NSUInteger)threadgroupMemoryDataSize {
    return 0u;
}
- (MTLTextureType)textureType {
    return _textureType;
}
- (MTLDataType)textureDataType {
    return _textureDataType;
}
- (BOOL)isDepthTexture {
    return _isDepthTexture;
}
- (BOOL)isConstantBuffer {
    return _isConstantBuffer;
}
@end

@interface NVMTLComputePipelineReflectionImpl : MTLComputePipelineReflection
- (instancetype)initWithArguments:(NSArray<MTLArgument *> *)arguments usageFlags:(uint64_t)usageFlags;
- (instancetype)initWithArguments:(NSArray<MTLArgument *> *)arguments
                       usageFlags:(uint64_t)usageFlags
                 pluginReturnData:(nullable NSData *)pluginReturnData;
@end

@implementation NVMTLComputePipelineReflectionImpl {
    NSArray<MTLArgument *> *_arguments;
    NSData *_pluginReturnData;
    uint64_t _usageFlags;
}

- (instancetype)initWithArguments:(NSArray<MTLArgument *> *)arguments usageFlags:(uint64_t)usageFlags {
    return [self initWithArguments:arguments usageFlags:usageFlags pluginReturnData:nil];
}

- (instancetype)initWithArguments:(NSArray<MTLArgument *> *)arguments
                       usageFlags:(uint64_t)usageFlags
                 pluginReturnData:(nullable NSData *)pluginReturnData {
    self = [super init];
    if (!self) {
        return nil;
    }
    _arguments = arguments ? [arguments copy] : @[];
    _pluginReturnData = [pluginReturnData copy];
    _usageFlags = usageFlags;
    return self;
}

- (NSArray<MTLArgument *> *)arguments {
    return _arguments;
}
- (NSArray<id<MTLBinding>> *)bindings {
    return static_cast<NSArray<id<MTLBinding>> *>(_arguments);
}
- (nullable NSDictionary *)performanceStatistics {
    return nil;
}
- (nullable NSData *)pluginReturnData {
    return _pluginReturnData;
}
- (uint64_t)usageFlags {
    return _usageFlags;
}
@end

@interface NVMTLRenderPipelineReflectionImpl : MTLRenderPipelineReflection
- (instancetype)initWithVertexArguments:(NSArray<MTLArgument *> *)vertexArgs
                      fragmentArguments:(NSArray<MTLArgument *> *)fragmentArgs
                             usageFlags:(uint64_t)usageFlags;
@end

@implementation NVMTLRenderPipelineReflectionImpl {
    NSArray<MTLArgument *> *_vertexArguments;
    NSArray<MTLArgument *> *_fragmentArguments;
    uint64_t _usageFlags;
}

- (instancetype)initWithVertexArguments:(NSArray<MTLArgument *> *)vertexArgs
                      fragmentArguments:(NSArray<MTLArgument *> *)fragmentArgs
                             usageFlags:(uint64_t)usageFlags {
    self = [super init];
    if (!self) {
        return nil;
    }
    _vertexArguments = vertexArgs ? [vertexArgs copy] : @[];
    _fragmentArguments = fragmentArgs ? [fragmentArgs copy] : @[];
    _usageFlags = usageFlags;
    return self;
}

- (NSArray<MTLArgument *> *)vertexArguments {
    return _vertexArguments;
}
- (NSArray<MTLArgument *> *)fragmentArguments {
    return _fragmentArguments;
}
- (NSArray<id<MTLBinding>> *)vertexBindings {
    return static_cast<NSArray<id<MTLBinding>> *>(_vertexArguments);
}
- (NSArray<id<MTLBinding>> *)fragmentBindings {
    return static_cast<NSArray<id<MTLBinding>> *>(_fragmentArguments);
}
- (NSArray<MTLArgument *> *)tileArguments {
    return @[];
}
- (NSArray<id<MTLBinding>> *)tileBindings {
    return @[];
}
- (NSArray<id<MTLBinding>> *)objectBindings {
    return @[];
}
- (NSArray<id<MTLBinding>> *)meshBindings {
    return @[];
}
- (nullable NSDictionary *)performanceStatistics {
    return nil;
}
- (nullable NSData *)vertexPluginReturnData {
    return nil;
}
- (nullable NSData *)fragmentPluginReturnData {
    return nil;
}
- (uint64_t)usageFlags {
    return _usageFlags;
}
@end

static NSArray<MTLArgument *> *buildArgumentsFromAirReflection(const NVAirReflection *refl) NS_RETURNS_RETAINED {
    if (!refl || refl->num_bindings == 0u) {
        return @[];
    }
    const uint32_t n = (refl->num_bindings <= NVAIR_MAX_BINDINGS) ? refl->num_bindings : NVAIR_MAX_BINDINGS;
    NSMutableArray<MTLArgument *> *args = [[NSMutableArray alloc] initWithCapacity:n];
    for (uint32_t i = 0u; i < n; ++i) {
        NVMTLReflectionArgument *arg = [[NVMTLReflectionArgument alloc] initWithAirBinding:&refl->bindings[i]];
        if (arg) {
            [args addObject:arg];
        }
    }
    return args;
}

static NSData *openCLMetadata(id<MTLFunction> function,
                              const NVAirReflection &refl,
                              NSUInteger count) NS_RETURNS_RETAINED;

static MTLComputePipelineReflection *openCLReflection(id<MTLFunction> function, const NVAirShaderResult &result) {
    const auto &refl = result.reflection;
    if (!refl.num_bindings || refl.num_bindings > NVAIR_MAX_BINDINGS) {
        return nil;
    }
    // The queue indexes these entries even when printf or image metadata are inactive.
    NSMutableArray<MTLArgument *> *args = [[NSMutableArray alloc] initWithCapacity:refl.num_bindings + 2];
    for (NSUInteger slot = 0; slot < NVAIR_CL_USER_BUFFER_BASE; ++slot) {
        [args addObject:[[NVMTLReflectionArgument alloc] initInactiveBuffer:slot]];
    }
    for (uint32_t i = 0; i < refl.num_bindings; ++i) {
        const auto &binding = refl.bindings[i];
        NVMTLReflectionArgument *arg = [[NVMTLReflectionArgument alloc] initWithAirBinding:&binding];
        if (binding.kind == NVAIR_BINDING_BUFFER && binding.slot < NVAIR_CL_USER_BUFFER_BASE) {
            args[binding.slot] = arg;
        } else {
            [args addObject:arg];
        }
    }
    NSData *metadata = openCLMetadata(function, refl, args.count - NVAIR_CL_USER_BUFFER_BASE);
    uint64_t usage = (result.slm_size ? kNVMTLComputeUsageKernelRegSpill : 0) |
                     (result.num_control_barriers ? kNVMTLComputeUsageTgBarrier : 0);
    return [[NVMTLComputePipelineReflectionImpl alloc] initWithArguments:args
                                                              usageFlags:usage
                                                        pluginReturnData:metadata];
}

#pragma clang diagnostic pop

MTLRenderPipelineReflection *_Nullable NVMTLBuildRenderPipelineReflection(NVMTLDevice *device,
                                                                          MTLRenderPipelineDescriptor *descriptor,
                                                                          MTLPipelineOption options,
                                                                          NVMTLRenderPipelineState *_Nullable pso) {
    if (!device || !descriptor) {
        return nil;
    }
    if ((options & (MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo)) == 0) {
        return nil;
    }
    id vdata = nil;
    id fdata = nil;
    if (descriptor.vertexFunction && [descriptor.vertexFunction respondsToSelector:@selector(reflectionData)]) {
        vdata = [static_cast<id<NVMTLFunctionBitcodeSPI>>(descriptor.vertexFunction) reflectionData];
    }
    if (descriptor.fragmentFunction && [descriptor.fragmentFunction respondsToSelector:@selector(reflectionData)]) {
        fdata = [static_cast<id<NVMTLFunctionBitcodeSPI>>(descriptor.fragmentFunction) reflectionData];
    }
    if (!vdata && !fdata) {
        return pso ? pso.synthesizedReflection : nil;
    }
    Class rCls = objc_lookUpClass("MTLRenderPipelineReflectionInternal");
    SEL initSel = sel_registerName("initWithVertexData:fragmentData:serializedVertexDescriptor:device:options:flags:");
    if (!rCls || ![rCls instancesRespondToSelector:initSel]) {
        return pso ? pso.synthesizedReflection : nil;
    }
    using InitFn = id (*)(id, SEL, id, id, id, id, NSUInteger, uint64_t);
    const uint64_t flags = pso ? pso.reflectionUsageFlags : 0ull;
    id obj = reinterpret_cast<InitFn>(objc_msgSend)(
        [rCls alloc], initSel, vdata, fdata, nil, device, static_cast<NSUInteger>(options), flags);
    return obj ? static_cast<MTLRenderPipelineReflection *>(obj) : (pso ? pso.synthesizedReflection : nil);
}

static NSData *loadGLDBuiltinsBitcode(void) {
    static NSData *sData = nil;
    static dispatch_once_t sOnce;
    dispatch_once(&sOnce, ^{
        NSString *path =
            @"/System/Library/Extensions/AppleMetalOpenGLRenderer.bundle/Contents/Resources/GLDBuiltins.bc";
        NSData *d = [NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:nil];
        if (d && d.length >= 4u) {
            sData = d;
        }
    });
    return sData;
}

static bool payloadMayReferenceGLDBuiltins(NSData *payload) {
    if (!payload || payload.length < 4u) {
        return false;
    }
    const void *base = payload.bytes;
    const size_t len = payload.length;
    return memmem(base, len, "gld.", 4u) != nullptr ||
           memmem(base, len, "gld_", 4u) != nullptr ||
           memmem(base, len, "_impl", 5u) != nullptr ||
           memmem(base, len, "round_rt", 8u) != nullptr;
}

static NSData *extractNSDataFromBitcodeObj(id obj) {
    if (!obj) {
        return nil;
    }
    if ([obj isKindOfClass:[NSData class]]) {
        return static_cast<NSData *>(obj);
    }
    // dispatch_data_t returned by private Metal SPI can be copied safely via dispatch_data_apply.
    dispatch_data_t dd = static_cast<dispatch_data_t>(obj);
    size_t total = dispatch_data_get_size(dd);
    if (total == 0u) {
        return nil;
    }
    NSMutableData *buf = [NSMutableData dataWithCapacity:total];
    dispatch_data_apply(dd, ^bool(dispatch_data_t, size_t, const void *ptr, size_t sz) {
        [buf appendBytes:ptr length:sz];
        return true;
    });
    return buf;
}

static void extractFunctionPayload(id<MTLFunction> fn,
                                   NSData *_Nullable *outPayload,
                                   BOOL *outIsMetallib,
                                   NSString *_Nullable *outEntryName,
                                   std::vector<NVAirFunctionConstant> &outConsts) {
    fn = static_cast<id<MTLFunction>>(nvmtlUnwrapProxy(fn));
    if (!fn) {
        return;
    }
    NSData *payload = nil;
    BOOL isMetallib = NO;
    NSString *entryName = [fn name];

    if ([fn isKindOfClass:[NVMTLFunction class]]) {
        NVMTLFunction *nvfn = static_cast<NVMTLFunction *>(fn);
        payload = nvfn.bitcodeData;
        isMetallib = nvfn.isMetallib;
        entryName = nvfn.name;
        if (nvfn.functionConstants) {
            outConsts = *nvfn.functionConstants;
        }
    } else {
        id<NVMTLFunctionBitcodeSPI> spi = static_cast<id<NVMTLFunctionBitcodeSPI>>(fn);
        if ([fn respondsToSelector:@selector(bitcodeData)]) {
            payload = extractNSDataFromBitcodeObj([spi bitcodeData]);
        }
        if ((!payload || payload.length == 0u) && [fn respondsToSelector:@selector(precompiledOutput)]) {
            payload = extractNSDataFromBitcodeObj([spi precompiledOutput]);
        }
        if ([fn respondsToSelector:@selector(functionConstantValues)]) {
            id fcvObj = [spi functionConstantValues];
            if ([fcvObj isKindOfClass:[MTLFunctionConstantValues class]]) {
                outConsts = extractFunctionConstants(static_cast<MTLFunctionConstantValues *>(fcvObj), fn);
            }
        }
    }

    if (outPayload)
        *outPayload = payload;
    if (outIsMetallib)
        *outIsMetallib = isMetallib;
    if (outEntryName)
        *outEntryName = entryName;
}

static NSData *extractDynamicLibraryMtlb(id<MTLDynamicLibrary> dylib) {
    if (!dylib) {
        return nil;
    }
    if ([dylib isKindOfClass:[NVMTLDynamicLibrary class]]) {
        return static_cast<NVMTLDynamicLibrary *>(dylib).nvMetallibData;
    }
    SEL binSel = sel_registerName("binaryData");
    if ([dylib respondsToSelector:binSel]) {
        id obj = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(dylib, binSel);
        if ([obj isKindOfClass:[NSData class]] && static_cast<NSData *>(obj).length >= 4u) {
            return static_cast<NSData *>(obj);
        }
    }
    SEL airSel = sel_registerName("airData");
    if ([dylib respondsToSelector:airSel]) {
        id obj = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(dylib, airSel);
        if ([obj isKindOfClass:[NSData class]] && static_cast<NSData *>(obj).length >= 4u) {
            return static_cast<NSData *>(obj);
        }
    }
    return nil;
}

static uint64_t computeFunctionHandleId(id<MTLFunction> fn) {
    if (!fn) {
        return 0ull;
    }
    NSData *payload = nil;
    BOOL isMetallib = NO;
    NSString *entryName = nil;
    std::vector<NVAirFunctionConstant> fconsts;
    extractFunctionPayload(fn, &payload, &isMetallib, &entryName, fconsts);
    (void)isMetallib;
    const char *cname = entryName.length > 0u ? entryName.UTF8String : "";
    return nvair_visible_function_id(cname,
                                     payload ? payload.bytes : nullptr,
                                     payload ? payload.length : 0u,
                                     fconsts.empty() ? nullptr : fconsts.data(),
                                     static_cast<uint32_t>(fconsts.size()));
}

@interface MTLComputePipelineDescriptor (NVMTLOpenCL)
@property(nonatomic, readonly) BOOL openCLModeEnabled;
@end

static BOOL usesOpenCL(MTLComputePipelineDescriptor *descriptor) {
    return [descriptor respondsToSelector:@selector(openCLModeEnabled)] && descriptor.openCLModeEnabled;
}

static NVAirShaderResult *compileFunctionToAirEx(NVMTLDevice *device,
                                                 id<MTLFunction> fn,
                                                 MTLLinkedFunctions *_Nullable linkedFunctions,
                                                 NSArray<id<MTLDynamicLibrary>> *_Nullable preloadedLibraries,
                                                 NSArray<id<MTLBinaryArchive>> *_Nullable binaryArchives,
                                                 MTLPipelineOption pipelineOptions,
                                                 uint16_t maxThreadsPerGroup,
                                                 const uint16_t *_Nullable workgroupOverride,
                                                 BOOL hasObjectShader,
                                                 const NVAirStageIO *_Nullable prevStageOutputs,
                                                 uint32_t numPrevStageOutputs,
                                                 const uint32_t *_Nullable prevStagePrimOmap,
                                                 std::unordered_map<std::string, uint64_t> *_Nullable outLinkedNameToId,
                                                 uint8_t *_Nullable outCacheKey,
                                                 NSError *_Nullable *_Nullable error,
                                                 BOOL disableHwCbufs = NO,
                                                 BOOL disableSmemScratch = NO,
                                                 BOOL nonuniform = NO,
                                                 uint8_t maxBufferAlign = 0u,
                                                 BOOL openCL = NO) {
    if (!device || !fn) {
        return nullptr;
    }

    NVAirCompileOptions opts {};
    opts.cache_dir = device.shaderCacheDir;
    opts.max_total_threads_per_threadgroup = maxThreadsPerGroup;
    opts.disable_tensor_cores = device.disableTensorCores ? true : false;
    opts.disable_hw_cbufs = disableHwCbufs ? true : false;
    static const bool sNoSmemScratch = []() {
        const char *e = getenv("NVMTL_NO_SMEM_SCRATCH");
        return e && e[0] == '1';
    }();
    opts.disable_smem_scratch = (disableSmemScratch || sNoSmemScratch) ? true : false;
    opts.nonuniform_dispatch = nonuniform;
    opts.max_buffer_align = maxBufferAlign;
    opts.opencl_mode = openCL;
    opts.has_object_shader = hasObjectShader ? true : false;
    opts.prev_stage_outputs = prevStageOutputs;
    opts.num_prev_stage_outputs = numPrevStageOutputs;
    if (prevStagePrimOmap) {
        memcpy(opts.prev_stage_prim_omap, prevStagePrimOmap, sizeof(opts.prev_stage_prim_omap));
    }
    if (workgroupOverride && workgroupOverride[0] > 0u) {
        opts.workgroup_size_override[0] = workgroupOverride[0];
        opts.workgroup_size_override[1] = workgroupOverride[1] ? workgroupOverride[1] : 1u;
        opts.workgroup_size_override[2] = workgroupOverride[2] ? workgroupOverride[2] : 1u;
    }

    NSData *payload = nil;
    BOOL isMetallib = NO;
    NSString *entryName = nil;
    std::vector<NVAirFunctionConstant> fconsts;
    extractFunctionPayload(fn, &payload, &isMetallib, &entryName, fconsts);

    if (!payload || payload.length == 0u) {
        if (error) {
            *error = [NSError errorWithDomain:@"NVMTLDriver"
                                         code:NVAIR_ERR_PARSE_BITCODE
                                     userInfo:@ {NSLocalizedDescriptionKey : @"Function has no AIR bitcode payload"}];
        }
        return nullptr;
    }

    const BOOL isGLIR = [fn isKindOfClass:[NVMTLFunction class]] && static_cast<NVMTLFunction *>(fn).isGLIR;
    if (!isGLIR && entryName.length > 0u) {
        opts.entry_name = entryName.UTF8String;
    }
    if (!fconsts.empty()) {
        opts.function_constants = fconsts.data();
        opts.num_function_constants = static_cast<uint32_t>(fconsts.size());
    }

    NSMutableArray<NSData *> *linkedPayloads = [NSMutableArray array];
    NSMutableArray<NSString *> *linkedNames = [NSMutableArray array];
    std::vector<std::vector<NVAirFunctionConstant>> linkedConsts;
    std::vector<NVAirLinkedFunction> linkedEntries;
    std::unordered_set<uint64_t> seenFuncIds;

    if (linkedFunctions) {
        NSMutableArray<id<MTLFunction>> *allLinked = [NSMutableArray array];
        if (linkedFunctions.functions.count > 0u) {
            [allLinked addObjectsFromArray:linkedFunctions.functions];
        }
        if (linkedFunctions.privateFunctions.count > 0u) {
            [allLinked addObjectsFromArray:linkedFunctions.privateFunctions];
        }
        if (linkedFunctions.binaryFunctions.count > 0u) {
            [allLinked addObjectsFromArray:linkedFunctions.binaryFunctions];
        }
        if (linkedFunctions.groups.count > 0u) {
            for (NSString *gkey in linkedFunctions.groups) {
                NSArray<id<MTLFunction>> *garr = linkedFunctions.groups[gkey];
                if (garr.count > 0u) {
                    [allLinked addObjectsFromArray:garr];
                }
            }
        }
        for (id<MTLFunction> lf in allLinked) {
            NSData *lpayload = nil;
            BOOL lIsMetallib = NO;
            NSString *lname = nil;
            std::vector<NVAirFunctionConstant> lconsts;
            extractFunctionPayload(lf, &lpayload, &lIsMetallib, &lname, lconsts);
            (void)lIsMetallib;
            if (!lpayload || lpayload.length == 0u) {
                continue;
            }
            const char *cname = lname.length > 0u ? lname.UTF8String : "";
            const uint64_t fid = nvair_visible_function_id(cname,
                                                           lpayload.bytes,
                                                           lpayload.length,
                                                           lconsts.empty() ? nullptr : lconsts.data(),
                                                           static_cast<uint32_t>(lconsts.size()));
            if (lname.length > 0u && !seenFuncIds.insert(fid).second) {
                continue;
            }
            if (outLinkedNameToId && cname[0] != '\0' && outLinkedNameToId->find(cname) == outLinkedNameToId->end()) {
                (*outLinkedNameToId)[cname] = fid;
            }
            [linkedPayloads addObject:lpayload];
            [linkedNames addObject:(lname ? lname : @"")];
            linkedConsts.push_back(std::move(lconsts));
            NVAirLinkedFunction entry {};
            entry.name = (lname.length > 0u) ? linkedNames.lastObject.UTF8String : nullptr;
            entry.bitcode = lpayload.bytes;
            entry.bitcode_size = lpayload.length;
            entry.function_id = fid;
            linkedEntries.push_back(entry);
        }
    }

    if (preloadedLibraries.count > 0u) {
        for (id<MTLDynamicLibrary> dylib in preloadedLibraries) {
            NSData *mtlb = extractDynamicLibraryMtlb(dylib);
            if (!mtlb || mtlb.length < 4u) {
                continue;
            }
            uint32_t total = 0u;
            if (nvair_metallib_list(mtlb.bytes, mtlb.length, nullptr, 0u, &total) != NVAIR_OK || total == 0u) {
                continue;
            }
            std::vector<NVAirMetallibEntry> slices(total);
            uint32_t readCount = 0u;
            if (nvair_metallib_list(mtlb.bytes, mtlb.length, slices.data(), total, &readCount) != NVAIR_OK) {
                continue;
            }
            slices.resize(readCount);
            [linkedPayloads addObject:mtlb];
            for (const NVAirMetallibEntry &sl : slices) {
                if (sl.name[0] == '\0') {
                    continue;
                }
                const uint64_t fid = nvair_visible_function_id(sl.name, mtlb.bytes, mtlb.length, nullptr, 0u);
                if (!seenFuncIds.insert(fid).second) {
                    continue;
                }
                if (outLinkedNameToId && outLinkedNameToId->find(sl.name) == outLinkedNameToId->end()) {
                    (*outLinkedNameToId)[sl.name] = fid;
                }
                NSString *sname = [NSString stringWithUTF8String:sl.name];
                [linkedNames addObject:sname];
                linkedConsts.emplace_back();
                NVAirLinkedFunction entry {};
                entry.name = linkedNames.lastObject.UTF8String;
                entry.bitcode = mtlb.bytes;
                entry.bitcode_size = mtlb.length;
                entry.function_id = fid;
                linkedEntries.push_back(entry);
            }
        }
    }

    if (isGLIR && payloadMayReferenceGLDBuiltins(payload)) {
        NSData *gldBc = loadGLDBuiltinsBitcode();
        if (gldBc && gldBc.length >= 4u) {
            [linkedPayloads addObject:gldBc];
            [linkedNames addObject:@"__gld_builtins"];
            linkedConsts.emplace_back();
            NVAirLinkedFunction entry {};
            entry.name = linkedNames.lastObject.UTF8String;
            entry.bitcode = gldBc.bytes;
            entry.bitcode_size = gldBc.length;
            entry.function_id = nvair_visible_function_id("__gld_builtins", gldBc.bytes, gldBc.length, nullptr, 0u);
            linkedEntries.push_back(entry);
        }
    }

    for (size_t i = 0u; i < linkedEntries.size(); ++i) {
        if (!linkedConsts[i].empty()) {
            linkedEntries[i].function_constants = linkedConsts[i].data();
            linkedEntries[i].num_function_constants = static_cast<uint32_t>(linkedConsts[i].size());
        }
    }
    if (!linkedEntries.empty()) {
        opts.linked_functions = linkedEntries.data();
        opts.num_linked_functions = static_cast<uint32_t>(linkedEntries.size());
    }

    const uint8_t *bytes = static_cast<const uint8_t *>(payload.bytes);
    if (!isMetallib && payload.length >= 4u && memcmp(bytes, "MTLB", 4u) == 0) {
        isMetallib = YES;
    }

    uint8_t cacheKey[32] {};
    const BOOL hasKey = (outCacheKey || binaryArchives.count) &&
                        nvair_compute_cache_key(
                            device.airCompiler, payload.bytes, payload.length, isMetallib, &opts, cacheKey) == NVAIR_OK;
    if (hasKey && outCacheKey) {
        memcpy(outCacheKey, cacheKey, sizeof(cacheKey));
    }

    if (hasKey && binaryArchives.count > 0u) {
        auto findArchivedResult = [&](const uint8_t key[32]) -> NVAirShaderResult * {
            for (id<MTLBinaryArchive> arch in binaryArchives) {
                if ([arch isKindOfClass:[NVMTLBinaryArchive class]]) {
                    if (auto *hit = [static_cast<NVMTLBinaryArchive *>(arch) copyResultForKey:key]) {
                        return hit;
                    }
                }
            }
            return nullptr;
        };
        if (auto *hit = findArchivedResult(cacheKey)) {
            return hit;
        }
        // Only accept older code when the original AIR proves its bindings and dispatch semantics compatible.
        uint8_t legacyKey[32] {};
        for (auto makeKey :
             {nvair_compute_v3_archive_key, nvair_compute_v2_archive_key, nvair_compute_compatible_archive_key}) {
            if (makeKey(device.airCompiler, payload.bytes, payload.length, isMetallib, &opts, legacyKey) == NVAIR_OK) {
                if (auto *hit = findArchivedResult(legacyKey)) {
                    return hit;
                }
            }
        }
    }

    if ((pipelineOptions & MTLPipelineOptionFailOnBinaryArchiveMiss) != 0) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorUnexpectedElement
                                     userInfo:@ {
                                         NSLocalizedDescriptionKey :
                                             [NSString stringWithFormat:@"Function '%@' not found in binary archives",
                                                                        entryName ? entryName : @""]
                                     }];
        }
        return nullptr;
    }

    NVAirShaderResult *result = nullptr;
    NVAirStatus st = isMetallib
                         ? nvair_compile_metallib(device.airCompiler, payload.bytes, payload.length, &opts, &result)
                         : nvair_compile_bitcode(device.airCompiler, payload.bytes, payload.length, &opts, &result);

    if (st != NVAIR_OK || !result) {
        NSString *msg = (result && result->error_msg[0])
                            ? [NSString stringWithUTF8String:result->error_msg]
                            : [NSString stringWithFormat:@"AIR-to-NAK compilation failed (%d)", static_cast<int>(st)];
        if (result) {
            nvair_result_destroy(result);
        }
        if (error) {
            *error = [NSError errorWithDomain:@"NVMTLDriver"
                                         code:static_cast<NSInteger>(st)
                                     userInfo:@ {NSLocalizedDescriptionKey : msg}];
        }
        return nullptr;
    }

    return result;
}

static NVAirShaderResult *compileFunctionToAir(NVMTLDevice *device,
                                               id<MTLFunction> fn,
                                               MTLLinkedFunctions *_Nullable linkedFunctions,
                                               NSArray<id<MTLDynamicLibrary>> *_Nullable preloadedLibraries,
                                               NSArray<id<MTLBinaryArchive>> *_Nullable binaryArchives,
                                               MTLPipelineOption pipelineOptions,
                                               uint16_t maxThreadsPerGroup,
                                               std::unordered_map<std::string, uint64_t> *_Nullable outLinkedNameToId,
                                               uint8_t *_Nullable outCacheKey,
                                               NSError *_Nullable *_Nullable error,
                                               BOOL disableHwCbufs = NO,
                                               BOOL disableSmemScratch = NO,
                                               BOOL nonuniform = NO,
                                               uint8_t maxBufferAlign = 0u,
                                               BOOL openCL = NO,
                                               const uint16_t *_Nullable requiredThreads = nullptr) {
    return compileFunctionToAirEx(device,
                                  fn,
                                  linkedFunctions,
                                  preloadedLibraries,
                                  binaryArchives,
                                  pipelineOptions,
                                  maxThreadsPerGroup,
                                  requiredThreads,
                                  NO,
                                  nullptr,
                                  0u,
                                  nullptr,
                                  outLinkedNameToId,
                                  outCacheKey,
                                  error,
                                  disableHwCbufs,
                                  disableSmemScratch,
                                  nonuniform,
                                  maxBufferAlign,
                                  openCL);
}

static bool reflectionHasStorageWrites(const NVAirReflection &refl) {
    for (uint32_t bi = 0u; bi < refl.num_bindings; ++bi) {
        const NVAirBinding &b = refl.bindings[bi];
        if ((b.kind == NVAIR_BINDING_BUFFER || b.kind == NVAIR_BINDING_INDIRECT_BUFFER) && b.address_space != 2u) {
            if (b.access == NVAIR_ACCESS_WRITE || b.access == NVAIR_ACCESS_READ_WRITE) {
                return true;
            }
        } else if (b.kind == NVAIR_BINDING_TEXTURE) {
            if (b.access == NVAIR_ACCESS_WRITE || b.access == NVAIR_ACCESS_READ_WRITE) {
                return true;
            }
        }
    }
    return false;
}

static uint32_t computeWriteBufMask(const NVAirReflection &refl) {
    uint32_t mask = 0u;
    for (uint32_t bi = 0u; bi < refl.num_bindings; ++bi) {
        const NVAirBinding &b = refl.bindings[bi];
        if ((b.kind == NVAIR_BINDING_BUFFER || b.kind == NVAIR_BINDING_INDIRECT_BUFFER) &&
            b.address_space != 2u &&
            (b.access == NVAIR_ACCESS_WRITE || b.access == NVAIR_ACCESS_READ_WRITE) &&
            b.slot < NV_ROOT_CBUF_MAX_BUFFERS) {
            const uint32_t cnt = b.array_size ? b.array_size : 1u;
            for (uint32_t k = 0u; k < cnt && b.slot + k < NV_ROOT_CBUF_MAX_BUFFERS; ++k) {
                mask |= (1u << (b.slot + k));
            }
        }
    }
    return mask;
}

static void computeWriteTexMask(const NVAirReflection &refl, uint64_t outMask[2]) {
    outMask[0] = 0ull;
    outMask[1] = 0ull;
    for (uint32_t bi = 0u; bi < refl.num_bindings; ++bi) {
        const NVAirBinding &b = refl.bindings[bi];
        if (b.kind == NVAIR_BINDING_TEXTURE &&
            (b.access == NVAIR_ACCESS_WRITE || b.access == NVAIR_ACCESS_READ_WRITE) &&
            b.slot < NV_ROOT_CBUF_MAX_TEXTURES) {
            const uint32_t cnt = b.array_size ? b.array_size : 1u;
            for (uint32_t k = 0u; k < cnt && b.slot + k < NV_ROOT_CBUF_MAX_TEXTURES; ++k) {
                const uint32_t s = b.slot + k;
                outMask[s >> 6] |= (1ull << (s & 63u));
            }
        }
    }
}

static bool reflectionHasIndirectArgBuf(const NVAirReflection &refl) {
    for (uint32_t bi = 0u; bi < refl.num_bindings; ++bi) {
        if (refl.bindings[bi].kind == NVAIR_BINDING_INDIRECT_BUFFER) {
            return true;
        }
    }
    return false;
}

static uint32_t computeActiveNonHwCbufMask(const NVAirReflection &refl, const NVMTLStageHwCbufs &hwCbufs) {
    uint32_t mask = 0u;
    for (uint32_t bi = 0u; bi < refl.num_bindings; ++bi) {
        const NVAirBinding &b = refl.bindings[bi];
        if ((b.kind == NVAIR_BINDING_BUFFER || b.kind == NVAIR_BINDING_INDIRECT_BUFFER) &&
            b.slot < NV_ROOT_CBUF_MAX_BUFFERS) {
            const uint32_t cnt = b.array_size ? b.array_size : 1u;
            for (uint32_t k = 0u; k < cnt && b.slot + k < NV_ROOT_CBUF_MAX_BUFFERS; ++k) {
                mask |= (1u << (b.slot + k));
            }
        }
    }
    return mask & ~hwCbufs.hw_cbuf_only_slot_mask;
}

static void copyReflectionHwCbufs(const NVAirReflection &refl, NVMTLStageHwCbufs *dst) {
    memset(dst, 0, sizeof(*dst));
    uint8_t n = refl.num_hw_cbufs;
    if (n > NV_MAX_HW_CBUFS) {
        n = NV_MAX_HW_CBUFS;
    }
    dst->num_cbufs = n;
    dst->hw_cbuf_only_bits = refl.hw_cbuf_only_bits;
    uint32_t slotMask = 0u;
    for (uint8_t i = 0u; i < n; ++i) {
        dst->slots[i] = refl.hw_cbuf_slots[i];
        dst->max_bytes[i] = refl.hw_cbuf_max_bytes[i];
        if ((refl.hw_cbuf_only_bits & (1u << i)) != 0u && refl.hw_cbuf_slots[i] < NV_ROOT_CBUF_MAX_BUFFERS) {
            slotMask |= (1u << refl.hw_cbuf_slots[i]);
        }
    }
    dst->hw_cbuf_only_slot_mask = slotMask;
}

@implementation NVMTLFunction {
    NVMTLDevice *_nvDevice;
    NSString *_name;
    MTLFunctionType _functionType;
    NSData *_bitcodeData;
    BOOL _isMetallib;
    BOOL _isGLIR;
    NSData *_pluginData;
    NSData *_inputsDescription;
    uint8_t _bitcodeType;
    std::vector<NVAirFunctionConstant> _constants;
}

@synthesize label = _label;

- (NVMTLDevice *)nvDevice {
    return _nvDevice;
}
- (id)device {
    return _nvDevice;
}
- (NSString *)name {
    return _name;
}
- (MTLFunctionType)functionType {
    return _functionType;
}
- (NSData *)bitcodeData {
    return _bitcodeData;
}
- (BOOL)isMetallib {
    return _isMetallib;
}
- (BOOL)isGLIR {
    return _isGLIR;
}
- (nullable NSData *)pluginData {
    return _pluginData;
}
- (nullable NSData *)inputsDescription {
    return _inputsDescription;
}
- (uint8_t)bitcodeType {
    return _bitcodeType;
}
- (const std::vector<NVAirFunctionConstant> *)functionConstants {
    return &_constants;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device
                          name:(NSString *)name
                         stage:(NVAirStage)stage
                   bitcodeData:(NSData *)bitcodeData
                    isMetallib:(BOOL)isMetallib
             functionConstants:(const std::vector<NVAirFunctionConstant> *)constants {
    return [self initWithDevice:device
                           name:name
                          stage:stage
                    bitcodeData:bitcodeData
                     isMetallib:isMetallib
                         isGLIR:NO
              inputsDescription:nil
              functionConstants:constants];
}

- (instancetype)initWithDevice:(NVMTLDevice *)device
                          name:(NSString *)name
                         stage:(NVAirStage)stage
                   bitcodeData:(NSData *)bitcodeData
                    isMetallib:(BOOL)isMetallib
                        isGLIR:(BOOL)isGLIR
             functionConstants:(const std::vector<NVAirFunctionConstant> *)constants {
    return [self initWithDevice:device
                           name:name
                          stage:stage
                    bitcodeData:bitcodeData
                     isMetallib:isMetallib
                         isGLIR:isGLIR
              inputsDescription:nil
              functionConstants:constants];
}

- (instancetype)initWithDevice:(NVMTLDevice *)device
                          name:(NSString *)name
                         stage:(NVAirStage)stage
                   bitcodeData:(NSData *)bitcodeData
                    isMetallib:(BOOL)isMetallib
                        isGLIR:(BOOL)isGLIR
             inputsDescription:(nullable NSData *)inputsDescription
             functionConstants:(const std::vector<NVAirFunctionConstant> *)constants {
    self = [super init];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _name = [name copy];
    _functionType = toMtlFunctionType(stage);
    _bitcodeData = bitcodeData;
    _isMetallib = isMetallib;
    _isGLIR = isGLIR;
    _pluginData = nil;
    _inputsDescription = inputsDescription ? [inputsDescription copy] : nil;
    _bitcodeType = 0u;
    if (constants) {
        _constants = *constants;
    }
    return self;
}

- (nullable id<MTLFunction>)newFunctionWithPluginData:(nullable NSData *)pluginData bitcodeType:(uint8_t)bitcodeType {
    NVAirStage stage = NVAIR_STAGE_COMPUTE;
    if (_functionType == MTLFunctionTypeVertex) {
        stage = NVAIR_STAGE_VERTEX;
    } else if (_functionType == MTLFunctionTypeFragment) {
        stage = NVAIR_STAGE_FRAGMENT;
    } else if (_functionType == static_cast<MTLFunctionType>(6)) {
        stage = NVAIR_STAGE_OBJECT;
    } else if (_functionType == static_cast<MTLFunctionType>(7)) {
        stage = NVAIR_STAGE_MESH;
    }
    NVMTLFunction *clone = [[NVMTLFunction alloc] initWithDevice:_nvDevice
                                                            name:_name
                                                           stage:stage
                                                     bitcodeData:_bitcodeData
                                                      isMetallib:_isMetallib
                                                          isGLIR:_isGLIR
                                               inputsDescription:_inputsDescription
                                               functionConstants:&_constants];
    if (!clone) {
        return nil;
    }
    NSData *pd = extractNSDataFromBitcodeObj(pluginData);
    clone->_pluginData = pd ? [pd copy] : nil;
    clone->_bitcodeType = bitcodeType;
    clone.label = _label;
    return static_cast<id<MTLFunction>>(clone);
}

- (nullable id)reflectionWithOptions:(MTLPipelineOption)options {
    if (!_nvDevice) {
        return nil;
    }
    NVAirShaderResult *res = compileFunctionToAir(
        _nvDevice, static_cast<id<MTLFunction>>(self), nil, nil, nil, options, 0u, nullptr, nullptr, nullptr);
    if (!res) {
        return nil;
    }
    uint64_t usageFlags = 0ull;
    if (res->slm_size > 0u) {
        usageFlags |= kNVMTLComputeUsageKernelRegSpill;
    }
    if (res->num_control_barriers > 0u) {
        usageFlags |= kNVMTLComputeUsageTgBarrier;
    }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    NSArray<MTLArgument *> *args = buildArgumentsFromAirReflection(&res->reflection);
#pragma clang diagnostic pop
    nvair_result_destroy(res);
    return [[NVMTLComputePipelineReflectionImpl alloc] initWithArguments:args usageFlags:usageFlags];
}

- (nullable id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex {
    if (!_nvDevice || !_bitcodeData || _bitcodeData.length == 0u) {
        return nil;
    }
    NVAirArgBufferReflection *refl = nullptr;
    NVAirStatus st = nvair_reflect_arg_buffer(_bitcodeData.bytes,
                                              _bitcodeData.length,
                                              _isMetallib ? true : false,
                                              _name ? _name.UTF8String : nullptr,
                                              static_cast<uint32_t>(bufferIndex),
                                              &refl);
    if (st != NVAIR_OK || !refl) {
        return nil;
    }
    NVMTLIndirectArgumentBufferLayout *layout =
        [[NVMTLIndirectArgumentBufferLayout alloc] initWithAirReflection:refl layoutIndex:0u device:_nvDevice];
    nvair_arg_buffer_reflection_destroy(refl);
    if (!layout) {
        return nil;
    }
    return [_nvDevice newArgumentEncoderWithLayout:layout];
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
- (nullable id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex
                                                          reflection:(MTLAutoreleasedArgument *_Nullable)reflection {
    if (reflection) {
        *reflection = nil;
    }
    return [self newArgumentEncoderWithBufferIndex:bufferIndex];
}
#pragma clang diagnostic pop

@end

@implementation NVMTLLibrary {
    NVMTLDevice *_nvDevice;
    NSData *_metallibData;
    std::vector<NVAirMetallibEntry> _entries;
    NSArray<NSString *> *_functionNames;
}

@synthesize label = _label;

- (NVMTLDevice *)nvDevice {
    return _nvDevice;
}
- (id)device {
    return _nvDevice;
}
- (NSArray<NSString *> *)functionNames {
    return _functionNames;
}
- (NSData *)metallibData {
    return _metallibData;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                           metallibData:(NSData *)data
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device || !data || data.length == 0u) {
        if (error) {
            *error = [NSError errorWithDomain:@"NVMTLDriver"
                                         code:NVAIR_ERR_PARSE_METALLIB
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid metallib payload"}];
        }
        return nil;
    }

    uint32_t total = 0u;
    NVAirStatus st = nvair_metallib_list(data.bytes, data.length, nullptr, 0u, &total);
    if (st != NVAIR_OK) {
        if (error) {
            *error = [NSError errorWithDomain:@"NVMTLDriver"
                                         code:static_cast<NSInteger>(st)
                                     userInfo:@{NSLocalizedDescriptionKey : @"Failed to parse metallib container"}];
        }
        return nil;
    }

    self = [super init];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _metallibData = [data copy];
    if (total > 0u) {
        _entries.resize(total);
        uint32_t readCount = 0u;
        st = nvair_metallib_list(_metallibData.bytes, _metallibData.length, _entries.data(), total, &readCount);
        if (st != NVAIR_OK) {
            if (error) {
                *error =
                    [NSError errorWithDomain:@"NVMTLDriver"
                                        code:static_cast<NSInteger>(st)
                                    userInfo:@{NSLocalizedDescriptionKey : @"Failed to enumerate metallib entries"}];
            }
            return nil;
        }
        _entries.resize(readCount);
    }

    NSMutableArray<NSString *> *names = [NSMutableArray arrayWithCapacity:_entries.size()];
    for (const NVAirMetallibEntry &e : _entries) {
        [names addObject:[NSString stringWithUTF8String:e.name]];
    }
    _functionNames = [names copy];
    return self;
}

- (nullable id<MTLFunction>)newFunctionWithName:(NSString *)functionName {
    return [self newFunctionWithName:functionName constantValues:nil error:nil];
}

- (nullable id<MTLFunction>)newFunctionWithName:(NSString *)name
                                 constantValues:(MTLFunctionConstantValues *)constantValues
                                          error:(NSError *_Nullable *_Nullable)error {
    if (!name) {
        return nil;
    }

    std::vector<NVAirFunctionConstant> consts = extractFunctionConstants(constantValues, nil);
    const char *target = name.UTF8String;
    for (const NVAirMetallibEntry &e : _entries) {
        if (strcmp(e.name, target) == 0) {
            return static_cast<id<MTLFunction>>([[NVMTLFunction alloc]
                   initWithDevice:_nvDevice
                             name:name
                            stage:e.stage
                      bitcodeData:_metallibData
                       isMetallib:YES
                functionConstants:(consts.empty() ? nullptr : &consts)]);
        }
    }

    if (error) {
        *error = [NSError errorWithDomain:@"NVMTLDriver"
                                     code:NVAIR_ERR_ENTRY_NOT_FOUND
                                 userInfo:@{
                                     NSLocalizedDescriptionKey :
                                         [NSString stringWithFormat:@"Function '%@' not found in library", name]
                                 }];
    }
    return nil;
}

@end

struct NVMTLMeshWgKey {
    uint16_t obj[3];
    uint16_t mesh[3];
    bool operator==(const NVMTLMeshWgKey &o) const {
        return obj[0] == o.obj[0] &&
               obj[1] == o.obj[1] &&
               obj[2] == o.obj[2] &&
               mesh[0] == o.mesh[0] &&
               mesh[1] == o.mesh[1] &&
               mesh[2] == o.mesh[2];
    }
};

struct NVMTLMeshVariantEntry {
    NVMTLMeshWgKey key;
    NVMTLRenderPipelineHW hw;
    NVMTLBuffer *objBuf;
    NVMTLBuffer *meshBuf;
};

@implementation NVMTLRenderPipelineState {
    NVMTLDevice *_nvDevice;
    NVMTLRenderPipelineHW _hwPipeline;
    NVMTLBuffer *_vertexShaderBuffer;
    NVMTLBuffer *_fragmentShaderBuffer;
    NVMTLBuffer *_objectShaderBuffer;
    NVMTLBuffer *_meshShaderBuffer;
    id<MTLFunction> _objectFunction;
    id<MTLFunction> _meshFunction;
    MTLLinkedFunctions *_objectLinkedFunctions;
    MTLLinkedFunctions *_meshLinkedFunctions;
    NSArray<id<MTLDynamicLibrary>> *_objectPreloadedLibraries;
    NSArray<id<MTLDynamicLibrary>> *_meshPreloadedLibraries;
    uint16_t _defaultObjWg[3];
    uint16_t _defaultMeshWg[3];
    BOOL _objFixedWg;
    BOOL _meshFixedWg;
    BOOL _isMeshPipeline;
    BOOL _hasObjectShader;
    BOOL _hasStorageWrites;
    BOOL _hasIndirectArgBuf;
    std::mutex _meshVariantLock;
    std::vector<std::unique_ptr<NVMTLMeshVariantEntry>> _meshVariants;
    uint32_t _vsInlineSamplers[NV_ROOT_CBUF_MAX_INLINE_SAMPLERS];
    uint32_t _fsInlineSamplers[NV_ROOT_CBUF_MAX_INLINE_SAMPLERS];
    uint32_t _objInlineSamplers[NV_ROOT_CBUF_MAX_INLINE_SAMPLERS];
    uint32_t _meshInlineSamplers[NV_ROOT_CBUF_MAX_INLINE_SAMPLERS];
    NVMTLStageHwCbufs _vsHwCbufs;
    NVMTLStageHwCbufs _fsHwCbufs;
    NVMTLStageHwCbufs _objHwCbufs;
    NVMTLStageHwCbufs _meshHwCbufs;
    uint32_t _vsActiveBufMask;
    uint32_t _fsActiveBufMask;
    uint32_t _vsWriteBufMask;
    uint32_t _fsWriteBufMask;
    uint32_t _objWriteBufMask;
    uint32_t _meshWriteBufMask;
    uint64_t _vsWriteTexMask[2];
    uint64_t _fsWriteTexMask[2];
    uint64_t _objWriteTexMask[2];
    uint64_t _meshWriteTexMask[2];
    uint32_t _maxSlmBytesPerLane;
    uint32_t _maxCrsBytesPerWarp;
    uint64_t _icbTemplateGpuVa;
    MTLRenderPipelineDescriptor *_icbOrigDescriptor;
    std::mutex _icbNoHwCbufLock;
    NVMTLRenderPipelineState *_icbNoHwCbufVariant;
    BOOL _icbNoHwCbufAttempted;
    NVMTLRenderPipelineState *_unaligned4Variant;
    BOOL _unaligned4Attempted;
    NVMTLRenderPipelineState *_unaligned1Variant;
    BOOL _unaligned1Attempted;
    MTLRenderPipelineReflection *_synthesizedReflection;
    id _originatingMTL4Descriptor;
    uint64_t _reflectionUsageFlags;
}

- (NVMTLDevice *)nvDevice {
    return _nvDevice;
}
- (const NVMTLRenderPipelineHW *)hwPipeline {
    return &_hwPipeline;
}
- (nullable NVMTLBuffer *)vertexShaderBuffer {
    return _vertexShaderBuffer;
}
- (nullable NVMTLBuffer *)fragmentShaderBuffer {
    return _fragmentShaderBuffer;
}
- (nullable NVMTLBuffer *)objectShaderBuffer {
    return _objectShaderBuffer;
}
- (nullable NVMTLBuffer *)meshShaderBuffer {
    return _meshShaderBuffer;
}
- (const uint32_t *)vsInlineSamplers {
    return _vsInlineSamplers;
}
- (const uint32_t *)fsInlineSamplers {
    return _fsInlineSamplers;
}
- (const uint32_t *)objInlineSamplers {
    return _objInlineSamplers;
}
- (const uint32_t *)meshInlineSamplers {
    return _meshInlineSamplers;
}
- (const NVMTLStageHwCbufs *)vsHwCbufs {
    return &_vsHwCbufs;
}
- (const NVMTLStageHwCbufs *)fsHwCbufs {
    return &_fsHwCbufs;
}
- (const NVMTLStageHwCbufs *)objHwCbufs {
    return &_objHwCbufs;
}
- (const NVMTLStageHwCbufs *)meshHwCbufs {
    return &_meshHwCbufs;
}
- (uint32_t)vsActiveBufMask {
    return _vsActiveBufMask;
}
- (uint32_t)fsActiveBufMask {
    return _fsActiveBufMask;
}
- (uint32_t)vsWriteBufMask {
    return _vsWriteBufMask;
}
- (uint32_t)fsWriteBufMask {
    return _fsWriteBufMask;
}
- (uint32_t)objWriteBufMask {
    return _objWriteBufMask;
}
- (uint32_t)meshWriteBufMask {
    return _meshWriteBufMask;
}
- (const uint64_t *)vsWriteTexMask {
    return _vsWriteTexMask;
}
- (const uint64_t *)fsWriteTexMask {
    return _fsWriteTexMask;
}
- (const uint64_t *)objWriteTexMask {
    return _objWriteTexMask;
}
- (const uint64_t *)meshWriteTexMask {
    return _meshWriteTexMask;
}
- (BOOL)isMeshPipeline {
    return _isMeshPipeline;
}
- (BOOL)hasObjectShader {
    return _hasObjectShader;
}
- (BOOL)hasStorageWrites {
    return _hasStorageWrites;
}
- (BOOL)hasIndirectArgBuf {
    return _hasIndirectArgBuf;
}
- (uint32_t)maxSlmBytesPerLane {
    return _maxSlmBytesPerLane;
}
- (uint32_t)maxCrsBytesPerWarp {
    return _maxCrsBytesPerWarp;
}
- (uint64_t)icbTemplateGpuVa {
    return _icbTemplateGpuVa;
}
- (nullable MTLRenderPipelineReflection *)synthesizedReflection {
    return _synthesizedReflection;
}
- (nullable MTLRenderPipelineReflection *)reflection {
    return _synthesizedReflection;
}
- (nullable id)originatingMTL4Descriptor {
    return _originatingMTL4Descriptor;
}
- (void)setOriginatingMTL4Descriptor:(nullable id)desc {
    _originatingMTL4Descriptor = desc;
}
- (uint64_t)reflectionUsageFlags {
    return _reflectionUsageFlags;
}
- (NVMTLRenderPipelineState *)icbNoHwCbufPipeline {
    if ((_vsHwCbufs.num_cbufs == 0u && _fsHwCbufs.num_cbufs == 0u) || !_icbOrigDescriptor) {
        return self;
    }
    std::lock_guard<std::mutex> lock(_icbNoHwCbufLock);
    if (!_icbNoHwCbufAttempted) {
        _icbNoHwCbufAttempted = YES;
        MTLRenderPipelineDescriptor *d = [_icbOrigDescriptor copy];
        d.supportIndirectCommandBuffers = YES;
        _icbNoHwCbufVariant = [[NVMTLRenderPipelineState alloc] initWithDevice:_nvDevice
                                                                    descriptor:d
                                                                       options:MTLPipelineOptionNone
                                                                         error:nil];
    }
    return _icbNoHwCbufVariant ? _icbNoHwCbufVariant : self;
}
- (uint64_t)icbNoHwCbufTemplateGpuVa {
    return [self icbNoHwCbufPipeline].icbTemplateGpuVa;
}
- (NVMTLRenderPipelineState *)unalignedVariantForMaxBufferAlign:(uint8_t)align {
    if (align == 0u || align >= 16u || !_icbOrigDescriptor) {
        return self;
    }
    const uint8_t normAlign = (align < 4u) ? 1u : 4u;
    std::lock_guard<std::mutex> lock(_icbNoHwCbufLock);
    NVMTLRenderPipelineState *__strong &slot = (normAlign == 1u) ? _unaligned1Variant : _unaligned4Variant;
    BOOL &attempted = (normAlign == 1u) ? _unaligned1Attempted : _unaligned4Attempted;
    if (!attempted) {
        attempted = YES;
        MTLRenderPipelineDescriptor *d = [_icbOrigDescriptor copy];
        slot = [[NVMTLRenderPipelineState alloc] initWithDevice:_nvDevice
                                                     descriptor:d
                                                        options:MTLPipelineOptionNone
                                                 maxBufferAlign:normAlign
                                                          error:nil];
    }
    return slot ? slot : self;
}
- (MTLResourceID)gpuResourceID {
    MTLResourceID rid {_icbTemplateGpuVa};
    return rid;
}
- (uint64_t)uniqueIdentifier {
    return _icbTemplateGpuVa;
}
- (nullable id)newVertexShaderDebugInfo {
    return nil;
}
- (nullable id)newFragmentShaderDebugInfo {
    return nil;
}
- (NSUInteger)maxTotalThreadsPerObjectThreadgroup {
    return 1024u;
}
- (NSUInteger)maxTotalThreadsPerMeshThreadgroup {
    return 1024u;
}
- (NSUInteger)objectThreadExecutionWidth {
    return 32u;
}
- (NSUInteger)meshThreadExecutionWidth {
    return 32u;
}
- (NSUInteger)maxTotalThreadgroupsPerMeshGrid {
    return 65535u;
}

- (const NVMTLRenderPipelineHW *)hwPipelineForObjectThreads:(MTLSize)objThreads
                                                meshThreads:(MTLSize)meshThreads
                                             outExtraBuffer:
                                                 (NVMTLBuffer *__autoreleasing _Nullable *_Nullable)outExtraBuffer {
    if (outExtraBuffer) {
        *outExtraBuffer = _meshShaderBuffer ? _meshShaderBuffer : _objectShaderBuffer;
    }
    if (!_isMeshPipeline) {
        return &_hwPipeline;
    }

    NVMTLMeshWgKey key {};
    if (_hasObjectShader && !_objFixedWg && objThreads.width > 0u) {
        key.obj[0] = static_cast<uint16_t>(objThreads.width);
        key.obj[1] = static_cast<uint16_t>(objThreads.height ? objThreads.height : 1u);
        key.obj[2] = static_cast<uint16_t>(objThreads.depth ? objThreads.depth : 1u);
    } else {
        memcpy(key.obj, _defaultObjWg, sizeof(key.obj));
    }
    if (!_meshFixedWg && meshThreads.width > 0u) {
        key.mesh[0] = static_cast<uint16_t>(meshThreads.width);
        key.mesh[1] = static_cast<uint16_t>(meshThreads.height ? meshThreads.height : 1u);
        key.mesh[2] = static_cast<uint16_t>(meshThreads.depth ? meshThreads.depth : 1u);
    } else {
        memcpy(key.mesh, _defaultMeshWg, sizeof(key.mesh));
    }

    if (memcmp(key.obj, _defaultObjWg, sizeof(key.obj)) == 0 &&
        memcmp(key.mesh, _defaultMeshWg, sizeof(key.mesh)) == 0) {
        return &_hwPipeline;
    }

    std::lock_guard<std::mutex> lock(_meshVariantLock);
    for (const auto &v : _meshVariants) {
        if (v->key == key) {
            if (outExtraBuffer) {
                *outExtraBuffer = v->meshBuf ? v->meshBuf : v->objBuf;
            }
            return &v->hw;
        }
    }

    auto entry = std::make_unique<NVMTLMeshVariantEntry>();
    entry->key = key;
    entry->hw = _hwPipeline;
    entry->objBuf = _objectShaderBuffer;
    entry->meshBuf = _meshShaderBuffer;

    if (_hasObjectShader && _objectFunction && memcmp(key.obj, _defaultObjWg, sizeof(key.obj)) != 0) {
        NVAirShaderResult *os = compileFunctionToAirEx(_nvDevice,
                                                       _objectFunction,
                                                       _objectLinkedFunctions,
                                                       _objectPreloadedLibraries,
                                                       nil,
                                                       MTLPipelineOptionNone,
                                                       0u,
                                                       key.obj,
                                                       NO,
                                                       nullptr,
                                                       0u,
                                                       nullptr,
                                                       nullptr,
                                                       nullptr,
                                                       nil);
        if (os) {
            if (os->slm_size > _maxSlmBytesPerLane)
                _maxSlmBytesPerLane = os->slm_size;
            if (os->crs_size > _maxCrsBytesPerWarp)
                _maxCrsBytesPerWarp = os->crs_size;
            NVMTLShaderCodeSlice slice = [_nvDevice uploadShaderResult:os includeSph:YES];
            const uint32_t smem = os->smem_size;
            const uint32_t psmem = os->task_payload_smem_size;
            const uint16_t lsz = os->local_size[0] ? os->local_size[0] : 32u;
            nvair_result_destroy(os);
            if (slice.valid) {
                entry->hw.object_shader.hdr_gpu_va = slice.gpuVa;
                entry->hw.object_shader.rodata_gpu_va = slice.rodataGpuVa;
                entry->hw.object_shader.total_size = slice.totalSize;
                entry->hw.object_shader.num_gprs = slice.numGprs;
                entry->hw.object_shader.local_size = lsz;
                entry->hw.object_shader.smem_size = smem;
                entry->hw.object_shader.payload_smem_size = psmem;
                entry->objBuf = slice.backingBuffer;
            }
        }
    }

    if (_meshFunction && memcmp(key.mesh, _defaultMeshWg, sizeof(key.mesh)) != 0) {
        NVAirShaderResult *ms = compileFunctionToAirEx(_nvDevice,
                                                       _meshFunction,
                                                       _meshLinkedFunctions,
                                                       _meshPreloadedLibraries,
                                                       nil,
                                                       MTLPipelineOptionNone,
                                                       0u,
                                                       key.mesh,
                                                       _hasObjectShader,
                                                       nullptr,
                                                       0u,
                                                       nullptr,
                                                       nullptr,
                                                       nullptr,
                                                       nil);
        if (ms) {
            if (ms->slm_size > _maxSlmBytesPerLane)
                _maxSlmBytesPerLane = ms->slm_size;
            if (ms->crs_size > _maxCrsBytesPerWarp)
                _maxCrsBytesPerWarp = ms->crs_size;
            NVMTLShaderCodeSlice slice = [_nvDevice uploadShaderResult:ms includeSph:YES];
            const uint32_t smem = ms->smem_size;
            const uint16_t lsz = ms->local_size[0] ? ms->local_size[0] : 32u;
            const bool hasGs = ms->has_gs_sph;
            const uint8_t topo = ms->mesh_topology;
            const uint16_t mv = ms->mesh_max_vertices;
            const uint16_t mp = ms->mesh_max_primitives;
            const bool wLayer = ms->writes_layer;
            const bool wPsize = ms->writes_point_size;
            const uint8_t clipEn = ms->clip_enable;
            const uint8_t cullEn = ms->cull_enable;
            nvair_result_destroy(ms);
            if (slice.valid) {
                entry->hw.mesh_shader.hdr_gpu_va = slice.gpuVa;
                entry->hw.mesh_shader.rodata_gpu_va = slice.rodataGpuVa;
                entry->hw.mesh_shader.gs_hdr_gpu_va = slice.gsHdrGpuVa;
                entry->hw.mesh_shader.has_gs_sph = hasGs && (slice.gsHdrGpuVa != 0u);
                entry->hw.mesh_shader.total_size = slice.totalSize;
                entry->hw.mesh_shader.num_gprs = slice.numGprs;
                entry->hw.mesh_shader.local_size = lsz;
                entry->hw.mesh_shader.smem_size = smem;
                entry->hw.mesh_shader.mesh_topology = topo;
                entry->hw.mesh_shader.max_vertices = mv;
                entry->hw.mesh_shader.max_primitives = mp;
                entry->hw.mesh_shader.writes_layer = wLayer;
                entry->hw.mesh_shader.writes_point_size = wPsize;
                entry->hw.mesh_shader.clip_enable = clipEn;
                entry->hw.mesh_shader.cull_enable = cullEn;
                entry->meshBuf = slice.backingBuffer;
            }
        }
    }

    const NVMTLRenderPipelineHW *ret = &entry->hw;
    if (outExtraBuffer) {
        *outExtraBuffer = entry->meshBuf ? entry->meshBuf : entry->objBuf;
    }
    _meshVariants.push_back(std::move(entry));
    return ret;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLRenderPipelineDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error {
    return [self initWithDevice:device descriptor:descriptor options:MTLPipelineOptionNone error:error];
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLRenderPipelineDescriptor *)descriptor
                                options:(MTLPipelineOption)options
                                  error:(NSError *_Nullable *_Nullable)error {
    return [self initWithDevice:device descriptor:descriptor options:options maxBufferAlign:0u error:error];
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLRenderPipelineDescriptor *)descriptor
                                options:(MTLPipelineOption)options
                         maxBufferAlign:(uint8_t)maxBufferAlign
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device || !descriptor) {
        return nil;
    }

    self = [super initWithDevice:device pipelineStateDescriptor:descriptor];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    memset(&_hwPipeline, 0, sizeof(_hwPipeline));
    memset(_vsInlineSamplers, 0, sizeof(_vsInlineSamplers));
    memset(_fsInlineSamplers, 0, sizeof(_fsInlineSamplers));
    memset(_objInlineSamplers, 0, sizeof(_objInlineSamplers));
    memset(_meshInlineSamplers, 0, sizeof(_meshInlineSamplers));
    _maxSlmBytesPerLane = 0u;
    _maxCrsBytesPerWarp = 0u;
    _isMeshPipeline = NO;
    _hasObjectShader = NO;

    NSArray<id<MTLBinaryArchive>> *archives = descriptor.binaryArchives;
    const BOOL disableHwCbufs = descriptor.supportIndirectCommandBuffers ? YES : NO;
    const BOOL wantReflection = ((options & (MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo)) != 0);
    NVAirReflection vsReflCopy {};
    NVAirReflection fsReflCopy {};
    BOOL hasVsRefl = NO;
    BOOL hasFsRefl = NO;
    std::vector<NVAirStageIO> vsOutputs;
    if (descriptor.vertexFunction) {
        MTLLinkedFunctions *vLinked =
            [descriptor respondsToSelector:@selector(vertexLinkedFunctions)] ? descriptor.vertexLinkedFunctions : nil;
        NSArray<id<MTLDynamicLibrary>> *vPreloaded = [descriptor respondsToSelector:@selector(vertexPreloadedLibraries)]
                                                         ? descriptor.vertexPreloadedLibraries
                                                         : nil;
        NVAirShaderResult *vs = compileFunctionToAir(device,
                                                     descriptor.vertexFunction,
                                                     vLinked,
                                                     vPreloaded,
                                                     archives,
                                                     options,
                                                     0u,
                                                     nullptr,
                                                     nullptr,
                                                     error,
                                                     disableHwCbufs,
                                                     NO,
                                                     NO,
                                                     maxBufferAlign);
        if (!vs) {
            return nil;
        }
        copyReflectionHwCbufs(vs->reflection, &_vsHwCbufs);
        _vsActiveBufMask = computeActiveNonHwCbufMask(vs->reflection, _vsHwCbufs);
        _vsWriteBufMask = computeWriteBufMask(vs->reflection);
        computeWriteTexMask(vs->reflection, _vsWriteTexMask);
        if (reflectionHasStorageWrites(vs->reflection)) {
            _hasStorageWrites = YES;
        }
        if (reflectionHasIndirectArgBuf(vs->reflection)) {
            _hasIndirectArgBuf = YES;
        }
        if (wantReflection) {
            vsReflCopy = vs->reflection;
            hasVsRefl = YES;
        }
        for (uint32_t i = 0u; i < vs->reflection.num_stage_ios; ++i) {
            if (vs->reflection.stage_ios[i].is_output) {
                vsOutputs.push_back(vs->reflection.stage_ios[i]);
            }
        }
        uint32_t vsInlineCount = vs->reflection.num_inline_samplers;
        if (vsInlineCount > NV_ROOT_CBUF_MAX_INLINE_SAMPLERS) {
            vsInlineCount = NV_ROOT_CBUF_MAX_INLINE_SAMPLERS;
        }
        for (uint32_t i = 0u; i < vsInlineCount; ++i) {
            _vsInlineSamplers[i] = [device allocateInlineSamplerHandle:&vs->reflection.inline_samplers[i]];
        }
        if (vs->slm_size > _maxSlmBytesPerLane)
            _maxSlmBytesPerLane = vs->slm_size;
        if (vs->crs_size > _maxCrsBytesPerWarp)
            _maxCrsBytesPerWarp = vs->crs_size;
        if (vs->slm_size > 0u) {
            _reflectionUsageFlags |= kNVMTLRenderUsageVertRegSpill;
        }
        if (vs->writes_point_size) {
            _reflectionUsageFlags |= kNVMTLRenderUsageVertWritesPointSize;
        }

        const bool vsWritesLayer = vs->writes_layer;
        const bool vsWritesPsize = vs->writes_point_size;
        const uint8_t vsClipEnable = vs->clip_enable;
        const uint8_t vsCullEnable = vs->cull_enable;
        NVMTLShaderCodeSlice slice = [device uploadShaderResult:vs includeSph:YES];
        nvair_result_destroy(vs);
        if (!slice.valid) {
            return nil;
        }
        _hwPipeline.vertex_shader.enabled = true;
        _hwPipeline.vertex_shader.writes_layer = vsWritesLayer;
        _hwPipeline.vertex_shader.writes_point_size = vsWritesPsize;
        _hwPipeline.vertex_shader.clip_enable = vsClipEnable;
        _hwPipeline.vertex_shader.cull_enable = vsCullEnable;
        _hwPipeline.vertex_shader.hdr_gpu_va = slice.gpuVa;
        _hwPipeline.vertex_shader.rodata_gpu_va = slice.rodataGpuVa;
        _hwPipeline.vertex_shader.total_size = slice.totalSize;
        _hwPipeline.vertex_shader.num_gprs = slice.numGprs;
        _vertexShaderBuffer = slice.backingBuffer;
    }

    if (descriptor.fragmentFunction) {
        MTLLinkedFunctions *fLinked = nil;
        if (@available(macOS 14.0, *)) {
            fLinked = descriptor.fragmentLinkedFunctions;
        }
        NSArray<id<MTLDynamicLibrary>> *fPreloaded =
            [descriptor respondsToSelector:@selector(fragmentPreloadedLibraries)]
                ? descriptor.fragmentPreloadedLibraries
                : nil;
        NVAirShaderResult *fs = compileFunctionToAirEx(device,
                                                       descriptor.fragmentFunction,
                                                       fLinked,
                                                       fPreloaded,
                                                       archives,
                                                       options,
                                                       0u,
                                                       nullptr,
                                                       NO,
                                                       vsOutputs.empty() ? nullptr : vsOutputs.data(),
                                                       static_cast<uint32_t>(vsOutputs.size()),
                                                       nullptr,
                                                       nullptr,
                                                       nullptr,
                                                       error,
                                                       disableHwCbufs,
                                                       NO,
                                                       NO,
                                                       maxBufferAlign);
        if (!fs) {
            return nil;
        }
        copyReflectionHwCbufs(fs->reflection, &_fsHwCbufs);
        _fsActiveBufMask = computeActiveNonHwCbufMask(fs->reflection, _fsHwCbufs);
        _fsWriteBufMask = computeWriteBufMask(fs->reflection);
        computeWriteTexMask(fs->reflection, _fsWriteTexMask);
        if (reflectionHasStorageWrites(fs->reflection)) {
            _hasStorageWrites = YES;
        }
        if (reflectionHasIndirectArgBuf(fs->reflection)) {
            _hasIndirectArgBuf = YES;
        }
        if (wantReflection) {
            fsReflCopy = fs->reflection;
            hasFsRefl = YES;
        }
        const bool fsWritesDepth = fs->writes_depth;
        const bool fsZMinBounded = fs->z_min_bounded;
        const bool fsZMaxBounded = fs->z_max_bounded;
        const bool fsEarlyZ = fs->early_fragment_tests;
        const bool fsUsesSampleShading = fs->uses_sample_shading;
        uint32_t fsInlineCount = fs->reflection.num_inline_samplers;
        if (fsInlineCount > NV_ROOT_CBUF_MAX_INLINE_SAMPLERS) {
            fsInlineCount = NV_ROOT_CBUF_MAX_INLINE_SAMPLERS;
        }
        for (uint32_t i = 0u; i < fsInlineCount; ++i) {
            _fsInlineSamplers[i] = [device allocateInlineSamplerHandle:&fs->reflection.inline_samplers[i]];
        }
        if (fs->slm_size > _maxSlmBytesPerLane)
            _maxSlmBytesPerLane = fs->slm_size;
        if (fs->crs_size > _maxCrsBytesPerWarp)
            _maxCrsBytesPerWarp = fs->crs_size;
        if (fsWritesDepth) {
            _reflectionUsageFlags |= kNVMTLRenderUsageFragWritesDepth;
        }
        if (fs->slm_size > 0u) {
            _reflectionUsageFlags |= kNVMTLRenderUsageFragRegSpill;
        }

        NVMTLShaderCodeSlice slice = [device uploadShaderResult:fs includeSph:YES];
        nvair_result_destroy(fs);
        if (!slice.valid) {
            return nil;
        }
        _hwPipeline.fragment_shader.enabled = true;
        _hwPipeline.fragment_shader.writes_depth = fsWritesDepth;
        _hwPipeline.fragment_shader.z_min_bounded = fsZMinBounded;
        _hwPipeline.fragment_shader.z_max_bounded = fsZMaxBounded;
        _hwPipeline.fragment_shader.early_fragment_tests = fsEarlyZ;
        _hwPipeline.fragment_shader.uses_sample_shading = fsUsesSampleShading;
        _hwPipeline.fragment_shader.hdr_gpu_va = slice.gpuVa;
        _hwPipeline.fragment_shader.rodata_gpu_va = slice.rodataGpuVa;
        _hwPipeline.fragment_shader.total_size = slice.totalSize;
        _hwPipeline.fragment_shader.num_gprs = slice.numGprs;
        _fragmentShaderBuffer = slice.backingBuffer;
    }

    if (wantReflection && (hasVsRefl || hasFsRefl)) {
        _synthesizedReflection = [[NVMTLRenderPipelineReflectionImpl alloc]
            initWithVertexArguments:hasVsRefl ? buildArgumentsFromAirReflection(&vsReflCopy) : @[]
                  fragmentArguments:hasFsRefl ? buildArgumentsFromAirReflection(&fsReflCopy) : @[]
                         usageFlags:_reflectionUsageFlags];
    }

    _hwPipeline.rasterization_enabled = descriptor.rasterizationEnabled ? true : false;
    _hwPipeline.alpha_to_coverage = descriptor.alphaToCoverageEnabled ? true : false;
    _hwPipeline.alpha_to_one = descriptor.alphaToOneEnabled ? true : false;
    {
        SEL glModeSel = sel_registerName("openGLModeEnabled");
        if ([descriptor respondsToSelector:glModeSel]) {
            _hwPipeline.opengl_mode =
                reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, glModeSel) ? true : false;
        }
        SEL logicEnSel = sel_registerName("isLogicOperationEnabled");
        if ([descriptor respondsToSelector:logicEnSel]) {
            _hwPipeline.logic_op_enable =
                reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, logicEnSel) ? true : false;
        }
        SEL logicOpSel = sel_registerName("logicOperation");
        if (_hwPipeline.logic_op_enable && [descriptor respondsToSelector:logicOpSel]) {
            _hwPipeline.logic_op = static_cast<uint8_t>(
                reinterpret_cast<NSUInteger (*)(id, SEL)>(objc_msgSend)(descriptor, logicOpSel) & 0xfu);
        }
        SEL psizeVsSel = sel_registerName("isPointSizeOutputVS");
        if ([descriptor respondsToSelector:psizeVsSel]) {
            _hwPipeline.point_size_output_vs =
                reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, psizeVsSel) ? true : false;
        }
        SEL pcoordLlSel = sel_registerName("isPointCoordLowerLeft");
        if ([descriptor respondsToSelector:pcoordLlSel]) {
            _hwPipeline.point_coord_lower_left =
                reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, pcoordLlSel) ? true : false;
        }
        SEL dsWriteDisSel = sel_registerName("isDepthStencilWriteDisabled");
        if ([descriptor respondsToSelector:dsWriteDisSel]) {
            _hwPipeline.depth_stencil_write_disabled =
                reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, dsWriteDisSel) ? true : false;
        }
    }
    _hwPipeline.sample_count = static_cast<uint32_t>(descriptor.rasterSampleCount ? descriptor.rasterSampleCount : 1u);

    uint32_t colorCount = 0u;
    for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        MTLRenderPipelineColorAttachmentDescriptor *att = descriptor.colorAttachments[i];
        if (!att) {
            continue;
        }
        if (att.pixelFormat != MTLPixelFormatInvalid) {
            colorCount = i + 1u;
        }
        NVMTLBlendAttachmentHW *dst = &_hwPipeline.blend[i];
        dst->blend_enable = att.blendingEnabled ? true : false;
        dst->rgb_op = toHwBlendOp(att.rgbBlendOperation);
        dst->alpha_op = toHwBlendOp(att.alphaBlendOperation);
        dst->src_rgb = toHwBlendFactor(att.sourceRGBBlendFactor);
        dst->dst_rgb = toHwBlendFactor(att.destinationRGBBlendFactor);
        dst->src_alpha = toHwBlendFactor(att.sourceAlphaBlendFactor);
        dst->dst_alpha = toHwBlendFactor(att.destinationAlphaBlendFactor);

        uint8_t mask = 0u;
        if (att.writeMask & MTLColorWriteMaskRed)
            mask |= 0x1u;
        if (att.writeMask & MTLColorWriteMaskGreen)
            mask |= 0x2u;
        if (att.writeMask & MTLColorWriteMaskBlue)
            mask |= 0x4u;
        if (att.writeMask & MTLColorWriteMaskAlpha)
            mask |= 0x8u;
        dst->write_mask = mask;
    }
    _hwPipeline.color_count = colorCount ? colorCount : 1u;

    MTLVertexDescriptor *vd = descriptor.vertexDescriptor;
    if (vd) {
        uint32_t maxAttr = 0u;
        uint32_t usedStreamMask = 0u;
        for (uint32_t i = 0u; i < NVMTL_MAX_VERTEX_ATTRIBS; ++i) {
            MTLVertexAttributeDescriptor *ad = vd.attributes[i];
            if (ad && ad.format != MTLVertexFormatInvalid) {
                _hwPipeline.vertex_attribs[i].enabled = true;
                _hwPipeline.vertex_attribs[i].buffer_index = static_cast<uint32_t>(ad.bufferIndex);
                _hwPipeline.vertex_attribs[i].offset = static_cast<uint32_t>(ad.offset);
                _hwPipeline.vertex_attribs[i].mtl_vertex_format = static_cast<uint32_t>(ad.format);
                if (ad.bufferIndex < NVMTL_MAX_VERTEX_STREAMS) {
                    usedStreamMask |= (1u << static_cast<uint32_t>(ad.bufferIndex));
                }
                maxAttr = i + 1u;
            }
        }
        _hwPipeline.num_vertex_attribs = maxAttr;

        for (uint32_t b = 0u; b < NVMTL_MAX_VERTEX_STREAMS; ++b) {
            MTLVertexBufferLayoutDescriptor *ld = vd.layouts[b];
            if (ld && (ld.stride > 0u || (usedStreamMask & (1u << b)) != 0u)) {
                const BOOL isConstant =
                    (ld.stepFunction == MTLVertexStepFunctionConstant) ||
                    (ld.stepFunction == MTLVertexStepFunctionPerInstance && ld.stepRate == 0u);
                const uint32_t hwStride =
                    (isConstant || ld.stride == MTLBufferLayoutStrideDynamic) ? 0u : static_cast<uint32_t>(ld.stride);
                _hwPipeline.vertex_streams[b].enabled = true;
                _hwPipeline.vertex_streams[b].stride = hwStride;
                _hwPipeline.vertex_streams[b].dynamic_stride = (ld.stride == MTLBufferLayoutStrideDynamic);
                _hwPipeline.vertex_streams[b].per_instance =
                    (!isConstant && ld.stepFunction == MTLVertexStepFunctionPerInstance);
                _hwPipeline.vertex_streams[b].divisor =
                    (!isConstant && ld.stepRate) ? static_cast<uint32_t>(ld.stepRate) : 1u;
            }
        }
    }

    NVMTLGpuSlabAlloc tmpl = [device allocPersistentGpuBytes:NV_ICB_RENDER_TMPL_BYTES align:256u];
    if (tmpl.valid && tmpl.cpuPtr && tmpl.gpuVa != 0u) {
        uint8_t *dst = static_cast<uint8_t *>(tmpl.cpuPtr);
        memset(dst, 0, NV_ICB_RENDER_TMPL_BYTES);
        uint32_t *dwBuf = reinterpret_cast<uint32_t *>(dst + NV_ICB_RENDER_TMPL_DWORDS_OFF);
        NVMTLPushBuf tmpPb {};
        nvmtl_push_init(&tmpPb, dwBuf, NV_ICB_RENDER_TMPL_MAX_DWORDS, tmpl.gpuVa + NV_ICB_RENDER_TMPL_DWORDS_OFF);
        if (nvmtl_emit_render_pipeline(device.hwInfo, &tmpPb, &_hwPipeline)) {
            uint32_t dwCnt = static_cast<uint32_t>(nvmtl_push_dwords(&tmpPb));
            memcpy(dst + NV_ICB_RENDER_TMPL_DW_COUNT_OFF, &dwCnt, sizeof(dwCnt));
        }
        uint32_t streamMask = 0u;
        uint32_t strides[16] {};
        for (uint32_t b = 0u; b < NVMTL_MAX_VERTEX_STREAMS && b < 16u; ++b) {
            if (_hwPipeline.vertex_streams[b].enabled) {
                streamMask |= (1u << b);
                strides[b] = _hwPipeline.vertex_streams[b].stride;
            }
        }
        memcpy(dst + NV_ICB_RENDER_TMPL_STRM_MASK_OFF, &streamMask, sizeof(streamMask));
        memcpy(dst + NV_ICB_RENDER_TMPL_STRIDES_OFF, strides, sizeof(strides));
        _icbTemplateGpuVa = tmpl.gpuVa;
    }
    if (maxBufferAlign == 0u &&
        ((!disableHwCbufs && (_vsHwCbufs.num_cbufs > 0u || _fsHwCbufs.num_cbufs > 0u)) ||
         _vsActiveBufMask != 0u ||
         _fsActiveBufMask != 0u)) {
        _icbOrigDescriptor = [descriptor copy];
    }

    return self;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                         meshDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error {
    return [self initWithDevice:device meshDescriptor:descriptor options:MTLPipelineOptionNone error:error];
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                         meshDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                options:(MTLPipelineOption)options
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device || !descriptor || !descriptor.meshFunction) {
        if (error) {
            *error = [NSError
                errorWithDomain:@"NVMTLDriver"
                           code:NVAIR_ERR_INVALID_ARG
                       userInfo:@{
                           NSLocalizedDescriptionKey : @"Mesh render pipeline descriptor requires a meshFunction"
                       }];
        }
        return nil;
    }

    self = [super initWithDevice:device
        meshRenderPipelineStateDescriptor:descriptor
               objectThreadExecutionWidth:32u
                 meshThreadExecutionWidth:32u
          maxTotalThreadgroupsPerMeshGrid:65535u];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    memset(&_hwPipeline, 0, sizeof(_hwPipeline));
    memset(_vsInlineSamplers, 0, sizeof(_vsInlineSamplers));
    memset(_fsInlineSamplers, 0, sizeof(_fsInlineSamplers));
    memset(_objInlineSamplers, 0, sizeof(_objInlineSamplers));
    memset(_meshInlineSamplers, 0, sizeof(_meshInlineSamplers));
    _maxSlmBytesPerLane = 0u;
    _maxCrsBytesPerWarp = 0u;
    _isMeshPipeline = YES;
    _hasObjectShader = (descriptor.objectFunction != nil);
    _objectFunction = descriptor.objectFunction;
    _meshFunction = descriptor.meshFunction;
    if (@available(macOS 14.0, *)) {
        _objectLinkedFunctions = descriptor.objectLinkedFunctions;
        _meshLinkedFunctions = descriptor.meshLinkedFunctions;
    }
    SEL objPreSel = sel_registerName("objectPreloadedLibraries");
    if ([descriptor respondsToSelector:objPreSel]) {
        _objectPreloadedLibraries = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(descriptor, objPreSel);
    }
    SEL meshPreSel = sel_registerName("meshPreloadedLibraries");
    if ([descriptor respondsToSelector:meshPreSel]) {
        _meshPreloadedLibraries = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(descriptor, meshPreSel);
    }
    _defaultObjWg[0] = 32u;
    _defaultObjWg[1] = 1u;
    _defaultObjWg[2] = 1u;
    _defaultMeshWg[0] = 32u;
    _defaultMeshWg[1] = 1u;
    _defaultMeshWg[2] = 1u;

    NSArray<id<MTLBinaryArchive>> *archives = nil;
    if (@available(macOS 15.0, *)) {
        if ([descriptor respondsToSelector:@selector(binaryArchives)]) {
            archives = descriptor.binaryArchives;
        }
    }
    BOOL disableHwCbufs = NO;
    if (@available(macOS 14.0, *)) {
        if ([descriptor respondsToSelector:@selector(supportIndirectCommandBuffers)]) {
            disableHwCbufs = descriptor.supportIndirectCommandBuffers;
        }
    }
    if (descriptor.objectFunction) {
        NVAirShaderResult *os = compileFunctionToAirEx(device,
                                                       descriptor.objectFunction,
                                                       _objectLinkedFunctions,
                                                       _objectPreloadedLibraries,
                                                       archives,
                                                       options,
                                                       0u,
                                                       nullptr,
                                                       NO,
                                                       nullptr,
                                                       0u,
                                                       nullptr,
                                                       nullptr,
                                                       nullptr,
                                                       error,
                                                       disableHwCbufs);
        if (!os) {
            return nil;
        }
        copyReflectionHwCbufs(os->reflection, &_objHwCbufs);
        _objWriteBufMask = computeWriteBufMask(os->reflection);
        computeWriteTexMask(os->reflection, _objWriteTexMask);
        if (reflectionHasStorageWrites(os->reflection)) {
            _hasStorageWrites = YES;
        }
        if (reflectionHasIndirectArgBuf(os->reflection)) {
            _hasIndirectArgBuf = YES;
        }
        _objFixedWg = os->reflection.has_fixed_workgroup_size ? YES : NO;
        if (_objFixedWg && os->reflection.workgroup_size[0] > 0u) {
            memcpy(_defaultObjWg, os->reflection.workgroup_size, sizeof(_defaultObjWg));
        }
        uint32_t objInlineCount = os->reflection.num_inline_samplers;
        if (objInlineCount > NV_ROOT_CBUF_MAX_INLINE_SAMPLERS) {
            objInlineCount = NV_ROOT_CBUF_MAX_INLINE_SAMPLERS;
        }
        for (uint32_t i = 0u; i < objInlineCount; ++i) {
            _objInlineSamplers[i] = [device allocateInlineSamplerHandle:&os->reflection.inline_samplers[i]];
        }
        if (os->slm_size > _maxSlmBytesPerLane)
            _maxSlmBytesPerLane = os->slm_size;
        if (os->crs_size > _maxCrsBytesPerWarp)
            _maxCrsBytesPerWarp = os->crs_size;

        const uint32_t objSmem = os->smem_size;
        const uint32_t objPayloadSmem = os->task_payload_smem_size;
        const uint16_t objLocal = os->local_size[0] ? os->local_size[0] : 32u;
        NVMTLShaderCodeSlice slice = [device uploadShaderResult:os includeSph:YES];
        nvair_result_destroy(os);
        if (!slice.valid) {
            return nil;
        }
        _hwPipeline.object_shader.enabled = true;
        _hwPipeline.object_shader.hdr_gpu_va = slice.gpuVa;
        _hwPipeline.object_shader.rodata_gpu_va = slice.rodataGpuVa;
        _hwPipeline.object_shader.total_size = slice.totalSize;
        _hwPipeline.object_shader.num_gprs = slice.numGprs;
        _hwPipeline.object_shader.local_size = objLocal;
        _hwPipeline.object_shader.smem_size = objSmem;
        _hwPipeline.object_shader.payload_smem_size = objPayloadSmem;
        _objectShaderBuffer = slice.backingBuffer;
    }

    std::vector<NVAirStageIO> meshOutputs;
    uint32_t meshPrimOmap[4] {};
    {
        NVAirShaderResult *ms = compileFunctionToAirEx(device,
                                                       descriptor.meshFunction,
                                                       _meshLinkedFunctions,
                                                       _meshPreloadedLibraries,
                                                       archives,
                                                       options,
                                                       0u,
                                                       nullptr,
                                                       _hasObjectShader,
                                                       nullptr,
                                                       0u,
                                                       nullptr,
                                                       nullptr,
                                                       nullptr,
                                                       error,
                                                       disableHwCbufs);
        if (!ms) {
            return nil;
        }
        copyReflectionHwCbufs(ms->reflection, &_meshHwCbufs);
        _meshWriteBufMask = computeWriteBufMask(ms->reflection);
        computeWriteTexMask(ms->reflection, _meshWriteTexMask);
        if (reflectionHasStorageWrites(ms->reflection)) {
            _hasStorageWrites = YES;
        }
        if (reflectionHasIndirectArgBuf(ms->reflection)) {
            _hasIndirectArgBuf = YES;
        }
        _meshFixedWg = ms->reflection.has_fixed_workgroup_size ? YES : NO;
        if (_meshFixedWg && ms->reflection.workgroup_size[0] > 0u) {
            memcpy(_defaultMeshWg, ms->reflection.workgroup_size, sizeof(_defaultMeshWg));
        }
        for (uint32_t i = 0u; i < ms->reflection.num_stage_ios; ++i) {
            if (ms->reflection.stage_ios[i].is_output) {
                meshOutputs.push_back(ms->reflection.stage_ios[i]);
            }
        }
        if (ms->has_gs_sph) {
            for (uint32_t w = 0u; w < 4u; ++w) {
                meshPrimOmap[w] = (ms->gs_sph[13u + w] >> 16) | (ms->gs_sph[14u + w] << 16);
            }
        }
        uint32_t meshInlineCount = ms->reflection.num_inline_samplers;
        if (meshInlineCount > NV_ROOT_CBUF_MAX_INLINE_SAMPLERS) {
            meshInlineCount = NV_ROOT_CBUF_MAX_INLINE_SAMPLERS;
        }
        for (uint32_t i = 0u; i < meshInlineCount; ++i) {
            _meshInlineSamplers[i] = [device allocateInlineSamplerHandle:&ms->reflection.inline_samplers[i]];
        }
        if (ms->slm_size > _maxSlmBytesPerLane)
            _maxSlmBytesPerLane = ms->slm_size;
        if (ms->crs_size > _maxCrsBytesPerWarp)
            _maxCrsBytesPerWarp = ms->crs_size;
        if (ms->slm_size > 0u) {
            _reflectionUsageFlags |= kNVMTLRenderUsageVertRegSpill;
        }
        if (ms->writes_point_size) {
            _reflectionUsageFlags |= kNVMTLRenderUsageVertWritesPointSize;
        }

        const bool msWritesLayer = ms->writes_layer;
        const bool msWritesPsize = ms->writes_point_size;
        const uint8_t msClipEnable = ms->clip_enable;
        const uint8_t msCullEnable = ms->cull_enable;
        const bool msHasGs = ms->has_gs_sph;
        const uint8_t msTopo = ms->mesh_topology;
        const uint16_t msMaxV = ms->mesh_max_vertices;
        const uint16_t msMaxP = ms->mesh_max_primitives;
        const uint32_t msSmem = ms->smem_size;
        const uint16_t msLocal = ms->local_size[0] ? ms->local_size[0] : 32u;
        NVMTLShaderCodeSlice slice = [device uploadShaderResult:ms includeSph:YES];
        nvair_result_destroy(ms);
        if (!slice.valid) {
            return nil;
        }
        _hwPipeline.mesh_shader.enabled = true;
        _hwPipeline.mesh_shader.writes_layer = msWritesLayer;
        _hwPipeline.mesh_shader.writes_point_size = msWritesPsize;
        _hwPipeline.mesh_shader.clip_enable = msClipEnable;
        _hwPipeline.mesh_shader.cull_enable = msCullEnable;
        _hwPipeline.mesh_shader.hdr_gpu_va = slice.gpuVa;
        _hwPipeline.mesh_shader.rodata_gpu_va = slice.rodataGpuVa;
        _hwPipeline.mesh_shader.gs_hdr_gpu_va = slice.gsHdrGpuVa;
        _hwPipeline.mesh_shader.has_gs_sph = msHasGs && (slice.gsHdrGpuVa != 0u);
        _hwPipeline.mesh_shader.total_size = slice.totalSize;
        _hwPipeline.mesh_shader.num_gprs = slice.numGprs;
        _hwPipeline.mesh_shader.local_size = msLocal;
        _hwPipeline.mesh_shader.smem_size = msSmem;
        _hwPipeline.mesh_shader.mesh_topology = msTopo;
        _hwPipeline.mesh_shader.max_vertices = msMaxV;
        _hwPipeline.mesh_shader.max_primitives = msMaxP;
        _meshShaderBuffer = slice.backingBuffer;
    }

    if (descriptor.fragmentFunction) {
        MTLLinkedFunctions *fLinked = nil;
        if (@available(macOS 14.0, *)) {
            fLinked = descriptor.fragmentLinkedFunctions;
        }
        NSArray<id<MTLDynamicLibrary>> *fPreloaded = nil;
        SEL fragPreSel = sel_registerName("fragmentPreloadedLibraries");
        if ([descriptor respondsToSelector:fragPreSel]) {
            fPreloaded = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(descriptor, fragPreSel);
        }
        NVAirShaderResult *fs = compileFunctionToAirEx(device,
                                                       descriptor.fragmentFunction,
                                                       fLinked,
                                                       fPreloaded,
                                                       archives,
                                                       options,
                                                       0u,
                                                       nullptr,
                                                       NO,
                                                       meshOutputs.empty() ? nullptr : meshOutputs.data(),
                                                       static_cast<uint32_t>(meshOutputs.size()),
                                                       _hwPipeline.mesh_shader.has_gs_sph ? meshPrimOmap : nullptr,
                                                       nullptr,
                                                       nullptr,
                                                       error,
                                                       disableHwCbufs);
        if (!fs) {
            return nil;
        }
        copyReflectionHwCbufs(fs->reflection, &_fsHwCbufs);
        _fsWriteBufMask = computeWriteBufMask(fs->reflection);
        computeWriteTexMask(fs->reflection, _fsWriteTexMask);
        if (reflectionHasStorageWrites(fs->reflection)) {
            _hasStorageWrites = YES;
        }
        if (reflectionHasIndirectArgBuf(fs->reflection)) {
            _hasIndirectArgBuf = YES;
        }
        const bool fsWritesDepth = fs->writes_depth;
        const bool fsZMinBounded = fs->z_min_bounded;
        const bool fsZMaxBounded = fs->z_max_bounded;
        const bool fsEarlyZ = fs->early_fragment_tests;
        const bool fsUsesSampleShading = fs->uses_sample_shading;
        uint32_t fsInlineCount = fs->reflection.num_inline_samplers;
        if (fsInlineCount > NV_ROOT_CBUF_MAX_INLINE_SAMPLERS) {
            fsInlineCount = NV_ROOT_CBUF_MAX_INLINE_SAMPLERS;
        }
        for (uint32_t i = 0u; i < fsInlineCount; ++i) {
            _fsInlineSamplers[i] = [device allocateInlineSamplerHandle:&fs->reflection.inline_samplers[i]];
        }
        if (fs->slm_size > _maxSlmBytesPerLane)
            _maxSlmBytesPerLane = fs->slm_size;
        if (fs->crs_size > _maxCrsBytesPerWarp)
            _maxCrsBytesPerWarp = fs->crs_size;
        if (fsWritesDepth) {
            _reflectionUsageFlags |= kNVMTLRenderUsageFragWritesDepth;
        }
        if (fs->slm_size > 0u) {
            _reflectionUsageFlags |= kNVMTLRenderUsageFragRegSpill;
        }

        NVMTLShaderCodeSlice slice = [device uploadShaderResult:fs includeSph:YES];
        nvair_result_destroy(fs);
        if (!slice.valid) {
            return nil;
        }
        _hwPipeline.fragment_shader.enabled = true;
        _hwPipeline.fragment_shader.writes_depth = fsWritesDepth;
        _hwPipeline.fragment_shader.z_min_bounded = fsZMinBounded;
        _hwPipeline.fragment_shader.z_max_bounded = fsZMaxBounded;
        _hwPipeline.fragment_shader.early_fragment_tests = fsEarlyZ;
        _hwPipeline.fragment_shader.uses_sample_shading = fsUsesSampleShading;
        _hwPipeline.fragment_shader.hdr_gpu_va = slice.gpuVa;
        _hwPipeline.fragment_shader.rodata_gpu_va = slice.rodataGpuVa;
        _hwPipeline.fragment_shader.total_size = slice.totalSize;
        _hwPipeline.fragment_shader.num_gprs = slice.numGprs;
        _fragmentShaderBuffer = slice.backingBuffer;
    }

    _hwPipeline.rasterization_enabled = descriptor.rasterizationEnabled ? true : false;
    _hwPipeline.alpha_to_coverage = descriptor.alphaToCoverageEnabled ? true : false;
    _hwPipeline.alpha_to_one = descriptor.alphaToOneEnabled ? true : false;
    {
        SEL glModeSel = sel_registerName("openGLModeEnabled");
        if ([descriptor respondsToSelector:glModeSel]) {
            _hwPipeline.opengl_mode =
                reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, glModeSel) ? true : false;
        }
        SEL logicEnSel = sel_registerName("isLogicOperationEnabled");
        if ([descriptor respondsToSelector:logicEnSel]) {
            _hwPipeline.logic_op_enable =
                reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, logicEnSel) ? true : false;
        }
        SEL logicOpSel = sel_registerName("logicOperation");
        if (_hwPipeline.logic_op_enable && [descriptor respondsToSelector:logicOpSel]) {
            _hwPipeline.logic_op = static_cast<uint8_t>(
                reinterpret_cast<NSUInteger (*)(id, SEL)>(objc_msgSend)(descriptor, logicOpSel) & 0xfu);
        }
        SEL psizeVsSel = sel_registerName("isPointSizeOutputVS");
        if ([descriptor respondsToSelector:psizeVsSel]) {
            _hwPipeline.point_size_output_vs =
                reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, psizeVsSel) ? true : false;
        }
        SEL pcoordLlSel = sel_registerName("isPointCoordLowerLeft");
        if ([descriptor respondsToSelector:pcoordLlSel]) {
            _hwPipeline.point_coord_lower_left =
                reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, pcoordLlSel) ? true : false;
        }
        SEL dsWriteDisSel = sel_registerName("isDepthStencilWriteDisabled");
        if ([descriptor respondsToSelector:dsWriteDisSel]) {
            _hwPipeline.depth_stencil_write_disabled =
                reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, dsWriteDisSel) ? true : false;
        }
    }
    _hwPipeline.sample_count = static_cast<uint32_t>(descriptor.rasterSampleCount ? descriptor.rasterSampleCount : 1u);

    uint32_t colorCount = 0u;
    for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        MTLRenderPipelineColorAttachmentDescriptor *att = descriptor.colorAttachments[i];
        if (!att) {
            continue;
        }
        if (att.pixelFormat != MTLPixelFormatInvalid) {
            colorCount = i + 1u;
        }
        NVMTLBlendAttachmentHW *dst = &_hwPipeline.blend[i];
        dst->blend_enable = att.blendingEnabled ? true : false;
        dst->rgb_op = toHwBlendOp(att.rgbBlendOperation);
        dst->alpha_op = toHwBlendOp(att.alphaBlendOperation);
        dst->src_rgb = toHwBlendFactor(att.sourceRGBBlendFactor);
        dst->dst_rgb = toHwBlendFactor(att.destinationRGBBlendFactor);
        dst->src_alpha = toHwBlendFactor(att.sourceAlphaBlendFactor);
        dst->dst_alpha = toHwBlendFactor(att.destinationAlphaBlendFactor);

        uint8_t mask = 0u;
        if (att.writeMask & MTLColorWriteMaskRed)
            mask |= 0x1u;
        if (att.writeMask & MTLColorWriteMaskGreen)
            mask |= 0x2u;
        if (att.writeMask & MTLColorWriteMaskBlue)
            mask |= 0x4u;
        if (att.writeMask & MTLColorWriteMaskAlpha)
            mask |= 0x8u;
        dst->write_mask = mask;
    }
    _hwPipeline.color_count = colorCount ? colorCount : 1u;

    return self;
}

- (nullable id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function stage:(MTLRenderStages)stage {
    (void)stage;
    if (!function || !_nvDevice) {
        return nil;
    }
    const uint64_t fid = computeFunctionHandleId(function);
    return static_cast<id<MTLFunctionHandle>>([[NVMTLFunctionHandle alloc] initWithFunctionType:function.functionType
                                                                                           name:function.name
                                                                                         device:_nvDevice
                                                                                     functionId:fid]);
}

- (nullable id<MTLFunctionHandle>)vertexFunctionHandleWithFunction:(id<MTLFunction>)function {
    return [self functionHandleWithFunction:function stage:MTLRenderStageVertex];
}

- (nullable id<MTLFunctionHandle>)fragmentFunctionHandleWithFunction:(id<MTLFunction>)function {
    return [self functionHandleWithFunction:function stage:MTLRenderStageFragment];
}

- (nullable id<MTLFunctionHandle>)objectFunctionHandleWithFunction:(id<MTLFunction>)function {
    return [self functionHandleWithFunction:function stage:MTLRenderStageObject];
}

- (nullable id<MTLFunctionHandle>)meshFunctionHandleWithFunction:(id<MTLFunction>)function {
    return [self functionHandleWithFunction:function stage:MTLRenderStageMesh];
}

- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:
                                            (MTLVisibleFunctionTableDescriptor *)descriptor
                                                                        stage:(MTLRenderStages)stage {
    (void)stage;
    return [_nvDevice newVisibleFunctionTableWithDescriptor:descriptor];
}

- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromVertexStageWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor {
    return [self newVisibleFunctionTableWithDescriptor:descriptor stage:MTLRenderStageVertex];
}

- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromFragmentStageWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor {
    return [self newVisibleFunctionTableWithDescriptor:descriptor stage:MTLRenderStageFragment];
}

- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromObjectStageWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor {
    return [self newVisibleFunctionTableWithDescriptor:descriptor stage:MTLRenderStageObject];
}

- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromMeshStageWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor {
    return [self newVisibleFunctionTableWithDescriptor:descriptor stage:MTLRenderStageMesh];
}

@end

static NSUInteger computeMaxThreadsForResult(const NVAirShaderResult *res, NSUInteger maxTgMem) {
    uint32_t maxWarps = (res && res->max_warps_per_sm > 0u) ? static_cast<uint32_t>(res->max_warps_per_sm) : 32u;
    uint32_t maxThreads = maxWarps * 32u;
    if (res && res->smem_scratch_per_thread > 0u && maxTgMem > 0u) {
        uint32_t maxBySmem = static_cast<uint32_t>(maxTgMem / res->smem_scratch_per_thread) & ~31u;
        if (maxBySmem < maxThreads) {
            maxThreads = maxBySmem;
        }
    }
    if (maxThreads > 1024u) {
        maxThreads = 1024u;
    }
    if (maxThreads < 32u) {
        maxThreads = 32u;
    }
    if (res && res->reflection.max_threads_per_threadgroup) {
        maxThreads = std::min<uint32_t>(maxThreads, res->reflection.max_threads_per_threadgroup);
    }
    return maxThreads;
}

static uint8_t airAccessToBindingMask(NVAirAccess access, uint32_t addrSpace) {
    if (addrSpace == 2u) {
        return static_cast<uint8_t>(kNVMTLResAccessRead);
    }
    switch (access) {
    case NVAIR_ACCESS_READ:
    case NVAIR_ACCESS_SAMPLE:
        return static_cast<uint8_t>(kNVMTLResAccessRead);
    case NVAIR_ACCESS_WRITE:
        return static_cast<uint8_t>(kNVMTLResAccessWrite);
    case NVAIR_ACCESS_READ_WRITE:
    default:
        return static_cast<uint8_t>(kNVMTLResAccessReadWrite);
    }
}

static void buildComputeBindingSummary(const NVAirShaderResult *res, NVMTLComputeBindingSummary *out) {
    memset(out, 0, sizeof(*out));
    if (!res) {
        return;
    }
    const uint32_t numBindings = res->reflection.num_bindings;
    out->numBindings = numBindings;
    for (uint32_t bi = 0u; bi < numBindings; ++bi) {
        const NVAirBinding &b = res->reflection.bindings[bi];
        const uint8_t acc = airAccessToBindingMask(b.access, b.address_space);
        const uint32_t count = b.array_size ? b.array_size : 1u;
        if (b.kind == NVAIR_BINDING_BUFFER || b.kind == NVAIR_BINDING_INDIRECT_BUFFER) {
            if (b.kind == NVAIR_BINDING_INDIRECT_BUFFER) {
                out->hasIndirectArgBuf = true;
            }
            for (uint32_t k = 0u; k < count && b.slot + k < NV_ROOT_CBUF_MAX_BUFFERS; ++k) {
                const uint32_t s = b.slot + k;
                out->bufAcc[s] |= acc;
                out->activeBufMask |= (1u << s);
            }
        } else if (b.kind == NVAIR_BINDING_TEXTURE) {
            for (uint32_t k = 0u; k < count && b.slot + k < NV_ROOT_CBUF_MAX_TEXTURES; ++k) {
                const uint32_t s = b.slot + k;
                out->texAcc[s] |= acc;
                out->activeTexMask[s >> 6] |= (1ull << (s & 63u));
            }
        } else if (b.kind == NVAIR_BINDING_THREADGROUP && b.slot < NV_ROOT_CBUF_MAX_TG_BUFFERS) {
            out->tgBindMask |= (1u << b.slot);
        }
    }
    const uint8_t nhw =
        res->reflection.num_hw_cbufs > NV_MAX_HW_CBUFS ? NV_MAX_HW_CBUFS : res->reflection.num_hw_cbufs;
    for (uint8_t hi = 0u; hi < nhw; ++hi) {
        if ((res->reflection.hw_cbuf_only_bits & (1u << hi)) != 0u &&
            res->reflection.hw_cbuf_slots[hi] < NV_ROOT_CBUF_MAX_BUFFERS) {
            out->hwCbufOnlySlotMask |= (1u << res->reflection.hw_cbuf_slots[hi]);
        }
    }
}

struct NVMTLComputeRequirements {
    uint16_t limit;
    uint16_t shape[3] {};

    bool read(MTLComputePipelineDescriptor *desc, NSError **error) {
        limit = static_cast<uint16_t>(std::min<NSUInteger>(desc.maxTotalThreadsPerThreadgroup, 1024u));
        if (@available(macOS 26.0, *)) {
            MTLSize size = desc.requiredThreadsPerThreadgroup;
            if (size.width || size.height || size.depth) {
                const uint32_t threads = nvair_workgroup_threads(size.width, size.height, size.depth);
                if (!threads || (limit && threads > limit)) {
                    if (error) {
                        *error = [NSError
                            errorWithDomain:@"NVMTLDriver"
                                       code:NVAIR_ERR_INVALID_ARG
                                   userInfo:@ {NSLocalizedDescriptionKey : @"Invalid required threadgroup size"}];
                    }
                    return false;
                }
                shape[0] = static_cast<uint16_t>(size.width);
                shape[1] = static_cast<uint16_t>(size.height);
                shape[2] = static_cast<uint16_t>(size.depth);
            }
        }
        return true;
    }
};

// A name-only pipeline has no AIR from which to rebuild its edge shader.
static void nonuniformArchiveKey(const uint8_t primary[32], uint8_t key[32]) { nvair_sha256(primary, 32u, key); }

struct NVMTLComputeVariant {
    NVAirShaderResult *result = nullptr;
    NVMTLComputeBindingSummary bindings {};
    NVMTLShaderCodeSlice slice {};
    NVMTLBuffer *__strong buffer = nil;
    bool attempted = false;

    ~NVMTLComputeVariant() {
        if (result) {
            nvair_result_destroy(result);
        }
    }
};

@implementation NVMTLComputePipelineState {
    NVMTLDevice *_nvDevice;
    id<MTLFunction> _computeFunction;
    MTLLinkedFunctions *_linkedFunctions;
    NSArray<id<MTLDynamicLibrary>> *_preloadedLibraries;
    std::unordered_map<std::string, uint64_t> _linkedNameToId;
    NVAirShaderResult *_airResult;
    NVMTLComputeBindingSummary _bindingSummary;
    NVMTLShaderCodeSlice _codeSlice;
    NVMTLBuffer *_shaderBuffer;
    uint32_t _inlineSamplers[NV_ROOT_CBUF_MAX_INLINE_SAMPLERS];
    NSUInteger _maxTotalThreadsPerThreadgroup;
    std::mutex _fallbackLock;
    NVMTLComputeVariant _fallback1024;
    NVMTLComputeVariant _nonuniform;
    NVMTLComputeVariant _unaligned[4]; // [nonuniform ? 2 : 0] | [align == 1 ? 1 : 0]
    BOOL _disableHwCbufs;
    BOOL _openCL;
    uint64_t _icbTemplateGpuVa;
    NVAirShaderResult *_icbNoHwCbufResult;
    NVMTLBuffer *_icbNoHwCbufBuffer;
    uint64_t _icbNoHwCbufTemplateGpuVa;
    BOOL _icbNoHwCbufAttempted;
    MTLComputePipelineReflection *_storedReflection;
    MTLSize _requiredThreadsPerThreadgroupValue;
    BOOL _isNdArrayConvolution2D;
}

- (BOOL)isNdArrayConvolution2D {
    return _isNdArrayConvolution2D;
}

- (nullable MTLComputePipelineReflection *)storedReflection {
    return _storedReflection;
}
- (void)setStoredReflection:(nullable MTLComputePipelineReflection *)r {
    _storedReflection = r;
}
- (nullable MTLComputePipelineReflection *)reflection {
    return _storedReflection;
}
- (MTLSize)requiredThreadsPerThreadgroupValue {
    return _requiredThreadsPerThreadgroupValue;
}
- (void)setRequiredThreadsPerThreadgroupValue:(MTLSize)s {
    _requiredThreadsPerThreadgroupValue = s;
}
- (MTLSize)requiredThreadsPerThreadgroup {
    return _requiredThreadsPerThreadgroupValue;
}

- (NVMTLDevice *)nvDevice {
    return _nvDevice;
}
- (nullable MTLComputePipelineReflection *)reflectionWithOptions:(MTLPipelineOption)options {
    if (!(options & (MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo))) {
        return nil;
    }
    if (_openCL) {
        return _airResult ? openCLReflection(_computeFunction, *_airResult) : nil;
    }
    return NVMTLBuildComputePipelineReflection(_nvDevice, _computeFunction, options);
}
- (const NVAirShaderResult *)airResult {
    return _airResult;
}
- (const NVMTLComputeBindingSummary *)bindingSummary {
    return &_bindingSummary;
}
- (NVMTLShaderCodeSlice)codeSlice {
    return _codeSlice;
}
- (nullable NVMTLBuffer *)shaderBuffer {
    return _shaderBuffer;
}
- (const uint32_t *)inlineSamplers {
    return _inlineSamplers;
}
- (NSUInteger)maxTotalThreadsPerThreadgroup {
    return _maxTotalThreadsPerThreadgroup;
}
- (NSUInteger)threadExecutionWidth {
    return 32u;
}
- (NSUInteger)staticThreadgroupMemoryLength {
    if (!_airResult || _airResult->smem_scratch_per_thread > 0u) {
        return 0u;
    }
    return _airResult->smem_size;
}
- (uint64_t)icbTemplateGpuVa {
    return _icbTemplateGpuVa;
}
- (uint64_t)icbNoHwCbufTemplateGpuVa {
    if (_disableHwCbufs || !_airResult || _airResult->reflection.num_hw_cbufs == 0u || !_computeFunction) {
        return _icbTemplateGpuVa;
    }
    std::lock_guard<std::mutex> lock(_fallbackLock);
    if (!_icbNoHwCbufAttempted) {
        _icbNoHwCbufAttempted = YES;
        NVAirShaderResult *noCb = compileFunctionToAir(
            _nvDevice,
            _computeFunction,
            _linkedFunctions,
            _preloadedLibraries,
            nil,
            MTLPipelineOptionNone,
            static_cast<uint16_t>(_maxTotalThreadsPerThreadgroup),
            nullptr,
            nullptr,
            nil,
            YES,
            NO,
            NO,
            0u,
            _openCL,
            _airResult->reflection.has_fixed_workgroup_size ? _airResult->reflection.workgroup_size : nullptr);
        if (noCb) {
            NVMTLShaderCodeSlice slice = [_nvDevice uploadShaderResult:noCb includeSph:NO];
            NVMTLGpuSlabAlloc tmpl = slice.valid
                                         ? [_nvDevice allocPersistentGpuBytes:NV_ICB_COMPUTE_TMPL_BYTES align:256u]
                                         : NVMTLGpuSlabAlloc {};
            uint32_t qmdBytes = _nvDevice.qmdSizeBytes;
            if (slice.valid &&
                tmpl.valid &&
                tmpl.cpuPtr &&
                tmpl.gpuVa != 0u &&
                qmdBytes > 0u &&
                qmdBytes <= NV_ICB_COMPUTE_TMPL_SMEM_OFF) {
                memset(tmpl.cpuPtr, 0, NV_ICB_COMPUTE_TMPL_BYTES);
                bool hasDynTgMem = false;
                for (uint32_t bi = 0u; bi < noCb->reflection.num_bindings; ++bi) {
                    if (noCb->reflection.bindings[bi].kind == NVAIR_BINDING_THREADGROUP) {
                        hasDynTgMem = true;
                        break;
                    }
                }
                NVAirQmdDesc qd {};
                qd.program_addr = slice.gpuVa;
                qd.smem_size =
                    hasDynTgMem ? static_cast<uint32_t>([_nvDevice maxThreadgroupMemoryLength]) : noCb->smem_size;
                qd.grid_size[0] = 1u;
                qd.grid_size[1] = 1u;
                qd.grid_size[2] = 1u;
                qd.local_size[0] = noCb->local_size[0] ? noCb->local_size[0] : 1u;
                qd.local_size[1] = noCb->local_size[1] ? noCb->local_size[1] : 1u;
                qd.local_size[2] = noCb->local_size[2] ? noCb->local_size[2] : 1u;
                qd.num_cbufs = 1u;
                qd.cbufs[0].index = NV_ROOT_CBUF_INDEX;
                qd.cbufs[0].size = NV_ROOT_CBUF_TOTAL_SIZE;
                qd.cbufs[0].addr = 0ull;
                if (nvair_fill_qmd(_nvDevice.airCompiler, noCb, &qd, tmpl.cpuPtr, qmdBytes) == NVAIR_OK) {
                    uint32_t baseSmem = noCb->smem_size;
                    memcpy(static_cast<uint8_t *>(tmpl.cpuPtr) + NV_ICB_COMPUTE_TMPL_SMEM_OFF,
                           &baseSmem,
                           sizeof(baseSmem));
                    _icbNoHwCbufResult = noCb;
                    _icbNoHwCbufBuffer = slice.backingBuffer;
                    _icbNoHwCbufTemplateGpuVa = tmpl.gpuVa;
                    noCb = nullptr;
                }
            }
            if (noCb) {
                nvair_result_destroy(noCb);
            }
        }
    }
    return _icbNoHwCbufTemplateGpuVa ? _icbNoHwCbufTemplateGpuVa : _icbTemplateGpuVa;
}
- (MTLResourceID)gpuResourceID {
    MTLResourceID rid {_icbTemplateGpuVa};
    return rid;
}
- (uint64_t)uniqueIdentifier {
    return _icbTemplateGpuVa;
}

- (const NVAirShaderResult *_Nullable)
    airResultForThreadsPerGroup:(MTLSize)threads
                     nonuniform:(BOOL)nonuniform
                   outCodeSlice:(NVMTLShaderCodeSlice *)outSlice
                outShaderBuffer:(NVMTLBuffer *__autoreleasing _Nullable *_Nullable)outBuffer
              outBindingSummary:(const NVMTLComputeBindingSummary *_Nullable *_Nullable)outSummary {
    return [self airResultForThreadsPerGroup:threads
                                  nonuniform:nonuniform
                              maxBufferAlign:0u
                                outCodeSlice:outSlice
                             outShaderBuffer:outBuffer
                           outBindingSummary:outSummary];
}

- (const NVAirShaderResult *_Nullable)
    airResultForThreadsPerGroup:(MTLSize)threads
                     nonuniform:(BOOL)nonuniform
                 maxBufferAlign:(uint8_t)maxBufferAlign
                   outCodeSlice:(NVMTLShaderCodeSlice *)outSlice
                outShaderBuffer:(NVMTLBuffer *__autoreleasing _Nullable *_Nullable)outBuffer
              outBindingSummary:(const NVMTLComputeBindingSummary *_Nullable *_Nullable)outSummary {
    if (!_airResult || !nvair_workgroup_fits(&_airResult->reflection, threads.width, threads.height, threads.depth)) {
        if (outSlice)
            *outSlice = NVMTLShaderCodeSlice {};
        if (outBuffer)
            *outBuffer = nil;
        if (outSummary)
            *outSummary = nullptr;
        return nullptr;
    }
    const NSUInteger totalThreads = threads.width * threads.height * threads.depth;
    const uint8_t normAlign = (maxBufferAlign == 0u || maxBufferAlign >= 16u) ? 0u : (maxBufferAlign < 4u ? 1u : 4u);
    if (normAlign == 0u && !nonuniform && totalThreads <= _maxTotalThreadsPerThreadgroup) {
        if (outSlice)
            *outSlice = _codeSlice;
        if (outBuffer)
            *outBuffer = _shaderBuffer;
        if (outSummary)
            *outSummary = &_bindingSummary;
        return _airResult;
    }

    std::lock_guard<std::mutex> lock(_fallbackLock);
    NVMTLComputeVariant &variant =
        (normAlign != 0u) ? _unaligned[(nonuniform ? 2u : 0u) | (normAlign == 1u ? 1u : 0u)]
                          : (nonuniform ? _nonuniform : _fallback1024);
    if (!variant.attempted) {
        variant.attempted = true;
        const uint16_t limit =
            (totalThreads > _maxTotalThreadsPerThreadgroup) ? 1024u : static_cast<uint16_t>(_maxTotalThreadsPerThreadgroup);
        const BOOL disSmem = (totalThreads > _maxTotalThreadsPerThreadgroup) ? YES : (!nonuniform && normAlign == 0u);
        if (!variant.result && _computeFunction) {
            variant.result = compileFunctionToAir(
                _nvDevice,
                _computeFunction,
                _linkedFunctions,
                _preloadedLibraries,
                nil,
                MTLPipelineOptionNone,
                limit,
                nullptr,
                nullptr,
                nil,
                _disableHwCbufs,
                disSmem,
                nonuniform,
                normAlign,
                _openCL,
                (!nonuniform && _airResult->reflection.has_fixed_workgroup_size) ? _airResult->reflection.workgroup_size
                                                                                 : nullptr);
        }
        if (variant.result) {
            variant.slice = [_nvDevice uploadShaderResult:variant.result includeSph:NO];
            if (variant.slice.valid) {
                buildComputeBindingSummary(variant.result, &variant.bindings);
                variant.buffer = variant.slice.backingBuffer;
            }
        }
    }
    if (variant.result &&
        variant.slice.valid &&
        totalThreads <= computeMaxThreadsForResult(variant.result, [_nvDevice maxThreadgroupMemoryLength])) {
        if (outSlice)
            *outSlice = variant.slice;
        if (outBuffer)
            *outBuffer = variant.buffer;
        if (outSummary)
            *outSummary = &variant.bindings;
        return variant.result;
    }
    if (outSlice)
        *outSlice = NVMTLShaderCodeSlice {};
    if (outBuffer)
        *outBuffer = nil;
    if (outSummary)
        *outSummary = nullptr;
    return nullptr;
}

- (BOOL)finalizeComputeResultWithDevice:(NVMTLDevice *)device reqMaxThreads:(uint16_t)reqMaxThreads {
    _codeSlice = [device uploadShaderResult:_airResult includeSph:NO];
    if (!_codeSlice.valid) {
        nvair_result_destroy(_airResult);
        _airResult = nullptr;
        return NO;
    }
    buildComputeBindingSummary(_airResult, &_bindingSummary);
    _shaderBuffer = _codeSlice.backingBuffer;
    _isNdArrayConvolution2D =
        (_computeFunction != nil && [_computeFunction.name isEqualToString:@"ndArrayConvolution2D"]);
    _maxTotalThreadsPerThreadgroup = computeMaxThreadsForResult(_airResult, [device maxThreadgroupMemoryLength]);
    if (reqMaxThreads > 0u && _maxTotalThreadsPerThreadgroup > reqMaxThreads) {
        _maxTotalThreadsPerThreadgroup = reqMaxThreads;
    }
    memset(_inlineSamplers, 0, sizeof(_inlineSamplers));
    uint32_t inlineCount = _airResult->reflection.num_inline_samplers;
    if (inlineCount > NV_ROOT_CBUF_MAX_INLINE_SAMPLERS) {
        inlineCount = NV_ROOT_CBUF_MAX_INLINE_SAMPLERS;
    }
    for (uint32_t i = 0u; i < inlineCount; ++i) {
        _inlineSamplers[i] = [device allocateInlineSamplerHandle:&_airResult->reflection.inline_samplers[i]];
    }

    NVMTLGpuSlabAlloc tmpl = [device allocPersistentGpuBytes:NV_ICB_COMPUTE_TMPL_BYTES align:256u];
    uint32_t qmdBytes = device.qmdSizeBytes;
    if (tmpl.valid && tmpl.cpuPtr && tmpl.gpuVa != 0u && qmdBytes > 0u && qmdBytes <= NV_ICB_COMPUTE_TMPL_SMEM_OFF) {
        memset(tmpl.cpuPtr, 0, NV_ICB_COMPUTE_TMPL_BYTES);
        bool hasDynTgMem = false;
        for (uint32_t bi = 0u; bi < _airResult->reflection.num_bindings; ++bi) {
            if (_airResult->reflection.bindings[bi].kind == NVAIR_BINDING_THREADGROUP) {
                hasDynTgMem = true;
                break;
            }
        }
        uint32_t tmplSmem =
            hasDynTgMem ? static_cast<uint32_t>([device maxThreadgroupMemoryLength]) : _airResult->smem_size;
        NVAirQmdDesc qd {};
        qd.program_addr = _codeSlice.gpuVa;
        qd.smem_size = tmplSmem;
        qd.grid_size[0] = 1u;
        qd.grid_size[1] = 1u;
        qd.grid_size[2] = 1u;
        qd.local_size[0] = _airResult->local_size[0] ? _airResult->local_size[0] : 1u;
        qd.local_size[1] = _airResult->local_size[1] ? _airResult->local_size[1] : 1u;
        qd.local_size[2] = _airResult->local_size[2] ? _airResult->local_size[2] : 1u;
        qd.num_cbufs = 1u;
        qd.cbufs[0].index = NV_ROOT_CBUF_INDEX;
        qd.cbufs[0].size = NV_ROOT_CBUF_TOTAL_SIZE;
        qd.cbufs[0].addr = 0ull;
        if (nvair_fill_qmd(device.airCompiler, _airResult, &qd, tmpl.cpuPtr, qmdBytes) == NVAIR_OK) {
            uint32_t baseSmem = _airResult->smem_size;
            memcpy(static_cast<uint8_t *>(tmpl.cpuPtr) + NV_ICB_COMPUTE_TMPL_SMEM_OFF, &baseSmem, sizeof(baseSmem));
            _icbTemplateGpuVa = tmpl.gpuVa;
        }
    }
    return YES;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                               function:(id<MTLFunction>)function
                             descriptor:(nullable MTLComputePipelineDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error {
    return [self initWithDevice:device
                       function:function
                     descriptor:descriptor
                        options:MTLPipelineOptionNone
                          error:error];
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                               function:(id<MTLFunction>)function
                             descriptor:(nullable MTLComputePipelineDescriptor *)descriptor
                                options:(MTLPipelineOption)options
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device || !function) {
        return nil;
    }

    MTLComputePipelineDescriptor *desc = descriptor;
    if (!desc) {
        desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = function;
    }

    self = [super initWithDevice:device pipelineStateDescriptor:desc];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _computeFunction = function;
    _linkedFunctions = desc.linkedFunctions;
    NSMutableArray<id<MTLDynamicLibrary>> *preloaded = [NSMutableArray array];
    if (desc.preloadedLibraries.count > 0u) {
        [preloaded addObjectsFromArray:desc.preloadedLibraries];
    }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    if (desc.insertLibraries.count > 0u) {
        [preloaded addObjectsFromArray:desc.insertLibraries];
    }
#pragma clang diagnostic pop
    _preloadedLibraries = preloaded.count > 0u ? [preloaded copy] : nil;
    NVMTLComputeRequirements requirements;
    if (!requirements.read(desc, error)) {
        return nil;
    }
    if (requirements.shape[0]) {
        _requiredThreadsPerThreadgroupValue =
            MTLSizeMake(requirements.shape[0], requirements.shape[1], requirements.shape[2]);
    }
    _openCL = usesOpenCL(desc);
    _disableHwCbufs = desc.supportIndirectCommandBuffers ? YES : NO;
    _airResult = compileFunctionToAir(device,
                                      function,
                                      desc.linkedFunctions,
                                      _preloadedLibraries,
                                      desc.binaryArchives,
                                      options,
                                      requirements.limit,
                                      &_linkedNameToId,
                                      nullptr,
                                      error,
                                      _disableHwCbufs,
                                      NO,
                                      NO,
                                      0u,
                                      _openCL,
                                      requirements.shape);
    if (!_airResult) {
        return nil;
    }
    if (![self finalizeComputeResultWithDevice:device reqMaxThreads:requirements.limit]) {
        return nil;
    }
    for (id<MTLBinaryArchive> archive in desc.binaryArchives) {
        if ([archive isKindOfClass:[NVMTLBinaryArchive class]] &&
            [self loadNonuniformVariantFromArchive:static_cast<NVMTLBinaryArchive *>(archive)]) {
            break;
        }
    }
    return self;
}

- (BOOL)loadNonuniformVariantFromArchive:(NVMTLBinaryArchive *)archive {
    uint8_t key[32] {};
    nonuniformArchiveKey(_airResult->cache_key, key);
    NVAirShaderResult *res = [archive copyResultForKey:key];
    if (!res || res->stage != NVAIR_STAGE_COMPUTE) {
        nvair_result_destroy(res);
        return NO;
    }
    _nonuniform.result = res;
    return YES;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                      precompiledResult:(NVAirShaderResult *)result
                                archive:(NVMTLBinaryArchive *)archive
                             maxThreads:(uint16_t)maxThreads
                                  label:(nullable NSString *)label
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device || !result) {
        if (error) {
            *error = [NSError errorWithDomain:@"NVMTLDriver"
                                         code:NVAIR_ERR_INVALID_ARG
                                     userInfo:@{NSLocalizedDescriptionKey : @"Missing precompiled shader result"}];
        }
        return nil;
    }

    MTLComputePipelineDescriptor *desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.label = label;
    if (@available(macOS 26.0, *)) {
        if (result->reflection.has_fixed_workgroup_size) {
            const auto &shape = result->reflection.workgroup_size;
            desc.requiredThreadsPerThreadgroup = MTLSizeMake(shape[0], shape[1], shape[2]);
        }
    }
    self = [super initWithDevice:device pipelineStateDescriptor:desc];
    if (!self) {
        nvair_result_destroy(result);
        return nil;
    }
    if (result->reflection.has_fixed_workgroup_size) {
        const auto &shape = result->reflection.workgroup_size;
        _requiredThreadsPerThreadgroupValue = MTLSizeMake(shape[0], shape[1], shape[2]);
    }
    _nvDevice = device;
    _airResult = result;
    if (![self finalizeComputeResultWithDevice:device reqMaxThreads:maxThreads]) {
        if (error) {
            *error =
                [NSError errorWithDomain:@"NVMTLDriver"
                                    code:NVAIR_ERR_OUT_OF_MEMORY
                                userInfo:@{NSLocalizedDescriptionKey : @"Failed to upload precompiled shader code"}];
        }
        return nil;
    }
    // Older fixed-size archives have no origin-aware variant and can still serve unsplit grids.
    if (![self loadNonuniformVariantFromArchive:archive] && !result->reflection.has_fixed_workgroup_size) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorUnexpectedElement
                                     userInfo:@{NSLocalizedDescriptionKey : @"Missing non-uniform compute variant"}];
        }
        return nil;
    }
    return self;
}

- (nullable id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function {
    if (!function || !_nvDevice) {
        return nil;
    }
    const uint64_t fid = computeFunctionHandleId(function);
    return static_cast<id<MTLFunctionHandle>>([[NVMTLFunctionHandle alloc] initWithFunctionType:function.functionType
                                                                                           name:function.name
                                                                                         device:_nvDevice
                                                                                     functionId:fid]);
}

- (nullable id<MTLFunctionHandle>)functionHandleWithBinaryFunction:(id)function {
    if (!function) {
        return nil;
    }
    if ([function respondsToSelector:@selector(name)] && [function respondsToSelector:@selector(functionType)]) {
        if ([function conformsToProtocol:@protocol(MTLFunction)]) {
            return [self functionHandleWithFunction:static_cast<id<MTLFunction>>(function)];
        }
        NSString *nm = [function name];
        if (nm) {
            return [self functionHandleWithName:nm];
        }
    }
    return nil;
}

#if defined(__MAC_26_0)
- (nullable id<MTLComputePipelineState>)
    newComputePipelineStateWithBinaryFunctions:(NSArray<id<MTL4BinaryFunction>> *)additionalBinaryFunctions
                                         error:(NSError *_Nullable *_Nullable)error API_AVAILABLE(macos(26.0)) {
    NSMutableArray<id<MTLFunction>> *fns = [NSMutableArray arrayWithCapacity:additionalBinaryFunctions.count];
    for (id bf in additionalBinaryFunctions) {
        SEL uSel = sel_registerName("underlyingFunction");
        if ([bf respondsToSelector:uSel]) {
            id<MTLFunction> f = ((id<MTLFunction>(*)(id, SEL))objc_msgSend)(bf, uSel);
            if (f) {
                [fns addObject:f];
            }
        }
    }
    return [self newComputePipelineStateWithAdditionalBinaryFunctions:fns error:error];
}
#endif

- (nullable id<MTLFunctionHandle>)functionHandleWithName:(NSString *)name {
    if (!name || !_nvDevice) {
        return nil;
    }
    uint64_t fid = 0ull;
    auto it = _linkedNameToId.find(name.UTF8String);
    if (it != _linkedNameToId.end()) {
        fid = it->second;
    } else {
        fid = nvair_visible_function_id(name.UTF8String, nullptr, 0u, nullptr, 0u);
    }
    return static_cast<id<MTLFunctionHandle>>([[NVMTLFunctionHandle alloc] initWithFunctionType:MTLFunctionTypeVisible
                                                                                           name:name
                                                                                         device:_nvDevice
                                                                                     functionId:fid]);
}

- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor {
    return [_nvDevice newVisibleFunctionTableWithDescriptor:descriptor];
}

- (nullable id<MTLComputePipelineState>)
    newComputePipelineStateWithAdditionalBinaryFunctions:(NSArray<id<MTLFunction>> *)functions
                                                   error:(NSError *_Nullable *_Nullable)error {
    MTLComputePipelineDescriptor *desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = _computeFunction;
    if (_preloadedLibraries.count > 0u) {
        desc.preloadedLibraries = _preloadedLibraries;
    }
    MTLLinkedFunctions *lf = _linkedFunctions ? [_linkedFunctions copy] : [[MTLLinkedFunctions alloc] init];
    NSMutableArray<id<MTLFunction>> *merged = [NSMutableArray array];
    if (lf.functions.count > 0u) {
        [merged addObjectsFromArray:lf.functions];
    }
    if (functions.count > 0u) {
        [merged addObjectsFromArray:functions];
    }
    lf.functions = merged;
    desc.linkedFunctions = lf;
    return [_nvDevice newComputePipelineStateWithDescriptor:desc error:error];
}

- (void)dealloc {
    if (_icbNoHwCbufResult) {
        nvair_result_destroy(_icbNoHwCbufResult);
        _icbNoHwCbufResult = nullptr;
    }
    if (_airResult) {
        nvair_result_destroy(_airResult);
        _airResult = nullptr;
    }
}

@end

static constexpr uint32_t kNVBinaryArchiveMagic = 0x4142564Eu; // "NVBA"
static constexpr uint32_t kNVBinaryArchiveVersion = 3u;

struct NVBinaryArchiveHeader {
    uint32_t magic;
    uint32_t version;
    uint8_t sm;
    uint8_t reserved[3];
    uint32_t entryCount;
};

struct NVBinaryArchiveEntry {
    uint8_t key[32];
    bool supportsNamedLookup;
    uint16_t maxThreads;
    std::string name;
    std::vector<uint8_t> blob;
};

static std::string keyToHexString(const uint8_t key[32]) {
    static const char kHex[] = "0123456789abcdef";
    std::string out(64u, '0');
    for (size_t i = 0u; i < 32u; ++i) {
        out[i * 2u + 0u] = kHex[(key[i] >> 4) & 0xFu];
        out[i * 2u + 1u] = kHex[key[i] & 0xFu];
    }
    return out;
}

@implementation NVMTLBinaryArchive {
    NVMTLDevice *_nvDevice;
    NSString *_label;
    NSUInteger _options;
    std::mutex _lock;
    std::unordered_map<std::string, NVBinaryArchiveEntry> _entries;
}

- (id<MTLDevice>)device {
    return static_cast<id<MTLDevice>>(_nvDevice);
}
- (nullable NSString *)label {
    return _label;
}
- (void)setLabel:(nullable NSString *)label {
    _label = [label copy];
}
- (NSUInteger)options {
    return _options;
}

- (BOOL)loadFromData:(NSData *)data error:(NSError *_Nullable *_Nullable)error {
    if (!data || data.length < sizeof(NVBinaryArchiveHeader)) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorInvalidFile
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid or truncated binary archive"}];
        }
        return NO;
    }
    const uint8_t *ptr = static_cast<const uint8_t *>(data.bytes);
    const uint8_t *end = ptr + data.length;
    NVBinaryArchiveHeader hdr {};
    memcpy(&hdr, ptr, sizeof(hdr));
    ptr += sizeof(hdr);

    if (hdr.magic != kNVBinaryArchiveMagic || (hdr.version == 0u || hdr.version > kNVBinaryArchiveVersion)) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorInvalidFile
                                     userInfo:@{NSLocalizedDescriptionKey : @"Unsupported binary archive format"}];
        }
        return NO;
    }
    if (hdr.sm != _nvDevice.hwInfo->sm) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorInvalidFile
                                     userInfo:@{
                                         NSLocalizedDescriptionKey : [NSString
                                             stringWithFormat:@"Binary archive SM%u does not match device SM%u",
                                                              hdr.sm,
                                                              _nvDevice.hwInfo->sm]
                                     }];
        }
        return NO;
    }

    std::unordered_map<std::string, NVBinaryArchiveEntry> loaded;
    const bool hasEntryFlags = hdr.version >= 2u;
    const size_t entryHeaderBytes = 32u + sizeof(uint32_t) * (hasEntryFlags ? 3u : 2u);
    for (uint32_t i = 0u; i < hdr.entryCount; ++i) {
        if (static_cast<size_t>(end - ptr) < entryHeaderBytes) {
            if (error) {
                *error =
                    [NSError errorWithDomain:MTLBinaryArchiveDomain
                                        code:MTLBinaryArchiveErrorInvalidFile
                                    userInfo:@{NSLocalizedDescriptionKey : @"Truncated binary archive entry header"}];
            }
            return NO;
        }
        NVBinaryArchiveEntry e {};
        memcpy(e.key, ptr, 32u);
        ptr += 32u;
        uint32_t nameLen = 0u;
        uint32_t blobLen = 0u;
        memcpy(&nameLen, ptr, sizeof(nameLen));
        ptr += sizeof(nameLen);
        memcpy(&blobLen, ptr, sizeof(blobLen));
        ptr += sizeof(blobLen);
        uint32_t flags = 0u;
        if (hasEntryFlags) {
            memcpy(&flags, ptr, sizeof(flags));
            ptr += sizeof(flags);
        }
        e.supportsNamedLookup = hdr.version == kNVBinaryArchiveVersion && (flags & 1u);
        e.maxThreads = static_cast<uint16_t>(flags >> 16);
        if ((flags & 0xfffeu) ||
            e.maxThreads > 1024u ||
            (e.maxThreads && !e.supportsNamedLookup) ||
            nameLen > 4096u ||
            blobLen == 0u ||
            static_cast<size_t>(end - ptr) < static_cast<size_t>(nameLen) + static_cast<size_t>(blobLen)) {
            if (error) {
                *error =
                    [NSError errorWithDomain:MTLBinaryArchiveDomain
                                        code:MTLBinaryArchiveErrorInvalidFile
                                    userInfo:@{NSLocalizedDescriptionKey : @"Corrupt binary archive entry payload"}];
            }
            return NO;
        }
        e.name.assign(reinterpret_cast<const char *>(ptr), nameLen);
        ptr += nameLen;
        e.blob.assign(ptr, ptr + blobLen);
        ptr += blobLen;
        loaded[keyToHexString(e.key)] = std::move(e);
    }

    std::lock_guard<std::mutex> lock(_lock);
    _entries = std::move(loaded);
    return YES;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLBinaryArchiveDescriptor *)descriptor
                                options:(NSUInteger)options
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device || !descriptor) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorInvalidFile
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid binary archive descriptor"}];
        }
        return nil;
    }
    self = [super init];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _options = options;

    if (descriptor.url) {
        NSError *readErr = nil;
        NSData *fileData = [NSData dataWithContentsOfURL:descriptor.url options:0 error:&readErr];
        if (!fileData) {
            if (error) {
                *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                             code:MTLBinaryArchiveErrorInvalidFile
                                         userInfo:@{
                                             NSLocalizedDescriptionKey : readErr.localizedDescription
                                                 ?: @"Unable to read binary archive file"
                                         }];
            }
            return nil;
        }
        if (![self loadFromData:fileData error:error]) {
            return nil;
        }
    }
    return self;
}

- (BOOL)storeCompiledResult:(const NVAirShaderResult *)result
                        key:(const uint8_t[32])key
                       name:(nullable NSString *)name
                      error:(NSError *_Nullable *_Nullable)error {
    return [self storeCompiledResult:result key:key name:name maxThreads:0u error:error];
}

- (BOOL)storeCompiledResult:(const NVAirShaderResult *)result
                        key:(const uint8_t[32])key
                       name:(nullable NSString *)name
                 maxThreads:(uint16_t)maxThreads
                      error:(NSError *_Nullable *_Nullable)error {
    if (!result || !key) {
        return NO;
    }
    uint8_t *blobPtr = nullptr;
    size_t blobSize = 0u;
    if (nvair_result_serialize(result, key, &blobPtr, &blobSize) != NVAIR_OK || !blobPtr || blobSize == 0u) {
        if (error) {
            *error = [NSError
                errorWithDomain:MTLBinaryArchiveDomain
                           code:MTLBinaryArchiveErrorCompilationFailure
                       userInfo:@{
                           NSLocalizedDescriptionKey : @"Failed to serialize compiled shader for binary archive"
                       }];
        }
        return NO;
    }
    NVBinaryArchiveEntry entry {};
    entry.supportsNamedLookup = name != nil;
    entry.maxThreads = maxThreads;
    memcpy(entry.key, key, 32u);
    entry.name = name ? name.UTF8String : "";
    entry.blob.assign(blobPtr, blobPtr + blobSize);
    nvair_free_blob(blobPtr);

    std::lock_guard<std::mutex> lock(_lock);
    _entries[keyToHexString(entry.key)] = std::move(entry);
    return YES;
}

- (BOOL)addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                          options:(NSUInteger)options
                                            error:(NSError *_Nullable *_Nullable)error {
    (void)options;
    if (!descriptor || !descriptor.computeFunction) {
        if (error) {
            *error = [NSError
                errorWithDomain:MTLBinaryArchiveDomain
                           code:MTLBinaryArchiveErrorCompilationFailure
                       userInfo:@{NSLocalizedDescriptionKey : @"Compute pipeline descriptor missing computeFunction"}];
        }
        return NO;
    }
    NSMutableArray<id<MTLDynamicLibrary>> *preloaded = [NSMutableArray array];
    if (descriptor.preloadedLibraries.count > 0u) {
        [preloaded addObjectsFromArray:descriptor.preloadedLibraries];
    }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    if (descriptor.insertLibraries.count > 0u) {
        [preloaded addObjectsFromArray:descriptor.insertLibraries];
    }
#pragma clang diagnostic pop
    NVMTLComputeRequirements requirements;
    if (!requirements.read(descriptor, error)) {
        return NO;
    }
    auto compile = [&](bool nonuniform, uint8_t *key) {
        return compileFunctionToAir(_nvDevice,
                                    descriptor.computeFunction,
                                    descriptor.linkedFunctions,
                                    preloaded.count > 0u ? preloaded : nil,
                                    descriptor.binaryArchives,
                                    MTLPipelineOptionNone,
                                    requirements.limit,
                                    nullptr,
                                    key,
                                    error,
                                    descriptor.supportIndirectCommandBuffers,
                                    NO,
                                    nonuniform,
                                    0u,
                                    usesOpenCL(descriptor),
                                    nonuniform ? nullptr : requirements.shape);
    };
    uint8_t key[32] {};
    NVAirShaderResult *res = compile(false, key);
    if (!res) {
        return NO;
    }
    uint8_t edgeKey[32] {};
    nonuniformArchiveKey(key, edgeKey);
    NVAirShaderResult *edge = compile(true, nullptr);
    BOOL ok = edge && [self storeCompiledResult:edge key:edgeKey name:nil error:error];
    nvair_result_destroy(edge);
    if (ok) {
        ok = [self storeCompiledResult:res
                                   key:key
                                  name:descriptor.computeFunction.name
                            maxThreads:requirements.limit
                                 error:error];
    }
    nvair_result_destroy(res);
    return ok;
}

- (BOOL)addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                            error:(NSError *_Nullable *_Nullable)error {
    return [self addComputePipelineFunctionsWithDescriptor:descriptor options:0u error:error];
}

- (BOOL)addRenderPipelineFunctionsWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                         options:(NSUInteger)options
                                           error:(NSError *_Nullable *_Nullable)error {
    (void)options;
    if (!descriptor || (!descriptor.vertexFunction && !descriptor.fragmentFunction)) {
        if (error) {
            *error = [NSError
                errorWithDomain:MTLBinaryArchiveDomain
                           code:MTLBinaryArchiveErrorCompilationFailure
                       userInfo:@{NSLocalizedDescriptionKey : @"Render pipeline descriptor has no shader functions"}];
        }
        return NO;
    }
    std::vector<NVAirStageIO> vsOutputs;
    if (descriptor.vertexFunction) {
        MTLLinkedFunctions *vLinked =
            [descriptor respondsToSelector:@selector(vertexLinkedFunctions)] ? descriptor.vertexLinkedFunctions : nil;
        NSArray<id<MTLDynamicLibrary>> *vPreloaded = [descriptor respondsToSelector:@selector(vertexPreloadedLibraries)]
                                                         ? descriptor.vertexPreloadedLibraries
                                                         : nil;
        uint8_t key[32] {};
        NVAirShaderResult *vs = compileFunctionToAir(_nvDevice,
                                                     descriptor.vertexFunction,
                                                     vLinked,
                                                     vPreloaded,
                                                     descriptor.binaryArchives,
                                                     MTLPipelineOptionNone,
                                                     0u,
                                                     nullptr,
                                                     key,
                                                     error);
        if (!vs) {
            return NO;
        }
        for (uint32_t i = 0u; i < vs->reflection.num_stage_ios; ++i) {
            if (vs->reflection.stage_ios[i].is_output) {
                vsOutputs.push_back(vs->reflection.stage_ios[i]);
            }
        }
        BOOL ok = [self storeCompiledResult:vs key:key name:descriptor.vertexFunction.name error:error];
        nvair_result_destroy(vs);
        if (!ok) {
            return NO;
        }
    }
    if (descriptor.fragmentFunction) {
        MTLLinkedFunctions *fLinked = nil;
        if (@available(macOS 14.0, *)) {
            fLinked = descriptor.fragmentLinkedFunctions;
        }
        NSArray<id<MTLDynamicLibrary>> *fPreloaded =
            [descriptor respondsToSelector:@selector(fragmentPreloadedLibraries)]
                ? descriptor.fragmentPreloadedLibraries
                : nil;
        uint8_t key[32] {};
        NVAirShaderResult *fs = compileFunctionToAirEx(_nvDevice,
                                                       descriptor.fragmentFunction,
                                                       fLinked,
                                                       fPreloaded,
                                                       descriptor.binaryArchives,
                                                       MTLPipelineOptionNone,
                                                       0u,
                                                       nullptr,
                                                       NO,
                                                       vsOutputs.empty() ? nullptr : vsOutputs.data(),
                                                       static_cast<uint32_t>(vsOutputs.size()),
                                                       nullptr,
                                                       nullptr,
                                                       key,
                                                       error);
        if (!fs) {
            return NO;
        }
        BOOL ok = [self storeCompiledResult:fs key:key name:descriptor.fragmentFunction.name error:error];
        nvair_result_destroy(fs);
        if (!ok) {
            return NO;
        }
    }
    return YES;
}

- (BOOL)addRenderPipelineFunctionsWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                           error:(NSError *_Nullable *_Nullable)error {
    return [self addRenderPipelineFunctionsWithDescriptor:descriptor options:0u error:error];
}

- (BOOL)addMeshRenderPipelineFunctionsWithDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                             options:(NSUInteger)options
                                               error:(NSError *_Nullable *_Nullable)error {
    (void)options;
    if (!descriptor || !descriptor.meshFunction) {
        if (error) {
            *error = [NSError
                errorWithDomain:MTLBinaryArchiveDomain
                           code:MTLBinaryArchiveErrorCompilationFailure
                       userInfo:@{NSLocalizedDescriptionKey : @"Mesh pipeline descriptor requires meshFunction"}];
        }
        return NO;
    }
    BOOL hasObj = (descriptor.objectFunction != nil);
    MTLLinkedFunctions *oLinked = nil;
    MTLLinkedFunctions *mLinked = nil;
    MTLLinkedFunctions *fLinked = nil;
    if (@available(macOS 14.0, *)) {
        oLinked = descriptor.objectLinkedFunctions;
        mLinked = descriptor.meshLinkedFunctions;
        fLinked = descriptor.fragmentLinkedFunctions;
    }
    NSArray<id<MTLBinaryArchive>> *binArchives = nil;
    if (@available(macOS 15.0, *)) {
        binArchives = descriptor.binaryArchives;
    }
    if (descriptor.objectFunction) {
        uint8_t key[32] {};
        NVAirShaderResult *os = compileFunctionToAirEx(_nvDevice,
                                                       descriptor.objectFunction,
                                                       oLinked,
                                                       nil,
                                                       binArchives,
                                                       MTLPipelineOptionNone,
                                                       0u,
                                                       nullptr,
                                                       NO,
                                                       nullptr,
                                                       0u,
                                                       nullptr,
                                                       nullptr,
                                                       key,
                                                       error);
        if (!os) {
            return NO;
        }
        BOOL ok = [self storeCompiledResult:os key:key name:descriptor.objectFunction.name error:error];
        nvair_result_destroy(os);
        if (!ok) {
            return NO;
        }
    }
    std::vector<NVAirStageIO> meshOutputs;
    uint32_t meshPrimOmap[4] {};
    bool hasGs = false;
    {
        uint8_t key[32] {};
        NVAirShaderResult *ms = compileFunctionToAirEx(_nvDevice,
                                                       descriptor.meshFunction,
                                                       mLinked,
                                                       nil,
                                                       binArchives,
                                                       MTLPipelineOptionNone,
                                                       0u,
                                                       nullptr,
                                                       hasObj,
                                                       nullptr,
                                                       0u,
                                                       nullptr,
                                                       nullptr,
                                                       key,
                                                       error);
        if (!ms) {
            return NO;
        }
        for (uint32_t i = 0u; i < ms->reflection.num_stage_ios; ++i) {
            if (ms->reflection.stage_ios[i].is_output) {
                meshOutputs.push_back(ms->reflection.stage_ios[i]);
            }
        }
        if (ms->has_gs_sph) {
            hasGs = true;
            for (uint32_t w = 0u; w < 4u; ++w) {
                meshPrimOmap[w] = (ms->gs_sph[13u + w] >> 16) | (ms->gs_sph[14u + w] << 16);
            }
        }
        BOOL ok = [self storeCompiledResult:ms key:key name:descriptor.meshFunction.name error:error];
        nvair_result_destroy(ms);
        if (!ok) {
            return NO;
        }
    }
    if (descriptor.fragmentFunction) {
        uint8_t key[32] {};
        NVAirShaderResult *fs = compileFunctionToAirEx(_nvDevice,
                                                       descriptor.fragmentFunction,
                                                       fLinked,
                                                       nil,
                                                       binArchives,
                                                       MTLPipelineOptionNone,
                                                       0u,
                                                       nullptr,
                                                       NO,
                                                       meshOutputs.empty() ? nullptr : meshOutputs.data(),
                                                       static_cast<uint32_t>(meshOutputs.size()),
                                                       hasGs ? meshPrimOmap : nullptr,
                                                       nullptr,
                                                       key,
                                                       error);
        if (!fs) {
            return NO;
        }
        BOOL ok = [self storeCompiledResult:fs key:key name:descriptor.fragmentFunction.name error:error];
        nvair_result_destroy(fs);
        if (!ok) {
            return NO;
        }
    }
    return YES;
}

- (BOOL)addMeshRenderPipelineFunctionsWithDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                               error:(NSError *_Nullable *_Nullable)error {
    return [self addMeshRenderPipelineFunctionsWithDescriptor:descriptor options:0u error:error];
}

- (BOOL)addTileRenderPipelineFunctionsWithDescriptor:(MTLTileRenderPipelineDescriptor *)descriptor
                                             options:(NSUInteger)options
                                               error:(NSError *_Nullable *_Nullable)error {
    (void)descriptor;
    (void)options;
    if (error) {
        *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                     code:MTLBinaryArchiveErrorCompilationFailure
                                 userInfo:@{NSLocalizedDescriptionKey : @"Tile render pipelines are not supported"}];
    }
    return NO;
}

- (BOOL)addTileRenderPipelineFunctionsWithDescriptor:(MTLTileRenderPipelineDescriptor *)descriptor
                                               error:(NSError *_Nullable *_Nullable)error {
    return [self addTileRenderPipelineFunctionsWithDescriptor:descriptor options:0u error:error];
}

- (BOOL)addFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor
                          library:(id<MTLLibrary>)library
                            error:(NSError *_Nullable *_Nullable)error {
    if (!descriptor || !library || !descriptor.name) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorCompilationFailure
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid function descriptor or library"}];
        }
        return NO;
    }
    id<MTLFunction> fn = nil;
    if (descriptor.constantValues) {
        fn = [library newFunctionWithName:descriptor.name constantValues:descriptor.constantValues error:error];
    } else {
        fn = [library newFunctionWithName:descriptor.name];
    }
    if (!fn) {
        if (error && !*error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorCompilationFailure
                                     userInfo:@{
                                         NSLocalizedDescriptionKey : [NSString
                                             stringWithFormat:@"Function '%@' not found in library", descriptor.name]
                                     }];
        }
        return NO;
    }
    if (fn.functionType == MTLFunctionTypeKernel) {
        MTLComputePipelineDescriptor *compute = [[MTLComputePipelineDescriptor alloc] init];
        compute.computeFunction = fn;
        compute.binaryArchives = descriptor.binaryArchives;
        return [self addComputePipelineFunctionsWithDescriptor:compute error:error];
    }
    uint8_t key[32] {};
    NVAirShaderResult *res = compileFunctionToAir(
        _nvDevice, fn, nil, nil, descriptor.binaryArchives, MTLPipelineOptionNone, 0u, nullptr, key, error);
    if (!res) {
        return NO;
    }
    BOOL ok = [self storeCompiledResult:res key:key name:descriptor.name error:error];
    nvair_result_destroy(res);
    return ok;
}

- (BOOL)addLibraryWithDescriptor:(id)descriptor error:(NSError *_Nullable *_Nullable)error {
    if (!descriptor) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorCompilationFailure
                                     userInfo:@{NSLocalizedDescriptionKey : @"Nil library descriptor"}];
        }
        return NO;
    }
    SEL funcsSel = sel_registerName("functions");
    if ([descriptor respondsToSelector:funcsSel]) {
        NSArray<id<MTLFunction>> *funcs = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(descriptor, funcsSel);
        for (id<MTLFunction> fn in funcs) {
            if (fn.functionType == MTLFunctionTypeKernel) {
                MTLComputePipelineDescriptor *compute = [[MTLComputePipelineDescriptor alloc] init];
                compute.computeFunction = fn;
                if (![self addComputePipelineFunctionsWithDescriptor:compute error:error]) {
                    return NO;
                }
                continue;
            }
            uint8_t key[32] {};
            NVAirShaderResult *res =
                compileFunctionToAir(_nvDevice, fn, nil, nil, nil, MTLPipelineOptionNone, 0u, nullptr, key, error);
            if (!res) {
                return NO;
            }
            BOOL ok = [self storeCompiledResult:res key:key name:fn.name error:error];
            nvair_result_destroy(res);
            if (!ok) {
                return NO;
            }
        }
    }
    return YES;
}

- (BOOL)serializeToURL:(NSURL *)url options:(NSUInteger)options error:(NSError *_Nullable *_Nullable)error {
    (void)options;
    if (!url) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorInvalidFile
                                     userInfo:@{NSLocalizedDescriptionKey : @"Serialization URL must not be nil"}];
        }
        return NO;
    }

    NSMutableData *out = [NSMutableData data];
    {
        std::lock_guard<std::mutex> lock(_lock);
        NVBinaryArchiveHeader hdr {};
        hdr.magic = kNVBinaryArchiveMagic;
        hdr.version = kNVBinaryArchiveVersion;
        hdr.sm = _nvDevice.hwInfo->sm;
        hdr.entryCount = static_cast<uint32_t>(_entries.size());
        [out appendBytes:&hdr length:sizeof(hdr)];

        for (const auto &kv : _entries) {
            const NVBinaryArchiveEntry &e = kv.second;
            const uint32_t nameLen = static_cast<uint32_t>(e.name.size());
            const uint32_t blobLen = static_cast<uint32_t>(e.blob.size());
            [out appendBytes:e.key length:32u];
            [out appendBytes:&nameLen length:sizeof(nameLen)];
            [out appendBytes:&blobLen length:sizeof(blobLen)];
            const uint32_t flags = e.supportsNamedLookup ? 1u | (static_cast<uint32_t>(e.maxThreads) << 16) : 0u;
            [out appendBytes:&flags length:sizeof(flags)];
            if (nameLen > 0u) {
                [out appendBytes:e.name.data() length:nameLen];
            }
            if (blobLen > 0u) {
                [out appendBytes:e.blob.data() length:blobLen];
            }
        }
    }

    NSError *writeErr = nil;
    if (![out writeToURL:url options:NSDataWritingAtomic error:&writeErr]) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorInvalidFile
                                     userInfo:@{
                                         NSLocalizedDescriptionKey : writeErr.localizedDescription
                                             ?: @"Failed to write binary archive"
                                     }];
        }
        return NO;
    }
    return YES;
}

- (BOOL)serializeToURL:(NSURL *)url error:(NSError *_Nullable *_Nullable)error {
    return [self serializeToURL:url options:0u error:error];
}

- (NSArray<NSString *> *)keys {
    std::lock_guard<std::mutex> lock(_lock);
    NSMutableArray<NSString *> *res = [NSMutableArray arrayWithCapacity:_entries.size()];
    for (const auto &kv : _entries) {
        [res addObject:[NSString stringWithUTF8String:kv.first.c_str()]];
    }
    return [res copy];
}

- (NSArray<NSString *> *)archiveFunctionIds {
    std::lock_guard<std::mutex> lock(_lock);
    NSMutableArray<NSString *> *res = [NSMutableArray arrayWithCapacity:_entries.size()];
    for (const auto &kv : _entries) {
        if (!kv.second.supportsNamedLookup) {
            continue;
        }
        const std::string &n = kv.second.name.empty() ? kv.first : kv.second.name;
        [res addObject:[NSString stringWithUTF8String:n.c_str()]];
    }
    return [res copy];
}

- (NSString *)formattedDescription:(NSUInteger)indent {
    (void)indent;
    std::lock_guard<std::mutex> lock(_lock);
    return [NSString stringWithFormat:@"<NVMTLBinaryArchive: label=%@ sm=%u entries=%zu>",
                                      _label ? _label : @"",
                                      _nvDevice.hwInfo->sm,
                                      _entries.size()];
}

- (void)storeComputePipelineDescriptor:(MTLComputePipelineDescriptor *)descriptor {
    [self addComputePipelineFunctionsWithDescriptor:descriptor error:nil];
}

- (void)storeRenderPipelineDescriptor:(MTLRenderPipelineDescriptor *)descriptor {
    [self addRenderPipelineFunctionsWithDescriptor:descriptor error:nil];
}

- (void)storeMeshRenderPipelineDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor {
    [self addMeshRenderPipelineFunctionsWithDescriptor:descriptor error:nil];
}

- (void)storeTileRenderPipelineDescriptor:(MTLTileRenderPipelineDescriptor *)descriptor {
    (void)descriptor;
}

- (nullable id)pipelineCollection {
    return nil;
}
- (BOOL)enumerateArchivesFromBackingFile:(id)block {
    (void)block;
    return YES;
}
- (BOOL)enumerateArchivesFromPipelineCollection:(id)block {
    (void)block;
    return YES;
}
- (BOOL)recompileToArchiveWithURL:(NSURL *)url error:(NSError *_Nullable *_Nullable)error {
    return [self serializeToURL:url error:error];
}

- (NVAirShaderResult *_Nullable)copyResultForKey:(const uint8_t[32])key {
    if (!key) {
        return nullptr;
    }
    std::vector<uint8_t> blob;
    {
        std::lock_guard<std::mutex> lock(_lock);
        auto it = _entries.find(keyToHexString(key));
        if (it == _entries.end()) {
            return nullptr;
        }
        blob = it->second.blob;
    }
    NVAirShaderResult *res = nullptr;
    if (nvair_result_deserialize(blob.data(), blob.size(), key, _nvDevice.hwInfo->sm, &res) != NVAIR_OK) {
        return nullptr;
    }
    return res;
}

- (NVAirShaderResult *_Nullable)copyResultForName:(NSString *)name maxThreads:(uint16_t *)maxThreads {
    if (!name || name.length == 0u) {
        return nullptr;
    }
    const std::string target = name.UTF8String;
    std::vector<uint8_t> blob;
    {
        std::lock_guard<std::mutex> lock(_lock);
        for (const auto &kv : _entries) {
            // A keyless lookup cannot validate legacy machine code against the original AIR.
            if (kv.second.supportsNamedLookup && (kv.second.name == target || kv.first == target)) {
                blob = kv.second.blob;
                *maxThreads = kv.second.maxThreads;
                break;
            }
        }
    }
    if (blob.empty()) {
        return nullptr;
    }
    NVAirShaderResult *res = nullptr;
    if (nvair_result_deserialize(blob.data(), blob.size(), nullptr, _nvDevice.hwInfo->sm, &res) != NVAIR_OK) {
        return nullptr;
    }
    return res;
}

@end

@implementation NVMTLPipelineLibrary {
    NVMTLDevice *_nvDevice;
    NSString *_label;
    NSString *_filePath;
    BOOL _disableRunTimeCompilation;
    NVMTLBinaryArchive *_archive;
    NVMTLLibrary *_metallib;
    NSArray<NSString *> *_pipelineNames;
}

- (id<MTLDevice>)device {
    return static_cast<id<MTLDevice>>(_nvDevice);
}
- (nullable NSString *)label {
    return _label;
}
- (void)setLabel:(nullable NSString *)label {
    _label = [label copy];
}
- (BOOL)disableRunTimeCompilation {
    return _disableRunTimeCompilation;
}
- (void)setDisableRunTimeCompilation:(BOOL)disable {
    _disableRunTimeCompilation = disable;
}
- (NSArray<NSString *> *)pipelineNames {
    return _pipelineNames ? _pipelineNames : @[];
}
- (nullable NSArray<NSString *> *)metallibPaths {
    return _filePath ? @[ _filePath ] : @[];
}
- (nullable id)pipelineCache {
    return _archive;
}
- (nullable id)functionCache {
    return _metallib;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                               filePath:(NSString *)filepath
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device || !filepath || filepath.length == 0u) {
        if (error) {
            *error = [NSError errorWithDomain:MTLLibraryErrorDomain
                                         code:MTLLibraryErrorUnsupported
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid pipeline library path"}];
        }
        return nil;
    }

    NSData *fileData = [NSData dataWithContentsOfFile:filepath options:0 error:error];
    if (!fileData || fileData.length < 4u) {
        return nil;
    }

    self = [super init];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _filePath = [filepath copy];

    uint32_t magic = 0u;
    memcpy(&magic, fileData.bytes, sizeof(magic));
    if (magic == kNVBinaryArchiveMagic) {
        MTLBinaryArchiveDescriptor *bd = [[MTLBinaryArchiveDescriptor alloc] init];
        bd.url = [NSURL fileURLWithPath:filepath];
        _archive = [[NVMTLBinaryArchive alloc] initWithDevice:device descriptor:bd options:0u error:error];
        if (!_archive) {
            return nil;
        }
        _pipelineNames = [_archive archiveFunctionIds];
        return self;
    }

    if (memcmp(fileData.bytes, "MTLB", 4u) == 0) {
        _metallib = [[NVMTLLibrary alloc] initWithDevice:device metallibData:fileData error:error];
        if (!_metallib) {
            return nil;
        }
        _pipelineNames = _metallib.functionNames;
        return self;
    }

    if (error) {
        *error = [NSError errorWithDomain:MTLLibraryErrorDomain
                                     code:MTLLibraryErrorUnsupported
                                 userInfo:@{NSLocalizedDescriptionKey : @"Unrecognized pipeline library file format"}];
    }
    return nil;
}

- (nullable MTLComputePipelineDescriptor *)newComputePipelineDescriptorWithName:(NSString *)name
                                                                          error:(NSError *_Nullable *_Nullable)error {
    if (!name || !_metallib) {
        if (error) {
            *error =
                [NSError errorWithDomain:MTLLibraryErrorDomain
                                    code:MTLLibraryErrorFunctionNotFound
                                userInfo:@{NSLocalizedDescriptionKey : @"Compute pipeline descriptor unavailable"}];
        }
        return nil;
    }
    id<MTLFunction> fn = [_metallib newFunctionWithName:name];
    if (!fn) {
        if (error) {
            *error = [NSError
                errorWithDomain:MTLLibraryErrorDomain
                           code:MTLLibraryErrorFunctionNotFound
                       userInfo:@{
                           NSLocalizedDescriptionKey : [NSString stringWithFormat:@"Pipeline '%@' not found", name]
                       }];
        }
        return nil;
    }
    MTLComputePipelineDescriptor *desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = fn;
    desc.label = name;
    return desc;
}

- (nullable id<MTLComputePipelineState>)
    newComputePipelineStateWithName:(NSString *)name
                            options:(MTLPipelineOption)options
                         reflection:(MTLAutoreleasedComputePipelineReflection *_Nullable)reflection
                              error:(NSError *_Nullable *_Nullable)error {
    if (!name) {
        return nil;
    }
    if (_archive) {
        uint16_t maxThreads = 0u;
        NVAirShaderResult *res = [_archive copyResultForName:name maxThreads:&maxThreads];
        if (res && res->stage == NVAIR_STAGE_COMPUTE) {
            if (reflection) {
                *reflection = nil;
            }
            return static_cast<id<MTLComputePipelineState>>([[NVMTLComputePipelineState alloc] initWithDevice:_nvDevice
                                                                                            precompiledResult:res
                                                                                                      archive:_archive
                                                                                                   maxThreads:maxThreads
                                                                                                        label:name
                                                                                                        error:error]);
        }
        if (res) {
            nvair_result_destroy(res);
        }
    }
    if (_disableRunTimeCompilation) {
        if (error) {
            *error = [NSError
                errorWithDomain:MTLBinaryArchiveDomain
                           code:MTLBinaryArchiveErrorUnexpectedElement
                       userInfo:@{
                           NSLocalizedDescriptionKey : [NSString
                               stringWithFormat:@"Pipeline '%@' requires runtime compilation which is disabled", name]
                       }];
        }
        return nil;
    }
    MTLComputePipelineDescriptor *desc = [self newComputePipelineDescriptorWithName:name error:error];
    if (!desc) {
        return nil;
    }
    return [_nvDevice newComputePipelineStateWithDescriptor:desc options:options reflection:reflection error:error];
}

- (nullable MTLRenderPipelineDescriptor *)newRenderPipelineDescriptorWithName:(NSString *)name
                                                                        error:(NSError *_Nullable *_Nullable)error {
    (void)name;
    if (error) {
        *error =
            [NSError errorWithDomain:MTLLibraryErrorDomain
                                code:MTLLibraryErrorFunctionNotFound
                            userInfo:@{NSLocalizedDescriptionKey : @"Render pipeline descriptor not found in library"}];
    }
    return nil;
}

- (nullable id<MTLRenderPipelineState>)
    newRenderPipelineStateWithName:(NSString *)name
                           options:(MTLPipelineOption)options
                        reflection:(MTLAutoreleasedRenderPipelineReflection *_Nullable)reflection
                             error:(NSError *_Nullable *_Nullable)error {
    (void)options;
    if (reflection) {
        *reflection = nil;
    }
    if (error) {
        *error = [NSError errorWithDomain:MTLLibraryErrorDomain
                                     code:MTLLibraryErrorFunctionNotFound
                                 userInfo:@{
                                     NSLocalizedDescriptionKey : [NSString
                                         stringWithFormat:@"Render pipeline '%@' not found", name ? name : @""]
                                 }];
    }
    return nil;
}

@end

// Resolve LLVM through GPUCompiler so modules and their owner always share one LLVM ABI.
struct NVMTLAirReflectionWriter {
    void *image = dlopen("/System/Library/PrivateFrameworks/GPUCompiler.framework/GPUCompiler", RTLD_LAZY | RTLD_LOCAL);

    template <typename T> T resolve(const char *symbol) const {
        return image ? reinterpret_cast<T>(dlsym(image, symbol)) : nullptr;
    }

    void *(*createContext)() = resolve<decltype(createContext)>("LLVMContextCreate");
    void (*disposeContext)(void *) = resolve<decltype(disposeContext)>("LLVMContextDispose");
    void *(*createBuffer)(const char *,
                          size_t,
                          const char *) = resolve<decltype(createBuffer)>("LLVMCreateMemoryBufferWithMemoryRangeCopy");
    void (*disposeBuffer)(void *) = resolve<decltype(disposeBuffer)>("LLVMDisposeMemoryBuffer");
    int (*parse)(void *, void *, void **, char **) = resolve<decltype(parse)>("LLVMParseBitcodeInContext");
    void (*disposeModule)(void *) = resolve<decltype(disposeModule)>("LLVMDisposeModule");
    int (*verify)(void *) = resolve<decltype(verify)>("MTLVerifyAIRModule");
    void *(*write)(void *) = resolve<decltype(write)>("MTLWriteAIRReflectionToMemoryBuffer");
    const char *(*bufferStart)(void *) = resolve<decltype(bufferStart)>("LLVMGetBufferStart");
    size_t (*bufferSize)(void *) = resolve<decltype(bufferSize)>("LLVMGetBufferSize");

    void *(*findFunction)(void *, const char *) = resolve<decltype(findFunction)>("LLVMGetNamedFunction");
    void *(*copyMetadata)(void *, size_t *) = resolve<decltype(copyMetadata)>("LLVMGlobalCopyAllMetadata");
    void (*disposeMetadata)(void *) = resolve<decltype(disposeMetadata)>("LLVMDisposeValueMetadataEntries");
    unsigned (*kindID)(void *, const char *, unsigned) = resolve<decltype(kindID)>("LLVMGetMDKindIDInContext");
    unsigned (*kind)(void *, unsigned) = resolve<decltype(kind)>("LLVMValueMetadataEntriesGetKind");
    void *(*metadata)(void *, unsigned) = resolve<decltype(metadata)>("LLVMValueMetadataEntriesGetMetadata");
    void *(*asValue)(void *, void *) = resolve<decltype(asValue)>("LLVMMetadataAsValue");
    unsigned (*operandCount)(void *) = resolve<decltype(operandCount)>("LLVMGetMDNodeNumOperands");
    void (*operands)(void *, void **) = resolve<decltype(operands)>("LLVMGetMDNodeOperands");
    void *(*isString)(void *) = resolve<decltype(isString)>("LLVMIsAMDString");
    const char *(*string)(void *, unsigned *) = resolve<decltype(string)>("LLVMGetMDString");

    bool hasMetadata = findFunction &&
                       copyMetadata &&
                       disposeMetadata &&
                       kindID &&
                       kind &&
                       metadata &&
                       asValue &&
                       operandCount &&
                       operands &&
                       isString &&
                       string;
    bool ready = createContext &&
                 disposeContext &&
                 createBuffer &&
                 disposeBuffer &&
                 parse &&
                 disposeModule &&
                 verify &&
                 write &&
                 bufferStart &&
                 bufferSize;
};

static const NVMTLAirReflectionWriter &airReflectionWriter() {
    static const NVMTLAirReflectionWriter writer {};
    return writer;
}

template <typename F> static void withAirModule(id bitcode, F consume) {
    if (![bitcode isKindOfClass:[NSData class]]) {
        return;
    }
    NSData *data = static_cast<NSData *>(bitcode);
    if (data.length < 4 || (memcmp(data.bytes, "BC\xc0\xde", 4) && memcmp(data.bytes, "\xde\xc0\x17\x0b", 4))) {
        return;
    }
    const auto &writer = airReflectionWriter();
    if (!writer.ready) {
        return;
    }
    using Handle = std::unique_ptr<void, void (*)(void *)>;
    Handle context(writer.createContext(), writer.disposeContext);
    Handle input(writer.createBuffer(static_cast<const char *>(data.bytes), data.length, "AIR"), writer.disposeBuffer);
    void *module = nullptr;
    if (!context || !input || writer.parse(context.get(), input.get(), &module, nullptr) != 0 || !module) {
        return;
    }
    Handle parsed(module, writer.disposeModule);
    if (!writer.verify(parsed.get())) {
        return;
    }
    consume(writer, context.get(), parsed.get());
}

static dispatch_data_t reflectionFromBitcode(id bitcode) {
    dispatch_data_t result = nil;
    withAirModule(bitcode, [&](const NVMTLAirReflectionWriter &writer, void *, void *module) {
        std::unique_ptr<void, void (*)(void *)> output(writer.write(module), writer.disposeBuffer);
        if (!output) {
            return;
        }
        const char *bytes = writer.bufferStart(output.get());
        size_t size = writer.bufferSize(output.get());
        if (bytes && size >= 8 && memcmp(bytes + 4, "AIRR", 4) == 0) {
            result = dispatch_data_create(bytes, size, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        }
    });
    return result;
}

static NSData *openCLMetadata(id<MTLFunction> function, const NVAirReflection &refl, NSUInteger count) {
    NSMutableDictionary *info = [[NSMutableDictionary alloc] init];
    if (refl.has_fixed_workgroup_size) {
        const auto &size = refl.workgroup_size;
        info[@"air.work_group_size"] = @[ @(size[0]), @(size[1]), @(size[2]) ];
    }
    id bitcode = [function respondsToSelector:@selector(bitcodeData)]
                     ? [static_cast<id<NVMTLFunctionBitcodeSPI>>(function) bitcodeData]
                     : nil;
    withAirModule(bitcode, [&](const NVMTLAirReflectionWriter &api, void *ctx, void *module) {
        if (!api.hasMetadata || !count || !function.name.UTF8String) {
            return;
        }
        void *fn = api.findFunction(module, function.name.UTF8String);
        if (!fn) {
            return;
        }
        size_t n = 0;
        std::unique_ptr<void, void (*)(void *)> entries(api.copyMetadata(fn, &n), api.disposeMetadata);
        if (!entries || n > UINT_MAX) {
            return;
        }
        // Only complete source-order arrays may be passed to the OpenCL argument reader.
        for (NSString *key in @[ @"kernel_arg_name", @"kernel_arg_type", @"kernel_arg_type_qual" ]) {
            const unsigned kind = api.kindID(ctx, key.UTF8String, static_cast<unsigned>(key.length));
            for (unsigned i = 0; i < n; ++i) {
                if (api.kind(entries.get(), i) != kind) {
                    continue;
                }
                void *node = api.asValue(ctx, api.metadata(entries.get(), i));
                if (!node || api.operandCount(node) != count) {
                    break;
                }
                std::vector<void *> values(count);
                api.operands(node, values.data());
                NSMutableArray *items = [[NSMutableArray alloc] initWithCapacity:count];
                for (auto value : values) {
                    if (!value || !api.isString(value)) {
                        break;
                    }
                    unsigned size = 0;
                    const char *bytes = api.string(value, &size);
                    NSString *item = [[NSString alloc] initWithBytes:bytes length:size encoding:NSUTF8StringEncoding];
                    if (!item) {
                        break;
                    }
                    if ([key isEqualToString:@"kernel_arg_type_qual"]) {
                        NSArray *words = [item componentsSeparatedByString:@" "];
                        unsigned flags = ([words containsObject:@"const"] ? 1u : 0u) |
                                         ([words containsObject:@"restrict"] ? 2u : 0u) |
                                         ([words containsObject:@"volatile"] ? 4u : 0u);
                        [items addObject:@(flags << 17)];
                    } else {
                        [items addObject:item];
                    }
                }
                if (items.count == count) {
                    info[[@"air." stringByAppendingString:key]] = items;
                }
                break;
            }
        }
    });
    return info.count ? [NSPropertyListSerialization dataWithPropertyList:info
                                                                   format:NSPropertyListBinaryFormat_v1_0
                                                                  options:0
                                                                    error:nil]
                      : nil;
}

@implementation NVMTLCompiler {
    __weak NVMTLDevice *_nvDevice;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device {
    self = [super init];
    if (self) {
        _nvDevice = device;
    }
    return self;
}

- (uint64_t)compilerFlags {
    return 0ull;
}
- (nullable NSString *)pluginPath {
    return nil;
}
- (BOOL)allowLibrariesFromOtherPlatforms {
    return YES;
}
- (void)unloadShaderCaches {
}
- (NSDictionary *)pipelineCacheStats {
    return @{};
}
- (NSDictionary *)libraryCacheStats {
    return @{};
}

- (BOOL)addComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                     destinationBinaryArchive:(id<MTLBinaryArchive>)archive
                                      options:(NSUInteger)options
                                        error:(NSError *_Nullable *_Nullable)error {
    if (!archive || ![archive isKindOfClass:[NVMTLBinaryArchive class]]) {
        return NO;
    }
    return [static_cast<NVMTLBinaryArchive *>(archive) addComputePipelineFunctionsWithDescriptor:descriptor
                                                                                         options:options
                                                                                           error:error];
}

- (BOOL)addRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                    destinationBinaryArchive:(id<MTLBinaryArchive>)archive
                                     options:(NSUInteger)options
                                       error:(NSError *_Nullable *_Nullable)error {
    if (!archive || ![archive isKindOfClass:[NVMTLBinaryArchive class]]) {
        return NO;
    }
    return [static_cast<NVMTLBinaryArchive *>(archive) addRenderPipelineFunctionsWithDescriptor:descriptor
                                                                                        options:options
                                                                                          error:error];
}

- (BOOL)addMeshRenderPipelineStateWithDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                        destinationBinaryArchive:(id<MTLBinaryArchive>)archive
                                         options:(NSUInteger)options
                                           error:(NSError *_Nullable *_Nullable)error {
    if (!archive || ![archive isKindOfClass:[NVMTLBinaryArchive class]]) {
        return NO;
    }
    return [static_cast<NVMTLBinaryArchive *>(archive) addMeshRenderPipelineFunctionsWithDescriptor:descriptor
                                                                                            options:options
                                                                                              error:error];
}

- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                      options:(MTLPipelineOption)options
                                   reflection:(MTLAutoreleasedComputePipelineReflection *_Nullable)reflection
                                        error:(NSError *_Nullable *_Nullable)error
                            completionHandler:
                                (MTLNewComputePipelineStateWithReflectionCompletionHandler)completionHandler {
    NVMTLDevice *dev = _nvDevice;
    MTLComputePipelineReflection *refl = nil;
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        dev ? [dev newComputePipelineStateWithDescriptor:descriptor options:options reflection:&refl error:&err] : nil;
    if (reflection)
        *reflection = refl;
    if (error)
        *error = err;
    if (completionHandler) {
        completionHandler(pso, refl, err);
    }
}

- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                     options:(MTLPipelineOption)options
                                  reflection:(MTLAutoreleasedRenderPipelineReflection *_Nullable)reflection
                                       error:(NSError *_Nullable *_Nullable)error
                           completionHandler:
                               (MTLNewRenderPipelineStateWithReflectionCompletionHandler)completionHandler {
    NVMTLDevice *dev = _nvDevice;
    MTLRenderPipelineReflection *refl = nil;
    NSError *err = nil;
    id<MTLRenderPipelineState> pso =
        dev ? [dev newRenderPipelineStateWithDescriptor:descriptor options:options reflection:&refl error:&err] : nil;
    if (reflection)
        *reflection = refl;
    if (error)
        *error = err;
    if (completionHandler) {
        completionHandler(pso, refl, err);
    }
}

- (void)newPrecompiledComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                                 options:(MTLPipelineOption)options
                                           pipelineCache:(nullable id)pipelineCache
                                       completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)
                                                             completionHandler {
    (void)pipelineCache;
    NVMTLDevice *dev = _nvDevice;
    if (dev) {
        [dev newComputePipelineStateWithDescriptor:descriptor options:options completionHandler:completionHandler];
    } else if (completionHandler) {
        completionHandler(nil, nil, nil);
    }
}

- (void)newPrecompiledRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                options:(MTLPipelineOption)options
                                          pipelineCache:(nullable id)pipelineCache
                                      completionHandler:
                                          (MTLNewRenderPipelineStateWithReflectionCompletionHandler)completionHandler {
    (void)pipelineCache;
    NVMTLDevice *dev = _nvDevice;
    if (dev) {
        [dev newRenderPipelineStateWithDescriptor:descriptor options:options completionHandler:completionHandler];
    } else if (completionHandler) {
        completionHandler(nil, nil, nil);
    }
}

static dispatch_data_t buildStitchingMtlpsbin(const NVAirStitchableReflection &refl) {
    std::vector<uint8_t> out;
    out.reserve(256u + refl.num_args * 64u);
    auto appendBytes = [&](const void *p, size_t n) {
        const size_t o = out.size();
        out.resize(o + n);
        memcpy(out.data() + o, p, n);
    };
    auto appendU32 = [&](uint32_t v) { appendBytes(&v, sizeof(v)); };
    auto appendCStr = [&](const char *s) {
        const char *str = s ? s : "";
        appendBytes(str, strlen(str) + 1u);
    };

    appendBytes("MTLPSBIN", 8u);
    appendU32(0u); // version
    appendU32(0u); // builtInCount
    const size_t endOffPos = out.size();
    appendU32(0u); // endOffset placeholder
    appendU32(refl.num_args + 1u); // totalEntries = args + returnType

    auto emitParam = [&](const NVAirStitchableParam &p, uint32_t idx) {
        appendCStr(p.name[0] ? p.name : "arg");
        const uint32_t flags = 0x14u | ((p.access & 0xfu) << 5) | (1u << 9);
        appendU32(flags);
        appendU32(idx);
        appendU32(0u);
        appendU32(p.data_type);
        appendU32(p.data_type == 60u ? 4u : 0u);
        appendU32(p.data_type == 60u ? 4u : 0u);
        appendU32(p.tex_data_type);
        appendU32(p.tex_type | (p.is_depth_texture ? (1u << 16) : 0u));
        appendU32(p.addr_space);
        appendU32(p.tex_access);
        appendU32(p.array_len);
        if (p.data_type == 1u || p.data_type == 0x8au) {
            appendCStr(p.struct_name[0] ? p.struct_name : "struct");
            appendU32(0u); // memberCount
        }
    };

    for (uint32_t i = 0u; i < refl.num_args; ++i) {
        emitParam(refl.args[i], i);
    }
    emitParam(refl.return_type, refl.num_args);

    const uint32_t endOff = static_cast<uint32_t>(out.size());
    memcpy(out.data() + endOffPos, &endOff, sizeof(endOff));
    appendU32(0u); // primitiveKind
    return dispatch_data_create(out.data(), out.size(), nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
}

- (void)reflectionWithFunction:(id<MTLFunction>)function
                       options:(NSUInteger)options
                          sync:(BOOL)sync
               pipelineLibrary:(nullable id)pipelineLibrary
                binaryArchives:(nullable NSArray *)binaryArchives
                  compilerTask:(nullable id)compilerTask
             completionHandler:(void (^)(uint64_t status, dispatch_data_t _Nullable data, NSString *_Nullable error))
                                   completionHandler {
    (void)sync;
    (void)pipelineLibrary;
    (void)binaryArchives;
    (void)compilerTask;
    if (!completionHandler) {
        return;
    }
    id rdata = nil;
    if (function && [function respondsToSelector:@selector(reflectionData)]) {
        rdata = [static_cast<id<NVMTLFunctionBitcodeSPI>>(function) reflectionData];
    }
    const BOOL wantStitchBin =
        ((options & 0x20000000u) != 0u) ||
        (function && (function.functionType == MTLFunctionTypeVisible ||
                      function.functionType == MTLFunctionTypeIntersection));
    if (wantStitchBin && function) {
        BOOL alreadyPsbin = NO;
        if (rdata && [rdata conformsToProtocol:@protocol(OS_dispatch_data)]) {
            const void *bufPtr = nullptr;
            size_t bufLen = 0u;
            dispatch_data_t mapped = dispatch_data_create_map(static_cast<dispatch_data_t>(rdata), &bufPtr, &bufLen);
            if (mapped && bufPtr && bufLen >= 8u && memcmp(bufPtr, "MTLPSBIN", 8u) == 0) {
                alreadyPsbin = YES;
            }
            (void)mapped;
        }
        if (!alreadyPsbin) {
            NSData *payload = nil;
            BOOL isMetallib = NO;
            NSString *entryName = nil;
            std::vector<NVAirFunctionConstant> fconsts;
            extractFunctionPayload(function, &payload, &isMetallib, &entryName, fconsts);
            NVAirStitchableReflection srefl {};
            if (payload && payload.length > 0u &&
                nvair_reflect_stitchable_function(
                    payload.bytes, payload.length, isMetallib ? true : false, entryName.UTF8String, &srefl) ==
                    NVAIR_OK) {
                dispatch_data_t psbin = buildStitchingMtlpsbin(srefl);
                if (psbin) {
                    completionHandler(0ull, psbin, nil);
                    return;
                }
            }
        }
    }
    dispatch_data_t data = nil;
    if ([rdata conformsToProtocol:@protocol(OS_dispatch_data)]) {
        data = static_cast<dispatch_data_t>(rdata);
    } else if ([rdata isKindOfClass:[NSData class]]) {
        NSData *bytes = static_cast<NSData *>(rdata);
        data = dispatch_data_create(bytes.bytes, bytes.length, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    }
    if (data && dispatch_data_get_size(data) < 8) {
        data = nil;
    }
    if (!data &&
        function.functionType == MTLFunctionTypeKernel &&
        [function respondsToSelector:@selector(bitcodeData)]) {
        data = reflectionFromBitcode([static_cast<id<NVMTLFunctionBitcodeSPI>>(function) bitcodeData]);
    }
    if (data) {
        completionHandler(0ull, data, nil);
    } else {
        completionHandler(1ull, nil, @"Function has no reflection metadata");
    }
}

- (void)reflectionWithFunction:(id<MTLFunction>)function
                       options:(NSUInteger)options
                          sync:(BOOL)sync
               pipelineLibrary:(nullable id)pipelineLibrary
                binaryArchives:(nullable NSArray *)binaryArchives
             completionHandler:(void (^)(uint64_t, dispatch_data_t _Nullable, NSString *_Nullable))completionHandler {
    [self reflectionWithFunction:function
                         options:options
                            sync:sync
                 pipelineLibrary:pipelineLibrary
                  binaryArchives:binaryArchives
                    compilerTask:nil
               completionHandler:completionHandler];
}

- (void)reflectionWithFunction:(id<MTLFunction>)function
                       options:(NSUInteger)options
                          sync:(BOOL)sync
                binaryArchives:(nullable NSArray *)binaryArchives
                  compilerTask:(nullable id)compilerTask
             completionHandler:(void (^)(uint64_t, dispatch_data_t _Nullable, NSString *_Nullable))completionHandler {
    [self reflectionWithFunction:function
                         options:options
                            sync:sync
                 pipelineLibrary:nil
                  binaryArchives:binaryArchives
                    compilerTask:compilerTask
               completionHandler:completionHandler];
}

- (void)reflectionWithFunction:(id<MTLFunction>)function
                       options:(NSUInteger)options
                          sync:(BOOL)sync
                binaryArchives:(nullable NSArray *)binaryArchives
             completionHandler:(void (^)(uint64_t, dispatch_data_t _Nullable, NSString *_Nullable))completionHandler {
    [self reflectionWithFunction:function
                         options:options
                            sync:sync
                 pipelineLibrary:nil
                  binaryArchives:binaryArchives
                    compilerTask:nil
               completionHandler:completionHandler];
}

- (void)reflectionWithFunction:(id<MTLFunction>)function
                       options:(NSUInteger)options
                          sync:(BOOL)sync
               pipelineLibrary:(nullable id)pipelineLibrary
                  compilerTask:(nullable id)compilerTask
             completionHandler:(void (^)(uint64_t, dispatch_data_t _Nullable, NSString *_Nullable))completionHandler {
    [self reflectionWithFunction:function
                         options:options
                            sync:sync
                 pipelineLibrary:pipelineLibrary
                  binaryArchives:nil
                    compilerTask:compilerTask
               completionHandler:completionHandler];
}

- (void)reflectionWithFunction:(id<MTLFunction>)function
                       options:(NSUInteger)options
                          sync:(BOOL)sync
               pipelineLibrary:(nullable id)pipelineLibrary
             completionHandler:(void (^)(uint64_t, dispatch_data_t _Nullable, NSString *_Nullable))completionHandler {
    [self reflectionWithFunction:function
                         options:options
                            sync:sync
                 pipelineLibrary:pipelineLibrary
                  binaryArchives:nil
                    compilerTask:nil
               completionHandler:completionHandler];
}

- (void)reflectionWithFunction:(id<MTLFunction>)function
                       options:(NSUInteger)options
                          sync:(BOOL)sync
                  compilerTask:(nullable id)compilerTask
             completionHandler:(void (^)(uint64_t, dispatch_data_t _Nullable, NSString *_Nullable))completionHandler {
    [self reflectionWithFunction:function
                         options:options
                            sync:sync
                 pipelineLibrary:nil
                  binaryArchives:nil
                    compilerTask:compilerTask
               completionHandler:completionHandler];
}

- (void)reflectionWithFunction:(id<MTLFunction>)function
                       options:(NSUInteger)options
                          sync:(BOOL)sync
             completionHandler:(void (^)(uint64_t, dispatch_data_t _Nullable, NSString *_Nullable))completionHandler {
    [self reflectionWithFunction:function
                         options:options
                            sync:sync
                 pipelineLibrary:nil
                  binaryArchives:nil
                    compilerTask:nil
               completionHandler:completionHandler];
}

- (void)reflectionWithFunction:(id<MTLFunction>)function
                       options:(NSUInteger)options
                  compilerTask:(nullable id)compilerTask
             completionHandler:(void (^)(uint64_t, dispatch_data_t _Nullable, NSString *_Nullable))completionHandler {
    [self reflectionWithFunction:function
                         options:options
                            sync:NO
                 pipelineLibrary:nil
                  binaryArchives:nil
                    compilerTask:compilerTask
               completionHandler:completionHandler];
}

- (void)reflectionWithFunction:(id<MTLFunction>)function
                       options:(NSUInteger)options
             completionHandler:(void (^)(uint64_t, dispatch_data_t _Nullable, NSString *_Nullable))completionHandler {
    [self reflectionWithFunction:function
                         options:options
                            sync:NO
                 pipelineLibrary:nil
                  binaryArchives:nil
                    compilerTask:nil
               completionHandler:completionHandler];
}

@end
