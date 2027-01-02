/*
 * nv_optix_proto.h — Self-contained clean-room OptiX 8.0 (ABI 87, 48-slot)
 * C type definitions and host <-> nv-vm guest binary RPC wire protocol.
 *
 * Carried over NV_BRIDGE_OP_CUDA_CALL with fn = NV_CUDA_OP_OPTIX_CALL (214),
 * automatically spilling payloads > 16 MiB through NV_CU_STAGE_BLOB (205).
 */
#ifndef NV_OPTIX_PROTO_H
#define NV_OPTIX_PROTO_H

#include <stddef.h>
#include <stdint.h>

#include "nv_cuda_proto.h"

#define NV_OPTIX_ABI_VERSION             87
#define NV_OPTIX_SBT_RECORD_HEADER_SIZE  ((size_t)32)
#define NV_OPTIX_SBT_RECORD_ALIGNMENT    16ULL
#define NV_OPTIX_ACCEL_BUFFER_ALIGNMENT  128ULL

/* --- Clean-room CUDA handle typedefs (if not already typedef'd by caller) --- */
#ifndef NV_OPTIX_HAVE_CUDA_TYPES
#define NV_OPTIX_HAVE_CUDA_TYPES
typedef uint64_t OptixCUdeviceptr;
typedef void    *OptixCUcontext;
typedef void    *OptixCUstream;
#endif

/* --- Opaque OptiX API handle types --- */
typedef struct OptixDeviceContext_t *OptixDeviceContext;
typedef struct OptixModule_t        *OptixModule;
typedef struct OptixProgramGroup_t  *OptixProgramGroup;
typedef struct OptixPipeline_t      *OptixPipeline;
typedef struct OptixDenoiser_t      *OptixDenoiser;
typedef struct OptixTask_t          *OptixTask;
typedef uint64_t                     OptixTraversableHandle;
typedef uint32_t                     OptixVisibilityMask;

/* --- OptixResult status codes --- */
typedef enum OptixResult {
    OPTIX_SUCCESS                               = 0,
    OPTIX_ERROR_INVALID_VALUE                   = 7001,
    OPTIX_ERROR_HOST_OUT_OF_MEMORY              = 7002,
    OPTIX_ERROR_INVALID_OPERATION               = 7003,
    OPTIX_ERROR_FILE_IO_ERROR                   = 7004,
    OPTIX_ERROR_INVALID_FILE_FORMAT             = 7005,
    OPTIX_ERROR_DISK_CACHE_INVALID_PATH         = 7010,
    OPTIX_ERROR_DISK_CACHE_PERMISSION_ERROR     = 7011,
    OPTIX_ERROR_DISK_CACHE_DATABASE_ERROR       = 7012,
    OPTIX_ERROR_DISK_CACHE_INVALID_DATA         = 7013,
    OPTIX_ERROR_LAUNCH_FAILURE                  = 7050,
    OPTIX_ERROR_INVALID_DEVICE_CONTEXT          = 7051,
    OPTIX_ERROR_CUDA_NOT_INITIALIZED            = 7052,
    OPTIX_ERROR_VALIDATION_FAILURE              = 7053,
    OPTIX_ERROR_INVALID_INPUT                   = 7200,
    OPTIX_ERROR_INVALID_LAUNCH_PARAMETER        = 7201,
    OPTIX_ERROR_INVALID_PAYLOAD_ACCESS          = 7202,
    OPTIX_ERROR_INVALID_ATTRIBUTE_ACCESS        = 7203,
    OPTIX_ERROR_INVALID_FUNCTION_USE            = 7204,
    OPTIX_ERROR_INVALID_FUNCTION_ARGUMENTS      = 7205,
    OPTIX_ERROR_PIPELINE_OUT_OF_CONSTANT_MEMORY = 7250,
    OPTIX_ERROR_PIPELINE_LINK_ERROR             = 7251,
    OPTIX_ERROR_ILLEGAL_DURING_TASK_EXECUTE     = 7270,
    OPTIX_ERROR_INTERNAL_COMPILER_ERROR         = 7299,
    OPTIX_ERROR_DENOISER_MODEL_NOT_SET          = 7300,
    OPTIX_ERROR_DENOISER_NOT_INITIALIZED        = 7301,
    OPTIX_ERROR_NOT_COMPATIBLE                  = 7400,
    OPTIX_ERROR_PAYLOAD_TYPE_MISMATCH           = 7500,
    OPTIX_ERROR_PAYLOAD_TYPE_RESOLUTION_FAILED  = 7501,
    OPTIX_ERROR_PAYLOAD_TYPE_ID_INVALID         = 7502,
    OPTIX_ERROR_NOT_SUPPORTED                   = 7800,
    OPTIX_ERROR_UNSUPPORTED_ABI_VERSION         = 7801,
    OPTIX_ERROR_FUNCTION_TABLE_SIZE_MISMATCH    = 7802,
    OPTIX_ERROR_INVALID_ENTRY_FUNCTION_OPTIONS  = 7803,
    OPTIX_ERROR_LIBRARY_NOT_FOUND               = 7804,
    OPTIX_ERROR_ENTRY_SYMBOL_NOT_FOUND          = 7805,
    OPTIX_ERROR_LIBRARY_UNLOAD_FAILURE          = 7806,
    OPTIX_ERROR_DEVICE_OUT_OF_MEMORY            = 7807,
    OPTIX_ERROR_CUDA_ERROR                      = 7900,
    OPTIX_ERROR_INTERNAL_ERROR                  = 7990,
    OPTIX_ERROR_UNKNOWN                         = 7999
} OptixResult;

/* --- Device properties & context options --- */
typedef enum OptixDeviceProperty {
    OPTIX_DEVICE_PROPERTY_LIMIT_MAX_TRACE_DEPTH                   = 0x2001,
    OPTIX_DEVICE_PROPERTY_LIMIT_MAX_TRAVERSABLE_GRAPH_DEPTH       = 0x2002,
    OPTIX_DEVICE_PROPERTY_LIMIT_MAX_PRIMITIVES_PER_GAS            = 0x2003,
    OPTIX_DEVICE_PROPERTY_LIMIT_MAX_INSTANCES_PER_IAS             = 0x2004,
    OPTIX_DEVICE_PROPERTY_RTCORE_VERSION                          = 0x2005,
    OPTIX_DEVICE_PROPERTY_LIMIT_MAX_INSTANCE_ID                   = 0x2006,
    OPTIX_DEVICE_PROPERTY_LIMIT_NUM_BITS_INSTANCE_VISIBILITY_MASK = 0x2007,
    OPTIX_DEVICE_PROPERTY_LIMIT_MAX_SBT_RECORDS_PER_GAS           = 0x2008,
    OPTIX_DEVICE_PROPERTY_LIMIT_MAX_SBT_OFFSET                    = 0x2009,
    OPTIX_DEVICE_PROPERTY_SHADER_EXECUTION_REORDERING             = 0x200A
} OptixDeviceProperty;

typedef void (*OptixLogCallback)(unsigned int level, const char *tag,
                                 const char *message, void *cbdata);

typedef enum OptixDeviceContextValidationMode {
    OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_OFF = 0,
    OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL = -1
} OptixDeviceContextValidationMode;

typedef struct OptixDeviceContextOptions {
    OptixLogCallback                 logCallbackFunction;
    void                            *logCallbackData;
    int                              logCallbackLevel;
    OptixDeviceContextValidationMode validationMode;
} OptixDeviceContextOptions;

/* --- Compile, payload, module, builtin IS & pipeline options --- */
typedef enum OptixCompileOptimizationLevel {
    OPTIX_COMPILE_OPTIMIZATION_DEFAULT = 0,
    OPTIX_COMPILE_OPTIMIZATION_LEVEL_0 = 0x2340,
    OPTIX_COMPILE_OPTIMIZATION_LEVEL_1 = 0x2341,
    OPTIX_COMPILE_OPTIMIZATION_LEVEL_2 = 0x2342,
    OPTIX_COMPILE_OPTIMIZATION_LEVEL_3 = 0x2343
} OptixCompileOptimizationLevel;

typedef enum OptixCompileDebugLevel {
    OPTIX_COMPILE_DEBUG_LEVEL_DEFAULT  = 0,
    OPTIX_COMPILE_DEBUG_LEVEL_NONE     = 0x2350,
    OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL  = 0x2351,
    OPTIX_COMPILE_DEBUG_LEVEL_FULL     = 0x2352,
    OPTIX_COMPILE_DEBUG_LEVEL_MODERATE = 0x2353
} OptixCompileDebugLevel;

typedef enum OptixModuleCompileState {
    OPTIX_MODULE_COMPILE_STATE_NOT_STARTED       = 0x2360,
    OPTIX_MODULE_COMPILE_STATE_STARTED           = 0x2361,
    OPTIX_MODULE_COMPILE_STATE_IMPENDING_FAILURE = 0x2362,
    OPTIX_MODULE_COMPILE_STATE_FAILED            = 0x2363,
    OPTIX_MODULE_COMPILE_STATE_COMPLETED         = 0x2364
} OptixModuleCompileState;

typedef struct OptixModuleCompileBoundValueEntry {
    size_t      pipelineParamOffsetInBytes;
    size_t      sizeInBytes;
    const void *boundValuePtr;
    const char *annotation;
} OptixModuleCompileBoundValueEntry;

typedef struct OptixPayloadType {
    unsigned int        numPayloadValues;
    const unsigned int *payloadSemantics;
} OptixPayloadType;

typedef struct OptixModuleCompileOptions {
    int                                      maxRegisterCount;
    OptixCompileOptimizationLevel            optLevel;
    OptixCompileDebugLevel                   debugLevel;
    const OptixModuleCompileBoundValueEntry *boundValues;
    unsigned int                             numBoundValues;
    unsigned int                             numPayloadTypes;
    const OptixPayloadType                  *payloadTypes;
} OptixModuleCompileOptions;

typedef enum OptixTraversableGraphFlags {
    OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY                     = 0,
    OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS              = 1U << 0,
    OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING = 1U << 1
} OptixTraversableGraphFlags;

typedef enum OptixExceptionFlags {
    OPTIX_EXCEPTION_FLAG_NONE           = 0,
    OPTIX_EXCEPTION_FLAG_STACK_OVERFLOW = 1U << 0,
    OPTIX_EXCEPTION_FLAG_TRACE_DEPTH    = 1U << 1,
    OPTIX_EXCEPTION_FLAG_USER           = 1U << 2
} OptixExceptionFlags;

typedef enum OptixPrimitiveType {
    OPTIX_PRIMITIVE_TYPE_CUSTOM                       = 0x2500,
    OPTIX_PRIMITIVE_TYPE_ROUND_QUADRATIC_BSPLINE      = 0x2501,
    OPTIX_PRIMITIVE_TYPE_ROUND_CUBIC_BSPLINE          = 0x2502,
    OPTIX_PRIMITIVE_TYPE_ROUND_LINEAR                 = 0x2503,
    OPTIX_PRIMITIVE_TYPE_ROUND_CATMULLROM             = 0x2504,
    OPTIX_PRIMITIVE_TYPE_FLAT_QUADRATIC_BSPLINE       = 0x2505,
    OPTIX_PRIMITIVE_TYPE_SPHERE                       = 0x2506,
    OPTIX_PRIMITIVE_TYPE_ROUND_CUBIC_BEZIER           = 0x2507,
    OPTIX_PRIMITIVE_TYPE_TRIANGLE                     = 0x2531,
    OPTIX_PRIMITIVE_TYPE_DISPLACED_MICROMESH_TRIANGLE = 0x2532
} OptixPrimitiveType;

typedef enum OptixPrimitiveTypeFlags {
    OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM                       = 1 << 0,
    OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_QUADRATIC_BSPLINE      = 1 << 1,
    OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_CUBIC_BSPLINE          = 1 << 2,
    OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_LINEAR                 = 1 << 3,
    OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_CATMULLROM             = 1 << 4,
    OPTIX_PRIMITIVE_TYPE_FLAGS_FLAT_QUADRATIC_BSPLINE       = 1 << 5,
    OPTIX_PRIMITIVE_TYPE_FLAGS_SPHERE                       = 1 << 6,
    OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_CUBIC_BEZIER           = 1 << 7,
    OPTIX_PRIMITIVE_TYPE_FLAGS_DISPLACED_MICROMESH_TRIANGLE = 1 << 30,
    OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE                     = (int)(1U << 31)
} OptixPrimitiveTypeFlags;

typedef struct OptixPipelineCompileOptions {
    int          usesMotionBlur;
    unsigned int traversableGraphFlags;
    int          numPayloadValues;
    int          numAttributeValues;
    unsigned int exceptionFlags;
    const char  *pipelineLaunchParamsVariableName;
    unsigned int usesPrimitiveTypeFlags;
    int          allowOpacityMicromaps;
} OptixPipelineCompileOptions;

typedef struct OptixPipelineLinkOptions {
    unsigned int maxTraceDepth;
} OptixPipelineLinkOptions;

typedef struct OptixBuiltinISOptions {
    OptixPrimitiveType builtinISModuleType;
    int                usesMotionBlur;
    unsigned int       buildFlags;
    unsigned int       curveEndcapFlags;
} OptixBuiltinISOptions;

/* --- Program groups & stack sizes --- */
typedef enum OptixProgramGroupKind {
    OPTIX_PROGRAM_GROUP_KIND_RAYGEN    = 0x2421,
    OPTIX_PROGRAM_GROUP_KIND_MISS      = 0x2422,
    OPTIX_PROGRAM_GROUP_KIND_EXCEPTION = 0x2423,
    OPTIX_PROGRAM_GROUP_KIND_HITGROUP  = 0x2424,
    OPTIX_PROGRAM_GROUP_KIND_CALLABLES = 0x2425
} OptixProgramGroupKind;

typedef struct OptixProgramGroupSingleModule {
    OptixModule module;
    const char *entryFunctionName;
} OptixProgramGroupSingleModule;

typedef struct OptixProgramGroupHitgroup {
    OptixModule moduleCH;
    const char *entryFunctionNameCH;
    OptixModule moduleAH;
    const char *entryFunctionNameAH;
    OptixModule moduleIS;
    const char *entryFunctionNameIS;
} OptixProgramGroupHitgroup;

typedef struct OptixProgramGroupCallables {
    OptixModule moduleDC;
    const char *entryFunctionNameDC;
    OptixModule moduleCC;
    const char *entryFunctionNameCC;
} OptixProgramGroupCallables;

typedef struct OptixProgramGroupDesc {
    OptixProgramGroupKind kind;
    unsigned int          flags;
    union {
        OptixProgramGroupSingleModule raygen;
        OptixProgramGroupSingleModule miss;
        OptixProgramGroupSingleModule exception;
        OptixProgramGroupCallables    callables;
        OptixProgramGroupHitgroup     hitgroup;
    };
} OptixProgramGroupDesc;

typedef struct OptixProgramGroupOptions {
    const OptixPayloadType *payloadType;
} OptixProgramGroupOptions;

typedef struct OptixStackSizes {
    unsigned int cssRG;
    unsigned int cssMS;
    unsigned int cssCH;
    unsigned int cssAH;
    unsigned int cssIS;
    unsigned int cssCC;
    unsigned int dssDC;
} OptixStackSizes;

/* --- Acceleration structure build inputs, micromaps & options --- */
typedef enum OptixGeometryFlags {
    OPTIX_GEOMETRY_FLAG_NONE                          = 0,
    OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT                = 1U << 0,
    OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL    = 1U << 1,
    OPTIX_GEOMETRY_FLAG_DISABLE_TRIANGLE_FACE_CULLING = 1U << 2
} OptixGeometryFlags;

typedef enum OptixIndicesFormat {
    OPTIX_INDICES_FORMAT_NONE            = 0,
    OPTIX_INDICES_FORMAT_UNSIGNED_SHORT3 = 0x2102,
    OPTIX_INDICES_FORMAT_UNSIGNED_INT3   = 0x2103
} OptixIndicesFormat;

typedef enum OptixVertexFormat {
    OPTIX_VERTEX_FORMAT_NONE      = 0,
    OPTIX_VERTEX_FORMAT_FLOAT3    = 0x2121,
    OPTIX_VERTEX_FORMAT_FLOAT2    = 0x2122,
    OPTIX_VERTEX_FORMAT_HALF3     = 0x2123,
    OPTIX_VERTEX_FORMAT_HALF2     = 0x2124,
    OPTIX_VERTEX_FORMAT_SNORM16_3 = 0x2125,
    OPTIX_VERTEX_FORMAT_SNORM16_2 = 0x2126
} OptixVertexFormat;

typedef enum OptixTransformFormat {
    OPTIX_TRANSFORM_FORMAT_NONE           = 0,
    OPTIX_TRANSFORM_FORMAT_MATRIX_FLOAT12 = 0x21E1
} OptixTransformFormat;

typedef struct OptixOpacityMicromapUsageCount {
    unsigned int count;
    unsigned int subdivisionLevel;
    int          format;
} OptixOpacityMicromapUsageCount;

typedef struct OptixBuildInputOpacityMicromap {
    int                                   indexingMode;
    OptixCUdeviceptr                      opacityMicromapArray;
    OptixCUdeviceptr                      indexBuffer;
    unsigned int                          indexSizeInBytes;
    unsigned int                          indexStrideInBytes;
    unsigned int                          indexOffset;
    unsigned int                          numMicromapUsageCounts;
    const OptixOpacityMicromapUsageCount *micromapUsageCounts;
} OptixBuildInputOpacityMicromap;

typedef struct OptixDisplacementMicromapUsageCount {
    unsigned int count;
    unsigned int subdivisionLevel;
    int          format;
} OptixDisplacementMicromapUsageCount;

typedef struct OptixBuildInputDisplacementMicromap {
    int                                        indexingMode;
    OptixCUdeviceptr                           displacementMicromapArray;
    OptixCUdeviceptr                           displacementMicromapIndexBuffer;
    OptixCUdeviceptr                           vertexDirectionsBuffer;
    OptixCUdeviceptr                           vertexBiasAndScaleBuffer;
    OptixCUdeviceptr                           triangleFlagsBuffer;
    unsigned int                               displacementMicromapIndexOffset;
    unsigned int                               displacementMicromapIndexStrideInBytes;
    unsigned int                               displacementMicromapIndexSizeInBytes;
    int                                        vertexDirectionFormat;
    unsigned int                               vertexDirectionStrideInBytes;
    int                                        vertexBiasAndScaleFormat;
    unsigned int                               vertexBiasAndScaleStrideInBytes;
    unsigned int                               triangleFlagsStrideInBytes;
    unsigned int                               numDisplacementMicromapUsageCounts;
    const OptixDisplacementMicromapUsageCount *displacementMicromapUsageCounts;
} OptixBuildInputDisplacementMicromap;

typedef struct OptixBuildInputTriangleArray {
    const OptixCUdeviceptr             *vertexBuffers;
    unsigned int                        numVertices;
    OptixVertexFormat                   vertexFormat;
    unsigned int                        vertexStrideInBytes;
    OptixCUdeviceptr                    indexBuffer;
    unsigned int                        numIndexTriplets;
    OptixIndicesFormat                  indexFormat;
    unsigned int                        indexStrideInBytes;
    OptixCUdeviceptr                    preTransform;
    const unsigned int                 *flags;
    unsigned int                        numSbtRecords;
    OptixCUdeviceptr                    sbtIndexOffsetBuffer;
    unsigned int                        sbtIndexOffsetSizeInBytes;
    unsigned int                        sbtIndexOffsetStrideInBytes;
    unsigned int                        primitiveIndexOffset;
    OptixTransformFormat                transformFormat;
    OptixBuildInputOpacityMicromap      opacityMicromap;
    OptixBuildInputDisplacementMicromap displacementMicromap;
} OptixBuildInputTriangleArray;

typedef struct OptixBuildInputCurveArray {
    OptixPrimitiveType      curveType;
    unsigned int            numPrimitives;
    const OptixCUdeviceptr *vertexBuffers;
    unsigned int            numVertices;
    unsigned int            vertexStrideInBytes;
    const OptixCUdeviceptr *widthBuffers;
    unsigned int            widthStrideInBytes;
    const OptixCUdeviceptr *normalBuffers;
    unsigned int            normalStrideInBytes;
    OptixCUdeviceptr        indexBuffer;
    unsigned int            indexStrideInBytes;
    unsigned int            flag;
    unsigned int            primitiveIndexOffset;
    unsigned int            endcapFlags;
} OptixBuildInputCurveArray;

typedef struct OptixBuildInputSphereArray {
    const OptixCUdeviceptr *vertexBuffers;
    unsigned int            vertexStrideInBytes;
    unsigned int            numVertices;
    const OptixCUdeviceptr *radiusBuffers;
    unsigned int            radiusStrideInBytes;
    int                     singleRadius;
    const unsigned int     *flags;
    unsigned int            numSbtRecords;
    OptixCUdeviceptr        sbtIndexOffsetBuffer;
    unsigned int            sbtIndexOffsetSizeInBytes;
    unsigned int            sbtIndexOffsetStrideInBytes;
    unsigned int            primitiveIndexOffset;
} OptixBuildInputSphereArray;

typedef struct OptixBuildInputCustomPrimitiveArray {
    const OptixCUdeviceptr *aabbBuffers;
    unsigned int            numPrimitives;
    unsigned int            strideInBytes;
    const unsigned int     *flags;
    unsigned int            numSbtRecords;
    OptixCUdeviceptr        sbtIndexOffsetBuffer;
    unsigned int            sbtIndexOffsetSizeInBytes;
    unsigned int            sbtIndexOffsetStrideInBytes;
    unsigned int            primitiveIndexOffset;
} OptixBuildInputCustomPrimitiveArray;

typedef struct OptixBuildInputInstanceArray {
    OptixCUdeviceptr instances;
    unsigned int     numInstances;
    unsigned int     instanceStride;
} OptixBuildInputInstanceArray;

typedef enum OptixBuildInputType {
    OPTIX_BUILD_INPUT_TYPE_TRIANGLES         = 0x2141,
    OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES = 0x2142,
    OPTIX_BUILD_INPUT_TYPE_INSTANCES         = 0x2143,
    OPTIX_BUILD_INPUT_TYPE_INSTANCE_POINTERS = 0x2144,
    OPTIX_BUILD_INPUT_TYPE_CURVES            = 0x2145,
    OPTIX_BUILD_INPUT_TYPE_SPHERES           = 0x2146
} OptixBuildInputType;

typedef struct OptixBuildInput {
    OptixBuildInputType type;
    union {
        OptixBuildInputTriangleArray        triangleArray;
        OptixBuildInputCurveArray           curveArray;
        OptixBuildInputSphereArray          sphereArray;
        OptixBuildInputCustomPrimitiveArray customPrimitiveArray;
        OptixBuildInputInstanceArray        instanceArray;
        char                                pad[1024];
    };
} OptixBuildInput;

typedef struct OptixRelocateInputOpacityMicromap {
    OptixCUdeviceptr opacityMicromapArray;
} OptixRelocateInputOpacityMicromap;

typedef struct OptixRelocateInputTriangleArray {
    unsigned int                      numSbtRecords;
    OptixRelocateInputOpacityMicromap opacityMicromap;
} OptixRelocateInputTriangleArray;

typedef struct OptixRelocateInputInstanceArray {
    unsigned int     numInstances;
    OptixCUdeviceptr traversableHandles;
} OptixRelocateInputInstanceArray;

typedef struct OptixRelocateInput {
    OptixBuildInputType type;
    union {
        OptixRelocateInputInstanceArray instanceArray;
        OptixRelocateInputTriangleArray triangleArray;
    };
} OptixRelocateInput;

typedef enum OptixBuildFlags {
    OPTIX_BUILD_FLAG_NONE                            = 0,
    OPTIX_BUILD_FLAG_ALLOW_UPDATE                    = 1U << 0,
    OPTIX_BUILD_FLAG_ALLOW_COMPACTION                = 1U << 1,
    OPTIX_BUILD_FLAG_PREFER_FAST_TRACE               = 1U << 2,
    OPTIX_BUILD_FLAG_PREFER_FAST_BUILD               = 1U << 3,
    OPTIX_BUILD_FLAG_ALLOW_RANDOM_VERTEX_ACCESS      = 1U << 4,
    OPTIX_BUILD_FLAG_ALLOW_RANDOM_INSTANCE_ACCESS    = 1U << 5,
    OPTIX_BUILD_FLAG_ALLOW_OPACITY_MICROMAP_UPDATE   = 1U << 6,
    OPTIX_BUILD_FLAG_ALLOW_DISABLE_OPACITY_MICROMAPS = 1U << 7
} OptixBuildFlags;

typedef enum OptixBuildOperation {
    OPTIX_BUILD_OPERATION_BUILD  = 0x2161,
    OPTIX_BUILD_OPERATION_UPDATE = 0x2162
} OptixBuildOperation;

typedef struct OptixMotionOptions {
    unsigned short numKeys;
    unsigned short flags;
    float          timeBegin;
    float          timeEnd;
} OptixMotionOptions;

typedef struct OptixAccelBuildOptions {
    unsigned int       buildFlags;
    OptixBuildOperation operation;
    OptixMotionOptions motionOptions;
} OptixAccelBuildOptions;

typedef struct OptixAccelBufferSizes {
    size_t outputSizeInBytes;
    size_t tempSizeInBytes;
    size_t tempUpdateSizeInBytes;
} OptixAccelBufferSizes;

typedef enum OptixAccelPropertyType {
    OPTIX_PROPERTY_TYPE_COMPACTED_SIZE = 0x2181,
    OPTIX_PROPERTY_TYPE_AABBS          = 0x2182
} OptixAccelPropertyType;

typedef struct OptixAccelEmitDesc {
    OptixCUdeviceptr       result;
    OptixAccelPropertyType type;
} OptixAccelEmitDesc;

typedef struct OptixRelocationInfo {
    unsigned long long info[4];
} OptixRelocationInfo;

typedef enum OptixTraversableType {
    OPTIX_TRAVERSABLE_TYPE_STATIC_TRANSFORM        = 0x21C1,
    OPTIX_TRAVERSABLE_TYPE_MATRIX_MOTION_TRANSFORM = 0x21C2,
    OPTIX_TRAVERSABLE_TYPE_SRT_MOTION_TRANSFORM    = 0x21C3
} OptixTraversableType;

typedef struct OptixOpacityMicromapHistogramEntry {
    unsigned int count;
    unsigned int subdivisionLevel;
    int          format;
} OptixOpacityMicromapHistogramEntry;

typedef struct OptixOpacityMicromapArrayBuildInput {
    unsigned int                             flags;
    OptixCUdeviceptr                         inputBuffer;
    OptixCUdeviceptr                         perMicromapDescBuffer;
    unsigned int                             perMicromapDescStrideInBytes;
    unsigned int                             numMicromapHistogramEntries;
    const OptixOpacityMicromapHistogramEntry *micromapHistogramEntries;
} OptixOpacityMicromapArrayBuildInput;

typedef struct OptixDisplacementMicromapHistogramEntry {
    unsigned int count;
    unsigned int subdivisionLevel;
    int          format;
} OptixDisplacementMicromapHistogramEntry;

typedef struct OptixDisplacementMicromapArrayBuildInput {
    int                                           flags;
    OptixCUdeviceptr                              displacementValuesBuffer;
    OptixCUdeviceptr                              perDisplacementMicromapDescBuffer;
    unsigned int                                  perDisplacementMicromapDescStrideInBytes;
    unsigned int                                  numDisplacementMicromapHistogramEntries;
    const OptixDisplacementMicromapHistogramEntry *displacementMicromapHistogramEntries;
} OptixDisplacementMicromapArrayBuildInput;

typedef struct OptixMicromapBufferSizes {
    size_t outputSizeInBytes;
    size_t tempSizeInBytes;
} OptixMicromapBufferSizes;

typedef struct OptixMicromapBuffers {
    OptixCUdeviceptr output;
    size_t           outputSizeInBytes;
    OptixCUdeviceptr temp;
    size_t           tempSizeInBytes;
} OptixMicromapBuffers;

/* --- Shader Binding Table --- */
typedef struct OptixShaderBindingTable {
    OptixCUdeviceptr raygenRecord;
    OptixCUdeviceptr exceptionRecord;
    OptixCUdeviceptr missRecordBase;
    unsigned int     missRecordStrideInBytes;
    unsigned int     missRecordCount;
    OptixCUdeviceptr hitgroupRecordBase;
    unsigned int     hitgroupRecordStrideInBytes;
    unsigned int     hitgroupRecordCount;
    OptixCUdeviceptr callablesRecordBase;
    unsigned int     callablesRecordStrideInBytes;
    unsigned int     callablesRecordCount;
} OptixShaderBindingTable;

/* --- AI Denoiser --- */
typedef enum OptixPixelFormat {
    OPTIX_PIXEL_FORMAT_HALF3                = 0x2201,
    OPTIX_PIXEL_FORMAT_HALF4                = 0x2202,
    OPTIX_PIXEL_FORMAT_FLOAT3               = 0x2203,
    OPTIX_PIXEL_FORMAT_FLOAT4               = 0x2204,
    OPTIX_PIXEL_FORMAT_UCHAR3               = 0x2205,
    OPTIX_PIXEL_FORMAT_UCHAR4               = 0x2206,
    OPTIX_PIXEL_FORMAT_HALF2                = 0x2207,
    OPTIX_PIXEL_FORMAT_FLOAT2               = 0x2208,
    OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER = 0x2209,
    OPTIX_PIXEL_FORMAT_HALF1                = 0x220A,
    OPTIX_PIXEL_FORMAT_FLOAT1               = 0x220B
} OptixPixelFormat;

typedef struct OptixImage2D {
    OptixCUdeviceptr data;
    unsigned int     width;
    unsigned int     height;
    unsigned int     rowStrideInBytes;
    unsigned int     pixelStrideInBytes;
    OptixPixelFormat format;
} OptixImage2D;

typedef enum OptixDenoiserModelKind {
    OPTIX_DENOISER_MODEL_KIND_LDR                = 0x2322,
    OPTIX_DENOISER_MODEL_KIND_HDR                = 0x2323,
    OPTIX_DENOISER_MODEL_KIND_AOV                = 0x2324,
    OPTIX_DENOISER_MODEL_KIND_TEMPORAL           = 0x2325,
    OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV       = 0x2326,
    OPTIX_DENOISER_MODEL_KIND_UPSCALE2X          = 0x2327,
    OPTIX_DENOISER_MODEL_KIND_TEMPORAL_UPSCALE2X = 0x2328
} OptixDenoiserModelKind;

typedef enum OptixDenoiserAlphaMode {
    OPTIX_DENOISER_ALPHA_MODE_COPY    = 0,
    OPTIX_DENOISER_ALPHA_MODE_DENOISE = 1
} OptixDenoiserAlphaMode;

typedef struct OptixDenoiserOptions {
    unsigned int           guideAlbedo;
    unsigned int           guideNormal;
    OptixDenoiserAlphaMode denoiseAlpha;
} OptixDenoiserOptions;

typedef struct OptixDenoiserGuideLayer {
    OptixImage2D albedo;
    OptixImage2D normal;
    OptixImage2D flow;
    OptixImage2D previousOutputInternalGuideLayer;
    OptixImage2D outputInternalGuideLayer;
    OptixImage2D flowTrustworthiness;
} OptixDenoiserGuideLayer;

typedef enum OptixDenoiserAOVType {
    OPTIX_DENOISER_AOV_TYPE_NONE       = 0,
    OPTIX_DENOISER_AOV_TYPE_BEAUTY     = 0x7000,
    OPTIX_DENOISER_AOV_TYPE_SPECULAR   = 0x7001,
    OPTIX_DENOISER_AOV_TYPE_REFLECTION = 0x7002,
    OPTIX_DENOISER_AOV_TYPE_REFRACTION = 0x7003,
    OPTIX_DENOISER_AOV_TYPE_DIFFUSE    = 0x7004
} OptixDenoiserAOVType;

typedef struct OptixDenoiserLayer {
    OptixImage2D         input;
    OptixImage2D         previousOutput;
    OptixImage2D         output;
    OptixDenoiserAOVType type;
} OptixDenoiserLayer;

typedef struct OptixDenoiserParams {
    OptixCUdeviceptr hdrIntensity;
    float            blendFactor;
    OptixCUdeviceptr hdrAverageColor;
    unsigned int     temporalModeUsePreviousLayers;
} OptixDenoiserParams;

typedef struct OptixDenoiserSizes {
    size_t       stateSizeInBytes;
    size_t       withOverlapScratchSizeInBytes;
    size_t       withoutOverlapScratchSizeInBytes;
    unsigned int overlapWindowSizeInPixels;
    size_t       computeAverageColorSizeInBytes;
    size_t       computeIntensitySizeInBytes;
    size_t       internalGuideLayerPixelSizeInBytes;
} OptixDenoiserSizes;

/* --- 48-Slot OptiX ABI 87 Function Table --- */
typedef struct OptixFunctionTable {
    /* 0..1: Error handling */
    const char *(*optixGetErrorName)(OptixResult result);
    const char *(*optixGetErrorString)(OptixResult result);

    /* 2..11: Device context */
    OptixResult (*optixDeviceContextCreate)(OptixCUcontext fromContext,
                                            const OptixDeviceContextOptions *options,
                                            OptixDeviceContext *context);
    OptixResult (*optixDeviceContextDestroy)(OptixDeviceContext context);
    OptixResult (*optixDeviceContextGetProperty)(OptixDeviceContext context,
                                                 OptixDeviceProperty property,
                                                 void *value,
                                                 size_t sizeInBytes);
    OptixResult (*optixDeviceContextSetLogCallback)(OptixDeviceContext context,
                                                    OptixLogCallback callbackFunction,
                                                    void *callbackData,
                                                    unsigned int callbackLevel);
    OptixResult (*optixDeviceContextSetCacheEnabled)(OptixDeviceContext context, int enabled);
    OptixResult (*optixDeviceContextSetCacheLocation)(OptixDeviceContext context, const char *location);
    OptixResult (*optixDeviceContextSetCacheDatabaseSizes)(OptixDeviceContext context,
                                                           size_t lowWaterMark,
                                                           size_t highWaterMark);
    OptixResult (*optixDeviceContextGetCacheEnabled)(OptixDeviceContext context, int *enabled);
    OptixResult (*optixDeviceContextGetCacheLocation)(OptixDeviceContext context,
                                                      char *location,
                                                      size_t locationSize);
    OptixResult (*optixDeviceContextGetCacheDatabaseSizes)(OptixDeviceContext context,
                                                           size_t *lowWaterMark,
                                                           size_t *highWaterMark);

    /* 12..17: Modules & tasks */
    OptixResult (*optixModuleCreate)(OptixDeviceContext context,
                                     const OptixModuleCompileOptions *moduleCompileOptions,
                                     const OptixPipelineCompileOptions *pipelineCompileOptions,
                                     const char *input,
                                     size_t inputSize,
                                     char *logString,
                                     size_t *logStringSize,
                                     OptixModule *module);
    OptixResult (*optixModuleCreateWithTasks)(OptixDeviceContext context,
                                              const OptixModuleCompileOptions *moduleCompileOptions,
                                              const OptixPipelineCompileOptions *pipelineCompileOptions,
                                              const char *input,
                                              size_t inputSize,
                                              char *logString,
                                              size_t *logStringSize,
                                              OptixModule *module,
                                              OptixTask *firstTask);
    OptixResult (*optixModuleGetCompilationState)(OptixModule module, OptixModuleCompileState *state);
    OptixResult (*optixModuleDestroy)(OptixModule module);
    OptixResult (*optixBuiltinISModuleGet)(OptixDeviceContext context,
                                           const OptixModuleCompileOptions *moduleCompileOptions,
                                           const OptixPipelineCompileOptions *pipelineCompileOptions,
                                           const OptixBuiltinISOptions *builtinISOptions,
                                           OptixModule *builtinModule);
    OptixResult (*optixTaskExecute)(OptixTask task,
                                    OptixTask *additionalTasks,
                                    unsigned int maxNumAdditionalTasks,
                                    unsigned int *numAdditionalTasksCreated);

    /* 18..20: Program groups */
    OptixResult (*optixProgramGroupCreate)(OptixDeviceContext context,
                                           const OptixProgramGroupDesc *programDescriptions,
                                           unsigned int numProgramGroups,
                                           const OptixProgramGroupOptions *options,
                                           char *logString,
                                           size_t *logStringSize,
                                           OptixProgramGroup *programGroups);
    OptixResult (*optixProgramGroupDestroy)(OptixProgramGroup programGroup);
    OptixResult (*optixProgramGroupGetStackSize)(OptixProgramGroup programGroup,
                                                 OptixStackSizes *stackSizes,
                                                 OptixPipeline pipeline);

    /* 21..23: Pipeline */
    OptixResult (*optixPipelineCreate)(OptixDeviceContext context,
                                       const OptixPipelineCompileOptions *pipelineCompileOptions,
                                       const OptixPipelineLinkOptions *pipelineLinkOptions,
                                       const OptixProgramGroup *programGroups,
                                       unsigned int numProgramGroups,
                                       char *logString,
                                       size_t *logStringSize,
                                       OptixPipeline *pipeline);
    OptixResult (*optixPipelineDestroy)(OptixPipeline pipeline);
    OptixResult (*optixPipelineSetStackSize)(OptixPipeline pipeline,
                                             unsigned int directCallableStackSizeFromTraversal,
                                             unsigned int directCallableStackSizeFromState,
                                             unsigned int continuationStackSize,
                                             unsigned int maxTraversableGraphDepth);

    /* 24..37: Acceleration structures & micromaps */
    OptixResult (*optixAccelComputeMemoryUsage)(OptixDeviceContext context,
                                                const OptixAccelBuildOptions *accelOptions,
                                                const OptixBuildInput *buildInputs,
                                                unsigned int numBuildInputs,
                                                OptixAccelBufferSizes *bufferSizes);
    OptixResult (*optixAccelBuild)(OptixDeviceContext context,
                                   OptixCUstream stream,
                                   const OptixAccelBuildOptions *accelOptions,
                                   const OptixBuildInput *buildInputs,
                                   unsigned int numBuildInputs,
                                   OptixCUdeviceptr tempBuffer,
                                   size_t tempBufferSizeInBytes,
                                   OptixCUdeviceptr outputBuffer,
                                   size_t outputBufferSizeInBytes,
                                   OptixTraversableHandle *outputHandle,
                                   const OptixAccelEmitDesc *emittedProperties,
                                   unsigned int numEmittedProperties);
    OptixResult (*optixAccelGetRelocationInfo)(OptixDeviceContext context,
                                               OptixTraversableHandle handle,
                                               OptixRelocationInfo *info);
    OptixResult (*optixCheckRelocationCompatibility)(OptixDeviceContext context,
                                                     const OptixRelocationInfo *info,
                                                     int *compatible);
    OptixResult (*optixAccelRelocate)(OptixDeviceContext context,
                                      OptixCUstream stream,
                                      const OptixRelocationInfo *info,
                                      const OptixRelocateInput *relocateInputs,
                                      size_t numRelocateInputs,
                                      OptixCUdeviceptr targetAccel,
                                      size_t targetAccelSizeInBytes,
                                      OptixTraversableHandle *targetHandle);
    OptixResult (*optixAccelCompact)(OptixDeviceContext context,
                                     OptixCUstream stream,
                                     OptixTraversableHandle inputHandle,
                                     OptixCUdeviceptr outputBuffer,
                                     size_t outputBufferSizeInBytes,
                                     OptixTraversableHandle *outputHandle);
    OptixResult (*optixAccelEmitProperty)(OptixDeviceContext context,
                                          OptixCUstream stream,
                                          OptixTraversableHandle handle,
                                          const OptixAccelEmitDesc *emittedProperty);
    OptixResult (*optixConvertPointerToTraversableHandle)(OptixDeviceContext onDevice,
                                                          OptixCUdeviceptr pointer,
                                                          OptixTraversableType traversableType,
                                                          OptixTraversableHandle *traversableHandle);
    OptixResult (*optixOpacityMicromapArrayComputeMemoryUsage)(
        OptixDeviceContext context,
        const OptixOpacityMicromapArrayBuildInput *buildInput,
        OptixMicromapBufferSizes *bufferSizes);
    OptixResult (*optixOpacityMicromapArrayBuild)(
        OptixDeviceContext context,
        OptixCUstream stream,
        const OptixOpacityMicromapArrayBuildInput *buildInput,
        const OptixMicromapBuffers *buffers);
    OptixResult (*optixOpacityMicromapArrayGetRelocationInfo)(
        OptixDeviceContext context,
        OptixCUdeviceptr opacityMicromapArray,
        OptixRelocationInfo *info);
    OptixResult (*optixOpacityMicromapArrayRelocate)(
        OptixDeviceContext context,
        OptixCUstream stream,
        const OptixRelocationInfo *info,
        OptixCUdeviceptr targetOpacityMicromapArray,
        size_t targetOpacityMicromapArraySizeInBytes);
    OptixResult (*optixDisplacementMicromapArrayComputeMemoryUsage)(
        OptixDeviceContext context,
        const OptixDisplacementMicromapArrayBuildInput *buildInput,
        OptixMicromapBufferSizes *bufferSizes);
    OptixResult (*optixDisplacementMicromapArrayBuild)(
        OptixDeviceContext context,
        OptixCUstream stream,
        const OptixDisplacementMicromapArrayBuildInput *buildInput,
        const OptixMicromapBuffers *buffers);

    /* 38..39: SBT & Launch */
    OptixResult (*optixSbtRecordPackHeader)(OptixProgramGroup programGroup,
                                            void *sbtRecordHeaderHostPointer);
    OptixResult (*optixLaunch)(OptixPipeline pipeline,
                               OptixCUstream stream,
                               OptixCUdeviceptr pipelineParams,
                               size_t pipelineParamsSize,
                               const OptixShaderBindingTable *sbt,
                               unsigned int width,
                               unsigned int height,
                               unsigned int depth);

    /* 40..47: AI Denoiser */
    OptixResult (*optixDenoiserCreate)(OptixDeviceContext context,
                                       OptixDenoiserModelKind modelKind,
                                       const OptixDenoiserOptions *options,
                                       OptixDenoiser *returnHandle);
    OptixResult (*optixDenoiserDestroy)(OptixDenoiser handle);
    OptixResult (*optixDenoiserComputeMemoryResources)(const OptixDenoiser handle,
                                                       unsigned int maximumInputWidth,
                                                       unsigned int maximumInputHeight,
                                                       OptixDenoiserSizes *returnSizes);
    OptixResult (*optixDenoiserSetup)(OptixDenoiser denoiser,
                                      OptixCUstream stream,
                                      unsigned int inputWidth,
                                      unsigned int inputHeight,
                                      OptixCUdeviceptr state,
                                      size_t stateSizeInBytes,
                                      OptixCUdeviceptr scratch,
                                      size_t scratchSizeInBytes);
    OptixResult (*optixDenoiserInvoke)(OptixDenoiser denoiser,
                                       OptixCUstream stream,
                                       const OptixDenoiserParams *params,
                                       OptixCUdeviceptr denoiserState,
                                       size_t denoiserStateSizeInBytes,
                                       const OptixDenoiserGuideLayer *guideLayer,
                                       const OptixDenoiserLayer *layers,
                                       unsigned int numLayers,
                                       unsigned int inputOffsetX,
                                       unsigned int inputOffsetY,
                                       OptixCUdeviceptr scratch,
                                       size_t scratchSizeInBytes);
    OptixResult (*optixDenoiserComputeIntensity)(OptixDenoiser handle,
                                                 OptixCUstream stream,
                                                 const OptixImage2D *inputImage,
                                                 OptixCUdeviceptr outputIntensity,
                                                 OptixCUdeviceptr scratch,
                                                 size_t scratchSizeInBytes);
    OptixResult (*optixDenoiserComputeAverageColor)(OptixDenoiser handle,
                                                    OptixCUstream stream,
                                                    const OptixImage2D *inputImage,
                                                    OptixCUdeviceptr outputAverageColor,
                                                    OptixCUdeviceptr scratch,
                                                    size_t scratchSizeInBytes);
    OptixResult (*optixDenoiserCreateWithUserModel)(OptixDeviceContext context,
                                                    const void *data,
                                                    size_t dataSizeInBytes,
                                                    OptixDenoiser *returnHandle);
} OptixFunctionTable;

/* --- Compile-time ABI 87 Layout Verification --- */
_Static_assert(sizeof(OptixFunctionTable) == 384, "OptixFunctionTable ABI 87 size");
_Static_assert(sizeof(OptixDeviceContextOptions) == 24, "OptixDeviceContextOptions ABI 87 size");
_Static_assert(sizeof(OptixModuleCompileBoundValueEntry) == 32, "OptixModuleCompileBoundValueEntry ABI 87 size");
_Static_assert(sizeof(OptixPayloadType) == 16, "OptixPayloadType ABI 87 size");
_Static_assert(sizeof(OptixModuleCompileOptions) == 40, "OptixModuleCompileOptions ABI 87 size");
_Static_assert(sizeof(OptixPipelineCompileOptions) == 40, "OptixPipelineCompileOptions ABI 87 size");
_Static_assert(sizeof(OptixPipelineLinkOptions) == 4, "OptixPipelineLinkOptions ABI 87 size");
_Static_assert(sizeof(OptixBuiltinISOptions) == 16, "OptixBuiltinISOptions ABI 87 size");
_Static_assert(sizeof(OptixProgramGroupSingleModule) == 16, "OptixProgramGroupSingleModule ABI 87 size");
_Static_assert(sizeof(OptixProgramGroupHitgroup) == 48, "OptixProgramGroupHitgroup ABI 87 size");
_Static_assert(sizeof(OptixProgramGroupCallables) == 32, "OptixProgramGroupCallables ABI 87 size");
_Static_assert(sizeof(OptixProgramGroupDesc) == 56, "OptixProgramGroupDesc ABI 87 size");
_Static_assert(sizeof(OptixProgramGroupOptions) == 8, "OptixProgramGroupOptions ABI 87 size");
_Static_assert(sizeof(OptixStackSizes) == 28, "OptixStackSizes ABI 87 size");
_Static_assert(sizeof(OptixMotionOptions) == 12, "OptixMotionOptions ABI 87 size");
_Static_assert(sizeof(OptixAccelBuildOptions) == 20, "OptixAccelBuildOptions ABI 87 size");
_Static_assert(sizeof(OptixAccelBufferSizes) == 24, "OptixAccelBufferSizes ABI 87 size");
_Static_assert(sizeof(OptixAccelEmitDesc) == 16, "OptixAccelEmitDesc ABI 87 size");
_Static_assert(sizeof(OptixRelocationInfo) == 32, "OptixRelocationInfo ABI 87 size");
_Static_assert(sizeof(OptixBuildInputTriangleArray) == 240, "OptixBuildInputTriangleArray ABI 87 size");
_Static_assert(sizeof(OptixBuildInputCurveArray) == 80, "OptixBuildInputCurveArray ABI 87 size");
_Static_assert(sizeof(OptixBuildInputSphereArray) == 72, "OptixBuildInputSphereArray ABI 87 size");
_Static_assert(sizeof(OptixBuildInputCustomPrimitiveArray) == 56, "OptixBuildInputCustomPrimitiveArray ABI 87 size");
_Static_assert(sizeof(OptixBuildInputInstanceArray) == 16, "OptixBuildInputInstanceArray ABI 87 size");
_Static_assert(sizeof(OptixBuildInput) == 1032, "OptixBuildInput ABI 87 size");
_Static_assert(sizeof(OptixShaderBindingTable) == 64, "OptixShaderBindingTable ABI 87 size");
_Static_assert(sizeof(OptixImage2D) == 32, "OptixImage2D ABI 87 size");
_Static_assert(sizeof(OptixDenoiserOptions) == 12, "OptixDenoiserOptions ABI 87 size");
_Static_assert(sizeof(OptixDenoiserParams) == 32, "OptixDenoiserParams ABI 87 size");
_Static_assert(sizeof(OptixDenoiserGuideLayer) == 192, "OptixDenoiserGuideLayer ABI 87 size");
_Static_assert(sizeof(OptixDenoiserLayer) == 104, "OptixDenoiserLayer ABI 87 size");
_Static_assert(sizeof(OptixDenoiserSizes) == 56, "OptixDenoiserSizes ABI 87 size");

/* ============================================================================
 * Host <-> nv-vm Guest OptiX RPC Wire Protocol (NV_CUDA_OP_OPTIX_CALL = 214)
 * ============================================================================ */
enum nv_optix_op {
    NV_OPTIX_OP_CTX_CREATE                = 2,
    NV_OPTIX_OP_CTX_DESTROY               = 3,
    NV_OPTIX_OP_CTX_GET_PROPERTY          = 4,
    NV_OPTIX_OP_CTX_SET_LOG_CALLBACK      = 5,
    NV_OPTIX_OP_CTX_SET_CACHE_ENABLED     = 6,
    NV_OPTIX_OP_CTX_SET_CACHE_LOCATION    = 7,
    NV_OPTIX_OP_CTX_SET_CACHE_DB_SIZES    = 8,
    NV_OPTIX_OP_CTX_GET_CACHE_ENABLED     = 9,
    NV_OPTIX_OP_CTX_GET_CACHE_LOCATION    = 10,
    NV_OPTIX_OP_CTX_GET_CACHE_DB_SIZES    = 11,

    NV_OPTIX_OP_MODULE_CREATE             = 12,
    NV_OPTIX_OP_MODULE_CREATE_WITH_TASKS  = 13,
    NV_OPTIX_OP_MODULE_GET_COMP_STATE     = 14,
    NV_OPTIX_OP_MODULE_DESTROY            = 15,
    NV_OPTIX_OP_BUILTIN_IS_MODULE_GET     = 16,
    NV_OPTIX_OP_TASK_EXECUTE              = 17,

    NV_OPTIX_OP_PG_CREATE                 = 18,
    NV_OPTIX_OP_PG_DESTROY                = 19,
    NV_OPTIX_OP_PG_GET_STACK_SIZE         = 20,

    NV_OPTIX_OP_PIPELINE_CREATE           = 21,
    NV_OPTIX_OP_PIPELINE_DESTROY          = 22,
    NV_OPTIX_OP_PIPELINE_SET_STACK_SIZE   = 23,

    NV_OPTIX_OP_ACCEL_COMPUTE_MEM         = 24,
    NV_OPTIX_OP_ACCEL_BUILD               = 25,
    NV_OPTIX_OP_ACCEL_GET_RELOC_INFO      = 26,
    NV_OPTIX_OP_CHECK_RELOC_COMPAT        = 27,
    NV_OPTIX_OP_ACCEL_RELOCATE            = 28,
    NV_OPTIX_OP_ACCEL_COMPACT             = 29,
    NV_OPTIX_OP_ACCEL_EMIT_PROPERTY       = 30,
    NV_OPTIX_OP_CONVERT_PTR_TO_TRAV       = 31,

    NV_OPTIX_OP_OMM_COMPUTE_MEM           = 32,
    NV_OPTIX_OP_OMM_BUILD                 = 33,
    NV_OPTIX_OP_OMM_GET_RELOC_INFO        = 34,
    NV_OPTIX_OP_OMM_RELOCATE              = 35,
    NV_OPTIX_OP_DMM_COMPUTE_MEM           = 36,
    NV_OPTIX_OP_DMM_BUILD                 = 37,

    NV_OPTIX_OP_SBT_PACK_HEADER           = 38,
    NV_OPTIX_OP_LAUNCH                    = 39,

    NV_OPTIX_OP_DENOISER_CREATE           = 40,
    NV_OPTIX_OP_DENOISER_DESTROY          = 41,
    NV_OPTIX_OP_DENOISER_COMPUTE_MEM      = 42,
    NV_OPTIX_OP_DENOISER_SETUP            = 43,
    NV_OPTIX_OP_DENOISER_INVOKE           = 44,
    NV_OPTIX_OP_DENOISER_COMPUTE_INTENS   = 45,
    NV_OPTIX_OP_DENOISER_COMPUTE_AVG_COL  = 46,
    NV_OPTIX_OP_DENOISER_CREATE_USER_MDL  = 47
};

#define NV_OPTIX_MAX_CB_LOGS          8U
#define NV_OPTIX_MAX_LOG_STRING       32768U
#define NV_OPTIX_MAX_ADDITIONAL_TASKS 64U

struct nv_optix_cb_log {
    uint32_t level;
    char     tag[32];
    char     msg[476];
};

struct nv_optix_req_hdr {
    struct nv_cuda_req_hdr cu;      /* cu.fn = NV_CUDA_OP_OPTIX_CALL */
    uint32_t               op;      /* enum nv_optix_op */
    uint32_t               op_flags;/* op-specific flags */
};

struct nv_optix_resp_hdr {
    struct nv_cuda_resp_hdr cu;       /* cu.cu_result = 0 */
    int32_t                 res;      /* OptixResult */
    uint32_t                num_logs; /* trailing struct nv_optix_cb_log records at end of packet */
    uint64_t                log_ctx;  /* guest OptixDeviceContext handle for host callback dispatch */
};

/* Generic 6x u64 request & 4x u64 response */
struct nv_optix_u64_req {
    struct nv_optix_req_hdr hdr;
    uint64_t                a0, a1, a2, a3, a4, a5;
};

struct nv_optix_u64_resp {
    struct nv_optix_resp_hdr hdr;
    uint64_t                 r0, r1, r2, r3;
};

/* Generic variable-bytes response (GetProperty, GetCacheLocation, RelocInfo, Sizes, SBT hdr) */
struct nv_optix_bytes_resp {
    struct nv_optix_resp_hdr hdr;
    uint64_t                 val0;
    uint32_t                 byte_len;
    uint32_t                 _pad;
    /* Followed by byte_len payload bytes, then num_logs * sizeof(struct nv_optix_cb_log) */
};

/* String argument request (SetCacheLocation) */
struct nv_optix_str_req {
    struct nv_optix_req_hdr hdr;
    uint64_t                ctx;
    char                    str[1024];
};

/* Serialized compile options wire blocks (shared by ModuleCreate, WithTasks, BuiltinIS, PipelineCreate) */
struct nv_optix_bound_val_wire {
    uint64_t param_offset;
    uint64_t size_bytes;
    uint32_t val_off;       /* offset inside options tail blob */
    uint32_t annot_len;     /* 0 if NULL, else strlen+1 inside options tail blob */
    uint32_t annot_off;
    uint32_t _pad;
};

struct nv_optix_payload_type_wire {
    uint32_t num_values;
    uint32_t sem_off;       /* byte offset of uint32_t[num_values] inside options tail blob */
};

struct nv_optix_mod_opts_wire {
    uint32_t present;
    int32_t  max_register_count;
    int32_t  opt_level;
    int32_t  debug_level;
    uint32_t num_bound_values;
    uint32_t num_payload_types;
};

struct nv_optix_pipe_opts_wire {
    uint32_t present;
    int32_t  uses_motion_blur;
    uint32_t traversable_graph_flags;
    int32_t  num_payload_values;
    int32_t  num_attribute_values;
    uint32_t exception_flags;
    uint32_t uses_primitive_type_flags;
    int32_t  allow_opacity_micromaps;
    uint32_t launch_param_name_len; /* 0 if NULL, else strlen+1 */
    uint32_t launch_param_name_off; /* offset inside options tail blob */
};

/* ModuleCreate / ModuleCreateWithTasks / BuiltinISModuleGet request */
#define NV_OPTIX_MOD_FLAG_STAGED_INPUT (1U << 0)
#define NV_OPTIX_MOD_FLAG_WANT_LOG     (1U << 1)

struct nv_optix_module_create_req {
    struct nv_optix_req_hdr        hdr;
    uint64_t                       ctx;
    struct nv_optix_mod_opts_wire  mod_opts;
    struct nv_optix_pipe_opts_wire pipe_opts;
    OptixBuiltinISOptions          builtin_opts;
    uint64_t                       input_size;
    uint64_t                       input_blob_id; /* valid if NV_OPTIX_MOD_FLAG_STAGED_INPUT */
    uint32_t                       opts_blob_len; /* boundValues + payloadTypes + launchParamName */
    uint32_t                       log_cap;
    /* Followed by:
     *   - uint8_t opts_blob[opts_blob_len]
     *   - if !(op_flags & NV_OPTIX_MOD_FLAG_STAGED_INPUT) && op != BUILTIN_IS:
     *     uint8_t input[input_size] */
};

struct nv_optix_module_create_resp {
    struct nv_optix_resp_hdr hdr;
    uint64_t                 module_handle;
    uint64_t                 first_task_handle;
    uint64_t                 log_total_size; /* *logStringSize written by OptiX */
    uint32_t                 log_copy_len;   /* inline log bytes following this struct */
    uint32_t                 _pad;
    /* Followed by log_copy_len bytes, then num_logs * sizeof(struct nv_optix_cb_log) */
};

/* optixTaskExecute */
struct nv_optix_task_exec_resp {
    struct nv_optix_resp_hdr hdr;
    uint32_t                 num_created;
    uint32_t                 _pad;
    uint64_t                 additional_tasks[NV_OPTIX_MAX_ADDITIONAL_TASKS];
    /* Followed by num_logs * sizeof(struct nv_optix_cb_log) */
};

/* optixProgramGroupCreate */
#define NV_OPTIX_PG_FLAG_STAGED_DESC (1U << 0)
#define NV_OPTIX_PG_FLAG_WANT_LOG    (1U << 1)
#define NV_OPTIX_PG_FLAG_HAS_PAYLOAD (1U << 2)

struct nv_optix_pg_desc_wire {
    int32_t  kind;
    uint32_t flags;
    uint64_t mod0;
    uint64_t mod1;
    uint64_t mod2;
    uint32_t name0_off, name0_len; /* 0 len => NULL */
    uint32_t name1_off, name1_len;
    uint32_t name2_off, name2_len;
};

struct nv_optix_pg_create_req {
    struct nv_optix_req_hdr hdr;
    uint64_t                ctx;
    uint32_t                num_pgs;
    uint32_t                payload_num_values; /* valid if NV_OPTIX_PG_FLAG_HAS_PAYLOAD */
    uint32_t                str_table_len;
    uint32_t                log_cap;
    uint64_t                staged_blob_id;     /* valid if NV_OPTIX_PG_FLAG_STAGED_DESC */
    uint64_t                payload_total_len;  /* descs + payload_sem + str_table */
    /* Payload buffer layout (inline or inside staged_blob_id):
     *   - struct nv_optix_pg_desc_wire descs[num_pgs]
     *   - uint32_t payload_semantics[payload_num_values] (if HAS_PAYLOAD)
     *   - char str_table[str_table_len] */
};

struct nv_optix_pg_out_item {
    uint64_t handle;
    uint8_t  sbt_header[32];
    uint32_t sbt_valid;
    uint32_t _pad;
};

struct nv_optix_pg_create_resp {
    struct nv_optix_resp_hdr hdr;
    uint32_t                 num_pgs;
    uint32_t                 log_copy_len;
    uint64_t                 log_total_size;
    /* Followed by:
     *   - struct nv_optix_pg_out_item items[num_pgs]
     *   - char log_bytes[log_copy_len]
     *   - struct nv_optix_cb_log cb_logs[num_logs] */
};

/* optixPipelineCreate */
#define NV_OPTIX_PIPE_FLAG_STAGED_PGS (1U << 0)
#define NV_OPTIX_PIPE_FLAG_WANT_LOG   (1U << 1)

struct nv_optix_pipeline_create_req {
    struct nv_optix_req_hdr        hdr;
    uint64_t                       ctx;
    struct nv_optix_pipe_opts_wire pipe_opts;
    uint32_t                       max_trace_depth;
    uint32_t                       num_pgs;
    uint32_t                       opts_blob_len;
    uint32_t                       log_cap;
    uint64_t                       staged_blob_id;
    uint64_t                       payload_total_len;
    /* Payload buffer layout (inline or inside staged_blob_id):
     *   - uint8_t opts_blob[opts_blob_len]
     *   - uint64_t pg_handles[num_pgs] */
};

struct nv_optix_pipeline_create_resp {
    struct nv_optix_resp_hdr hdr;
    uint64_t                 pipeline_handle;
    uint64_t                 log_total_size;
    uint32_t                 log_copy_len;
    uint32_t                 _pad;
    /* Followed by log_copy_len bytes, then num_logs * sizeof(struct nv_optix_cb_log) */
};

/* optixAccelComputeMemoryUsage & optixAccelBuild */
#define NV_OPTIX_ACCEL_FLAG_STAGED (1U << 0)

#define NV_OPTIX_BI_HAS_VTX_BUFS   (1U << 0)
#define NV_OPTIX_BI_HAS_FLAGS      (1U << 1)
#define NV_OPTIX_BI_HAS_OMM_COUNTS (1U << 2)
#define NV_OPTIX_BI_HAS_DMM_COUNTS (1U << 3)
#define NV_OPTIX_BI_HAS_WIDTH_BUFS (1U << 4)
#define NV_OPTIX_BI_HAS_NORM_BUFS  (1U << 5)
#define NV_OPTIX_BI_HAS_RAD_BUFS   (1U << 6)
#define NV_OPTIX_BI_HAS_AABB_BUFS  (1U << 7)

struct nv_optix_bi_item_hdr {
    int32_t  type;       /* OptixBuildInputType */
    uint32_t ptr_mask;   /* NV_OPTIX_BI_HAS_* */
    uint32_t base_bytes; /* sizeof(type-specific OptixBuildInput*Array) */
    uint32_t ext_bytes;  /* total trailing array bytes for this build input (8-byte padded) */
};

struct nv_optix_accel_req {
    struct nv_optix_req_hdr hdr;
    uint64_t                ctx;
    uint64_t                stream;
    OptixAccelBuildOptions  accel_opts;
    uint32_t                num_build_inputs;
    uint32_t                num_emitted_props;
    uint64_t                temp_buffer;
    uint64_t                temp_buffer_size;
    uint64_t                output_buffer;
    uint64_t                output_buffer_size;
    uint64_t                staged_blob_id;
    uint64_t                payload_total_len;
    /* Payload buffer layout (inline or inside staged_blob_id):
     *   - For each i in 0..num_build_inputs-1:
     *       struct nv_optix_bi_item_hdr + base struct + nested host arrays (8B aligned)
     *   - OptixAccelEmitDesc emitted[num_emitted_props] */
};

/* optixAccelRelocate */
struct nv_optix_accel_reloc_req {
    struct nv_optix_req_hdr hdr;
    uint64_t                ctx;
    uint64_t                stream;
    OptixRelocationInfo     info;
    uint64_t                num_relocate_inputs;
    uint64_t                target_accel;
    uint64_t                target_accel_size;
    uint64_t                staged_blob_id;
    uint64_t                payload_total_len;
    /* Payload: OptixRelocateInput inputs[num_relocate_inputs] */
};

/* Opacity / Displacement Micromap Array ComputeMemoryUsage & Build */
struct nv_optix_micromap_req {
    struct nv_optix_req_hdr hdr;
    uint64_t                ctx;
    uint64_t                stream;
    uint32_t                flags;
    uint32_t                stride_bytes;
    uint64_t                values_or_input_buf;
    uint64_t                desc_buf;
    uint32_t                num_hist;
    uint32_t                has_hist;
    OptixMicromapBuffers    buffers;
    /* Followed by num_hist * 12 bytes (if has_hist && num_hist > 0) */
};

/* optixLaunch */
struct nv_optix_launch_req {
    struct nv_optix_req_hdr hdr;
    uint64_t                pipeline;
    uint64_t                stream;
    uint64_t                pipeline_params;
    uint64_t                pipeline_params_size;
    OptixShaderBindingTable sbt;
    uint32_t                width;
    uint32_t                height;
    uint32_t                depth;
    uint32_t                _pad;
};

/* AI Denoiser requests */
struct nv_optix_denoiser_create_req {
    struct nv_optix_req_hdr hdr;
    uint64_t                ctx;
    int32_t                 model_kind;
    uint32_t                has_options;
    OptixDenoiserOptions    options;
    uint32_t                _pad;
    uint64_t                user_data_size;
    uint64_t                staged_blob_id;
    /* For CREATE_USER_MDL when !(op_flags & 1): followed by user_data_size inline bytes */
};

struct nv_optix_denoiser_setup_req {
    struct nv_optix_req_hdr hdr;
    uint64_t                denoiser;
    uint64_t                stream;
    uint32_t                input_width;
    uint32_t                input_height;
    uint64_t                state;
    uint64_t                state_size;
    uint64_t                scratch;
    uint64_t                scratch_size;
};

struct nv_optix_denoiser_invoke_req {
    struct nv_optix_req_hdr hdr;
    uint64_t                denoiser;
    uint64_t                stream;
    uint32_t                has_params;
    uint32_t                has_guide_layer;
    OptixDenoiserParams     params;
    OptixDenoiserGuideLayer guide_layer;
    uint64_t                denoiser_state;
    uint64_t                denoiser_state_size;
    uint32_t                num_layers;
    uint32_t                input_offset_x;
    uint32_t                input_offset_y;
    uint32_t                _pad;
    uint64_t                scratch;
    uint64_t                scratch_size;
    /* Followed by OptixDenoiserLayer layers[num_layers] */
};

struct nv_optix_denoiser_img_stat_req {
    struct nv_optix_req_hdr hdr;
    uint64_t                denoiser;
    uint64_t                stream;
    uint32_t                has_input_image;
    uint32_t                _pad;
    OptixImage2D            input_image;
    uint64_t                output_ptr;
    uint64_t                scratch;
    uint64_t                scratch_size;
};

#endif /* NV_OPTIX_PROTO_H */
