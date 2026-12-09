// SPDX-License-Identifier: GPL-3.0-or-later WITH AdditionRef-Vela-Qualcomm-QNN-linking-exception
// LP64 ABI subset for the dynamically loaded QAIRT 2.48 providers. Adapted
// from the SDK-free Bionic round-trip probe. This is not a copy of SDK headers.
// Keep named slots and reserved spans in order; these structs cross the ABI.
#pragma once
#include <cstdarg>
#include <cstddef>
#include <cstdint>
typedef uint64_t Qnn_ErrorHandle_t;
typedef void    *Qnn_Handle_t;
typedef Qnn_Handle_t Qnn_BackendHandle_t;
typedef Qnn_Handle_t Qnn_ContextHandle_t;
typedef Qnn_Handle_t Qnn_DeviceHandle_t;
typedef Qnn_Handle_t Qnn_GraphHandle_t;
typedef Qnn_Handle_t Qnn_LogHandle_t;
typedef Qnn_Handle_t Qnn_MemHandle_t;
typedef Qnn_Handle_t Qnn_ProfileHandle_t;
typedef Qnn_Handle_t Qnn_SignalHandle_t;
typedef void    *QnnSystemContext_Handle_t;
typedef uint64_t Qnn_ContextBinarySize_t;

using Qnn_DataType_t = uint32_t;
using QnnLog_Level_t = uint32_t;
using QnnDevice_Infrastructure_t = void*;

enum : uint32_t {
    QNN_SUCCESS = 0,
    QNN_COMMON_ERROR_NOT_SUPPORTED = 1000,
    QNN_COMMON_ERROR_INVALID_ARGUMENT = 1004,
    QNN_COMMON_ERROR_SYSTEM_COMMUNICATION = 1007,
    QNN_COMMON_ERROR_SYSTEM_COMMUNICATION_FATAL = 1011,
    QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1 = 1,
    QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2 = 2,
    QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1 = 1,
    QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2 = 2,
    QNN_DEVICE_PLATFORM_INFO_VERSION_1 = 1,
    QNN_DEVICE_HARDWARE_DEVICE_INFO_VERSION_1 = 1,
    QNN_DATATYPE_INT_32 = 0x0032,
    QNN_DATATYPE_UINT_32 = 0x0132,
    QNN_DATATYPE_FLOAT_16 = 0x0216,
    QNN_DATATYPE_FLOAT_32 = 0x0232,
    QNN_DATATYPE_SFIXED_POINT_8 = 0x0308,
    QNN_DATATYPE_SFIXED_POINT_32 = 0x0332,
    QNN_DATATYPE_UFIXED_POINT_8 = 0x0408,
    QNN_DATATYPE_UFIXED_POINT_16 = 0x0416,
    QNN_DATATYPE_BOOL_8 = 0x0508,
    QNN_DATATYPE_STRING = 0x0608,
    QNN_DATATYPE_UNDEFINED = 0x7FFFFFFF,
    QNN_TENSOR_TYPE_APP_WRITE = 0,
    QNN_TENSOR_TYPE_APP_READ = 1,
    QNN_TENSOR_TYPE_NATIVE = 3,
    QNN_TENSOR_TYPE_STATIC = 4,
    QNN_TENSOR_DATA_FORMAT_DENSE = 0,
    QNN_TENSOR_VERSION_2 = 2,
    QNN_QUANTIZATION_ENCODING_SCALE_OFFSET = 0,
    QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET = 1,
    QNN_QUANTIZATION_ENCODING_UNDEFINED = 0x7FFFFFFF,
    QNN_DEFINITION_DEFINED = 1,
    QNN_DEFINITION_UNDEFINED = 0x7FFFFFFF,
    QNN_PARAMTYPE_SCALAR = 0,
    QNN_PARAMTYPE_TENSOR = 1,
    QNN_OPCONFIG_VERSION_1 = 1,
    QNN_SPARSE_LAYOUT_UNDEFINED = 0x7FFFFFFF,
    QNN_TENSORMEMTYPE_RAW = 0,
    QNN_TENSORMEMTYPE_MEMHANDLE = 1,
    QNN_MEM_TYPE_CUSTOM = 2,
    QNN_HTP_MEM_SHARED_BUFFER = 1,
    QNN_LOG_LEVEL_ERROR = 1,
    QNN_LOG_LEVEL_WARN = 2,
    QNN_LOG_LEVEL_INFO = 3,
    QNN_LOG_LEVEL_VERBOSE = 4,
    QNN_LOG_LEVEL_DEBUG = 5,
    QNN_API_VERSION_MAJOR = 2,
};

#define QNN_GET_ERROR_CODE(error) ((error) & 0xffffu)
#define QNN_MEM_DESCRIPTOR_INIT {}
#define QNN_CONTEXT_CONFIG_INIT {}

typedef struct { uint32_t major, minor, patch; } Qnn_Version_t;
typedef struct { Qnn_Version_t coreApiVersion; Qnn_Version_t backendApiVersion; } Qnn_ApiVersion_t;
typedef struct { float scale; int32_t offset; } Qnn_ScaleOffset_t;
typedef struct { uint32_t bitwidth; float scale; int32_t offset; } Qnn_BwScaleOffset_t;
typedef struct { int32_t axis; uint32_t numScaleOffsets; Qnn_ScaleOffset_t *scaleOffset; } Qnn_AxisScaleOffset_t;
typedef struct { uint32_t bitwidth; int32_t axis; uint32_t numElements; float *scales; int32_t *offsets; } Qnn_BwAxisScaleOffset_t;
typedef struct { uint32_t *blockSize; Qnn_ScaleOffset_t *scaleOffset; } Qnn_BlockEncoding_t;
typedef struct { float scale; float offset; } Qnn_FloatScaleOffset_t;
typedef struct { uint32_t *blockSize; Qnn_FloatScaleOffset_t *floatScaleOffset; } Qnn_FloatBlockEncoding_t;
typedef struct { uint32_t bitwidth; uint32_t *blockSize; Qnn_FloatScaleOffset_t *floatScaleOffset; } Qnn_BwFloatBlockEncoding_t;

typedef struct {
    uint32_t encodingDefinition;
    uint32_t quantizationEncoding;
    union {
        Qnn_ScaleOffset_t scaleOffsetEncoding;
        Qnn_AxisScaleOffset_t axisScaleOffsetEncoding;
        Qnn_BwScaleOffset_t bwScaleOffsetEncoding;
        Qnn_BwAxisScaleOffset_t bwAxisScaleOffsetEncoding;
        Qnn_BlockEncoding_t blockEncoding;
        void *blockwiseExpansion;
        void *vectorEncoding;
        Qnn_FloatBlockEncoding_t floatBlockEncoding;
        void *bwAxisScaleOffsetMappedEncoding;
        void *bwBlockMappedEncoding;
        void *bwBlockwiseExpansionMappedEncoding;
        Qnn_BwFloatBlockEncoding_t bwFloatBlockEncoding;
        void *microScalingEncoding;
        void *arrayOfEncoding;
    };
} Qnn_QuantizeParams_t;

typedef struct { void *data; uint32_t dataSize; } Qnn_ClientBuffer_t;
typedef struct {
    uint32_t type;
    struct { uint32_t numSpecifiedElements; uint32_t numSparseDimensions; } hybridCoo;
} Qnn_SparseParams_t;

typedef struct {
    uint32_t id;
    const char *name;
    uint32_t type;
    uint32_t dataFormat;
    uint32_t dataType;
    Qnn_QuantizeParams_t quantizeParams;
    uint32_t rank;
    uint32_t *dimensions;
    uint32_t memType;
    union { Qnn_ClientBuffer_t clientBuf; Qnn_MemHandle_t memHandle; };
} Qnn_TensorV1_t;

typedef struct {
    uint32_t id;
    const char *name;
    uint32_t type;
    uint32_t dataFormat;
    uint32_t dataType;
    Qnn_QuantizeParams_t quantizeParams;
    uint32_t rank;
    uint32_t *dimensions;
    uint32_t memType;
    union { Qnn_ClientBuffer_t clientBuf; Qnn_MemHandle_t memHandle; void *retrieveRaw; };
    uint8_t *isDynamicDimensions;
    Qnn_SparseParams_t sparseParams;
    uint8_t isProduced;
} Qnn_TensorV2_t;

typedef struct {
    uint32_t version;
    union { Qnn_TensorV1_t v1; Qnn_TensorV2_t v2; };
} Qnn_Tensor_t;

typedef struct { uint32_t numDim; uint32_t *dimSize; const char *shapeConfig; } Qnn_MemShape_t;

typedef struct {
    Qnn_MemShape_t memShape;
    uint32_t dataType;
    uint32_t memType;
    union {
        struct { int32_t fd; } ionInfo;
        void *customInfo;
        struct { int32_t fd; void *data; } dmaBufInfo;
        void *dx12BufInfo;
    };
} Qnn_MemDescriptor_t;

typedef struct {
    uint32_t type;
    uint64_t size;
    union {
        uint32_t qurtAddress;
        struct { int32_t fd; uint64_t offset; } sharedBufferConfig;
        uint8_t raw[16];
    };
} QnnMemHtp_Descriptor_t;

struct QnnContext_Config_t {
    uint32_t option;
    void* customConfig;
};

enum : uint32_t {
    QNN_CONTEXT_CONFIG_OPTION_CUSTOM = 0,
    QNN_CONTEXT_CONFIG_UNDEFINED = 0x7FFFFFFF,
    QNN_HTP_CONTEXT_CONFIG_OPTION_SHARE_RESOURCES = 5,
    QNN_HTP_CONTEXT_CONFIG_OPTION_PREPARE_ONLY = 7,
    QNN_HTP_CONTEXT_CONFIG_OPTION_SHARE_RESOURCES_OPTIMIZATION_TYPE = 10,
    QNN_HTP_CONTEXT_CONFIG_OPTION_UNKNOWN = 0x7FFFFFFF,
    SEQUENTIAL_WITHOUT_VA_OPTIMIZATION = 1,
    CONCURRENT_OPTIMIZATION = 2,
    QNN_HTP_DEVICE_TYPE_ON_CHIP = 0,
    QNN_HTP_DEVICE_ARCH_NONE = 0,
    QNN_HTP_DEVICE_ARCH_UNKNOWN = 0x7fffffff,
    QNN_DEVICE_CONFIG_OPTION_CUSTOM = 0,
    QNN_DEVICE_CONFIG_OPTION_PLATFORM_INFO = 1,
    QNN_DEVICE_CONFIG_OPTION_UNDEFINED = 0x7FFFFFFF,
    QNN_HTP_DEVICE_CONFIG_OPTION_SOC = 0,
    QNN_HTP_DEVICE_CONFIG_OPTION_ARCH = 1,
    QNN_HTP_DEVICE_CONFIG_OPTION_UNKNOWN = 0x7FFFFFFF,
    QNN_GRAPH_CONFIG_OPTION_CUSTOM = 0,
    QNN_GRAPH_CONFIG_OPTION_UNDEFINED = 0x7FFFFFFF,
    QNN_HTP_GRAPH_OPTIMIZATION_TYPE_FINALIZE_OPTIMIZATION_FLAG = 3,
    QNN_HTP_GRAPH_OPTIMIZATION_TYPE_UNKNOWN = 0x7fffffff,
    QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION = 1,
    QNN_HTP_GRAPH_CONFIG_OPTION_VTCM_SIZE = 3,
    QNN_HTP_GRAPH_CONFIG_OPTION_NUM_HVX_THREADS = 6,
    QNN_HTP_GRAPH_CONFIG_OPTION_FINALIZE_CONFIG = 7,
    QNN_HTP_GRAPH_CONFIG_OPTION_UNKNOWN = 0x7fffffff,
};

struct QnnHtpContext_CustomConfig_t {
    uint32_t option;
    union {
        bool shareResources;
        bool isPrepareOnly;
        uint32_t shareResOptType;
        uint64_t reserved[2];
    };
};

struct QnnGraph_Config_t {
    uint32_t option;
    union {
        void *customConfig;
        uint64_t reserved;
    };
};

struct Qnn_Scalar_t {
    Qnn_DataType_t dataType;
    union {
        float floatValue;
        double doubleValue;
        uint64_t uint64Value;
        int64_t int64Value;
        uint32_t uint32Value;
        int32_t int32Value;
        uint16_t uint16Value;
        int16_t int16Value;
        uint8_t uint8Value;
        int8_t int8Value;
        uint8_t bool8Value;
        int16_t bfloat16Value;
        const char *stringValue;
    };
};

struct QnnHtpGraph_OptimizationOption_t {
    uint32_t type;
    float floatValue;
};

struct QnnHtpGraph_FinalizeConfig_t {
    const char *key;
    Qnn_Scalar_t value;
};

struct QnnHtpGraph_CustomConfig_t {
    uint32_t option;
    union {
        QnnHtpGraph_OptimizationOption_t optimizationOption;
        uint32_t vtcmSizeInMB;
        uint64_t numHvxThreads;
        QnnHtpGraph_FinalizeConfig_t finalizeConfig;
        uint8_t pad[48];
    };
};

struct Qnn_Param_t {
    uint32_t paramType;
    const char *name;
    union {
        Qnn_Scalar_t scalarParam;
        Qnn_Tensor_t tensorParam;
    };
};

struct Qnn_OpConfigV1_t {
    const char *name;
    const char *packageName;
    const char *typeName;
    uint32_t numOfParams;
    Qnn_Param_t *params;
    uint32_t numOfInputs;
    Qnn_Tensor_t *inputTensors;
    uint32_t numOfOutputs;
    Qnn_Tensor_t *outputTensors;
};

struct Qnn_OpConfig_t {
    uint32_t version;
    union {
        Qnn_OpConfigV1_t v1;
    };
};

struct QnnDevice_HardwareDeviceInfoV1_t {
    uint32_t deviceId;
    uint32_t deviceType;
    uint32_t numCores;
    const void* cores;
    const void* deviceInfoExtension;
};

struct QnnDevice_HardwareDeviceInfo_t {
    uint32_t version;
    QnnDevice_HardwareDeviceInfoV1_t v1;
};

struct QnnDevice_PlatformInfo_t {
    uint32_t version;
    struct {
        uint32_t numHwDevices;
        const QnnDevice_HardwareDeviceInfo_t* hwDevices;
    } v1;
};

struct QnnHtpDevice_DeviceInfoExtension_t {
    uint32_t devType;
    struct alignas(8) {
        uint32_t reserved[4];
        uint32_t arch;
    } onChipDevice;
};

struct QnnDevice_Config_t {
    uint32_t option;
    union {
        void* customConfig;
        QnnDevice_PlatformInfo_t* hardwareInfo;
    };
};

struct QnnHtpDevice_Minimum_Arch_t {
    uint32_t deviceId;
    uint32_t arch;
};

struct QnnHtpDevice_CustomConfig_t {
    uint32_t option;
    union {
        uint32_t socModel;
        QnnHtpDevice_Minimum_Arch_t arch;
        void* htpExtension;
        uint64_t reserved;
    };
};

using QnnHtpPerfInfrastructure_PowerMode_t = uint32_t;
using QnnHtpPerfInfrastructure_VoltageCorner_t = uint32_t;
using QnnHtpPerfInfrastructure_ExpVoltageCorner_t = uint32_t;

typedef struct {
    uint32_t contextId;
    uint32_t setDcvsEnable, dcvsEnable;
    uint32_t powerMode;
    uint32_t setSleepLatency, sleepLatency;
    uint32_t setSleepDisable, sleepDisable;
    uint32_t setBusParams, busVoltageCornerMin, busVoltageCornerTarget, busVoltageCornerMax;
    uint32_t setCoreParams, coreVoltageCornerMin, coreVoltageCornerTarget, coreVoltageCornerMax;
} QnnHtpPerfInfrastructure_DcvsV3_t;

typedef struct {
    uint32_t hmxPickDefault;
    uint32_t hmxVoltageCornerMin, hmxVoltageCornerTarget, hmxVoltageCornerMax;
    uint32_t hmxPerfMode;
} QnnHtpPerfInfrastructure_HmxV2_t;

typedef uint32_t QnnHtpPerfInfrastructure_RpcControlLatencyConfig_t;  // microseconds; 0 withdraws

typedef struct {
    uint32_t option;
    union {
        QnnHtpPerfInfrastructure_DcvsV3_t dcvsV3Config;
        QnnHtpPerfInfrastructure_RpcControlLatencyConfig_t rpcControlLatencyConfig;
        uint32_t rpcPollingTimeConfig;
        uint32_t hmxTimeoutIntervalUsConfig;
        QnnHtpPerfInfrastructure_HmxV2_t hmxV2Config;
        uint32_t adaptivePollingTimeConfig;
    };
} QnnHtpPerfInfrastructure_PowerConfig_t;

enum : uint32_t {
    QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3 = 1,
    QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY = 2,
    QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME = 3,
    QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_HMX_TIMEOUT_INTERVAL_US = 4,
    QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_HMX_V2 = 5,
    QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_ADAPTIVE_POLLING_TIME = 6,
    QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_UP_DOWN = 0x01,
    QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_ONLY_UP = 0x02,
    QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE = 0x04,
    QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_AGGRESSIVE_MODE = 0x08,
    QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE = 0x10,
    QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_DUTY_CYCLE_MODE = 0x20,
    QNN_HTP_PERF_INFRASTRUCTURE_CLK_PERF_HIGH = 0,
    QNN_HTP_PERF_INFRASTRUCTURE_CLK_PERF_LOW = 1,
    DCVS_VOLTAGE_CORNER_DISABLE = 0x10,
    DCVS_VOLTAGE_VCORNER_SVS2 = 0x30,
    DCVS_VOLTAGE_VCORNER_SVS = 0x40,
    DCVS_VOLTAGE_VCORNER_SVS_PLUS = 0x50,
    DCVS_VOLTAGE_VCORNER_NOM = 0x60,
    DCVS_VOLTAGE_VCORNER_NOM_PLUS = 0x70,
    DCVS_VOLTAGE_VCORNER_TURBO = 0x80,
    DCVS_VOLTAGE_VCORNER_TURBO_PLUS = 0x90,
    DCVS_VOLTAGE_VCORNER_TURBO_L2 = 0x92,
    DCVS_VOLTAGE_VCORNER_TURBO_L3 = 0x93,
    DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER = 0xA0,
    DCVS_EXP_VCORNER_DISABLE = 0,
    DCVS_EXP_VCORNER_MIN = 0x100,
    DCVS_EXP_VCORNER_LOW_SVS_D2 = 0x134,
    DCVS_EXP_VCORNER_LOW_SVS_D1 = 0x138,
    DCVS_EXP_VCORNER_LOW_SVS = 0x140,
    DCVS_EXP_VCORNER_LOW_SVS_L0 = 0x14C,
    DCVS_EXP_VCORNER_SVS = 0x180,
    DCVS_EXP_VCORNER_SVS_L0 = 0x190,
    DCVS_EXP_VCORNER_SVS_L1 = 0x1C0,
    DCVS_EXP_VCORNER_SVS_L2 = 0x1E0,
    DCVS_EXP_VCORNER_NOM = 0x200,
    DCVS_EXP_VCORNER_NOM_L1 = 0x240,
    DCVS_EXP_VCORNER_NOM_L2 = 0x250,
    DCVS_EXP_VCORNER_TUR = 0x280,
    DCVS_EXP_VCORNER_TUR_L1 = 0x2A0,
    DCVS_EXP_VCORNER_TUR_L2 = 0x2B0,
    DCVS_EXP_VCORNER_TUR_L3 = 0x2C0,
    DCVS_EXP_VCORNER_MAX = 0xFFFF,
};

typedef Qnn_ErrorHandle_t (*QnnHtpPerf_CreatePowerConfigIdFn_t)(uint32_t deviceId, uint32_t coreId, uint32_t *powerConfigId);
typedef Qnn_ErrorHandle_t (*QnnHtpPerf_DestroyPowerConfigIdFn_t)(uint32_t powerConfigId);
typedef Qnn_ErrorHandle_t (*QnnHtpPerf_SetPowerConfigFn_t)(uint32_t powerConfigId, const QnnHtpPerfInfrastructure_PowerConfig_t **config);
typedef Qnn_ErrorHandle_t (*QnnHtpPerf_SetMemoryConfigFn_t)(uint32_t deviceId, uint32_t coreId, const void **config);

typedef struct {
    QnnHtpPerf_CreatePowerConfigIdFn_t createPowerConfigId;
    QnnHtpPerf_DestroyPowerConfigIdFn_t destroyPowerConfigId;
    QnnHtpPerf_SetPowerConfigFn_t setPowerConfig;
    QnnHtpPerf_SetMemoryConfigFn_t setMemoryConfig;
} QnnHtpDevice_PerfInfrastructure_t;

typedef struct {
    uint32_t infraType;
    union { QnnHtpDevice_PerfInfrastructure_t perfInfra; };
} QnnHtpDevice_Infrastructure_t;

typedef void (*QnnLog_Callback_t)(const char *fmt, uint32_t level, uint64_t timestamp, va_list args);

typedef struct {
    const char *graphName;
    uint32_t numGraphInputs; Qnn_Tensor_t *graphInputs;
    uint32_t numGraphOutputs; Qnn_Tensor_t *graphOutputs;
} QnnSystemContext_GraphInfoV1_t;

typedef struct {
    const char *graphName;
    uint32_t numGraphInputs; Qnn_Tensor_t *graphInputs;
    uint32_t numGraphOutputs; Qnn_Tensor_t *graphOutputs;
    uint32_t numUpdateableTensors; Qnn_Tensor_t *updateableTensors;
} QnnSystemContext_GraphInfoV2_t;

typedef struct {
    const char *graphName;
    uint32_t numGraphInputs; Qnn_Tensor_t *graphInputs;
    uint32_t numGraphOutputs; Qnn_Tensor_t *graphOutputs;
    uint32_t numUpdateableTensors; Qnn_Tensor_t *updateableTensors;
    uint32_t graphBlobInfoSize; void *graphBlobInfo;
    uint32_t startOpIndex; uint32_t endOpIndex;
} QnnSystemContext_GraphInfoV3_t;

typedef struct {
    uint32_t version;
    union {
        QnnSystemContext_GraphInfoV1_t graphInfoV1;
        QnnSystemContext_GraphInfoV2_t graphInfoV2;
        QnnSystemContext_GraphInfoV3_t graphInfoV3;
    };
} QnnSystemContext_GraphInfo_t;

typedef struct {
    uint32_t backendId; const char *buildId;
    Qnn_Version_t coreApiVersion; Qnn_Version_t backendApiVersion;
    const char *socVersion;
    Qnn_Version_t hwInfoBlobVersion; Qnn_Version_t contextBlobVersion;
    uint32_t hwInfoBlobSize; void *hwInfoBlob;
    uint64_t contextBlobSize;
    uint32_t numContextTensors; Qnn_Tensor_t *contextTensors;
    uint32_t numGraphs; QnnSystemContext_GraphInfo_t *graphs;
} QnnSystemContext_BinaryInfoV1_t;

typedef struct {
    uint32_t backendId; const char *buildId;
    Qnn_Version_t coreApiVersion; Qnn_Version_t backendApiVersion;
    const char *socVersion;
    Qnn_Version_t hwInfoBlobVersion; Qnn_Version_t contextBlobVersion;
    uint32_t hwInfoBlobSize; void *hwInfoBlob;
    uint64_t contextBlobSize;
    uint32_t numContextTensors; Qnn_Tensor_t *contextTensors;
    uint32_t numGraphs; QnnSystemContext_GraphInfo_t *graphs;
    void *platformInfo;
} QnnSystemContext_BinaryInfoV2_t;

typedef struct {
    uint32_t backendId; const char *buildId;
    Qnn_Version_t coreApiVersion; Qnn_Version_t backendApiVersion;
    const char *socVersion;
    Qnn_Version_t contextBlobVersion;
    uint64_t contextBlobSize;
    uint32_t numContextTensors; Qnn_Tensor_t *contextTensors;
    uint32_t numGraphs; QnnSystemContext_GraphInfo_t *graphs;
    void *platformInfo;
    uint32_t contextMetadataSize; void *contextMetadata;
    uint32_t socModel;
} QnnSystemContext_BinaryInfoV3_t;

typedef struct {
    uint32_t version;
    union {
        QnnSystemContext_BinaryInfoV1_t contextBinaryInfoV1;
        QnnSystemContext_BinaryInfoV2_t contextBinaryInfoV2;
        QnnSystemContext_BinaryInfoV3_t contextBinaryInfoV3;
    };
} QnnSystemContext_BinaryInfo_t;

typedef struct {
    Qnn_ErrorHandle_t (*systemContextCreate)(QnnSystemContext_Handle_t *sysCtxHandle);
    Qnn_ErrorHandle_t (*systemContextGetBinaryInfo)(QnnSystemContext_Handle_t sysCtxHandle, void *binaryBuffer, uint64_t binaryBufferSize,
                                                    const QnnSystemContext_BinaryInfo_t **binaryInfo, Qnn_ContextBinarySize_t *binaryInfoSize);
    Qnn_ErrorHandle_t (*systemContextGetMetaData)(QnnSystemContext_Handle_t sysCtxHandle, const void *binaryBuffer, uint64_t binaryBufferSize,
                                                  const QnnSystemContext_BinaryInfo_t **binaryInfo);
    Qnn_ErrorHandle_t (*systemContextFree)(QnnSystemContext_Handle_t sysCtxHandle);
    void (*reserved_slot[22])(void);
} QnnSystemInterface_ImplV1_11_t;

typedef struct {
    uint32_t backendId;
    const char *providerName;
    Qnn_Version_t systemApiVersion;
    union { QnnSystemInterface_ImplV1_11_t v1_11; };
} QnnSystemInterface_t;

typedef struct {
    void (*propertyHasCapability)(void);
    Qnn_ErrorHandle_t (*backendCreate)(Qnn_LogHandle_t logger, const void **config, Qnn_BackendHandle_t *backend);
    void (*backendSetConfig)(void);
    void (*backendGetApiVersion)(void);
    void (*backendGetBuildId)(void);
    void (*backendRegisterOpPackage)(void);
    void (*backendGetSupportedOperations)(void);
    void (*backendValidateOpConfig)(void);
    Qnn_ErrorHandle_t (*backendFree)(Qnn_BackendHandle_t backend);
    Qnn_ErrorHandle_t (*contextCreate)(Qnn_BackendHandle_t backend, Qnn_DeviceHandle_t device, const void **config, Qnn_ContextHandle_t *context);
    void (*contextSetConfig)(void);
    Qnn_ErrorHandle_t (*contextGetBinarySize)(Qnn_ContextHandle_t context, Qnn_ContextBinarySize_t *binaryBufferSize);
    Qnn_ErrorHandle_t (*contextGetBinary)(Qnn_ContextHandle_t context, void *binaryBuffer, Qnn_ContextBinarySize_t binaryBufferSize, Qnn_ContextBinarySize_t *writtenBufferSize);
    Qnn_ErrorHandle_t (*contextCreateFromBinary)(Qnn_BackendHandle_t backend, Qnn_DeviceHandle_t device, const QnnContext_Config_t **config, const void *binaryBuffer,
                                                 Qnn_ContextBinarySize_t binaryBufferSize, Qnn_ContextHandle_t *context, Qnn_ProfileHandle_t profile);
    Qnn_ErrorHandle_t (*contextFree)(Qnn_ContextHandle_t context, Qnn_ProfileHandle_t profile);
    Qnn_ErrorHandle_t (*graphCreate)(Qnn_ContextHandle_t contextHandle, const char *graphName, const QnnGraph_Config_t **config, Qnn_GraphHandle_t *graphHandle);
    void (*graphCreateSubgraph)(void);
    void (*graphSetConfig)(void);
    Qnn_ErrorHandle_t (*graphAddNode)(Qnn_GraphHandle_t graphHandle, Qnn_OpConfig_t opConfig);
    Qnn_ErrorHandle_t (*graphFinalize)(Qnn_GraphHandle_t graphHandle, Qnn_ProfileHandle_t profileHandle, Qnn_SignalHandle_t signalHandle);
    Qnn_ErrorHandle_t (*graphRetrieve)(Qnn_ContextHandle_t contextHandle, const char *graphName, Qnn_GraphHandle_t *graphHandle);
    Qnn_ErrorHandle_t (*graphExecute)(Qnn_GraphHandle_t graphHandle, const Qnn_Tensor_t *inputs, uint32_t numInputs,
                                      Qnn_Tensor_t *outputs, uint32_t numOutputs, Qnn_ProfileHandle_t profileHandle, Qnn_SignalHandle_t signalHandle);
    void (*graphExecuteAsync)(void);
    void (*tensorCreateContextTensor)(void);
    Qnn_ErrorHandle_t (*tensorCreateGraphTensor)(Qnn_GraphHandle_t graph, Qnn_Tensor_t *tensor);
    Qnn_ErrorHandle_t (*logCreate)(QnnLog_Callback_t callback, uint32_t maxLogLevel, Qnn_LogHandle_t *logger);
    void (*logSetLogLevel)(void);
    Qnn_ErrorHandle_t (*logFree)(Qnn_LogHandle_t logger);
    void (*profile_slots[7])(void);
    Qnn_ErrorHandle_t (*memRegister)(Qnn_ContextHandle_t context, const Qnn_MemDescriptor_t *memDescriptors, uint32_t numDescriptors, Qnn_MemHandle_t *memHandles);
    Qnn_ErrorHandle_t (*memDeRegister)(const Qnn_MemHandle_t *memHandles, uint32_t numHandles);
    Qnn_ErrorHandle_t (*deviceGetPlatformInfo)(Qnn_LogHandle_t, const QnnDevice_PlatformInfo_t **);
    Qnn_ErrorHandle_t (*deviceFreePlatformInfo)(Qnn_LogHandle_t, const QnnDevice_PlatformInfo_t *);
    Qnn_ErrorHandle_t (*deviceGetInfrastructure)(QnnDevice_Infrastructure_t *deviceInfra);
    Qnn_ErrorHandle_t (*deviceCreate)(Qnn_LogHandle_t logger, const QnnDevice_Config_t **config, Qnn_DeviceHandle_t *device);
    void (*deviceSetConfig)(void);
    void (*deviceGetInfo)(void);
    Qnn_ErrorHandle_t (*deviceFree)(Qnn_DeviceHandle_t device);
    void (*tail_slots[28])(void);
} QnnInterface_ImplV2_36_t;

typedef struct {
    uint32_t backendId;
    const char *providerName;
    Qnn_ApiVersion_t apiVersion;
    union { QnnInterface_ImplV2_36_t v2_36; };
} QnnInterface_t;

static_assert(sizeof(Qnn_ScaleOffset_t) == 8, "Qnn_ScaleOffset_t size");
static_assert(sizeof(Qnn_QuantizeParams_t) == 40, "Qnn_QuantizeParams_t size");
static_assert(sizeof(Qnn_SparseParams_t) == 12, "Qnn_SparseParams_t size");
static_assert(sizeof(QnnMemHtp_Descriptor_t) == 32, "QnnMemHtp_Descriptor_t size");
static_assert(sizeof(QnnHtpPerfInfrastructure_DcvsV3_t) == 64);
static_assert(sizeof(QnnHtpPerfInfrastructure_HmxV2_t) == 20);
static_assert(offsetof(QnnHtpPerfInfrastructure_PowerConfig_t, hmxV2Config) == 4);
static_assert(sizeof(QnnHtpPerfInfrastructure_PowerConfig_t) == 68, "QnnHtpPerfInfrastructure_PowerConfig_t size");
static_assert(sizeof(QnnSystemInterface_ImplV1_11_t) == 26 * sizeof(void *), "QnnSystemInterface_ImplV1_11_t size");
static_assert(sizeof(QnnInterface_ImplV2_36_t) == 72 * sizeof(void *), "QnnInterface_ImplV2_36_t size");

#define QNN_INTERFACE_VER_TYPE QnnInterface_ImplV2_36_t
#define QNN_INTERFACE_VER_NAME v2_36
#define QNN_SYSTEM_INTERFACE_VER_TYPE QnnSystemInterface_ImplV1_11_t
#define QNN_SYSTEM_INTERFACE_VER_NAME v1_11

static_assert(sizeof(void*) == 8);
static_assert(sizeof(Qnn_Tensor_t) == 144);
static_assert(sizeof(QnnSystemContext_GraphInfo_t) == 88);
static_assert(offsetof(QnnSystemInterface_t, v1_11) == 32);
static_assert(offsetof(QnnInterface_t, v2_36) == 40);
static_assert(offsetof(QnnInterface_ImplV2_36_t, graphExecute) == 21 * sizeof(void*));
static_assert(offsetof(QnnInterface_ImplV2_36_t, memRegister) == 35 * sizeof(void*));
static_assert(offsetof(QnnInterface_ImplV2_36_t, deviceGetInfrastructure) == 39 * sizeof(void*));

static_assert(sizeof(QnnHtpContext_CustomConfig_t) == 24);
static_assert(offsetof(QnnHtpContext_CustomConfig_t, isPrepareOnly) == 8);
static_assert(sizeof(QnnContext_Config_t) == 16);
static_assert(sizeof(QnnGraph_Config_t) == 16);
static_assert(sizeof(QnnHtpGraph_CustomConfig_t) == 56);
static_assert(offsetof(QnnHtpGraph_CustomConfig_t, optimizationOption) == 8);
static_assert(offsetof(QnnHtpGraph_CustomConfig_t, vtcmSizeInMB) == 8);
static_assert(offsetof(QnnHtpGraph_CustomConfig_t, numHvxThreads) == 8);
static_assert(sizeof(QnnHtpGraph_FinalizeConfig_t) == 24);
static_assert(offsetof(QnnHtpGraph_CustomConfig_t, finalizeConfig) == 8);
static_assert(sizeof(Qnn_Scalar_t) == 16);
static_assert(sizeof(Qnn_Param_t) == 160);
static_assert(sizeof(Qnn_OpConfigV1_t) == 72);
static_assert(sizeof(Qnn_OpConfig_t) == 80);
static_assert(offsetof(QnnInterface_ImplV2_36_t, graphCreate) == 15 * sizeof(void*));
static_assert(offsetof(QnnInterface_ImplV2_36_t, graphAddNode) == 18 * sizeof(void*));
static_assert(offsetof(QnnInterface_ImplV2_36_t, graphFinalize) == 19 * sizeof(void*));
static_assert(offsetof(QnnInterface_ImplV2_36_t, tensorCreateGraphTensor) == 24 * sizeof(void*));
static_assert(sizeof(QnnDevice_HardwareDeviceInfo_t) == 40);
static_assert(sizeof(QnnDevice_Config_t) == 16);
static_assert(sizeof(QnnHtpDevice_CustomConfig_t) == 16);
static_assert(offsetof(QnnDevice_PlatformInfo_t, v1.hwDevices) == 16);
static_assert(offsetof(QnnHtpDevice_DeviceInfoExtension_t, onChipDevice.arch) == 24);
static_assert(offsetof(QnnSystemContext_BinaryInfo_t, contextBinaryInfoV1.graphs) == 128);
static_assert(offsetof(QnnSystemContext_BinaryInfo_t, contextBinaryInfoV2.graphs) == 128);
static_assert(offsetof(QnnSystemContext_BinaryInfo_t, contextBinaryInfoV3.graphs) == 104);
