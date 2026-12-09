// SPDX-License-Identifier: LGPL-3.0-only
#include <System/QnnSystemInterface.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <iterator>
#include <vector>

static bool isUnorm8(const Qnn_Tensor_t& tensor, unsigned width, unsigned height, unsigned planes) {
    if (tensor.version != QNN_TENSOR_VERSION_1 && tensor.version != QNN_TENSOR_VERSION_2) return false;
    const bool v1 = tensor.version == QNN_TENSOR_VERSION_1;
    const auto type = v1 ? tensor.v1.dataType : tensor.v2.dataType;
    const auto rank = v1 ? tensor.v1.rank : tensor.v2.rank;
    const auto* d = v1 ? tensor.v1.dimensions : tensor.v2.dimensions;
    const auto q = v1 ? tensor.v1.quantizeParams : tensor.v2.quantizeParams;
    if (d && rank == 4) {
        std::printf("tensor shape (%u,%u,%u,%u) type 0x%x encoding %d\n",
                    d[0], d[1], d[2], d[3], static_cast<unsigned>(type), q.quantizationEncoding);
    }
    return type == QNN_DATATYPE_UFIXED_POINT_8 && rank == 4 && d &&
           d[0] == 1 && d[1] == height && d[2] == width && d[3] == planes &&
           q.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET &&
           q.scaleOffsetEncoding.offset == 0 &&
           std::abs(q.scaleOffsetEncoding.scale - 1.0/255) < 1e-6;
}

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    const unsigned width = std::strtoul(argv[2], nullptr, 10);
    const unsigned height = std::strtoul(argv[3], nullptr, 10);
    if (!width || !height) return 2;
    std::ifstream file(argv[1], std::ios::binary);
    if (!file) return 2;
    std::vector<unsigned char> data((std::istreambuf_iterator<char>(file)), {});
    void* so = dlopen("libQnnSystem.so", RTLD_NOW | RTLD_LOCAL);
    if (!so) { std::fprintf(stderr, "%s\n", dlerror()); return 2; }
    auto getProviders = reinterpret_cast<decltype(&QnnSystemInterface_getProviders)>(
        dlsym(so, "QnnSystemInterface_getProviders"));
    const QnnSystemInterface_t** providers = nullptr;
    uint32_t count = 0;
    if (!getProviders || getProviders(&providers, &count) || !count) return 2;
    const auto& api = providers[0]->QNN_SYSTEM_INTERFACE_VER_NAME;
    QnnSystemContext_Handle_t context{};
    const QnnSystemContext_BinaryInfo_t* info{};
    Qnn_ContextBinarySize_t size{};
    if (api.systemContextCreate(&context) ||
        api.systemContextGetBinaryInfo(context, data.data(), data.size(), &info, &size)) return 2;
    const QnnSystemContext_GraphInfo_t* graph = nullptr;
    if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1 && info->contextBinaryInfoV1.numGraphs == 1)
        graph = info->contextBinaryInfoV1.graphs;
    if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2 && info->contextBinaryInfoV2.numGraphs == 1)
        graph = info->contextBinaryInfoV2.graphs;
    if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3 && info->contextBinaryInfoV3.numGraphs == 1)
        graph = info->contextBinaryInfoV3.graphs;
    const Qnn_Tensor_t *input = nullptr, *output = nullptr;
    const auto inspect = [&](const auto& g) {
        if (g.numGraphInputs == 1 && g.numGraphOutputs == 1) {
            input = g.graphInputs;
            output = g.graphOutputs;
        }
    };
    if (graph) {
        if (graph->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) inspect(graph->graphInfoV1);
        if (graph->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) inspect(graph->graphInfoV2);
        if (graph->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3) inspect(graph->graphInfoV3);
    }
    const bool inputOk = input && isUnorm8(*input, width, height, 3);
    const bool outputOk = output && isUnorm8(*output, width, height, 16);
    api.systemContextFree(context);
    dlclose(so);
    if (!inputOk || !outputOk) std::fputs("Context must use NHWC RGB8 input and D2S2 RGB0 UNORM8 output.\n", stderr);
    return inputOk && outputOk ? 0 : 1;
}
