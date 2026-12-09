// SPDX-License-Identifier: GPL-3.0-or-later WITH AdditionRef-Vela-Qualcomm-QNN-linking-exception
#include "qnn_abi_minimal.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <fstream>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

struct BlobMeta {
  uint8_t encoding = 0;  // 0 = raw, 1 = const_fill
  uint64_t rawSize = 0;
  uint64_t fileOffset = 0;
  uint8_t fillByte = 0;
};

struct TensorRec {
  std::string name;
  uint32_t type = 0;
  uint32_t dataFormat = 0;
  uint32_t dataType = 0;
  std::vector<uint32_t> dims;
  uint32_t quantEncoding = QNN_QUANTIZATION_ENCODING_UNDEFINED;
  float scale = 0.0f;
  int32_t offset = 0;
  int32_t axis = 0;
  std::vector<Qnn_ScaleOffset_t> scaleOffsets;
  int32_t blobId = -1;
  std::vector<uint8_t> rawData;
  Qnn_Tensor_t qnn{};
};

struct ScalarParamRec {
  std::string name;
  uint32_t dataType = 0;
  uint64_t val = 0;
  std::string strVal;
};

struct TensorParamRec {
  std::string paramName;
  std::string tensorName;
  uint32_t dataType = 0;
  std::vector<uint32_t> dims;
  std::vector<uint8_t> data;
};

struct NodeRec {
  std::string name;
  std::string packageName;
  std::string opType;
  std::vector<uint32_t> inputIds;
  std::vector<uint32_t> outputIds;
  std::vector<ScalarParamRec> scalarParams;
  std::vector<TensorParamRec> tensorParams;
};

struct SubgraphRec {
  std::string graphName;
  std::vector<TensorRec> tensors;
  std::vector<NodeRec> nodes;
};

struct EntryMeta {
  std::string name;
  uint32_t defaultOpt = 3;
  uint32_t defaultVtcmMb = 8;
  uint32_t defaultHvxThreads = 4;
  uint32_t defaultP = 0;
  uint32_t numSubgraphs = 0;
  uint64_t payloadOffset = 0;
};

class StreamReader {
 public:
  explicit StreamReader(std::ifstream& f) : f_(f) {}

  template <typename T>
  bool readVal(T& out) {
    return static_cast<bool>(f_.read(reinterpret_cast<char*>(&out), sizeof(T)));
  }

  bool readStr(std::string& out) {
    uint32_t n = 0;
    if (!readVal(n) || n > (16u << 20)) return false;
    out.resize(n);
    if (n == 0) return true;
    return static_cast<bool>(f_.read(out.data(), static_cast<std::streamsize>(n)));
  }

  bool readBytes(std::vector<uint8_t>& out, size_t n) {
    out.resize(n);
    if (n == 0) return true;
    return static_cast<bool>(f_.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n)));
  }

  bool skip(uint64_t n) {
    f_.seekg(static_cast<std::streamoff>(n), std::ios::cur);
    return static_cast<bool>(f_);
  }

  bool seek(uint64_t pos) {
    f_.clear();
    f_.seekg(static_cast<std::streamoff>(pos), std::ios::beg);
    return static_cast<bool>(f_);
  }

  uint64_t tell() { return static_cast<uint64_t>(f_.tellg()); }

 private:
  std::ifstream& f_;
};

void qnnLogCallback(const char* fmt, QnnLog_Level_t level, uint64_t timestamp, va_list args) {
  const char* lvl = "INFO";
  if (level == QNN_LOG_LEVEL_ERROR) lvl = "ERROR";
  else if (level == QNN_LOG_LEVEL_WARN) lvl = "WARN";
  else if (level == QNN_LOG_LEVEL_DEBUG) lvl = "DEBUG";
  else if (level == QNN_LOG_LEVEL_VERBOSE) lvl = "VERB";
  std::fprintf(stderr, "[QNN %s %" PRIu64 "] ", lvl, timestamp);
  std::vfprintf(stderr, fmt, args);
  size_t flen = fmt ? std::strlen(fmt) : 0;
  if (flen == 0 || fmt[flen - 1] != '\n') std::fputc('\n', stderr);
}

long readProcStatusKb(const char* key) {
  std::ifstream f("/proc/self/status");
  std::string line;
  size_t klen = std::strlen(key);
  while (std::getline(f, line)) {
    if (line.compare(0, klen, key) == 0 && line.size() > klen && line[klen] == ':') {
      return std::strtol(line.c_str() + klen + 1, nullptr, 10);
    }
  }
  return -1;
}

bool skipSubgraph(StreamReader& r) {
  std::string tmp;
  uint32_t nT = 0, nN = 0;
  if (!r.readStr(tmp) || !r.readVal(nT) || !r.readVal(nN)) return false;
  for (uint32_t i = 0; i < nT; ++i) {
    uint32_t type = 0, dfmt = 0, dtype = 0, rank = 0, qenc = 0;
    int32_t blobId = -1;
    if (!r.readStr(tmp) || !r.readVal(type) || !r.readVal(dfmt) || !r.readVal(dtype) ||
        !r.readVal(rank)) {
      return false;
    }
    if (!r.skip(static_cast<uint64_t>(rank) * 4u) || !r.readVal(qenc)) return false;
    if (qenc == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
      if (!r.skip(8)) return false;
    } else if (qenc == QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET) {
      int32_t axis = 0;
      uint32_t nSo = 0;
      if (!r.readVal(axis) || !r.readVal(nSo) || !r.skip(static_cast<uint64_t>(nSo) * 8u)) return false;
    }
    if (!r.readVal(blobId)) return false;
  }
  for (uint32_t i = 0; i < nN; ++i) {
    uint32_t nIn = 0, nOut = 0, nSc = 0, nTp = 0;
    if (!r.readStr(tmp) || !r.readStr(tmp) || !r.readStr(tmp) ||
        !r.readVal(nIn) || !r.readVal(nOut) ||
        !r.skip((static_cast<uint64_t>(nIn) + nOut) * 4u) ||
        !r.readVal(nSc) || !r.readVal(nTp)) {
      return false;
    }
    for (uint32_t k = 0; k < nSc; ++k) {
      uint32_t dt = 0;
      if (!r.readStr(tmp) || !r.readVal(dt)) return false;
      if (dt == QNN_DATATYPE_STRING) {
        if (!r.readStr(tmp)) return false;
      } else {
        if (!r.skip(8)) return false;
      }
    }
    for (uint32_t k = 0; k < nTp; ++k) {
      uint32_t dt = 0, rank = 0, blen = 0;
      if (!r.readStr(tmp) || !r.readStr(tmp) || !r.readVal(dt) || !r.readVal(rank) ||
          !r.skip(static_cast<uint64_t>(rank) * 4u) || !r.readVal(blen) || !r.skip(blen)) {
        return false;
      }
    }
  }
  return true;
}

bool readVwp2Index(std::ifstream& f, std::vector<BlobMeta>& blobs, std::vector<EntryMeta>& entries) {
  StreamReader r(f);
  char magic[4]{};
  uint32_t ver = 0, nBlobs = 0, nEntries = 0;
  if (!r.readVal(magic) || std::memcmp(magic, "VWP2", 4) != 0 ||
      !r.readVal(ver) || ver != 2 || !r.readVal(nBlobs) || !r.readVal(nEntries)) {
    std::fprintf(stderr, "FAIL: invalid VWP2 header (ver=%u)\n", ver);
    return false;
  }

  blobs.resize(nBlobs);
  for (uint32_t i = 0; i < nBlobs; ++i) {
    BlobMeta& bm = blobs[i];
    if (!r.readVal(bm.encoding) || !r.readVal(bm.rawSize)) return false;
    if (bm.encoding == 1) {
      if (!r.readVal(bm.fillByte)) return false;
    } else if (bm.encoding == 0) {
      bm.fileOffset = r.tell();
      if (!r.skip(bm.rawSize)) return false;
    } else {
      std::fprintf(stderr, "FAIL: unknown blob encoding %u\n", bm.encoding);
      return false;
    }
  }

  entries.resize(nEntries);
  for (uint32_t i = 0; i < nEntries; ++i) {
    EntryMeta& em = entries[i];
    if (!r.readStr(em.name) || !r.readVal(em.defaultOpt) || !r.readVal(em.defaultVtcmMb) ||
        !r.readVal(em.defaultHvxThreads) || !r.readVal(em.defaultP) || !r.readVal(em.numSubgraphs)) {
      return false;
    }
    em.payloadOffset = r.tell();
    for (uint32_t s = 0; s < em.numSubgraphs; ++s) {
      if (!skipSubgraph(r)) return false;
    }
  }
  return true;
}

bool loadEntryPayload(std::ifstream& f,
                      const std::vector<BlobMeta>& blobs,
                      const EntryMeta& em,
                      std::vector<SubgraphRec>& outSubgraphs) {
  StreamReader r(f);
  if (!r.seek(em.payloadOffset)) return false;
  outSubgraphs.resize(em.numSubgraphs);

  std::unordered_map<int32_t, std::vector<uint8_t>> loadedBlobs;

  for (uint32_t s = 0; s < em.numSubgraphs; ++s) {
    SubgraphRec& sg = outSubgraphs[s];
    uint32_t nT = 0, nN = 0;
    if (!r.readStr(sg.graphName) || !r.readVal(nT) || !r.readVal(nN)) return false;

    sg.tensors.resize(nT);
    for (uint32_t i = 0; i < nT; ++i) {
      TensorRec& t = sg.tensors[i];
      uint32_t rank = 0;
      if (!r.readStr(t.name) || !r.readVal(t.type) || !r.readVal(t.dataFormat) ||
          !r.readVal(t.dataType) || !r.readVal(rank)) {
        return false;
      }
      t.dims.resize(rank);
      for (uint32_t d = 0; d < rank; ++d) {
        if (!r.readVal(t.dims[d])) return false;
      }
      if (!r.readVal(t.quantEncoding)) return false;
      if (t.quantEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
        if (!r.readVal(t.scale) || !r.readVal(t.offset)) return false;
      } else if (t.quantEncoding == QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET) {
        uint32_t nSo = 0;
        if (!r.readVal(t.axis) || !r.readVal(nSo)) return false;
        t.scaleOffsets.resize(nSo);
        for (uint32_t k = 0; k < nSo; ++k) {
          if (!r.readVal(t.scaleOffsets[k].scale) || !r.readVal(t.scaleOffsets[k].offset)) return false;
        }
      }
      if (!r.readVal(t.blobId)) return false;
      if (t.blobId >= 0) {
        if (static_cast<size_t>(t.blobId) >= blobs.size()) return false;
      }
    }

    sg.nodes.resize(nN);
    for (uint32_t i = 0; i < nN; ++i) {
      NodeRec& n = sg.nodes[i];
      uint32_t nIn = 0, nOut = 0, nSc = 0, nTp = 0;
      if (!r.readStr(n.name) || !r.readStr(n.packageName) || !r.readStr(n.opType) ||
          !r.readVal(nIn) || !r.readVal(nOut)) {
        return false;
      }
      n.inputIds.resize(nIn);
      for (uint32_t k = 0; k < nIn; ++k) {
        if (!r.readVal(n.inputIds[k]) || n.inputIds[k] >= nT) return false;
      }
      n.outputIds.resize(nOut);
      for (uint32_t k = 0; k < nOut; ++k) {
        if (!r.readVal(n.outputIds[k]) || n.outputIds[k] >= nT) return false;
      }
      if (!r.readVal(nSc) || !r.readVal(nTp)) return false;
      n.scalarParams.resize(nSc);
      for (uint32_t k = 0; k < nSc; ++k) {
        ScalarParamRec& sp = n.scalarParams[k];
        if (!r.readStr(sp.name) || !r.readVal(sp.dataType)) return false;
        if (sp.dataType == QNN_DATATYPE_STRING) {
          if (!r.readStr(sp.strVal)) return false;
        } else {
          if (!r.readVal(sp.val)) return false;
        }
      }
      n.tensorParams.resize(nTp);
      for (uint32_t k = 0; k < nTp; ++k) {
        TensorParamRec& tp = n.tensorParams[k];
        uint32_t rank = 0, blen = 0;
        if (!r.readStr(tp.paramName) || !r.readStr(tp.tensorName) || !r.readVal(tp.dataType) ||
            !r.readVal(rank)) {
          return false;
        }
        tp.dims.resize(rank);
        for (uint32_t d = 0; d < rank; ++d) {
          if (!r.readVal(tp.dims[d])) return false;
        }
        if (!r.readVal(blen) || !r.readBytes(tp.data, blen)) return false;
      }
    }
  }

  for (auto& sg : outSubgraphs) {
    for (auto& t : sg.tensors) {
      if (t.blobId < 0) continue;
      auto it = loadedBlobs.find(t.blobId);
      if (it == loadedBlobs.end()) {
        const BlobMeta& bm = blobs[static_cast<size_t>(t.blobId)];
        std::vector<uint8_t> data;
        if (bm.encoding == 1) {
          data.assign(static_cast<size_t>(bm.rawSize), bm.fillByte);
        } else {
          if (!r.seek(bm.fileOffset) || !r.readBytes(data, static_cast<size_t>(bm.rawSize))) return false;
        }
        it = loadedBlobs.emplace(t.blobId, std::move(data)).first;
      }
      t.rawData = it->second;
    }
  }
  return true;
}

uint16_t readU16(const uint8_t* p) {
  uint16_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

uint32_t readU32(const uint8_t* p) {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

uint64_t readU64(const uint8_t* p) {
  uint64_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

void writeU32(uint8_t* p, uint32_t v) {
  std::memcpy(p, &v, sizeof(v));
}

// Rewrites the stored VTCM window size (A, B, S, O, F fields) from the compiled
// VTCM size to targetMb while keeping size_for_tiling unchanged (exact low4 parity).
bool patchVtcmBinary(std::vector<uint8_t>& bin, uint32_t targetMb) {
  if (targetMb < 1 || targetMb > 8) {
    std::fprintf(stderr, "FAIL: patchVtcmBinary invalid targetMb=%u\n", targetMb);
    return false;
  }
  static constexpr uint32_t kMib = 1u << 20;
  static const uint8_t kMagic[8] = {0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x03};
  if (bin.size() < 0x40 || std::memcmp(bin.data(), kMagic, 8) != 0) {
    std::fprintf(stderr, "FAIL: patchVtcmBinary unexpected context binary magic\n");
    return false;
  }
  uint64_t metaSz = readU64(bin.data() + 0x10);
  uint64_t blobOff = readU64(bin.data() + 0x18);
  uint64_t blobSz = readU64(bin.data() + 0x20);
  if (blobOff + blobSz > bin.size() || blobOff < 0x28 + metaSz || (blobOff % 0x1000) != 0) {
    std::fprintf(stderr, "FAIL: patchVtcmBinary header mismatch\n");
    return false;
  }

  std::vector<std::pair<uint64_t, uint64_t>> graphs;
  for (uint64_t o = blobOff; o + 12 <= blobOff + blobSz; o += 0x1000) {
    if (bin[o + 10] == 'I' && bin[o + 11] == 'd') {
      uint16_t nw = readU16(bin.data() + o + 4);
      graphs.emplace_back(o, o + static_cast<uint64_t>(nw) * 4u);
    }
  }
  if (graphs.empty()) {
    std::fprintf(stderr, "FAIL: patchVtcmBinary found no serialized HTP graph\n");
    return false;
  }

  struct Field {
    char kind;
    uint64_t off;
    uint32_t len;
  };
  std::vector<Field> fields;
  std::vector<uint32_t> sizes;
  uint32_t detectedDspArch = 0;

  for (auto [g0, g1] : graphs) {
    uint64_t p = g0 + 8;
    std::vector<std::pair<uint64_t, uint16_t>> szRecs, opRecs;
    bool hasZz = false;
    while (p + 4 <= g1) {
      uint16_t nw = readU16(bin.data() + p);
      if (nw == 0) {
        std::fprintf(stderr, "FAIL: patchVtcmBinary zero-length record\n");
        return false;
      }
      if (bin[p + 2] == 'S' && bin[p + 3] == 'z') szRecs.emplace_back(p, nw);
      if (bin[p + 2] == 'O' && bin[p + 3] == 'p') opRecs.emplace_back(p, nw);
      if (bin[p + 2] == 'Z' && bin[p + 3] == 'z') hasZz = true;
      p += static_cast<uint64_t>(nw) * 4u;
    }
    if (p != g1 || !hasZz || szRecs.size() != 1 || opRecs.size() != 1 || szRecs[0].second < 5) {
      std::fprintf(stderr, "FAIL: patchVtcmBinary malformed graph records\n");
      return false;
    }
    uint64_t sp = szRecs[0].first;
    uint32_t szVal = readU32(bin.data() + sp + 8) * 256u;
    uint32_t archVal = readU32(bin.data() + sp + 16);
    if (detectedDspArch == 0) detectedDspArch = archVal;
    fields.push_back({'S', sp + 8, 4});
    sizes.push_back(szVal);

    uint64_t op = opRecs[0].first;
    uint64_t onw = opRecs[0].second;
    std::string_view txt(reinterpret_cast<const char*>(bin.data() + op + 4),
                         static_cast<size_t>(onw * 4u - 4u));
    size_t k = txt.find(";vtcm_size=");
    if (k == std::string_view::npos || txt.find(";vtcm_size=", k + 1) != std::string_view::npos) {
      std::fprintf(stderr, "FAIL: patchVtcmBinary expected one vtcm_size= option\n");
      return false;
    }
    size_t v0 = k + std::strlen(";vtcm_size=");
    size_t v1 = txt.find(';', v0);
    if (v1 == std::string_view::npos || v1 == v0) return false;
    uint32_t oVal = static_cast<uint32_t>(std::strtoul(std::string(txt.substr(v0, v1 - v0)).c_str(), nullptr, 10));
    fields.push_back({'O', op + 4 + v0, static_cast<uint32_t>(v1 - v0)});
    sizes.push_back(oVal);
  }

  uint64_t last = graphs.back().second;
  uint64_t lastAligned = last - (last % 4u);
  std::vector<uint64_t> fpos;
  for (uint64_t o = lastAligned; o + 20 <= blobOff + blobSz; o += 4) {
    if (bin[o] == 0xfa && bin[o + 1] == 0x00 && bin[o + 2] == 0x00 && bin[o + 3] == 0xfa) {
      fpos.push_back(o);
    }
  }
  if (fpos.size() != 1) {
    std::fprintf(stderr, "FAIL: patchVtcmBinary expected 1 fa0000fa header, found %zu\n", fpos.size());
    return false;
  }
  fields.push_back({'F', fpos[0] + 8, 4});
  fields.push_back({'F', fpos[0] + 16, 4});
  sizes.push_back(readU32(bin.data() + fpos[0] + 8));
  sizes.push_back(readU32(bin.data() + fpos[0] + 16));

  uint32_t oldSize = sizes[0];
  for (uint32_t s : sizes) {
    if (s != oldSize) {
      std::fprintf(stderr, "FAIL: patchVtcmBinary size fields disagree (%u vs %u)\n", oldSize, s);
      return false;
    }
  }
  if (oldSize % kMib != 0 || oldSize < kMib || oldSize > 8u * kMib) {
    std::fprintf(stderr, "FAIL: patchVtcmBinary invalid stored size %u\n", oldSize);
    return false;
  }

  std::vector<uint64_t> aPos;
  for (uint64_t o = 0x28; o + 4 <= 0x28 + metaSz; o += 4) {
    if (readU32(bin.data() + o) == oldSize) aPos.push_back(o);
  }
  if (aPos.size() != 1) {
    std::fprintf(stderr, "FAIL: patchVtcmBinary expected 1 A field, found %zu\n", aPos.size());
    return false;
  }
  fields.push_back({'A', aPos[0], 4});

  std::vector<uint64_t> bPos;
  for (uint64_t o = blobOff; o + 8 <= graphs[0].first; o += 4) {
    if (readU32(bin.data() + o) == detectedDspArch && readU32(bin.data() + o + 4) == oldSize) {
      bPos.push_back(o + 4);
    }
  }
  if (bPos.size() != 2) {
    std::fprintf(stderr, "FAIL: patchVtcmBinary expected 2 B fields (arch=%u), found %zu\n",
                 detectedDspArch, bPos.size());
    return false;
  }
  fields.push_back({'B', bPos[0], 4});
  fields.push_back({'B', bPos[1], 4});

  uint32_t newSize = targetMb * kMib;
  std::string newAscii = std::to_string(newSize);
  for (const auto& f : fields) {
    if (f.kind == 'O') {
      if (newAscii.size() != f.len) {
        std::fprintf(stderr, "FAIL: patchVtcmBinary ascii len mismatch (%zu != %u)\n",
                     newAscii.size(), f.len);
        return false;
      }
      std::memcpy(bin.data() + f.off, newAscii.data(), f.len);
    } else if (f.kind == 'S') {
      writeU32(bin.data() + f.off, newSize / 256u);
    } else {
      writeU32(bin.data() + f.off, newSize);
    }
  }
  return true;
}

bool writeFileAtomic(const std::string& outPath, const void* data, size_t size) {
  std::string tmpPath = outPath + ".tmp." + std::to_string(static_cast<long>(getpid()));
  int fd = ::open(tmpPath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) {
    std::fprintf(stderr, "FAIL: open(%s): %s\n", tmpPath.c_str(), std::strerror(errno));
    return false;
  }
  const uint8_t* ptr = static_cast<const uint8_t*>(data);
  size_t off = 0;
  while (off < size) {
    ssize_t w = ::write(fd, ptr + off, size - off);
    if (w < 0) {
      if (errno == EINTR) continue;
      std::fprintf(stderr, "FAIL: write(%s): %s\n", tmpPath.c_str(), std::strerror(errno));
      ::close(fd);
      ::unlink(tmpPath.c_str());
      return false;
    }
    off += static_cast<size_t>(w);
  }
  ::fsync(fd);
  ::close(fd);
  if (::rename(tmpPath.c_str(), outPath.c_str()) != 0) {
    std::fprintf(stderr, "FAIL: rename(%s -> %s): %s\n",
                 tmpPath.c_str(), outPath.c_str(), std::strerror(errno));
    ::unlink(tmpPath.c_str());
    return false;
  }
  return true;
}

int detectHtpArch(const QnnInterface_ImplV2_36_t& qnn, Qnn_LogHandle_t logger) {
  if (!qnn.deviceGetPlatformInfo) return 0;
  const QnnDevice_PlatformInfo_t* pi = nullptr;
  if (qnn.deviceGetPlatformInfo(logger, &pi) != QNN_SUCCESS || !pi ||
      pi->version != QNN_DEVICE_PLATFORM_INFO_VERSION_1) {
    return 0;
  }
  int arch = 0;
  for (uint32_t i = 0; i < pi->v1.numHwDevices; ++i) {
    if (pi->v1.hwDevices[i].version == QNN_DEVICE_HARDWARE_DEVICE_INFO_VERSION_1 &&
        pi->v1.hwDevices[i].v1.deviceInfoExtension) {
      const auto* ext = reinterpret_cast<const QnnHtpDevice_DeviceInfoExtension_t*>(
          pi->v1.hwDevices[i].v1.deviceInfoExtension);
      if (ext->devType == QNN_HTP_DEVICE_TYPE_ON_CHIP &&
          ext->onChipDevice.arch != QNN_HTP_DEVICE_ARCH_NONE &&
          ext->onChipDevice.arch != QNN_HTP_DEVICE_ARCH_UNKNOWN) {
        arch = static_cast<int>(ext->onChipDevice.arch);
        break;
      }
    }
  }
  if (qnn.deviceFreePlatformInfo) qnn.deviceFreePlatformInfo(logger, pi);
  return arch;
}

uint32_t canonicalSocForArch(int arch) {
  switch (arch) {
    case 73: return 43;  // SM8550
    case 75: return 57;  // SM8650
    case 79: return 69;  // SM8750
    case 81: return 87;  // SM8850
    default: return 0;
  }
}

void printUsage(const char* prog) {
  std::fprintf(stderr,
               "Usage:\n"
               "  %s --wpack <pack.wpack> --list\n"
               "  %s --wpack <pack.wpack> --graph <entry> --out <out.bin> "
               "[--lib <libQnnHtp.so>] [--vtcm <MB>] [--patch-vtcm-mb <MB>] "
               "[--opt <level>] [--hvx-threads <N>] [--param-p <N>] [--soc-model <id>] "
               "[--prepare-only <1|0>] [--verbose]\n",
               prog, prog);
}

}  // namespace

int main(int argc, char** argv) {
  std::string wpackPath;
  std::string graphEntry;
  std::string outPath;
  std::string libPath = "libQnnHtp.so";
  bool listOnly = false;
  int vtcmOverride = -1;
  int patchVtcmMb = -1;
  int optOverride = -1;
  int hvxOverride = -1;
  int pOverride = -1;
  int socModelOverride = 0;
  bool prepareOnly = true;
  bool verbose = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto needNext = [&](const char* flag) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing value for %s\n", flag);
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--wpack") wpackPath = needNext("--wpack");
    else if (a == "--graph") graphEntry = needNext("--graph");
    else if (a == "--out") outPath = needNext("--out");
    else if (a == "--lib") libPath = needNext("--lib");
    else if (a == "--list") listOnly = true;
    else if (a == "--vtcm") vtcmOverride = std::atoi(needNext("--vtcm"));
    else if (a == "--patch-vtcm-mb") patchVtcmMb = std::atoi(needNext("--patch-vtcm-mb"));
    else if (a == "--opt") optOverride = std::atoi(needNext("--opt"));
    else if (a == "--hvx-threads") hvxOverride = std::atoi(needNext("--hvx-threads"));
    else if (a == "--param-p") pOverride = std::atoi(needNext("--param-p"));
    else if (a == "--soc-model") socModelOverride = std::atoi(needNext("--soc-model"));
    else if (a == "--prepare-only") prepareOnly = (std::atoi(needNext("--prepare-only")) != 0);
    else if (a == "--verbose") verbose = true;
    else {
      std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
      printUsage(argv[0]);
      return 2;
    }
  }

  if (wpackPath.empty() || (!listOnly && (graphEntry.empty() || outPath.empty()))) {
    printUsage(argv[0]);
    return 2;
  }

  auto tStart = std::chrono::steady_clock::now();

  std::ifstream wf(wpackPath, std::ios::binary);
  if (!wf) {
    std::fprintf(stderr, "FAIL: cannot open wpack %s\n", wpackPath.c_str());
    return 1;
  }

  std::vector<BlobMeta> blobs;
  std::vector<EntryMeta> entries;
  if (!readVwp2Index(wf, blobs, entries)) {
    std::fprintf(stderr, "FAIL: failed reading VWP2 index from %s\n", wpackPath.c_str());
    return 1;
  }

  if (listOnly) {
    for (const auto& em : entries) {
      std::printf("%s subgraphs=%u opt=%u vtcm=%u hvx=%u p=%u\n",
                  em.name.c_str(), em.numSubgraphs, em.defaultOpt, em.defaultVtcmMb, em.defaultHvxThreads, em.defaultP);
    }
    return 0;
  }

  const EntryMeta* target = nullptr;
  for (const auto& em : entries) {
    if (em.name == graphEntry) {
      target = &em;
      break;
    }
  }
  if (!target) {
    std::fprintf(stderr, "FAIL: entry '%s' not found in %s\n", graphEntry.c_str(), wpackPath.c_str());
    return 1;
  }

  uint32_t optLevel = optOverride >= 0 ? static_cast<uint32_t>(optOverride) : target->defaultOpt;
  uint32_t vtcmMb = vtcmOverride > 0 ? static_cast<uint32_t>(vtcmOverride) : target->defaultVtcmMb;
  uint64_t hvxThreads = hvxOverride >= 0 ? static_cast<uint64_t>(hvxOverride) : target->defaultHvxThreads;
  uint32_t pVal = pOverride >= 0 ? static_cast<uint32_t>(pOverride) : target->defaultP;

  std::vector<SubgraphRec> subgraphs;
  if (!loadEntryPayload(wf, blobs, *target, subgraphs)) {
    std::fprintf(stderr, "FAIL: failed loading entry payload for %s\n", graphEntry.c_str());
    return 1;
  }

  void* h = dlopen(libPath.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    std::fprintf(stderr, "FAIL: dlopen(%s): %s\n", libPath.c_str(), dlerror());
    return 1;
  }

  using GetProvidersFn = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
  auto getProviders = reinterpret_cast<GetProvidersFn>(dlsym(h, "QnnInterface_getProviders"));
  if (!getProviders) {
    std::fprintf(stderr, "FAIL: missing QnnInterface_getProviders: %s\n", dlerror());
    return 1;
  }

  const QnnInterface_t** providers = nullptr;
  uint32_t numProviders = 0;
  Qnn_ErrorHandle_t err = getProviders(&providers, &numProviders);
  if (err != QNN_SUCCESS || !providers || numProviders == 0) {
    std::fprintf(stderr, "FAIL: QnnInterface_getProviders err=%" PRIu64 " count=%u\n",
                 static_cast<uint64_t>(err), numProviders);
    return 1;
  }

  const QnnInterface_t* chosen = providers[0];
  for (uint32_t i = 0; i < numProviders; ++i) {
    if (providers[i]->apiVersion.coreApiVersion.major == QNN_API_VERSION_MAJOR) {
      chosen = providers[i];
      break;
    }
  }
  const auto& qnn = chosen->QNN_INTERFACE_VER_NAME;

  Qnn_LogHandle_t logger = nullptr;
  if (qnn.logCreate) {
    qnn.logCreate(qnnLogCallback, verbose ? QNN_LOG_LEVEL_INFO : QNN_LOG_LEVEL_WARN, &logger);
  }

  Qnn_BackendHandle_t backend = nullptr;
  err = qnn.backendCreate(logger, nullptr, &backend);
  if (err != QNN_SUCCESS) {
    std::fprintf(stderr, "FAIL: backendCreate err=%" PRIu64 "\n", static_cast<uint64_t>(err));
    return 1;
  }

  int detectedArch = detectHtpArch(qnn, logger);
  uint32_t targetSoc = socModelOverride > 0 ? static_cast<uint32_t>(socModelOverride) : 0u;
  (void)canonicalSocForArch;

  Qnn_DeviceHandle_t device = nullptr;
  if (qnn.deviceCreate) {
    Qnn_ErrorHandle_t derr = QNN_SUCCESS;
    if (targetSoc > 0) {
      QnnHtpDevice_CustomConfig_t devSocCfg{};
      devSocCfg.option = QNN_HTP_DEVICE_CONFIG_OPTION_SOC;
      devSocCfg.socModel = targetSoc;
      QnnDevice_Config_t devCfg{};
      devCfg.option = QNN_DEVICE_CONFIG_OPTION_CUSTOM;
      devCfg.customConfig = &devSocCfg;
      const QnnDevice_Config_t* devCfgList[] = {&devCfg, nullptr};
      derr = qnn.deviceCreate(logger, devCfgList, &device);
      if (derr != QNN_SUCCESS) {
        std::fprintf(stderr, "WARN: deviceCreate(soc=%u) err=%" PRIu64 ", falling back to default device\n",
                     targetSoc, static_cast<uint64_t>(derr));
        device = nullptr;
        targetSoc = 0;
        derr = qnn.deviceCreate(logger, nullptr, &device);
      }
    } else {
      derr = qnn.deviceCreate(logger, nullptr, &device);
    }
    if (derr != QNN_SUCCESS) {
      std::fprintf(stderr, "WARN: deviceCreate(default) err=%" PRIu64 "\n", static_cast<uint64_t>(derr));
      device = nullptr;
    }
  }
  if (detectedArch == 0) {
    detectedArch = detectHtpArch(qnn, logger);
  }

  QnnHtpContext_CustomConfig_t htpCtxCfg{};
  htpCtxCfg.option = QNN_HTP_CONTEXT_CONFIG_OPTION_PREPARE_ONLY;
  htpCtxCfg.isPrepareOnly = true;

  QnnContext_Config_t ctxCfg{};
  ctxCfg.option = QNN_CONTEXT_CONFIG_OPTION_CUSTOM;
  ctxCfg.customConfig = &htpCtxCfg;
  const void* ctxCfgList[] = {&ctxCfg, nullptr};

  Qnn_ContextHandle_t context = nullptr;
  err = qnn.contextCreate(backend, device, prepareOnly ? ctxCfgList : nullptr, &context);
  if (err != QNN_SUCCESS) {
    std::fprintf(stderr, "FAIL: contextCreate err=%" PRIu64 "\n", static_cast<uint64_t>(err));
    return 1;
  }

  QnnHtpGraph_CustomConfig_t gOptCfg{};
  gOptCfg.option = QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION;
  gOptCfg.optimizationOption.type = QNN_HTP_GRAPH_OPTIMIZATION_TYPE_FINALIZE_OPTIMIZATION_FLAG;
  gOptCfg.optimizationOption.floatValue = static_cast<float>(optLevel);

  QnnHtpGraph_CustomConfig_t gVtcmCfg{};
  gVtcmCfg.option = QNN_HTP_GRAPH_CONFIG_OPTION_VTCM_SIZE;
  gVtcmCfg.vtcmSizeInMB = vtcmMb;

  QnnHtpGraph_CustomConfig_t gHvxCfg{};
  gHvxCfg.option = QNN_HTP_GRAPH_CONFIG_OPTION_NUM_HVX_THREADS;
  gHvxCfg.numHvxThreads = hvxThreads;

  QnnHtpGraph_CustomConfig_t gPCfg{};
  gPCfg.option = QNN_HTP_GRAPH_CONFIG_OPTION_FINALIZE_CONFIG;
  gPCfg.finalizeConfig.key = "P";
  gPCfg.finalizeConfig.value.dataType = QNN_DATATYPE_INT_32;
  gPCfg.finalizeConfig.value.int32Value = static_cast<int32_t>(pVal);

  QnnGraph_Config_t gc0{QNN_GRAPH_CONFIG_OPTION_CUSTOM, {&gOptCfg}};
  QnnGraph_Config_t gc1{QNN_GRAPH_CONFIG_OPTION_CUSTOM, {&gVtcmCfg}};
  QnnGraph_Config_t gc2{QNN_GRAPH_CONFIG_OPTION_CUSTOM, {&gHvxCfg}};
  QnnGraph_Config_t gc3{QNN_GRAPH_CONFIG_OPTION_CUSTOM, {&gPCfg}};
  std::vector<const QnnGraph_Config_t*> graphCfgList{&gc0, &gc1, &gc2};
  if (pVal > 0) graphCfgList.push_back(&gc3);
  graphCfgList.push_back(nullptr);
  uint32_t effectiveP = pVal;

  double totalFinMs = 0.0;

  for (auto& sg : subgraphs) {
    Qnn_GraphHandle_t graph = nullptr;
    err = qnn.graphCreate(context, sg.graphName.c_str(), graphCfgList.data(), &graph);
    if (err != QNN_SUCCESS && effectiveP > 0 &&
        QNN_GET_ERROR_CODE(err) == QNN_COMMON_ERROR_NOT_SUPPORTED) {
      std::fprintf(stderr, "NOTE: FINALIZE_CONFIG(P=%u) unsupported by runtime, continuing without P\n",
                   effectiveP);
      effectiveP = 0;
      graphCfgList = {&gc0, &gc1, &gc2, nullptr};
      err = qnn.graphCreate(context, sg.graphName.c_str(), graphCfgList.data(), &graph);
    }
    if (err != QNN_SUCCESS) {
      std::fprintf(stderr, "FAIL: graphCreate(%s) err=%" PRIu64 "\n",
                   sg.graphName.c_str(), static_cast<uint64_t>(err));
      return 1;
    }

    for (auto& wt : sg.tensors) {
      Qnn_Tensor_t qt{};
      qt.version = QNN_TENSOR_VERSION_2;
      qt.v2.id = 0;
      qt.v2.name = wt.name.c_str();
      qt.v2.type = wt.type;
      qt.v2.dataFormat = wt.dataFormat;
      qt.v2.dataType = wt.dataType;
      qt.v2.rank = static_cast<uint32_t>(wt.dims.size());
      qt.v2.dimensions = wt.dims.empty() ? nullptr : wt.dims.data();
      qt.v2.memType = QNN_TENSORMEMTYPE_RAW;
      qt.v2.sparseParams.type = QNN_SPARSE_LAYOUT_UNDEFINED;

      if (wt.quantEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
        qt.v2.quantizeParams.encodingDefinition = QNN_DEFINITION_DEFINED;
        qt.v2.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
        qt.v2.quantizeParams.scaleOffsetEncoding.scale = wt.scale;
        qt.v2.quantizeParams.scaleOffsetEncoding.offset = wt.offset;
      } else if (wt.quantEncoding == QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET) {
        qt.v2.quantizeParams.encodingDefinition = QNN_DEFINITION_DEFINED;
        qt.v2.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET;
        qt.v2.quantizeParams.axisScaleOffsetEncoding.axis = wt.axis;
        qt.v2.quantizeParams.axisScaleOffsetEncoding.numScaleOffsets =
            static_cast<uint32_t>(wt.scaleOffsets.size());
        qt.v2.quantizeParams.axisScaleOffsetEncoding.scaleOffset =
            wt.scaleOffsets.empty() ? nullptr : wt.scaleOffsets.data();
      } else {
        qt.v2.quantizeParams.encodingDefinition = QNN_DEFINITION_UNDEFINED;
        qt.v2.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_UNDEFINED;
      }

      if (wt.type == QNN_TENSOR_TYPE_STATIC) {
        qt.v2.clientBuf.data = wt.rawData.data();
        qt.v2.clientBuf.dataSize = static_cast<uint32_t>(wt.rawData.size());
      } else {
        qt.v2.clientBuf.data = nullptr;
        qt.v2.clientBuf.dataSize = 0;
      }

      err = qnn.tensorCreateGraphTensor(graph, &qt);
      if (err != QNN_SUCCESS) {
        std::fprintf(stderr, "FAIL: tensorCreateGraphTensor(%s:%s) err=%" PRIu64 "\n",
                     sg.graphName.c_str(), wt.name.c_str(), static_cast<uint64_t>(err));
        return 1;
      }
      wt.qnn = qt;
    }

    for (auto& wn : sg.nodes) {
      std::vector<Qnn_Tensor_t> inT(wn.inputIds.size());
      for (size_t k = 0; k < wn.inputIds.size(); ++k) inT[k] = sg.tensors[wn.inputIds[k]].qnn;
      std::vector<Qnn_Tensor_t> outT(wn.outputIds.size());
      for (size_t k = 0; k < wn.outputIds.size(); ++k) outT[k] = sg.tensors[wn.outputIds[k]].qnn;

      std::vector<Qnn_Param_t> params;
      params.reserve(wn.scalarParams.size() + wn.tensorParams.size());
      for (auto& sp : wn.scalarParams) {
        Qnn_Param_t p{};
        p.paramType = QNN_PARAMTYPE_SCALAR;
        p.name = sp.name.c_str();
        p.scalarParam.dataType = sp.dataType;
        if (sp.dataType == QNN_DATATYPE_STRING) {
          p.scalarParam.stringValue = sp.strVal.c_str();
        } else if (sp.dataType == QNN_DATATYPE_FLOAT_32) {
          uint32_t fbits = static_cast<uint32_t>(sp.val & 0xFFFFFFFFu);
          std::memcpy(&p.scalarParam.floatValue, &fbits, sizeof(float));
        } else if (sp.dataType == QNN_DATATYPE_UINT_32) {
          p.scalarParam.uint32Value = static_cast<uint32_t>(sp.val);
        } else if (sp.dataType == QNN_DATATYPE_INT_32) {
          p.scalarParam.int32Value = static_cast<int32_t>(sp.val);
        } else if (sp.dataType == QNN_DATATYPE_BOOL_8) {
          p.scalarParam.bool8Value = static_cast<uint8_t>(sp.val);
        } else {
          p.scalarParam.uint64Value = sp.val;
        }
        params.push_back(p);
      }

      for (auto& tp : wn.tensorParams) {
        Qnn_Param_t p{};
        p.paramType = QNN_PARAMTYPE_TENSOR;
        p.name = tp.paramName.c_str();
        p.tensorParam.version = QNN_TENSOR_VERSION_2;
        p.tensorParam.v2.id = 0;
        p.tensorParam.v2.name = tp.tensorName.c_str();
        p.tensorParam.v2.type = QNN_TENSOR_TYPE_STATIC;
        p.tensorParam.v2.dataFormat = QNN_TENSOR_DATA_FORMAT_DENSE;
        p.tensorParam.v2.dataType = tp.dataType;
        p.tensorParam.v2.quantizeParams.encodingDefinition = QNN_DEFINITION_UNDEFINED;
        p.tensorParam.v2.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_UNDEFINED;
        p.tensorParam.v2.rank = static_cast<uint32_t>(tp.dims.size());
        p.tensorParam.v2.dimensions = tp.dims.empty() ? nullptr : tp.dims.data();
        p.tensorParam.v2.memType = QNN_TENSORMEMTYPE_RAW;
        p.tensorParam.v2.sparseParams.type = QNN_SPARSE_LAYOUT_UNDEFINED;
        p.tensorParam.v2.clientBuf.data = tp.data.data();
        p.tensorParam.v2.clientBuf.dataSize = static_cast<uint32_t>(tp.data.size());

        err = qnn.tensorCreateGraphTensor(graph, &p.tensorParam);
        if (err != QNN_SUCCESS) {
          std::fprintf(stderr, "FAIL: tensorCreateGraphTensor(param %s:%s) err=%" PRIu64 "\n",
                       wn.name.c_str(), tp.tensorName.c_str(), static_cast<uint64_t>(err));
          return 1;
        }
        params.push_back(p);
      }

      Qnn_OpConfig_t op{};
      op.version = QNN_OPCONFIG_VERSION_1;
      op.v1.name = wn.name.c_str();
      op.v1.packageName = wn.packageName.c_str();
      op.v1.typeName = wn.opType.c_str();
      op.v1.numOfParams = static_cast<uint32_t>(params.size());
      op.v1.params = params.empty() ? nullptr : params.data();
      op.v1.numOfInputs = static_cast<uint32_t>(inT.size());
      op.v1.inputTensors = inT.empty() ? nullptr : inT.data();
      op.v1.numOfOutputs = static_cast<uint32_t>(outT.size());
      op.v1.outputTensors = outT.empty() ? nullptr : outT.data();

      err = qnn.graphAddNode(graph, op);
      if (err != QNN_SUCCESS) {
        std::fprintf(stderr, "FAIL: graphAddNode(%s:%s) err=%" PRIu64 "\n",
                     wn.name.c_str(), wn.opType.c_str(), static_cast<uint64_t>(err));
        return 1;
      }
    }

    auto tFin0 = std::chrono::steady_clock::now();
    err = qnn.graphFinalize(graph, nullptr, nullptr);
    auto tFin1 = std::chrono::steady_clock::now();
    if (err != QNN_SUCCESS) {
      std::fprintf(stderr, "FAIL: graphFinalize(%s) err=%" PRIu64 "\n",
                   sg.graphName.c_str(), static_cast<uint64_t>(err));
      return 1;
    }
    totalFinMs += std::chrono::duration<double, std::milli>(tFin1 - tFin0).count();
  }

  Qnn_ContextBinarySize_t binSize = 0;
  err = qnn.contextGetBinarySize(context, &binSize);
  if (err != QNN_SUCCESS || binSize == 0) {
    std::fprintf(stderr, "FAIL: contextGetBinarySize err=%" PRIu64 " sz=%" PRIu64 "\n",
                 static_cast<uint64_t>(err), static_cast<uint64_t>(binSize));
    return 1;
  }

  std::vector<uint8_t> bin(static_cast<size_t>(binSize));
  Qnn_ContextBinarySize_t writtenSize = 0;
  err = qnn.contextGetBinary(context, bin.data(), binSize, &writtenSize);
  if (err != QNN_SUCCESS) {
    std::fprintf(stderr, "FAIL: contextGetBinary err=%" PRIu64 "\n", static_cast<uint64_t>(err));
    return 1;
  }
  bin.resize(static_cast<size_t>(writtenSize));

  if (patchVtcmMb > 0 && static_cast<uint32_t>(patchVtcmMb) != vtcmMb) {
    if (!patchVtcmBinary(bin, static_cast<uint32_t>(patchVtcmMb))) {
      return 1;
    }
  }

  if (!writeFileAtomic(outPath, bin.data(), bin.size())) {
    return 1;
  }

  auto tEnd = std::chrono::steady_clock::now();
  double totalMs = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
  long hwmKb = readProcStatusKb("VmHWM");

  std::printf("COMPILE_OK graph=%s subgraphs=%u arch=v%d soc=%u vtcm=%u patched_vtcm=%d opt=%u p=%u "
              "finalize_ms=%.1f total_ms=%.1f bin_bytes=%zu vm_hwm_kb=%ld\n",
              graphEntry.c_str(), target->numSubgraphs, detectedArch, targetSoc, vtcmMb, patchVtcmMb, optLevel, effectiveP,
              totalFinMs, totalMs, bin.size(), hwmKb);

  if (qnn.contextFree) qnn.contextFree(context, nullptr);
  if (device && qnn.deviceFree) qnn.deviceFree(device);
  if (qnn.backendFree) qnn.backendFree(backend);
  if (logger && qnn.logFree) qnn.logFree(logger);
  return 0;
}
