// SPDX-License-Identifier: GPL-3.0-or-later WITH AdditionRef-Vela-Qualcomm-QNN-linking-exception
// Lightweight zero-weight-RAM VWP2 directory & entry index scanner for fsr4npud.
#pragma once

#include <dirent.h>
#include <sys/stat.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

struct Vwp2EntryInfo {
  std::string entryName;
  std::string wpackPath;
  std::string graphName;
  uint32_t defaultOpt = 3;
  uint32_t defaultVtcmMb = 8;
  uint32_t defaultHvxThreads = 4;
  uint32_t defaultP = 0;
  uint32_t numSubgraphs = 1;
  uint32_t nt = 0;
  uint64_t bytes[8] = {};
  uint64_t cacheTag = 0;
};

namespace vwp2_detail {

inline uint64_t fnvMix64(uint64_t h, const void* data, size_t n) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

template <typename T>
inline bool readVal(FILE* f, T& v) {
  return std::fread(&v, sizeof(T), 1, f) == 1;
}

inline bool skipBytes(FILE* f, uint64_t n) {
  if (n == 0) return true;
  return ::fseeko(f, static_cast<off_t>(n), SEEK_CUR) == 0;
}

inline bool readStr(FILE* f, std::string& out) {
  uint32_t len = 0;
  if (!readVal(f, len) || len > (1u << 24)) return false;
  out.resize(len);
  return len == 0 || std::fread(out.data(), 1, len, f) == len;
}

inline bool skipStr(FILE* f) {
  uint32_t len = 0;
  if (!readVal(f, len) || len > (1u << 24)) return false;
  return skipBytes(f, len);
}

inline uint64_t dtypeByteSize(uint32_t dt) {
  const uint32_t x = dt & 0xffu;
  const uint32_t bits = ((x >> 4) & 0xfu) * 10u + (x & 0xfu);
  return bits >= 8u ? static_cast<uint64_t>(bits / 8u) : 1ULL;
}

struct IoTensor {
  std::string name;
  uint32_t type = 0;
  uint64_t bytes = 0;
};

inline bool scanSubgraph(FILE* f,
                         bool collectIo,
                         const std::vector<uint64_t>& blobSizes,
                         std::string& outGraphName,
                         std::vector<IoTensor>& outIns,
                         std::vector<IoTensor>& outOuts,
                         uint64_t& tagHash) {
  constexpr uint32_t kTypeIn = 0;
  constexpr uint32_t kTypeOut = 1;
  constexpr uint32_t kQScaleOffset = 0;
  constexpr uint32_t kQAxisScaleOffset = 1;
  constexpr uint32_t kDtString = 0x0608u;

  std::string gname;
  uint32_t nT = 0, nN = 0;
  if (!readStr(f, gname) || !readVal(f, nT) || !readVal(f, nN)) return false;
  tagHash = fnvMix64(tagHash, gname.data(), gname.size());
  tagHash = fnvMix64(tagHash, &nT, sizeof(nT));
  tagHash = fnvMix64(tagHash, &nN, sizeof(nN));
  if (collectIo) outGraphName = gname;

  std::string tname;
  for (uint32_t i = 0; i < nT; ++i) {
    uint32_t ttype = 0, dfmt = 0, dtype = 0, rank = 0;
    if (!readStr(f, tname) || !readVal(f, ttype) || !readVal(f, dfmt) ||
        !readVal(f, dtype) || !readVal(f, rank) || rank > 32u) {
      return false;
    }
    uint64_t nElems = 1;
    for (uint32_t d = 0; d < rank; ++d) {
      uint32_t dim = 0;
      if (!readVal(f, dim)) return false;
      nElems *= dim;
      tagHash = fnvMix64(tagHash, &dim, sizeof(dim));
    }
    tagHash = fnvMix64(tagHash, &ttype, sizeof(ttype));
    tagHash = fnvMix64(tagHash, &dtype, sizeof(dtype));

    uint32_t qenc = 0;
    if (!readVal(f, qenc)) return false;
    if (qenc == kQScaleOffset) {
      if (!skipBytes(f, 8)) return false;
    } else if (qenc == kQAxisScaleOffset) {
      int32_t axis = 0;
      uint32_t nSo = 0;
      if (!readVal(f, axis) || !readVal(f, nSo) || !skipBytes(f, static_cast<uint64_t>(nSo) * 8ULL)) {
        return false;
      }
    }
    int32_t blobId = -1;
    if (!readVal(f, blobId)) return false;
    if (blobId >= 0 && static_cast<size_t>(blobId) < blobSizes.size()) {
      tagHash = fnvMix64(tagHash, &blobSizes[static_cast<size_t>(blobId)], sizeof(uint64_t));
    }

    if (collectIo && (ttype == kTypeIn || ttype == kTypeOut)) {
      IoTensor iot;
      iot.name = tname;
      iot.type = ttype;
      iot.bytes = nElems * dtypeByteSize(dtype);
      if (ttype == kTypeIn) outIns.push_back(iot);
      else outOuts.push_back(iot);
    }
  }

  for (uint32_t i = 0; i < nN; ++i) {
    uint32_t nIn = 0, nOut = 0, nSc = 0, nTp = 0;
    if (!skipStr(f) || !skipStr(f) || !skipStr(f) ||
        !readVal(f, nIn) || !readVal(f, nOut) ||
        !skipBytes(f, (static_cast<uint64_t>(nIn) + nOut) * 4ULL) ||
        !readVal(f, nSc) || !readVal(f, nTp)) {
      return false;
    }
    for (uint32_t k = 0; k < nSc; ++k) {
      uint32_t dt = 0;
      if (!skipStr(f) || !readVal(f, dt)) return false;
      if (dt == kDtString) {
        if (!skipStr(f)) return false;
      } else {
        if (!skipBytes(f, 8)) return false;
      }
    }
    for (uint32_t k = 0; k < nTp; ++k) {
      uint32_t dt = 0, rank = 0, blen = 0;
      if (!skipStr(f) || !skipStr(f) || !readVal(f, dt) || !readVal(f, rank) ||
          !skipBytes(f, static_cast<uint64_t>(rank) * 4ULL) || !readVal(f, blen) || !skipBytes(f, blen)) {
        return false;
      }
    }
  }
  return true;
}

}  // namespace vwp2_detail

inline bool scanVwp2File(const std::string& path, std::vector<Vwp2EntryInfo>& out) {
  using namespace vwp2_detail;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;

  struct stat st{};
  if (::fstat(::fileno(f), &st) != 0) {
    std::fclose(f);
    return false;
  }
  const uint64_t fileBytes = static_cast<uint64_t>(st.st_size);

  char magic[4]{};
  uint32_t ver = 0, nBlobs = 0, nEntries = 0;
  if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "VWP2", 4) != 0 ||
      !readVal(f, ver) || ver != 2u || !readVal(f, nBlobs) || !readVal(f, nEntries)) {
    std::fclose(f);
    return false;
  }

  std::vector<uint64_t> blobSizes(nBlobs, 0);
  for (uint32_t i = 0; i < nBlobs; ++i) {
    uint8_t enc = 0;
    uint64_t rsz = 0;
    if (!readVal(f, enc) || !readVal(f, rsz)) {
      std::fclose(f);
      return false;
    }
    blobSizes[i] = rsz;
    if (enc == 1u) {
      uint8_t fill = 0;
      if (!readVal(f, fill)) {
        std::fclose(f);
        return false;
      }
    } else if (enc == 0u) {
      if (!skipBytes(f, rsz)) {
        std::fclose(f);
        return false;
      }
    } else {
      std::fclose(f);
      return false;
    }
  }

  for (uint32_t i = 0; i < nEntries; ++i) {
    Vwp2EntryInfo info;
    info.wpackPath = path;
    if (!readStr(f, info.entryName) || !readVal(f, info.defaultOpt) || !readVal(f, info.defaultVtcmMb) ||
        !readVal(f, info.defaultHvxThreads) || !readVal(f, info.defaultP) || !readVal(f, info.numSubgraphs) ||
        info.numSubgraphs == 0u) {
      std::fclose(f);
      return false;
    }

    uint64_t tag = 1469598103934665603ULL;
    tag = fnvMix64(tag, &fileBytes, sizeof(fileBytes));
    tag = fnvMix64(tag, info.entryName.data(), info.entryName.size());
    tag = fnvMix64(tag, &info.defaultOpt, sizeof(info.defaultOpt));
    tag = fnvMix64(tag, &info.defaultVtcmMb, sizeof(info.defaultVtcmMb));
    tag = fnvMix64(tag, &info.defaultHvxThreads, sizeof(info.defaultHvxThreads));
    tag = fnvMix64(tag, &info.defaultP, sizeof(info.defaultP));
    tag = fnvMix64(tag, &info.numSubgraphs, sizeof(info.numSubgraphs));

    std::vector<IoTensor> ins, outs;
    for (uint32_t s = 0; s < info.numSubgraphs; ++s) {
      std::string dummyName;
      std::vector<IoTensor> dummyIn, dummyOut;
      if (!scanSubgraph(f, s == 0u, blobSizes,
                        s == 0u ? info.graphName : dummyName,
                        s == 0u ? ins : dummyIn,
                        s == 0u ? outs : dummyOut,
                        tag)) {
        std::fclose(f);
        return false;
      }
    }

    if (ins.size() != 1u || outs.empty() || 1u + outs.size() > 8u) {
      std::fclose(f);
      return false;
    }
    info.nt = static_cast<uint32_t>(1u + outs.size());
    info.bytes[0] = ins[0].bytes;
    if (outs.size() == 2u) {
      const int iu = (outs[0].name == "p3u_o") ? 0 : 1;
      info.bytes[1] = outs[iu].bytes;
      info.bytes[2] = outs[1 - iu].bytes;
    } else {
      for (size_t k = 0; k < outs.size(); ++k) {
        info.bytes[1 + k] = outs[k].bytes;
      }
    }
    info.cacheTag = tag;
    out.push_back(std::move(info));
  }

  std::fclose(f);
  return true;
}

inline bool scanVwp2Dir(const std::string& dir, std::unordered_map<std::string, Vwp2EntryInfo>& byName) {
  DIR* d = ::opendir(dir.c_str());
  if (!d) return false;
  std::vector<std::string> files;
  while (struct dirent* ent = ::readdir(d)) {
    const std::string name = ent->d_name;
    if (name.size() > 6 && name.compare(name.size() - 6, 6, ".wpack") == 0) {
      files.push_back(dir + "/" + name);
    }
  }
  ::closedir(d);
  std::sort(files.begin(), files.end());

  std::vector<Vwp2EntryInfo> entries;
  bool anyOk = false;
  for (const auto& fpath : files) {
    entries.clear();
    if (scanVwp2File(fpath, entries)) {
      anyOk = true;
      for (auto& e : entries) {
        byName[e.entryName] = std::move(e);
      }
    }
  }
  return anyOk;
}
