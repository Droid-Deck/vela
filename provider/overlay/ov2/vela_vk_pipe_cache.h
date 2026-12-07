#pragma once
// Crash-safe shared disk-backed VkPipelineCache helper for Vela Vulkan layers,
// FSR 4 provider, and OptiScaler sgsr3 backends (POSIX aarch64 Linux + Win32/Wine).
//
// File layout: [24-byte VLPC Header] + [driver VkPipelineCache blob]
// Header validates magic, version, buildHash, payloadSize, and CRC32 before loading.
// Writes atomically via <path>.tmp.<pid> + fsync + rename (zero corruption on SIGKILL).

#include <vulkan/vulkan.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <direct.h>
#include <io.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace vela_pcache {

static constexpr uint32_t kMaxBlobBytes = 32u * 1024u * 1024u;
static constexpr uint32_t kHeaderVersion = 1u;

struct Header {
  char magic[4];       // "VLPC"
  uint32_t version;    // 1
  uint32_t headerSize; // 24
  uint32_t payloadSize;
  uint32_t payloadCrc32;
  uint32_t buildHash;
};
static_assert(sizeof(Header) == 24, "Header must be 24 bytes");

inline uint32_t crc32(const uint8_t* data, size_t len) {
  uint32_t c = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i) {
    c ^= data[i];
    for (int b = 0; b < 8; ++b) {
      c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
  }
  return ~c;
}

inline uint32_t fnv1a_step(uint32_t h, const void* data, size_t len) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < len; ++i) {
    h ^= p[i];
    h *= 16777619u;
  }
  return h;
}

inline uint32_t fnv1a_str(const char* s, uint32_t seed = 2166136261u) {
  return s ? fnv1a_step(seed, s, strlen(s)) : seed;
}

inline bool is_disabled() {
  const char* v = getenv("VELA_PIPE_CACHE");
  return v && v[0] == '0' && v[1] == '\0';
}

inline void mkdir_p(const std::string& dir) {
  if (dir.empty()) return;
  std::string cur;
  cur.reserve(dir.size());
  for (size_t i = 0; i < dir.size(); ++i) {
    char ch = dir[i];
    cur.push_back(ch);
    bool isSep = (ch == '/' || ch == '\\');
    bool atEnd = (i + 1 == dir.size());
    if ((isSep && cur.size() > 1) || atEnd) {
#ifdef _WIN32
      if (cur.size() == 2 && cur[1] == ':') continue;
      if (cur.size() == 3 && cur[1] == ':' && (cur[2] == '\\' || cur[2] == '/')) continue;
      _mkdir(cur.c_str());
#else
      mkdir(cur.c_str(), 0755);
#endif
    }
  }
}

inline std::string cache_dir() {
  if (const char* env = getenv("VELA_PIPE_CACHE_DIR")) {
    if (*env) return std::string(env);
  }
#ifdef _WIN32
  if (const char* xdg = getenv("XDG_CACHE_HOME")) {
    if (*xdg && xdg[0] == '/') return std::string("Z:") + xdg + "/vela/vk_pipe_cache";
    if (*xdg) return std::string(xdg) + "\\vela\\vk_pipe_cache";
  }
  if (const char* home = getenv("HOME")) {
    if (*home && home[0] == '/') return std::string("Z:") + home + "/.cache/vela/vk_pipe_cache";
  }
  if (const char* local = getenv("LOCALAPPDATA")) {
    if (*local) return std::string(local) + "\\vela\\vk_pipe_cache";
  }
  return "Z:\\tmp\\vela_vk_pipe_cache";
#else
  if (const char* xdg = getenv("XDG_CACHE_HOME")) {
    if (*xdg) return std::string(xdg) + "/vela/vk_pipe_cache";
  }
  if (const char* home = getenv("HOME")) {
    if (*home) return std::string(home) + "/.cache/vela/vk_pipe_cache";
  }
  return "/tmp/vela_vk_pipe_cache";
#endif
}

inline std::string make_path(const char* tag, const VkPhysicalDeviceProperties& props, uint32_t buildHash) {
  std::string dir = cache_dir();
  mkdir_p(dir);
  uint64_t uuidLo = 0;
  memcpy(&uuidLo, props.pipelineCacheUUID, sizeof(uuidLo));
  char fname[160];
  snprintf(fname, sizeof(fname), "%s_%04x_%04x_%08x_%016llx_%08x.bin",
           tag ? tag : "vela",
           (unsigned)props.vendorID,
           (unsigned)props.deviceID,
           (unsigned)props.driverVersion,
           (unsigned long long)uuidLo,
           (unsigned)buildHash);
#ifdef _WIN32
  const char sep = (dir.find('/') != std::string::npos && dir.find('\\') == std::string::npos) ? '/' : '\\';
#else
  const char sep = '/';
#endif
  if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') dir.push_back(sep);
  return dir + fname;
}

struct Fns {
  PFN_vkCreatePipelineCache create = nullptr;
  PFN_vkDestroyPipelineCache destroy = nullptr;
  PFN_vkGetPipelineCacheData getData = nullptr;
};

struct DiskCache {
  VkPipelineCache handle = VK_NULL_HANDLE;
  std::string path;
  uint32_t buildHash = 0;
  size_t loadedBytes = 0;
  size_t lastSavedBytes = 0;

  bool init(VkDevice dev, const Fns& fns, const char* tag,
            const VkPhysicalDeviceProperties& props, uint32_t bHash,
            VkPipelineCacheCreateFlags flags = 0) {
    if (!dev || !fns.create) return false;
    buildHash = bHash;
    loadedBytes = 0;
    lastSavedBytes = 0;

    std::vector<uint8_t> initBlob;
    if (!is_disabled()) {
      path = make_path(tag, props, bHash);
      if (FILE* f = fopen(path.c_str(), "rb")) {
        Header h{};
        if (fread(&h, 1, sizeof(h), f) == sizeof(h) &&
            memcmp(h.magic, "VLPC", 4) == 0 &&
            h.version == kHeaderVersion &&
            h.headerSize == sizeof(Header) &&
            h.buildHash == bHash &&
            h.payloadSize > 0 && h.payloadSize <= kMaxBlobBytes) {
          std::vector<uint8_t> buf(h.payloadSize);
          if (fread(buf.data(), 1, h.payloadSize, f) == h.payloadSize &&
              crc32(buf.data(), buf.size()) == h.payloadCrc32) {
            // Optional Vulkan 1.0 header sanity check (bytes 16..32 = vendor, device, uuid)
            bool vkHdrOk = true;
            if (buf.size() >= 32) {
              uint32_t vid = 0, did = 0;
              memcpy(&vid, buf.data() + 8, 4);
              memcpy(&did, buf.data() + 12, 4);
              if (vid != props.vendorID || did != props.deviceID ||
                  memcmp(buf.data() + 16, props.pipelineCacheUUID, VK_UUID_SIZE) != 0) {
                vkHdrOk = false;
              }
            }
            if (vkHdrOk) {
              initBlob.swap(buf);
              loadedBytes = initBlob.size();
              lastSavedBytes = loadedBytes;
            }
          }
        }
        fclose(f);
      }
    }

    VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    ci.flags = flags;
    ci.initialDataSize = initBlob.size();
    ci.pInitialData = initBlob.empty() ? nullptr : initBlob.data();
    VkResult vr = fns.create(dev, &ci, nullptr, &handle);
    if (vr != VK_SUCCESS && !initBlob.empty()) {
      ci.initialDataSize = 0;
      ci.pInitialData = nullptr;
      loadedBytes = 0;
      lastSavedBytes = 0;
      vr = fns.create(dev, &ci, nullptr, &handle);
    }
    return vr == VK_SUCCESS && handle != VK_NULL_HANDLE;
  }

  bool save(VkDevice dev, const Fns& fns, bool force = false) {
    if (!dev || !handle || !fns.getData || path.empty() || is_disabled()) return false;
    size_t sz = 0;
    if (fns.getData(dev, handle, &sz, nullptr) != VK_SUCCESS) return false;
    if (sz == 0 || sz > kMaxBlobBytes) return false;
    if (!force && sz <= lastSavedBytes) return true;

    std::vector<uint8_t> buf(sz);
    if (fns.getData(dev, handle, &sz, buf.data()) != VK_SUCCESS || sz == 0 || sz > kMaxBlobBytes) {
      return false;
    }
    buf.resize(sz);

    Header h{};
    memcpy(h.magic, "VLPC", 4);
    h.version = kHeaderVersion;
    h.headerSize = sizeof(Header);
    h.payloadSize = static_cast<uint32_t>(sz);
    h.payloadCrc32 = crc32(buf.data(), buf.size());
    h.buildHash = buildHash;

    char suffix[48];
#ifdef _WIN32
    snprintf(suffix, sizeof(suffix), ".tmp.%lu", (unsigned long)GetCurrentProcessId());
#else
    snprintf(suffix, sizeof(suffix), ".tmp.%ld", (long)getpid());
#endif
    std::string tmpPath = path + suffix;
    FILE* f = fopen(tmpPath.c_str(), "wb");
    if (!f) return false;
    bool ok = (fwrite(&h, 1, sizeof(h), f) == sizeof(h)) &&
              (fwrite(buf.data(), 1, buf.size(), f) == buf.size()) &&
              (fflush(f) == 0);
    if (ok) {
#ifdef _WIN32
      _commit(_fileno(f));
#else
      fsync(fileno(f));
#endif
    }
    fclose(f);
    if (!ok) {
      remove(tmpPath.c_str());
      return false;
    }
#ifdef _WIN32
    if (!MoveFileExA(tmpPath.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
      remove(tmpPath.c_str());
      return false;
    }
#else
    if (rename(tmpPath.c_str(), path.c_str()) != 0) {
      remove(tmpPath.c_str());
      return false;
    }
#endif
    lastSavedBytes = sz;
    return true;
  }

  void destroy(VkDevice dev, const Fns& fns, bool persist = true) {
    if (persist) save(dev, fns, false);
    if (dev && handle && fns.destroy) {
      fns.destroy(dev, handle, nullptr);
    }
    handle = VK_NULL_HANDLE;
  }
};

}  // namespace vela_pcache
