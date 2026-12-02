/* Prototype 1: Universal Any-Game Spatial Neural Upscaler Vulkan Swapchain Layer
 * Intercepts any Vulkan / DXVK / VKD3D game's swapchain (no engine hooks!),
 * lets the game render at half-res (960x540 for 1080p or 640x360 for 720p),
 * runs zero-copy Adreno pack_rgb8 -> Hexagon NPU QuickSRNet 2x -> Adreno unpack_rgb8 -> real swapchain! */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>
#include "fsr4npu.h"
#include "pack_rgb8_spv.h"
#include "pack_s2d4_spv.h"
#include "unpack_rgb8_spv.h"
#include "unpack_rgba8_spv.h"
#include "unpack_d2s2_spv.h"
#include "unpack_d2s3_spv.h"
#include "pack_tnpusr_flow_spv.h"
#include "decode_tnpusr_flow_spv.h"
#include "temporal_resolve_spv.h"
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <unistd.h>
#include <time.h>
#include <sys/prctl.h>
#include <sys/stat.h>

static double now_ms() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static std::mutex gLogMu;
static FILE* gLogFp = nullptr;
static bool gLogInit = false;
static std::string detectSteamAppId() {
  const char* keys[3] = {"STEAM_COMPAT_APP_ID", "SteamAppId", "SteamGameId"};
  for (int i = 0; i < 3; i++) {
    const char* v = getenv(keys[i]);
    if (!v || !v[0] || !strcmp(v, "0")) continue;
    bool digits = true;
    for (const char* p = v; *p; p++) {
      if (*p < '0' || *p > '9') { digits = false; break; }
    }
    if (!digits) continue;
    unsigned long long num = strtoull(v, nullptr, 10);
    if (num == 0) continue;
    if (i == 2 && num >= (1ULL << 32)) num >>= 32;
    if (num == 0) continue;
    return std::to_string(num);
  }
  return "";
}

static bool resolveSrLiveContext(std::string& outLivePath, bool& outImplicitStandby) {
  outLivePath.clear();
  outImplicitStandby = false;
  if (const char* dis = getenv("DISABLE_VELA_NPUSR"); dis && atoi(dis) != 0) return false;
  if (const char* lf = getenv("VELA_NPUSR_LIVE_FILE"); lf && lf[0]) {
    outLivePath = lf;
    return true;
  }
  if (const char* on = getenv("VELA_NPUSR"); on && atoi(on) != 0) {
    return true;
  }
  std::string aid = detectSteamAppId();
  if (aid.empty()) return false;
  outLivePath = "/tmp/vela-live/npusr-" + aid + ".ini";
  outImplicitStandby = true;
  return true;
}

static void logSr(const char* fmt, ...) {
  std::lock_guard<std::mutex> lk(gLogMu);
  if (!gLogInit) {
    gLogInit = true;
    const char* p = getenv("VELA_NPUSR_LOG_FILE");
    if (p && p[0]) {
      gLogFp = fopen(p, "a");
    } else {
      std::string aid = detectSteamAppId();
      if (!aid.empty()) {
        std::string autoLog = "/tmp/vela-live/npusr-" + aid + ".log";
        gLogFp = fopen(autoLog.c_str(), "a");
      }
    }
  }
  FILE* out = gLogFp ? gLogFp : stderr;
  fprintf(out, "[VELA_NPUSR] ");
  va_list ap; va_start(ap, fmt); vfprintf(out, fmt, ap); va_end(ap);
  fputc('\n', out);
  fflush(out);
}
#define LOGF(fmt, ...) logSr(fmt, ##__VA_ARGS__)

struct LiveCfg {
  std::string sr;
  std::string res;
  int preAA = -1; // -1 = unspecified, 0 = off, 1 = on
  int temporal = -1; // -1 = unspecified, 0 = off, 1 = on
  float temporalAlpha = -1.0f; // < 0 = unspecified
};

static std::string normalizeSrModel(const std::string& m) {
  if (m == "off" || m == "0" || m == "false") return "off";
  if (m == "cunny" || m == "1" || m == "on") return "cunny";
  if (m == "sesr" || m == "ultra") return "sesr";
  if (m == "qsr" || m == "performance" || m == "quality") return "qsr";
  return "";
}

static bool resolveRenderRes(const std::string& resSpec, uint32_t dispW, uint32_t dispH,
                             const std::string& rawSr, uint32_t& wantW, uint32_t& wantH) {
  if (dispW < 640 || dispH < 360 || dispW == 0xFFFFFFFFu || dispH == 0xFFFFFFFFu) return false;
  std::string r = resSpec;
  if (r.empty()) {
    const char* re = getenv("VELA_NPUSR_RES");
    if (re && re[0]) r = re;
  }
  if (r == "game" || r == "native" || r == "none") return false;
  uint32_t w = 0, h = 0;
  if (r == "480p")      { w = 854;  h = 480; }
  else if (r == "540p") { w = 960;  h = 540; }
  else if (r == "648p") { w = 1152; h = 648; }
  else if (r == "720p") { w = 1280; h = 720; }
  else if (!r.empty() && r != "auto") {
    unsigned pw = 0, ph = 0;
    if (sscanf(r.c_str(), "%ux%u", &pw, &ph) == 2 || sscanf(r.c_str(), "%uX%u", &pw, &ph) == 2) {
      w = pw; h = ph;
    }
  }
  if (w == 0 || h == 0) {
    bool want15x = (rawSr == "quality") || (getenv("VELA_NPUSR_15X") && atoi(getenv("VELA_NPUSR_15X")) != 0);
    if (dispW >= 1920 && dispH >= 1080) {
      w = want15x ? 1280 : 960;
      h = want15x ? 720  : 540;
    } else if (dispW >= 1280 && dispH >= 720 && !want15x) {
      w = 640;
      h = 360;
    } else {
      return false;
    }
  }
  if (w < 320 || h < 180 || w >= dispW || h >= dispH) return false;
  wantW = w;
  wantH = h;
  return true;
}

static LiveCfg readLiveCfg(const std::string& path) {
  LiveCfg cfg{};
  FILE* f = fopen(path.c_str(), "r");
  if (!f) return cfg;
  char buf[256];
  while (fgets(buf, sizeof(buf), f)) {
    char* p = buf;
    while (*p) {
      while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
      if (!*p) break;
      if (*p == '#') break;
      char* tok = p;
      while (*p && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') p++;
      size_t len = (size_t)(p - tok);
      if (len > 3 && strncmp(tok, "sr=", 3) == 0) {
        cfg.sr.assign(tok + 3, len - 3);
        if (cfg.sr == "0") cfg.sr = "off";
      } else if (len > 4 && strncmp(tok, "res=", 4) == 0) {
        cfg.res.assign(tok + 4, len - 4);
      } else if (len > 6 && strncmp(tok, "preaa=", 6) == 0) {
        std::string v(tok + 6, len - 6);
        if (v == "0" || v == "off" || v == "false") cfg.preAA = 0;
        else if (v == "1" || v == "on" || v == "true") cfg.preAA = 1;
      } else if (len > 9 && strncmp(tok, "temporal=", 9) == 0) {
        std::string v(tok + 9, len - 9);
        if (v == "0" || v == "off" || v == "false") cfg.temporal = 0;
        else if (v == "1" || v == "on" || v == "true") cfg.temporal = 1;
      } else if (len > 15 && strncmp(tok, "temporal_alpha=", 15) == 0) {
        std::string v(tok + 15, len - 15);
        char* endp = nullptr;
        float a = strtof(v.c_str(), &endp);
        if (endp != v.c_str()) {
          if (a < 0.05f) a = 0.05f;
          if (a > 1.0f) a = 1.0f;
          cfg.temporalAlpha = a;
        }
      }
    }
  }
  fclose(f);
  return cfg;
}

struct InstData {
  VkInstance inst;
  PFN_vkGetInstanceProcAddr gipa;
  PFN_vkDestroyInstance destroyInstance;
  PFN_vkGetPhysicalDeviceMemoryProperties getPhysMemProps;
  PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR getSurfCaps;
  PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR getSurfCaps2;
  PFN_vkGetPhysicalDeviceQueueFamilyProperties getQueueFamProps;
};

struct SwapState {
  VkSwapchainKHR sc = VK_NULL_HANDLE;
  VkSurfaceKHR surface = VK_NULL_HANDLE;
  bool isGamescopeUpscaled = false;
  VkFormat fmt = VK_FORMAT_B8G8R8A8_UNORM;
  uint32_t outW = 0, outH = 0, inW = 0, inH = 0;
  uint32_t netInW = 0, netInH = 0, netOutW = 0, netOutH = 0;
  bool isS2d4 = false;
  bool isD2s2 = false;
  bool isD2s3 = false;
  bool isRgba4 = false;
  int rcas = 1;
  bool canCopyOut = false;
  bool swapHasStorage = false;
  bool swapHasMutable = false;
  bool canDirectUnpack = false;
  int swapRB = 0;
  std::vector<VkImage> realImgs;
  std::vector<VkImageView> realViews;
  std::vector<VkImage> virtImgs;
  std::vector<VkDeviceMemory> virtMems;
  std::vector<VkImageView> virtViews;
  VkImage outTmpImg[2] = {};
  VkDeviceMemory outTmpMem[2] = {};
  VkImageView outTmpView[2] = {};
  VkSampler samp = VK_NULL_HANDLE;

  fsr4npu* npu = nullptr;
  int dmabufFd = -1;
  uint64_t npuTot = 0, npuOff[FSR4NPU_MAXT] = {}, npuBytes[FSR4NPU_MAXT] = {};
  bool hasPp2 = false;
  uint64_t inOff[2] = {}, outOff[2] = {};
  VkBuffer npuBuf = VK_NULL_HANDLE;
  VkDeviceMemory npuMem = VK_NULL_HANDLE;

  VkDescriptorPool dpool = VK_NULL_HANDLE;
  VkDescriptorSetLayout dslPack = VK_NULL_HANDLE, dslUnpack = VK_NULL_HANDLE;
  VkPipelineLayout plPack = VK_NULL_HANDLE, plUnpack = VK_NULL_HANDLE;
  VkPipeline pPack = VK_NULL_HANDLE, pUnpack = VK_NULL_HANDLE;
  std::vector<VkDescriptorSet> dsPack[2];
  VkDescriptorSet dsUnpack[2][2] = {};
  std::vector<VkDescriptorSet> dsUnpackDir[2];

  VkCommandPool cmdPool = VK_NULL_HANDLE;
  VkCommandBuffer cbPack[2] = {}, cbUnpack[2] = {};
  VkFence fencePack[2] = {}, fenceUnpack[2] = {};
  bool packInFlight[2] = {false, false};
  bool unpackInFlight[2] = {false, false};
  VkSemaphore semDone[2] = {};
  int parity = 0;
  int npuSlot = 0;

  uint64_t frames = 0;
  double sumPack = 0, sumNpu = 0, sumUnpack = 0;
  bool active = false;

  /* Live ON/OFF & live Performance<->Ultra hot-swap via VELA_NPUSR_LIVE_FILE */
  bool liveMode = false;
  std::string livePath;
  std::string statusPath;
  double lastStatusWrite = 0.0;
  uint64_t liveStamp = 0;
  double lastLivePoll = 0.0;
  bool srEnabled = true;
  std::string srModel = "cunny";
  bool wantUltra = false;
  int preAA = 0;
  std::string activeSock;

  /* Detect whether VELA_NPUFG is actively interpolating (so we overlap SR NPU with VBlank when FG is off!) */
  bool fgEnvPresent = false;
  std::string fgLivePath;
  uint64_t fgLiveStamp = 0;
  double fgLastPoll = 0.0;
  bool fgActive = false;

  /* 1-frame async background NPU worker (overlaps NPU SR 100% with game rendering!) */
  bool asyncSr = true;
  std::thread srWorker;
  std::mutex srMu;
  std::condition_variable srCv;
  bool srStop = false;
  bool srPending = false;
  bool srDone = false;
  bool srHasOutput = false;
  int srKickSlot = 0;
  bool srKickFlow = false;
  int srKickFlowSlot = 0;
  VkFence srWaitUnpack = VK_NULL_HANDLE;
  double srLastNpuMs = 0.0;

  /* Opt-in Temporal Universal NPU Upscale (T-NPUSR): default OFF (0 overhead, 0 allocations when off) */
  bool temporalEnabled = false;
  bool temporalInited = false;
  float temporalAlpha = 0.15f;
  float temporalFlowScale = 1.0f;
  bool histValid = false;
  bool histImgInited[2] = {false, false};
  int histParity = 0;

  fsr4npu* flowNpu = nullptr;
  int flowDmabufFd = -1;
  uint64_t flowTot = 0, flowOff[FSR4NPU_MAXT] = {}, flowBytes[FSR4NPU_MAXT] = {};
  bool flowHasPp2 = false;
  uint64_t flowInOff[2] = {}, flowOutOff[2] = {};
  VkBuffer flowBuf = VK_NULL_HANDLE;
  VkDeviceMemory flowMem = VK_NULL_HANDLE;
  uint32_t flowW = 0, flowPadH = 0, flowActH = 0;
  std::string flowSock;
  bool flowSnapValid = false;
  int flowSnapParity = 0;
  bool flowSlotPending[2] = {false, false};
  bool flowSlotReady[2] = {false, false};
  double flowLastMs = 0.0;

  VkImage srCurImg = VK_NULL_HANDLE;
  VkDeviceMemory srCurMem = VK_NULL_HANDLE;
  VkImageView srCurView = VK_NULL_HANDLE;

  VkImage histImg[2] = {};
  VkDeviceMemory histMem[2] = {};
  VkImageView histView[2] = {};

  VkImage flowImg = VK_NULL_HANDLE;
  VkDeviceMemory flowImgMem = VK_NULL_HANDLE;
  VkImageView flowImgView = VK_NULL_HANDLE;
  bool flowImgInited = false;

  VkImage lowSnapImg[2] = {};
  VkDeviceMemory lowSnapMem[2] = {};
  VkImageView lowSnapView[2] = {};

  VkDescriptorPool tDpool = VK_NULL_HANDLE;
  VkDescriptorSetLayout dslPackFlow = VK_NULL_HANDLE, dslDecFlow = VK_NULL_HANDLE, dslTempRes = VK_NULL_HANDLE;
  VkPipelineLayout plPackFlow = VK_NULL_HANDLE, plDecFlow = VK_NULL_HANDLE, plTempRes = VK_NULL_HANDLE;
  VkPipeline pPackFlow = VK_NULL_HANDLE, pDecFlow = VK_NULL_HANDLE, pTempRes = VK_NULL_HANDLE;

  VkDescriptorSet dsUnpackTemp[2] = {};
  std::vector<VkDescriptorSet> dsPackFlow[2][2]; // [flowSlot][curSnapParity][virtIdx]
  VkDescriptorSet dsDecFlow[2] = {};
  VkDescriptorSet dsTempResTmp[2][2] = {};       // [histCurParity][outTmpParity]
  std::vector<VkDescriptorSet> dsTempResDir[2];  // [histCurParity][realIdx]
};

struct DevData {
  VkDevice dev;
  VkPhysicalDevice pdev;
  InstData* id;
  uint32_t qf = 0;
  bool hasSwapMutableFmt = false;
  bool hasImageFmtList = false;
  VkPhysicalDeviceMemoryProperties mp{};
  PFN_vkGetDeviceProcAddr gdpa;
  PFN_vkDestroyDevice destroyDevice;
  PFN_vkCreateSwapchainKHR createSwapchain;
  PFN_vkDestroySwapchainKHR destroySwapchain;
  PFN_vkGetSwapchainImagesKHR getSwapchainImages;
  PFN_vkAcquireNextImageKHR acquireNextImage;
  PFN_vkAcquireNextImage2KHR acquireNextImage2;
  PFN_vkQueuePresentKHR queuePresent;
  PFN_vkGetMemoryFdPropertiesKHR getMemFdProps;
  /* Core device functions fetched via gdpa */
  PFN_vkCreateImage createImage;
  PFN_vkDestroyImage destroyImage;
  PFN_vkGetImageMemoryRequirements getImageMemReq;
  PFN_vkAllocateMemory allocMem;
  PFN_vkFreeMemory freeMem;
  PFN_vkBindImageMemory bindImageMem;
  PFN_vkCreateImageView createImageView;
  PFN_vkDestroyImageView destroyImageView;
  PFN_vkCreateBuffer createBuffer;
  PFN_vkDestroyBuffer destroyBuffer;
  PFN_vkGetBufferMemoryRequirements getBufMemReq;
  PFN_vkBindBufferMemory bindBufMem;
  PFN_vkCreateSampler createSampler;
  PFN_vkDestroySampler destroySampler;
  PFN_vkCreateShaderModule createShaderModule;
  PFN_vkDestroyShaderModule destroyShaderModule;
  PFN_vkCreateDescriptorPool createDescPool;
  PFN_vkDestroyDescriptorPool destroyDescPool;
  PFN_vkCreateDescriptorSetLayout createDsl;
  PFN_vkDestroyDescriptorSetLayout destroyDsl;
  PFN_vkAllocateDescriptorSets allocDs;
  PFN_vkUpdateDescriptorSets updateDs;
  PFN_vkCreatePipelineLayout createPl;
  PFN_vkDestroyPipelineLayout destroyPl;
  PFN_vkCreateComputePipelines createCompPipes;
  PFN_vkDestroyPipeline destroyPipe;
  PFN_vkCreateCommandPool createCmdPool;
  PFN_vkDestroyCommandPool destroyCmdPool;
  PFN_vkAllocateCommandBuffers allocCb;
  PFN_vkBeginCommandBuffer beginCb;
  PFN_vkEndCommandBuffer endCb;
  PFN_vkResetCommandBuffer resetCb;
  PFN_vkCmdPipelineBarrier cmdBarrier;
  PFN_vkCmdBindPipeline cmdBindPipe;
  PFN_vkCmdBindDescriptorSets cmdBindDs;
  PFN_vkCmdPushConstants cmdPushConst;
  PFN_vkCmdDispatch cmdDispatch;
  PFN_vkCmdBlitImage cmdBlitImage;
  PFN_vkCmdCopyImage cmdCopyImage;
  PFN_vkQueueSubmit queueSubmit;
  PFN_vkGetDeviceQueue getDeviceQueue;
  PFN_vkGetDeviceQueue2 getDeviceQueue2;
  PFN_vkCreateFence createFence;
  PFN_vkDestroyFence destroyFence;
  PFN_vkWaitForFences waitFences;
  PFN_vkResetFences resetFences;
  PFN_vkCreateSemaphore createSem;
  PFN_vkDestroySemaphore destroySem;
  PFN_vkDeviceWaitIdle devWaitIdle;
};

struct PassSwap {
  uint32_t inW = 0, inH = 0;
  uint32_t outW = 0, outH = 0;
  uint32_t targetOutW = 0, targetOutH = 0;
  bool canUpscaleRes = false;
  bool sentOod = false;
  bool implicitStandby = false;
  std::string state = "idle_res";
  std::string livePath;
  std::string statusPath;
  uint64_t liveStamp = 0;
  double lastLivePoll = 0.0;
  double lastStatusWrite = 0.0;
};

static std::mutex gMu;
static std::unordered_map<void*, InstData*> gInst;
static std::unordered_map<void*, DevData*> gDev;
static std::unordered_map<VkSwapchainKHR, SwapState*> gSwap;
static std::unordered_map<VkSwapchainKHR, PassSwap*> gPassSwap;

static inline void* dispKey(const void* o) { return *(void* const*)o; }

static uint32_t findMem(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req) {
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
    if (bits & (1u << i)) return i;
  return 0;
}

static void imgBar(DevData* d, VkCommandBuffer cb, VkImage img, VkImageLayout o, VkImageLayout n,
                   VkAccessFlags sa, VkAccessFlags da, VkPipelineStageFlags ss, VkPipelineStageFlags ds) {
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, sa, da, o, n,
                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
  d->cmdBarrier(cb, ss, ds, 0, 0, nullptr, 0, nullptr, 1, &b);
}

static std::string statusPathFromLive(const std::string& lp) {
  if (lp.empty()) return "";
  if (lp.size() > 4 && lp.substr(lp.size() - 4) == ".ini") return lp.substr(0, lp.size() - 4) + ".status.json";
  return lp + ".status.json";
}

static void writeSrStatus(const std::string& path, const char* state, const char* mode,
                          uint32_t inW, uint32_t inH, uint32_t outW, uint32_t outH,
                          double npuMs, const std::string& sock) {
  if (path.empty()) return;
  std::string tmp = path + ".tmp";
  FILE* f = fopen(tmp.c_str(), "w");
  if (!f) return;
  std::string g = sock;
  if (g.rfind("fsr4npud_", 0) == 0) g = g.substr(9);
  fprintf(f, "{\"state\":\"%s\",\"mode\":\"%s\",\"inW\":%u,\"inH\":%u,\"outW\":%u,\"outH\":%u,\"npuMs\":%.2f,\"graph\":\"%s\",\"ts\":%lld}\n",
          state, mode, inW, inH, outW, outH, npuMs, g.c_str(), (long long)time(nullptr));
  fclose(f);
  rename(tmp.c_str(), path.c_str());
}

static void waitSrAsync(SwapState* s) {
  if (!s->asyncSr || !s->srWorker.joinable()) return;
  std::unique_lock<std::mutex> lk(s->srMu);
  s->srCv.wait(lk, [&] { return !s->srPending || s->srStop; });
}

static void kickSrAsync(SwapState* s, int slot, VkFence waitUnpack, bool runFlow = false, int flowSlot = 0) {
  {
    std::lock_guard<std::mutex> lk(s->srMu);
    s->srKickSlot = slot;
    s->srKickFlow = runFlow;
    s->srKickFlowSlot = flowSlot;
    s->srWaitUnpack = waitUnpack;
    s->srDone = false;
    s->srPending = true;
  }
  s->srCv.notify_one();
}

static bool isFgLiveActive(SwapState* s) {
  if (!s->fgEnvPresent) return false;
  if (s->fgLivePath.empty()) return true;
  double now = now_ms();
  if (now - s->fgLastPoll < 250.0) return s->fgActive;
  s->fgLastPoll = now;
  struct stat st{};
  if (stat(s->fgLivePath.c_str(), &st) != 0) {
    s->fgActive = false;
    return false;
  }
  uint64_t stamp = ((uint64_t)st.st_mtim.tv_sec * 1000000000ULL + (uint64_t)st.st_mtim.tv_nsec) ^ ((uint64_t)st.st_size << 1);
  if (stamp == s->fgLiveStamp) return s->fgActive;
  s->fgLiveStamp = stamp;
  bool on = false;
  if (FILE* f = fopen(s->fgLivePath.c_str(), "r")) {
    char buf[128];
    while (fgets(buf, sizeof(buf), f)) {
      if (strncmp(buf, "fg=", 3) == 0) { on = (atoi(buf + 3) != 0); break; }
    }
    fclose(f);
  }
  s->fgActive = on;
  return on;
}

static void srWorkerLoop(DevData* d, SwapState* s) {
  prctl(PR_SET_TIMERSLACK, 1000ul, 0, 0, 0);
  while (true) {
    int slot = 0;
    bool runFlow = false;
    int flowSlot = 0;
    VkFence waitUnp = VK_NULL_HANDLE;
    {
      std::unique_lock<std::mutex> lk(s->srMu);
      s->srCv.wait(lk, [&] { return s->srStop || s->srPending; });
      if (s->srStop) break;
      slot = s->srKickSlot;
      runFlow = s->srKickFlow;
      flowSlot = s->srKickFlowSlot;
      waitUnp = s->srWaitUnpack;
    }
    /* With pp2 (hardware ping-pong), waitUnp is NULL -> ZERO wait for previous GPU unpack! */
    VkFence fences[2] = { s->fencePack[slot], waitUnp };
    uint32_t fCnt = (waitUnp != VK_NULL_HANDLE) ? 2u : 1u;
    d->waitFences(d->dev, fCnt, fences, VK_TRUE, 1000000000ULL);
    double t1 = now_ms();
    double npuMs = 0.0;
    double flowMs = 0.0;
    bool flowOk = false;
    bool flowKicked = false;
    if (runFlow && s->flowNpu) {
      int fr = s->flowHasPp2 ? fsr4npu_kick_slots(s->flowNpu, flowSlot, flowSlot)
                             : fsr4npu_kick(s->flowNpu);
      flowKicked = (fr == 0);
    }
    if (s->hasPp2) {
      if (fsr4npu_kick_slots(s->npu, slot, slot) == 0) {
        fsr4npu_wait(s->npu, 1000);
      }
      npuMs = now_ms() - t1;
    } else {
      fsr4npu_stats nst{};
      fsr4npu_run(s->npu, -1, 1000, &nst);
      double t2 = now_ms();
      npuMs = (nst.exec_ns > 0) ? (nst.exec_ns / 1e6) : (t2 - t1);
    }
    if (flowKicked) {
      double tf0 = now_ms();
      flowOk = (fsr4npu_wait(s->flowNpu, 1000) == 0);
      flowMs = now_ms() - tf0;
    }
    {
      std::lock_guard<std::mutex> lk(s->srMu);
      s->srLastNpuMs = npuMs;
      if (flowKicked) s->flowLastMs = flowMs;
      s->flowSlotReady[slot] = flowOk;
      s->srPending = false;
      s->srDone = true;
      s->srHasOutput = true;
    }
    s->srCv.notify_all();
  }
}

static void resetTemporalHistory(SwapState* s) {
  s->histValid = false;
  s->flowSnapValid = false;
  s->flowSlotPending[0] = s->flowSlotPending[1] = false;
  s->flowSlotReady[0] = s->flowSlotReady[1] = false;
}

static void destroyTemporalResources(DevData* d, SwapState* s) {
  if (!s) return;
  if (s->pPackFlow) { d->destroyPipe(d->dev, s->pPackFlow, nullptr); s->pPackFlow = VK_NULL_HANDLE; }
  if (s->pDecFlow)  { d->destroyPipe(d->dev, s->pDecFlow, nullptr);  s->pDecFlow = VK_NULL_HANDLE; }
  if (s->pTempRes)  { d->destroyPipe(d->dev, s->pTempRes, nullptr);  s->pTempRes = VK_NULL_HANDLE; }
  if (s->plPackFlow) { d->destroyPl(d->dev, s->plPackFlow, nullptr); s->plPackFlow = VK_NULL_HANDLE; }
  if (s->plDecFlow)  { d->destroyPl(d->dev, s->plDecFlow, nullptr);  s->plDecFlow = VK_NULL_HANDLE; }
  if (s->plTempRes)  { d->destroyPl(d->dev, s->plTempRes, nullptr);  s->plTempRes = VK_NULL_HANDLE; }
  if (s->dslPackFlow) { d->destroyDsl(d->dev, s->dslPackFlow, nullptr); s->dslPackFlow = VK_NULL_HANDLE; }
  if (s->dslDecFlow)  { d->destroyDsl(d->dev, s->dslDecFlow, nullptr);  s->dslDecFlow = VK_NULL_HANDLE; }
  if (s->dslTempRes)  { d->destroyDsl(d->dev, s->dslTempRes, nullptr);  s->dslTempRes = VK_NULL_HANDLE; }
  if (s->tDpool) { d->destroyDescPool(d->dev, s->tDpool, nullptr); s->tDpool = VK_NULL_HANDLE; }
  for (int i = 0; i < 2; i++) {
    s->dsUnpackTemp[i] = VK_NULL_HANDLE;
    s->dsDecFlow[i] = VK_NULL_HANDLE;
    s->dsTempResDir[i].clear();
    for (int j = 0; j < 2; j++) {
      s->dsPackFlow[i][j].clear();
      s->dsTempResTmp[i][j] = VK_NULL_HANDLE;
    }
    if (s->histView[i]) { d->destroyImageView(d->dev, s->histView[i], nullptr); s->histView[i] = VK_NULL_HANDLE; }
    if (s->histImg[i])  { d->destroyImage(d->dev, s->histImg[i], nullptr);      s->histImg[i] = VK_NULL_HANDLE; }
    if (s->histMem[i])  { d->freeMem(d->dev, s->histMem[i], nullptr);           s->histMem[i] = VK_NULL_HANDLE; }
    if (s->lowSnapView[i]) { d->destroyImageView(d->dev, s->lowSnapView[i], nullptr); s->lowSnapView[i] = VK_NULL_HANDLE; }
    if (s->lowSnapImg[i])  { d->destroyImage(d->dev, s->lowSnapImg[i], nullptr);      s->lowSnapImg[i] = VK_NULL_HANDLE; }
    if (s->lowSnapMem[i])  { d->freeMem(d->dev, s->lowSnapMem[i], nullptr);           s->lowSnapMem[i] = VK_NULL_HANDLE; }
    s->histImgInited[i] = false;
  }
  if (s->srCurView) { d->destroyImageView(d->dev, s->srCurView, nullptr); s->srCurView = VK_NULL_HANDLE; }
  if (s->srCurImg)  { d->destroyImage(d->dev, s->srCurImg, nullptr);      s->srCurImg = VK_NULL_HANDLE; }
  if (s->srCurMem)  { d->freeMem(d->dev, s->srCurMem, nullptr);           s->srCurMem = VK_NULL_HANDLE; }
  if (s->flowImgView) { d->destroyImageView(d->dev, s->flowImgView, nullptr); s->flowImgView = VK_NULL_HANDLE; }
  if (s->flowImg)     { d->destroyImage(d->dev, s->flowImg, nullptr);         s->flowImg = VK_NULL_HANDLE; }
  if (s->flowImgMem)  { d->freeMem(d->dev, s->flowImgMem, nullptr);           s->flowImgMem = VK_NULL_HANDLE; }
  s->flowImgInited = false;
  if (s->flowBuf) { d->destroyBuffer(d->dev, s->flowBuf, nullptr); s->flowBuf = VK_NULL_HANDLE; }
  if (s->flowMem) { d->freeMem(d->dev, s->flowMem, nullptr);       s->flowMem = VK_NULL_HANDLE; }
  if (s->flowNpu) { fsr4npu_close(s->flowNpu); s->flowNpu = nullptr; }
  if (s->flowDmabufFd >= 0) { close(s->flowDmabufFd); s->flowDmabufFd = -1; }
  s->flowW = s->flowPadH = s->flowActH = 0;
  s->flowHasPp2 = false;
  s->flowSock.clear();
  resetTemporalHistory(s);
  s->temporalInited = false;
}

static bool createUbwcImg2D(DevData* d, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage,
                            VkImage* outImg, VkDeviceMemory* outMem, VkImageView* outView) {
  VkImageFormatListCreateInfo fmtList{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO, nullptr, 1, &fmt};
  const void* nextPtr = d->hasImageFmtList ? (const void*)&fmtList : nullptr;
  VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nextPtr, 0, VK_IMAGE_TYPE_2D, fmt,
                        {w, h, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                        usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
  if (d->createImage(d->dev, &ici, nullptr, outImg) != VK_SUCCESS) return false;
  VkMemoryRequirements mr{}; d->getImageMemReq(d->dev, *outImg, &mr);
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                           findMem(d->mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
  if (d->allocMem(d->dev, &mai, nullptr, outMem) != VK_SUCCESS) return false;
  d->bindImageMem(d->dev, *outImg, *outMem, 0);
  VkImageViewCreateInfo iv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, *outImg, VK_IMAGE_VIEW_TYPE_2D, fmt,
                           {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                            VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
                           {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
  return d->createImageView(d->dev, &iv, nullptr, outView) == VK_SUCCESS;
}

static bool connectFlowNpu(DevData* d, SwapState* s) {
  if (getenv("VELA_NPUSR_NO_FLOW") && atoi(getenv("VELA_NPUSR_NO_FLOW")) != 0) return false;
  std::vector<std::string> cands;
  if (const char* fe = getenv("VELA_NPUSR_FLOW_SOCK"); fe && fe[0]) cands.push_back(fe);
  cands.push_back("fsr4npud_mlfi_s1_160");
  cands.push_back("fsr4npud_mlfi_s1");

  fsr4npu* fNpu = nullptr;
  fsr4npu_info finfo{};
  std::string chosenSock;
  uint32_t fw = 0, fph = 0, fah = 0;
  for (const auto& sock : cands) {
    fsr4npu* cand = nullptr;
    fsr4npu_info ci{};
    if (fsr4npu_connect(sock.c_str(), 0, &cand, &ci) != 0) continue;
    uint64_t b0 = ci.bytes[0], b1 = ci.bytes[1];
    if (b0 == (uint64_t)96 * 160 * 6 * 2 && b1 == (uint64_t)96 * 160 * 4 * 2) {
      fw = 160; fph = 96; fah = 90;
    } else if (b0 == (uint64_t)144 * 240 * 6 * 2 && b1 == (uint64_t)144 * 240 * 4 * 2) {
      fw = 240; fph = 144; fah = 135;
    } else {
      LOGF("T-NPUSR: flow @%s unsupported tensor sizes (%llu / %llu) -> skipping",
           sock.c_str(), (unsigned long long)b0, (unsigned long long)b1);
      fsr4npu_close(cand);
      continue;
    }
    fNpu = cand; finfo = ci; chosenSock = sock;
    break;
  }
  if (!fNpu) return false;

  int fFd = -1;
  uint64_t fTot = 0, fOff[FSR4NPU_MAXT] = {}, fIn1 = 0, fOut1 = 0;
  bool wantPp2 = !(getenv("VELA_NPUSR_NO_PP2") && atoi(getenv("VELA_NPUSR_NO_PP2")) != 0);
  bool fPp2 = false;
  if (wantPp2 && fsr4npu_alloc_pp2(fNpu, 1, &fFd, &fTot, fOff, &fIn1, &fOut1) == 0) {
    fPp2 = (fIn1 != 0 && fOut1 != 0);
  } else if (fsr4npu_alloc(fNpu, 1, &fFd, &fTot, fOff) != 0) {
    LOGF("T-NPUSR: flow @%s alloc failed -> static-TAA fallback", chosenSock.c_str());
    fsr4npu_close(fNpu);
    return false;
  }

  VkExternalMemoryBufferCreateInfo emb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &emb, 0, fTot, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
  VkBuffer fBuf = VK_NULL_HANDLE;
  VkDeviceMemory fMem = VK_NULL_HANDLE;
  if (d->createBuffer(d->dev, &bci, nullptr, &fBuf) != VK_SUCCESS) { fsr4npu_close(fNpu); close(fFd); return false; }
  VkMemoryRequirements mr{}; d->getBufMemReq(d->dev, fBuf, &mr);
  uint32_t bits = mr.memoryTypeBits;
  if (d->getMemFdProps) {
    VkMemoryFdPropertiesKHR fp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR, nullptr, 0};
    if (d->getMemFdProps(d->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fFd, &fp) == VK_SUCCESS && fp.memoryTypeBits)
      bits &= fp.memoryTypeBits;
  }
  int dupfd = dup(fFd);
  VkMemoryDedicatedAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, nullptr, VK_NULL_HANDLE, fBuf};
  VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, &dai, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dupfd};
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp, mr.size > fTot ? mr.size : fTot, findMem(d->mp, bits, 0)};
  if (d->allocMem(d->dev, &mai, nullptr, &fMem) != VK_SUCCESS) {
    close(dupfd); d->destroyBuffer(d->dev, fBuf, nullptr); fsr4npu_close(fNpu); close(fFd);
    return false;
  }
  d->bindBufMem(d->dev, fBuf, fMem, 0);

  s->flowNpu = fNpu;
  s->flowDmabufFd = fFd;
  s->flowTot = fTot;
  for (int k = 0; k < FSR4NPU_MAXT; k++) s->flowOff[k] = fOff[k];
  s->flowBytes[0] = finfo.bytes[0];
  s->flowBytes[1] = finfo.bytes[1];
  s->flowHasPp2 = fPp2;
  s->flowInOff[0] = fOff[0]; s->flowInOff[1] = fPp2 ? fIn1 : fOff[0];
  s->flowOutOff[0] = fOff[1]; s->flowOutOff[1] = fPp2 ? fOut1 : fOff[1];
  s->flowBuf = fBuf; s->flowMem = fMem;
  s->flowW = fw; s->flowPadH = fph; s->flowActH = fah;
  s->flowSock = chosenSock;
  return true;
}

static bool initTemporalResources(DevData* d, SwapState* s) {
  if (s->temporalInited) return true;
  uint32_t nImg = (uint32_t)s->virtImgs.size();
  if (nImg == 0 || s->netOutW == 0 || s->netOutH == 0) return false;

  bool hasFlow = connectFlowNpu(d, s);
  uint32_t fwImg = hasFlow ? s->flowW : 1u;
  uint32_t fhImg = hasFlow ? s->flowActH : 1u;

  VkImageUsageFlags rwUse = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  if (!createUbwcImg2D(d, s->netOutW, s->netOutH, VK_FORMAT_R8G8B8A8_UNORM, rwUse,
                       &s->srCurImg, &s->srCurMem, &s->srCurView)) {
    destroyTemporalResources(d, s); return false;
  }
  for (int i = 0; i < 2; i++) {
    if (!createUbwcImg2D(d, s->netOutW, s->netOutH, VK_FORMAT_R8G8B8A8_UNORM, rwUse,
                         &s->histImg[i], &s->histMem[i], &s->histView[i])) {
      destroyTemporalResources(d, s); return false;
    }
    s->histImgInited[i] = false;
  }
  if (!createUbwcImg2D(d, fwImg, fhImg, VK_FORMAT_R16G16_SFLOAT, rwUse,
                       &s->flowImg, &s->flowImgMem, &s->flowImgView)) {
    destroyTemporalResources(d, s); return false;
  }
  s->flowImgInited = false;
  if (hasFlow) {
    for (int i = 0; i < 2; i++) {
      if (!createUbwcImg2D(d, s->flowW, s->flowActH, VK_FORMAT_R8G8B8A8_UNORM, rwUse,
                           &s->lowSnapImg[i], &s->lowSnapMem[i], &s->lowSnapView[i])) {
        destroyTemporalResources(d, s); return false;
      }
    }
  }

  /* Separate descriptor pool exclusively for T-NPUSR (zero cost when temporal=0) */
  uint32_t maxSets = 2 + (hasFlow ? (4 * nImg + 2) : 0) + 4 + (s->canDirectUnpack ? (2 * nImg) : 0);
  VkDescriptorPoolSize dps[] = {
    {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, (hasFlow ? 8 * nImg : 0) + 3 * (4 + (s->canDirectUnpack ? 2 * nImg : 0)) + 4},
    {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 + (hasFlow ? (4 * nImg + 2) : 0) + 2},
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 + (hasFlow ? (4 * nImg + 2) : 0) + 2 * (4 + (s->canDirectUnpack ? 2 * nImg : 0)) + 4},
  };
  VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, maxSets, 3, dps};
  if (d->createDescPool(d->dev, &dpci, nullptr, &s->tDpool) != VK_SUCCESS) {
    destroyTemporalResources(d, s); return false;
  }

  auto mkCompPipe = [&](const uint32_t* spv, size_t sz, VkPipelineLayout pl, VkPipeline* outP) -> bool {
    VkShaderModule sm = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sz, spv};
    if (d->createShaderModule(d->dev, &smci, nullptr, &sm) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                                   {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr},
                                   pl, VK_NULL_HANDLE, -1};
    VkResult rc = d->createCompPipes(d->dev, VK_NULL_HANDLE, 1, &cp, nullptr, outP);
    d->destroyShaderModule(d->dev, sm, nullptr);
    return rc == VK_SUCCESS;
  };

  if (hasFlow) {
    VkDescriptorSetLayoutBinding bPf[4] = {
      {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dPf{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, bPf};
    d->createDsl(d->dev, &dPf, nullptr, &s->dslPackFlow);
    VkPushConstantRange pcrPf{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo plPf{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &s->dslPackFlow, 1, &pcrPf};
    d->createPl(d->dev, &plPf, nullptr, &s->plPackFlow);
    if (!mkCompPipe(kPackTnpusrFlowSpv, sizeof(kPackTnpusrFlowSpv), s->plPackFlow, &s->pPackFlow)) {
      destroyTemporalResources(d, s); return false;
    }

    VkDescriptorSetLayoutBinding bDf[2] = {
      {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dDf{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, bDf};
    d->createDsl(d->dev, &dDf, nullptr, &s->dslDecFlow);
    VkPushConstantRange pcrDf{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo plDf{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &s->dslDecFlow, 1, &pcrDf};
    d->createPl(d->dev, &plDf, nullptr, &s->plDecFlow);
    if (!mkCompPipe(kDecodeTnpusrFlowSpv, sizeof(kDecodeTnpusrFlowSpv), s->plDecFlow, &s->pDecFlow)) {
      destroyTemporalResources(d, s); return false;
    }
  }

  VkDescriptorSetLayoutBinding bTr[5] = {
    {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  };
  VkDescriptorSetLayoutCreateInfo dTr{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 5, bTr};
  d->createDsl(d->dev, &dTr, nullptr, &s->dslTempRes);
  VkPushConstantRange pcrTr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 32};
  VkPipelineLayoutCreateInfo plTr{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &s->dslTempRes, 1, &pcrTr};
  d->createPl(d->dev, &plTr, nullptr, &s->plTempRes);
  if (!mkCompPipe(kTemporalResolveSpv, sizeof(kTemporalResolveSpv), s->plTempRes, &s->pTempRes)) {
    destroyTemporalResources(d, s); return false;
  }

  /* Unpack -> srCurImg descriptors (for both SR slots) */
  for (int sl = 0; sl < 2; sl++) {
    VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->tDpool, 1, &s->dslUnpack};
    d->allocDs(d->dev, &da, &s->dsUnpackTemp[sl]);
    VkDescriptorBufferInfo dbOut{s->npuBuf, s->outOff[sl], s->npuBytes[1]};
    VkDescriptorImageInfo diSr{VK_NULL_HANDLE, s->srCurView, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[2] = {
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsUnpackTemp[sl], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbOut, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsUnpackTemp[sl], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diSr, nullptr, nullptr},
    };
    d->updateDs(d->dev, 2, w, 0, nullptr);
  }

  if (hasFlow) {
    for (int fsl = 0; fsl < 2; fsl++) {
      VkDescriptorBufferInfo dbFIn{s->flowBuf, s->flowInOff[fsl], s->flowBytes[0]};
      for (int sp = 0; sp < 2; sp++) {
        int prevSp = sp ^ 1;
        s->dsPackFlow[fsl][sp].resize(nImg);
        VkDescriptorImageInfo diPrev{s->samp, s->lowSnapView[prevSp], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo diCurOut{VK_NULL_HANDLE, s->lowSnapView[sp], VK_IMAGE_LAYOUT_GENERAL};
        for (uint32_t i = 0; i < nImg; i++) {
          VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->tDpool, 1, &s->dslPackFlow};
          d->allocDs(d->dev, &da, &s->dsPackFlow[fsl][sp][i]);
          VkDescriptorImageInfo diVirt{s->samp, s->virtViews[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
          VkWriteDescriptorSet w[4] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPackFlow[fsl][sp][i], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diPrev, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPackFlow[fsl][sp][i], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diVirt, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPackFlow[fsl][sp][i], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbFIn, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPackFlow[fsl][sp][i], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diCurOut, nullptr, nullptr},
          };
          d->updateDs(d->dev, 4, w, 0, nullptr);
        }
      }
      VkDescriptorSetAllocateInfo daDf{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->tDpool, 1, &s->dslDecFlow};
      d->allocDs(d->dev, &daDf, &s->dsDecFlow[fsl]);
      VkDescriptorBufferInfo dbFOut{s->flowBuf, s->flowOutOff[fsl], s->flowBytes[1]};
      VkDescriptorImageInfo diFImg{VK_NULL_HANDLE, s->flowImgView, VK_IMAGE_LAYOUT_GENERAL};
      VkWriteDescriptorSet wDf[2] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecFlow[fsl], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbFOut, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecFlow[fsl], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diFImg, nullptr, nullptr},
      };
      d->updateDs(d->dev, 2, wDf, 0, nullptr);
    }
  }

  /* Temporal resolve descriptors: [histCurParity] x (outTmp[0..1] + realViews[0..nImg-1]) */
  VkDescriptorImageInfo diSrRead{s->samp, s->srCurView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkDescriptorImageInfo diFlRead{s->samp, s->flowImgView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  for (int hCur = 0; hCur < 2; hCur++) {
    int hPrev = hCur ^ 1;
    VkDescriptorImageInfo diHPrev{s->samp, s->histView[hPrev], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo diHCur{VK_NULL_HANDLE, s->histView[hCur], VK_IMAGE_LAYOUT_GENERAL};
    for (int p = 0; p < 2; p++) {
      VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->tDpool, 1, &s->dslTempRes};
      d->allocDs(d->dev, &da, &s->dsTempResTmp[hCur][p]);
      VkDescriptorImageInfo diOut{VK_NULL_HANDLE, s->outTmpView[p], VK_IMAGE_LAYOUT_GENERAL};
      VkWriteDescriptorSet w[5] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsTempResTmp[hCur][p], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diSrRead, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsTempResTmp[hCur][p], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diHPrev, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsTempResTmp[hCur][p], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diFlRead, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsTempResTmp[hCur][p], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diHCur, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsTempResTmp[hCur][p], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diOut, nullptr, nullptr},
      };
      d->updateDs(d->dev, 5, w, 0, nullptr);
    }
    if (s->canDirectUnpack) {
      s->dsTempResDir[hCur].resize(nImg);
      for (uint32_t i = 0; i < nImg; i++) {
        VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->tDpool, 1, &s->dslTempRes};
        d->allocDs(d->dev, &da, &s->dsTempResDir[hCur][i]);
        VkDescriptorImageInfo diOut{VK_NULL_HANDLE, s->realViews[i], VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w[5] = {
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsTempResDir[hCur][i], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diSrRead, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsTempResDir[hCur][i], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diHPrev, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsTempResDir[hCur][i], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diFlRead, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsTempResDir[hCur][i], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diHCur, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsTempResDir[hCur][i], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diOut, nullptr, nullptr},
        };
        d->updateDs(d->dev, 5, w, 0, nullptr);
      }
    }
  }

  resetTemporalHistory(s);
  s->temporalInited = true;
  if (hasFlow) {
    LOGF("T-NPUSR: initialized (%ux%u history, optical flow @%s %ux%u active %ux%u pp2=%d alpha=%.2f)",
         s->netOutW, s->netOutH, s->flowSock.c_str(), s->flowW, s->flowPadH, s->flowActH, (int)s->flowHasPp2, s->temporalAlpha);
  } else {
    LOGF("T-NPUSR: initialized (%ux%u history, no optical flow daemon -> zero-motion static-TAA fallback, alpha=%.2f)",
         s->netOutW, s->netOutH, s->temporalAlpha);
  }
  return true;
}

static void destroySwapState(DevData* d, SwapState* s) {
  if (!s) return;
  if (s->srWorker.joinable()) {
    {
      std::lock_guard<std::mutex> lk(s->srMu);
      s->srStop = true;
    }
    s->srCv.notify_all();
    s->srWorker.join();
  }
  if (d->devWaitIdle) d->devWaitIdle(d->dev);
  destroyTemporalResources(d, s);
  if (s->frames > 0) {
    LOGF("Swapchain closed after %llu NPU-upscaled frames (avg wait=%.2fms npu=%.2fms submit=%.2fms pp2=%d dir=%d)",
         (unsigned long long)s->frames, s->sumPack / s->frames, s->sumNpu / s->frames, s->sumUnpack / s->frames, (int)s->hasPp2, (int)s->canDirectUnpack);
  }
  for (int i = 0; i < 2; i++) {
    if (s->semDone[i]) d->destroySem(d->dev, s->semDone[i], nullptr);
    if (s->fencePack[i]) d->destroyFence(d->dev, s->fencePack[i], nullptr);
    if (s->fenceUnpack[i]) d->destroyFence(d->dev, s->fenceUnpack[i], nullptr);
    if (s->outTmpView[i]) d->destroyImageView(d->dev, s->outTmpView[i], nullptr);
    if (s->outTmpImg[i]) d->destroyImage(d->dev, s->outTmpImg[i], nullptr);
    if (s->outTmpMem[i]) d->freeMem(d->dev, s->outTmpMem[i], nullptr);
  }
  for (auto v : s->realViews) if (v) d->destroyImageView(d->dev, v, nullptr);
  if (s->cmdPool) d->destroyCmdPool(d->dev, s->cmdPool, nullptr);
  if (s->pPack) d->destroyPipe(d->dev, s->pPack, nullptr);
  if (s->pUnpack) d->destroyPipe(d->dev, s->pUnpack, nullptr);
  if (s->plPack) d->destroyPl(d->dev, s->plPack, nullptr);
  if (s->plUnpack) d->destroyPl(d->dev, s->plUnpack, nullptr);
  if (s->dslPack) d->destroyDsl(d->dev, s->dslPack, nullptr);
  if (s->dslUnpack) d->destroyDsl(d->dev, s->dslUnpack, nullptr);
  if (s->dpool) d->destroyDescPool(d->dev, s->dpool, nullptr);
  if (s->samp) d->destroySampler(d->dev, s->samp, nullptr);
  for (auto v : s->virtViews) d->destroyImageView(d->dev, v, nullptr);
  for (auto im : s->virtImgs) d->destroyImage(d->dev, im, nullptr);
  for (auto m : s->virtMems) d->freeMem(d->dev, m, nullptr);
  if (s->npuBuf) d->destroyBuffer(d->dev, s->npuBuf, nullptr);
  if (s->npuMem) d->freeMem(d->dev, s->npuMem, nullptr);
  if (s->npu) fsr4npu_close(s->npu);
  if (s->dmabufFd >= 0) close(s->dmabufFd);
  delete s;
}

static VkFormat toUnorm(VkFormat f) {
  if (f == VK_FORMAT_B8G8R8A8_SRGB) return VK_FORMAT_B8G8R8A8_UNORM;
  if (f == VK_FORMAT_R8G8B8A8_SRGB) return VK_FORMAT_R8G8B8A8_UNORM;
  if (f == VK_FORMAT_A8B8G8R8_SRGB_PACK32) return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
  return f;
}

static bool rebuildPackPipeline(DevData* d, SwapState* s) {
  if (s->pPack) {
    d->destroyPipe(d->dev, s->pPack, nullptr);
    s->pPack = VK_NULL_HANDLE;
  }
  VkShaderModule sm1 = VK_NULL_HANDLE;
  VkShaderModuleCreateInfo smci1{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                 s->isS2d4 ? sizeof(kPackS2d4Spv) : sizeof(pack_rgb8_spv),
                                 s->isS2d4 ? kPackS2d4Spv : pack_rgb8_spv};
  if (d->createShaderModule(d->dev, &smci1, nullptr, &sm1) != VK_SUCCESS) return false;
  VkComputePipelineCreateInfo cp1{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                                  {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm1, "main", nullptr}, s->plPack, VK_NULL_HANDLE, -1};
  VkResult r = d->createCompPipes(d->dev, VK_NULL_HANDLE, 1, &cp1, nullptr, &s->pPack);
  d->destroyShaderModule(d->dev, sm1, nullptr);
  return r == VK_SUCCESS;
}

static bool rebuildUnpackPipeline(DevData* d, SwapState* s) {
  if (s->pUnpack) {
    d->destroyPipe(d->dev, s->pUnpack, nullptr);
    s->pUnpack = VK_NULL_HANDLE;
  }
  const uint32_t* spv = s->isD2s3 ? unpack_d2s3_spv : (s->isD2s2 ? unpack_d2s2_spv : (s->isRgba4 ? unpack_rgba8_spv : unpack_rgb8_spv));
  size_t spvSz = s->isD2s3 ? sizeof(unpack_d2s3_spv) : (s->isD2s2 ? sizeof(unpack_d2s2_spv) : (s->isRgba4 ? sizeof(unpack_rgba8_spv) : sizeof(unpack_rgb8_spv)));
  VkShaderModule sm2 = VK_NULL_HANDLE;
  VkShaderModuleCreateInfo smci2{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spvSz, spv};
  if (d->createShaderModule(d->dev, &smci2, nullptr, &sm2) != VK_SUCCESS) return false;
  VkComputePipelineCreateInfo cp2{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                                  {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm2, "main", nullptr}, s->plUnpack, VK_NULL_HANDLE, -1};
  VkResult r = d->createCompPipes(d->dev, VK_NULL_HANDLE, 1, &cp2, nullptr, &s->pUnpack);
  d->destroyShaderModule(d->dev, sm2, nullptr);
  return r == VK_SUCCESS;
}

struct SrGraphCand {
  std::string sock;
  uint32_t inW, inH, outW, outH;
};

static bool inferGraphDims(uint64_t b0, uint64_t b1, const std::string& sock,
                           uint32_t& inW, uint32_t& inH, uint32_t& outW, uint32_t& outH) {
  struct Known { uint32_t iw, ih, ow, oh; };
  static const Known kKnown[] = {
    {960, 540, 1920, 1080},
    {1280, 720, 1920, 1080},
    {640, 360, 1280, 720},
  };
  for (const auto& k : kKnown) {
    uint64_t inRgb  = (uint64_t)k.iw * k.ih * 3;
    uint64_t inS2d4 = (uint64_t)(k.iw / 4) * (k.ih / 4) * 64;
    bool inOk = (b0 == inRgb || b0 == inS2d4);
    if (!inOk) continue;
    uint64_t outRgb   = (uint64_t)k.ow * k.oh * 3;
    uint64_t outRgba4 = (uint64_t)k.ow * k.oh * 4;
    uint64_t outD2s2  = (uint64_t)k.iw * k.ih * 16;
    uint64_t outD2s3  = (uint64_t)(k.iw / 2) * (k.ih / 2) * 32;
    if (b1 == outRgb || b1 == outRgba4 ||
        (b1 == outD2s2 && k.ow == k.iw * 2 && k.oh == k.ih * 2 && sock.find("d2s2") != std::string::npos) ||
        (b1 == outD2s3 && k.iw == 1280 && k.ih == 720 && k.ow == 1920 && k.oh == 1080)) {
      inW = k.iw; inH = k.ih; outW = k.ow; outH = k.oh;
      return true;
    }
  }
  return false;
}

static bool connectSrNpuBuf(DevData* d, SwapState* s, const std::string& model, std::string& outSock) {
  bool wantCunny = (model == "cunny");
  bool wantUltra = (model == "sesr");
  const char* sockEnv = getenv("VELA_NPUSR_SOCK");
  std::vector<SrGraphCand> candidates;
  auto add540 = [&]() {
    if (wantCunny) {
      candidates.push_back({"fsr4npud_cunny_m2x_540_d2s2",    960, 540, 1920, 1080});
    } else if (wantUltra) {
      candidates.push_back({"fsr4npud_sesr_m11_540_d2s2_fast", 960, 540, 1920, 1080});
      candidates.push_back({"fsr4npud_sesr_xl_540_aimet_c64",  960, 540, 1920, 1080});
      candidates.push_back({"fsr4npud_sesr_xl_540",            960, 540, 1920, 1080});
    }
    candidates.push_back({"fsr4npud_qsr_m2x_540_d2s2",      960, 540, 1920, 1080});
    candidates.push_back({"fsr4npud_qsr_m2x_540_aimet_c64", 960, 540, 1920, 1080});
    candidates.push_back({"fsr4npud_qsr_m2x_540_c64",       960, 540, 1920, 1080});
    candidates.push_back({"fsr4npud_qsr_m2x_540_qat",       960, 540, 1920, 1080});
  };
  auto add720 = [&]() {
    if (wantCunny) {
      candidates.push_back({"fsr4npud_cunny_m15x_720_d2s3", 1280, 720, 1920, 1080});
    } else if (wantUltra) {
      candidates.push_back({"fsr4npud_sesr_m11_720_d2s3", 1280, 720, 1920, 1080});
    }
    candidates.push_back({"fsr4npud_qsr_l15x_720_v2",     1280, 720, 1920, 1080});
    candidates.push_back({"fsr4npud_qsr_m15x_720_f32_v2", 1280, 720, 1920, 1080});
    candidates.push_back({"fsr4npud_qsr_m15x_720_v2",     1280, 720, 1920, 1080});
    candidates.push_back({"fsr4npud_qsr_m15x_720",        1280, 720, 1920, 1080});
  };
  auto add360 = [&]() {
    if (wantCunny) {
      candidates.push_back({"fsr4npud_cunny_m2x_360_d2s2",    640, 360, 1280, 720});
    } else if (wantUltra) {
      candidates.push_back({"fsr4npud_qsr_l2x_360_qat", 640, 360, 1280, 720});
    }
    candidates.push_back({"fsr4npud_qsr_m2x_360_d2s2",      640, 360, 1280, 720});
    candidates.push_back({"fsr4npud_qsr_m2x_360_aimet_c64", 640, 360, 1280, 720});
    candidates.push_back({"fsr4npud_qsr_m2x_360_c64",       640, 360, 1280, 720});
    candidates.push_back({"fsr4npud_qsr_m2x_360_qat",       640, 360, 1280, 720});
  };

  if (sockEnv && sockEnv[0]) {
    candidates.push_back({sockEnv, 0, 0, 0, 0});
  } else if (s->outW <= 1366 && s->outH <= 800) {
    add360();
    add540();
  } else {
    /* 1080p+ display: pick 1.5x (1280x720 -> 1920x1080) when input >= 648p, else 2x (960x540 -> 1920x1080) */
    bool prefer15x = (s->inW >= 1120 && s->inH >= 630);
    if (prefer15x) {
      add720();
      add540();
    } else {
      add540();
      add720();
    }
  }
  if (candidates.empty()) return false;

  fsr4npu* newNpu = nullptr;
  fsr4npu_info info{};
  SrGraphCand chosen{};
  double deadline = now_ms() + 1500.0;
  for (;;) {
    for (size_t ci = 0; ci < candidates.size(); ci++) {
      if (fsr4npu_connect(candidates[ci].sock.c_str(), 0, &newNpu, &info) == 0) {
        chosen = candidates[ci];
        if (ci > 0) {
          LOGF("Graph @%s unavailable -> fell back to @%s", candidates[0].sock.c_str(), chosen.sock.c_str());
        }
        break;
      }
    }
    if (newNpu) break;
    if (now_ms() >= deadline) {
      LOGF("Could not connect to @%s -> passthrough", candidates[0].sock.c_str());
      return false;
    }
    usleep(50000);
  }
  std::string sockName = chosen.sock;
  uint32_t netInW = chosen.inW, netInH = chosen.inH, netOutW = chosen.outW, netOutH = chosen.outH;
  if (netInW == 0 && !inferGraphDims(info.bytes[0], info.bytes[1], sockName, netInW, netInH, netOutW, netOutH)) {
    LOGF("Graph @%s unknown tensor sizes (%llu / %llu)", sockName.c_str(),
         (unsigned long long)info.bytes[0], (unsigned long long)info.bytes[1]);
    fsr4npu_close(newNpu);
    return false;
  }
  if (s->active && (netOutW != s->netOutW || netOutH != s->netOutH)) {
    LOGF("Live switch @%s output %ux%u != active %ux%u -> keeping current graph",
         sockName.c_str(), netOutW, netOutH, s->netOutW, s->netOutH);
    fsr4npu_close(newNpu);
    return false;
  }
  int newFd = -1;
  uint64_t newTot = 0, newOff[FSR4NPU_MAXT] = {}, newIn1 = 0, newOut1 = 0;
  bool wantPp2 = !(getenv("VELA_NPUSR_NO_PP2") && atoi(getenv("VELA_NPUSR_NO_PP2")) != 0);
  bool hasPp2 = false;
  if (wantPp2 && fsr4npu_alloc_pp2(newNpu, 1, &newFd, &newTot, newOff, &newIn1, &newOut1) == 0) {
    hasPp2 = (newIn1 != 0 && newOut1 != 0);
  } else if (fsr4npu_alloc(newNpu, 1, &newFd, &newTot, newOff) != 0) {
    LOGF("fsr4npu_alloc failed -> passthrough");
    fsr4npu_close(newNpu);
    return false;
  }
  uint64_t wantInRgb = (uint64_t)netInW * netInH * 3;
  uint64_t wantInS2d4 = (uint64_t)(netInW / 4) * (netInH / 4) * 64;
  uint64_t wantOutRgb = (uint64_t)netOutW * netOutH * 3;
  uint64_t wantOutRgba4 = (uint64_t)netOutW * netOutH * 4;
  uint64_t wantOutD2s2 = (uint64_t)netInW * netInH * 16;
  uint64_t wantOutD2s3 = (uint64_t)(netInW / 2) * (netInH / 2) * 32;
  bool isS2d4 = false, isD2s2 = false, isD2s3 = false, isRgba4 = false, inOk = false;
  if (info.bytes[0] == wantInS2d4 && (netInW % 4 == 0) && (netInH % 4 == 0)) {
    isS2d4 = true; inOk = true;
  } else if (info.bytes[0] == wantInRgb) {
    isS2d4 = false; inOk = true;
  }
  if (inOk && info.bytes[1] == wantOutD2s3 && netInW == 1280 && netInH == 720 && netOutW == 1920 && netOutH == 1080) {
    isD2s3 = true;
  } else if (inOk && info.bytes[1] == wantOutD2s2 && netOutW == netInW * 2 && netOutH == netInH * 2 && sockName.find("d2s2") != std::string::npos) {
    isD2s2 = true;
  } else if (inOk && info.bytes[1] == wantOutRgba4) {
    isRgba4 = true;
  } else if (inOk && info.bytes[1] == wantOutRgb) {
    isD2s2 = false; isD2s3 = false; isRgba4 = false;
  } else {
    LOGF("Graph @%s tensor size mismatch (%llu/%llu vs %llu/%llu)", sockName.c_str(),
         (unsigned long long)info.bytes[0], (unsigned long long)info.bytes[1],
         (unsigned long long)wantInRgb, (unsigned long long)wantOutRgb);
    fsr4npu_close(newNpu); close(newFd);
    return false;
  }

  VkExternalMemoryBufferCreateInfo emb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &emb, 0, newTot, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
  VkBuffer newBuf = VK_NULL_HANDLE;
  VkDeviceMemory newMem = VK_NULL_HANDLE;
  if (d->createBuffer(d->dev, &bci, nullptr, &newBuf) != VK_SUCCESS) { fsr4npu_close(newNpu); close(newFd); return false; }
  VkMemoryRequirements mr{}; d->getBufMemReq(d->dev, newBuf, &mr);
  uint32_t bits = mr.memoryTypeBits;
  if (d->getMemFdProps) {
    VkMemoryFdPropertiesKHR fp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR, nullptr, 0};
    if (d->getMemFdProps(d->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, newFd, &fp) == VK_SUCCESS && fp.memoryTypeBits)
      bits &= fp.memoryTypeBits;
  }
  int dupfd = dup(newFd);
  VkMemoryDedicatedAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, nullptr, VK_NULL_HANDLE, newBuf};
  VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, &dai, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dupfd};
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp, mr.size > newTot ? mr.size : newTot, findMem(d->mp, bits, 0)};
  if (d->allocMem(d->dev, &mai, nullptr, &newMem) != VK_SUCCESS) { close(dupfd); d->destroyBuffer(d->dev, newBuf, nullptr); fsr4npu_close(newNpu); close(newFd); return false; }
  d->bindBufMem(d->dev, newBuf, newMem, 0);

  if (s->npuBuf) d->destroyBuffer(d->dev, s->npuBuf, nullptr);
  if (s->npuMem) d->freeMem(d->dev, s->npuMem, nullptr);
  if (s->npu) fsr4npu_close(s->npu);
  if (s->dmabufFd >= 0) close(s->dmabufFd);

  bool oldS2d4 = s->isS2d4;
  bool oldD2s2 = s->isD2s2;
  bool oldD2s3 = s->isD2s3;
  bool oldRgba4 = s->isRgba4;
  s->npu = newNpu; s->dmabufFd = newFd; s->npuTot = newTot;
  for (int k = 0; k < FSR4NPU_MAXT; k++) s->npuOff[k] = newOff[k];
  s->hasPp2 = hasPp2;
  s->inOff[0] = newOff[0]; s->inOff[1] = hasPp2 ? newIn1 : newOff[0];
  s->outOff[0] = newOff[1]; s->outOff[1] = hasPp2 ? newOut1 : newOff[1];
  s->npuBytes[0] = info.bytes[0]; s->npuBytes[1] = info.bytes[1];
  s->netInW = netInW; s->netInH = netInH; s->netOutW = netOutW; s->netOutH = netOutH;
  s->isS2d4 = isS2d4; s->isD2s2 = isD2s2; s->isD2s3 = isD2s3; s->isRgba4 = isRgba4;
  s->npuBuf = newBuf; s->npuMem = newMem;
  s->srModel = model;
  s->wantUltra = wantUltra;
  s->activeSock = sockName;
  if (s->active && (isS2d4 != oldS2d4)) {
    rebuildPackPipeline(d, s);
  }
  if (s->active && (isRgba4 != oldRgba4 || isD2s2 != oldD2s2 || isD2s3 != oldD2s3)) {
    rebuildUnpackPipeline(d, s);
  }
  outSock = sockName;
  return true;
}

static void rebindSrDescriptors(DevData* d, SwapState* s) {
  for (int sl = 0; sl < 2; sl++) {
    VkDescriptorBufferInfo dbIn{s->npuBuf, s->inOff[sl], s->npuBytes[0]};
    for (size_t i = 0; i < s->dsPack[sl].size(); i++) {
      VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPack[sl][i], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbIn, nullptr};
      d->updateDs(d->dev, 1, &w, 0, nullptr);
    }
    VkDescriptorBufferInfo dbOut{s->npuBuf, s->outOff[sl], s->npuBytes[1]};
    for (int p = 0; p < 2; p++) {
      VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsUnpack[sl][p], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbOut, nullptr};
      d->updateDs(d->dev, 1, &w, 0, nullptr);
    }
    for (size_t i = 0; i < s->dsUnpackDir[sl].size(); i++) {
      VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsUnpackDir[sl][i], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbOut, nullptr};
      d->updateDs(d->dev, 1, &w, 0, nullptr);
    }
    if (s->temporalInited && s->dsUnpackTemp[sl] != VK_NULL_HANDLE) {
      VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsUnpackTemp[sl], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbOut, nullptr};
      d->updateDs(d->dev, 1, &w, 0, nullptr);
    }
  }
}

static bool initSwapNpu(DevData* d, SwapState* s, const VkSwapchainCreateInfoKHR* origCI) {
  std::string wantModel = "cunny";
  if (const char* me = getenv("VELA_NPUSR_MODEL"); me && me[0]) {
    std::string nm = normalizeSrModel(me);
    if (!nm.empty() && nm != "off") wantModel = nm;
  } else if (getenv("VELA_NPUSR_ULTRA") && atoi(getenv("VELA_NPUSR_ULTRA")) != 0) {
    wantModel = "sesr";
  }

  const char* fgEnv = getenv("VELA_NPUFG");
  const char* fgDis = getenv("DISABLE_VELA_NPUFG");
  s->fgEnvPresent = (fgEnv && atoi(fgEnv) != 0) && !(fgDis && atoi(fgDis) != 0);
  if (const char* flp = getenv("VELA_NPUFG_LIVE_FILE"); flp && flp[0]) {
    s->fgLivePath = flp;
    s->fgActive = isFgLiveActive(s);
  } else {
    s->fgActive = s->fgEnvPresent;
  }

  std::string livePathStr;
  bool implicitStandby = false;
  resolveSrLiveContext(livePathStr, implicitStandby);
  int livePreAA = -1;
  int liveTemporal = -1;
  float liveTemporalAlpha = -1.0f;
  if (!livePathStr.empty()) {
    s->liveMode = true;
    s->livePath = livePathStr;
    s->statusPath = statusPathFromLive(s->livePath);
    struct stat st{};
    if (stat(s->livePath.c_str(), &st) == 0) {
      s->liveStamp = ((uint64_t)st.st_mtim.tv_sec * 1000000000ULL + (uint64_t)st.st_mtim.tv_nsec) ^ ((uint64_t)st.st_size << 1);
      LiveCfg lc = readLiveCfg(s->livePath);
      std::string nm = normalizeSrModel(lc.sr);
      if (nm == "off") s->srEnabled = false;
      else if (!nm.empty()) { s->srEnabled = true; wantModel = nm; }
      livePreAA = lc.preAA;
      liveTemporal = lc.temporal;
      liveTemporalAlpha = lc.temporalAlpha;
    }
  }
  std::string sockName;
  if (!connectSrNpuBuf(d, s, wantModel, sockName)) return false;

  /* Opt-in T-NPUSR: default OFF (0 overhead, 0 allocations, 0 flow socket when off) */
  s->temporalEnabled = false;
  if (const char* te = getenv("VELA_NPUSR_TEMPORAL"); te && te[0]) {
    s->temporalEnabled = (atoi(te) != 0);
  }
  if (liveTemporal >= 0) s->temporalEnabled = (liveTemporal != 0);
  if (const char* tae = getenv("VELA_NPUSR_TEMPORAL_ALPHA"); tae && tae[0]) {
    float a = strtof(tae, nullptr);
    if (a >= 0.05f && a <= 1.0f) s->temporalAlpha = a;
  }
  if (liveTemporalAlpha >= 0.05f) s->temporalAlpha = liveTemporalAlpha;

  /* Default Pre-AA ON for exact 2x mode (540p->1080p, 360p->720p), OFF for 1.5x or resampled inputs */
  bool exact2x = (s->inW == s->netInW && s->inH == s->netInH && s->netOutW == s->netInW * 2 && s->netOutH == s->netInH * 2);
  s->preAA = exact2x ? 1 : 0;
  const char* preAaEnv = getenv("VELA_NPUSR_PREAA");
  if (preAaEnv && preAaEnv[0]) s->preAA = (atoi(preAaEnv) != 0) ? 1 : 0;
  if (livePreAA >= 0) s->preAA = livePreAA;

  /* Create virtual render images (only MUTABLE_FORMAT when sRGB; pass VkImageFormatListCreateInfo so Turnip keeps ~2.2x UBWC!) */
  uint32_t nImg = (uint32_t)s->realImgs.size();
  VkFormat sampFmt = toUnorm(s->fmt);
  VkImageCreateFlags vFlags = (sampFmt != s->fmt) ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
  VkFormat vViewFmts[2] = { s->fmt, sampFmt };
  VkImageFormatListCreateInfo vFmtList{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO, nullptr, 2, vViewFmts};
  const void* vNext = ((vFlags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) && d->hasImageFmtList) ? (const void*)&vFmtList : nullptr;
  VkImageUsageFlags vUse = origCI->imageUsage | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  s->virtImgs.resize(nImg); s->virtMems.resize(nImg); s->virtViews.resize(nImg);
  for (uint32_t i = 0; i < nImg; i++) {
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, vNext, vFlags, VK_IMAGE_TYPE_2D, s->fmt,
                          {s->inW, s->inH, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                          vUse, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
    if (d->createImage(d->dev, &ici, nullptr, &s->virtImgs[i]) != VK_SUCCESS) return false;
    VkMemoryRequirements imr{}; d->getImageMemReq(d->dev, s->virtImgs[i], &imr);
    VkMemoryAllocateInfo imai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, imr.size, findMem(d->mp, imr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    if (d->allocMem(d->dev, &imai, nullptr, &s->virtMems[i]) != VK_SUCCESS) return false;
    d->bindImageMem(d->dev, s->virtImgs[i], s->virtMems[i], 0);
    VkImageViewCreateInfo iv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, s->virtImgs[i], VK_IMAGE_VIEW_TYPE_2D, sampFmt,
                             {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (d->createImageView(d->dev, &iv, nullptr, &s->virtViews[i]) != VK_SUCCESS) return false;
  }

  /* Double-buffered full-res output images at NPU netOutW x netOutH: match swapchain format for pure DMA vkCmdCopyImage + swapRB when exact! */
  bool is8BGRA = (s->fmt == VK_FORMAT_B8G8R8A8_UNORM || s->fmt == VK_FORMAT_B8G8R8A8_SRGB);
  bool is8RGBA = (s->fmt == VK_FORMAT_R8G8B8A8_UNORM || s->fmt == VK_FORMAT_R8G8B8A8_SRGB);
  bool exactOut = (s->outW == s->netOutW && s->outH == s->netOutH);
  s->canCopyOut = exactOut && ((is8BGRA || is8RGBA) && d->cmdCopyImage != nullptr);
  s->swapRB = (s->canCopyOut && is8BGRA) ? 1 : 0;
  VkFormat outImgFmt = s->canCopyOut ? s->fmt
      : ((s->fmt == VK_FORMAT_B8G8R8A8_SRGB || s->fmt == VK_FORMAT_R8G8B8A8_SRGB) ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM);
  VkImageCreateFlags outImgFlags = (outImgFmt != VK_FORMAT_R8G8B8A8_UNORM)
      ? (VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) : 0;
  VkFormat outViewFmts[2] = { outImgFmt, VK_FORMAT_R8G8B8A8_UNORM };
  VkImageFormatListCreateInfo outFmtList{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO, nullptr, 2, outViewFmts};
  const void* outNext = ((outImgFlags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) && d->hasImageFmtList) ? (const void*)&outFmtList : nullptr;
  for (int p = 0; p < 2; p++) {
    VkImageCreateInfo oci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, outNext, outImgFlags, VK_IMAGE_TYPE_2D, outImgFmt,
                          {s->netOutW, s->netOutH, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                          VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
    if (d->createImage(d->dev, &oci, nullptr, &s->outTmpImg[p]) != VK_SUCCESS) return false;
    VkMemoryRequirements omr{}; d->getImageMemReq(d->dev, s->outTmpImg[p], &omr);
    VkMemoryAllocateInfo omai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, omr.size, findMem(d->mp, omr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    if (d->allocMem(d->dev, &omai, nullptr, &s->outTmpMem[p]) != VK_SUCCESS) return false;
    d->bindImageMem(d->dev, s->outTmpImg[p], s->outTmpMem[p], 0);
    VkImageViewCreateInfo oiv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, s->outTmpImg[p], VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
                              {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (d->createImageView(d->dev, &oiv, nullptr, &s->outTmpView[p]) != VK_SUCCESS) return false;
  }

  /* Direct unpack directly into swapchain images when swapchain has STORAGE_BIT and matches netOutW x netOutH! */
  bool noDir = (getenv("VELA_NPUSR_NO_DIRECT") && atoi(getenv("VELA_NPUSR_NO_DIRECT")) != 0);
  if (!noDir && exactOut && s->swapHasStorage && (is8RGBA || (is8BGRA && s->swapHasMutable)) &&
      (s->fmt == VK_FORMAT_R8G8B8A8_UNORM || s->swapHasMutable)) {
    bool okDir = true;
    s->realViews.resize(nImg, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < nImg; i++) {
      VkImageViewCreateInfo riv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, s->realImgs[i], VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
                                {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
                                {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      if (d->createImageView(d->dev, &riv, nullptr, &s->realViews[i]) != VK_SUCCESS) { okDir = false; break; }
    }
    if (okDir) {
      s->canDirectUnpack = true;
      s->swapRB = is8BGRA ? 1 : 0;
    } else {
      for (auto& v : s->realViews) if (v) { d->destroyImageView(d->dev, v, nullptr); v = VK_NULL_HANDLE; }
      s->realViews.clear();
    }
  }

  VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0, VK_FILTER_LINEAR, VK_FILTER_LINEAR,
                          VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                          VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 0, VK_FALSE, 1, VK_FALSE, VK_COMPARE_OP_NEVER, 0, 0, VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, VK_FALSE};
  d->createSampler(d->dev, &sci, nullptr, &s->samp);

  /* Pipelines from embedded SPIR-V */
  VkDescriptorPoolSize dps[] = {
    {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, nImg * 2 + 4},
    {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nImg * 4 + 12},
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, nImg * 2 + 8},
  };
  VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, nImg * 4 + 12, 3, dps};
  d->createDescPool(d->dev, &dpci, nullptr, &s->dpool);

  VkDescriptorSetLayoutBinding b1[2] = {
    {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  };
  VkDescriptorSetLayoutCreateInfo d1{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, b1};
  d->createDsl(d->dev, &d1, nullptr, &s->dslPack);

  VkDescriptorSetLayoutBinding b2[2] = {
    {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  };
  VkDescriptorSetLayoutCreateInfo d2{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, b2};
  d->createDsl(d->dev, &d2, nullptr, &s->dslUnpack);

  VkPushConstantRange pcrPack{VK_SHADER_STAGE_COMPUTE_BIT, 0, 12};
  VkPushConstantRange pcrUnpack{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
  VkPipelineLayoutCreateInfo pl1{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &s->dslPack, 1, &pcrPack};
  VkPipelineLayoutCreateInfo pl2{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &s->dslUnpack, 1, &pcrUnpack};
  d->createPl(d->dev, &pl1, nullptr, &s->plPack);
  d->createPl(d->dev, &pl2, nullptr, &s->plUnpack);

  if (!rebuildPackPipeline(d, s)) return false;
  if (!rebuildUnpackPipeline(d, s)) return false;

  for (int sl = 0; sl < 2; sl++) {
    s->dsPack[sl].resize(nImg);
    VkDescriptorBufferInfo dbIn{s->npuBuf, s->inOff[sl], s->npuBytes[0]};
    for (uint32_t i = 0; i < nImg; i++) {
      VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->dpool, 1, &s->dslPack};
      d->allocDs(d->dev, &da, &s->dsPack[sl][i]);
      VkDescriptorImageInfo di{s->samp, s->virtViews[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
      VkWriteDescriptorSet w[2] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPack[sl][i], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &di, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPack[sl][i], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbIn, nullptr},
      };
      d->updateDs(d->dev, 2, w, 0, nullptr);
    }
    VkDescriptorBufferInfo dbOut{s->npuBuf, s->outOff[sl], s->npuBytes[1]};
    for (int p = 0; p < 2; p++) {
      VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->dpool, 1, &s->dslUnpack};
      d->allocDs(d->dev, &da, &s->dsUnpack[sl][p]);
      VkDescriptorImageInfo diOut{VK_NULL_HANDLE, s->outTmpView[p], VK_IMAGE_LAYOUT_GENERAL};
      VkWriteDescriptorSet w[2] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsUnpack[sl][p], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbOut, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsUnpack[sl][p], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diOut, nullptr, nullptr},
      };
      d->updateDs(d->dev, 2, w, 0, nullptr);
    }
    if (s->canDirectUnpack) {
      s->dsUnpackDir[sl].resize(nImg);
      for (uint32_t i = 0; i < nImg; i++) {
        VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->dpool, 1, &s->dslUnpack};
        d->allocDs(d->dev, &da, &s->dsUnpackDir[sl][i]);
        VkDescriptorImageInfo diOut{VK_NULL_HANDLE, s->realViews[i], VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w[2] = {
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsUnpackDir[sl][i], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbOut, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsUnpackDir[sl][i], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diOut, nullptr, nullptr},
        };
        d->updateDs(d->dev, 2, w, 0, nullptr);
      }
    }
  }

  VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, d->qf};
  d->createCmdPool(d->dev, &cpci, nullptr, &s->cmdPool);
  VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, s->cmdPool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 4};
  VkCommandBuffer cbs[4]; d->allocCb(d->dev, &cbai, cbs);
  s->cbPack[0] = cbs[0]; s->cbPack[1] = cbs[1]; s->cbUnpack[0] = cbs[2]; s->cbUnpack[1] = cbs[3];

  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
  VkSemaphoreCreateInfo smci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, nullptr, 0};
  for (int p = 0; p < 2; p++) {
    d->createFence(d->dev, &fci, nullptr, &s->fencePack[p]);
    d->createFence(d->dev, &fci, nullptr, &s->fenceUnpack[p]);
    d->createSem(d->dev, &smci, nullptr, &s->semDone[p]);
    s->packInFlight[p] = false;
    s->unpackInFlight[p] = false;
  }

  s->asyncSr = !(getenv("VELA_NPUSR_ASYNC") && atoi(getenv("VELA_NPUSR_ASYNC")) == 0);
  if (getenv("VELA_NPUSR_RCAS") && atoi(getenv("VELA_NPUSR_RCAS")) == 0) s->rcas = 0;
  if (s->temporalEnabled) {
    if (!initTemporalResources(d, s)) {
      LOGF("T-NPUSR: init failed -> continuing in spatial-only mode");
      s->temporalEnabled = false;
    }
  }
  if (s->asyncSr) s->srWorker = std::thread(srWorkerLoop, d, s);
  s->active = true;
  if (!s->statusPath.empty()) {
    const char* md = !s->srEnabled ? "off" : s->srModel.c_str();
    writeSrStatus(s->statusPath, s->srEnabled ? "active" : "bypass", md, s->inW, s->inH, s->outW, s->outH, 0.0, sockName);
    s->lastStatusWrite = now_ms();
  }
  LOGF("ACTIVE! Virtual %ux%u -> NPU(%ux%u->%ux%u) @%s (model=%s s2d4=%d d2s2=%d d2s3=%d preAA=%d rcas=%d temporal=%d async=%d pp2=%d dir=%d copy=%d swapRB=%d) -> Real Swapchain %ux%u (%u images, zero-copy dma-buf)",
       s->inW, s->inH, s->netInW, s->netInH, s->netOutW, s->netOutH, sockName.c_str(), s->srModel.c_str(),
       (int)s->isS2d4, (int)s->isD2s2, (int)s->isD2s3, s->preAA, s->rcas, (int)s->temporalEnabled, (int)s->asyncSr, (int)s->hasPp2,
       (int)s->canDirectUnpack, (int)s->canCopyOut, s->swapRB, s->outW, s->outH, nImg);
  return true;
}

/* ---- Intercepted Vulkan Entrypoints ---- */

static void spoofSurfCaps(VkSurfaceCapabilitiesKHR* caps) {
  if (getenv("VELA_NPUSR_NO_SPOOF") && atoi(getenv("VELA_NPUSR_NO_SPOOF")) != 0) return;
  std::string livePath;
  bool implicitStandby = false;
  if (!resolveSrLiveContext(livePath, implicitStandby)) return;
  std::string rawSr, resSpec;
  if (!livePath.empty()) {
    LiveCfg lc = readLiveCfg(livePath);
    rawSr = lc.sr;
    resSpec = lc.res;
    std::string nm = normalizeSrModel(lc.sr);
    if (nm == "off" || (implicitStandby && nm.empty())) return;
    if (implicitStandby && (resSpec.empty() || resSpec == "game")) return;
  } else if (implicitStandby) {
    return;
  }
  uint32_t wantW = 0, wantH = 0;
  if (resolveRenderRes(resSpec, caps->currentExtent.width, caps->currentExtent.height, rawSr, wantW, wantH)) {
    caps->currentExtent.width  = wantW;
    caps->currentExtent.height = wantH;
    if (caps->minImageExtent.width  > wantW) caps->minImageExtent.width  = wantW;
    if (caps->minImageExtent.height > wantH) caps->minImageExtent.height = wantH;
    if (caps->maxImageExtent.width  > wantW) caps->maxImageExtent.width  = wantW;
    if (caps->maxImageExtent.height > wantH) caps->maxImageExtent.height = wantH;
  }
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_GetPhysSurfCaps(VkPhysicalDevice pdev, VkSurfaceKHR surf, VkSurfaceCapabilitiesKHR* caps) {
  InstData* id = nullptr;
  { std::lock_guard<std::mutex> lk(gMu); id = gInst[dispKey(pdev)]; }
  VkResult r = id->getSurfCaps(pdev, surf, caps);
  if (r == VK_SUCCESS) spoofSurfCaps(caps);
  return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_GetPhysSurfCaps2(VkPhysicalDevice pdev, const VkPhysicalDeviceSurfaceInfo2KHR* info, VkSurfaceCapabilities2KHR* caps2) {
  InstData* id = nullptr;
  { std::lock_guard<std::mutex> lk(gMu); id = gInst[dispKey(pdev)]; }
  if (!id || !id->getSurfCaps2) return VK_ERROR_EXTENSION_NOT_PRESENT;
  VkResult r = id->getSurfCaps2(pdev, info, caps2);
  if (r == VK_SUCCESS && caps2) spoofSurfCaps(&caps2->surfaceCapabilities);
  return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_CreateSwapchain(VkDevice dev, const VkSwapchainCreateInfoKHR* pCI, const VkAllocationCallbacks* pA, VkSwapchainKHR* pSC) {
  DevData* d = nullptr;
  { std::lock_guard<std::mutex> lk(gMu); d = gDev[dispKey(dev)]; }

  std::string livePath;
  bool implicitStandby = false;
  if (!resolveSrLiveContext(livePath, implicitStandby)) {
    return d->createSwapchain(dev, pCI, pA, pSC);
  }
  bool standbyOff = false;
  if (implicitStandby) {
    LiveCfg lc = readLiveCfg(livePath);
    std::string nm = normalizeSrModel(lc.sr);
    if (nm.empty() || nm == "off") standbyOff = true;
  }

  VkSwapchainCreateInfoKHR modCI = *pCI;
  bool wantUpscale = false;
  uint32_t inW = pCI->imageExtent.width, inH = pCI->imageExtent.height;
  uint32_t outW = inW, outH = inH;
  bool want15x = getenv("VELA_NPUSR_15X") && atoi(getenv("VELA_NPUSR_15X")) != 0;
  uint32_t surfW = 0, surfH = 0, maxW = 0, maxH = 0;
  VkImageUsageFlags surfUsage = 0;
  if (d->id->getSurfCaps) {
    VkSurfaceCapabilitiesKHR caps{};
    if (d->id->getSurfCaps(d->pdev, pCI->surface, &caps) == VK_SUCCESS) {
      surfW = caps.currentExtent.width; surfH = caps.currentExtent.height;
      maxW = caps.maxImageExtent.width; maxH = caps.maxImageExtent.height;
      surfUsage = caps.supportedUsageFlags;
    }
  }
  bool isGamescope = (getenv("ENABLE_GAMESCOPE_WSI") && atoi(getenv("ENABLE_GAMESCOPE_WSI")) != 0) ||
                     (getenv("GAMESCOPE_WAYLAND_DISPLAY") != nullptr);
  auto surfFits = [&](uint32_t w, uint32_t h) {
    if (surfW == 0 || surfW == 0xFFFFFFFFu) return true;
    if (surfW >= w && surfH >= h) return true;
    /* Gamescope resizes the XWayland client window to match the game's chosen resolution
     * (e.g. surf=960x540 or 1280x720) even on a 1080p display, while gamescope-wsi allows
     * presenting a larger swapchain up to maxImageExtent (1920x1080). Try creating outW x outH;
     * if the surface rejects it, line below cleanly falls back to pCI. */
    if (isGamescope && (maxW == 0 || (maxW >= w && maxH >= h))) return true;
    return false;
  };
  if (!standbyOff) {
    LOGF("vkCreateSwapchainKHR req %ux%u fmt=%d usage=0x%x (15x=%d surf=%ux%u max=%ux%u gs=%d)",
         inW, inH, (int)pCI->imageFormat, (unsigned)pCI->imageUsage, (int)want15x, surfW, surfH, maxW, maxH, (int)isGamescope);
  }
  bool isValidInput = false;
  bool canUpscaleRes = false;
  uint32_t targetOutW = inW, targetOutH = inH;
  if (inW >= 320 && inH >= 180 && inW <= 1440 && inH <= 840) {
    /* Accept ANY render resolution smaller than the real display surface (360p, 480p, 540p, 648p, 720p, 800p, etc.) */
    if (surfW != 0 && surfW != 0xFFFFFFFFu && surfW > inW && surfH > inH) {
      targetOutW = surfW; targetOutH = surfH;
    } else if (isGamescope) {
      if (inW <= 640 && inH <= 400 && surfFits(1280, 720) && !surfFits(1920, 1080)) {
        targetOutW = 1280; targetOutH = 720;
      } else if (surfFits(1920, 1080) && inW < 1920 && inH < 1080) {
        targetOutW = 1920; targetOutH = 1080;
      } else if (surfFits(1280, 720) && inW < 1280 && inH < 720) {
        targetOutW = 1280; targetOutH = 720;
      }
    } else if ((inW == 960 && inH == 540) || (inW == 640 && inH == 360)) {
      targetOutW = inW * 2; targetOutH = inH * 2;
    } else if (inW < 1920 && inH < 1080 && surfFits(1920, 1080)) {
      targetOutW = 1920; targetOutH = 1080;
    }
    if (targetOutW > inW && targetOutH > inH) {
      isValidInput = true;
      if (surfFits(targetOutW, targetOutH)) {
        canUpscaleRes = true;
        if (!standbyOff) {
          outW = targetOutW; outH = targetOutH;
          modCI.imageExtent = {outW, outH};
          modCI.imageUsage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
          wantUpscale = true;
        }
      } else if (!standbyOff) {
        LOGF("Surface cap prevents %ux%u -> %ux%u (surf=%ux%u max=%ux%u gs=%d)",
             inW, inH, targetOutW, targetOutH, surfW, surfH, maxW, maxH, (int)isGamescope);
      }
    }
  }

  bool addedStorage = false, addedMutable = false;
  bool hasAppFmtList = false;
  for (const auto* n = (const VkBaseInStructure*)pCI->pNext; n; n = n->pNext) {
    if (n->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) { hasAppFmtList = true; break; }
  }
  VkFormat viewFmts[2] = { pCI->imageFormat, VK_FORMAT_R8G8B8A8_UNORM };
  VkImageFormatListCreateInfo fmtList{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO, modCI.pNext, 2, viewFmts};
  if (wantUpscale && (surfUsage & VK_IMAGE_USAGE_STORAGE_BIT)) {
    bool fmtNativeStorage = (pCI->imageFormat == VK_FORMAT_R8G8B8A8_UNORM);
    bool fmtMutableStorage = (pCI->imageFormat == VK_FORMAT_B8G8R8A8_UNORM ||
                              pCI->imageFormat == VK_FORMAT_B8G8R8A8_SRGB ||
                              pCI->imageFormat == VK_FORMAT_R8G8B8A8_SRGB);
    if (fmtNativeStorage) {
      modCI.imageUsage |= VK_IMAGE_USAGE_STORAGE_BIT;
      addedStorage = true;
    } else if (fmtMutableStorage && d->hasSwapMutableFmt && !hasAppFmtList && !(pCI->flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR)) {
      modCI.imageUsage |= VK_IMAGE_USAGE_STORAGE_BIT;
      modCI.flags |= VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR;
      modCI.pNext = &fmtList;
      addedStorage = true;
      addedMutable = true;
    }
  }

  VkResult r = d->createSwapchain(dev, &modCI, pA, pSC);
  if (r != VK_SUCCESS && wantUpscale && (addedStorage || addedMutable)) {
    addedStorage = false;
    addedMutable = false;
    modCI.imageUsage &= ~VK_IMAGE_USAGE_STORAGE_BIT;
    modCI.flags &= ~VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR;
    modCI.pNext = pCI->pNext;
    r = d->createSwapchain(dev, &modCI, pA, pSC);
  }
  if (r != VK_SUCCESS && wantUpscale) {
    /* Fallback to original createInfo if surface rejected 2x extent */
    LOGF("createSwapchain %ux%u rejected (rc=%d) -> fallback to %ux%u", outW, outH, (int)r, inW, inH);
    wantUpscale = false;
    r = d->createSwapchain(dev, pCI, pA, pSC);
  }
  bool npuInitFailed = false;
  if (r == VK_SUCCESS && wantUpscale) {
    SwapState* s = new SwapState();
    s->sc = *pSC; s->surface = pCI->surface; s->isGamescopeUpscaled = isGamescope;
    s->fmt = pCI->imageFormat; s->inW = inW; s->inH = inH; s->outW = outW; s->outH = outH;
    s->swapHasStorage = addedStorage || ((pCI->imageUsage & VK_IMAGE_USAGE_STORAGE_BIT) != 0);
    s->swapHasMutable = addedMutable || ((pCI->flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR) != 0);
    uint32_t cnt = 0; d->getSwapchainImages(dev, *pSC, &cnt, nullptr);
    s->realImgs.resize(cnt); d->getSwapchainImages(dev, *pSC, &cnt, s->realImgs.data());
    if (!initSwapNpu(d, s, pCI)) {
      destroySwapState(d, s);
      npuInitFailed = true;
    } else {
      std::lock_guard<std::mutex> lk(gMu);
      gSwap[*pSC] = s;
    }
  }
  if (r == VK_SUCCESS && (!wantUpscale || npuInitFailed) && inW >= 320 && inH >= 180) {
    if (!livePath.empty()) {
      auto* ps = new PassSwap();
      ps->inW = inW; ps->inH = inH;
      ps->targetOutW = targetOutW; ps->targetOutH = targetOutH;
      ps->canUpscaleRes = canUpscaleRes && !npuInitFailed;
      ps->implicitStandby = implicitStandby;
      ps->livePath = livePath;
      if (standbyOff) {
        ps->state = "standby_off";
        ps->outW = inW; ps->outH = inH;
      } else if (npuInitFailed) {
        ps->state = "npu_err";
        ps->outW = outW; ps->outH = outH;
      } else if (isValidInput) {
        ps->state = "surf_cap";
        ps->outW = (maxW > 0 && maxW < 16384) ? maxW : surfW;
        ps->outH = (maxH > 0 && maxH < 16384) ? maxH : surfH;
      } else {
        ps->state = "idle_res";
        ps->outW = inW; ps->outH = inH;
      }
      ps->statusPath = statusPathFromLive(livePath);
      ps->lastStatusWrite = now_ms();
      bool hasActive = false;
      {
        std::lock_guard<std::mutex> lk(gMu);
        gPassSwap[*pSC] = ps;
        hasActive = !gSwap.empty();
      }
      if (!hasActive && ps->state != "standby_off") {
        writeSrStatus(ps->statusPath, ps->state.c_str(), "off", ps->inW, ps->inH, ps->outW, ps->outH, 0.0, "");
      }
    }
  }
  return r;
}

static VKAPI_ATTR void VKAPI_CALL vl_DestroySwapchain(VkDevice dev, VkSwapchainKHR sc, const VkAllocationCallbacks* pA) {
  DevData* d = nullptr; SwapState* s = nullptr; PassSwap* ps = nullptr; bool noMoreSwaps = false;
  {
    std::lock_guard<std::mutex> lk(gMu);
    d = gDev[dispKey(dev)];
    auto it = gSwap.find(sc);
    if (it != gSwap.end()) { s = it->second; gSwap.erase(it); }
    auto pit = gPassSwap.find(sc);
    if (pit != gPassSwap.end()) { ps = pit->second; gPassSwap.erase(pit); }
    noMoreSwaps = gSwap.empty() && gPassSwap.empty();
  }
  if (s) {
    if (noMoreSwaps && !s->statusPath.empty()) unlink(s->statusPath.c_str());
    destroySwapState(d, s);
  }
  if (ps) {
    if (noMoreSwaps && !ps->statusPath.empty()) unlink(ps->statusPath.c_str());
    delete ps;
  }
  d->destroySwapchain(dev, sc, pA);
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_GetSwapchainImages(VkDevice dev, VkSwapchainKHR sc, uint32_t* cnt, VkImage* imgs) {
  DevData* d = nullptr; SwapState* s = nullptr;
  { std::lock_guard<std::mutex> lk(gMu); d = gDev[dispKey(dev)]; auto it = gSwap.find(sc); if (it != gSwap.end()) s = it->second; }
  if (s && s->active) {
    uint32_t n = (uint32_t)s->virtImgs.size();
    if (!imgs) { *cnt = n; return VK_SUCCESS; }
    uint32_t w = *cnt < n ? *cnt : n;
    for (uint32_t i = 0; i < w; i++) imgs[i] = s->virtImgs[i];
    *cnt = w;
    return w < n ? VK_INCOMPLETE : VK_SUCCESS;
  }
  return d->getSwapchainImages(dev, sc, cnt, imgs);
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_AcquireNextImage(VkDevice dev, VkSwapchainKHR sc, uint64_t timeout, VkSemaphore sem, VkFence fence, uint32_t* pIdx) {
  DevData* d = nullptr; bool active = false;
  {
    std::lock_guard<std::mutex> lk(gMu);
    d = gDev[dispKey(dev)];
    auto it = gSwap.find(sc);
    if (it != gSwap.end() && it->second && it->second->active) active = true;
  }
  VkResult r = d->acquireNextImage(dev, sc, timeout, sem, fence, pIdx);
  if (active && r != VK_SUCCESS) {
    LOGF("acquireNextImage rc=%d (idx=%u)", (int)r, pIdx ? *pIdx : 999u);
    if (r == VK_SUBOPTIMAL_KHR) r = VK_SUCCESS;
  }
  return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_AcquireNextImage2(VkDevice dev, const VkAcquireNextImageInfoKHR* pInfo, uint32_t* pIdx) {
  DevData* d = nullptr; bool active = false;
  {
    std::lock_guard<std::mutex> lk(gMu);
    d = gDev[dispKey(dev)];
    if (pInfo) {
      auto it = gSwap.find(pInfo->swapchain);
      if (it != gSwap.end() && it->second && it->second->active) active = true;
    }
  }
  VkResult r = d->acquireNextImage2(dev, pInfo, pIdx);
  if (active && r != VK_SUCCESS) {
    LOGF("acquireNextImage2 rc=%d (idx=%u)", (int)r, pIdx ? *pIdx : 999u);
    if (r == VK_SUBOPTIMAL_KHR) r = VK_SUCCESS;
  }
  return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_QueuePresent(VkQueue q, const VkPresentInfoKHR* pPI) {
  DevData* d = nullptr; SwapState* s = nullptr; PassSwap* ps = nullptr; bool anyActive = false;
  {
    std::lock_guard<std::mutex> lk(gMu);
    d = gDev[dispKey(q)];
    anyActive = !gSwap.empty();
    if (pPI->swapchainCount >= 1) {
      auto it = gSwap.find(pPI->pSwapchains[0]);
      if (it != gSwap.end()) s = it->second;
      else {
        auto pit = gPassSwap.find(pPI->pSwapchains[0]);
        if (pit != gPassSwap.end()) ps = pit->second;
      }
    }
  }
  if (!s || !s->active || pPI->swapchainCount != 1) {
    bool triggerOod = false;
    if (ps && !anyActive) {
      double now = now_ms();
      if (!ps->livePath.empty() && (now - ps->lastLivePoll) >= 400.0) {
        ps->lastLivePoll = now;
        struct stat st{};
        if (stat(ps->livePath.c_str(), &st) == 0) {
          uint64_t stamp = ((uint64_t)st.st_mtim.tv_sec * 1000000000ULL + (uint64_t)st.st_mtim.tv_nsec) ^ ((uint64_t)st.st_size << 1);
          if (stamp != ps->liveStamp) {
            ps->liveStamp = stamp;
            LiveCfg lc = readLiveCfg(ps->livePath);
            std::string nm = normalizeSrModel(lc.sr);
            bool srOn = (!nm.empty() && nm != "off");
            if (srOn && ps->state == "standby_off") {
              if (ps->canUpscaleRes && !ps->sentOod) {
                ps->sentOod = true;
                triggerOod = true;
                LOGF("ZERO-RESTART LIVE ON (%s): requesting swapchain recreate %ux%u -> %ux%u",
                     nm.c_str(), ps->inW, ps->inH, ps->targetOutW, ps->targetOutH);
              } else {
                ps->state = "idle_res";
                ps->lastStatusWrite = now;
                if (!ps->statusPath.empty()) {
                  writeSrStatus(ps->statusPath, ps->state.c_str(), "off", ps->inW, ps->inH, ps->outW, ps->outH, 0.0, "");
                }
              }
            } else if (!srOn && ps->implicitStandby && ps->state != "standby_off") {
              ps->state = "standby_off";
              ps->sentOod = false;
              if (!ps->statusPath.empty()) unlink(ps->statusPath.c_str());
            }
          }
        } else if (ps->implicitStandby && ps->state != "standby_off") {
          ps->liveStamp = 0;
          ps->state = "standby_off";
          ps->sentOod = false;
          if (!ps->statusPath.empty()) unlink(ps->statusPath.c_str());
        }
      }
      if (!triggerOod && ps->state != "standby_off" && !ps->statusPath.empty() && (now - ps->lastStatusWrite) >= 1000.0) {
        ps->lastStatusWrite = now;
        writeSrStatus(ps->statusPath, ps->state.c_str(), "off", ps->inW, ps->inH, ps->outW, ps->outH, 0.0, "");
      }
    }
    VkResult pr = d->queuePresent(q, pPI);
    if (triggerOod && (pr == VK_SUCCESS || pr == VK_SUBOPTIMAL_KHR)) {
      if (pPI->pResults && pPI->swapchainCount >= 1) pPI->pResults[0] = VK_ERROR_OUT_OF_DATE_KHR;
      return VK_ERROR_OUT_OF_DATE_KHR;
    }
    return pr;
  }

  uint32_t idx = pPI->pImageIndices[0];
  VkImage vImg = s->virtImgs[idx];
  VkImage rImg = s->realImgs[idx];

  /* Poll live toggle file (ON/OFF bilinear bypass, or Performance<->Ultra hot-swap) */
  if (s->liveMode) {
    double now = now_ms();
    if (now - s->lastLivePoll >= 150.0) {
      s->lastLivePoll = now;
      struct stat st{};
      if (stat(s->livePath.c_str(), &st) == 0) {
        uint64_t stamp = ((uint64_t)st.st_mtim.tv_sec * 1000000000ULL + (uint64_t)st.st_mtim.tv_nsec) ^ ((uint64_t)st.st_size << 1);
        if (stamp != s->liveStamp) {
          s->liveStamp = stamp;
          LiveCfg lc = readLiveCfg(s->livePath);
          if (lc.preAA >= 0 && lc.preAA != s->preAA) {
            s->preAA = lc.preAA;
            LOGF("LIVE PREAA %s (%ux%u -> %ux%u)", s->preAA ? "ON" : "OFF", s->inW, s->inH, s->outW, s->outH);
          }
          if (lc.temporalAlpha >= 0.05f && lc.temporalAlpha != s->temporalAlpha) {
            s->temporalAlpha = lc.temporalAlpha;
            LOGF("LIVE TEMPORAL_ALPHA %.2f", s->temporalAlpha);
          }
          if (lc.temporal >= 0 && (lc.temporal != 0) != s->temporalEnabled) {
            bool wantTemp = (lc.temporal != 0);
            waitSrAsync(s);
            if (d->devWaitIdle) d->devWaitIdle(d->dev);
            s->packInFlight[0] = s->packInFlight[1] = false;
            s->unpackInFlight[0] = s->unpackInFlight[1] = false;
            resetTemporalHistory(s);
            if (wantTemp) {
              if (s->temporalInited || initTemporalResources(d, s)) {
                s->temporalEnabled = true;
                LOGF("LIVE TEMPORAL ON (flow=%s alpha=%.2f)",
                     s->flowNpu ? s->flowSock.c_str() : "static-fallback", s->temporalAlpha);
              } else {
                LOGF("LIVE TEMPORAL ON failed -> staying spatial-only");
                s->temporalEnabled = false;
              }
            } else {
              s->temporalEnabled = false;
              LOGF("LIVE TEMPORAL OFF");
            }
          }
          if (!lc.sr.empty()) {
            std::string nm = normalizeSrModel(lc.sr);
            bool newEn = (nm != "off" && !nm.empty());
            if (newEn != s->srEnabled) {
              waitSrAsync(s);
              s->srHasOutput = false;
              s->npuSlot = 0;
              resetTemporalHistory(s);
              s->srEnabled = newEn;
              LOGF("LIVE %s (%ux%u -> %ux%u %s)", newEn ? "ON" : "OFF", s->inW, s->inH, s->outW, s->outH,
                   newEn ? ("@" + s->activeSock).c_str() : "bilinear bypass");
            }
            if (newEn && nm != s->srModel) {
              waitSrAsync(s);
              s->srHasOutput = false;
              s->npuSlot = 0;
              resetTemporalHistory(s);
              if (d->devWaitIdle) d->devWaitIdle(d->dev);
              s->packInFlight[0] = s->packInFlight[1] = false;
              s->unpackInFlight[0] = s->unpackInFlight[1] = false;
              std::string ns;
              if (connectSrNpuBuf(d, s, nm, ns)) {
                rebindSrDescriptors(d, s);
                LOGF("LIVE SWITCH %ux%u -> NPU(%ux%u->%ux%u) @%s (model=%s s2d4=%d preAA=%d pp2=%d)",
                     s->inW, s->inH, s->netInW, s->netInH, s->netOutW, s->netOutH, ns.c_str(),
                     s->srModel.c_str(), (int)s->isS2d4, s->preAA, (int)s->hasPp2);
              }
            }
            if (!s->statusPath.empty()) {
              const char* md = !s->srEnabled ? "off" : s->srModel.c_str();
              writeSrStatus(s->statusPath, s->srEnabled ? "active" : "bypass", md, s->inW, s->inH, s->outW, s->outH, s->srLastNpuMs, s->activeSock);
              s->lastStatusWrite = now;
            }
          }
        }
      }
    }
  }

  auto maskPresentRes = [&](VkResult pr, VkPresentInfoKHR* piPtr) -> VkResult {
    if (pr == VK_SUBOPTIMAL_KHR) pr = VK_SUCCESS;
    if (piPtr->pResults && piPtr->pResults[0] == VK_SUBOPTIMAL_KHR) piPtr->pResults[0] = VK_SUCCESS;
    /* Gamescope WSI commits the upscaled 1080p buffer cleanly, then returns VK_ERROR_OUT_OF_DATE_KHR
     * solely because swapchain extent (1920x1080) != XWayland window size (960x540). Mask it ONLY when
     * the underlying surface is still at our virtual input size (inW x inH); pass through real resizes! */
    if (pr == VK_ERROR_OUT_OF_DATE_KHR && s->isGamescopeUpscaled && s->surface && d->id && d->id->getSurfCaps) {
      VkSurfaceCapabilitiesKHR caps{};
      if (d->id->getSurfCaps(d->pdev, s->surface, &caps) == VK_SUCCESS &&
          caps.currentExtent.width == s->inW && caps.currentExtent.height == s->inH) {
        pr = VK_SUCCESS;
        if (piPtr->pResults && piPtr->pResults[0] == VK_ERROR_OUT_OF_DATE_KHR) piPtr->pResults[0] = VK_SUCCESS;
      }
    }
    return pr;
  };

  /* Live OFF bypass: fast GPU bilinear blit vImg -> rImg for instant zero-restart A/B comparison */
  if (!s->srEnabled) {
    int p = s->parity;
    s->parity = p ^ 1;
    if (s->unpackInFlight[p]) {
      d->waitFences(d->dev, 1, &s->fenceUnpack[p], VK_TRUE, 1000000000ULL);
      s->unpackInFlight[p] = false;
    }
    d->resetFences(d->dev, 1, &s->fenceUnpack[p]);
    d->resetCb(s->cbUnpack[p], 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    d->beginCb(s->cbUnpack[p], &bi);
    imgBar(d, s->cbUnpack[p], vImg, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
           VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    imgBar(d, s->cbUnpack[p], rImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
           0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkImageBlit blit{};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[1] = {(int32_t)s->inW, (int32_t)s->inH, 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstOffsets[1] = {(int32_t)s->outW, (int32_t)s->outH, 1};
    d->cmdBlitImage(s->cbUnpack[p], vImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
    imgBar(d, s->cbUnpack[p], vImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
           VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    imgBar(d, s->cbUnpack[p], rImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
           VK_ACCESS_TRANSFER_WRITE_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    d->endCb(s->cbUnpack[p]);

    std::vector<VkPipelineStageFlags> wStages(pPI->waitSemaphoreCount, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, pPI->waitSemaphoreCount, pPI->pWaitSemaphores,
                    wStages.empty() ? nullptr : wStages.data(), 1, &s->cbUnpack[p], 1, &s->semDone[p]};
    d->queueSubmit(q, 1, &si, s->fenceUnpack[p]);
    s->unpackInFlight[p] = true;

    VkPresentInfoKHR pi = *pPI;
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &s->semDone[p];
    if (!s->statusPath.empty()) {
      double nowB = now_ms();
      if (nowB - s->lastStatusWrite >= 1000.0) {
        s->lastStatusWrite = nowB;
        writeSrStatus(s->statusPath, "bypass", "off", s->inW, s->inH, s->outW, s->outH, 0.0, s->activeSock);
      }
    }
    return maskPresentRes(d->queuePresent(q, &pi), &pi);
  }

  /* Helper to record GPU pack (vImg -> npuBuf[in[slot]], plus optional T-NPUSR flow pack) */
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
  auto submitPack = [&](int sl) {
    if (s->packInFlight[sl]) {
      d->waitFences(d->dev, 1, &s->fencePack[sl], VK_TRUE, 1000000000ULL);
      s->packInFlight[sl] = false;
    }
    d->resetFences(d->dev, 1, &s->fencePack[sl]);
    d->resetCb(s->cbPack[sl], 0);
    d->beginCb(s->cbPack[sl], &bi);
    imgBar(d, s->cbPack[sl], vImg, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
           VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    d->cmdBindPipe(s->cbPack[sl], VK_PIPELINE_BIND_POINT_COMPUTE, s->pPack);
    d->cmdBindDs(s->cbPack[sl], VK_PIPELINE_BIND_POINT_COMPUTE, s->plPack, 0, 1, &s->dsPack[sl][idx], 0, nullptr);
    if (s->isS2d4) {
      int pc1[3] = {(int)(s->netInW / 4), (int)(s->netInH / 4), s->preAA};
      d->cmdPushConst(s->cbPack[sl], s->plPack, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, pc1);
      d->cmdDispatch(s->cbPack[sl], (s->netInW / 4 + 7) / 8, (s->netInH / 4 + 7) / 8, 1);
    } else {
      int pc1[3] = {(int)s->netInW, (int)s->netInH, s->preAA};
      d->cmdPushConst(s->cbPack[sl], s->plPack, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, pc1);
      d->cmdDispatch(s->cbPack[sl], (s->netInW / 4 + 7) / 8, (s->netInH + 7) / 8, 1);
    }

    VkBufferMemoryBarrier bbs[2] = {};
    uint32_t bbCnt = 1;
    bbs[0] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
              VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
              VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
              s->npuBuf, s->inOff[sl], s->npuBytes[0]};

    s->flowSlotPending[sl] = false;
    if (s->temporalEnabled && s->temporalInited && s->flowNpu && s->pPackFlow) {
      int fsl = s->flowHasPp2 ? sl : 0;
      bool initOnly = !s->flowSnapValid;
      int curSp = initOnly ? 0 : (s->flowSnapParity ^ 1);
      int prevSp = curSp ^ 1;
      if (initOnly) {
        imgBar(d, s->cbPack[sl], s->lowSnapImg[prevSp], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               0, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
      }
      imgBar(d, s->cbPack[sl], s->lowSnapImg[curSp], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
             VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
      d->cmdBindPipe(s->cbPack[sl], VK_PIPELINE_BIND_POINT_COMPUTE, s->pPackFlow);
      d->cmdBindDs(s->cbPack[sl], VK_PIPELINE_BIND_POINT_COMPUTE, s->plPackFlow, 0, 1, &s->dsPackFlow[fsl][curSp][idx], 0, nullptr);
      int pcF[4] = {(int)s->flowW, (int)s->flowPadH, (int)s->flowActH, initOnly ? 1 : 0};
      d->cmdPushConst(s->cbPack[sl], s->plPackFlow, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pcF);
      d->cmdDispatch(s->cbPack[sl], (s->flowW + 15) / 16, (s->flowPadH + 15) / 16, 1);
      imgBar(d, s->cbPack[sl], s->lowSnapImg[curSp], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
      if (!initOnly) {
        bbs[1] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                  VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                  VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                  s->flowBuf, s->flowInOff[fsl], s->flowBytes[0]};
        bbCnt = 2;
        s->flowSlotPending[sl] = true;
      }
      s->flowSnapValid = true;
      s->flowSnapParity = curSp;
    }

    d->cmdBarrier(s->cbPack[sl], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, bbCnt, bbs, 0, nullptr);
    imgBar(d, s->cbPack[sl], vImg, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
           VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    d->endCb(s->cbPack[sl]);

    std::vector<VkPipelineStageFlags> wStages(pPI->waitSemaphoreCount, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    VkSubmitInfo si1{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, pPI->waitSemaphoreCount, pPI->pWaitSemaphores,
                     wStages.empty() ? nullptr : wStages.data(), 1, &s->cbPack[sl], 0, nullptr};
    d->queueSubmit(q, 1, &si1, s->fencePack[sl]);
    s->packInFlight[sl] = true;
  };

  auto submitUnpack = [&](int sl, int p) {
    if (s->unpackInFlight[p]) {
      d->waitFences(d->dev, 1, &s->fenceUnpack[p], VK_TRUE, 1000000000ULL);
      s->unpackInFlight[p] = false;
    }
    d->resetFences(d->dev, 1, &s->fenceUnpack[p]);
    d->resetCb(s->cbUnpack[p], 0);
    d->beginCb(s->cbUnpack[p], &bi);

    bool doTemporal = (s->temporalEnabled && s->temporalInited && s->pTempRes != VK_NULL_HANDLE);
    bool useFlow = (doTemporal && s->flowNpu && s->pDecFlow && s->flowSlotReady[sl] && s->histValid);
    int fsl = s->flowHasPp2 ? sl : 0;

    VkBufferMemoryBarrier bbInval[2] = {};
    uint32_t bbCnt = 1;
    bbInval[0] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                  VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                  VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                  s->npuBuf, s->outOff[sl], s->npuBytes[1]};
    if (useFlow) {
      bbInval[1] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    s->flowBuf, s->flowOutOff[fsl], s->flowBytes[1]};
      bbCnt = 2;
    }
    d->cmdBarrier(s->cbUnpack[p], VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, bbCnt, bbInval, 0, nullptr);

    bool doDir = s->canDirectUnpack && idx < s->dsUnpackDir[sl].size();
    VkImage dstImg = doDir ? rImg : s->outTmpImg[p];

    auto dispatchUnpack = [&](VkDescriptorSet uDs, int uSwapRB) {
      d->cmdBindPipe(s->cbUnpack[p], VK_PIPELINE_BIND_POINT_COMPUTE, s->pUnpack);
      d->cmdBindDs(s->cbUnpack[p], VK_PIPELINE_BIND_POINT_COMPUTE, s->plUnpack, 0, 1, &uDs, 0, nullptr);
      if (s->isD2s3) {
        int pc2[4] = {(int)(s->netInW / 2), (int)(s->netInH / 2), uSwapRB, s->rcas};
        d->cmdPushConst(s->cbUnpack[p], s->plUnpack, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc2);
        d->cmdDispatch(s->cbUnpack[p], (s->netInW / 2 + 15) / 16, (s->netInH / 2 + 15) / 16, 1);
      } else if (s->isD2s2) {
        int pc2[4] = {(int)s->netInW, (int)s->netInH, uSwapRB, s->rcas};
        d->cmdPushConst(s->cbUnpack[p], s->plUnpack, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc2);
        d->cmdDispatch(s->cbUnpack[p], (s->netInW + 15) / 16, (s->netInH + 15) / 16, 1);
      } else if (s->isRgba4) {
        int pc2[4] = {(int)s->netOutW, (int)s->netOutH, uSwapRB, s->rcas};
        d->cmdPushConst(s->cbUnpack[p], s->plUnpack, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc2);
        d->cmdDispatch(s->cbUnpack[p], (s->netOutW + 15) / 16, (s->netOutH + 15) / 16, 1);
      } else {
        int pc2[4] = {(int)s->netOutW, (int)s->netOutH, uSwapRB, s->rcas};
        d->cmdPushConst(s->cbUnpack[p], s->plUnpack, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc2);
        d->cmdDispatch(s->cbUnpack[p], (s->netOutW / 4 + 15) / 16, (s->netOutH + 15) / 16, 1);
      }
    };

    if (!doTemporal) {
      VkDescriptorSet uDs = doDir ? s->dsUnpackDir[sl][idx] : s->dsUnpack[sl][p];
      imgBar(d, s->cbUnpack[p], dstImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
             0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
      dispatchUnpack(uDs, s->swapRB);
    } else {
      /* 1) Decode optional optical flow -> flowImg (R16G16_SFLOAT) */
      if (useFlow) {
        imgBar(d, s->cbUnpack[p], s->flowImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
               VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        d->cmdBindPipe(s->cbUnpack[p], VK_PIPELINE_BIND_POINT_COMPUTE, s->pDecFlow);
        d->cmdBindDs(s->cbUnpack[p], VK_PIPELINE_BIND_POINT_COMPUTE, s->plDecFlow, 0, 1, &s->dsDecFlow[fsl], 0, nullptr);
        struct { int w; int h; float invW; float invH; } pcDf = {
          (int)s->flowW, (int)s->flowActH, 1.0f / (float)s->flowW, 1.0f / (float)s->flowActH
        };
        d->cmdPushConst(s->cbUnpack[p], s->plDecFlow, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pcDf);
        d->cmdDispatch(s->cbUnpack[p], (s->flowW + 15) / 16, (s->flowActH + 15) / 16, 1);
        imgBar(d, s->cbUnpack[p], s->flowImg, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        s->flowImgInited = true;
      } else if (!s->flowImgInited) {
        imgBar(d, s->cbUnpack[p], s->flowImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               0, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        s->flowImgInited = true;
      }

      /* 2) Unpack current SR output -> srCurImg (canonical RGB, swapRB=0) */
      imgBar(d, s->cbUnpack[p], s->srCurImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
             VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
      dispatchUnpack(s->dsUnpackTemp[sl], 0);
      imgBar(d, s->cbUnpack[p], s->srCurImg, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

      /* 3) Temporal resolve (8x8 Wave64 FP16) -> histImg[hCur] (RGB) + dstImg (swapRB) */
      int hCur = s->histParity;
      int hPrev = hCur ^ 1;
      if (!s->histImgInited[hPrev]) {
        imgBar(d, s->cbUnpack[p], s->histImg[hPrev], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               0, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        s->histImgInited[hPrev] = true;
      }
      imgBar(d, s->cbUnpack[p], s->histImg[hCur], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
             VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
      imgBar(d, s->cbUnpack[p], dstImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
             0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

      VkDescriptorSet tDs = (doDir && idx < s->dsTempResDir[hCur].size())
          ? s->dsTempResDir[hCur][idx] : s->dsTempResTmp[hCur][p];
      d->cmdBindPipe(s->cbUnpack[p], VK_PIPELINE_BIND_POINT_COMPUTE, s->pTempRes);
      d->cmdBindDs(s->cbUnpack[p], VK_PIPELINE_BIND_POINT_COMPUTE, s->plTempRes, 0, 1, &tDs, 0, nullptr);
      struct {
        int outW, outH, swapRB, hasFlow, histValid;
        float baseAlpha, flowScale, pad;
      } pcTr = {
        (int)s->netOutW, (int)s->netOutH, s->swapRB, useFlow ? 1 : 0, s->histValid ? 1 : 0,
        s->temporalAlpha, s->temporalFlowScale, 0.0f
      };
      d->cmdPushConst(s->cbUnpack[p], s->plTempRes, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, &pcTr);
      d->cmdDispatch(s->cbUnpack[p], (s->netOutW + 7) / 8, (s->netOutH + 7) / 8, 1);

      imgBar(d, s->cbUnpack[p], s->histImg[hCur], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
      s->histImgInited[hCur] = true;
      s->histParity = hPrev;
      s->histValid = true;
    }
    if (doDir) {
      imgBar(d, s->cbUnpack[p], rImg, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
             VK_ACCESS_SHADER_WRITE_BIT, 0, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    } else {
      imgBar(d, s->cbUnpack[p], s->outTmpImg[p], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
             VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
      imgBar(d, s->cbUnpack[p], rImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
             0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
      if (s->canCopyOut) {
        VkImageCopy cp{};
        cp.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cp.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cp.extent = {s->outW, s->outH, 1};
        d->cmdCopyImage(s->cbUnpack[p], s->outTmpImg[p], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
      } else {
        bool exactOut = (s->outW == s->netOutW && s->outH == s->netOutH);
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[1] = {(int32_t)s->netOutW, (int32_t)s->netOutH, 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[1] = {(int32_t)s->outW, (int32_t)s->outH, 1};
        d->cmdBlitImage(s->cbUnpack[p], s->outTmpImg[p], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, exactOut ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
      }
      imgBar(d, s->cbUnpack[p], rImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
             VK_ACCESS_TRANSFER_WRITE_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    }
    d->endCb(s->cbUnpack[p]);

    VkSubmitInfo si2{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &s->cbUnpack[p], 1, &s->semDone[p]};
    d->queueSubmit(q, 1, &si2, s->fenceUnpack[p]);
    s->unpackInFlight[p] = true;
  };

  int p = s->parity;
  s->parity = p ^ 1;
  double t0 = now_ms(), waitMs = 0.0, npuMs = 0.0, unpMs = 0.0;
  int deferKickSl = -1;
  bool deferKickFlow = false;
  int deferKickFlowSlot = 0;
  VkFence deferKickFence = VK_NULL_HANDLE;

  if (s->asyncSr && s->srWorker.joinable()) {
    if (!s->srHasOutput) {
      /* Bootstrap Frame 0 synchronously once on slot 0 */
      submitPack(0);
      d->waitFences(d->dev, 1, &s->fencePack[0], VK_TRUE, 1000000000ULL);
      s->packInFlight[0] = false;
      double tn0 = now_ms();
      if (s->hasPp2) {
        if (fsr4npu_kick_slots(s->npu, 0, 0) == 0) fsr4npu_wait(s->npu, 1000);
        npuMs = now_ms() - tn0;
      } else {
        fsr4npu_stats nst{};
        fsr4npu_run(s->npu, -1, 1000, &nst);
        npuMs = nst.exec_ns ? (nst.exec_ns / 1e6) : (now_ms() - tn0);
      }
      s->flowSlotReady[0] = false;
      s->srHasOutput = true;
      s->npuSlot = s->hasPp2 ? 1 : 0;
      submitUnpack(0, p);
      unpMs = now_ms() - t0;
    } else if (s->hasPp2) {
      /* Hardware Ping-Pong 2-slot pipelining (SR+FG priority-ordered):
       * 1) Wait for Frame N-1 NPU on prevSlot (already overlapping with GPU render!).
       * 2) Submit Unpack(N-1) FIRST (zero dependency on Frame N's render semaphore!) so
       *    downstream VELA_FSR4FG / Gamescope gets rImg immediately.
       * 3) Submit Pack(N) on disjoint slot.
       * 4) Defer kickSrAsync(N) until AFTER queuePresent so VELA_FSR4FG's 8ms NPU job enters
       *    fsr4npud FIRST (eliminating 3.3ms head-of-line blocking before FrameGen warp/present!). */
      int sl = s->npuSlot;
      int prevSl = sl ^ 1;
      s->npuSlot = prevSl;
      double tw0 = now_ms();
      waitSrAsync(s);
      double t1 = now_ms();
      waitMs = t1 - tw0;
      npuMs = s->srLastNpuMs;
      submitUnpack(prevSl, p);
      submitPack(sl);
      deferKickSl = sl;
      deferKickFlow = (s->temporalEnabled && s->temporalInited && s->flowNpu && s->flowSlotPending[sl]);
      deferKickFlowSlot = s->flowHasPp2 ? sl : 0;
      if (deferKickFlow && !s->flowHasPp2) deferKickFence = s->fenceUnpack[p];
      unpMs = now_ms() - t1;
    } else {
      waitSrAsync(s);
      double t1 = now_ms();
      waitMs = t1 - t0;
      npuMs = s->srLastNpuMs;
      submitUnpack(0, p);
      submitPack(0);
      deferKickSl = 0;
      deferKickFlow = (s->temporalEnabled && s->temporalInited && s->flowNpu && s->flowSlotPending[0]);
      deferKickFlowSlot = 0;
      deferKickFence = s->fenceUnpack[p];
      unpMs = now_ms() - t1;
    }
  } else {
    submitPack(0);
    d->waitFences(d->dev, 1, &s->fencePack[0], VK_TRUE, 1000000000ULL);
    s->packInFlight[0] = false;
    double t1 = now_ms();
    waitMs = t1 - t0;
    int prevP = p ^ 1;
    if (s->unpackInFlight[prevP]) {
      d->waitFences(d->dev, 1, &s->fenceUnpack[prevP], VK_TRUE, 1000000000ULL);
      s->unpackInFlight[prevP] = false;
    }
    bool runFlowSync = (s->temporalEnabled && s->temporalInited && s->flowNpu && s->flowSlotPending[0]);
    bool flowKicked = false;
    if (runFlowSync) {
      int fr = s->flowHasPp2 ? fsr4npu_kick_slots(s->flowNpu, 0, 0) : fsr4npu_kick(s->flowNpu);
      flowKicked = (fr == 0);
    }
    fsr4npu_stats nst{};
    fsr4npu_run(s->npu, -1, 1000, &nst);
    double t2 = now_ms();
    npuMs = (nst.exec_ns > 0) ? (nst.exec_ns / 1e6) : (t2 - t1);
    s->flowSlotReady[0] = (flowKicked && fsr4npu_wait(s->flowNpu, 1000) == 0);
    submitUnpack(0, p);
    unpMs = now_ms() - t2;
  }

  s->frames++; s->sumPack += waitMs; s->sumNpu += npuMs; s->sumUnpack += unpMs;
  if (!s->statusPath.empty()) {
    double nowA = now_ms();
    if (nowA - s->lastStatusWrite >= 1000.0) {
      s->lastStatusWrite = nowA;
      const char* md = s->srModel.c_str();
      writeSrStatus(s->statusPath, "active", md, s->inW, s->inH, s->outW, s->outH, npuMs, s->activeSock);
    }
  }
  if (s->frames % 300 == 0) {
    LOGF("%llu frames (async=%d pp2=%d dir=%d temporal=%d): avg wait=%.2fms npu=%.2fms submit=%.2fms",
         (unsigned long long)s->frames, (int)s->asyncSr, (int)s->hasPp2, (int)s->canDirectUnpack,
         (int)s->temporalEnabled, s->sumPack / s->frames, s->sumNpu / s->frames, s->sumUnpack / s->frames);
  }

  /* Overlap NPU SR with Gamescope VBlank wait whenever FrameGen is NOT actively running!
   * Only defer kick until after queuePresent when FrameGen is live so FG's NPU job enters fsr4npud first. */
  if (deferKickSl >= 0 && !isFgLiveActive(s)) {
    kickSrAsync(s, deferKickSl, deferKickFence, deferKickFlow, deferKickFlowSlot);
    deferKickSl = -1;
  }
  VkPresentInfoKHR pi = *pPI;
  pi.waitSemaphoreCount = 1;
  pi.pWaitSemaphores = &s->semDone[p];
  VkResult pr = maskPresentRes(d->queuePresent(q, &pi), &pi);
  if (deferKickSl >= 0) kickSrAsync(s, deferKickSl, deferKickFence, deferKickFlow, deferKickFlowSlot);
  return pr;
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_CreateInstance(const VkInstanceCreateInfo* pCI, const VkAllocationCallbacks* pA, VkInstance* pI) {
  auto* li = (VkLayerInstanceCreateInfo*)pCI->pNext;
  while (li && !(li->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && li->function == VK_LAYER_LINK_INFO))
    li = (VkLayerInstanceCreateInfo*)li->pNext;
  if (!li) return VK_ERROR_INITIALIZATION_FAILED;
  auto gipa = li->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  li->u.pLayerInfo = li->u.pLayerInfo->pNext;
  auto createInst = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
  VkResult r = createInst(pCI, pA, pI);
  if (r != VK_SUCCESS) return r;
  auto* id = new InstData{};
  id->inst = *pI; id->gipa = gipa;
  id->destroyInstance = (PFN_vkDestroyInstance)gipa(*pI, "vkDestroyInstance");
  id->getPhysMemProps = (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(*pI, "vkGetPhysicalDeviceMemoryProperties");
  id->getSurfCaps = (PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR)gipa(*pI, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
  id->getSurfCaps2 = (PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR)gipa(*pI, "vkGetPhysicalDeviceSurfaceCapabilities2KHR");
  id->getQueueFamProps = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)gipa(*pI, "vkGetPhysicalDeviceQueueFamilyProperties");
  std::lock_guard<std::mutex> lk(gMu);
  gInst[dispKey(*pI)] = id;
  return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL vl_DestroyInstance(VkInstance inst, const VkAllocationCallbacks* pA) {
  InstData* id = nullptr;
  { std::lock_guard<std::mutex> lk(gMu); auto it = gInst.find(dispKey(inst)); if (it != gInst.end()) { id = it->second; gInst.erase(it); } }
  if (id) { id->destroyInstance(inst, pA); delete id; }
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_CreateDevice(VkPhysicalDevice pdev, const VkDeviceCreateInfo* pCI, const VkAllocationCallbacks* pA, VkDevice* pD) {
  auto* li = (VkLayerDeviceCreateInfo*)pCI->pNext;
  while (li && !(li->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && li->function == VK_LAYER_LINK_INFO))
    li = (VkLayerDeviceCreateInfo*)li->pNext;
  if (!li) return VK_ERROR_INITIALIZATION_FAILED;
  auto gipa = li->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  auto gdpa = li->u.pLayerInfo->pfnNextGetDeviceProcAddr;
  li->u.pLayerInfo = li->u.pLayerInfo->pNext;

  /* Ensure dma-buf external memory extensions are enabled */
  std::vector<const char*> exts(pCI->ppEnabledExtensionNames, pCI->ppEnabledExtensionNames + pCI->enabledExtensionCount);
  auto addExt = [&](const char* e) {
    for (auto* x : exts) if (!strcmp(x, e)) return;
    exts.push_back(e);
  };
  addExt("VK_KHR_external_memory");
  addExt("VK_KHR_external_memory_fd");
  addExt("VK_EXT_external_memory_dma_buf");
  std::vector<const char*> extsMut = exts;
  auto addExtM = [&](const char* e) {
    for (auto* x : extsMut) if (!strcmp(x, e)) return;
    extsMut.push_back(e);
  };
  addExtM("VK_KHR_swapchain_mutable_format");
  addExtM("VK_KHR_image_format_list");

  auto createDev = (PFN_vkCreateDevice)gipa(VK_NULL_HANDLE, "vkCreateDevice");
  VkDeviceCreateInfo modCI = *pCI;
  bool hasSwapMut = false;
  bool hasImgFmtList = false;
  modCI.enabledExtensionCount = (uint32_t)extsMut.size();
  modCI.ppEnabledExtensionNames = extsMut.data();
  VkResult r = createDev(pdev, &modCI, pA, pD);
  if (r == VK_SUCCESS) {
    hasSwapMut = true;
    hasImgFmtList = true;
  } else {
    std::vector<const char*> extsFmt = exts;
    bool alreadyFmt = false;
    for (auto* x : extsFmt) if (!strcmp(x, "VK_KHR_image_format_list")) { alreadyFmt = true; break; }
    if (!alreadyFmt) extsFmt.push_back("VK_KHR_image_format_list");
    modCI.enabledExtensionCount = (uint32_t)extsFmt.size();
    modCI.ppEnabledExtensionNames = extsFmt.data();
    r = createDev(pdev, &modCI, pA, pD);
    if (r == VK_SUCCESS) {
      hasImgFmtList = true;
    } else {
      modCI.enabledExtensionCount = (uint32_t)exts.size();
      modCI.ppEnabledExtensionNames = exts.data();
      r = createDev(pdev, &modCI, pA, pD);
      if (r != VK_SUCCESS) r = createDev(pdev, pCI, pA, pD);
    }
  }
  if (r != VK_SUCCESS) return r;

  auto* d = new DevData{};
  d->dev = *pD; d->pdev = pdev; d->gdpa = gdpa;
  d->hasSwapMutableFmt = hasSwapMut;
  d->hasImageFmtList = hasImgFmtList;
  { std::lock_guard<std::mutex> lk(gMu); d->id = gInst[dispKey(pdev)]; }
  d->id->getPhysMemProps(pdev, &d->mp);
  d->qf = pCI->queueCreateInfoCount ? pCI->pQueueCreateInfos[0].queueFamilyIndex : 0;

#define LD(f, n) d->f = (decltype(d->f))gdpa(*pD, n)
  LD(destroyDevice, "vkDestroyDevice");
  LD(createSwapchain, "vkCreateSwapchainKHR");
  LD(destroySwapchain, "vkDestroySwapchainKHR");
  LD(getSwapchainImages, "vkGetSwapchainImagesKHR");
  LD(acquireNextImage, "vkAcquireNextImageKHR");
  LD(acquireNextImage2, "vkAcquireNextImage2KHR");
  LD(queuePresent, "vkQueuePresentKHR");
  LD(getMemFdProps, "vkGetMemoryFdPropertiesKHR");
  LD(createImage, "vkCreateImage"); LD(destroyImage, "vkDestroyImage");
  LD(getImageMemReq, "vkGetImageMemoryRequirements");
  LD(allocMem, "vkAllocateMemory"); LD(freeMem, "vkFreeMemory");
  LD(bindImageMem, "vkBindImageMemory");
  LD(createImageView, "vkCreateImageView"); LD(destroyImageView, "vkDestroyImageView");
  LD(createBuffer, "vkCreateBuffer"); LD(destroyBuffer, "vkDestroyBuffer");
  LD(getBufMemReq, "vkGetBufferMemoryRequirements"); LD(bindBufMem, "vkBindBufferMemory");
  LD(createSampler, "vkCreateSampler"); LD(destroySampler, "vkDestroySampler");
  LD(createShaderModule, "vkCreateShaderModule"); LD(destroyShaderModule, "vkDestroyShaderModule");
  LD(createDescPool, "vkCreateDescriptorPool"); LD(destroyDescPool, "vkDestroyDescriptorPool");
  LD(createDsl, "vkCreateDescriptorSetLayout"); LD(destroyDsl, "vkDestroyDescriptorSetLayout");
  LD(allocDs, "vkAllocateDescriptorSets"); LD(updateDs, "vkUpdateDescriptorSets");
  LD(createPl, "vkCreatePipelineLayout"); LD(destroyPl, "vkDestroyPipelineLayout");
  LD(createCompPipes, "vkCreateComputePipelines"); LD(destroyPipe, "vkDestroyPipeline");
  LD(createCmdPool, "vkCreateCommandPool"); LD(destroyCmdPool, "vkDestroyCommandPool");
  LD(allocCb, "vkAllocateCommandBuffers"); LD(beginCb, "vkBeginCommandBuffer");
  LD(endCb, "vkEndCommandBuffer"); LD(resetCb, "vkResetCommandBuffer");
  LD(cmdBarrier, "vkCmdPipelineBarrier"); LD(cmdBindPipe, "vkCmdBindPipeline");
  LD(cmdBindDs, "vkCmdBindDescriptorSets"); LD(cmdPushConst, "vkCmdPushConstants");
  LD(cmdDispatch, "vkCmdDispatch"); LD(cmdBlitImage, "vkCmdBlitImage"); LD(cmdCopyImage, "vkCmdCopyImage");
  LD(queueSubmit, "vkQueueSubmit");
  LD(getDeviceQueue, "vkGetDeviceQueue");
  LD(getDeviceQueue2, "vkGetDeviceQueue2");
  LD(createFence, "vkCreateFence"); LD(destroyFence, "vkDestroyFence");
  LD(waitFences, "vkWaitForFences"); LD(resetFences, "vkResetFences");
  LD(createSem, "vkCreateSemaphore"); LD(destroySem, "vkDestroySemaphore");
  LD(devWaitIdle, "vkDeviceWaitIdle");
#undef LD

  std::lock_guard<std::mutex> lk(gMu);
  gDev[dispKey(*pD)] = d;
  return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL vl_GetDeviceQueue(VkDevice dev, uint32_t qf, uint32_t qi, VkQueue* pQ) {
  DevData* d = nullptr;
  { std::lock_guard<std::mutex> lk(gMu); d = gDev[dispKey(dev)]; }
  if (!d || !d->getDeviceQueue) return;
  d->getDeviceQueue(dev, qf, qi, pQ);
  if (pQ && *pQ) { std::lock_guard<std::mutex> lk(gMu); gDev[dispKey(*pQ)] = d; }
}

static VKAPI_ATTR void VKAPI_CALL vl_GetDeviceQueue2(VkDevice dev, const VkDeviceQueueInfo2* pInfo, VkQueue* pQ) {
  DevData* d = nullptr;
  { std::lock_guard<std::mutex> lk(gMu); d = gDev[dispKey(dev)]; }
  if (!d || !d->getDeviceQueue2) return;
  d->getDeviceQueue2(dev, pInfo, pQ);
  if (pQ && *pQ) { std::lock_guard<std::mutex> lk(gMu); gDev[dispKey(*pQ)] = d; }
}

static VKAPI_ATTR void VKAPI_CALL vl_DestroyDevice(VkDevice dev, const VkAllocationCallbacks* pA) {
  DevData* d = nullptr;
  { std::lock_guard<std::mutex> lk(gMu); auto it = gDev.find(dispKey(dev)); if (it != gDev.end()) { d = it->second; gDev.erase(it); } }
  if (d) { d->destroyDevice(dev, pA); delete d; }
}

extern "C" {
__attribute__((visibility("default")))
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL npusr_GetDeviceProcAddr(VkDevice dev, const char* name) {
  if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)npusr_GetDeviceProcAddr;
  if (!strcmp(name, "vkDestroyDevice")) return (PFN_vkVoidFunction)vl_DestroyDevice;
  if (!strcmp(name, "vkCreateSwapchainKHR")) return (PFN_vkVoidFunction)vl_CreateSwapchain;
  if (!strcmp(name, "vkDestroySwapchainKHR")) return (PFN_vkVoidFunction)vl_DestroySwapchain;
  if (!strcmp(name, "vkGetSwapchainImagesKHR")) return (PFN_vkVoidFunction)vl_GetSwapchainImages;
  if (!strcmp(name, "vkAcquireNextImageKHR")) return (PFN_vkVoidFunction)vl_AcquireNextImage;
  if (!strcmp(name, "vkQueuePresentKHR")) return (PFN_vkVoidFunction)vl_QueuePresent;
  if (!strcmp(name, "vkGetDeviceQueue")) return (PFN_vkVoidFunction)vl_GetDeviceQueue;
  DevData* d = nullptr;
  { std::lock_guard<std::mutex> lk(gMu); d = gDev[dispKey(dev)]; }
  if (!d) return nullptr;
  if (!strcmp(name, "vkAcquireNextImage2KHR")) return d->acquireNextImage2 ? (PFN_vkVoidFunction)vl_AcquireNextImage2 : nullptr;
  if (!strcmp(name, "vkGetDeviceQueue2")) return d->getDeviceQueue2 ? (PFN_vkVoidFunction)vl_GetDeviceQueue2 : nullptr;
  return d->gdpa(dev, name);
}

__attribute__((visibility("default")))
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL npusr_GetInstanceProcAddr(VkInstance inst, const char* name) {
  if (!strcmp(name, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)npusr_GetInstanceProcAddr;
  if (!strcmp(name, "vkCreateInstance")) return (PFN_vkVoidFunction)vl_CreateInstance;
  if (!strcmp(name, "vkDestroyInstance")) return (PFN_vkVoidFunction)vl_DestroyInstance;
  if (!strcmp(name, "vkCreateDevice")) return (PFN_vkVoidFunction)vl_CreateDevice;
  if (!strcmp(name, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR")) return (PFN_vkVoidFunction)vl_GetPhysSurfCaps;
  if (!strcmp(name, "vkGetPhysicalDeviceSurfaceCapabilities2KHR")) return (PFN_vkVoidFunction)vl_GetPhysSurfCaps2;
  if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)npusr_GetDeviceProcAddr;
  if (!inst) return nullptr;
  InstData* id = nullptr;
  { std::lock_guard<std::mutex> lk(gMu); id = gInst[dispKey(inst)]; }
  return id ? id->gipa(inst, name) : nullptr;
}
}
