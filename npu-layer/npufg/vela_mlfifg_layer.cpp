/* Vela AMD FSR 4.0.2 ML Frame Generation (mlfi_4k: mlfi_s1 + mlfi_s3) Vulkan Swapchain Layer (2x FG)
 *
 * Runs genuine AMD FSR 4.0.2 ML Frame Generation on the Qualcomm Hexagon NPU (via fsr4npud):
 *   - Stage 1 (mlfi_s1_w8a16): 240x144x6 FP16 -> 240x144x4 FP16 bidirectional optical flow
 *   - Bridge  (ARM64 FP16 CPU on background worker thread, ~1.5 ms, ZERO GPU<->NPU ping-pong!)
 *   - Stage 3 (mlfi_s3_w8a16): 480x272x24 FP16 -> 480x272x5 FP16 occlusion/disocclusion 5-way blend weights
 *   - Full-res synthesis (warp_mlfi.spv): hardware Adreno bilinear flow + weights -> ~0.6 ms @ 720p!
 *
 * Zero-stall async architecture (proven x1.94 on Manor Lords):
 *   - Submit A (cbPack): vkCmdCopyImage + pack_mlfi_qrgb + decode_mlfi_s1/s3 + pack_mlfi_s1 (~0.3 ms)
 *   - Submit B (cbWarp): async warp_mlfi + vkCmdCopyImage -> Present (CPU NEVER waits on it!)
 *   - Background worker thread waits on exclusively-owned fencePack -> runs s1 -> feat24 -> s3 -> notifies!
 *   - All Vulkan queue/command/present calls stay 100% on the game's Present thread -> zero queue races.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>
#include "fsr4npu.h"
#include "vela_fg_abi.h"
#include "pack_mlfi_s1_spv.h"
#include "pack_mlfi_qrgb_spv.h"
#include "pack_mlfi_fused_spv.h"
#include "pack_rife_spv.h"
#include "decode_mlfi_s1_spv.h"
#include "decode_mlfi_s3_spv.h"
#include "decode_rife_spv.h"
#include "splat_flow_spv.h"
#include "bridge_mlfi_spv.h"
#include "bridge_gamemv_spv.h"
#include "warp_mlfi_spv.h"
#include "warp_mlfi_hdr_spv.h"
#include "warp_mlfi_10bit_spv.h"
#include "fg10_mv_spv.h"
#include "fg10_mv64_spv.h"
#include "fg10_mv64_jfa_spv.h"
#include "../vela_excluded_procs.h"
#include "../vela_vk_pipe_cache.h"
#include <cstdarg>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <time.h>

static double now_ms() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static uint64_t now_ns() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ULL + (uint64_t)t.tv_nsec; }

static bool isExcludedProcess() {
  return vela_proc::is_excluded_process("VELA_NPUFG_FORCE_ENABLE");
}
static std::mutex gLogMu;
static FILE* gLogFp = nullptr;
static bool gLogInit = false;
static void logFg(const char* fmt, ...) {
  std::lock_guard<std::mutex> lk(gLogMu);
  if (!gLogInit) {
    gLogInit = true;
    const char* p = getenv("VELA_NPUFG_LOG_FILE");
    if (p && p[0]) gLogFp = fopen(p, "a");
  }
  FILE* out = gLogFp ? gLogFp : stderr;
  fprintf(out, "[VELA_FSR4FG] ");
  va_list ap; va_start(ap, fmt); vfprintf(out, fmt, ap); va_end(ap);
  fputc('\n', out);
  fflush(out);
}
#define LOGF(fmt, ...) logFg(fmt, ##__VA_ARGS__)

static void dmabufSync(int fd, uint64_t flags) {
  struct dma_buf_sync s{flags};
  while (ioctl(fd, DMA_BUF_IOCTL_SYNC, &s) == -1 && errno == EINTR) {}
}

/* Single 64-byte cache-line clean+invalidate on ARM64 EL0 (~30 ns vs ~300 us full-MB DMA_BUF_IOCTL_SYNC!) */
static inline void invalidateCacheLine(const void* addr) {
#if defined(__aarch64__)
  uintptr_t p = (uintptr_t)addr & ~(uintptr_t)63u;
  asm volatile("dc civac, %0\n\tdsb sy" :: "r"(p) : "memory");
#else
  (void)addr;
#endif
}

/* Fast ARM64 EL0 cache-line clean+invalidate to PoC (~0.03 ms for 286 KB vs ~0.30 ms full-buffer DMA_BUF_IOCTL_SYNC) */
static inline void cleanInvalRangeToPoC(const void* ptr, size_t bytes) {
#if defined(__aarch64__)
  uintptr_t p = (uintptr_t)ptr & ~(uintptr_t)63u;
  uintptr_t end = ((uintptr_t)ptr + bytes + 63u) & ~(uintptr_t)63u;
  for (; p < end; p += 64u) {
    asm volatile("dc civac, %0" :: "r"(p) : "memory");
  }
  asm volatile("dsb sy" ::: "memory");
#else
  (void)ptr; (void)bytes;
#endif
}

/* Pin FrameGen background worker threads off Prime core(s) onto mid-performance cores
 * so presThread/outThread/helpers never preempt the game/FEX main thread on Prime (e.g. cpu7). */
static void pinWorkerOffPrime() {
  static std::once_flag sOnce;
  static bool sHaveMask = false;
  static cpu_set_t sTargetSet;
  std::call_once(sOnce, []() {
    if (getenv("VELA_NPUFG_PIN_WORKERS") && atoi(getenv("VELA_NPUFG_PIN_WORKERS")) == 0) return;
    struct CpuFreq { int cpu; long freq; };
    std::vector<CpuFreq> cpus;
    long minF = 0, maxF = 0;
    for (int c = 0; c < 64; c++) {
      char path[128];
      snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
      int fd = open(path, O_RDONLY);
      if (fd < 0) continue;
      char buf[64]{};
      ssize_t n = read(fd, buf, sizeof(buf) - 1);
      close(fd);
      if (n <= 0) continue;
      long f = strtol(buf, nullptr, 10);
      if (f <= 0) continue;
      cpus.push_back({c, f});
      if (minF == 0 || f < minF) minF = f;
      if (f > maxF) maxF = f;
    }
    if (cpus.size() < 2 || minF >= maxF) return; // Single-cluster or unreadable -> leave OS scheduler untouched
    cpu_set_t curSet;
    CPU_ZERO(&curSet);
    bool haveCur = (sched_getaffinity(0, sizeof(curSet), &curSet) == 0);
    CPU_ZERO(&sTargetSet);
    int cnt = 0;
    // Prefer mid-performance cores (minFreq < freq < maxFreq, e.g. Cortex-A715/A710 on Snapdragon 8 Gen 2)
    for (const auto& cf : cpus) {
      if (cf.freq > minF && cf.freq < maxF && (!haveCur || CPU_ISSET(cf.cpu, &curSet))) {
        CPU_SET(cf.cpu, &sTargetSet);
        cnt++;
      }
    }
    // Fallback for 2-cluster SoCs: any non-Prime core (freq < maxFreq)
    if (cnt == 0) {
      for (const auto& cf : cpus) {
        if (cf.freq < maxF && (!haveCur || CPU_ISSET(cf.cpu, &curSet))) {
          CPU_SET(cf.cpu, &sTargetSet);
          cnt++;
        }
      }
    }
    if (cnt > 0) {
      sHaveMask = true;
      LOGF("Worker affinity: pinned off Prime core(s) onto %d non-Prime mid core(s) (minF=%ld maxF=%ld)", cnt, minF, maxF);
    }
  });
  if (sHaveMask) {
    pthread_setaffinity_np(pthread_self(), sizeof(sTargetSet), &sTargetSet);
  }
}

constexpr VkPresentModeKHR kVelaPresentModeFifoLatestReady = (VkPresentModeKHR)1000361000;

/* VK_EXT_present_timing (spec v3) & VK_KHR_present_id2 (spec v1) ABI-exact definitions
 * (self-contained so compilation succeeds identically on Vulkan 1.3.275 and Vulkan 1.4.335+ headers). */
constexpr VkStructureType kStPresentTimingFeaturesExt      = (VkStructureType)1000208000;
constexpr VkStructureType kStSwapchainTimingPropsExt       = (VkStructureType)1000208001;
constexpr VkStructureType kStSwapchainTimeDomainPropsExt   = (VkStructureType)1000208002;
constexpr VkStructureType kStPresentTimingsInfoExt         = (VkStructureType)1000208003;
constexpr VkStructureType kStPresentTimingInfoExt          = (VkStructureType)1000208004;
constexpr VkStructureType kStPastPresTimingInfoExt         = (VkStructureType)1000208005;
constexpr VkStructureType kStPastPresTimingPropsExt        = (VkStructureType)1000208006;
constexpr VkStructureType kStPastPresTimingExt             = (VkStructureType)1000208007;
constexpr VkStructureType kStPresentTimingSurfCapsExt      = (VkStructureType)1000208008;
constexpr VkSwapchainCreateFlagsKHR kSwapchainCreatePresentTimingBitExt = (VkSwapchainCreateFlagsKHR)0x00000200;

constexpr VkStructureType kStSurfCapsPresentId2Khr         = (VkStructureType)1000479000;
constexpr VkStructureType kStPresentId2Khr                 = (VkStructureType)1000479001;
constexpr VkStructureType kStPresentId2FeatKhr             = (VkStructureType)1000479002;
constexpr VkSwapchainCreateFlagsKHR kSwapchainCreatePresentId2BitKhr    = (VkSwapchainCreateFlagsKHR)0x00000040;

constexpr VkStructureType kStSurfCapsPresentWait2Khr       = (VkStructureType)1000480000;
constexpr VkStructureType kStPresentWait2FeatKhr           = (VkStructureType)1000480002;
constexpr VkStructureType kStPresentWait2InfoKhr           = (VkStructureType)1000480001;
constexpr VkSwapchainCreateFlagsKHR kSwapchainCreatePresentWait2BitKhr  = (VkSwapchainCreateFlagsKHR)0x00000080;

constexpr uint32_t kVelaTimeDomainClockMonotonicKhr        = 1u;
constexpr uint32_t kVelaTimeDomainPresentStageLocalExt     = 1000208000u;
constexpr uint32_t kVelaTimeDomainSwapchainLocalExt        = 1000208001u;

constexpr VkFlags kVelaPresStageQueueOpsEndBit             = 0x00000001u;
constexpr VkFlags kVelaPresStageRequestDequeuedBit         = 0x00000002u;
constexpr VkFlags kVelaPresStageFirstPixelOutBit           = 0x00000004u;
constexpr VkFlags kVelaPresStageFirstPixelVisibleBit       = 0x00000008u;

constexpr VkFlags kVelaPastPresAllowPartialBit             = 0x00000001u;
constexpr VkFlags kVelaPastPresAllowOutOfOrderBit          = 0x00000002u;

constexpr VkFlags kVelaPresTimingRelativeBit               = 0x00000001u;
constexpr VkFlags kVelaPresTimingNearestCycleBit           = 0x00000002u;

struct VelaSurfCapsPresentId2KHR {
  VkStructureType sType;
  void* pNext;
  VkBool32 presentId2Supported;
};
struct VelaPresentId2KHR {
  VkStructureType sType;
  const void* pNext;
  uint32_t swapchainCount;
  const uint64_t* pPresentIds;
};
struct VelaPhysDevPresentId2FeatKHR {
  VkStructureType sType;
  void* pNext;
  VkBool32 presentId2;
};
struct VelaSurfCapsPresentWait2KHR {
  VkStructureType sType;
  void* pNext;
  VkBool32 presentWait2Supported;
};
struct VelaPhysDevPresentWait2FeatKHR {
  VkStructureType sType;
  void* pNext;
  VkBool32 presentWait2;
};
struct VelaPhysDevPresentTimingFeatEXT {
  VkStructureType sType;
  void* pNext;
  VkBool32 presentTiming;
  VkBool32 presentAtAbsoluteTime;
  VkBool32 presentAtRelativeTime;
};
struct VelaPresentTimingSurfCapsEXT {
  VkStructureType sType;
  void* pNext;
  VkBool32 presentTimingSupported;
  VkBool32 presentAtAbsoluteTimeSupported;
  VkBool32 presentAtRelativeTimeSupported;
  VkFlags presentStageQueries;
};
struct VelaSwapchainTimingPropsEXT {
  VkStructureType sType;
  void* pNext;
  uint64_t refreshDuration;
  uint64_t refreshInterval;
};
struct VelaSwapchainTimeDomainPropsEXT {
  VkStructureType sType;
  void* pNext;
  uint32_t timeDomainCount;
  uint32_t* pTimeDomains;
  uint64_t* pTimeDomainIds;
};
struct VelaPastPresTimingInfoEXT {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  VkSwapchainKHR swapchain;
};
struct VelaPresentStageTimeEXT {
  VkFlags stage;
  uint64_t time;
};
struct VelaPastPresTimingEXT {
  VkStructureType sType;
  void* pNext;
  uint64_t presentId;
  uint64_t targetTime;
  uint32_t presentStageCount;
  VelaPresentStageTimeEXT* pPresentStages;
  uint32_t timeDomain;
  uint64_t timeDomainId;
  VkBool32 reportComplete;
};
struct VelaPastPresTimingPropsEXT {
  VkStructureType sType;
  void* pNext;
  uint64_t timingPropertiesCounter;
  uint64_t timeDomainsCounter;
  uint32_t presentationTimingCount;
  VelaPastPresTimingEXT* pPresentationTimings;
};
struct VelaPresentTimingInfoEXT {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  uint64_t targetTime;
  uint64_t timeDomainId;
  VkFlags presentStageQueries;
  VkFlags targetTimeDomainPresentStage;
};
struct VelaPresentTimingsInfoEXT {
  VkStructureType sType;
  const void* pNext;
  uint32_t swapchainCount;
  const VelaPresentTimingInfoEXT* pTimingInfos;
};

typedef VkResult (VKAPI_PTR *PFN_VelaSetSwapchainPresentTimingQueueSizeEXT)(VkDevice, VkSwapchainKHR, uint32_t);
typedef VkResult (VKAPI_PTR *PFN_VelaGetSwapchainTimingPropertiesEXT)(VkDevice, VkSwapchainKHR, VelaSwapchainTimingPropsEXT*, uint64_t*);
typedef VkResult (VKAPI_PTR *PFN_VelaGetSwapchainTimeDomainPropertiesEXT)(VkDevice, VkSwapchainKHR, VelaSwapchainTimeDomainPropsEXT*, uint64_t*);
typedef VkResult (VKAPI_PTR *PFN_VelaGetPastPresentationTimingEXT)(VkDevice, const VelaPastPresTimingInfoEXT*, VelaPastPresTimingPropsEXT*);

struct VelaPresentWait2InfoKHR {
  VkStructureType sType;
  const void* pNext;
  uint64_t presentId;
  uint64_t timeout;
};
struct VelaLatencySleepModeInfoNV {
  VkStructureType sType;
  const void* pNext;
  VkBool32 lowLatencyMode;
  VkBool32 lowLatencyBoost;
  uint32_t minimumIntervalUs;
};
typedef VkResult (VKAPI_PTR *PFN_VelaWaitForPresentKHR)(VkDevice, VkSwapchainKHR, uint64_t, uint64_t);
typedef VkResult (VKAPI_PTR *PFN_VelaWaitForPresent2KHR)(VkDevice, VkSwapchainKHR, const VelaPresentWait2InfoKHR*);
typedef VkResult (VKAPI_PTR *PFN_VelaSetLatencySleepModeNV)(VkDevice, VkSwapchainKHR, const VelaLatencySleepModeInfoNV*);
typedef VkResult (VKAPI_PTR *PFN_VelaLatencySleepNV)(VkDevice, VkSwapchainKHR, const void*);

struct DevData;

struct InstData {
  VkInstance inst;
  PFN_vkGetInstanceProcAddr gipa;
  PFN_vkDestroyInstance destroyInstance;
  PFN_vkGetPhysicalDeviceMemoryProperties getPhysMemProps;
  PFN_vkGetPhysicalDeviceProperties getPhysProps;
  PFN_vkGetPhysicalDeviceFormatProperties getPhysFmtProps;
  PFN_vkGetPhysicalDeviceFeatures2 getPhysFeat2;
  PFN_vkGetPhysicalDeviceQueueFamilyProperties getPhysQueueFamProps;
  PFN_vkGetPhysicalDeviceQueueFamilyProperties2 getPhysQueueFamProps2;
  PFN_vkEnumerateDeviceExtensionProperties enumDevExts;
  PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR getSurfCaps;
  PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR getSurfCaps2;
  PFN_vkGetPhysicalDeviceSurfacePresentModesKHR getSurfPresentModes;
  PFN_vkGetPhysicalDeviceSurfaceSupportKHR getSurfSupport;
  bool hasSurfCaps2Ext = false;
  bool isDxvk = false;
};

struct NpuConn {
  fsr4npu* h = nullptr;
  int fd = -1;
  uint32_t nt = 0;
  uint64_t tot = 0, off[FSR4NPU_MAXT]{}, bytes[FSR4NPU_MAXT]{};
  bool hasPp2 = false;
  bool hasPp3 = false;
  uint64_t inOff[3]{};
  uint64_t outOff[2][FSR4NPU_MAXT]{};
  uint8_t* map = nullptr;
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  bool firstJobDone = false;
};

struct FgSwapState {
  DevData* d = nullptr;
  VkSwapchainKHR sc = VK_NULL_HANDLE;
  VkSurfaceKHR surface = VK_NULL_HANDLE;
  bool isUpscaledSwap = false;
  uint32_t initSurfW = 0, initSurfH = 0;
  VkFormat fmt = VK_FORMAT_B8G8R8A8_UNORM;
  VkColorSpaceKHR colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
  VkFormat histFmt = VK_FORMAT_R8G8B8A8_UNORM;
  VkFormat histViewFmt = VK_FORMAT_R8G8B8A8_UNORM;
  bool canCopy = false;
  bool canCopyGen = false;
  int swapRB = 0;
  int swapRBGen = 0;
  int isHdrFloat = 0;
  bool isPq = false;
  bool useHdrWarp = false;
  bool use10BitWarp = false;
  bool swapHasStorage = false;
  bool swapHasMutable = false;
  bool createdWithFg = true;
  bool recreateRequested = false;
  bool offRecreateRequested = false;
  bool canDirectWarp = false;
  bool useDedicatedWarpQ = false;
  bool warpQCanPresent = false;
  bool swapHasPresentTiming = false;
  bool swapHasPresentId2 = false;
  bool swapHasPresentWait2 = false;
  VkPresentModeKHR presentMode = VK_PRESENT_MODE_FIFO_KHR;
  uint32_t W = 0, H = 0;
  uint32_t mvW = 320, mvH = 180;
  uint32_t s3W = 480, s3H = 270, s3HPad = 272;
  bool useS3_320 = false;
  std::string lazyS3Sock;
  double lazyS3RetryAfterMs = 0.0;
  double lazyS3BackoffMs = 2000.0;
  int lazyS3FailCount = 0;
  bool ddPValid = false;
  uint32_t lastGmRW = 0, lastGmRH = 0;
  uint32_t lastGmMvW = 0, lastGmMvH = 0;
  int lastGmRev = -1, lastGmFlip = -1;
  int fgMult = 2; // 2 = 2x FG, 3 = 3x MFG, 4 = 4x MFG (1x RIFE @ t=0.5 + SymLin/SplatAtT!)
  bool autoMult = false; // Auto 2x/3x adaptive multiplier (mult=auto)
  int activeAutoMult = 2;
  double lastAutoMultSwitchMs = 0.0;
  double autoMultCondStartMs = 0.0;
  double autoMultPrePromoShownFps = 0.0;
  double autoMultPromoCheckMs = 0.0;
  bool autoMultExtCapLock = false; // Latched when 2x->3x fails to raise shown FPS (external 60 FPS cap)
  int targetFps = 0; // Fractional Target FPS (0 = integer mult, 60 | 90 | 120 | 144 = PLL fractional synthesis)
  double pllVirtRealMs = 0.0;
  double pllCursorMs = 0.0;
  bool pllInit = false;
  int baseFpsCap = 0; // Pre-FG base FPS cap (0 = off, 30/36/40/45/60 = lock game render FPS BEFORE FrameGen)
  double lastCapWakeMs = 0.0;
  bool lowFpsGuardEnabled = true;
  bool lowFpsBypass = false;
  int lowFpsConsecSlow = 0;
  int lowFpsConsecFast = 0;
  int lowFpsBackoff = 0;
  int lowFpsReTrips = 0;
  double guardEmaMs = 33.3;
  double rawBaseEmaMs = 33.3;
  double lastBasePresMs = 0.0;
  double lowFpsResumeAfterMs = 0.0;
  double lowFpsLastTripMs = 0.0;
  double lowFpsLastResumeMs = 0.0;
  std::vector<VkImage> realImgs;
  std::vector<VkImageView> realViews;

  /* 4-slot history ring: full-res images + 480x270 R8 L2-resident luma pyramid + optional qRgbBuf */
  VkImage histImg[4]{};
  VkDeviceMemory histMem[4]{};
  VkImageView histView[4]{};
  bool histInit[4]{false, false, false, false};

  /* Small RIFE-res 4-slot perceptual RGB cache (fusedInW x fusedInH RGBA8_UNORM): halves pack_rife 1080p BW! */
  VkImage histSmallImg[4]{};
  VkDeviceMemory histSmallMem[4]{};
  VkImageView histSmallView[4]{};
  bool histSmallInit = false;
  bool histSmallValid[4]{false, false, false, false};

  VkImage lumaPyrImg[4]{};
  VkDeviceMemory lumaPyrMem[4]{};
  VkImageView lumaPyrView[4]{};
  bool lumaPyrInit = false;
  bool lumaPyrValid[4]{false, false, false, false};

  VkBuffer qRgbBuf[4]{};
  VkDeviceMemory qRgbMem[4]{};
  uint32_t* qRgbPtr[4]{};
  bool qRgbValid[4]{false, false, false, false};
  bool qRgbNeedInval = false;
  bool qRgbIsCached = false;
  std::vector<uint32_t> qCpu[4];
  std::vector<float> flowCpu;
  int lastCopiedSlot = -1;

  /* Double-buffered (parity 0/1) outputs for async Submit B */
  VkImage genImg[2]{};
  VkDeviceMemory genMem[2]{};
  VkImageView genView[2]{};

  VkImage flowImg[2]{};
  VkDeviceMemory flowMem[2]{};
  VkImageView flowView[2]{};
  VkImage flowRawImg = VK_NULL_HANDLE;
  VkDeviceMemory flowRawMem = VK_NULL_HANDLE;
  VkImageView flowRawView = VK_NULL_HANDLE;
  VkImage splatOccImg[2]{};
  VkDeviceMemory splatOccMem[2]{};
  VkImageView splatOccView[2]{};
  VkBuffer splatWorkBuf = VK_NULL_HANDLE;
  VkDeviceMemory splatWorkMem = VK_NULL_HANDLE;
  bool splatOccInit = false;
  bool useSplatFlow = false;
  bool flowInit = false;
  bool flowValid = false;

  VkImage weightsImg[2]{};
  VkDeviceMemory weightsMem[2]{};
  VkImageView weightsView[2]{};
  VkImage weightsFusedImg[2]{};
  VkDeviceMemory weightsFusedMem[2]{};
  VkImageView weightsFusedView[2]{};

  /* Multi-frame temporal HUD / static-UI confidence + 3-frame quad-static streak (half-res RG8_UNORM ping-pong) */
  bool hudGuardEnabled = true;
  VkImage hudMaskImg[2]{};
  VkDeviceMemory hudMaskMem[2]{};
  VkImageView hudMaskView[2]{};
  bool hudMaskInit = false;
  bool hudMaskValid = false;

  /* GameMV depth-dilated splatting (4-slot ring aligned with pair 0..3 -> zero warp hazard!) */
  bool gameMvEnabled = true;
  bool skipS1OnGameMv = true;
  VkBuffer mvWorkBuf = VK_NULL_HANDLE;
  VkDeviceMemory mvWorkMem = VK_NULL_HANDLE;
  VkBuffer splCpuBuf = VK_NULL_HANDLE;
  VkDeviceMemory splCpuMem = VK_NULL_HANDLE;
  uint32_t* splCpuPtr = nullptr;
  bool splCpuNeedInval = false;
  bool splCpuIsCached = false;
  std::vector<uint32_t> splCpuCopy;
  VkImage gameMvImg[4]{};
  VkDeviceMemory gameMvMem[4]{};
  VkImageView gameMvView[4]{};
  VkImage gameValImg[4]{};
  VkDeviceMemory gameValMem[4]{};
  VkImageView gameValView[4]{};
  VkImage gameMvSubImg[4][2]{};
  VkDeviceMemory gameMvSubMem[4][2]{};
  VkImageView gameMvSubView[4][2]{};
  VkImage gameValSubImg[4][2]{};
  VkDeviceMemory gameValSubMem[4][2]{};
  VkImageView gameValSubView[4][2]{};
  VkImage gameMvSlotImg[2]{};
  VkDeviceMemory gameMvSlotMem[2]{};
  VkImageView gameMvSlotView[2]{};
  VkImage gameValSlotImg[2]{};
  VkDeviceMemory gameValSlotMem[2]{};
  VkImageView gameValSlotView[2]{};
  VkImage dummyValImg = VK_NULL_HANDLE;
  VkDeviceMemory dummyValMem = VK_NULL_HANDLE;
  VkImageView dummyValView = VK_NULL_HANDLE;
  bool dummyValInit = false;

  VkSampler samp = VK_NULL_HANDLE;
  VkSampler sampNear = VK_NULL_HANDLE;

  /* Dual AMD FSR 4.0.2 ML FG NPU connections (mlfi_s1 + mlfi_s3) + optional fused on-NPU (FG2 U8 / mlfi_fused_320_w8a8 / mlfi_fused) */
  NpuConn s1{}, s3{}, fused{};
  bool hasFusedNpu = false;
  int fusedFlowIdx = -1, fusedWtIdx = -1, fusedCutIdx = -1;
  uint32_t fusedInW = 320, fusedInH = 180, fusedWtW = 320, fusedWtH = 180;
  uint32_t fusedS1W = 240, fusedS1H = 135;
  bool fusedIsU8 = false;
  bool fusedIsRife = false;
  bool fusedIsRife415 = false;
  int liveFgQuality = -1; // -1 = env/default (Quality/RIFE), 0 = fast, 1 = quality, 2 = ultra, 3 = ultrafast/stacked
  int activeLiveFgQuality = -1;
  bool activeFused4x = false;
  bool activeStacked224 = false;
  std::string fusedSockName;
  bool useMv64 = false;
  bool gameMvResReady = false;
  bool gameMvSubResReady = false;
  int npuConsecFails = 0;
  std::atomic<bool> npuReconnectNeeded{false};

  /* Hold-and-Present zero-copy real frame + Non-blocking T/2 (2x) or T/3+2T/3 (3x) Frame Pacer */
  bool useHeldReal = false;
  uint32_t heldRealIdx = UINT32_MAX;
  bool pacerEnabled = true;
  std::thread pacer;
  std::mutex pcMu;
  std::condition_variable pcCv;
  bool pcStop = false;
  bool pcFlushNow = false;
  struct PacedItem {
    uint32_t imgIdx = UINT32_MAX;
    VkSemaphore waitSem = VK_NULL_HANDLE;
    double deadlineMs = 0.0;
  };
  PacedItem pcQ[2]{};
  int pcCnt = 0;

  /* True 1-Frame Decoupled Presenter (Vela 0.15.0+): MUST start false so standby (fg=0) never spins vl_AcquireNextImage! */
  std::atomic<bool> use1Frame{false};
  std::atomic<bool> presWantGen{false};
  int live1FrameOpt = -1; // -1 = env/default, 0 = legacy 2-frame, 1 = 1-frame decoupled
  int appliedLive1FrameOpt = -1;
  bool needSeedHist = false;
  VkCommandPool presCmdPool = VK_NULL_HANDLE;
  VkCommandBuffer cbPresWarp[2]{};
  struct PresJob {
    int pair = -1;
    uint32_t realIdx = UINT32_MAX;
    int parity = 0;
    int fgMult = 2;
    int gmSubMult = 0;
    bool hasGameMv = false;
    bool skipS1 = false;
    bool gpuBridgeGmDone = false;
    bool useFused = false;
    bool forceCut = false;
    double frameEntryMs = 0.0;
    double kickMs = 0.0;
    double emaFrameMs = 33.3;
    uint64_t frameSeq = 0;
    bool hasPid = false;
    uint64_t pidVal = 0;
    bool hasPid2 = false;
    uint64_t pid2Val = 0;
    bool hasPresentFence = false;
    VkFence presentFence = VK_NULL_HANDLE;
    /* Fractional Target FPS per-frame plan (fracK > 0 enables fractional synthesis) */
    int fracK = 0;
    float fracT[4]{0.5f, 0.5f, 0.5f, 0.5f};
    bool fracLastIsReal = true;
    uint64_t fracDtNs = 0;
  };
  std::thread presThread;
  std::mutex presMu;
  std::condition_variable presCv;
  bool presStop = false;
  bool presBusy = false;
  static constexpr int kPresQCap = 3;
  PresJob presQ[kPresQCap]{};
  int presHead = 0;
  int presCnt = 0;
  bool presSlotBusy[3]{false, false, false};
  int packRingDepth = 2;

  /* Stage-2 streaming Present output thread (1 SubOutJob per sub-frame -> zero stall on 2x/3x/4x MFG!) */
  struct SubOutJob {
    int outSlot = 0;         // 0 or 1 (matches fenceWarp[outSlot] / semGen[outSlot])
    int subIdx = 0;          // 0..fgMult-2 = gen, fgMult-1 = real
    int fgMult = 2;
    bool isReal = false;
    bool hasWarp = false;
    bool doProfWarp = false;
    uint32_t imgIdx = UINT32_MAX;
    VkSemaphore waitSem = VK_NULL_HANDLE;
    double frameEntryMs = 0.0;
    double kickMs = 0.0;
    double gpuDoneMs = 0.0;
    double basePeriodMs = 25.0;
    uint64_t targetDtNs = 0;
    double acqMs = 0.0;
    double s1Ms = 0.0, brMs = 0.0, s3Ms = 0.0, brCopyMs = 0.0, brNeonMs = 0.0;
    bool hasPid = false;
    uint64_t pidVal = 0;
    bool hasPid2 = false;
    uint64_t pid2Val = 0;
    bool hasPresentFence = false;
    VkFence presentFence = VK_NULL_HANDLE;
  };
  static constexpr int kSubOutCap = 8;
  std::thread outThread;
  std::mutex outMu;
  std::condition_variable outCv;
  bool outStop = false;
  bool outBusy = false;
  bool outFlushNow = false;
  bool outSlotBusy[2]{false, false};
  SubOutJob subOutQ[kSubOutCap]{};
  int subOutHead = 0, subOutCnt = 0;
  int subOutParity = 0;
  uint64_t presentSeq = 0; // Incremented under outMu right after lockedPresent -> wakes acquireNextImage/presThread!
  int queueTarget = 0; // VELA_NPUFG_QUEUE_TARGET (0 = low-lat default, 1 = smooth, 2 = max buffer)
  uint64_t nextSlotTargetNs = 0;
  uint64_t lastTargetVbNs = 0;
  std::atomic<uint64_t> lastSubmittedPid{0};
  std::atomic<uint64_t> lastSubmittedPid2{0};

  std::atomic<int> lastPresErr{(int)VK_SUCCESS};
  std::atomic<bool> swapchainInvalid{false};
  std::mutex swapMu; // External synchronization of VkSwapchainKHR across acquireNextImage & queuePresent (Vulkan VUID-01285/01292)
  double sumHoldMs = 0.0;
  uint64_t holdCnt = 0;
  double sumFgHoldMs = 0.0;
  uint64_t fgHoldCnt = 0;
  double sumGenHoldMs = 0.0;
  uint64_t genHoldCnt = 0;
  double sumPresWait = 0.0;
  double emaWarpMs = 1.5;
  double warpSubmitMs[2]{0.0, 0.0};
  std::atomic<double> frameAppWaitMs{0.0};
  bool standbyStatusWritten = false;

  VkDescriptorPool dpool = VK_NULL_HANDLE;
  VkDescriptorSetLayout dslPackS1 = VK_NULL_HANDLE, dslPackRife = VK_NULL_HANDLE, dslPackQrgb = VK_NULL_HANDLE, dslBridge = VK_NULL_HANDLE;
  VkDescriptorSetLayout dslBridgeGm = VK_NULL_HANDLE;
  VkDescriptorSetLayout dslDecS1 = VK_NULL_HANDLE, dslDecS3 = VK_NULL_HANDLE, dslDecRife = VK_NULL_HANDLE, dslSplatFlow = VK_NULL_HANDLE, dslWarp = VK_NULL_HANDLE;
  VkDescriptorSetLayout dslFgMv = VK_NULL_HANDLE;
  VkPipelineLayout plPackS1 = VK_NULL_HANDLE, plPackRife = VK_NULL_HANDLE, plPackQrgb = VK_NULL_HANDLE, plBridge = VK_NULL_HANDLE;
  VkPipelineLayout plBridgeGm = VK_NULL_HANDLE;
  VkPipelineLayout plDecS1 = VK_NULL_HANDLE, plDecS3 = VK_NULL_HANDLE, plDecRife = VK_NULL_HANDLE, plSplatFlow = VK_NULL_HANDLE, plWarp = VK_NULL_HANDLE;
  VkPipelineLayout plFgMv = VK_NULL_HANDLE;
  VkPipeline pPackS1 = VK_NULL_HANDLE, pPackFused = VK_NULL_HANDLE, pPackRife = VK_NULL_HANDLE, pPackRifeSmall = VK_NULL_HANDLE, pPackQrgb = VK_NULL_HANDLE, pBridge = VK_NULL_HANDLE;
  VkPipeline pBridgeGm = VK_NULL_HANDLE;
  VkPipeline pDecS1 = VK_NULL_HANDLE, pDecS1Splat = VK_NULL_HANDLE, pDecS3 = VK_NULL_HANDLE, pDecRife = VK_NULL_HANDLE, pSplatFlow = VK_NULL_HANDLE, pWarp = VK_NULL_HANDLE;
  VkShaderModule smWarp = VK_NULL_HANDLE;
  std::mutex warpPipeMu;
  std::atomic<VkPipeline> pWarpSpec[32]{};
  VkPipeline pFgMv = VK_NULL_HANDLE;
  VkPipeline pFgMv64Mode[6]{}; // Specialized fg10_mv64 pipelines for modes {9, 3, 10, 6, 11, 13}
  VkPipeline pFgMv64Jfa = VK_NULL_HANDLE; // Fused 3-stage LDS JFA (step 4->2->1)

  VkDescriptorSet dsPackS1[4][3]{};
  VkDescriptorSet dsPackFused[4][3]{};
  VkDescriptorSet dsPackQrgb[4]{};
  VkDescriptorSet dsBridge[4][2]{};
  VkDescriptorSet dsBridgeGm[4][3]{};
  VkDescriptorSet dsDecS1[4][2]{};
  VkDescriptorSet dsDecS3[2]{};
  VkDescriptorSet dsDecS3Cross[2]{};
  VkDescriptorSet dsDecS1Fused[4][2]{};
  VkDescriptorSet dsDecS3Fused[2]{};
  VkDescriptorSet dsSplatFlow[4][2]{};
  VkDescriptorSet dsWarp[4][2]{};
  VkDescriptorSet dsWarpGm[4][2]{};
  VkDescriptorSet dsWarpGmSub[4][2]{};
  std::vector<VkDescriptorSet> dsWarpDir[4][2];
  std::vector<VkDescriptorSet> dsWarpGmDir[4][2];
  std::vector<VkDescriptorSet> dsWarpGmSubDir[4][2];
  VkDescriptorSet dsFgMv[4][3]{};
  VkDescriptorSet dsFgMvSub[4][2]{};

  VkCommandPool cmdPool = VK_NULL_HANDLE;
  VkCommandBuffer cbPack[3]{};
  VkCommandBuffer cbWarp[2]{};
  VkFence fencePack[3]{};
  VkFence fenceWarp[2]{};
  bool packInFlight[3]{false, false, false};
  bool warpInFlight[2]{false, false};

  /* GPU FP16 Stage 1 -> Stage 3 bridge (and in-cbPack GameMV GPU bridge!) */
  bool gpuBridge = false;
  bool gpuBridgeGm = true;
  VkQueue presentQ = VK_NULL_HANDLE;
  VkCommandPool bridgeCmdPool = VK_NULL_HANDLE;
  VkCommandBuffer cbBridge = VK_NULL_HANDLE;
  VkFence fenceBridge = VK_NULL_HANDLE;
  VkBuffer cutBuf = VK_NULL_HANDLE;
  VkDeviceMemory cutMem = VK_NULL_HANDLE;
  volatile uint32_t* cutPtr = nullptr;

  VkSemaphore semPackDone[2]{};
  VkSemaphore semAcq[2]{};
  VkSemaphore semAcq2[2]{};
  VkSemaphore semGen[2]{};
  VkSemaphore semGen2[2]{};
  VkSemaphore semReal[3]{};

  /* Background NPU worker + 3 persistent bridge helper threads (4-thread NEON, zero per-frame spawn!) */
  bool asyncMode = true;
  float cutThresh = 0.22f;
  std::thread worker;
  std::thread helpers[3];
  std::mutex hMu;
  std::condition_variable hCv, hDoneCv;
  bool hStop = false;
  uint64_t hGen = 0;
  int hDoneCount = 0;
  const uint32_t* hQ0 = nullptr;
  const uint32_t* hQ1 = nullptr;
  const float* hFl = nullptr;
  const uint32_t* hSpl = nullptr;
  bool hUseGameMv = false;
  bool hSkipS1 = false;
  __fp16* hDst = nullptr;
  double hLumaDiff[4]{};

  std::mutex wMu;
  std::condition_variable wCv;
  bool wStop = false;
  bool wPending = false;
  bool wDone = false;
  bool wNeedFenceWait = false;
  int wPair = 0;
  int wNpuSlot = 0;
  bool wHasGameMv = false;
  bool wSkipS1 = false;
  bool wGpuBridgeGmDone = false;
  bool wUseFused = false;
  bool wForceCut = false;
  bool wLastCut = false;
  bool wLastHasGameMv = false;
  bool wLastSkipS1 = false;
  bool wLastUsedFused = false;
  uint64_t sceneCuts = 0;
  uint64_t gameMvFrames = 0;
  int deadGameMvConsec = 0;
  int deadGameMvCooldown = 0;
  uint64_t deadGameMvFallbacks = 0;
  bool displayTimingActive = false;
  bool presentTimingActive = false; // True when VK_EXT_present_timing is active (preferred over VK_GOOGLE_display_timing)
  uint64_t refreshDurationNs = 0;
  uint64_t refreshIntervalNs = 0;   // >0 from VK_EXT_present_timing = native Frame-0 hardware VRR signal!
  uint64_t ptTimeDomainId = 0;
  bool ptDomainIsMonotonic = false;
  uint64_t ptAutoPid2 = 0;
  bool vrrNativeRefreshInterval = false;
  bool fixedRefreshConfirmed = false;
  uint64_t obsRefreshNs = 0;
  uint64_t obsWin[5]{};
  int obsWinCnt = 0;
  int obsWinIdx = 0;
  int obsHigherCnt = 0;
  uint32_t nextDtPresentId = 1;
  uint64_t lastActualPresentNs = 0;
  uint64_t lastTargetPresentNs = 0;
  double lastOutPresMs = 0.0;
  uint64_t outPresCount = 0;
  bool useHwPresentTime = false;
  bool vrrDetected = false;
  bool vrrEnvForced = false;
  int vrrEnvOverride = -1; // -1 = auto, 0 = force fixed grid, 1 = force VRR continuous pacing
  int vrrDevCnt = 0;
  int vrrGridCnt = 0;
  uint64_t prevDtVrrNs = 0; // OLED gamma +/-6% slew-rate limiter state
  bool inLfcZone = false;
  double lfcDipStartMs = 0.0;
  double lfcExitStartMs = 0.0;
  double lfcFloorHzOverride = 0.0;
  double wLastS1Ms = 0.0, wLastCpuMs = 0.0, wLastS3Ms = 0.0;
  int wLastRc = 0;

  uint64_t realFrames = 0, genFrames = 0;
  int curSlot = 0;
  int parity = 0;
  int pendingPair = -1;
  double sumWaitNpu = 0, sumCpu = 0, sumS1 = 0, sumBridge = 0, sumS3 = 0;
  double sumPres = 0, sumAcq = 0;
  double tFirst = 0;
  bool active = false;

  /* Live ON/OFF switching via VELA_NPUFG_LIVE_FILE (0ms standby passthrough when fg=0) */
  bool canRun = true;
  bool liveMode = false;
  std::string livePath;
  bool wantActive = true;
  bool liveHasStat = false;
  struct timespec liveMtime{0, 0};
  off_t liveSize = -1;
  double liveLastCheckMs = 0.0;
  double retryAfterMs = 0.0;
  double retryBackoffMs = 2000.0;

  /* Stage-1 Input Lag Reduction: closed-loop Reflex-style GPU-queue JIT pacer (firstSubmitMs -> trueGpuCushionMs) */
  bool lowLatJit = true;
  bool loggedReflexSkip = false;
  double lastPresEntryMs = 0.0;
  double lastPresExitMs = 0.0;
  double lastJitSleptMs = 0.0;
  double emaFrameMs = 33.3;
  double emaCpuMs = 8.0;
  double prevCpuMs = 8.0;
  double cpuJitterEma = 0.5;
  double jitBackoffBumpMs = 0.0;
  double packSubmitMs[3]{0.0, 0.0, 0.0};
  struct FrameSubmitRing {
    uint64_t seq = 0;
    double firstSubmitMs = 0.0;
    double packSubmitMs = 0.0;
  };
  std::mutex jitRingMu;
  FrameSubmitRing submitRing[4]{};
  uint64_t frameSeq = 0;
  double wLastCushionMs = 0.0;
  bool wHasCushion = false;
  double wLastGpuQueueMs = 0.0;
  double wLastGpuDoneMs = 0.0;
  double emaGpuQueueMs = 0.0;
  double jitCtrlMs = 0.0;
  double sumGpuQueue = 0.0;

  /* Optional GPU/CPU micro-profiler (VELA_NPUFG_PROFILE=1 or profile=1 in live file; 0 overhead when off) */
  bool profEnabled = false;
  VkQueryPool qpool = VK_NULL_HANDLE;
  bool packTsValid[3]{false, false, false};
  bool warpTsValid[2]{false, false};
  uint64_t tPackCnt = 0, tWarpCnt = 0;
  double tPackTot = 0, tPackCopy = 0, tPackQrgb = 0, tPackDec = 0, tPackFgmv = 0, tPackS1 = 0;
  double tWarpTot = 0, tWarpSh = 0, tWarpGenCp = 0, tWarpHistCp = 0;
  double wLastBrCopyMs = 0, wLastBrNeonMs = 0;
  double sumBrCopy = 0, sumBrNeon = 0, sumJitSleep = 0;
  uint64_t jitCnt = 0;
  uint64_t passFrames = 0;
  double passT0 = 0.0;

  /* 1Hz atomic telemetry JSON (<livePath>.status.json) for Decky UI */
  std::string statusPath;
  double lastStatusWrite = 0.0;
  uint64_t statusLastReal = 0, statusLastGen = 0;
  double statusLastT = 0.0;

  /* 1-frame presenter present_wait compensation (prevents DXVK/VKD3D maxFrameLatency=1..2 from serializing GPU+NPU!) */
  std::mutex pidMu;
  uint64_t pidHist[16]{};
  uint32_t pidHistCnt = 0;
  uint64_t pid2Hist[16]{};
  uint32_t pid2HistCnt = 0;
  uint64_t nextLayerPid2 = 0;
  struct Pid2MapEnt { uint64_t appPid2 = 0; uint64_t layerPid2 = 0; };
  Pid2MapEnt pid2Map[32]{};
  uint32_t pid2MapHead = 0;
  uint64_t prevPresentedLayerPid2 = 0;
  uint64_t lastScanoutNs = 0;
  bool loggedPid2Scanout = false;
  int waitPidShift = 0; // VELA_NPUFG_WAIT_SHIFT (0..4, default 0 = Gen0 PresentId anchor -> L_eff = app latency!)
  bool loggedPidWait = false;
  bool loggedPresentExt = false;
};

struct DevData {
  VkDevice dev;
  VkPhysicalDevice pdev;
  InstData* id;
  uint32_t qf = 0;
  float tsPeriodNs = 0.0f;
  VkPhysicalDeviceMemoryProperties mp{};
  PFN_vkGetDeviceProcAddr gdpa;
  PFN_vkDestroyDevice destroyDevice;
  PFN_vkCreateSwapchainKHR createSwapchain;
  PFN_vkDestroySwapchainKHR destroySwapchain;
  PFN_vkGetSwapchainImagesKHR getSwapchainImages;
  PFN_vkAcquireNextImageKHR acquireNextImage;
  PFN_vkAcquireNextImage2KHR acquireNextImage2;
  PFN_vkQueuePresentKHR queuePresent;
  PFN_VelaWaitForPresentKHR waitForPresent;
  PFN_VelaWaitForPresent2KHR waitForPresent2;
  PFN_VelaSetLatencySleepModeNV setLatencySleepModeNV = nullptr;
  PFN_VelaLatencySleepNV latencySleepNV = nullptr;
  PFN_vkGetMemoryFdPropertiesKHR getMemFdProps;
  PFN_vkCreateImage createImage; PFN_vkDestroyImage destroyImage;
  PFN_vkGetImageMemoryRequirements getImageMemReq;
  PFN_vkAllocateMemory allocMem; PFN_vkFreeMemory freeMem;
  PFN_vkMapMemory mapMem; PFN_vkUnmapMemory unmapMem;
  PFN_vkInvalidateMappedMemoryRanges invalMem;
  PFN_vkBindImageMemory bindImageMem;
  PFN_vkCreateImageView createImageView; PFN_vkDestroyImageView destroyImageView;
  PFN_vkCreateBuffer createBuffer; PFN_vkDestroyBuffer destroyBuffer;
  PFN_vkGetBufferMemoryRequirements getBufMemReq; PFN_vkBindBufferMemory bindBufMem;
  PFN_vkCreateSampler createSampler; PFN_vkDestroySampler destroySampler;
  PFN_vkCreateShaderModule createShaderModule; PFN_vkDestroyShaderModule destroyShaderModule;
  PFN_vkCreateDescriptorPool createDescPool; PFN_vkDestroyDescriptorPool destroyDescPool;
  PFN_vkCreateDescriptorSetLayout createDsl; PFN_vkDestroyDescriptorSetLayout destroyDsl;
  PFN_vkAllocateDescriptorSets allocDs; PFN_vkUpdateDescriptorSets updateDs;
  PFN_vkCreatePipelineLayout createPl; PFN_vkDestroyPipelineLayout destroyPl;
  PFN_vkCreateComputePipelines createCompPipes; PFN_vkDestroyPipeline destroyPipe;
  PFN_vkCreatePipelineCache createPipeCache = nullptr;
  PFN_vkDestroyPipelineCache destroyPipeCache = nullptr;
  PFN_vkGetPipelineCacheData getPipeCacheData = nullptr;
  vela_pcache::DiskCache pipeCache{};
  vela_pcache::Fns pcacheFns() const { return {createPipeCache, destroyPipeCache, getPipeCacheData}; }
  PFN_vkCreateCommandPool createCmdPool; PFN_vkDestroyCommandPool destroyCmdPool;
  PFN_vkAllocateCommandBuffers allocCb; PFN_vkBeginCommandBuffer beginCb;
  PFN_vkEndCommandBuffer endCb; PFN_vkResetCommandBuffer resetCb;
  PFN_vkCmdPipelineBarrier cmdBarrier; PFN_vkCmdBindPipeline cmdBindPipe;
  PFN_vkCmdBindDescriptorSets cmdBindDs; PFN_vkCmdPushConstants cmdPushConst;
  PFN_vkCmdDispatch cmdDispatch; PFN_vkCmdBlitImage cmdBlitImage;
  PFN_vkCmdCopyImage cmdCopyImage; PFN_vkCmdFillBuffer cmdFillBuffer;
  PFN_vkCmdUpdateBuffer cmdUpdateBuffer;
  PFN_vkQueueSubmit queueSubmit;
  PFN_vkQueueSubmit2 queueSubmit2;
  PFN_vkQueueSubmit2KHR queueSubmit2KHR;
  PFN_vkQueueBindSparse queueBindSparse;
  PFN_vkQueueWaitIdle queueWaitIdle;
  PFN_vkGetDeviceQueue getDeviceQueue;
  PFN_vkGetDeviceQueue2 getDeviceQueue2;
  PFN_vkCreateFence createFence; PFN_vkDestroyFence destroyFence;
  PFN_vkWaitForFences waitFences; PFN_vkResetFences resetFences;
  PFN_vkGetFenceStatus getFenceStatus;
  PFN_vkCreateSemaphore createSem; PFN_vkDestroySemaphore destroySem;
  PFN_vkCreateQueryPool createQueryPool; PFN_vkDestroyQueryPool destroyQueryPool;
  PFN_vkCmdResetQueryPool cmdResetQueryPool; PFN_vkCmdWriteTimestamp cmdWriteTimestamp;
  PFN_vkGetQueryPoolResults getQueryPoolResults;
  PFN_vkDeviceWaitIdle devWaitIdle;
  PFN_vkGetRefreshCycleDurationGOOGLE getRefreshCycleDuration;
  PFN_vkGetPastPresentationTimingGOOGLE getPastPresentationTiming;
  PFN_VelaSetSwapchainPresentTimingQueueSizeEXT setSwapchainPresentTimingQueueSizeEXT = nullptr;
  PFN_VelaGetSwapchainTimingPropertiesEXT getSwapchainTimingPropertiesEXT = nullptr;
  PFN_VelaGetSwapchainTimeDomainPropertiesEXT getSwapchainTimeDomainPropertiesEXT = nullptr;
  PFN_VelaGetPastPresentationTimingEXT getPastPresentationTimingEXT = nullptr;
  struct QueueLockSlot {
    std::atomic<VkQueue> q{VK_NULL_HANDLE};
    std::mutex mu;
  };
  static constexpr int kMaxQueueSlots = 16;
  QueueLockSlot qLocks[kMaxQueueSlots];
  std::mutex qLockRegMu;
  std::mutex qLockFallbackMu;
  std::mutex& queueMutexFor(VkQueue q) {
    for (int i = 0; i < kMaxQueueSlots; i++) {
      if (qLocks[i].q.load(std::memory_order_acquire) == q) return qLocks[i].mu;
    }
    std::lock_guard<std::mutex> lk(qLockRegMu);
    for (int i = 0; i < kMaxQueueSlots; i++) {
      if (qLocks[i].q.load(std::memory_order_relaxed) == q) return qLocks[i].mu;
    }
    for (int i = 0; i < kMaxQueueSlots; i++) {
      if (qLocks[i].q.load(std::memory_order_relaxed) == VK_NULL_HANDLE) {
        qLocks[i].q.store(q, std::memory_order_release);
        return qLocks[i].mu;
      }
    }
    return qLockFallbackMu;
  }
  std::atomic<bool> useQueueMu{false};
  std::atomic<bool> reflexActive{false};
  std::atomic<uint64_t> curFrameFirstSubmitNs{0};
  bool hasInt64Atomics = false;
  bool hasShaderInt16 = false;
  bool hasSubgroupSizeControl = false;
  bool hasSwapMutableFmt = false;
  bool hasWriteWithoutFmt = false;
  bool hasDisplayTiming = false;
  bool hasPresentTiming = false;
  bool hasPresentAtAbsTime = false;
  bool hasPresentAtRelTime = false;
  bool hasPresentId2 = false;
  bool hasPresentWait2 = false;
  bool hasFifoLatestReady = false;
  VkQueue warpQ = VK_NULL_HANDLE;
  uint32_t warpQf = 0;
  bool warpQHasGfx = false;
  bool hasHighPrioWarpQ = false;
  bool hasGlobalPriority = false;

  /* Device-level VELAFGM1 GameMV + Depth snapshot ring (captured inside game Upscale CB, committed on QueueSubmit) */
  struct RetiredMetaRing {
    VkImage mvRing[4]{}, depRing[4]{};
    VkDeviceMemory mvMem[4]{}, depMem[4]{};
    VkImageView mvView[4]{}, depView[4]{};
    uint64_t retireFrame = 0;
  };
  struct FgMetaState {
    struct SlotMeta {
      uint32_t rw = 0, rh = 0;
      uint32_t mvW = 0, mvH = 0;
      uint32_t displayW = 0, displayH = 0;
      float mvScaleX = 0.0f, mvScaleY = 0.0f;
      uint32_t flags = 0;
      uint32_t seq = 0;
      bool valid = false;
    };
    struct PendingMetaCapture {
      int slot = -1;
      uint32_t rw = 0, rh = 0;
      uint32_t mvW = 0, mvH = 0;
      uint32_t displayW = 0, displayH = 0;
      float mvScaleX = 0.0f, mvScaleY = 0.0f;
      uint32_t flags = 0;
      uint32_t seq = 0;
      uint32_t ringGen = 0;
    };
    std::mutex mu;
    bool enabled = true;
    int activeSwaps = 0;
    uint32_t mvAllocW = 0, mvAllocH = 0;
    uint32_t depAllocW = 0, depAllocH = 0;
    VkFormat mvFmt = VK_FORMAT_UNDEFINED;
    VkFormat depFmt = VK_FORMAT_UNDEFINED;
    VkImage mvRing[4]{};
    VkDeviceMemory mvMem[4]{};
    VkImageView mvView[4]{};
    VkImage depRing[4]{};
    VkDeviceMemory depMem[4]{};
    VkImageView depView[4]{};
    SlotMeta slotMeta[4]{};
    std::vector<RetiredMetaRing> retired;
    std::unordered_map<VkCommandBuffer, PendingMetaCapture> pendingByCb;
    std::atomic<uint32_t> pendingCbCnt{0};
    uint32_t ringGen = 0;
    uint64_t completedFrames = 0;
    bool ringReady = false;
    int writeIdx = 0;
    int latestIdx = -1;
    int prevIdx = -1;
    int prev2Idx = -1;
    uint32_t rw = 0, rh = 0;
    uint32_t mvW = 0, mvH = 0;
    float mvScaleX = 0.0f, mvScaleY = 0.0f;
    uint32_t flags = 0;
    uint32_t latestSeq = 0;
    uint32_t consumedSeq = 0;
    uint64_t consumedCaptured = 0;
    bool resetSeen = false;
    uint64_t totalCaptured = 0;
    bool loggedFirst = false;
  } fgMeta;
};

static std::mutex gMu;
static std::unordered_map<void*, InstData*> gInst;
static std::unordered_map<void*, DevData*> gDev;
static std::unordered_map<VkSwapchainKHR, std::shared_ptr<FgSwapState>> gSwap;

struct FastDevEnt {
  std::atomic<void*> key{nullptr};
  DevData* d = nullptr;
};
static FastDevEnt gDevFast[16];
static std::atomic<int> gFgActive{0};

static inline void* dispKey(const void* o) { return *(void* const*)o; }

static void fastDevAdd(void* k, DevData* d) { // caller holds gMu
  for (auto& e : gDevFast) {
    if (e.key.load(std::memory_order_relaxed) == k) { e.d = d; return; }
  }
  for (auto& e : gDevFast) {
    if (!e.key.load(std::memory_order_relaxed)) {
      e.d = d;
      e.key.store(k, std::memory_order_release);
      return;
    }
  }
}

static void fastDevRemove(DevData* d) { // caller holds gMu
  for (auto& e : gDevFast) {
    if (e.d == d) {
      e.key.store(nullptr, std::memory_order_release);
      e.d = nullptr;
    }
  }
}

static inline DevData* findDevFast(const void* obj) {
  void* k = dispKey(obj);
  for (auto& e : gDevFast) {
    if (e.key.load(std::memory_order_acquire) == k) return e.d;
  }
  std::lock_guard<std::mutex> lk(gMu);
  auto it = gDev.find(k);
  return it != gDev.end() ? it->second : nullptr;
}

static uint32_t findMem(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req) {
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
    if (bits & (1u << i)) return i;
  return 0;
}

static uint32_t findHostCachedMem(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, bool* needInval, bool* isCached) {
  VkMemoryPropertyFlags ideal = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & ideal) == ideal) { *needInval = false; *isCached = true; return i; }
  VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & cached) == cached) { *needInval = true; *isCached = true; return i; }
  *needInval = false;
  *isCached = false;
  return findMem(mp, bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
}

static void imgBar(DevData* d, VkCommandBuffer cb, VkImage img, VkImageLayout o, VkImageLayout n,
                   VkAccessFlags sa, VkAccessFlags da, VkPipelineStageFlags ss, VkPipelineStageFlags ds) {
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, sa, da, o, n,
                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
  d->cmdBarrier(cb, ss, ds, 0, 0, nullptr, 0, nullptr, 1, &b);
}

static void copyOrBlit(DevData* d, FgSwapState* s, VkCommandBuffer cb, VkImage src, VkImage dst, bool useCopy) {
  if (useCopy) {
    VkImageCopy c{};
    c.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    c.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    c.extent = {s->W, s->H, 1};
    d->cmdCopyImage(cb, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
  } else {
    VkImageBlit b{};
    b.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    b.srcOffsets[1] = {(int32_t)s->W, (int32_t)s->H, 1};
    b.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    b.dstOffsets[1] = {(int32_t)s->W, (int32_t)s->H, 1};
    d->cmdBlitImage(cb, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b, VK_FILTER_NEAREST);
  }
}

/* ---- Ultra-fast 4-thread ARM64 NEON FP16 Stage 3 feat24 builder (GameMV Stage-3-only + ML-only!) ---- */
static float gU8Lut[256];
static bool gLutInit = false;
static void initU8Lut() {
  if (gLutInit) return;
  for (int i = 0; i < 256; i++) gU8Lut[i] = i * (1.0f / 255.0f);
  gLutInit = true;
}

#if defined(__aarch64__)
static inline float32x4_t u32ToF32x4(uint32_t p) {
  uint8x8_t u8 = vreinterpret_u8_u32(vdup_n_u32(p));
  uint16x4_t u16 = vget_low_u16(vmovl_u8(u8));
  return vcvtq_f32_u32(vmovl_u16(u16));
}

static inline void unpackHalf2(uint32_t packed, float& x, float& y) {
  float16x4_t h = vreinterpret_f16_u32(vdup_n_u32(packed));
  float32x4_t f = vcvt_f32_f16(h);
  x = vgetq_lane_f32(f, 0);
  y = vgetq_lane_f32(f, 1);
}

static inline void sampleBilinear480x270(const uint32_t* img, float fx, float fy, float& r, float& g, float& b) {
  if (fx < 0.0f) fx = 0.0f; else if (fx > 479.0f) fx = 479.0f;
  if (fy < 0.0f) fy = 0.0f; else if (fy > 269.0f) fy = 269.0f;
  int x0 = (int)fx, y0 = (int)fy;
  int x1 = x0 < 479 ? x0 + 1 : 479;
  int y1 = y0 < 269 ? y0 + 1 : 269;
  float wx = fx - x0, wy = fy - y0;
  float iy = 1.0f - wy;
  float w00 = (1.0f - wx) * iy;
  float w10 = wx * iy;
  float w01 = (1.0f - wx) * wy;
  float w11 = wx * wy;
  const uint32_t* row0 = img + y0 * 480;
  const uint32_t* row1 = img + y1 * 480;
  float32x4_t acc = vmulq_n_f32(u32ToF32x4(row0[x0]), w00);
  acc = vfmaq_n_f32(acc, u32ToF32x4(row0[x1]), w10);
  acc = vfmaq_n_f32(acc, u32ToF32x4(row1[x0]), w01);
  acc = vfmaq_n_f32(acc, u32ToF32x4(row1[x1]), w11);
  acc = vmulq_n_f32(acc, 1.0f / 255.0f);
  r = vgetq_lane_f32(acc, 0);
  g = vgetq_lane_f32(acc, 1);
  b = vgetq_lane_f32(acc, 2);
}
#else
static inline float fp16ToF32(uint16_t h) {
  __fp16 v;
  std::memcpy(&v, &h, 2);
  return (float)v;
}
static inline void unpackHalf2(uint32_t packed, float& x, float& y) {
  x = fp16ToF32((uint16_t)(packed & 0xFFFFu));
  y = fp16ToF32((uint16_t)(packed >> 16));
}
static inline void sampleBilinear480x270(const uint32_t* img, float fx, float fy, float& r, float& g, float& b) {
  if (fx < 0.0f) fx = 0.0f; else if (fx > 479.0f) fx = 479.0f;
  if (fy < 0.0f) fy = 0.0f; else if (fy > 269.0f) fy = 269.0f;
  int x0 = (int)fx, y0 = (int)fy;
  int x1 = x0 < 479 ? x0 + 1 : 479;
  int y1 = y0 < 269 ? y0 + 1 : 269;
  float wx = fx - x0, wy = fy - y0;
  float w00 = (1.0f - wx) * (1.0f - wy);
  float w10 = wx * (1.0f - wy);
  float w01 = (1.0f - wx) * wy;
  float w11 = wx * wy;
  const uint32_t* row0 = img + y0 * 480;
  const uint32_t* row1 = img + y1 * 480;
  uint32_t p00 = row0[x0], p10 = row0[x1], p01 = row1[x0], p11 = row1[x1];
  r = w00 * gU8Lut[p00 & 0xFF] + w10 * gU8Lut[p10 & 0xFF] + w01 * gU8Lut[p01 & 0xFF] + w11 * gU8Lut[p11 & 0xFF];
  g = w00 * gU8Lut[(p00 >> 8) & 0xFF] + w10 * gU8Lut[(p10 >> 8) & 0xFF] + w01 * gU8Lut[(p01 >> 8) & 0xFF] + w11 * gU8Lut[(p11 >> 8) & 0xFF];
  b = w00 * gU8Lut[(p00 >> 16) & 0xFF] + w10 * gU8Lut[(p10 >> 16) & 0xFF] + w01 * gU8Lut[(p01 >> 16) & 0xFF] + w11 * gU8Lut[(p11 >> 16) & 0xFF];
}
#endif

static double buildMlfiS3Rows(const uint32_t* q0, const uint32_t* q1, const float* flowPx,
                              const uint32_t* splCpu, bool useGameMv, bool skipS1,
                              __fp16* dst, int yStart, int yEnd) {
  constexpr int W4 = 480, W8 = 240, H8 = 135;
  constexpr uint32_t NOMV = 0x7BFF7BFFu;
  constexpr float kInv255 = 1.0f / 255.0f;
  alignas(64) __fp16 rowBuf[W4 * 24];
  double sumDy = 0.0;

  for (int y = yStart; y < yEnd; y++) {
    const uint32_t* r0 = q0 + y * W4;
    const uint32_t* r1 = q1 + y * W4;
    __fp16* out = rowBuf;

    if (useGameMv && skipS1) {
      /* Ultra-fast Stage-3-only GameMV path: 2 bilinear samples on 95%+ pixels! */
      const uint32_t* splRow = splCpu + y * W4 * 4;
      for (int x = 0; x < W4; x++) {
        uint32_t p0 = r0[x], p1 = r1[x];
        float c0r = (p0 & 0xFFu) * kInv255, c0g = ((p0 >> 8) & 0xFFu) * kInv255, c0b = ((p0 >> 16) & 0xFFu) * kInv255;
        float c1r = (p1 & 0xFFu) * kInv255, c1g = ((p1 >> 8) & 0xFFu) * kInv255, c1b = ((p1 >> 16) & 0xFFu) * kInv255;

        const uint32_t* sp = splRow + x * 4;
        bool ok0 = (sp[0] != NOMV);
        bool ok1 = (sp[1] != NOMV);
        float d0x, d0y, d1x, d1y;
        unpackHalf2(sp[2], d0x, d0y);
        unpackHalf2(sp[3], d1x, d1y);

        float ml0r, ml0g, ml0b, ml1r, ml1g, ml1b;
        sampleBilinear480x270(q0, x + d0x * 480.0f, y + d0y * 270.0f, ml0r, ml0g, ml0b);
        sampleBilinear480x270(q1, x + d1x * 480.0f, y + d1y * 270.0f, ml1r, ml1g, ml1b);

        float gw0r = ok0 ? ml0r : c0r, gw0g = ok0 ? ml0g : c0g, gw0b = ok0 ? ml0b : c0b;
        float gw1r = ok1 ? ml1r : c1r, gw1g = ok1 ? ml1g : c1g, gw1b = ok1 ? ml1b : c1b;
        float val0 = ok0 ? 1.0f : 0.0f;
        float val1 = ok1 ? 1.0f : 0.0f;

        float y0 = 0.299f * c0r + 0.587f * c0g + 0.114f * c0b;
        float y1 = 0.299f * c1r + 0.587f * c1g + 0.114f * c1b;
        float yml0 = 0.299f * ml0r + 0.587f * ml0g + 0.114f * ml0b;
        float yml1 = 0.299f * ml1r + 0.587f * ml1g + 0.114f * ml1b;
        float ygw0 = ok0 ? yml0 : y0;
        float ygw1 = ok1 ? yml1 : y1;
        float dy01 = fabsf(y0 - y1);
        sumDy += dy01;

#if defined(__aarch64__)
        float vbuf[24] = {
          gw0r, gw0g, gw0b, gw1r, gw1g, gw1b, ml0r, ml0g,
          ml0b, ml1r, ml1g, ml1b, val0, val1, c0r, c0g,
          c0b, c1r, c1g, c1b, dy01, fabsf(ygw0 - ygw1), fabsf(ygw0 - yml0), fabsf(yml0 - yml1)
        };
        vst1_f16(out + 0,  vcvt_f16_f32(vld1q_f32(vbuf + 0)));
        vst1_f16(out + 4,  vcvt_f16_f32(vld1q_f32(vbuf + 4)));
        vst1_f16(out + 8,  vcvt_f16_f32(vld1q_f32(vbuf + 8)));
        vst1_f16(out + 12, vcvt_f16_f32(vld1q_f32(vbuf + 12)));
        vst1_f16(out + 16, vcvt_f16_f32(vld1q_f32(vbuf + 16)));
        vst1_f16(out + 20, vcvt_f16_f32(vld1q_f32(vbuf + 20)));
#else
        out[0] = (__fp16)gw0r; out[1] = (__fp16)gw0g; out[2] = (__fp16)gw0b;
        out[3] = (__fp16)gw1r; out[4] = (__fp16)gw1g; out[5] = (__fp16)gw1b;
        out[6] = (__fp16)ml0r; out[7] = (__fp16)ml0g; out[8] = (__fp16)ml0b;
        out[9] = (__fp16)ml1r; out[10] = (__fp16)ml1g; out[11] = (__fp16)ml1b;
        out[12] = (__fp16)val0; out[13] = (__fp16)val1;
        out[14] = (__fp16)c0r; out[15] = (__fp16)c0g; out[16] = (__fp16)c0b;
        out[17] = (__fp16)c1r; out[18] = (__fp16)c1g; out[19] = (__fp16)c1b;
        out[20] = (__fp16)dy01; out[21] = (__fp16)fabsf(ygw0 - ygw1);
        out[22] = (__fp16)fabsf(ygw0 - yml0); out[23] = (__fp16)fabsf(yml0 - yml1);
#endif
        out += 24;
      }
      std::memcpy(dst + y * W4 * 24, rowBuf, sizeof(rowBuf));
      continue;
    }

    float fy8 = (y + 0.5f) * 0.5f - 0.5f;
    int fy0 = fy8 < 0.0f ? 0 : (int)fy8;
    int fy1 = fy0 < H8 - 1 ? fy0 + 1 : H8 - 1;
    float fwy = fy8 < 0.0f ? 0.0f : (fy8 > H8 - 1 ? 0.0f : fy8 - fy0);
    const float* flRow0 = flowPx + fy0 * W8 * 4;
    const float* flRow1 = flowPx + fy1 * W8 * 4;
    const uint32_t* splRow = useGameMv ? (splCpu + y * W4 * 4) : nullptr;

    for (int x = 0; x < W4; x++) {
      float fx8 = (x + 0.5f) * 0.5f - 0.5f;
      int fx0 = fx8 < 0.0f ? 0 : (int)fx8;
      int fx1 = fx0 < W8 - 1 ? fx0 + 1 : W8 - 1;
      float fwx = fx8 < 0.0f ? 0.0f : (fx8 > W8 - 1 ? 0.0f : fx8 - fx0);
      float a00 = (1.0f - fwx) * (1.0f - fwy);
      float a10 = fwx * (1.0f - fwy);
      float a01 = (1.0f - fwx) * fwy;
      float a11 = fwx * fwy;

      const float* c00 = flRow0 + fx0 * 4;
      const float* c10 = flRow0 + fx1 * 4;
      const float* c01 = flRow1 + fx0 * 4;
      const float* c11 = flRow1 + fx1 * 4;
#if defined(__aarch64__)
      float32x4_t vf = vmulq_n_f32(vld1q_f32(c00), a00);
      vf = vfmaq_n_f32(vf, vld1q_f32(c10), a10);
      vf = vfmaq_n_f32(vf, vld1q_f32(c01), a01);
      vf = vfmaq_n_f32(vf, vld1q_f32(c11), a11);
      float f0x = vgetq_lane_f32(vf, 0), f0y = vgetq_lane_f32(vf, 1);
      float f1x = vgetq_lane_f32(vf, 2), f1y = vgetq_lane_f32(vf, 3);
#else
      float f0x = a00 * c00[0] + a10 * c10[0] + a01 * c01[0] + a11 * c11[0];
      float f0y = a00 * c00[1] + a10 * c10[1] + a01 * c01[1] + a11 * c11[1];
      float f1x = a00 * c00[2] + a10 * c10[2] + a01 * c01[2] + a11 * c11[2];
      float f1y = a00 * c00[3] + a10 * c10[3] + a01 * c01[3] + a11 * c11[3];
#endif

      float ml0r, ml0g, ml0b, ml1r, ml1g, ml1b;
      sampleBilinear480x270(q0, x + 2.0f * f0x, y + 2.0f * f0y, ml0r, ml0g, ml0b);
      sampleBilinear480x270(q1, x + 2.0f * f1x, y + 2.0f * f1y, ml1r, ml1g, ml1b);

      uint32_t p0 = r0[x], p1 = r1[x];
      float c0r = (p0 & 0xFFu) * kInv255, c0g = ((p0 >> 8) & 0xFFu) * kInv255, c0b = ((p0 >> 16) & 0xFFu) * kInv255;
      float c1r = (p1 & 0xFFu) * kInv255, c1g = ((p1 >> 8) & 0xFFu) * kInv255, c1b = ((p1 >> 16) & 0xFFu) * kInv255;

      float gw0r = c0r, gw0g = c0g, gw0b = c0b;
      float gw1r = c1r, gw1g = c1g, gw1b = c1b;
      float val0 = 0.0f, val1 = 0.0f;
      if (splRow) {
        const uint32_t* sp = splRow + x * 4;
        if (sp[0] != NOMV) {
          float g0x, g0y; unpackHalf2(sp[0], g0x, g0y);
          sampleBilinear480x270(q0, x + g0x * 480.0f, y + g0y * 270.0f, gw0r, gw0g, gw0b);
          val0 = 1.0f;
        }
        if (sp[1] != NOMV) {
          float g1x, g1y; unpackHalf2(sp[1], g1x, g1y);
          sampleBilinear480x270(q1, x + g1x * 480.0f, y + g1y * 270.0f, gw1r, gw1g, gw1b);
          val1 = 1.0f;
        }
      }

      float y0 = 0.299f * c0r + 0.587f * c0g + 0.114f * c0b;
      float y1 = 0.299f * c1r + 0.587f * c1g + 0.114f * c1b;
      float ygw0 = 0.299f * gw0r + 0.587f * gw0g + 0.114f * gw0b;
      float ygw1 = 0.299f * gw1r + 0.587f * gw1g + 0.114f * gw1b;
      float yml0 = 0.299f * ml0r + 0.587f * ml0g + 0.114f * ml0b;
      float yml1 = 0.299f * ml1r + 0.587f * ml1g + 0.114f * ml1b;
      float dy01 = fabsf(y0 - y1);
      sumDy += dy01;

#if defined(__aarch64__)
      float vbuf[24] = {
        gw0r, gw0g, gw0b, gw1r, gw1g, gw1b, ml0r, ml0g,
        ml0b, ml1r, ml1g, ml1b, val0, val1, c0r, c0g,
        c0b, c1r, c1g, c1b, dy01, fabsf(ygw0 - ygw1), fabsf(ygw0 - yml0), fabsf(yml0 - yml1)
      };
      vst1_f16(out + 0,  vcvt_f16_f32(vld1q_f32(vbuf + 0)));
      vst1_f16(out + 4,  vcvt_f16_f32(vld1q_f32(vbuf + 4)));
      vst1_f16(out + 8,  vcvt_f16_f32(vld1q_f32(vbuf + 8)));
      vst1_f16(out + 12, vcvt_f16_f32(vld1q_f32(vbuf + 12)));
      vst1_f16(out + 16, vcvt_f16_f32(vld1q_f32(vbuf + 16)));
      vst1_f16(out + 20, vcvt_f16_f32(vld1q_f32(vbuf + 20)));
#else
      out[0] = (__fp16)gw0r; out[1] = (__fp16)gw0g; out[2] = (__fp16)gw0b;
      out[3] = (__fp16)gw1r; out[4] = (__fp16)gw1g; out[5] = (__fp16)gw1b;
      out[6] = (__fp16)ml0r; out[7] = (__fp16)ml0g; out[8] = (__fp16)ml0b;
      out[9] = (__fp16)ml1r; out[10] = (__fp16)ml1g; out[11] = (__fp16)ml1b;
      out[12] = (__fp16)val0; out[13] = (__fp16)val1;
      out[14] = (__fp16)c0r; out[15] = (__fp16)c0g; out[16] = (__fp16)c0b;
      out[17] = (__fp16)c1r; out[18] = (__fp16)c1g; out[19] = (__fp16)c1b;
      out[20] = (__fp16)dy01; out[21] = (__fp16)fabsf(ygw0 - ygw1);
      out[22] = (__fp16)fabsf(ygw0 - yml0); out[23] = (__fp16)fabsf(yml0 - yml1);
#endif
      out += 24;
    }
    std::memcpy(dst + y * W4 * 24, rowBuf, sizeof(rowBuf));
  }
  return sumDy;
}

static double buildMlfiS3Rows320(const uint32_t* q0, const uint32_t* q1, const float* flowPx,
                                 __fp16* dst, int yStart, int yEnd) {
  constexpr int W3 = 320, W8 = 240, H8 = 135;
  alignas(64) __fp16 rowBuf[W3 * 24];
  double sumDy = 0.0;

  for (int y = yStart; y < yEnd; y++) {
    __fp16* out = rowBuf;
    float v4  = (y + 0.5f) * 1.5f  - 0.5f;
    float fy8 = (y + 0.5f) * 0.75f - 0.5f;
    int fy0 = fy8 < 0.0f ? 0 : (int)fy8;
    int fy1 = fy0 < H8 - 1 ? fy0 + 1 : H8 - 1;
    float fwy = fy8 < 0.0f ? 0.0f : (fy8 > H8 - 1 ? 0.0f : fy8 - fy0);
    const float* flRow0 = flowPx + fy0 * W8 * 4;
    const float* flRow1 = flowPx + fy1 * W8 * 4;

    for (int x = 0; x < W3; x++) {
      float u4  = (x + 0.5f) * 1.5f  - 0.5f;
      float fx8 = (x + 0.5f) * 0.75f - 0.5f;
      int fx0 = fx8 < 0.0f ? 0 : (int)fx8;
      int fx1 = fx0 < W8 - 1 ? fx0 + 1 : W8 - 1;
      float fwx = fx8 < 0.0f ? 0.0f : (fx8 > W8 - 1 ? 0.0f : fx8 - fx0);
      float a00 = (1.0f - fwx) * (1.0f - fwy);
      float a10 = fwx * (1.0f - fwy);
      float a01 = (1.0f - fwx) * fwy;
      float a11 = fwx * fwy;

      const float* k00 = flRow0 + fx0 * 4;
      const float* k10 = flRow0 + fx1 * 4;
      const float* k01 = flRow1 + fx0 * 4;
      const float* k11 = flRow1 + fx1 * 4;
#if defined(__aarch64__)
      float32x4_t vf = vmulq_n_f32(vld1q_f32(k00), a00);
      vf = vfmaq_n_f32(vf, vld1q_f32(k10), a10);
      vf = vfmaq_n_f32(vf, vld1q_f32(k01), a01);
      vf = vfmaq_n_f32(vf, vld1q_f32(k11), a11);
      float f0x = vgetq_lane_f32(vf, 0), f0y = vgetq_lane_f32(vf, 1);
      float f1x = vgetq_lane_f32(vf, 2), f1y = vgetq_lane_f32(vf, 3);
#else
      float f0x = a00 * k00[0] + a10 * k10[0] + a01 * k01[0] + a11 * k11[0];
      float f0y = a00 * k00[1] + a10 * k10[1] + a01 * k01[1] + a11 * k11[1];
      float f1x = a00 * k00[2] + a10 * k10[2] + a01 * k01[2] + a11 * k11[2];
      float f1y = a00 * k00[3] + a10 * k10[3] + a01 * k01[3] + a11 * k11[3];
#endif
      if (!std::isfinite(f0x) || !std::isfinite(f0y)) { f0x = 0.0f; f0y = 0.0f; }
      if (!std::isfinite(f1x) || !std::isfinite(f1y)) { f1x = 0.0f; f1y = 0.0f; }

      float c0r, c0g, c0b, c1r, c1g, c1b, ml0r, ml0g, ml0b, ml1r, ml1g, ml1b;
      sampleBilinear480x270(q0, u4, v4, c0r, c0g, c0b);
      sampleBilinear480x270(q1, u4, v4, c1r, c1g, c1b);
      sampleBilinear480x270(q0, u4 + 2.0f * f0x, v4 + 2.0f * f0y, ml0r, ml0g, ml0b);
      sampleBilinear480x270(q1, u4 + 2.0f * f1x, v4 + 2.0f * f1y, ml1r, ml1g, ml1b);

      float y0   = 0.299f * c0r  + 0.587f * c0g  + 0.114f * c0b;
      float y1   = 0.299f * c1r  + 0.587f * c1g  + 0.114f * c1b;
      float yml0 = 0.299f * ml0r + 0.587f * ml0g + 0.114f * ml0b;
      float yml1 = 0.299f * ml1r + 0.587f * ml1g + 0.114f * ml1b;
      float dy01 = fabsf(y0 - y1);
      sumDy += dy01;

#if defined(__aarch64__)
      float vbuf[24] = {
        c0r, c0g, c0b, c1r, c1g, c1b, ml0r, ml0g,
        ml0b, ml1r, ml1g, ml1b, 0.0f, 0.0f, c0r, c0g,
        c0b, c1r, c1g, c1b, dy01, dy01, fabsf(y0 - yml0), fabsf(yml0 - yml1)
      };
      vst1_f16(out + 0,  vcvt_f16_f32(vld1q_f32(vbuf + 0)));
      vst1_f16(out + 4,  vcvt_f16_f32(vld1q_f32(vbuf + 4)));
      vst1_f16(out + 8,  vcvt_f16_f32(vld1q_f32(vbuf + 8)));
      vst1_f16(out + 12, vcvt_f16_f32(vld1q_f32(vbuf + 12)));
      vst1_f16(out + 16, vcvt_f16_f32(vld1q_f32(vbuf + 16)));
      vst1_f16(out + 20, vcvt_f16_f32(vld1q_f32(vbuf + 20)));
#else
      out[0] = (__fp16)c0r; out[1] = (__fp16)c0g; out[2] = (__fp16)c0b;
      out[3] = (__fp16)c1r; out[4] = (__fp16)c1g; out[5] = (__fp16)c1b;
      out[6] = (__fp16)ml0r; out[7] = (__fp16)ml0g; out[8] = (__fp16)ml0b;
      out[9] = (__fp16)ml1r; out[10] = (__fp16)ml1g; out[11] = (__fp16)ml1b;
      out[12] = (__fp16)0.0f; out[13] = (__fp16)0.0f;
      out[14] = (__fp16)c0r; out[15] = (__fp16)c0g; out[16] = (__fp16)c0b;
      out[17] = (__fp16)c1r; out[18] = (__fp16)c1g; out[19] = (__fp16)c1b;
      out[20] = (__fp16)dy01; out[21] = (__fp16)dy01;
      out[22] = (__fp16)fabsf(y0 - yml0); out[23] = (__fp16)fabsf(yml0 - yml1);
#endif
      out += 24;
    }
    std::memcpy(dst + y * W3 * 24, rowBuf, sizeof(rowBuf));
  }
  return sumDy;
}

struct AllQueuesLock {
  DevData* d;
  bool locked = false;
  explicit AllQueuesLock(DevData* dev) : d(dev) {
    if (!d) return;
    for (int i = 0; i < DevData::kMaxQueueSlots; i++) d->qLocks[i].mu.lock();
    d->qLockFallbackMu.lock();
    locked = true;
  }
  ~AllQueuesLock() {
    if (!locked || !d) return;
    d->qLockFallbackMu.unlock();
    for (int i = DevData::kMaxQueueSlots - 1; i >= 0; i--) d->qLocks[i].mu.unlock();
  }
};

static VkPipeline getWarpPipeline(DevData* d, FgSwapState* s, bool isRife, bool hasGameMv, bool isUnbiased, bool hudOn, bool is3x) {
  uint32_t mask = (isRife ? 1u : 0u) | (hasGameMv ? 2u : 0u) | (isUnbiased ? 4u : 0u) | (hudOn ? 8u : 0u) | (is3x ? 16u : 0u);
  VkPipeline cached = s->pWarpSpec[mask].load(std::memory_order_acquire);
  if (cached != VK_NULL_HANDLE) return cached;
  std::lock_guard<std::mutex> lk(s->warpPipeMu);
  cached = s->pWarpSpec[mask].load(std::memory_order_relaxed);
  if (cached != VK_NULL_HANDLE) return cached;
  if (s->smWarp == VK_NULL_HANDLE || s->plWarp == VK_NULL_HANDLE) return s->pWarp;
  uint32_t specData[6] = {
    isRife ? 1u : 0u,
    hasGameMv ? 1u : 0u,
    isUnbiased ? 1u : 0u,
    hudOn ? 1u : 0u,
    is3x ? 1u : 0u,
    s->isHdrFloat ? 1u : 2u,
  };
  VkSpecializationMapEntry entries[6] = {
    {0, 0, sizeof(uint32_t)},
    {1, 4, sizeof(uint32_t)},
    {2, 8, sizeof(uint32_t)},
    {3, 12, sizeof(uint32_t)},
    {4, 16, sizeof(uint32_t)},
    {5, 20, sizeof(uint32_t)},
  };
  uint32_t specCnt = s->useHdrWarp ? 6u : 5u;
  VkSpecializationInfo specInfo{specCnt, entries, specCnt * sizeof(uint32_t), specData};
  VkPipelineShaderStageCreateFlags stageFlags = d->hasSubgroupSizeControl
      ? (VkPipelineShaderStageCreateFlags)VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT : 0u;
  VkComputePipelineCreateInfo cp{
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, stageFlags,
     VK_SHADER_STAGE_COMPUTE_BIT, s->smWarp, "main", &specInfo},
    s->plWarp, VK_NULL_HANDLE, -1
  };
  VkPipeline outP = VK_NULL_HANDLE;
  if (d->createCompPipes(d->dev, d->pipeCache.handle, 1, &cp, nullptr, &outP) == VK_SUCCESS && outP != VK_NULL_HANDLE) {
    s->pWarpSpec[mask].store(outP, std::memory_order_release);
    return outP;
  }
  return s->pWarp;
}

static void bridgeHelperLoop(FgSwapState* s, int idx) {
  pinWorkerOffPrime();
  uint64_t seen = 0;
  static const int kBounds480[4] = { 68, 136, 203, 270 };
  static const int kBounds320[4] = { 45, 90, 135, 180 };
  while (true) {
    std::unique_lock<std::mutex> lk(s->hMu);
    s->hCv.wait(lk, [&] { return s->hStop || s->hGen != seen; });
    if (s->hStop) break;
    seen = s->hGen;
    const uint32_t* q0 = s->hQ0;
    const uint32_t* q1 = s->hQ1;
    const float* fl = s->hFl;
    const uint32_t* spl = s->hSpl;
    bool useGm = s->hUseGameMv;
    bool skipS1 = s->hSkipS1;
    bool is320 = s->useS3_320;
    __fp16* dst = s->hDst;
    lk.unlock();

    double dy = is320
      ? buildMlfiS3Rows320(q0, q1, fl, dst, kBounds320[idx], kBounds320[idx + 1])
      : buildMlfiS3Rows(q0, q1, fl, spl, useGm, skipS1, dst, kBounds480[idx], kBounds480[idx + 1]);

    lk.lock();
    s->hLumaDiff[idx + 1] = dy;
    if (++s->hDoneCount == 3) s->hDoneCv.notify_one();
  }
}

static float buildMlfiS3Feat24(FgSwapState* s, int a, int b, const __fp16* flowPx, bool useGameMv, bool skipS1, __fp16* dst) {
  constexpr int W4 = 480, H4 = 270, W8 = 240, H8 = 135;
  double t0 = now_ms();
  if (s->qRgbNeedInval && s->d->invalMem) {
    VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, s->qRgbMem[b], 0, VK_WHOLE_SIZE};
    s->d->invalMem(s->d->dev, 1, &mr);
    if (s->lastCopiedSlot != a) {
      VkMappedMemoryRange mrA{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, s->qRgbMem[a], 0, VK_WHOLE_SIZE};
      s->d->invalMem(s->d->dev, 1, &mrA);
    }
  }
  const uint32_t* q0 = s->qRgbPtr[a];
  const uint32_t* q1 = s->qRgbPtr[b];
  if (!s->qRgbIsCached) {
    if (s->lastCopiedSlot != a) std::memcpy(s->qCpu[a].data(), s->qRgbPtr[a], W4 * H4 * 4);
    std::memcpy(s->qCpu[b].data(), s->qRgbPtr[b], W4 * H4 * 4);
    q0 = s->qCpu[a].data();
    q1 = s->qCpu[b].data();
  }
  s->lastCopiedSlot = b;

  const uint32_t* spl = nullptr;
  if (useGameMv && s->splCpuPtr) {
    if (s->splCpuNeedInval && s->d->invalMem) {
      VkMappedMemoryRange mrS{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, s->splCpuMem, 0, VK_WHOLE_SIZE};
      s->d->invalMem(s->d->dev, 1, &mrS);
    }
    if (s->splCpuIsCached) {
      spl = s->splCpuPtr;
    } else {
      std::memcpy(s->splCpuCopy.data(), s->splCpuPtr, (size_t)W4 * H4 * 16);
      spl = s->splCpuCopy.data();
    }
  }

  float* fl = nullptr;
  if (!(useGameMv && skipS1) && flowPx) {
    fl = s->flowCpu.data();
#if defined(__aarch64__)
    for (int i = 0; i < W8 * H8 * 4; i += 4) vst1q_f32(fl + i, vcvt_f32_f16(vld1_f16(flowPx + i)));
#else
    for (int i = 0; i < W8 * H8 * 4; i++) fl[i] = (float)flowPx[i];
#endif
  }
  double tCopy = now_ms();

  {
    std::lock_guard<std::mutex> lk(s->hMu);
    s->hQ0 = q0; s->hQ1 = q1; s->hFl = fl; s->hSpl = spl;
    s->hUseGameMv = useGameMv; s->hSkipS1 = skipS1; s->hDst = dst;
    s->hDoneCount = 0;
    s->hGen++;
  }
  s->hCv.notify_all();
  double dy0 = s->useS3_320
    ? buildMlfiS3Rows320(q0, q1, fl, dst, 0, 45)
    : buildMlfiS3Rows(q0, q1, fl, spl, useGameMv, skipS1, dst, 0, 68);
  {
    std::unique_lock<std::mutex> lk(s->hMu);
    s->hDoneCv.wait(lk, [&] { return s->hDoneCount == 3 || s->hStop; });
  }
  if (!s->useS3_320) {
    std::memset(dst + H4 * W4 * 24, 0, 2 * W4 * 24 * sizeof(__fp16));
  }
  double tEnd = now_ms();
  s->wLastBrCopyMs = tCopy - t0;
  s->wLastBrNeonMs = tEnd - tCopy;
  double denom = s->useS3_320 ? (double)(320 * 180) : (double)(W4 * H4);
  return (float)((dy0 + s->hLumaDiff[1] + s->hLumaDiff[2] + s->hLumaDiff[3]) / denom);
}

static bool runGpuBridge(FgSwapState* s, int pair, int slot, float* outMeanDy) {
  DevData* d = s->d;
  VkQueue q = s->presentQ;
  if (!d || !q || !s->cbBridge || !s->fenceBridge || !s->pBridge) return false;
  int sl = slot & 1;

  d->resetFences(d->dev, 1, &s->fenceBridge);
  d->resetCb(s->cbBridge, 0);
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
  d->beginCb(s->cbBridge, &bi);

  if (d->cmdFillBuffer) {
    d->cmdFillBuffer(s->cbBridge, s->cutBuf, (VkDeviceSize)sl * 256ULL, 16, 0);
  } else if (s->cutPtr) {
    volatile uint32_t* cp = s->cutPtr + sl * 64;
    for (int k = 0; k < 4; k++) cp[k] = 0;
  }

  VkBufferMemoryBarrier preBars[2] = {
    {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
     VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->s1.buf, s->s1.outOff[sl][1], s->s1.bytes[1]},
    {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT,
     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
     VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->cutBuf, (VkDeviceSize)sl * 256ULL, 16},
  };
  d->cmdBarrier(s->cbBridge, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 2, preBars, 0, nullptr);

  d->cmdBindPipe(s->cbBridge, VK_PIPELINE_BIND_POINT_COMPUTE, s->pBridge);
  d->cmdBindDs(s->cbBridge, VK_PIPELINE_BIND_POINT_COMPUTE, s->plBridge, 0, 1, &s->dsBridge[pair][sl], 0, nullptr);
  struct { int isHdrFloat, s3W, s3H, s3HPad; } pcBr{s->isHdrFloat, (int)s->s3W, (int)s->s3H, (int)s->s3HPad};
  d->cmdPushConst(s->cbBridge, s->plBridge, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcBr), &pcBr);
  d->cmdDispatch(s->cbBridge, (s->s3W + 15u) / 16u, (s->s3HPad + 15u) / 16u, 1);

  VkBufferMemoryBarrier postBars[2] = {
    {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
     VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->s3.buf, s->s3.inOff[sl], s->s3.bytes[0]},
    {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
     VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->cutBuf, (VkDeviceSize)sl * 256ULL, 16},
  };
  d->cmdBarrier(s->cbBridge, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                0, 0, nullptr, 2, postBars, 0, nullptr);
  d->endCb(s->cbBridge);

  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &s->cbBridge, 0, nullptr};
  VkResult sr;
  {
    std::lock_guard<std::mutex> qlk(d->queueMutexFor(q));
    sr = d->queueSubmit(q, 1, &si, s->fenceBridge);
  }
  if (sr != VK_SUCCESS) return false;
  if (d->waitFences(d->dev, 1, &s->fenceBridge, VK_TRUE, 1000000000ULL) != VK_SUCCESS) return false;
  uint32_t sum = s->cutPtr ? s->cutPtr[sl * 64] : 0u;
  *outMeanDy = (float)sum / ((float)s->s3W * (float)s->s3H * 255.0f);
  return true;
}

static void pacerLoop(FgSwapState* s) {
  pinWorkerOffPrime();
  prctl(PR_SET_TIMERSLACK, 1000ul, 0, 0, 0);
  while (true) {
    FgSwapState::PacedItem item{};
    {
      std::unique_lock<std::mutex> lk(s->pcMu);
      s->pcCv.wait(lk, [&] { return s->pcStop || s->pcCnt > 0; });
      if (s->pcStop && s->pcCnt == 0) break;
      item = s->pcQ[0];
      while (!s->pcFlushNow && !s->pcStop) {
        double rem = item.deadlineMs - now_ms();
        if (rem <= 0.12) break;
        auto dur = std::chrono::microseconds((long long)((rem - 0.08) * 1000.0));
        if (dur.count() > 0) s->pcCv.wait_for(lk, dur);
      }
      bool doSpin = (!s->pcFlushNow && !s->pcStop);
      lk.unlock();
      if (doSpin) {
        while (now_ms() < item.deadlineMs) {
#if defined(__aarch64__)
          asm volatile("yield" ::: "memory");
#endif
        }
      }
    }
    if (item.imgIdx != UINT32_MAX && s->d && s->presentQ) {
      VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, nullptr,
                          item.waitSem ? 1u : 0u, item.waitSem ? &item.waitSem : nullptr,
                          1, &s->sc, &item.imgIdx, nullptr};
      std::lock_guard<std::mutex> qlk(s->d->queueMutexFor(s->presentQ));
      s->d->queuePresent(s->presentQ, &pi);
    }
    {
      std::lock_guard<std::mutex> lk(s->pcMu);
      if (s->pcCnt > 1) {
        s->pcQ[0] = s->pcQ[1];
        s->pcCnt = 1;
      } else {
        s->pcCnt = 0;
        s->pcFlushNow = false;
      }
    }
    s->pcCv.notify_all();
  }
}

static void flushPacer(FgSwapState* s) {
  if (!s->pacer.joinable()) return;
  std::unique_lock<std::mutex> lk(s->pcMu);
  if (s->pcCnt == 0) return;
  s->pcFlushNow = true;
  s->pcCv.notify_all();
  s->pcCv.wait(lk, [&] { return s->pcCnt == 0; });
}

static void schedulePacedReal(FgSwapState* s, uint32_t imgIdx, double delayMs, VkSemaphore waitSem = VK_NULL_HANDLE) {
  {
    std::lock_guard<std::mutex> lk(s->pcMu);
    s->pcQ[0] = {imgIdx, waitSem, now_ms() + delayMs};
    s->pcCnt = 1;
    s->pcFlushNow = false;
  }
  s->pcCv.notify_one();
}

static void schedulePacedPair(FgSwapState* s, uint32_t imgIdx1, VkSemaphore waitSem1, double delayMs1,
                              uint32_t imgIdx2, VkSemaphore waitSem2, double delayMs2) {
  double now = now_ms();
  {
    std::lock_guard<std::mutex> lk(s->pcMu);
    s->pcQ[0] = {imgIdx1, waitSem1, now + delayMs1};
    s->pcQ[1] = {imgIdx2, waitSem2, now + delayMs2};
    s->pcCnt = 2;
    s->pcFlushNow = false;
  }
  s->pcCv.notify_one();
}

static int runNpuSlot(NpuConn* c, int slot, int timeoutMs, double* outMs) {
  if (!c->firstJobDone) {
    if (timeoutMs < 6000) timeoutMs = 6000;
    c->firstJobDone = true;
  }
  double t0 = now_ms();
  if (c->hasPp2) {
    int sl = slot & 1;
    int rc = fsr4npu_kick_slots(c->h, sl, sl);
    if (rc == 0) rc = fsr4npu_wait(c->h, timeoutMs);
    if (outMs) *outMs = now_ms() - t0;
    return rc;
  }
  fsr4npu_stats st{};
  int rc = fsr4npu_run(c->h, -1, timeoutMs, &st);
  if (outMs) *outMs = st.exec_ns ? (st.exec_ns / 1e6) : (now_ms() - t0);
  return rc;
}

static int runNpuSlot2(NpuConn* c, int inSlot, int outSlot, int timeoutMs, double* outMs, uint64_t kickFlags = 0) {
  if (!c->firstJobDone) {
    if (timeoutMs < 6000) timeoutMs = 6000;
    c->firstJobDone = true;
  }
  double t0 = now_ms();
  if (c->hasPp2) {
    int inSl = c->hasPp3 ? ((inSlot >= 0 ? inSlot : 0) % 3) : (inSlot & 1);
    int rc = fsr4npu_kick_slots_ex(c->h, inSl, outSlot & 1, kickFlags);
    if (rc == 0) rc = fsr4npu_wait(c->h, timeoutMs);
    if (outMs) *outMs = now_ms() - t0;
    return rc;
  }
  return runNpuSlot(c, inSlot, timeoutMs, outMs);
}

static void runMlfiPipeline(FgSwapState* s, int pair, int npuSlot, bool waitFenceFirst, bool hasGameMv, bool skipS1, bool gpuBridgeGmDone, bool useFused, bool forceCut, int outSlot = -1, uint64_t jobFrameSeq = 0) {
  int rc = 0;
  int inSl = (npuSlot >= 0 && npuSlot < 3) ? npuSlot : 0;
  int outSl = (outSlot >= 0) ? (outSlot & 1) : (inSl & 1);
  double gpuQMs = 0.0;
  double gpuDoneMs = 0.0;
  double trueCushionMs = 0.0;
  bool haveCushion = false;
  if (waitFenceFirst) {
    if (s->d->waitFences(s->d->dev, 1, &s->fencePack[inSl], VK_TRUE, 1000000000ULL) != VK_SUCCESS) rc = -2;
    else {
      gpuDoneMs = now_ms();
      if (s->packSubmitMs[inSl] > 0.0) gpuQMs = gpuDoneMs - s->packSubmitMs[inSl];
      if (jobFrameSeq > 0) {
        uint64_t nextSeq = jobFrameSeq + 1ULL;
        FgSwapState::FrameSubmitRing nextEnt{};
        {
          std::lock_guard<std::mutex> rlk(s->jitRingMu);
          nextEnt = s->submitRing[nextSeq & 3u];
        }
        if (nextEnt.seq == nextSeq) {
          double startN = (nextEnt.firstSubmitMs > 0.0 && nextEnt.firstSubmitMs <= nextEnt.packSubmitMs)
                              ? nextEnt.firstSubmitMs : nextEnt.packSubmitMs;
          if (startN > 0.0) {
            trueCushionMs = gpuDoneMs - startN;
            haveCushion = true;
          }
        } else if (s->d) {
          uint64_t nextFsNs = s->d->curFrameFirstSubmitNs.load(std::memory_order_relaxed);
          if (nextFsNs > 0ULL) {
            trueCushionMs = gpuDoneMs - ((double)nextFsNs * 1e-6);
            haveCushion = true;
          } else {
            /* Frame N has not even issued its first GPU submit yet -> GPU went idle (bubble)! */
            trueCushionMs = -2.0;
            haveCushion = true;
          }
        }
      }
    }
  }

  double s1Ms = 0.0, bridgeMs = 0.0, s3Ms = 0.0;
  bool isCut = forceCut;
  bool doSkipS1 = hasGameMv && skipS1;
  const volatile uint32_t* cutSlot = s->cutPtr ? (s->cutPtr + inSl * 64) : nullptr;

  if (rc == 0 && !isCut && useFused && s->hasFusedNpu && s->fused.h) {
    /* Single end-to-end fused NPU graph (MIT RIFE v4.25-lite / FG2 U8 / legacy FP16 -> 0.00 ms CPU bridge!) */
    s->wLastBrCopyMs = 0.0;
    s->wLastBrNeonMs = 0.0;
    if (s->fusedIsRife) {
      /* pack_rife.comp accumulated 4-metric adaptive cut stats (SDR / dark / scRGB / HDR10 PQ) -> 0ms NPU on cuts! */
      if (cutSlot && s->cutThresh > 0.0f) {
        float nPix = (float)s->fusedInW * (float)s->fusedInH;
        float meanDy    = (float)cutSlot[0] / (nPix * 255.0f);
        float meanWeber = (float)cutSlot[1] / (nPix * 255.0f);
        float meanLuma  = (float)cutSlot[2] / (nPix * 255.0f);
        float highFrac  = (float)cutSlot[3] / nPix;
        float adaptThresh = s->cutThresh * ((meanLuma < 0.18f) ? (0.55f + 2.5f * meanLuma) : 1.0f);
        if ((std::isfinite(meanDy) && meanDy > adaptThresh) ||
            (std::isfinite(meanWeber) && meanWeber > 0.50f && meanDy > 0.045f && highFrac > 0.40f) ||
            (std::isfinite(highFrac) && highFrac > 0.68f && meanDy > 0.08f)) {
          isCut = true;
        }
      }
      if (!isCut) {
        rc = runNpuSlot2(&s->fused, inSl, outSl, 1000, &s3Ms);
      }
    } else {
      rc = runNpuSlot2(&s->fused, inSl, outSl, 1000, &s3Ms);
      if (rc == 0 && s->fusedCutIdx >= 0 && s->fused.map && s->cutThresh > 0.0f) {
        static const bool kUseIoctlSync = (getenv("VELA_NPUFG_CUT_SYNC_IOCTL") && atoi(getenv("VELA_NPUFG_CUT_SYNC_IOCTL")) != 0);
        const uint8_t* cutAddr = s->fused.map + s->fused.outOff[outSl][s->fusedCutIdx];
        uint16_t rawH = 0;
        if (kUseIoctlSync) {
          dmabufSync(s->fused.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
          std::memcpy(&rawH, cutAddr, 2);
          dmabufSync(s->fused.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
        } else {
          /* Single 64-byte cache-line dc civac avoids ~300us full-MB DMA_BUF_IOCTL_SYNC for a 2-byte scalar! */
          invalidateCacheLine(cutAddr);
          std::memcpy(&rawH, cutAddr, 2);
        }
        __fp16 fh; std::memcpy(&fh, &rawH, 2);
        float meanDy = (float)fh;
        if (std::isfinite(meanDy) && meanDy > s->cutThresh) isCut = true;
      }
    }
  } else {
    if (rc == 0 && !isCut && !doSkipS1) {
      rc = runNpuSlot2(&s->s1, inSl, outSl, 1000, &s1Ms);
    }
    if (rc == 0 && !isCut) {
      double b0 = now_ms();
      float meanDy = 0.0f;
      float meanWarpErr = 0.0f;
      float meanWeber = 0.0f;
      float brokenFrac = 0.0f;
      bool have4Metrics = false;
      if (gpuBridgeGmDone) {
        /* Zero-CPU in-cbPack GPU GameMV bridge wrote s3.buf + 4-metric cutBuf! */
        float nPix = (float)s->s3W * (float)s->s3H;
        uint32_t c0 = cutSlot ? cutSlot[0] : 0u;
        uint32_t c1 = cutSlot ? cutSlot[1] : 0u;
        uint32_t c2 = cutSlot ? cutSlot[2] : 0u;
        uint32_t c3 = cutSlot ? cutSlot[3] : 0u;
        meanDy      = (float)c0 / (nPix * 255.0f);
        meanWarpErr = (float)c1 / (nPix * 255.0f);
        meanWeber   = (float)c2 / (nPix * 255.0f);
        brokenFrac  = (float)c3 / nPix;
        have4Metrics = true;
        s->wLastBrCopyMs = 0.0;
        s->wLastBrNeonMs = 0.0;
      } else if (s->gpuBridge && !hasGameMv) {
        if (!runGpuBridge(s, pair, outSl, &meanDy)) rc = -3;
      } else {
        int a = pair, b = (pair + 1) % 4;
        if (!doSkipS1) dmabufSync(s->s1.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
        dmabufSync(s->s3.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
        meanDy = buildMlfiS3Feat24(
          s, a, b,
          doSkipS1 ? nullptr : (const __fp16*)(s->s1.map + s->s1.outOff[outSl][1]),
          hasGameMv, doSkipS1,
          (__fp16*)(s->s3.map + s->s3.inOff[outSl])
        );
        dmabufSync(s->s3.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
        if (!doSkipS1) dmabufSync(s->s1.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
      }
      bridgeMs = now_ms() - b0;
      if (rc == 0) {
        bool cutHit = (s->cutThresh > 0.0f && meanDy > s->cutThresh);
        if (!cutHit && have4Metrics && s->cutThresh > 0.0f) {
          /* Weber dark-contrast cut (catches dark cave/night camera cuts) + catastrophic warp-fail cut */
          if ((meanWeber > 0.48f && meanDy > 0.05f && meanWarpErr > 0.045f) ||
              (meanWarpErr > 0.18f && brokenFrac > 0.35f)) {
            cutHit = true;
          }
        }
        if (cutHit) {
          isCut = true;
        } else {
          /* Dead-GameMV detector: if GameMVs stop explaining motion in menus/FMV cutscenes, auto-fallback to optical flow */
          if (have4Metrics && hasGameMv && (s->hasFusedNpu || s->s1.h != nullptr)) {
            bool gmDead = (meanDy > 0.025f) &&
                          ((meanWarpErr >= meanDy * 0.92f && meanWarpErr > 0.025f) || brokenFrac > 0.30f);
            if (gmDead) {
              s->deadGameMvConsec++;
              if (s->deadGameMvConsec >= 6) {
                s->deadGameMvCooldown = 90;
                s->deadGameMvConsec = 0;
                s->deadGameMvFallbacks++;
                LOGF("DEAD-GAMEMV detected (dy=%.3f warpErr=%.3f broken=%.2f) -> auto-fallback to optical flow (90f)",
                     meanDy, meanWarpErr, brokenFrac);
              }
            } else if (meanDy > 0.015f) {
              s->deadGameMvConsec = 0;
            }
          }
          int s3InSl = gpuBridgeGmDone ? inSl : outSl;
          bool cpuWroteS3 = (!gpuBridgeGmDone && !(s->gpuBridge && !hasGameMv));
          rc = runNpuSlot2(&s->s3, s3InSl, outSl, 1000, &s3Ms, cpuWroteS3 ? FSR4NPU_KICK_NOCIVAC : 0ULL);
        }
      }
    }
  }

  /* P0-2 NPU Crash / Timeout Auto-Reconnect:
   * Immediately flag reconnect on E_DISCONNECTED, E_PROTO, or E_TIMEOUT (eliminates permanent 1-frame eventfd desync!),
   * or after 3 consecutive E_EXEC / generic NPU failures. */
  if (rc == 0) {
    s->npuConsecFails = 0;
  } else if (rc == E_DISCONNECTED || rc == E_PROTO || rc == E_TIMEOUT) {
    s->npuConsecFails++;
    if (!s->npuReconnectNeeded.exchange(true, std::memory_order_acq_rel)) {
      LOGF("NPU fault rc=%d (%s) -> scheduling immediate safe teardown + auto-reconnect", rc, fsr4npu_strerror(rc));
    }
  } else if (rc != -2) {
    if (++s->npuConsecFails >= 3) {
      if (!s->npuReconnectNeeded.exchange(true, std::memory_order_acq_rel)) {
        LOGF("NPU consecutive faults (%d, last rc=%d) -> scheduling safe teardown + auto-reconnect", s->npuConsecFails, rc);
      }
    }
  }

  std::lock_guard<std::mutex> lk(s->wMu);
  s->wLastRc = rc;
  s->wLastCut = isCut;
  s->wLastHasGameMv = hasGameMv;
  s->wLastSkipS1 = doSkipS1;
  s->wLastUsedFused = (useFused && s->hasFusedNpu && s->fused.h);
  s->wLastS1Ms = s1Ms;
  s->wLastCpuMs = bridgeMs;
  s->wLastS3Ms = s3Ms;
  s->wLastGpuQueueMs = gpuQMs;
  if (gpuDoneMs > 0.0) s->wLastGpuDoneMs = gpuDoneMs;
  if (haveCushion) {
    s->wLastCushionMs = trueCushionMs;
    s->wHasCushion = true;
  }
  s->wPending = false;
  s->wDone = true;
}

static void npuWorkerLoop(FgSwapState* s) {
  pinWorkerOffPrime();
  prctl(PR_SET_TIMERSLACK, 1000ul, 0, 0, 0);
  while (true) {
    std::unique_lock<std::mutex> lk(s->wMu);
    s->wCv.wait(lk, [&] { return s->wStop || s->wPending; });
    if (s->wStop) break;
    bool needWait = s->wNeedFenceWait;
    int pair = s->wPair;
    int npuSlot = s->wNpuSlot;
    bool hasGm = s->wHasGameMv;
    bool skipS1 = s->wSkipS1;
    bool gpuBrGm = s->wGpuBridgeGmDone;
    bool useFused = s->wUseFused;
    bool forceCut = s->wForceCut;
    lk.unlock();

    runMlfiPipeline(s, pair, npuSlot, needWait, hasGm, skipS1, gpuBrGm, useFused, forceCut);
    s->wCv.notify_all();
  }
}

static void kickNpuAsync(FgSwapState* s, int pair, int npuSlot, bool waitFenceFirst, bool hasGameMv, bool skipS1, bool gpuBridgeGmDone, bool useFused, bool forceCut) {
  if (!s->asyncMode) {
    runMlfiPipeline(s, pair, npuSlot, waitFenceFirst, hasGameMv, skipS1, gpuBridgeGmDone, useFused, forceCut);
    return;
  }
  {
    std::lock_guard<std::mutex> lk(s->wMu);
    s->wDone = false;
    s->wPair = pair;
    s->wNpuSlot = npuSlot;
    s->wNeedFenceWait = waitFenceFirst;
    s->wHasGameMv = hasGameMv;
    s->wSkipS1 = skipS1;
    s->wGpuBridgeGmDone = gpuBridgeGmDone;
    s->wUseFused = useFused;
    s->wForceCut = forceCut;
    s->wPending = true;
  }
  s->wCv.notify_one();
}

static double waitNpuAsync(FgSwapState* s) {
  if (!s->asyncMode) return 0.0;
  double t0 = now_ms();
  std::unique_lock<std::mutex> lk(s->wMu);
  s->wCv.wait(lk, [&] { return s->wDone || s->wStop; });
  return now_ms() - t0;
}

/* Gamescope WSI commits upscaled 1080p swapchains (created by VELA_NPUSR above us on a 540p/720p XWayland surface)
 * cleanly, then returns VK_ERROR_OUT_OF_DATE_KHR on every present solely because swapchain extent != surface extent.
 * Never let that harmless status poison lastPresErr and skip every other frame in 1F mode — only propagate real resizes! */
static VkResult lockedPresent(DevData* d, FgSwapState* s, VkQueue q, const VkPresentInfoKHR* pi) {
  auto lockQAndPresent = [&]() -> VkResult {
    if (d->useQueueMu.load(std::memory_order_acquire) || (d->warpQ != VK_NULL_HANDLE && q == d->warpQ)) {
      std::lock_guard<std::mutex> qlk(d->queueMutexFor(q));
      return d->queuePresent(q, pi);
    }
    return d->queuePresent(q, pi);
  };
  if (s) {
    std::lock_guard<std::mutex> slk(s->swapMu);
    return lockQAndPresent();
  }
  return lockQAndPresent();
}

static bool isHarmlessUpscaledOod(DevData* d, FgSwapState* s, VkResult r) {
  if (r != VK_ERROR_OUT_OF_DATE_KHR || !s || !s->isUpscaledSwap || !s->surface || !d || !d->id || !d->id->getSurfCaps)
    return false;
  VkSurfaceCapabilitiesKHR caps{};
  if (d->id->getSurfCaps(d->pdev, s->surface, &caps) == VK_SUCCESS &&
      caps.currentExtent.width == s->initSurfW && caps.currentExtent.height == s->initSurfH) {
    return true;
  }
  return false;
}

static void presenterLoop(FgSwapState* s) {
  pinWorkerOffPrime();
  prctl(PR_SET_TIMERSLACK, 1000ul, 0, 0, 0);
  DevData* d = s->d;
  static const bool kPatchSyncIoctl = (getenv("VELA_NPUFG_PATCH_SYNC_IOCTL") && atoi(getenv("VELA_NPUFG_PATCH_SYNC_IOCTL")) != 0);
  while (true) {
    FgSwapState::PresJob job{};
    {
      std::unique_lock<std::mutex> lk(s->presMu);
      s->presCv.wait(lk, [&] { return s->presStop || s->presCnt > 0; });
      if (s->presStop && s->presCnt == 0) break;
      job = s->presQ[s->presHead];
      s->presHead = (s->presHead + 1) % FgSwapState::kPresQCap;
      s->presCnt--;
      s->presBusy = true;
    }

    VkQueue q = s->presentQ;
    VkQueue submitQ = (s->useDedicatedWarpQ && d->warpQ != VK_NULL_HANDLE) ? d->warpQ : q;
    int p = job.parity; // cbPack inSlot (0..2)
    int pair = job.pair;
    bool fracActive = (job.fracK > 0);
    int reqMult = std::clamp(job.fgMult, 2, 4);
    bool lastIsReal = true;
    int nWarp = 1;
    float tTab[4]{0.5f, 0.5f, 0.5f, 0.5f};
    uint8_t ch6Tab[4]{128u, 128u, 128u, 128u};
    if (fracActive) {
      int kTot = std::clamp(job.fracK, 1, 4);
      lastIsReal = job.fracLastIsReal;
      nWarp = lastIsReal ? (kTot - 1) : kTot;
      int maxExtra = (s->realImgs.size() >= 7) ? 3 : 1;
      int extraNeeded = lastIsReal ? nWarp : std::max(0, nWarp - 1);
      if (extraNeeded > maxExtra) {
        nWarp = lastIsReal ? maxExtra : (maxExtra + 1);
      }
      for (int k = 0; k < nWarp; k++) {
        tTab[k] = std::clamp(job.fracT[k], 0.05f, 0.95f);
        ch6Tab[k] = (uint8_t)std::clamp((int)std::lround(tTab[k] * 255.0f), 1, 254);
      }
    } else {
      nWarp = (reqMult >= 3 && s->realImgs.size() >= 7) ? (reqMult - 1) : 1;
      if (nWarp == 2) {
        tTab[0] = 1.0f / 3.0f; tTab[1] = 2.0f / 3.0f;
        ch6Tab[0] = 85u;       ch6Tab[1] = 170u;
      } else if (nWarp == 3) {
        tTab[0] = 0.25f; tTab[1] = 0.50f; tTab[2] = 0.75f;
        ch6Tab[0] = 64u; ch6Tab[1] = 128u; ch6Tab[2] = 191u;
      }
    }
    int nGen = nWarp;

    auto finishWarpSlotFence = [&](int sl) {
      if (!s->warpInFlight[sl]) return;
      VkResult wr = d->waitFences(d->dev, 1, &s->fenceWarp[sl], VK_TRUE, 1000000000ULL);
      double fDoneMs = now_ms();
      s->warpInFlight[sl] = false;
      bool updatedEma = false;
      if (wr == VK_SUCCESS && s->warpTsValid[sl] && s->qpool && d->getQueryPoolResults) {
        uint32_t qb = (uint32_t)(18 + sl * 4);
        uint64_t ts[4]{};
        if (d->getQueryPoolResults(d->dev, s->qpool, qb, 4, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
          double k = (double)d->tsPeriodNs * 1e-6;
          if (ts[3] >= ts[0]) {
            double durMs = (ts[3] - ts[0]) * k;
            std::lock_guard<std::mutex> olk(s->outMu);
            s->tWarpSh     += (ts[1] - ts[0]) * k;
            s->tWarpGenCp  += (ts[2] - ts[1]) * k;
            s->tWarpHistCp += (ts[3] - ts[2]) * k;
            s->tWarpTot    += durMs;
            s->tWarpCnt++;
            if (durMs >= 0.1 && durMs <= 20.0) {
              s->emaWarpMs = s->emaWarpMs * 0.85 + durMs * 0.15;
              updatedEma = true;
            }
          }
        }
      }
      if (!updatedEma && wr == VK_SUCCESS && s->warpSubmitMs[sl] > 0.0) {
        double cpuDur = fDoneMs - s->warpSubmitMs[sl];
        if (cpuDur >= 0.2 && cpuDur <= 12.0) {
          std::lock_guard<std::mutex> olk(s->outMu);
          s->emaWarpMs = s->emaWarpMs * 0.88 + cpuDur * 0.12;
        }
      }
      s->warpTsValid[sl] = false;
    };

    auto waitOutSlotFree = [&](int slot, bool waitBoth) {
      {
        std::unique_lock<std::mutex> olk(s->outMu);
        s->outCv.wait(olk, [&] {
          if (s->outStop) return true;
          if (waitBoth) return !s->outSlotBusy[0] && !s->outSlotBusy[1];
          return !s->outSlotBusy[slot];
        });
      }
      /* Async semGen present moved fenceWarp wait from pre-present to slot recycle (0.00ms steady-state stall!). */
      if (waitBoth) {
        finishWarpSlotFence(0);
        finishWarpSlotFence(1);
      } else {
        finishWarpSlotFence(slot);
      }
    };

    /* Step A + B (NO queueMu!): ensure outSlot o0 is free -> wait fencePack -> run Pass 0 NPU into outSlot o0 */
    int o0 = s->subOutParity;
    bool needBothFree0 = (job.useFused && s->hasFusedNpu && !s->fused.hasPp2) ||
                         (!job.useFused && !s->s3.hasPp2);
    waitOutSlotFree(o0, needBothFree0);

    runMlfiPipeline(s, pair, p, true, job.hasGameMv, job.skipS1,
                    job.gpuBridgeGmDone, job.useFused, job.forceCut, o0, job.frameSeq);

    bool canWarp = (s->wLastRc == 0) && (q != VK_NULL_HANDLE) && (nWarp > 0);
    bool isCut = s->wLastCut;
    bool hasGm = s->wLastHasGameMv;
    bool skipS1 = s->wLastSkipS1;
    bool usedFused = s->wLastUsedFused;
    double s3Pass0Ms = s->wLastS3Ms;
    double jobGpuDoneMs = s->wLastGpuDoneMs;
    if (isCut) s->sceneCuts++;
    if (hasGm) s->gameMvFrames++;

    bool isUnbiased = usedFused && (s->fusedIsU8 || s->fusedIsRife);
    bool isRife = usedFused && s->fusedIsRife;
    // FrameGen 2.4: ALWAYS single-t=0.5 RIFE NPU + SymLin/SplatAtT (opt-in legacy multi-pass via VELA_NPUFG_RIFE_MULTIPASS=1)
    static const bool kForceRifeMultiPass = (getenv("VELA_NPUFG_RIFE_MULTIPASS") && atoi(getenv("VELA_NPUFG_RIFE_MULTIPASS")) != 0);
    bool doRifeMultiPass = kForceRifeMultiPass && isRife && !isCut && (nGen >= 2) && (s->fused.map != nullptr);
    bool releasedPackSlot = false;
    auto releasePackSlot = [&]() {
      if (releasedPackSlot) return;
      releasedPackSlot = true;
      {
        std::lock_guard<std::mutex> plk(s->presMu);
        s->presSlotBusy[p] = false;
      }
      s->presCv.notify_all();
    };
    /* B4 fg_2x fix: only release pack slot early if not warping; otherwise release right AFTER k==0 genIdx acquire! */
    if (!canWarp) releasePackSlot();
    bool doUpdHud = (s->hudGuardEnabled || !s->hudMaskValid);
    bool doResetHud = !s->hudMaskValid;
    int decW = usedFused ? (int)s->fusedWtW : (int)s->s3W;
    int decH = usedFused ? (int)s->fusedWtH : (int)s->s3H;
    uint32_t hudW = (s->W + 1u) >> 1, hudH = (s->H + 1u) >> 1;

    auto recordDecode = [&](int o, VkCommandBuffer cb, float decT, float splatT, bool usePrevFl, bool transitionHud, bool isMultiT) {
      VkImage wtDst = (usedFused && s->weightsFusedImg[o]) ? s->weightsFusedImg[o] : s->weightsImg[o];
      bool doSplat = (!skipS1 && !isCut && usedFused && s->useSplatFlow && s->pSplatFlow != VK_NULL_HANDLE);
      bool skipCutSplat = (!skipS1 && isCut && usedFused && s->useSplatFlow);
      if (skipCutSplat) {
        if (transitionHud) {
          imgBar(d, cb, s->hudMaskImg[o], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                 VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
        return;
      }
      bool useFusedDecSplat = doSplat && (s->pDecS1Splat != VK_NULL_HANDLE) && (d->cmdFillBuffer != nullptr);
      if (useFusedDecSplat) {
        VkBufferMemoryBarrier preFill{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                      VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->splatWorkBuf, 0, 12ULL * 240 * 135 * 4};
        d->cmdBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                      0, 0, nullptr, 1, &preFill, 0, nullptr);
        d->cmdFillBuffer(cb, s->splatWorkBuf, 0, 12ULL * 240 * 135 * 4, 0);
      }
      VkBufferMemoryBarrier npuInval[3]{};
      uint32_t invCnt = 0;
      if (usedFused) {
        npuInval[invCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                              VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->fused.buf, s->fused.outOff[o][s->fusedFlowIdx], s->fused.bytes[s->fusedFlowIdx]};
        npuInval[invCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                              VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->fused.buf, s->fused.outOff[o][s->fusedWtIdx], s->fused.bytes[s->fusedWtIdx]};
      } else {
        if (!skipS1) {
          npuInval[invCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->s1.buf, s->s1.outOff[o][1], s->s1.bytes[1]};
        }
        npuInval[invCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                              VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->s3.buf, s->s3.outOff[o][1], s->s3.bytes[1]};
      }
      if (useFusedDecSplat) {
        npuInval[invCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
                              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                              VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->splatWorkBuf, 0, 12ULL * 240 * 135 * 4};
      }
      VkImageMemoryBarrier decPre[2]{};
      uint32_t decPreCnt = 0;
      if (!skipS1) {
        VkImage flDst = doSplat ? s->flowRawImg : s->flowImg[o];
        decPre[decPreCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, flDst, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      }
      decPre[decPreCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, wtDst, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      d->cmdBarrier(cb, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                        (useFusedDecSplat ? VK_PIPELINE_STAGE_TRANSFER_BIT : 0u),
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 0, nullptr, invCnt, npuInval, decPreCnt, decPre);

      if (!skipS1) {
        d->cmdBindPipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, useFusedDecSplat ? s->pDecS1Splat : s->pDecS1);
        VkDescriptorSet d1s = usedFused ? s->dsDecS1Fused[pair][o] : s->dsDecS1[pair][o];
        d->cmdBindDs(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->plDecS1, 0, 1, &d1s, 0, nullptr);
        int decS1W = usedFused ? (int)s->fusedS1W : 240;
        int decS1H = usedFused ? (int)s->fusedS1H : 135;
        struct { int outW, outH, isHdrFloat, s1W, s1H, usePrevFlow; float t; } pcDec1{
          (int)s->W, (int)s->H, s->isHdrFloat, decS1W, decS1H, (usePrevFl && !isCut) ? 1 : 0, decT
        };
        d->cmdPushConst(cb, s->plDecS1, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcDec1), &pcDec1);
        d->cmdDispatch(cb, (480 + 15) / 16, (270 + 15) / 16, 1);
      }

      if (isRife && s->pDecRife) {
        d->cmdBindPipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pDecRife);
        d->cmdBindDs(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->plDecRife, 0, 1, &s->dsDecS3Fused[o], 0, nullptr);
        float maskK = (s->fusedIsRife415 && !isMultiT) ? 1.733f : 1.0f;
        struct { int s3W, s3H, isU8; float maskK; } pcDec{decW, decH, 1, maskK};
        d->cmdPushConst(cb, s->plDecRife, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcDec), &pcDec);
        d->cmdDispatch(cb, (((uint32_t)decW >> 2) + 15u) / 16u, ((uint32_t)decH + 7u) / 8u, 1);
      } else {
        d->cmdBindPipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pDecS3);
        VkDescriptorSet d3s = usedFused ? s->dsDecS3Fused[o] : s->dsDecS3[o];
        d->cmdBindDs(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->plDecS3, 0, 1, &d3s, 0, nullptr);
        int decIsU8 = (usedFused && s->fusedIsU8) ? 1 : 0;
        struct { int s3W, s3H, isU8; } pcDec{decW, decH, decIsU8};
        d->cmdPushConst(cb, s->plDecS3, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcDec), &pcDec);
        uint32_t decCols = decIsU8 ? ((uint32_t)decW >> 2) : ((uint32_t)decW >> 1);
        d->cmdDispatch(cb, (decCols + 15u) / 16u, ((uint32_t)decH + 7u) / 8u, 1);
      }

      if (doSplat) {
        /* FrameGen 2.4: Fused decode_mlfi_s1 (t=0.5) + splat_flow Mode 1 + SplatAtT (splatT) + RIFE OOB-only occ! */
        struct { int mode, flags, outW, outH; float t; } pcSp{0, isRife ? 1 : 0, (int)s->W, (int)s->H, splatT};
        VkMemoryBarrier spBar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                              VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        uint32_t spGx2 = (240u + 15u) / 16u, spGy2 = (135u + 15u) / 16u;
        uint32_t spGx4 = (480u + 15u) / 16u, spGy4 = (270u + 15u) / 16u;
        VkImageMemoryBarrier spPre[3] = {
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->flowRawImg, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->flowImg[o], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->splatOccImg[o], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        };
        if (useFusedDecSplat) {
          VkBufferMemoryBarrier workBar{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                                        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->splatWorkBuf, 0, VK_WHOLE_SIZE};
          d->cmdBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        0, 0, nullptr, 1, &workBar, 3, spPre);
          d->cmdBindPipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pSplatFlow);
          d->cmdBindDs(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->plSplatFlow, 0, 1, &s->dsSplatFlow[pair][o], 0, nullptr);
        } else {
          bool usedFill = false;
          if (d->cmdFillBuffer) {
            VkBufferMemoryBarrier preFill{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                          VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->splatWorkBuf, 0, 12ULL * 240 * 135 * 4};
            d->cmdBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0, 0, nullptr, 1, &preFill, 0, nullptr);
            d->cmdFillBuffer(cb, s->splatWorkBuf, 0, 12ULL * 240 * 135 * 4, 0);
            usedFill = true;
          }
          VkBufferMemoryBarrier fillBar{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->splatWorkBuf, 0, 12ULL * 240 * 135 * 4};
          d->cmdBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, usedFill ? 1u : 0u, usedFill ? &fillBar : nullptr, 3, spPre);

          d->cmdBindPipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pSplatFlow);
          d->cmdBindDs(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->plSplatFlow, 0, 1, &s->dsSplatFlow[pair][o], 0, nullptr);
          if (!usedFill) {
            pcSp.mode = 0;
            d->cmdPushConst(cb, s->plSplatFlow, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcSp), &pcSp);
            d->cmdDispatch(cb, spGx2, spGy2, 1);
            d->cmdBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &spBar, 0, nullptr, 0, nullptr);
          }
          pcSp.mode = 1;
          d->cmdPushConst(cb, s->plSplatFlow, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcSp), &pcSp);
          d->cmdDispatch(cb, spGx2, spGy2, 1);
          d->cmdBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &spBar, 0, nullptr, 0, nullptr);
        }
        pcSp.mode = 2;
        d->cmdPushConst(cb, s->plSplatFlow, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcSp), &pcSp);
        d->cmdDispatch(cb, spGx2, spGy2, 1);
        d->cmdBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &spBar, 0, nullptr, 0, nullptr);
        pcSp.mode = 3;
        d->cmdPushConst(cb, s->plSplatFlow, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcSp), &pcSp);
        d->cmdDispatch(cb, spGx4, spGy4, 1);
      }

      VkImageMemoryBarrier decPost[4]{};
      uint32_t decPostCnt = 0;
      if (!skipS1) {
        decPost[decPostCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                 VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->flowImg[o], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      }
      if (doSplat) {
        decPost[decPostCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                 VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->splatOccImg[o], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      }
      decPost[decPostCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, wtDst, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      if (transitionHud) {
        decPost[decPostCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->hudMaskImg[o], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      }
      d->cmdBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 0, nullptr, 0, nullptr, decPostCnt, decPost);
    };

    /* FrameGen 2.4 SplatAtT: re-run splat_flow Mode 2 (reusing packed f01/f10) + Mode 3 at target tFrac for 3x/4x & Target FPS! */
    auto recordSplatAtT = [&](int o, VkCommandBuffer cb, float tFrac) {
      struct { int mode, flags, outW, outH; float t; } pcSp{4, (isRife ? 1 : 0) | 2, (int)s->W, (int)s->H, tFrac};
      VkMemoryBarrier spBar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
      uint32_t spGx2 = (240u + 15u) / 16u, spGy2 = (135u + 15u) / 16u;
      uint32_t spGx4 = (480u + 15u) / 16u, spGy4 = (270u + 15u) / 16u;
      VkImageMemoryBarrier flPre{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->flowImg[o], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      if (d->cmdFillBuffer) {
        VkBufferMemoryBarrier preFill{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                      VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->splatWorkBuf, 8ULL * 240 * 135 * 4, 4ULL * 240 * 135 * 4};
        d->cmdBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &preFill, 0, nullptr);
        d->cmdFillBuffer(cb, s->splatWorkBuf, 8ULL * 240 * 135 * 4, 4ULL * 240 * 135 * 4, 0);
        VkBufferMemoryBarrier postFill{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->splatWorkBuf, 8ULL * 240 * 135 * 4, 4ULL * 240 * 135 * 4};
        d->cmdBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      0, 0, nullptr, 1, &postFill, 1, &flPre);
        d->cmdBindPipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pSplatFlow);
        d->cmdBindDs(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->plSplatFlow, 0, 1, &s->dsSplatFlow[pair][o], 0, nullptr);
      } else {
        d->cmdBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &flPre);
        d->cmdBindPipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pSplatFlow);
        d->cmdBindDs(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->plSplatFlow, 0, 1, &s->dsSplatFlow[pair][o], 0, nullptr);
        pcSp.mode = 4;
        d->cmdPushConst(cb, s->plSplatFlow, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcSp), &pcSp);
        d->cmdDispatch(cb, spGx2, spGy2, 1);
        d->cmdBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &spBar, 0, nullptr, 0, nullptr);
      }
      pcSp.mode = 2;
      d->cmdPushConst(cb, s->plSplatFlow, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcSp), &pcSp);
      d->cmdDispatch(cb, spGx2, spGy2, 1);
      d->cmdBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &spBar, 0, nullptr, 0, nullptr);
      pcSp.mode = 3;
      d->cmdPushConst(cb, s->plSplatFlow, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcSp), &pcSp);
      d->cmdDispatch(cb, spGx4, spGy4, 1);
      VkImageMemoryBarrier flPost{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                  VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                  VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->flowImg[o], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      d->cmdBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &flPost);
    };

    auto recordPresWarpTarget = [&](int o, VkCommandBuffer cb, uint32_t qb, bool doProfWarp,
                                    uint32_t dstIdx, float tFrac, bool markProf, bool updHud, bool flowNativeT, bool weightsNativeT,
                                    bool forceCutCopy = false, bool passResetHud = false, bool useGmSlot = false) {
      bool doDir = s->canDirectWarp && dstIdx < s->realViews.size();
      bool effCut = isCut || forceCutCopy;
      bool useSplatOcc = (!isRife && !hasGm && !effCut && !skipS1 && usedFused && s->useSplatFlow && s->pSplatFlow != VK_NULL_HANDLE);
      int effMvW = hasGm ? (int)s->mvW : 480;
      int effMvH = hasGm ? (int)s->mvH : 270;
      struct { int outW, outH, swapRB, flags; float t; int mvW, mvH; } pcW{
        (int)s->W, (int)s->H, doDir ? s->swapRB : s->swapRBGen,
        (effCut ? 1 : 0) | (s->isHdrFloat ? 2 : 0) | (hasGm ? 4 : 0) | (s->hudGuardEnabled ? 8 : 0) |
        (updHud ? 16 : 0) | (passResetHud ? 32 : 0) | (isUnbiased ? 64 : 0) | (isRife ? 128 : 0) |
        (weightsNativeT ? 256 : 0) | (useSplatOcc ? 512 : 0) | ((s->isPq && !s->isHdrFloat) ? 1024 : 0),
        tFrac, effMvW, effMvH
      };
      bool is3xSpec = (!flowNativeT) && (fabsf(tFrac - 0.5f) > 0.01f);
      VkPipeline warpPipe = getWarpPipeline(d, s, isRife, hasGm, isUnbiased, s->hudGuardEnabled, is3xSpec);
      if (doDir) {
        imgBar(d, cb, s->realImgs[dstIdx], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
               0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        d->cmdBindPipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, warpPipe);
        VkDescriptorSet wDs = hasGm ? (useGmSlot ? s->dsWarpGmSubDir[pair][o][dstIdx] : s->dsWarpGmDir[pair][o][dstIdx])
                                    : s->dsWarpDir[pair][o][dstIdx];
        d->cmdBindDs(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->plWarp, 0, 1, &wDs, 0, nullptr);
        d->cmdPushConst(cb, s->plWarp, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcW), &pcW);
        d->cmdDispatch(cb, (s->W + 15) / 16, (s->H + 7) / 8, 1);
        if (markProf && doProfWarp) d->cmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->qpool, qb + 1);
        imgBar(d, cb, s->realImgs[dstIdx], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
               VK_ACCESS_SHADER_WRITE_BIT, 0, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        if (markProf && doProfWarp) d->cmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->qpool, qb + 2);
      } else {
        imgBar(d, cb, s->genImg[o], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
               0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        d->cmdBindPipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, warpPipe);
        VkDescriptorSet wDs = hasGm ? (useGmSlot ? s->dsWarpGmSub[pair][o] : s->dsWarpGm[pair][o])
                                    : s->dsWarp[pair][o];
        d->cmdBindDs(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->plWarp, 0, 1, &wDs, 0, nullptr);
        d->cmdPushConst(cb, s->plWarp, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcW), &pcW);
        d->cmdDispatch(cb, (s->W + 15) / 16, (s->H + 7) / 8, 1);
        if (markProf && doProfWarp) d->cmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->qpool, qb + 1);
        VkImageMemoryBarrier cpPre[2] = {
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->genImg[o], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->realImgs[dstIdx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        };
        d->cmdBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                      0, 0, nullptr, 0, nullptr, 2, cpPre);
        copyOrBlit(d, s, cb, s->genImg[o], s->realImgs[dstIdx], s->canCopyGen);
        imgBar(d, cb, s->realImgs[dstIdx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
               VK_ACCESS_TRANSFER_WRITE_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        if (markProf && doProfWarp) d->cmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->qpool, qb + 2);
      }
    };

    /* Unified zero-stall streaming 2x / 3x / 4x MFG + Fractional Target FPS loop! */
    bool doGmPingPong = hasGm && (nGen >= 2) && (s->s3.buf != VK_NULL_HANDLE) && (s->dsDecS3Cross[0] != VK_NULL_HANDLE);
    bool doGmSub = doGmPingPong && !isCut && !fracActive && (job.gmSubMult == (nGen + 1)) && s->useMv64 &&
                   (d->cmdCopyImage != nullptr) && (s->gameMvSlotImg[0] != VK_NULL_HANDLE);
    bool doPingPong = doRifeMultiPass || doGmPingPong;
    bool doSplatFrame = (!skipS1 && !isCut && usedFused && s->useSplatFlow && s->pSplatFlow != VK_NULL_HANDLE);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    int genSent = 0;
    bool realConsumedInPlace = false;
    int pidTargetK = (nGen >= 2 && s->baseFpsCap == 0) ? (nGen - 1) : 0;
    bool pidAttached = false;
    int effOutMult = fracActive ? std::clamp(job.fracK, 1, 4) : (nGen + 1);
    int lastWarpO = o0;
    for (int k = 0; k < nGen && canWarp; k++) {
      int o = (k == 0) ? o0 : (doPingPong ? s->subOutParity : o0);
      double s3PassMs = (k == 0) ? s3Pass0Ms : 0.0;
      bool isInPlaceReal = (!lastIsReal) && (k == nGen - 1);

      if (k > 0) {
        if (doRifeMultiPass) {
          /* Overlapped with GPU Pass k-1 warp on slot o^1: patch ch6 (t) via 4x-unrolled loop + ARM64 dc civac (~0.04ms) */
          const size_t rifeInBytes = (size_t)s->fusedInW * (size_t)s->fusedInH * 7u;
          uint8_t* inPtr = s->fused.map + s->fused.inOff[p];
          uint8_t ch6Val = ch6Tab[k];
          if (kPatchSyncIoctl) {
            dmabufSync(s->fused.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
          } else if (k == 1) {
            cleanInvalRangeToPoC(inPtr, rifeInBytes);
          }
          size_t off = 6;
          for (; off + 21 < rifeInBytes; off += 28) {
            inPtr[off]      = ch6Val;
            inPtr[off + 7]  = ch6Val;
            inPtr[off + 14] = ch6Val;
            inPtr[off + 21] = ch6Val;
          }
          for (; off < rifeInBytes; off += 7) inPtr[off] = ch6Val;
          if (kPatchSyncIoctl) {
            dmabufSync(s->fused.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
          } else {
            cleanInvalRangeToPoC(inPtr, rifeInBytes);
          }

          /* Ensure target outSlot o is free (from 2 passes ago -> already signaled, 0.00ms stall!) */
          waitOutSlotFree(o, !s->fused.hasPp2);
          int rcPass = runNpuSlot2(&s->fused, p, o, 1000, &s3PassMs, FSR4NPU_KICK_NOCIVAC);
          if (rcPass != 0) {
            if (rcPass == E_DISCONNECTED || rcPass == E_PROTO || rcPass == E_TIMEOUT) {
              s->npuReconnectNeeded.store(true, std::memory_order_release);
            }
            break;
          }
          s->wLastS3Ms += s3PassMs;
        } else if (doGmPingPong) {
          /* Zero-stall GameMV 3x/4x ping-pong: slot o1 is already idle from 2 passes ago! */
          waitOutSlotFree(o, false);
        } else {
          /* Non-RIFE / single-t RIFE 3x/4x/TargetFPS reuses flowImg[o0] & weightsImg[o0]: wait for slot(s) before re-recording */
          waitOutSlotFree(o, (k == 1));
        }
      }

      /* JIT-acquire swapchain image for sub-frame k (skipped for zero-extra-image in-place realIdx overwrite!) */
      double a0 = now_ms();
      uint32_t dstImgIdx = job.realIdx;
      VkResult ar = VK_SUCCESS;
      if (!isInPlaceReal) {
        dstImgIdx = UINT32_MAX;
        ar = VK_TIMEOUT;
        struct PresWantGenGuard {
          FgSwapState* st;
          explicit PresWantGenGuard(FgSwapState* x) : st(x) { st->presWantGen.store(true, std::memory_order_release); }
          ~PresWantGenGuard() {
            st->presWantGen.store(false, std::memory_order_release);
            st->outCv.notify_all();
          }
        } wantGuard(s);
        int curSubCnt = 0;
        {
          std::lock_guard<std::mutex> olk(s->outMu);
          curSubCnt = s->subOutCnt;
        }
        uint64_t rNs = (s->refreshDurationNs >= 4000000ULL && s->refreshDurationNs <= 25000000ULL) ? s->refreshDurationNs : 8333333ULL;
        uint64_t baseT = std::clamp<uint64_t>((uint64_t)(job.emaFrameMs * 0.65e6), 16000000ULL, 35000000ULL);
        uint64_t totalTimeoutNs = (curSubCnt <= nGen + 1) ? std::max<uint64_t>(baseT, 2ULL * rNs + 2000000ULL)
                                                          : std::max<uint64_t>(8000000ULL, rNs + 2000000ULL);
        uint64_t tAcqStart = now_ns();
        uint64_t remNs = totalTimeoutNs;
        while (true) {
          uint64_t seenSeq = 0;
          {
            std::lock_guard<std::mutex> olk(s->outMu);
            seenSeq = s->presentSeq;
          }
          {
            std::lock_guard<std::mutex> slk(s->swapMu);
            ar = d->acquireNextImage(d->dev, s->sc, 0ULL, s->semAcq[o], VK_NULL_HANDLE, &dstImgIdx);
          }
          if (ar != VK_TIMEOUT && ar != VK_NOT_READY) break;
          if (s->outStop || s->presStop || s->swapchainInvalid.load(std::memory_order_acquire)) break;
          uint64_t elapsed = now_ns() - tAcqStart;
          if (elapsed >= totalTimeoutNs) break;
          remNs = totalTimeoutNs - elapsed;
          uint64_t waitUs = std::min<uint64_t>(remNs, 500000ULL) / 1000ULL;
          if (waitUs < 50ULL) waitUs = 50ULL;
          std::unique_lock<std::mutex> olk(s->outMu);
          s->outCv.wait_for(olk, std::chrono::microseconds(waitUs), [&] {
            return s->presentSeq != seenSeq || s->outStop || s->presStop || s->swapchainInvalid.load(std::memory_order_acquire);
          });
        }
      }
      double acqMs = isInPlaceReal ? 0.0 : (now_ms() - a0);
      /* Wait until all sub-frames finish referencing histImg/lumaPyrImg before releasing pack slot (prevents 3x/4x hist clobber race). */
      if (!isInPlaceReal) {
        if ((ar == VK_ERROR_OUT_OF_DATE_KHR && !isHarmlessUpscaledOod(d, s, ar)) ||
            ar == VK_ERROR_SURFACE_LOST_KHR || ar == VK_ERROR_DEVICE_LOST) {
          s->swapchainInvalid.store(true, std::memory_order_release);
          s->lastPresErr.store((int)ar, std::memory_order_release);
          s->outCv.notify_all();
          break;
        } else if (ar != VK_SUCCESS && ar != VK_SUBOPTIMAL_KHR) {
          break; // Graceful fallback (e.g. 4x -> 3x, 3x -> 2x, or 2x -> real only)
        }
      }

      VkCommandBuffer cb = s->cbPresWarp[o];
      bool doProfWarp = (k == 0) && s->profEnabled && s->qpool && d->cmdResetQueryPool && d->cmdWriteTimestamp;
      uint32_t qb = (uint32_t)(18 + o * 4);
      bool doDecode = (k == 0) || doRifeMultiPass;
      bool doSplatNextT = (!doDecode) && isRife && doSplatFrame && !doRifeMultiPass;

      d->resetFences(d->dev, 1, &s->fenceWarp[o]);
      d->resetCb(cb, 0);
      d->beginCb(cb, &bi);
      if (doProfWarp) {
        d->cmdResetQueryPool(cb, s->qpool, qb, 4);
        d->cmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, s->qpool, qb + 0);
      }
      bool isMultiT = (nGen > 1 || fabsf(tTab[0] - 0.5f) > 0.01f);
      if (doDecode) {
        float decT = (isRife && doRifeMultiPass) ? tTab[k] : 0.5f;
        float splatT = (isRife && (doRifeMultiPass || doSplatFrame)) ? tTab[k] : 0.5f;
        recordDecode(o, cb, decT, splatT, (k == 0) ? s->flowValid : false, (k == 0), isMultiT);
      } else if (doSplatNextT) {
        recordSplatAtT(o, cb, tTab[k]);
      } else if (k == 1 && doGmPingPong) {
        /* Decode GameMV S3 weights from read-only s3.outOff[o0][1] directly into weightsImg[o1] (~12us, zero o0 layout conflict!) */
        imgBar(d, cb, s->weightsImg[o], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
               VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        d->cmdBindPipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pDecS3);
        d->cmdBindDs(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->plDecS3, 0, 1, &s->dsDecS3Cross[o], 0, nullptr);
        struct { int s3W, s3H, isU8; } pcDec{(int)s->s3W, (int)s->s3H, 0};
        d->cmdPushConst(cb, s->plDecS3, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcDec), &pcDec);
        d->cmdDispatch(cb, (((uint32_t)s->s3W >> 1) + 15u) / 16u, ((uint32_t)s->s3H + 7u) / 8u, 1);
        imgBar(d, cb, s->weightsImg[o], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
      }
      if (k >= 1) {
        if (!doPingPong && k == 1 && d->cmdCopyImage && s->hudGuardEnabled) {
          /* Non-ping-pong 3x/4x: copy fresh k=0 hudMaskImg[o] -> hudMaskImg[o^1] so k>=1 reads Frame N HUD mask,
           * and leave hudMaskImg[o] in GENERAL for binding 7 STORAGE_IMAGE compliance! */
          VkImageMemoryBarrier hPre[2] = {
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->hudMaskImg[o], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->hudMaskImg[o ^ 1], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
          };
          d->cmdBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, hPre);
          VkImageCopy hReg{};
          hReg.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
          hReg.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
          hReg.extent = {hudW, hudH, 1};
          d->cmdCopyImage(cb, s->hudMaskImg[o], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          s->hudMaskImg[o ^ 1], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &hReg);
          VkImageMemoryBarrier hPost[2] = {
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->hudMaskImg[o], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->hudMaskImg[o ^ 1], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
          };
          d->cmdBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 2, hPost);
        } else {
          /* Vulkan spec compliance (VUID-vkCmdDispatch-None-08114): hudMaskImg[o] is bound as STORAGE_IMAGE in GENERAL */
          imgBar(d, cb, s->hudMaskImg[o], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                 VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
      }
      bool useGmSlot = false;
      int gmSubIdx = -1;
      if (doGmSub) {
        if (nGen == 2) { gmSubIdx = k; useGmSlot = true; }
        else if (nGen == 3 && k == 0) { gmSubIdx = 0; useGmSlot = true; }
        else if (nGen == 3 && k == 2) { gmSubIdx = 1; useGmSlot = true; }
      }
      if (useGmSlot && gmSubIdx >= 0) {
        VkImageMemoryBarrier gmSlPre[2] = {
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->gameMvSlotImg[o], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->gameValSlotImg[o], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        };
        d->cmdBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                      0, 0, nullptr, 0, nullptr, 2, gmSlPre);
        VkImageCopy gmReg{};
        gmReg.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        gmReg.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        gmReg.extent = {s->mvW, s->mvH, 1};
        d->cmdCopyImage(cb, s->gameMvSubImg[pair][gmSubIdx], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        s->gameMvSlotImg[o], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &gmReg);
        d->cmdCopyImage(cb, s->gameValSubImg[pair][gmSubIdx], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        s->gameValSlotImg[o], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &gmReg);
        VkImageMemoryBarrier gmSlPost[2] = {
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->gameMvSlotImg[o], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->gameValSlotImg[o], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        };
        d->cmdBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      0, 0, nullptr, 0, nullptr, 2, gmSlPost);
      }
      bool flowNativeT = (isRife && ((nGen == 1 && fabsf(tTab[k] - 0.5f) <= 0.01f) || doRifeMultiPass || doSplatFrame)) || doGmSub;
      bool weightsNativeT = (isRife && ((nGen == 1 && fabsf(tTab[k] - 0.5f) <= 0.01f) || doRifeMultiPass));
      bool passResetHud = (k == 0) ? doResetHud : false;
      recordPresWarpTarget(o, cb, qb, doProfWarp, dstImgIdx, tTab[k], (k == 0), (k == 0) ? doUpdHud : false, flowNativeT, weightsNativeT, false, passResetHud, useGmSlot);
      if (doPingPong && k == 1 && d->cmdCopyImage && s->hudGuardEnabled) {
        /* 3x & 4x MFG HUD parity sync: copy fresh k=0 hudMaskImg[o^1] -> hudMaskImg[o] (~15us) so both
         * 4x k=2 (o=o0) and Frame N+1 k=0 always read Frame N's fresh HUD mask! */
        VkImageMemoryBarrier hPre[2] = {
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->hudMaskImg[o ^ 1], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->hudMaskImg[o], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        };
        d->cmdBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, hPre);
        VkImageCopy hReg{};
        hReg.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        hReg.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        hReg.extent = {hudW, hudH, 1};
        d->cmdCopyImage(cb, s->hudMaskImg[o ^ 1], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        s->hudMaskImg[o], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &hReg);
        VkImageMemoryBarrier hPost[2] = {
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->hudMaskImg[o ^ 1], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->hudMaskImg[o], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        };
        d->cmdBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 2, hPost);
      } else {
        imgBar(d, cb, s->hudMaskImg[o], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
      }
      if (doProfWarp) d->cmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->qpool, qb + 3);
      d->endCb(cb);

      VkPipelineStageFlags wStg = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
      VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr,
                      isInPlaceReal ? 0u : 1u, isInPlaceReal ? nullptr : &s->semAcq[o], isInPlaceReal ? nullptr : &wStg,
                      1, &cb, 1, &s->semGen[o]};
      VkResult sr;
      {
        std::lock_guard<std::mutex> qlk(d->queueMutexFor(submitQ));
        sr = d->queueSubmit(submitQ, 1, &si, s->fenceWarp[o]);
      }
      if (sr != VK_SUCCESS) break;
      s->warpSubmitMs[o] = now_ms();
      s->warpInFlight[o] = true;
      s->warpTsValid[o] = doProfWarp;

      if (k == 0 || doPingPong) s->subOutParity = o ^ 1;
      if (k == 0 && doUpdHud) s->hudMaskValid = true;
      if (doDecode) s->flowValid = (!skipS1 && !isCut);

      /* Stream sub-frame k to outThread immediately (0ms wait for Pass k+1; semGen[o] passed to vkQueuePresentKHR!) */
      FgSwapState::SubOutJob sj{};
      sj.outSlot = o;
      sj.subIdx = k;
      sj.fgMult = effOutMult;
      sj.isReal = isInPlaceReal;
      sj.hasWarp = true;
      sj.doProfWarp = doProfWarp;
      sj.imgIdx = dstImgIdx;
      sj.waitSem = s->semGen[o];
      sj.frameEntryMs = job.frameEntryMs;
      sj.kickMs = job.kickMs;
      sj.gpuDoneMs = jobGpuDoneMs;
      sj.basePeriodMs = job.emaFrameMs;
      sj.targetDtNs = job.fracDtNs;
      sj.acqMs = acqMs;
      sj.s1Ms = (k == 0) ? s->wLastS1Ms : 0.0;
      sj.brMs = (k == 0) ? s->wLastCpuMs : 0.0;
      sj.s3Ms = s3PassMs;
      sj.brCopyMs = (k == 0) ? s->wLastBrCopyMs : 0.0;
      sj.brNeonMs = (k == 0) ? s->wLastBrNeonMs : 0.0;
      if (k == pidTargetK || (isInPlaceReal && !pidAttached)) {
        /* 2x mode (or baseFpsCap > 0): Gen0 for minimal input lag; 3x/4x uncapped MFG: Gen_{nGen-1} to stop early-wakeup bursts! */
        sj.hasPid = job.hasPid;
        sj.pidVal = job.pidVal;
        sj.hasPid2 = job.hasPid2;
        sj.pid2Val = job.pid2Val;
        pidAttached = true;
      }
      if (isInPlaceReal) {
        sj.hasPresentFence = job.hasPresentFence;
        sj.presentFence = job.presentFence;
        realConsumedInPlace = true;
      }

      {
        std::unique_lock<std::mutex> olk(s->outMu);
        s->outCv.wait(olk, [&] { return s->subOutCnt < FgSwapState::kSubOutCap || s->outStop; });
        if (!s->outStop) {
          int tailIdx = (s->subOutHead + s->subOutCnt) % FgSwapState::kSubOutCap;
          s->subOutQ[tailIdx] = sj;
          s->subOutCnt++;
          s->outSlotBusy[o] = true;
        }
      }
      s->outCv.notify_all();
      lastWarpO = o;
      genSent++;
    }
    if (genSent > 0 && s->useDedicatedWarpQ && d->warpQ != VK_NULL_HANDLE && d->warpQ != q) {
      d->waitFences(d->dev, 1, &s->fenceWarp[lastWarpO], VK_TRUE, 200000000ULL);
    }
    releasePackSlot();

    if (genSent == 0) {
      s->hudMaskValid = false;
      s->flowValid = false;
    }

    /* Stream untouched Real(N) to outThread unless already overwritten in-place by fractional Target FPS! */
    if (!realConsumedInPlace) {
      FgSwapState::SubOutJob rj{};
      rj.outSlot = 0;
      rj.subIdx = genSent;
      rj.fgMult = fracActive ? effOutMult : (genSent + 1);
      rj.isReal = true;
      rj.hasWarp = false;
      rj.imgIdx = job.realIdx;
      rj.frameEntryMs = job.frameEntryMs;
      rj.kickMs = job.kickMs;
      rj.gpuDoneMs = jobGpuDoneMs;
      rj.basePeriodMs = job.emaFrameMs;
      rj.targetDtNs = job.fracDtNs;
      if (!pidAttached) {
        rj.hasPid = job.hasPid;
        rj.pidVal = job.pidVal;
        rj.hasPid2 = job.hasPid2;
        rj.pid2Val = job.pid2Val;
      }
      rj.hasPresentFence = job.hasPresentFence;
      rj.presentFence = job.presentFence;

      {
        std::unique_lock<std::mutex> olk(s->outMu);
        s->outCv.wait(olk, [&] { return s->subOutCnt < FgSwapState::kSubOutCap || s->outStop; });
        if (!s->outStop) {
          int tailIdx = (s->subOutHead + s->subOutCnt) % FgSwapState::kSubOutCap;
          s->subOutQ[tailIdx] = rj;
          s->subOutCnt++;
        }
      }
      s->outCv.notify_all();
    }

    {
      std::lock_guard<std::mutex> lk(s->presMu);
      s->presBusy = false;
    }
    s->presCv.notify_all();
  }
}

/* Per VK_EXT_present_timing spec:
 *   refreshInterval == 0                  -> unknown refresh dynamics (NOT VRR)
 *   refreshInterval == refreshDuration    -> fixed refresh rate (FRR, NOT VRR!)
 *   refreshInterval == UINT64_MAX         -> continuous VRR
 *   0 < refreshInterval < refreshDuration -> discrete-step VRR */
static inline bool isPresentTimingVrr(uint64_t refreshDuration, uint64_t refreshInterval) {
  if (refreshInterval == 0ULL) return false;
  if (refreshInterval == UINT64_MAX) return true;
  return (refreshDuration > 0ULL && refreshInterval < refreshDuration);
}

static void probePresentTimingDomains(DevData* d, FgSwapState* s) {
  if (!d || !s || !s->useHwPresentTime || !d->getSwapchainTimeDomainPropertiesEXT || s->sc == VK_NULL_HANDLE) return;
  VelaSwapchainTimeDomainPropsEXT tdProps{kStSwapchainTimeDomainPropsExt, nullptr, 0, nullptr, nullptr};
  uint64_t tdCtr = 0;
  if (d->getSwapchainTimeDomainPropertiesEXT(d->dev, s->sc, &tdProps, &tdCtr) != VK_SUCCESS || tdProps.timeDomainCount == 0) return;
  uint32_t cnt = std::min<uint32_t>(tdProps.timeDomainCount, 16u);
  uint32_t doms[16]{};
  uint64_t domIds[16]{};
  tdProps.timeDomainCount = cnt;
  tdProps.pTimeDomains = doms;
  tdProps.pTimeDomainIds = domIds;
  if (d->getSwapchainTimeDomainPropertiesEXT(d->dev, s->sc, &tdProps, &tdCtr) != VK_SUCCESS) return;
  bool foundMono = false, foundLocal = false;
  for (uint32_t ti = 0; ti < tdProps.timeDomainCount; ti++) {
    if (doms[ti] == kVelaTimeDomainClockMonotonicKhr) {
      s->ptTimeDomainId = domIds[ti];
      s->ptDomainIsMonotonic = true;
      foundMono = true;
      break;
    }
    if (!foundLocal && (doms[ti] == kVelaTimeDomainPresentStageLocalExt || doms[ti] == kVelaTimeDomainSwapchainLocalExt)) {
      s->ptTimeDomainId = domIds[ti];
      foundLocal = true;
    }
  }
  if (!foundMono && !foundLocal && tdProps.timeDomainCount > 0) {
    s->ptTimeDomainId = domIds[0];
  }
}

static bool isSrStackedActive() {
  if (getenv("VELA_FG_HIGH_HTP") && atoi(getenv("VELA_FG_HIGH_HTP")) != 0) return false;
  if (getenv("VELA_FSR4_ENABLE") && atoi(getenv("VELA_FSR4_ENABLE")) != 0) return true;
  const char* lf = getenv("VELA_NPUSR_LIVE_FILE");
  if (!lf || !lf[0]) return false;
  FILE* f = fopen(lf, "r");
  if (!f) return true;
  char buf[256];
  bool active = true;
  while (fgets(buf, sizeof(buf), f)) {
    if (!strncmp(buf, "sr=", 3)) {
      active = (strncmp(buf + 3, "off", 3) != 0);
      break;
    }
  }
  fclose(f);
  return active;
}

static void outPresenterLoop(FgSwapState* s) {
  pinWorkerOffPrime();
  prctl(PR_SET_TIMERSLACK, 1000ul, 0, 0, 0);
  DevData* d = s->d;
  while (true) {
    FgSwapState::SubOutJob job{};
    {
      std::unique_lock<std::mutex> lk(s->outMu);
      s->outCv.wait(lk, [&] { return s->outStop || s->subOutCnt > 0; });
      if (s->outStop && s->subOutCnt == 0) break;
      job = s->subOutQ[s->subOutHead];
      s->subOutHead = (s->subOutHead + 1) % FgSwapState::kSubOutCap;
      s->subOutCnt--;
      s->outBusy = true;
    }

    VkQueue q = s->presentQ;
    VkQueue presQ = (s->useDedicatedWarpQ && s->warpQCanPresent && d->warpQ != VK_NULL_HANDLE && d->warpQ != q) ? d->warpQ : q;
    bool ready = !s->outStop;

    double p0 = now_ms();
    if (ready && job.imgIdx != UINT32_MAX && presQ != VK_NULL_HANDLE) {
      /* Gamescope 3.17+: re-poll display cycle on presents 1, 4, 12 + every 60 in case compositor commits real refresh after frame 0 */
      if (s->outPresCount == 1u || s->outPresCount == 4u || s->outPresCount == 12u || (s->outPresCount % 60u) == 0u) {
        if ((s->presentTimingActive || (d->hasPresentTiming && s->swapHasPresentTiming)) && d->getSwapchainTimingPropertiesEXT) {
          VelaSwapchainTimingPropsEXT tp{kStSwapchainTimingPropsExt, nullptr, 0, 0};
          uint64_t tpCtr = 0;
          std::lock_guard<std::mutex> slk(s->swapMu);
          if (d->getSwapchainTimingPropertiesEXT(d->dev, s->sc, &tp, &tpCtr) == VK_SUCCESS &&
              tp.refreshDuration >= 2000000ULL && tp.refreshDuration <= 50000000ULL) {
            s->presentTimingActive = true;
            if (!s->ptDomainIsMonotonic && s->useHwPresentTime && d->getSwapchainTimeDomainPropertiesEXT) {
              probePresentTimingDomains(d, s);
            }
            if (tp.refreshDuration != s->refreshDurationNs) {
              s->refreshDurationNs = tp.refreshDuration;
              s->obsRefreshNs = 0;
              s->obsWinCnt = 0;
              s->obsWinIdx = 0;
              s->obsHigherCnt = 0;
            }
            s->refreshIntervalNs = tp.refreshInterval;
            if (s->vrrEnvOverride < 0) {
              bool natVrr = isPresentTimingVrr(tp.refreshDuration, tp.refreshInterval);
              bool natFixed = (tp.refreshInterval > 0ULL && tp.refreshInterval == tp.refreshDuration);
              s->fixedRefreshConfirmed = natFixed;
              if (natFixed && !s->vrrEnvForced) {
                s->vrrDetected = false;
              }
              if (natVrr != s->vrrNativeRefreshInterval) {
                s->vrrNativeRefreshInterval = natVrr;
                if (natVrr && !s->vrrDetected) {
                  s->vrrDetected = true;
                  LOGF("VK_EXT_present_timing native VRR enabled (R=%.2fms interval=%.2fms)",
                       (double)tp.refreshDuration * 1e-6, (double)tp.refreshInterval * 1e-6);
                } else if (!natVrr && !s->vrrEnvForced) {
                  s->vrrDetected = false;
                }
              }
            }
          }
        } else if (s->displayTimingActive && d->getRefreshCycleDuration) {
          VkRefreshCycleDurationGOOGLE rcd{};
          std::lock_guard<std::mutex> slk(s->swapMu);
          if (d->getRefreshCycleDuration(d->dev, s->sc, &rcd) == VK_SUCCESS &&
              rcd.refreshDuration >= 2000000ULL && rcd.refreshDuration <= 50000000ULL) {
            if (rcd.refreshDuration != s->refreshDurationNs) {
              s->refreshDurationNs = rcd.refreshDuration;
              s->obsRefreshNs = 0;
              s->obsWinCnt = 0;
              s->obsWinIdx = 0;
              s->obsHigherCnt = 0;
            }
          }
        }
      }

      auto ingestActualPresentNs = [&](uint64_t apt) {
        if (apt <= s->lastActualPresentNs) return;
        if (s->lastActualPresentNs > 0) {
          uint64_t delta = apt - s->lastActualPresentNs;
          if (delta >= 5000000ULL && delta <= 18000000ULL) {
            s->obsWin[s->obsWinIdx] = delta;
            s->obsWinIdx = (s->obsWinIdx + 1) % 5;
            if (s->obsWinCnt < 5) s->obsWinCnt++;
            if (s->obsWinCnt >= 5) {
              uint64_t tmp[5];
              for (int j = 0; j < 5; j++) tmp[j] = s->obsWin[j];
              std::sort(tmp, tmp + 5);
              uint64_t med = tmp[2];
              uint64_t p20 = tmp[1];
              if (s->obsRefreshNs == 0) {
                s->obsRefreshNs = med;
                s->obsHigherCnt = 0;
              } else if (p20 + 1500000ULL < s->obsRefreshNs) {
                s->obsRefreshNs = (s->obsRefreshNs * 3ULL + p20) / 4ULL;
                s->obsHigherCnt = 0;
              } else if (med <= s->obsRefreshNs + 1500000ULL) {
                s->obsRefreshNs = (s->obsRefreshNs * 7ULL + med) / 8ULL;
                s->obsHigherCnt = 0;
              } else {
                s->obsHigherCnt++;
                if (s->obsHigherCnt >= 16) {
                  s->obsRefreshNs = med;
                  s->obsHigherCnt = 0;
                }
              }
            }
          }
          /* VRR detection fallback (when refreshInterval == 0 and not confirmed fixed-refresh): off-grid inter-present deltas > 0.6ms */
          if (s->vrrEnvOverride < 0 && !s->vrrNativeRefreshInterval && !s->fixedRefreshConfirmed &&
              s->obsWinCnt >= 5 && delta >= 4000000ULL && delta <= 50000000ULL) {
            uint64_t gridR = (s->refreshDurationNs >= 2000000ULL && s->refreshDurationNs <= 50000000ULL)
                             ? s->refreshDurationNs : 8333333ULL;
            if (s->obsRefreshNs >= 5000000ULL && (double)s->obsRefreshNs < (double)gridR * 0.80) {
              gridR = s->obsRefreshNs;
            }
            bool isHalfHarmonic = (gridR >= 10000000ULL && llabs((long long)delta - (long long)(gridR / 2ULL)) <= 600000LL);
            uint64_t remGrid = delta % gridR;
            uint64_t offGrid = std::min(remGrid, gridR - remGrid);
            if (offGrid > 600000ULL && !isHalfHarmonic) {
              s->vrrDevCnt++;
              s->vrrGridCnt = 0;
              if (s->vrrDevCnt >= 6 && !s->vrrDetected) {
                s->vrrDetected = true;
                LOGF("VRR display detected (offGrid=%.2fms vs R=%.2fms) -> continuous relative inter-present pacing",
                     (double)offGrid * 1e-6, (double)gridR * 1e-6);
              }
            } else {
              s->vrrGridCnt++;
              if (s->vrrDevCnt > 0) s->vrrDevCnt--;
              if (s->vrrGridCnt >= 45 && s->vrrDetected && !s->vrrEnvForced) {
                s->vrrDetected = false;
                LOGF("Fixed-refresh VBlank grid restored (R=%.2fms) -> Bresenham VBlank pacing",
                     (double)gridR * 1e-6);
              }
            }
          }
        }
        s->lastActualPresentNs = apt;
      };

      /* Poll hardware VBlank feedback from compositor (only poll EXT queue when useHwPresentTime armed it; else GOOGLE) */
      if (s->presentTimingActive && s->useHwPresentTime && d->getPastPresentationTimingEXT) {
        VelaPresentStageTimeEXT stageBuf[8][4]{};
        VelaPastPresTimingEXT pts[8]{};
        for (int k = 0; k < 8; k++) {
          pts[k].sType = kStPastPresTimingExt;
          pts[k].presentStageCount = 4;
          pts[k].pPresentStages = stageBuf[k];
        }
        VelaPastPresTimingInfoEXT pti{kStPastPresTimingInfoExt, nullptr,
                                      kVelaPastPresAllowPartialBit | kVelaPastPresAllowOutOfOrderBit, s->sc};
        VelaPastPresTimingPropsEXT ptProps{kStPastPresTimingPropsExt, nullptr, 0, 0, 8, pts};
        std::lock_guard<std::mutex> slk(s->swapMu);
        VkResult ptr = d->getPastPresentationTimingEXT(d->dev, &pti, &ptProps);
        if ((ptr == VK_SUCCESS || ptr == VK_INCOMPLETE) && ptProps.presentationTimingCount > 0) {
          uint32_t n = std::min<uint32_t>(ptProps.presentationTimingCount, 8u);
          for (uint32_t k = 0; k < n; k++) {
            uint64_t bestTime = 0;
            int bestPrio = -1;
            uint32_t scnt = std::min<uint32_t>(pts[k].presentStageCount, 4u);
            for (uint32_t si = 0; si < scnt; si++) {
              VkFlags st = pts[k].pPresentStages[si].stage;
              uint64_t tm = pts[k].pPresentStages[si].time;
              if (tm == 0) continue;
              int prio = (st & kVelaPresStageFirstPixelVisibleBit) ? 3
                       : (st & kVelaPresStageFirstPixelOutBit) ? 2
                       : (st & kVelaPresStageRequestDequeuedBit) ? 1 : 0;
              if (prio > bestPrio) { bestPrio = prio; bestTime = tm; }
            }
            if (bestTime > 0 && (pts[k].timeDomain == kVelaTimeDomainClockMonotonicKhr || s->ptDomainIsMonotonic)) {
              ingestActualPresentNs(bestTime);
            }
          }
        }
      } else if (s->displayTimingActive && d->getPastPresentationTiming) {
        uint32_t ptCnt = 8;
        VkPastPresentationTimingGOOGLE pts[8]{};
        std::lock_guard<std::mutex> slk(s->swapMu);
        if (d->getPastPresentationTiming(d->dev, s->sc, &ptCnt, pts) == VK_SUCCESS && ptCnt > 0) {
          for (uint32_t k = 0; k < ptCnt; k++) {
            ingestActualPresentNs(pts[k].actualPresentTime);
          }
        }
      }
      /* Non-blocking VK_KHR_present_wait2 scanout probe: feeds real compositor scanout timestamps into phiNs/anchorNs! */
      if (s->swapHasPresentId2 && s->swapHasPresentWait2 && d->waitForPresent2 && s->prevPresentedLayerPid2 > 0) {
        VelaPresentWait2InfoKHR w2{kStPresentWait2InfoKhr, nullptr, s->prevPresentedLayerPid2, 0ULL};
        if (d->waitForPresent2(d->dev, s->sc, &w2) == VK_SUCCESS) {
          uint64_t scanNs = now_ns();
          s->lastScanoutNs = scanNs;
          s->prevPresentedLayerPid2 = 0;
          if (!s->presentTimingActive && !s->displayTimingActive) {
            ingestActualPresentNs(scanNs);
            if (!s->loggedPid2Scanout) {
              s->loggedPid2Scanout = true;
              LOGF("VK_KHR_present_wait2 scanout timestamp feedback active!");
            }
          }
        }
      }
      s->outPresCount++;

      uint64_t R = (s->refreshDurationNs >= 2000000ULL && s->refreshDurationNs <= 50000000ULL)
                       ? s->refreshDurationNs : 8333333ULL;
      /* Override bogus Gamescope 60 Hz refreshDuration when actualPresentTime proves faster scanout (e.g. 120/144 Hz!) */
      if (s->obsRefreshNs >= 5000000ULL && (double)s->obsRefreshNs < (double)R * 0.80) {
        R = s->obsRefreshNs;
      }
      double rMs = (double)R * 1e-6;
      bool vrrActive = (s->vrrEnvOverride == 1) || (s->vrrEnvOverride != 0 && s->vrrDetected);
      bool useExtPt = s->useHwPresentTime && s->presentTimingActive && s->pacerEnabled && s->refreshDurationNs > 0 &&
                      ((vrrActive && d->hasPresentAtRelTime) || (!vrrActive && d->hasPresentAtAbsTime && s->ptDomainIsMonotonic));
      bool useDt = (!useExtPt) && s->useHwPresentTime && s->displayTimingActive && !s->presentTimingActive &&
                   s->pacerEnabled && s->refreshDurationNs > 0 && d->getPastPresentationTiming;
      bool useHwPt = useExtPt || useDt;

      int multN = std::clamp(job.fgMult, 1, 4);
      double basePeriodMs = (s->baseFpsCap > 0) ? (1000.0 / (double)s->baseFpsCap)
                                                : std::clamp(job.basePeriodMs, 8.0, 50.0);
      double slotMs = (job.targetDtNs > 0) ? ((double)job.targetDtNs * 1e-6) : (basePeriodMs / (double)multN);
      if (job.targetDtNs == 0 && !vrrActive && s->baseFpsCap > 0 && rMs > 2.0) {
        double kRef = std::round(slotMs / rMs);
        if (kRef >= 1.0 && std::fabs(kRef * rMs - slotMs) < rMs * 0.12) {
          slotMs = kRef * rMs;
        }
      }
      uint64_t dtSubNs = (job.targetDtNs > 0) ? job.targetDtNs : (uint64_t)(slotMs * 1e6);
      /* Never let a stale/bogus R slow down a faster target cadence (e.g. 30->120 or 36->144 on bogus 60Hz refreshDuration!) */
      uint64_t rEff = (dtSubNs > 0 && dtSubNs < R) ? dtSubNs : R;
      double rEffMs = (double)rEff * 1e-6;

      int curBacklog = 0;
      {
        std::lock_guard<std::mutex> lk(s->outMu);
        curBacklog = s->subOutCnt;
      }
      bool hardDrain = vrrActive ? (curBacklog >= multN + 2) : (curBacklog >= multN);
      bool softDrainVrr = vrrActive && (curBacklog >= multN) && !hardDrain;
      uint64_t dtEffNs = dtSubNs;
      if (hardDrain) {
        dtEffNs = 0ULL;
      } else if (softDrainVrr) {
        dtEffNs = std::max<uint64_t>(rEff, (uint64_t)((double)dtSubNs * 0.85));
      } else if (curBacklog >= std::max(2, multN - 1) && (double)dtSubNs > (double)rEff * 1.15) {
        dtEffNs = std::max<uint64_t>(rEff, (uint64_t)((double)dtSubNs * 0.85));
      }

      uint64_t nowNs = now_ns();
      uint64_t targetVbNs = nowNs;
      uint64_t dtVrrOutNs = 0ULL;
      if (vrrActive) {
        /* FrameGen 2.3 LFC-Boundary-Safe OLED VRR Pacer:
         * - 1.04xR ceiling guard (~115 Hz on 120 Hz, ~138 Hz on 144 Hz)
         * - Soft drainNow (0.85x) instead of 0ms flash; hard drain only at backlog >= mult+2
         * - Fixed-2x LFC hysteresis band (40-50 Hz on 120 Hz / 44-53 Hz on 144 Hz)
         * - +/-6% sub-frame refresh slew-rate limiter (eliminates OLED VRR gamma flicker!) */
        uint64_t rFloorNs = (uint64_t)((double)R * 1.04);
        uint64_t dtVrrNs = hardDrain ? 0ULL : std::max(dtEffNs, rFloorNs);
        if (!hardDrain && dtVrrNs > 0ULL) {
          if (!s->autoMult && multN == 2) {
            double lfcFloorHz = (s->lfcFloorHzOverride > 20.0) ? s->lfcFloorHzOverride : ((rMs < 7.5) ? 48.0 : 44.0);
            double shownHz = 1e9 / (double)dtVrrNs;
            uint64_t lfcClampNs = (uint64_t)(1e9 / (lfcFloorHz + 3.0));
            if (!s->inLfcZone) {
              if (shownHz < lfcFloorHz - 2.0) {
                if (s->lfcDipStartMs <= 0.0) s->lfcDipStartMs = p0;
                if ((p0 - s->lfcDipStartMs) > 400.0) {
                  s->inLfcZone = true;
                  s->lfcExitStartMs = 0.0;
                } else {
                  dtVrrNs = std::min(dtVrrNs, std::max(rFloorNs, lfcClampNs));
                }
              } else if (shownHz <= lfcFloorHz + 3.0) {
                dtVrrNs = std::min(dtVrrNs, std::max(rFloorNs, lfcClampNs));
              } else {
                s->lfcDipStartMs = 0.0;
              }
            } else {
              if (shownHz > lfcFloorHz + 5.0) {
                if (s->lfcExitStartMs <= 0.0) s->lfcExitStartMs = p0;
                if ((p0 - s->lfcExitStartMs) >= 1500.0) {
                  s->inLfcZone = false;
                  s->lfcDipStartMs = 0.0;
                  s->lfcExitStartMs = 0.0;
                }
              } else {
                s->lfcExitStartMs = 0.0;
              }
            }
          }
          if (s->prevDtVrrNs >= 4000000ULL && s->prevDtVrrNs <= 50000000ULL) {
            uint64_t slewLo = std::max(rFloorNs, (uint64_t)((double)s->prevDtVrrNs * 0.94));
            uint64_t slewHi = (uint64_t)((double)s->prevDtVrrNs * 1.06);
            if (slewLo <= slewHi) dtVrrNs = std::clamp(dtVrrNs, slewLo, slewHi);
          }
          s->prevDtVrrNs = dtVrrNs;
        } else {
          s->prevDtVrrNs = 0ULL;
        }
        dtVrrOutNs = dtVrrNs;
        uint64_t anchorNs = std::max(s->lastActualPresentNs, s->lastTargetPresentNs);
        if (hardDrain || anchorNs == 0 || anchorNs + 120000000ULL < nowNs || anchorNs > nowNs + 120000000ULL) {
          targetVbNs = nowNs;
        } else {
          targetVbNs = std::max(anchorNs + dtVrrNs, nowNs);
          if (targetVbNs > nowNs + 60000000ULL) targetVbNs = nowNs + std::max(rFloorNs, dtVrrNs);
        }
        s->nextSlotTargetNs = targetVbNs;
      } else {
        uint64_t phiNs = (s->lastActualPresentNs > 0) ? (s->lastActualPresentNs % rEff) : 0ULL;
        uint64_t minNow = nowNs + 300000ULL;
        uint64_t earliestVbNs = (minNow >= phiNs)
            ? (phiNs + ((minNow - phiNs + rEff - 1ULL) / rEff) * rEff)
            : phiNs;
        uint64_t minVbNs = (s->lastTargetVbNs > 0 && !hardDrain) ? std::max(earliestVbNs, s->lastTargetVbNs + rEff) : earliestVbNs;

        if (hardDrain || s->nextSlotTargetNs == 0 || s->nextSlotTargetNs + 4ULL * rEff < nowNs || s->nextSlotTargetNs > nowNs + 120000000ULL) {
          s->nextSlotTargetNs = earliestVbNs;
        } else {
          s->nextSlotTargetNs += dtEffNs;
        }
        /* Clamp maxLead ONLY on Gen0 (subIdx == 0) so Gen1/Gen2/Real preserve exact dtSubNs spacing */
        if (job.subIdx == 0) {
          uint64_t maxLead = (s->queueTarget == 0)
              ? std::min<uint64_t>((uint64_t)((double)dtSubNs * 0.60), rEff + rEff / 2ULL)
              : (uint64_t)((double)dtSubNs * (1.05 + (double)s->queueTarget));
          if (s->nextSlotTargetNs > nowNs + maxLead) s->nextSlotTargetNs = nowNs + maxLead;
          if (s->nextSlotTargetNs < earliestVbNs) s->nextSlotTargetNs = earliestVbNs;
        }

        /* Continuous-phase Bresenham VBlank snap */
        targetVbNs = minVbNs;
        if (!hardDrain && s->nextSlotTargetNs > phiNs) {
          uint64_t snapped = phiNs + ((s->nextSlotTargetNs - phiNs + rEff / 2ULL) / rEff) * rEff;
          if (snapped > targetVbNs) targetVbNs = snapped;
        }
        if (targetVbNs > nowNs + 60000000ULL) targetVbNs = nowNs + std::max(rEff, dtSubNs);
      }

      /* Skip SW pacing sleep when compositor handles timing (VK_EXT_present_timing / GOOGLE), on hard drain,
       * or on fixed-refresh FIFO at full native refresh. P0-1: 0 us busy-spin on fixed-Hz, 100 us tail on VRR! */
      bool needSwPace = (!useHwPt) && s->pacerEnabled && (!hardDrain) &&
                        (vrrActive || (s->presentMode != VK_PRESENT_MODE_FIFO_KHR) || (slotMs > rEffMs * 1.15));
      uint64_t leadMarginNs = vrrActive ? 250000ULL : 1600000ULL;
      if (needSwPace && targetVbNs > leadMarginNs) {
        uint64_t wakeNs = targetVbNs - leadMarginNs;
        uint64_t maxSleepNs = (uint64_t)(std::max(slotMs, rEffMs) * 1.25 * 1e6);
        if (wakeNs > nowNs + 200000ULL) {
          uint64_t remNs = std::min(wakeNs - nowNs, maxSleepNs);
          if (!vrrActive) {
            std::unique_lock<std::mutex> lk(s->outMu);
            auto wakePred = [&] { return s->outFlushNow || s->outStop; };
            if (!wakePred()) {
              uint64_t waitUs = remNs / 1000ULL;
              if (waitUs > 100ULL) s->outCv.wait_for(lk, std::chrono::microseconds(waitUs), wakePred);
            }
          } else {
            uint64_t deadlineNs = nowNs + remNs;
            if (remNs > 250000ULL) {
              std::unique_lock<std::mutex> lk(s->outMu);
              auto wakePred = [&] { return s->outFlushNow || s->outStop; };
              if (!wakePred()) {
                uint64_t coarseUs = (remNs - 100000ULL) / 1000ULL;
                if (coarseUs > 100ULL) s->outCv.wait_for(lk, std::chrono::microseconds(coarseUs), wakePred);
              }
            }
            while (now_ns() < deadlineNs) {
              if (s->outFlushNow || s->outStop) break;
#if defined(__aarch64__)
              asm volatile("yield" ::: "memory");
#endif
            }
          }
        }
      }

      VkPresentIdKHR pidCopy{};
      VelaPresentId2KHR pid2Copy{};
      /* VUID-VkPresentInfoKHR-pNext-10817: NEVER chain both VkPresentIdKHR (DXVK v1) and VkPresentId2KHR on the same present!
       * Only attach layer-synthesized presentId2 when the app did NOT pass v1 presentId AND present_wait2 is active. */
      bool attachPid2 = job.hasPid2 || (!job.hasPid && s->swapHasPresentId2 && s->swapHasPresentWait2);
      uint64_t effPid2Val = 0ULL;
      if (attachPid2) {
        /* Strictly monotonic per-swapchain presentId2 (fixes VUID-10819!) + 32-entry app->layer remap ring */
        std::lock_guard<std::mutex> plk(s->pidMu);
        effPid2Val = ++s->nextLayerPid2;
        if (job.hasPid2 && job.pid2Val > 0) {
          s->pid2Map[s->pid2MapHead & 31u] = {job.pid2Val, effPid2Val};
          s->pid2MapHead++;
        }
      }
      VkSwapchainPresentFenceInfoEXT pfCopy{};
      VelaPresentTimingInfoEXT ptExtInfo{};
      VelaPresentTimingsInfoEXT ptiExt{};
      uint64_t dtDesired = vrrActive ? targetVbNs : ((targetVbNs > rEff / 4ULL) ? (targetVbNs - rEff / 4ULL) : targetVbNs);
      VkPresentTimeGOOGLE ptG{s->nextDtPresentId++, dtDesired};
      VkPresentTimesInfoGOOGLE ptiG{};
      void* tail = nullptr;
      if (job.hasPid && !attachPid2) {
        pidCopy = {VK_STRUCTURE_TYPE_PRESENT_ID_KHR, tail, 1, &job.pidVal};
        tail = &pidCopy;
      }
      if (attachPid2) {
        pid2Copy = {kStPresentId2Khr, tail, 1, &effPid2Val};
        tail = &pid2Copy;
      }
      if (job.hasPresentFence) {
        pfCopy = {VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT, tail, 1, &job.presentFence};
        tail = &pfCopy;
      }
      if (useExtPt) {
        VkFlags ptFlags = 0u;
        uint64_t ptTarget = 0ULL;
        if (!hardDrain) {
          if (vrrActive && d->hasPresentAtRelTime && dtVrrOutNs > 0ULL) {
            ptFlags = kVelaPresTimingRelativeBit;
            ptTarget = dtVrrOutNs;
          } else if (!vrrActive && d->hasPresentAtAbsTime && s->ptDomainIsMonotonic) {
            ptFlags = kVelaPresTimingNearestCycleBit;
            ptTarget = targetVbNs;
          }
        }
        ptExtInfo = {kStPresentTimingInfoExt, nullptr, ptFlags, ptTarget, s->ptTimeDomainId,
                     kVelaPresStageFirstPixelOutBit | kVelaPresStageQueueOpsEndBit,
                     kVelaPresStageFirstPixelOutBit};
        ptiExt = {kStPresentTimingsInfoExt, tail, 1, &ptExtInfo};
        tail = &ptiExt;
      } else if (useDt) {
        ptiG = {VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE, tail, 1, &ptG};
        tail = &ptiG;
      }

      VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, tail,
                          job.waitSem ? 1u : 0u, job.waitSem ? &job.waitSem : nullptr,
                          1, &s->sc, &job.imgIdx, nullptr};
      VkResult pr = lockedPresent(d, s, presQ, &pi);
      /* Release outSlotBusy[job.outSlot] right after vkQueuePresentKHR queued its semGen[o] wait,
       * and immediately wake acquireNextImage / presThread so swapchain slot release is noticed in microseconds! */
      {
        std::lock_guard<std::mutex> olk(s->outMu);
        if (job.hasWarp) s->outSlotBusy[job.outSlot] = false;
        s->presentSeq++;
      }
      s->outCv.notify_all();

      /* Post-present timestamps & PresentId submission tracking:
       * NEVER record an unregistered PresentId when queuePresent fails with OUT_OF_DATE/SURFACE_LOST/DEVICE_LOST,
       * and ensure job.presentFence is never left permanently unsignaled on error (fixes WaitForPresent/presentFence hang!). */
      bool presentOk = (pr == VK_SUCCESS || pr == VK_SUBOPTIMAL_KHR || isHarmlessUpscaledOod(d, s, pr));
      s->lastOutPresMs = now_ms();
      s->lastTargetVbNs = targetVbNs;
      s->lastTargetPresentNs = vrrActive ? std::max(targetVbNs, now_ns()) : targetVbNs;
      if (presentOk) {
        if (job.hasPid) s->lastSubmittedPid.store(job.pidVal, std::memory_order_release);
        if (job.hasPid2) s->lastSubmittedPid2.store(job.pid2Val, std::memory_order_release);
        if (attachPid2 && effPid2Val > 0) s->prevPresentedLayerPid2 = effPid2Val;
      } else {
        s->swapchainInvalid.store(true, std::memory_order_release);
        s->lastPresErr.store((int)pr, std::memory_order_release);
        if (job.hasPresentFence && job.presentFence != VK_NULL_HANDLE &&
            pr != VK_ERROR_DEVICE_LOST && d->getFenceStatus &&
            d->getFenceStatus(d->dev, job.presentFence) == VK_NOT_READY) {
          struct timespec ts{0, 1000000}; // 1ms grace in case driver signals asynchronously
          nanosleep(&ts, nullptr);
          if (d->getFenceStatus(d->dev, job.presentFence) == VK_NOT_READY) {
            std::lock_guard<std::mutex> qlk(d->queueMutexFor(q));
            d->queueSubmit(q, 0, nullptr, job.presentFence);
          }
        }
      }
    } else {
      if (job.hasWarp) {
        std::lock_guard<std::mutex> olk(s->outMu);
        s->outSlotBusy[job.outSlot] = false;
      }
      s->outCv.notify_all();
      if (job.hasPresentFence && job.presentFence != VK_NULL_HANDLE && q != VK_NULL_HANDLE) {
        /* Present was skipped because outStop fired -> signal fence so DXVK/VKD3D never deadlocks */
        if (d->getFenceStatus && d->getFenceStatus(d->dev, job.presentFence) == VK_NOT_READY) {
          std::lock_guard<std::mutex> qlk(d->queueMutexFor(q));
          d->queueSubmit(q, 0, nullptr, job.presentFence);
        }
      }
    }

    double presDoneMs = now_ms();
    double presDur = presDoneMs - p0;
    {
      std::lock_guard<std::mutex> lk(s->outMu);
      if (!job.isReal && ready) {
        s->genFrames++;
        s->sumAcq += job.acqMs;
        s->sumS1 += job.s1Ms;
        s->sumBridge += job.brMs;
        s->sumS3 += job.s3Ms;
        s->sumBrCopy += job.brCopyMs;
        s->sumBrNeon += job.brNeonMs;
        if (job.subIdx == 0 && job.frameEntryMs > 0.0) {
          s->sumGenHoldMs += (presDoneMs - job.frameEntryMs);
          s->genHoldCnt++;
        }
      } else if (job.isReal) {
        if (job.hasWarp && ready) {
          s->genFrames++;
          s->sumS1 += job.s1Ms;
          s->sumBridge += job.brMs;
          s->sumS3 += job.s3Ms;
        }
        double holdDur = presDoneMs - job.frameEntryMs;
        s->sumHoldMs += holdDur;
        s->holdCnt++;
        if (job.gpuDoneMs > 0.0) {
          s->sumFgHoldMs += std::max(0.0, presDoneMs - job.gpuDoneMs);
          s->fgHoldCnt++;
        }
      }
      s->sumPres += presDur;
      s->outBusy = false;
      if (s->subOutCnt == 0) s->outFlushNow = false;
    }
    s->outCv.notify_all();
  }
}

static double waitPresSlotFree(FgSwapState* s, int slot) {
  if (!s || !s->presThread.joinable()) return 0.0;
  double t0 = now_ms();
  std::unique_lock<std::mutex> lk(s->presMu);
  int maxQueuedReal = std::clamp((int)s->realImgs.size() - 4, 1, s->packRingDepth);
  int cap = std::clamp(maxQueuedReal, 1, FgSwapState::kPresQCap);
  auto slotAndHistFree = [&]() {
    return !s->presSlotBusy[slot] && s->presCnt < cap && (s->presCnt + (s->presBusy ? 1 : 0) < 3);
  };
  if (slotAndHistFree()) return 0.0;
  s->presCv.wait(lk, [&] { return s->presStop || slotAndHistFree(); });
  return now_ms() - t0;
}

static double waitNpuStage(FgSwapState* s) {
  if (!s || !s->presThread.joinable()) return 0.0;
  double t0 = now_ms();
  std::unique_lock<std::mutex> lk(s->presMu);
  if (s->presCnt == 0 && !s->presBusy) return 0.0;
  s->presCv.wait(lk, [&] { return s->presCnt == 0 && !s->presBusy; });
  return now_ms() - t0;
}

static double drainPresenter(FgSwapState* s) {
  if (!s) return 0.0;
  double t0 = now_ms();
  waitNpuStage(s);
  if (s->outThread.joinable()) {
    std::unique_lock<std::mutex> lk(s->outMu);
    if (s->subOutCnt > 0 || s->outBusy) {
      s->outFlushNow = true;
      s->outCv.notify_all();
      s->outCv.wait(lk, [&] { return s->subOutCnt == 0 && !s->outBusy; });
    }
  }
  return now_ms() - t0;
}

static void drainDevicePresenters(DevData* d) {
  if (!d) return;
  std::vector<std::shared_ptr<FgSwapState>> swaps;
  {
    std::lock_guard<std::mutex> lk(gMu);
    for (auto& kv : gSwap) {
      if (kv.second && kv.second->d == d) swaps.push_back(kv.second);
    }
  }
  for (auto& s : swaps) drainPresenter(s.get());
}

static bool hasStorageFmt(DevData* d, VkFormat f) {
  if (!d || !d->id || !d->id->getPhysFmtProps) return true;
  VkFormatProperties fp{};
  d->id->getPhysFmtProps(d->pdev, f, &fp);
  return (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
}

static bool createImg2D(DevData* d, uint32_t w, uint32_t h, VkFormat fmt, VkFormat viewFmt,
                        VkImageCreateFlags flags, VkImageUsageFlags usage,
                        VkImage* img, VkDeviceMemory* mem, VkImageView* view) {
  /* B3 Turnip UBWC fix: always supply VkImageFormatListCreateInfo ({fmt, viewFmt}) when
   * VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT is set so Turnip keeps ~2.2x UBWC compression enabled! */
  VkFormat fmtListArr[2] = { fmt, viewFmt };
  uint32_t fmtListCnt = (fmt != viewFmt) ? 2u : 1u;
  VkImageFormatListCreateInfo fmtList{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO, nullptr, fmtListCnt, fmtListArr};
  const void* pNext = ((flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) != 0) ? (const void*)&fmtList : nullptr;
  bool crossFam = (d->warpQ != VK_NULL_HANDLE && d->warpQf != d->qf);
  uint32_t qfArr[2] = { d->qf, d->warpQf };
  VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, pNext, flags, VK_IMAGE_TYPE_2D, fmt,
                        {w, h, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                        usage, crossFam ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE,
                        crossFam ? 2u : 0u, crossFam ? qfArr : nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
  if (d->createImage(d->dev, &ici, nullptr, img) != VK_SUCCESS) {
    if (!pNext) return false;
    ici.pNext = nullptr;
    if (d->createImage(d->dev, &ici, nullptr, img) != VK_SUCCESS) return false;
  }
  VkMemoryRequirements imr{}; d->getImageMemReq(d->dev, *img, &imr);
  VkMemoryAllocateInfo imai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, imr.size,
                            findMem(d->mp, imr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
  if (d->allocMem(d->dev, &imai, nullptr, mem) != VK_SUCCESS) return false;
  d->bindImageMem(d->dev, *img, *mem, 0);
  VkImageViewCreateInfo iv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, *img, VK_IMAGE_VIEW_TYPE_2D, viewFmt,
                           {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
                           {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
  if (d->createImageView(d->dev, &iv, nullptr, view) != VK_SUCCESS) return false;
  return true;
}

static void destroyNpuConn(DevData* d, NpuConn* c);

static bool importNpuDmabuf(DevData* d, const std::string& sockName, NpuConn* c) {
  void* m = mmap(nullptr, c->tot, PROT_READ | PROT_WRITE, MAP_SHARED, c->fd, 0);
  if (m == MAP_FAILED) {
    LOGF("mmap dmabuf failed on @%s", sockName.c_str());
    destroyNpuConn(d, c);
    return false;
  }
  c->map = (uint8_t*)m;

  VkExternalMemoryBufferCreateInfo emb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &emb, 0, c->tot, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
  if (d->createBuffer(d->dev, &bci, nullptr, &c->buf) != VK_SUCCESS) {
    destroyNpuConn(d, c);
    return false;
  }
  VkMemoryRequirements mr{}; d->getBufMemReq(d->dev, c->buf, &mr);
  uint32_t bits = mr.memoryTypeBits;
  if (d->getMemFdProps) {
    VkMemoryFdPropertiesKHR fp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR, nullptr, 0};
    if (d->getMemFdProps(d->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, c->fd, &fp) == VK_SUCCESS && fp.memoryTypeBits)
      bits &= fp.memoryTypeBits;
  }
  int dupfd = fcntl(c->fd, F_DUPFD_CLOEXEC, 3);
  if (dupfd < 0) {
    destroyNpuConn(d, c);
    return false;
  }
  VkMemoryDedicatedAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, nullptr, VK_NULL_HANDLE, c->buf};
  VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, &dai, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dupfd};
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp, mr.size > c->tot ? mr.size : c->tot, findMem(d->mp, bits, 0)};
  if (d->allocMem(d->dev, &mai, nullptr, &c->mem) != VK_SUCCESS) {
    close(dupfd);
    destroyNpuConn(d, c);
    return false;
  }
  d->bindBufMem(d->dev, c->buf, c->mem, 0);
  return true;
}

static bool allocNpuSlots(NpuConn* c, const fsr4npu_info& info) {
  static const bool kWantPp2 = !(getenv("VELA_NPUFG_PP2") && atoi(getenv("VELA_NPUFG_PP2")) == 0);
  static const bool kWantPp3 = kWantPp2 && !(getenv("VELA_NPUFG_PP3") && atoi(getenv("VELA_NPUFG_PP3")) == 0);
  uint64_t in1 = 0, in2 = 0, out1 = 0;
  int ar = -1;
  if (kWantPp3) {
    ar = fsr4npu_alloc_pp3(c->h, 1, &c->fd, &c->tot, c->off, &in1, &in2, &out1);
  }
  if (ar != 0 && kWantPp2) {
    in1 = 0; in2 = 0; out1 = 0;
    ar = fsr4npu_alloc_pp2(c->h, 1, &c->fd, &c->tot, c->off, &in1, &out1);
  }
  if (ar != 0) {
    in1 = 0; in2 = 0; out1 = 0;
    ar = fsr4npu_alloc(c->h, 1, &c->fd, &c->tot, c->off);
    if (ar != 0) return false;
  }
  c->nt = info.ntensors;
  for (uint32_t k = 0; k < info.ntensors && k < FSR4NPU_MAXT; k++) c->bytes[k] = info.bytes[k];
  c->hasPp2 = (in1 != 0 && out1 != 0);
  c->hasPp3 = (c->hasPp2 && in2 != 0);
  c->inOff[0] = c->off[0];
  c->inOff[1] = c->hasPp2 ? in1 : c->off[0];
  c->inOff[2] = c->hasPp3 ? in2 : c->off[0];
  for (uint32_t k = 0; k < info.ntensors && k < FSR4NPU_MAXT; k++) {
    c->outOff[0][k] = c->off[k];
    c->outOff[1][k] = (c->hasPp2 && k >= 1) ? (out1 + (c->off[k] - c->off[1])) : c->off[k];
  }
  return true;
}

static bool isNpuDaemonListening(const char* prefix = "fsr4npud_") {
  char needle[128];
  int nlen = snprintf(needle, sizeof(needle), "@%s", (prefix && prefix[0]) ? prefix : "fsr4npud_");
  if (nlen <= 1 || nlen >= (int)sizeof(needle)) return true;
  int fd = open("/proc/net/unix", O_RDONLY | O_CLOEXEC);
  if (fd < 0) return true; // fail-open if /proc/net/unix is unreadable
  char buf[8192 + 128];
  size_t carry = 0;
  bool found = false;
  for (;;) {
    ssize_t n = read(fd, buf + carry, 8192);
    if (n <= 0) break;
    size_t tot = carry + (size_t)n;
    if (memmem(buf, tot, needle, (size_t)nlen) != nullptr) {
      found = true;
      break;
    }
    if (tot >= (size_t)(nlen - 1)) {
      carry = (size_t)(nlen - 1);
      memmove(buf, buf + tot - carry, carry);
    } else {
      carry = tot;
    }
  }
  close(fd);
  return found;
}

static bool connectNpu(DevData* d, const std::string& sockName, uint64_t wantIn, uint64_t wantOut, NpuConn* c, int timeoutMs = 200) {
  fsr4npu_info info{};
  if (fsr4npu_connect(sockName.c_str(), timeoutMs, &c->h, &info) != 0) {
    if (timeoutMs > 0) LOGF("Could not connect to @%s -> passthrough", sockName.c_str());
    return false;
  }
  if (info.bytes[0] != wantIn || info.bytes[1] != wantOut) {
    LOGF("Graph @%s tensor size mismatch (%llu/%llu vs %llu/%llu)", sockName.c_str(),
         (unsigned long long)info.bytes[0], (unsigned long long)info.bytes[1],
         (unsigned long long)wantIn, (unsigned long long)wantOut);
    fsr4npu_close(c->h); c->h = nullptr;
    return false;
  }
  if (!allocNpuSlots(c, info)) {
    LOGF("fsr4npu_alloc failed on @%s", sockName.c_str());
    fsr4npu_close(c->h); c->h = nullptr;
    return false;
  }
  c->firstJobDone = false;
  return importNpuDmabuf(d, sockName, c);
}

static bool connectNpuFused(DevData* d, const std::string& sockName, int timeoutMs, NpuConn* c,
                            int* outFlowIdx, int* outWtIdx, int* outCutIdx,
                            uint32_t* outInW, uint32_t* outInH, uint32_t* outWtW, uint32_t* outWtH,
                            uint32_t* outS1W, uint32_t* outS1H, bool* outIsU8, bool* outIsRife) {
  fsr4npu_info info{};
  if (fsr4npu_connect(sockName.c_str(), timeoutMs, &c->h, &info) != 0) return false;
  constexpr uint64_t kInRife320 = 192ULL * 320 * 7 * 1;
  constexpr uint64_t kFlRife320 = 192ULL * 320 * 4 * 2;
  constexpr uint64_t kMkRife320 = 192ULL * 320 * 1 * 1;
  constexpr uint64_t kInRife288 = 160ULL * 288 * 7 * 1;
  constexpr uint64_t kFlRife288 = 160ULL * 288 * 4 * 2;
  constexpr uint64_t kMkRife288 = 160ULL * 288 * 1 * 1;
  constexpr uint64_t kInRife256 = 160ULL * 256 * 7 * 1;
  constexpr uint64_t kFlRife256 = 160ULL * 256 * 4 * 2;
  constexpr uint64_t kMkRife256 = 160ULL * 256 * 1 * 1;
  constexpr uint64_t kInRife224 = 128ULL * 224 * 7 * 1;
  constexpr uint64_t kFlRife224 = 128ULL * 224 * 4 * 2;
  constexpr uint64_t kMkRife224 = 128ULL * 224 * 1 * 1;
  constexpr uint64_t kIn192U8   = 112ULL * 192 * 6 * 1;
  constexpr uint64_t kWt192U8   = 112ULL * 192 * 5 * 1;
  constexpr uint64_t kIn256U8   = 144ULL * 256 * 6 * 1;
  constexpr uint64_t kWt256U8   = 144ULL * 256 * 5 * 1;
  constexpr uint64_t kIn320     = 180ULL * 320 * 6 * 2;
  constexpr uint64_t kWt320     = 180ULL * 320 * 5 * 2;
  constexpr uint64_t kIn480     = 270ULL * 480 * 6 * 2;
  constexpr uint64_t kWt480     = 272ULL * 480 * 5 * 2;
  constexpr uint64_t kFl240     = 135ULL * 240 * 4 * 2;
  constexpr uint64_t kFl160     =  90ULL * 160 * 4 * 2;
  constexpr uint64_t kFl128     =  72ULL * 128 * 4 * 2;
  uint32_t inW = 0, inH = 0, wtW = 0, wtH = 0, s1W = 0, s1H = 0;
  uint64_t wantWt = 0, wantFlRife = 0;
  bool isU8 = false;
  bool isRife = false;
  if (info.bytes[0] == kInRife288) {
    inW = 288; inH = 160; wtW = 288; wtH = 160; wantFlRife = kFlRife288; wantWt = kMkRife288; isU8 = true; isRife = true;
  } else if (info.bytes[0] == kInRife256) {
    inW = 256; inH = 160; wtW = 256; wtH = 160; wantFlRife = kFlRife256; wantWt = kMkRife256; isU8 = true; isRife = true;
  } else if (info.bytes[0] == kInRife224) {
    inW = 224; inH = 128; wtW = 224; wtH = 128; wantFlRife = kFlRife224; wantWt = kMkRife224; isU8 = true; isRife = true;
  } else if (info.bytes[0] == kInRife320) {
    inW = 320; inH = 192; wtW = 320; wtH = 192; wantFlRife = kFlRife320; wantWt = kMkRife320; isU8 = true; isRife = true;
  } else if (info.bytes[0] == kIn192U8) {
    inW = 192; inH = 112; wtW = 192; wtH = 112; wantWt = kWt192U8; isU8 = true;
  } else if (info.bytes[0] == kIn256U8) {
    inW = 256; inH = 144; wtW = 256; wtH = 144; wantWt = kWt256U8; isU8 = true;
  } else if (info.bytes[0] == kIn320) {
    inW = 320; inH = 180; wtW = 320; wtH = 180; wantWt = kWt320; isU8 = false;
  } else if (info.bytes[0] == kIn480) {
    inW = 480; inH = 270; wtW = 480; wtH = 270; wantWt = kWt480; isU8 = false;
  } else {
    fsr4npu_close(c->h); c->h = nullptr; return false;
  }
  if (info.ntensors < 3) { fsr4npu_close(c->h); c->h = nullptr; return false; }
  int fi = -1, wi = -1, ci = -1;
  for (uint32_t k = 1; k < info.ntensors && k < FSR4NPU_MAXT; k++) {
    if (isRife && info.bytes[k] == wantFlRife) { fi = (int)k; s1W = inW; s1H = inH; }
    else if (info.bytes[k] == kFl240)          { fi = (int)k; s1W = 240; s1H = 135; }
    else if (info.bytes[k] == kFl160)          { fi = (int)k; s1W = 160; s1H = 90; }
    else if (info.bytes[k] == kFl128)          { fi = (int)k; s1W = 128; s1H = 72; }
    else if (info.bytes[k] == wantWt)          { wi = (int)k; }
    else if (info.bytes[k] == 2)               { ci = (int)k; }
  }
  if (fi < 0 || wi < 0) { fsr4npu_close(c->h); c->h = nullptr; return false; }
  if (!allocNpuSlots(c, info)) { fsr4npu_close(c->h); c->h = nullptr; return false; }
  c->firstJobDone = false;
  if (!importNpuDmabuf(d, sockName, c)) return false;
  *outFlowIdx = fi; *outWtIdx = wi; *outCutIdx = ci;
  *outInW = inW; *outInH = inH; *outWtW = wtW; *outWtH = wtH;
  *outS1W = s1W; *outS1H = s1H; *outIsU8 = isU8; *outIsRife = isRife;
  LOGF("Connected fused NPU @%s (%s): in=%ux%u s1=%ux%u wt=%ux%u tensors(fl=%d wt=%d cut=%d) pp2=%d pp3=%d tot=%lluB",
       sockName.c_str(), isRife ? "RIFE-U8" : (isU8 ? "FG2-U8" : "FP16"), inW, inH, s1W, s1H, wtW, wtH,
       fi, wi, ci, (int)c->hasPp2, (int)c->hasPp3, (unsigned long long)c->tot);
  return true;
}

static void destroyNpuConn(DevData* d, NpuConn* c) {
  if (c->buf) d->destroyBuffer(d->dev, c->buf, nullptr);
  if (c->mem) d->freeMem(d->dev, c->mem, nullptr);
  if (c->map) munmap(c->map, c->tot);
  if (c->h) fsr4npu_close(c->h);
  if (c->fd >= 0) close(c->fd);
  *c = NpuConn{};
  c->fd = -1;
}

static std::string fgStatusPathFromLive(const std::string& lp) {
  if (lp.empty()) return "";
  if (lp.size() > 4 && lp.substr(lp.size() - 4) == ".ini") return lp.substr(0, lp.size() - 4) + ".status.json";
  return lp + ".status.json";
}

static void writeFgStatus(const std::string& path, const char* state, uint32_t W, uint32_t H,
                          int mult, double baseFps, double shownFps, double npuMs, bool fused,
                          double resumeFps = 0.0, double emaFrameMs = 0.0, double emaCpuMs = 0.0, double emaGpuQMs = 0.0) {
  if (path.empty()) return;
  std::string tmp = path + ".tmp";
  FILE* f = fopen(tmp.c_str(), "w");
  if (!f) return;
  fprintf(f, "{\"state\":\"%s\",\"W\":%u,\"H\":%u,\"mult\":%d,\"baseFps\":%.1f,\"shownFps\":%.1f,\"npuMs\":%.2f,\"fused\":%d,\"resumeFps\":%.1f,\"emaFrameMs\":%.1f,\"emaCpuMs\":%.1f,\"emaGpuQMs\":%.1f,\"ts\":%lld}\n",
          state, W, H, mult, baseFps, shownFps, npuMs, fused ? 1 : 0, resumeFps,
          emaFrameMs, emaCpuMs, emaGpuQMs, (long long)time(nullptr));
  fclose(f);
  rename(tmp.c_str(), path.c_str());
}

static bool readLiveFgEnabled(const std::string& path, int* optGamemv = nullptr, int* optProf = nullptr, int* optJit = nullptr, int* optPace = nullptr, int* optMult = nullptr, int* optCap = nullptr, int* optHud = nullptr, int* optOneFrame = nullptr, int* optFgQuality = nullptr, int* optLowFpsGuard = nullptr, int* optTargetFps = nullptr) {
  FILE* f = fopen(path.c_str(), "r");
  if (!f) return false;
  bool on = false;
  char line[256];
  while (fgets(line, sizeof(line), f)) {
    char* p = line;
    while (*p == ' ' || *p == '\t') p++;
    if (strncmp(p, "fg=", 3) == 0) {
      on = (atoi(p + 3) != 0);
    } else if (strncmp(p, "npufg=", 6) == 0) {
      on = (atoi(p + 6) != 0);
    } else if (optGamemv && strncmp(p, "gamemv=", 7) == 0) {
      *optGamemv = (atoi(p + 7) != 0) ? 1 : 0;
    } else if (optProf && strncmp(p, "profile=", 8) == 0) {
      *optProf = (atoi(p + 8) != 0) ? 1 : 0;
    } else if (optJit && strncmp(p, "jit=", 4) == 0) {
      *optJit = (atoi(p + 4) != 0) ? 1 : 0;
    } else if (optPace && strncmp(p, "pacing=", 7) == 0) {
      *optPace = (atoi(p + 7) != 0) ? 1 : 0;
    } else if (optMult && (strncmp(p, "mult=", 5) == 0 || strncmp(p, "fg_mult=", 8) == 0)) {
      const char* v = (strncmp(p, "fg_mult=", 8) == 0) ? (p + 8) : (p + 5);
      if (strncmp(v, "auto", 4) == 0 || strncmp(v, "AUTO", 4) == 0) {
        *optMult = 0; // 0 = Auto 2x/3x adaptive multiplier
      } else {
        int m = atoi(v);
        *optMult = std::clamp(m, 2, 4);
      }
    } else if (optCap && strncmp(p, "cap=", 4) == 0) {
      int c = atoi(p + 4);
      *optCap = (c >= 20 && c <= 120) ? c : 0;
    } else if (optHud && strncmp(p, "hud=", 4) == 0) {
      *optHud = (atoi(p + 4) != 0) ? 1 : 0;
    } else if (optOneFrame && strncmp(p, "oneframe=", 9) == 0) {
      *optOneFrame = (atoi(p + 9) != 0) ? 1 : 0;
    } else if (optFgQuality && (strncmp(p, "fg_quality=", 11) == 0 || strncmp(p, "quality=", 8) == 0)) {
      const char* v = (strncmp(p, "fg_quality=", 11) == 0) ? (p + 11) : (p + 8);
      if (strncmp(v, "ultrafast", 9) == 0 || strncmp(v, "stacked", 7) == 0 || v[0] == '3') *optFgQuality = 3;
      else if (strncmp(v, "fast", 4) == 0 || strncmp(v, "eco", 3) == 0 || v[0] == '0') *optFgQuality = 0;
      else if (strncmp(v, "ultra", 5) == 0 || v[0] == '2') *optFgQuality = 2;
      else if (strncmp(v, "quality", 7) == 0 || strncmp(v, "rife", 4) == 0 || v[0] == '1') *optFgQuality = 1;
    } else if (optLowFpsGuard && strncmp(p, "lowfps_guard=", 13) == 0) {
      *optLowFpsGuard = (atoi(p + 13) != 0) ? 1 : 0;
    } else if (optTargetFps && strncmp(p, "target_fps=", 11) == 0) {
      int tf = atoi(p + 11);
      *optTargetFps = (tf == 60 || tf == 90 || tf == 120 || tf == 144) ? tf : ((tf >= 45 && tf <= 180) ? tf : 0);
    }
  }
  fclose(f);
  return on;
}

static bool pollLiveFg(FgSwapState* s, bool force) {
  if (!s->liveMode) return true;
  double now = now_ms();
  if (!force && (now - s->liveLastCheckMs) < 400.0) return s->wantActive;
  s->liveLastCheckMs = now;
  struct stat st{};
  if (stat(s->livePath.c_str(), &st) != 0) {
    if (s->liveHasStat || force) {
      s->liveHasStat = false;
      s->liveMtime = {0, 0};
      s->liveSize = -1;
      s->wantActive = false;
    }
    return s->wantActive;
  }
  if (force || !s->liveHasStat || st.st_mtim.tv_sec != s->liveMtime.tv_sec ||
      st.st_mtim.tv_nsec != s->liveMtime.tv_nsec || st.st_size != s->liveSize) {
    s->liveHasStat = true;
    s->liveMtime = st.st_mtim;
    s->liveSize = st.st_size;
    int gm = -1, pr = -1, jt = -1, pc = -1, ml = -1, cp = -1, hd = -1, of = -1, fq = -1, lg = -1, tf = -1;
    s->wantActive = readLiveFgEnabled(s->livePath, &gm, &pr, &jt, &pc, &ml, &cp, &hd, &of, &fq, &lg, &tf);
    if (fq >= 0) s->liveFgQuality = fq;
    if (tf >= 0 && tf != s->targetFps) {
      s->targetFps = tf;
      s->pllInit = false;
      LOGF("LIVE TARGET FPS = %d (%s)", s->targetFps, s->targetFps > 0 ? "Fractional PLL" : "Integer Mult");
    }
    if (lg >= 0) {
      bool newLg = (lg != 0);
      if (newLg != s->lowFpsGuardEnabled) {
        s->lowFpsGuardEnabled = newLg;
        LOGF("LIVE LOW-FPS GUARD = %d", (int)s->lowFpsGuardEnabled);
      }
    }
    if (gm >= 0) {
      s->gameMvEnabled = (gm != 0);
      if (s->d) { std::lock_guard<std::mutex> mlk(s->d->fgMeta.mu); s->d->fgMeta.enabled = s->gameMvEnabled; }
    }
    if (pr >= 0) s->profEnabled = (pr != 0);
    if (jt >= 0 && (jt != 0) != s->lowLatJit) {
      s->lowLatJit = (jt != 0);
      s->jitCtrlMs = 0.0;
      LOGF("LIVE REFLEX-JIT = %d", (int)s->lowLatJit);
    }
    if (pc >= 0) s->pacerEnabled = (s->use1Frame.load(std::memory_order_relaxed) || s->useHeldReal) && (pc != 0);
    if (ml == 0) {
      if (!s->autoMult) {
        s->autoMult = true;
        s->activeAutoMult = std::clamp(s->fgMult, 2, 3);
        s->fgMult = s->activeAutoMult;
        s->autoMultCondStartMs = 0.0;
        s->lastAutoMultSwitchMs = 0.0;
        s->autoMultPrePromoShownFps = 0.0;
        s->autoMultPromoCheckMs = 0.0;
        s->autoMultExtCapLock = false;
        LOGF("LIVE MULT = auto (2x/3x adaptive, starting at %dx)", s->fgMult);
      }
    } else if (ml >= 2) {
      s->autoMult = false;
      s->fgMult = std::clamp(ml, 2, 4);
      s->activeAutoMult = std::clamp(s->fgMult, 2, 3);
      s->autoMultPromoCheckMs = 0.0;
      s->autoMultExtCapLock = false;
    }
    if (hd >= 0 && (hd != 0) != s->hudGuardEnabled) {
      s->hudGuardEnabled = (hd != 0);
      s->hudMaskValid = false;
      LOGF("LIVE HUD GUARD = %d", (int)s->hudGuardEnabled);
    }
    if (of >= 0) s->live1FrameOpt = of;
    if (cp >= 0 && cp != s->baseFpsCap) {
      s->baseFpsCap = cp;
      s->lastCapWakeMs = 0.0;
      LOGF("LIVE BASE FPS CAP = %d (target shown: %d FPS)", cp, cp > 0 ? cp * s->fgMult : 0);
    }
    if (s->targetFps > 0 && s->baseFpsCap > 0) {
      /* Target FPS (Fractional PLL) and Base FPS Cap are mutually exclusive: never let both fight! */
      s->baseFpsCap = 0;
      s->lastCapWakeMs = 0.0;
      LOGF("LIVE BASE FPS CAP cleared (Target FPS %d active)", s->targetFps);
    }
    /* User touched live config -> clear low-FPS guard, auto-cap lock & retry backoff so new settings take effect immediately */
    s->autoMultExtCapLock = false;
    s->autoMultPromoCheckMs = 0.0;
    s->lowFpsBypass = false;
    s->lowFpsConsecSlow = 0;
    s->lowFpsConsecFast = 0;
    s->lowFpsBackoff = 0;
    s->lowFpsReTrips = 0;
    s->guardEmaMs = 33.3;
    s->rawBaseEmaMs = 33.3;
    s->lastBasePresMs = 0.0;
    s->retryBackoffMs = 2000.0;
    s->retryAfterMs = 0.0;
  }
  return s->wantActive;
}

static void gcRetiredMetaRings(DevData* d, bool forceAll);
static void destroyFgMetaRing(DevData* d);

static void teardownFgResources(DevData* d, FgSwapState* s) {
  if (!s) return;
  bool wasActive = s->active;
  bool hadRes = s->active || s->cmdPool || s->presCmdPool || s->dpool || s->s1.h || s->s3.h || s->fused.h ||
                s->histImg[0] || s->genImg[0] || s->worker.joinable() || s->pacer.joinable() ||
                s->presThread.joinable() || s->outThread.joinable();
  if (wasActive && d) {
    std::lock_guard<std::mutex> mlk(d->fgMeta.mu);
    if (d->fgMeta.activeSwaps > 0) {
      d->fgMeta.activeSwaps--;
      gFgActive.fetch_sub(1, std::memory_order_release);
    }
  }
  drainPresenter(s);
  if (s->presThread.joinable()) {
    { std::lock_guard<std::mutex> lk(s->presMu); s->presStop = true; }
    s->presCv.notify_all();
    s->presThread.join();
  }
  if (s->outThread.joinable()) {
    { std::lock_guard<std::mutex> lk(s->outMu); s->outStop = true; s->outFlushNow = true; }
    s->outCv.notify_all();
    s->outThread.join();
  }
  flushPacer(s);
  if (s->pacer.joinable()) {
    { std::lock_guard<std::mutex> lk(s->pcMu); s->pcStop = true; }
    s->pcCv.notify_all();
    s->pacer.join();
  }
  if (s->worker.joinable()) {
    { std::lock_guard<std::mutex> lk(s->wMu); s->wStop = true; }
    s->wCv.notify_all();
    s->worker.join();
  }
  { std::lock_guard<std::mutex> lk(s->hMu); s->hStop = true; }
  s->hCv.notify_all();
  for (int i = 0; i < 3; i++) if (s->helpers[i].joinable()) s->helpers[i].join();
  if (hadRes && d && d->devWaitIdle) {
    AllQueuesLock qlk(d);
    d->devWaitIdle(d->dev);
  }
  if (d) {
    std::lock_guard<std::mutex> mlk(d->fgMeta.mu);
    if (d->fgMeta.activeSwaps <= 0 && (d->fgMeta.ringReady || !d->fgMeta.retired.empty())) {
      destroyFgMetaRing(d);
    } else {
      gcRetiredMetaRings(d, true);
    }
  }
  if (s->heldRealIdx != UINT32_MAX && d && s->presentQ) {
    uint32_t hi = s->heldRealIdx;
    s->heldRealIdx = UINT32_MAX;
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, nullptr, 0, nullptr, 1, &s->sc, &hi, nullptr};
    std::lock_guard<std::mutex> qlk(d->queueMutexFor(s->presentQ));
    d->queuePresent(s->presentQ, &pi);
  }
  if (s->genFrames > 0) {
    double dt = (now_ms() - s->tFirst) / 1000.0;
    double realDen = (double)std::max<uint64_t>(1, s->realFrames);
    LOGF("Closed FSR4-MLFG: real=%llu gen=%llu gm=%llu cuts=%llu total=%llu over %.2fs (%.1f shown FPS) | avg wait=%.2fms cpu=%.2fms s1=%.2fms bridge=%.2fms(%s) s3=%.2fms hold=%.1fms 1f=%d copy=%d",
         (unsigned long long)s->realFrames, (unsigned long long)s->genFrames, (unsigned long long)s->gameMvFrames, (unsigned long long)s->sceneCuts,
         (unsigned long long)(s->realFrames + s->genFrames), dt,
         dt > 0.01 ? (s->realFrames + s->genFrames) / dt : 0.0,
         s->sumWaitNpu / realDen, s->sumCpu / realDen,
         s->sumS1 / s->genFrames, s->sumBridge / s->genFrames,
         (s->gpuBridgeGm && s->gameMvFrames > 0) ? "gpu-gm" : (s->gpuBridge ? "gpu" : "cpu"),
         s->sumS3 / s->genFrames, s->holdCnt > 0 ? (s->sumHoldMs / s->holdCnt) : 0.0, (int)s->use1Frame.load(std::memory_order_relaxed), (int)s->canCopy);
  }
  for (int i = 0; i < 2; i++) {
    if (s->semPackDone[i]) { d->destroySem(d->dev, s->semPackDone[i], nullptr); s->semPackDone[i] = VK_NULL_HANDLE; }
    if (s->semAcq[i]) { d->destroySem(d->dev, s->semAcq[i], nullptr); s->semAcq[i] = VK_NULL_HANDLE; }
    if (s->semAcq2[i]) { d->destroySem(d->dev, s->semAcq2[i], nullptr); s->semAcq2[i] = VK_NULL_HANDLE; }
    if (s->semGen[i]) { d->destroySem(d->dev, s->semGen[i], nullptr); s->semGen[i] = VK_NULL_HANDLE; }
    if (s->semGen2[i]) { d->destroySem(d->dev, s->semGen2[i], nullptr); s->semGen2[i] = VK_NULL_HANDLE; }
    if (s->fenceWarp[i]) { d->destroyFence(d->dev, s->fenceWarp[i], nullptr); s->fenceWarp[i] = VK_NULL_HANDLE; }
    s->warpInFlight[i] = false;
    s->cbWarp[i] = VK_NULL_HANDLE;
    s->cbPresWarp[i] = VK_NULL_HANDLE;
  }
  for (int i = 0; i < 3; i++) {
    if (s->semReal[i]) { d->destroySem(d->dev, s->semReal[i], nullptr); s->semReal[i] = VK_NULL_HANDLE; }
  }
  if (s->presCmdPool) { d->destroyCmdPool(d->dev, s->presCmdPool, nullptr); s->presCmdPool = VK_NULL_HANDLE; }
  if (s->fenceBridge) { d->destroyFence(d->dev, s->fenceBridge, nullptr); s->fenceBridge = VK_NULL_HANDLE; }
  if (s->bridgeCmdPool) { d->destroyCmdPool(d->dev, s->bridgeCmdPool, nullptr); s->bridgeCmdPool = VK_NULL_HANDLE; }
  s->cbBridge = VK_NULL_HANDLE;
  if (s->cutPtr && s->cutMem) { d->unmapMem(d->dev, s->cutMem); s->cutPtr = nullptr; }
  if (s->cutBuf) { d->destroyBuffer(d->dev, s->cutBuf, nullptr); s->cutBuf = VK_NULL_HANDLE; }
  if (s->cutMem) { d->freeMem(d->dev, s->cutMem, nullptr); s->cutMem = VK_NULL_HANDLE; }
  for (int i = 0; i < 3; i++) {
    if (s->fencePack[i]) { d->destroyFence(d->dev, s->fencePack[i], nullptr); s->fencePack[i] = VK_NULL_HANDLE; }
    s->cbPack[i] = VK_NULL_HANDLE;
    s->packInFlight[i] = false;
    s->packSubmitMs[i] = 0.0;
    s->packTsValid[i] = false;
  }
  if (s->qpool && d->destroyQueryPool) { d->destroyQueryPool(d->dev, s->qpool, nullptr); s->qpool = VK_NULL_HANDLE; }
  s->warpTsValid[0] = s->warpTsValid[1] = false;
  s->tPackCnt = s->tWarpCnt = 0;
  s->tPackTot = s->tPackCopy = s->tPackQrgb = s->tPackDec = s->tPackFgmv = s->tPackS1 = 0;
  s->tWarpTot = s->tWarpSh = s->tWarpGenCp = s->tWarpHistCp = 0;
  s->sumBrCopy = s->sumBrNeon = s->sumJitSleep = 0; s->jitCnt = 0;
  if (s->cmdPool) { d->destroyCmdPool(d->dev, s->cmdPool, nullptr); s->cmdPool = VK_NULL_HANDLE; }
  if (s->pPackS1) { d->destroyPipe(d->dev, s->pPackS1, nullptr); s->pPackS1 = VK_NULL_HANDLE; }
  if (s->pPackFused) { d->destroyPipe(d->dev, s->pPackFused, nullptr); s->pPackFused = VK_NULL_HANDLE; }
  if (s->pPackRife) { d->destroyPipe(d->dev, s->pPackRife, nullptr); s->pPackRife = VK_NULL_HANDLE; }
  if (s->pPackRifeSmall) { d->destroyPipe(d->dev, s->pPackRifeSmall, nullptr); s->pPackRifeSmall = VK_NULL_HANDLE; }
  if (s->pPackQrgb) { d->destroyPipe(d->dev, s->pPackQrgb, nullptr); s->pPackQrgb = VK_NULL_HANDLE; }
  if (s->pBridge) { d->destroyPipe(d->dev, s->pBridge, nullptr); s->pBridge = VK_NULL_HANDLE; }
  if (s->pBridgeGm) { d->destroyPipe(d->dev, s->pBridgeGm, nullptr); s->pBridgeGm = VK_NULL_HANDLE; }
  if (s->pDecS1) { d->destroyPipe(d->dev, s->pDecS1, nullptr); s->pDecS1 = VK_NULL_HANDLE; }
  if (s->pDecS1Splat) { d->destroyPipe(d->dev, s->pDecS1Splat, nullptr); s->pDecS1Splat = VK_NULL_HANDLE; }
  if (s->pDecS3) { d->destroyPipe(d->dev, s->pDecS3, nullptr); s->pDecS3 = VK_NULL_HANDLE; }
  if (s->pDecRife) { d->destroyPipe(d->dev, s->pDecRife, nullptr); s->pDecRife = VK_NULL_HANDLE; }
  if (s->pSplatFlow) { d->destroyPipe(d->dev, s->pSplatFlow, nullptr); s->pSplatFlow = VK_NULL_HANDLE; }
  VkPipeline origWarp = s->pWarp;
  s->pWarp = VK_NULL_HANDLE;
  bool origWarpFreed = false;
  for (int m = 0; m < 32; m++) {
    VkPipeline pw = s->pWarpSpec[m].exchange(VK_NULL_HANDLE, std::memory_order_acq_rel);
    if (pw) {
      if (pw == origWarp) origWarpFreed = true;
      d->destroyPipe(d->dev, pw, nullptr);
    }
  }
  if (origWarp && !origWarpFreed) d->destroyPipe(d->dev, origWarp, nullptr);
  if (s->smWarp) { d->destroyShaderModule(d->dev, s->smWarp, nullptr); s->smWarp = VK_NULL_HANDLE; }
  if (s->pFgMv) { d->destroyPipe(d->dev, s->pFgMv, nullptr); s->pFgMv = VK_NULL_HANDLE; }
  for (int m = 0; m < 6; m++) {
    if (s->pFgMv64Mode[m]) { d->destroyPipe(d->dev, s->pFgMv64Mode[m], nullptr); s->pFgMv64Mode[m] = VK_NULL_HANDLE; }
  }
  if (s->pFgMv64Jfa) { d->destroyPipe(d->dev, s->pFgMv64Jfa, nullptr); s->pFgMv64Jfa = VK_NULL_HANDLE; }
  if (s->plPackS1) { d->destroyPl(d->dev, s->plPackS1, nullptr); s->plPackS1 = VK_NULL_HANDLE; }
  if (s->plPackRife) { d->destroyPl(d->dev, s->plPackRife, nullptr); s->plPackRife = VK_NULL_HANDLE; }
  if (s->plPackQrgb) { d->destroyPl(d->dev, s->plPackQrgb, nullptr); s->plPackQrgb = VK_NULL_HANDLE; }
  if (s->plBridge) { d->destroyPl(d->dev, s->plBridge, nullptr); s->plBridge = VK_NULL_HANDLE; }
  if (s->plBridgeGm) { d->destroyPl(d->dev, s->plBridgeGm, nullptr); s->plBridgeGm = VK_NULL_HANDLE; }
  if (s->plDecS1) { d->destroyPl(d->dev, s->plDecS1, nullptr); s->plDecS1 = VK_NULL_HANDLE; }
  if (s->plDecS3) { d->destroyPl(d->dev, s->plDecS3, nullptr); s->plDecS3 = VK_NULL_HANDLE; }
  if (s->plDecRife) { d->destroyPl(d->dev, s->plDecRife, nullptr); s->plDecRife = VK_NULL_HANDLE; }
  if (s->plSplatFlow) { d->destroyPl(d->dev, s->plSplatFlow, nullptr); s->plSplatFlow = VK_NULL_HANDLE; }
  if (s->plWarp) { d->destroyPl(d->dev, s->plWarp, nullptr); s->plWarp = VK_NULL_HANDLE; }
  if (s->plFgMv) { d->destroyPl(d->dev, s->plFgMv, nullptr); s->plFgMv = VK_NULL_HANDLE; }
  if (s->dslPackS1) { d->destroyDsl(d->dev, s->dslPackS1, nullptr); s->dslPackS1 = VK_NULL_HANDLE; }
  if (s->dslPackRife) { d->destroyDsl(d->dev, s->dslPackRife, nullptr); s->dslPackRife = VK_NULL_HANDLE; }
  if (s->dslPackQrgb) { d->destroyDsl(d->dev, s->dslPackQrgb, nullptr); s->dslPackQrgb = VK_NULL_HANDLE; }
  if (s->dslBridge) { d->destroyDsl(d->dev, s->dslBridge, nullptr); s->dslBridge = VK_NULL_HANDLE; }
  if (s->dslBridgeGm) { d->destroyDsl(d->dev, s->dslBridgeGm, nullptr); s->dslBridgeGm = VK_NULL_HANDLE; }
  if (s->dslDecS1) { d->destroyDsl(d->dev, s->dslDecS1, nullptr); s->dslDecS1 = VK_NULL_HANDLE; }
  if (s->dslDecS3) { d->destroyDsl(d->dev, s->dslDecS3, nullptr); s->dslDecS3 = VK_NULL_HANDLE; }
  if (s->dslDecRife) { d->destroyDsl(d->dev, s->dslDecRife, nullptr); s->dslDecRife = VK_NULL_HANDLE; }
  if (s->dslSplatFlow) { d->destroyDsl(d->dev, s->dslSplatFlow, nullptr); s->dslSplatFlow = VK_NULL_HANDLE; }
  if (s->dslWarp) { d->destroyDsl(d->dev, s->dslWarp, nullptr); s->dslWarp = VK_NULL_HANDLE; }
  if (s->dslFgMv) { d->destroyDsl(d->dev, s->dslFgMv, nullptr); s->dslFgMv = VK_NULL_HANDLE; }
  for (VkImageView v : s->realViews) {
    if (v) d->destroyImageView(d->dev, v, nullptr);
  }
  s->realViews.clear();
  for (int i = 0; i < 4; i++) {
    for (int p = 0; p < 2; p++) {
      s->dsWarpDir[i][p].clear();
      s->dsWarpGmDir[i][p].clear();
      s->dsWarpGmSubDir[i][p].clear();
      s->dsFgMvSub[i][p] = VK_NULL_HANDLE;
      s->dsWarpGmSub[i][p] = VK_NULL_HANDLE;
    }
  }
  s->dsDecS3Cross[0] = s->dsDecS3Cross[1] = VK_NULL_HANDLE;
  s->canDirectWarp = false;
  s->useDedicatedWarpQ = false;
  s->warpQCanPresent = false;
  if (s->dpool) { d->destroyDescPool(d->dev, s->dpool, nullptr); s->dpool = VK_NULL_HANDLE; }
  if (s->samp) { d->destroySampler(d->dev, s->samp, nullptr); s->samp = VK_NULL_HANDLE; }
  if (s->sampNear) { d->destroySampler(d->dev, s->sampNear, nullptr); s->sampNear = VK_NULL_HANDLE; }
  if (s->dummyValView) { d->destroyImageView(d->dev, s->dummyValView, nullptr); s->dummyValView = VK_NULL_HANDLE; }
  if (s->dummyValImg) { d->destroyImage(d->dev, s->dummyValImg, nullptr); s->dummyValImg = VK_NULL_HANDLE; }
  if (s->dummyValMem) { d->freeMem(d->dev, s->dummyValMem, nullptr); s->dummyValMem = VK_NULL_HANDLE; }
  s->dummyValInit = false;
  if (s->splCpuPtr && s->splCpuMem) { d->unmapMem(d->dev, s->splCpuMem); s->splCpuPtr = nullptr; }
  if (s->splCpuBuf) { d->destroyBuffer(d->dev, s->splCpuBuf, nullptr); s->splCpuBuf = VK_NULL_HANDLE; }
  if (s->splCpuMem) { d->freeMem(d->dev, s->splCpuMem, nullptr); s->splCpuMem = VK_NULL_HANDLE; }
  if (s->mvWorkBuf) { d->destroyBuffer(d->dev, s->mvWorkBuf, nullptr); s->mvWorkBuf = VK_NULL_HANDLE; }
  if (s->mvWorkMem) { d->freeMem(d->dev, s->mvWorkMem, nullptr); s->mvWorkMem = VK_NULL_HANDLE; }
  if (s->splatWorkBuf) { d->destroyBuffer(d->dev, s->splatWorkBuf, nullptr); s->splatWorkBuf = VK_NULL_HANDLE; }
  if (s->splatWorkMem) { d->freeMem(d->dev, s->splatWorkMem, nullptr); s->splatWorkMem = VK_NULL_HANDLE; }
  if (s->flowRawView) { d->destroyImageView(d->dev, s->flowRawView, nullptr); s->flowRawView = VK_NULL_HANDLE; }
  if (s->flowRawImg) { d->destroyImage(d->dev, s->flowRawImg, nullptr); s->flowRawImg = VK_NULL_HANDLE; }
  if (s->flowRawMem) { d->freeMem(d->dev, s->flowRawMem, nullptr); s->flowRawMem = VK_NULL_HANDLE; }
  for (int i = 0; i < 2; i++) {
    if (s->genView[i]) { d->destroyImageView(d->dev, s->genView[i], nullptr); s->genView[i] = VK_NULL_HANDLE; }
    if (s->genImg[i]) { d->destroyImage(d->dev, s->genImg[i], nullptr); s->genImg[i] = VK_NULL_HANDLE; }
    if (s->genMem[i]) { d->freeMem(d->dev, s->genMem[i], nullptr); s->genMem[i] = VK_NULL_HANDLE; }
    if (s->flowView[i]) { d->destroyImageView(d->dev, s->flowView[i], nullptr); s->flowView[i] = VK_NULL_HANDLE; }
    if (s->flowImg[i]) { d->destroyImage(d->dev, s->flowImg[i], nullptr); s->flowImg[i] = VK_NULL_HANDLE; }
    if (s->flowMem[i]) { d->freeMem(d->dev, s->flowMem[i], nullptr); s->flowMem[i] = VK_NULL_HANDLE; }
    if (s->splatOccView[i]) { d->destroyImageView(d->dev, s->splatOccView[i], nullptr); s->splatOccView[i] = VK_NULL_HANDLE; }
    if (s->splatOccImg[i]) { d->destroyImage(d->dev, s->splatOccImg[i], nullptr); s->splatOccImg[i] = VK_NULL_HANDLE; }
    if (s->splatOccMem[i]) { d->freeMem(d->dev, s->splatOccMem[i], nullptr); s->splatOccMem[i] = VK_NULL_HANDLE; }
    if (s->weightsView[i]) { d->destroyImageView(d->dev, s->weightsView[i], nullptr); s->weightsView[i] = VK_NULL_HANDLE; }
    if (s->weightsImg[i]) { d->destroyImage(d->dev, s->weightsImg[i], nullptr); s->weightsImg[i] = VK_NULL_HANDLE; }
    if (s->weightsMem[i]) { d->freeMem(d->dev, s->weightsMem[i], nullptr); s->weightsMem[i] = VK_NULL_HANDLE; }
    if (s->weightsFusedView[i]) { d->destroyImageView(d->dev, s->weightsFusedView[i], nullptr); s->weightsFusedView[i] = VK_NULL_HANDLE; }
    if (s->weightsFusedImg[i]) { d->destroyImage(d->dev, s->weightsFusedImg[i], nullptr); s->weightsFusedImg[i] = VK_NULL_HANDLE; }
    if (s->weightsFusedMem[i]) { d->freeMem(d->dev, s->weightsFusedMem[i], nullptr); s->weightsFusedMem[i] = VK_NULL_HANDLE; }
    if (s->hudMaskView[i]) { d->destroyImageView(d->dev, s->hudMaskView[i], nullptr); s->hudMaskView[i] = VK_NULL_HANDLE; }
    if (s->hudMaskImg[i]) { d->destroyImage(d->dev, s->hudMaskImg[i], nullptr); s->hudMaskImg[i] = VK_NULL_HANDLE; }
    if (s->hudMaskMem[i]) { d->freeMem(d->dev, s->hudMaskMem[i], nullptr); s->hudMaskMem[i] = VK_NULL_HANDLE; }
    if (s->gameMvSlotView[i]) { d->destroyImageView(d->dev, s->gameMvSlotView[i], nullptr); s->gameMvSlotView[i] = VK_NULL_HANDLE; }
    if (s->gameMvSlotImg[i]) { d->destroyImage(d->dev, s->gameMvSlotImg[i], nullptr); s->gameMvSlotImg[i] = VK_NULL_HANDLE; }
    if (s->gameMvSlotMem[i]) { d->freeMem(d->dev, s->gameMvSlotMem[i], nullptr); s->gameMvSlotMem[i] = VK_NULL_HANDLE; }
    if (s->gameValSlotView[i]) { d->destroyImageView(d->dev, s->gameValSlotView[i], nullptr); s->gameValSlotView[i] = VK_NULL_HANDLE; }
    if (s->gameValSlotImg[i]) { d->destroyImage(d->dev, s->gameValSlotImg[i], nullptr); s->gameValSlotImg[i] = VK_NULL_HANDLE; }
    if (s->gameValSlotMem[i]) { d->freeMem(d->dev, s->gameValSlotMem[i], nullptr); s->gameValSlotMem[i] = VK_NULL_HANDLE; }
  }
  s->hudMaskInit = false;
  s->hudMaskValid = false;
  s->splatOccInit = false;
  s->useSplatFlow = false;
  s->flowInit = false;
  s->flowValid = false;
  for (int i = 0; i < 4; i++) {
    for (int sub = 0; sub < 2; sub++) {
      if (s->gameMvSubView[i][sub]) { d->destroyImageView(d->dev, s->gameMvSubView[i][sub], nullptr); s->gameMvSubView[i][sub] = VK_NULL_HANDLE; }
      if (s->gameMvSubImg[i][sub]) { d->destroyImage(d->dev, s->gameMvSubImg[i][sub], nullptr); s->gameMvSubImg[i][sub] = VK_NULL_HANDLE; }
      if (s->gameMvSubMem[i][sub]) { d->freeMem(d->dev, s->gameMvSubMem[i][sub], nullptr); s->gameMvSubMem[i][sub] = VK_NULL_HANDLE; }
      if (s->gameValSubView[i][sub]) { d->destroyImageView(d->dev, s->gameValSubView[i][sub], nullptr); s->gameValSubView[i][sub] = VK_NULL_HANDLE; }
      if (s->gameValSubImg[i][sub]) { d->destroyImage(d->dev, s->gameValSubImg[i][sub], nullptr); s->gameValSubImg[i][sub] = VK_NULL_HANDLE; }
      if (s->gameValSubMem[i][sub]) { d->freeMem(d->dev, s->gameValSubMem[i][sub], nullptr); s->gameValSubMem[i][sub] = VK_NULL_HANDLE; }
    }
    if (s->gameMvView[i]) { d->destroyImageView(d->dev, s->gameMvView[i], nullptr); s->gameMvView[i] = VK_NULL_HANDLE; }
    if (s->gameMvImg[i]) { d->destroyImage(d->dev, s->gameMvImg[i], nullptr); s->gameMvImg[i] = VK_NULL_HANDLE; }
    if (s->gameMvMem[i]) { d->freeMem(d->dev, s->gameMvMem[i], nullptr); s->gameMvMem[i] = VK_NULL_HANDLE; }
    if (s->gameValView[i]) { d->destroyImageView(d->dev, s->gameValView[i], nullptr); s->gameValView[i] = VK_NULL_HANDLE; }
    if (s->gameValImg[i]) { d->destroyImage(d->dev, s->gameValImg[i], nullptr); s->gameValImg[i] = VK_NULL_HANDLE; }
    if (s->gameValMem[i]) { d->freeMem(d->dev, s->gameValMem[i], nullptr); s->gameValMem[i] = VK_NULL_HANDLE; }
    if (s->qRgbPtr[i] && s->qRgbMem[i]) { d->unmapMem(d->dev, s->qRgbMem[i]); s->qRgbPtr[i] = nullptr; }
    if (s->qRgbBuf[i]) { d->destroyBuffer(d->dev, s->qRgbBuf[i], nullptr); s->qRgbBuf[i] = VK_NULL_HANDLE; }
    if (s->qRgbMem[i]) { d->freeMem(d->dev, s->qRgbMem[i], nullptr); s->qRgbMem[i] = VK_NULL_HANDLE; }
    if (s->histView[i]) { d->destroyImageView(d->dev, s->histView[i], nullptr); s->histView[i] = VK_NULL_HANDLE; }
    if (s->histImg[i]) { d->destroyImage(d->dev, s->histImg[i], nullptr); s->histImg[i] = VK_NULL_HANDLE; }
    if (s->histMem[i]) { d->freeMem(d->dev, s->histMem[i], nullptr); s->histMem[i] = VK_NULL_HANDLE; }
    if (s->lumaPyrView[i]) { d->destroyImageView(d->dev, s->lumaPyrView[i], nullptr); s->lumaPyrView[i] = VK_NULL_HANDLE; }
    if (s->lumaPyrImg[i]) { d->destroyImage(d->dev, s->lumaPyrImg[i], nullptr); s->lumaPyrImg[i] = VK_NULL_HANDLE; }
    if (s->lumaPyrMem[i]) { d->freeMem(d->dev, s->lumaPyrMem[i], nullptr); s->lumaPyrMem[i] = VK_NULL_HANDLE; }
    if (s->histSmallView[i]) { d->destroyImageView(d->dev, s->histSmallView[i], nullptr); s->histSmallView[i] = VK_NULL_HANDLE; }
    if (s->histSmallImg[i]) { d->destroyImage(d->dev, s->histSmallImg[i], nullptr); s->histSmallImg[i] = VK_NULL_HANDLE; }
    if (s->histSmallMem[i]) { d->freeMem(d->dev, s->histSmallMem[i], nullptr); s->histSmallMem[i] = VK_NULL_HANDLE; }
    s->histInit[i] = false;
    s->histSmallValid[i] = false;
    s->lumaPyrValid[i] = false;
    s->qRgbValid[i] = false;
    std::vector<uint32_t>().swap(s->qCpu[i]);
  }
  std::vector<float>().swap(s->flowCpu);
  std::vector<uint32_t>().swap(s->splCpuCopy);
  s->lumaPyrInit = false;
  s->histSmallInit = false;
  s->gameMvResReady = false;
  s->gameMvSubResReady = false;
  destroyNpuConn(d, &s->s1);
  destroyNpuConn(d, &s->s3);
  destroyNpuConn(d, &s->fused);
  s->hasFusedNpu = false;
  s->fusedFlowIdx = s->fusedWtIdx = s->fusedCutIdx = -1;
  s->fusedS1W = 240; s->fusedS1H = 135; s->fusedIsU8 = false; s->fusedIsRife = false; s->fusedIsRife415 = false;
  s->activeStacked224 = false;
  s->npuConsecFails = 0;
  s->npuReconnectNeeded.store(false, std::memory_order_release);
  s->presWantGen.store(false, std::memory_order_release);
  s->pllInit = false;
  s->fusedSockName.clear();
  s->useMv64 = false;
  s->useHeldReal = false;
  s->heldRealIdx = UINT32_MAX;
  s->pcStop = false; s->pcFlushNow = false; s->pcCnt = 0;
  s->use1Frame.store(false, std::memory_order_release); s->needSeedHist = false;
  s->appliedLive1FrameOpt = -1; s->activeFused4x = false;
  s->presStop = false; s->presBusy = false; s->presHead = 0; s->presCnt = 0;
  s->presSlotBusy[0] = s->presSlotBusy[1] = s->presSlotBusy[2] = false;
  s->packRingDepth = 2;
  s->outStop = false; s->outBusy = false; s->outFlushNow = false;
  s->outSlotBusy[0] = s->outSlotBusy[1] = false;
  s->subOutHead = 0; s->subOutCnt = 0; s->subOutParity = 0; s->presentSeq = 0;
  s->nextSlotTargetNs = 0; s->lastTargetVbNs = 0;
  s->vrrDetected = false; s->vrrEnvForced = false; s->vrrDevCnt = 0; s->vrrGridCnt = 0;
  s->vrrNativeRefreshInterval = false;
  s->prevDtVrrNs = 0; s->inLfcZone = false; s->lfcDipStartMs = 0.0; s->lfcExitStartMs = 0.0;
  s->autoMultCondStartMs = 0.0; s->lastAutoMultSwitchMs = 0.0;
  s->loggedReflexSkip = false;
  s->lastSubmittedPid.store(0, std::memory_order_relaxed);
  s->lastSubmittedPid2.store(0, std::memory_order_relaxed);
  s->lastPresErr.store((int)VK_SUCCESS, std::memory_order_relaxed);
  s->swapchainInvalid.store(false, std::memory_order_relaxed);
  s->sumHoldMs = 0.0; s->holdCnt = 0; s->sumFgHoldMs = 0.0; s->fgHoldCnt = 0; s->sumGenHoldMs = 0.0; s->genHoldCnt = 0; s->sumPresWait = 0.0;
  s->emaWarpMs = 1.5; s->warpSubmitMs[0] = s->warpSubmitMs[1] = 0.0;
  s->frameAppWaitMs.store(0.0, std::memory_order_relaxed);
  s->prevPresentedLayerPid2 = 0; s->lastScanoutNs = 0; s->loggedPid2Scanout = false;
  s->standbyStatusWritten = false;
  s->ddPValid = false; s->lastGmRW = 0; s->lastGmRH = 0; s->lastGmMvW = 0; s->lastGmMvH = 0; s->lastGmRev = -1; s->lastGmFlip = -1;
  s->useS3_320 = false; s->s3W = 480; s->s3H = 270; s->s3HPad = 272;
  s->lazyS3Sock.clear(); s->lazyS3RetryAfterMs = 0.0; s->lazyS3BackoffMs = 2000.0; s->lazyS3FailCount = 0;
  s->active = false;
  s->canCopy = false;
  s->canCopyGen = false;
  s->swapRB = 0;
  s->swapRBGen = 0;
  s->isHdrFloat = 0;
  s->useHdrWarp = false;
  s->use10BitWarp = false;
  s->lastPresEntryMs = 0.0;
  s->lastPresExitMs = 0.0;
  s->lastJitSleptMs = 0.0;
  s->emaFrameMs = 16.67; s->rawBaseEmaMs = 16.67; s->guardEmaMs = 16.67; s->lastBasePresMs = 0.0;
  s->prevCpuMs = 8.0; s->cpuJitterEma = 0.5; s->jitBackoffBumpMs = 0.0;
  s->packSubmitMs[0] = s->packSubmitMs[1] = s->packSubmitMs[2] = 0.0;
  for (int i = 0; i < 4; i++) s->submitRing[i] = {};
  s->frameSeq = 0;
  s->wLastCushionMs = 0.0; s->wHasCushion = false;
  s->wLastGpuQueueMs = 0.0;
  s->wLastGpuDoneMs = 0.0;
  s->emaGpuQueueMs = 0.0;
  s->jitCtrlMs = 0.0;
  s->sumGpuQueue = 0.0;
  s->qRgbNeedInval = false;
  s->qRgbIsCached = false;
  s->splCpuNeedInval = false;
  s->splCpuIsCached = false;
  s->lastCopiedSlot = -1;
  s->wStop = false; s->wPending = false; s->wDone = false; s->wNeedFenceWait = false;
  s->wHasGameMv = false; s->wSkipS1 = false; s->wGpuBridgeGmDone = false; s->wForceCut = false;
  s->wLastCut = false; s->wLastHasGameMv = false; s->wLastSkipS1 = false; s->wLastRc = 0;
  s->hStop = false; s->hGen = 0; s->hDoneCount = 0;
  s->realFrames = 0; s->genFrames = 0; s->sceneCuts = 0; s->gameMvFrames = 0;
  s->deadGameMvConsec = 0; s->deadGameMvCooldown = 0; s->deadGameMvFallbacks = 0;
  s->displayTimingActive = false; s->presentTimingActive = false;
  s->refreshDurationNs = 0; s->refreshIntervalNs = 0; s->ptTimeDomainId = 0; s->ptDomainIsMonotonic = false; s->ptAutoPid2 = 0;
  s->fixedRefreshConfirmed = false;
  s->obsRefreshNs = 0;
  s->obsWinCnt = 0; s->obsWinIdx = 0; s->obsHigherCnt = 0;
  s->nextDtPresentId = 1; s->lastActualPresentNs = 0; s->lastTargetPresentNs = 0;
  s->curSlot = 0; s->parity = 0; s->pendingPair = -1;
  s->sumWaitNpu = s->sumCpu = s->sumS1 = s->sumBridge = s->sumS3 = s->sumPres = s->sumAcq = 0.0;
  s->tFirst = 0.0;
}

static void destroyFgState(DevData* d, FgSwapState* s) {
  if (!s) return;
  teardownFgResources(d, s);
}

static void mkCompPipe(DevData* d, const unsigned int* spv, size_t bytes, VkPipelineLayout pl, VkPipeline* out,
                       const VkSpecializationInfo* spec = nullptr, bool allowVarySg = true) {
  VkShaderModule sm = VK_NULL_HANDLE;
  VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, bytes, spv};
  d->createShaderModule(d->dev, &smci, nullptr, &sm);
  VkPipelineShaderStageCreateFlags sFlags = (allowVarySg && d->hasSubgroupSizeControl)
      ? (VkPipelineShaderStageCreateFlags)VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT : 0u;
  VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                                 {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, sFlags, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", spec}, pl, VK_NULL_HANDLE, -1};
  d->createCompPipes(d->dev, d->pipeCache.handle, 1, &cp, nullptr, out);
  d->destroyShaderModule(d->dev, sm, nullptr);
}

static bool ensureGameMvAllocated(DevData* d, FgSwapState* s, bool needSub) {
  if (!d || !s) return false;
  const uint64_t kPix = (uint64_t)s->mvW * (uint64_t)s->mvH;
  auto align256 = [](uint64_t x) { return (x + 255ULL) & ~255ULL; };
  uint64_t mvOff[11]{};
  uint64_t mvSz32[11] = {
    kPix * 8, kPix * 4, kPix * 4, kPix * 4, kPix * 4,
    kPix * 8, kPix * 8, kPix * 4, kPix * 4, kPix * 4, kPix * 4
  };
  /* FrameGen 2.4: FP16 packed dmv/fA/fB (uint via packHalf2x16) -> 4B/pix instead of 8B/pix (-50% SSBO traffic & VRAM!) */
  uint64_t mvSz64[11] = {
    kPix * 4, kPix * 4, kPix * 4, kPix * 8, kPix * 8,
    kPix * 4, kPix * 4, kPix * 4, kPix * 4, 0, 0
  };
  int mvWorkCnt = s->useMv64 ? 9 : 11;
  uint64_t* mvSz = s->useMv64 ? mvSz64 : mvSz32;
  uint64_t mvTot = 0;
  for (int k = 0; k < mvWorkCnt; k++) { mvOff[k] = mvTot; mvTot += align256(mvSz[k]); }

  bool didCompile = false;
  if (!s->gameMvResReady) {
    for (int i = 0; i < 4; i++) {
      if (!createImg2D(d, s->mvW, s->mvH, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
                       0, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                       &s->gameMvImg[i], &s->gameMvMem[i], &s->gameMvView[i])) return false;
      if (!createImg2D(d, s->mvW, s->mvH, VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_UNORM,
                       0, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                       &s->gameValImg[i], &s->gameValMem[i], &s->gameValView[i])) return false;
    }
    VkBufferCreateInfo wbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, mvTot,
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    if (d->createBuffer(d->dev, &wbci, nullptr, &s->mvWorkBuf) != VK_SUCCESS) return false;
    VkMemoryRequirements wmr{}; d->getBufMemReq(d->dev, s->mvWorkBuf, &wmr);
    VkMemoryAllocateInfo wmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, wmr.size,
                              findMem(d->mp, wmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    if (d->allocMem(d->dev, &wmai, nullptr, &s->mvWorkMem) != VK_SUCCESS) return false;
    d->bindBufMem(d->dev, s->mvWorkBuf, s->mvWorkMem, 0);

    if (!s->gpuBridgeGm) {
      uint64_t splBytes = kPix * 16ULL;
      VkBufferCreateInfo sbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, splBytes,
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
      if (d->createBuffer(d->dev, &sbci, nullptr, &s->splCpuBuf) != VK_SUCCESS) return false;
      VkMemoryRequirements smr{}; d->getBufMemReq(d->dev, s->splCpuBuf, &smr);
      VkMemoryAllocateInfo smai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, smr.size,
                                findHostCachedMem(d->mp, smr.memoryTypeBits, &s->splCpuNeedInval, &s->splCpuIsCached)};
      if (d->allocMem(d->dev, &smai, nullptr, &s->splCpuMem) != VK_SUCCESS) return false;
      d->bindBufMem(d->dev, s->splCpuBuf, s->splCpuMem, 0);
      void* sp = nullptr;
      if (d->mapMem(d->dev, s->splCpuMem, 0, splBytes, 0, &sp) != VK_SUCCESS) return false;
      s->splCpuPtr = (uint32_t*)sp;
      s->splCpuCopy.resize(kPix * 4);
    }

    if (!s->pBridgeGm) { mkCompPipe(d, bridge_gamemv_spv, sizeof(bridge_gamemv_spv), s->plBridgeGm, &s->pBridgeGm); didCompile = true; }
    if (!s->pDecS3) { mkCompPipe(d, decode_mlfi_s3_spv, sizeof(decode_mlfi_s3_spv), s->plDecS3, &s->pDecS3); didCompile = true; }
    if (s->useMv64) {
      static constexpr uint32_t kMv64Modes[6] = {9u, 3u, 10u, 6u, 11u, 13u};
      VkSpecializationMapEntry mvEnt{0, 0, sizeof(uint32_t)};
      for (int m = 0; m < 6; m++) {
        if (!s->pFgMv64Mode[m]) {
          uint32_t specMode = kMv64Modes[m];
          VkSpecializationInfo mvSpec{1, &mvEnt, sizeof(specMode), &specMode};
          mkCompPipe(d, fg10_mv64_spv, sizeof(fg10_mv64_spv), s->plFgMv, &s->pFgMv64Mode[m], &mvSpec);
          didCompile = true;
        }
      }
      if (!s->pFgMv64Jfa) {
        mkCompPipe(d, fg10_mv64_jfa_spv, sizeof(fg10_mv64_jfa_spv), s->plFgMv, &s->pFgMv64Jfa);
        didCompile = true;
      }
    } else if (!s->pFgMv) {
      mkCompPipe(d, fg10_mv_spv, sizeof(fg10_mv_spv), s->plFgMv, &s->pFgMv);
      didCompile = true;
    }

    VkDescriptorBufferInfo dbMvWork[11]{};
    for (int k = 0; k < mvWorkCnt; k++) dbMvWork[k] = {s->mvWorkBuf, mvOff[k], mvSz[k]};
    VkDescriptorBufferInfo dbSplCpu = s->splCpuBuf ? VkDescriptorBufferInfo{s->splCpuBuf, 0, kPix * 16ULL}
                                                   : VkDescriptorBufferInfo{s->cutBuf, 0, 256ULL};
    VkDescriptorBufferInfo dbS3In[3]{}, dbCut[3]{};
    for (int p = 0; p < 3; p++) {
      dbS3In[p] = {s->s3.buf, s->s3.inOff[p], s->s3.bytes[0]};
      dbCut[p]  = {s->cutBuf, (VkDeviceSize)p * 256ULL, 16};
    }

    for (int i = 0; i < 4; i++) {
      int a = i, b = (i + 1) % 4;
      VkDescriptorImageInfo diA{s->samp, s->histView[a], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
      VkDescriptorImageInfo diB{s->samp, s->histView[b], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
      VkDescriptorImageInfo diGmOut{VK_NULL_HANDLE, s->gameMvView[i], VK_IMAGE_LAYOUT_GENERAL};
      VkDescriptorImageInfo diGvOut{VK_NULL_HANDLE, s->gameValView[i], VK_IMAGE_LAYOUT_GENERAL};
      VkDescriptorImageInfo diGmSamp{s->samp, s->gameMvView[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
      VkDescriptorImageInfo diGvNear{s->sampNear, s->gameValView[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

      for (int p = 0; p < 3; p++) {
        VkDescriptorSetAllocateInfo daMv{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->dpool, 1, &s->dslFgMv};
        d->allocDs(d->dev, &daMv, &s->dsFgMv[i][p]);
        VkWriteDescriptorSet wMv[18]{};
        uint32_t wMvCnt = 0;
        for (int k = 0; k < mvWorkCnt; k++) {
          wMv[wMvCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMv[i][p], (uint32_t)k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbMvWork[k], nullptr};
        }
        uint32_t bSpl = s->useMv64 ? 9u : 11u;
        uint32_t bImg0 = s->useMv64 ? 13u : 15u;
        wMv[wMvCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMv[i][p], bSpl, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbSplCpu, nullptr};
        wMv[wMvCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMv[i][p], bImg0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diGmOut, nullptr, nullptr};
        wMv[wMvCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMv[i][p], bImg0 + 1u, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diGvOut, nullptr, nullptr};
        if (s->useMv64) {
          wMv[wMvCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMv[i][p], 15u, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diA, nullptr, nullptr};
          wMv[wMvCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMv[i][p], 16u, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diB, nullptr, nullptr};
          if (s->s3.buf != VK_NULL_HANDLE) {
            wMv[wMvCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMv[i][p], 17u, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbS3In[p], nullptr};
          }
          wMv[wMvCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMv[i][p], 18u, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbCut[p], nullptr};
        }
        d->updateDs(d->dev, wMvCnt, wMv, 0, nullptr);

        VkDescriptorSetAllocateInfo daBrGm{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->dpool, 1, &s->dslBridgeGm};
        d->allocDs(d->dev, &daBrGm, &s->dsBridgeGm[i][p]);
        VkWriteDescriptorSet wBrGm[6]{};
        uint32_t wBrGmCnt = 0;
        wBrGm[wBrGmCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsBridgeGm[i][p], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diA, nullptr, nullptr};
        wBrGm[wBrGmCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsBridgeGm[i][p], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diB, nullptr, nullptr};
        wBrGm[wBrGmCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsBridgeGm[i][p], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diGmSamp, nullptr, nullptr};
        wBrGm[wBrGmCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsBridgeGm[i][p], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diGvNear, nullptr, nullptr};
        if (s->s3.buf != VK_NULL_HANDLE) {
          wBrGm[wBrGmCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsBridgeGm[i][p], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbS3In[p], nullptr};
        }
        wBrGm[wBrGmCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsBridgeGm[i][p], 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbCut[p], nullptr};
        d->updateDs(d->dev, wBrGmCnt, wBrGm, 0, nullptr);
      }

      for (int p = 0; p < 2; p++) {
        VkDescriptorImageInfo diWt{s->samp, s->weightsView[p], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo diGen{VK_NULL_HANDLE, s->genView[p], VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo diHudPrev{s->samp, s->hudMaskView[p ^ 1], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo diHudOut{VK_NULL_HANDLE, s->hudMaskView[p], VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorSetAllocateInfo daW{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->dpool, 1, &s->dslWarp};
        if (s->genView[p] != VK_NULL_HANDLE) {
          d->allocDs(d->dev, &daW, &s->dsWarpGm[i][p]);
          VkWriteDescriptorSet wWg[8] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGm[i][p], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diA, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGm[i][p], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diB, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGm[i][p], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diGmSamp, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGm[i][p], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diWt, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGm[i][p], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diGen, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGm[i][p], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diGvNear, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGm[i][p], 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diHudPrev, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGm[i][p], 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diHudOut, nullptr, nullptr},
          };
          d->updateDs(d->dev, 8, wWg, 0, nullptr);
        }
        if (s->canDirectWarp) {
          size_t nImg = s->realViews.size();
          s->dsWarpGmDir[i][p].resize(nImg, VK_NULL_HANDLE);
          for (size_t k = 0; k < nImg; k++) {
            VkDescriptorImageInfo diDir{VK_NULL_HANDLE, s->realViews[k], VK_IMAGE_LAYOUT_GENERAL};
            d->allocDs(d->dev, &daW, &s->dsWarpGmDir[i][p][k]);
            VkWriteDescriptorSet wDg[8] = {
              {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmDir[i][p][k], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diA, nullptr, nullptr},
              {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmDir[i][p][k], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diB, nullptr, nullptr},
              {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmDir[i][p][k], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diGmSamp, nullptr, nullptr},
              {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmDir[i][p][k], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diWt, nullptr, nullptr},
              {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmDir[i][p][k], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diDir, nullptr, nullptr},
              {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmDir[i][p][k], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diGvNear, nullptr, nullptr},
              {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmDir[i][p][k], 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diHudPrev, nullptr, nullptr},
              {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmDir[i][p][k], 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diHudOut, nullptr, nullptr},
            };
            d->updateDs(d->dev, 8, wDg, 0, nullptr);
          }
        }
      }
    }
    s->gameMvResReady = true;
    LOGF("Lazy-allocated GameMV resources (%ux%u mv64=%d + fused LDS JFA)", s->mvW, s->mvH, (int)s->useMv64);
  }

  if (needSub && s->useMv64 && !s->gameMvSubResReady) {
    for (int i = 0; i < 4; i++) {
      for (int sub = 0; sub < 2; sub++) {
        if (!createImg2D(d, s->mvW, s->mvH, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
                         0, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                         &s->gameMvSubImg[i][sub], &s->gameMvSubMem[i][sub], &s->gameMvSubView[i][sub])) return false;
        if (!createImg2D(d, s->mvW, s->mvH, VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_UNORM,
                         0, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                         &s->gameValSubImg[i][sub], &s->gameValSubMem[i][sub], &s->gameValSubView[i][sub])) return false;
      }
    }
    for (int p = 0; p < 2; p++) {
      if (!createImg2D(d, s->mvW, s->mvH, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
                       0, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                       &s->gameMvSlotImg[p], &s->gameMvSlotMem[p], &s->gameMvSlotView[p])) return false;
      if (!createImg2D(d, s->mvW, s->mvH, VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_UNORM,
                       0, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                       &s->gameValSlotImg[p], &s->gameValSlotMem[p], &s->gameValSlotView[p])) return false;
    }
    VkDescriptorBufferInfo dbMvWork[11]{};
    for (int k = 0; k < mvWorkCnt; k++) dbMvWork[k] = {s->mvWorkBuf, mvOff[k], mvSz[k]};
    VkDescriptorBufferInfo dbSplCpu = s->splCpuBuf ? VkDescriptorBufferInfo{s->splCpuBuf, 0, kPix * 16ULL}
                                                   : VkDescriptorBufferInfo{s->cutBuf, 0, 256ULL};
    VkDescriptorBufferInfo dbCut0{s->cutBuf, 0, 16};
    VkDescriptorImageInfo diDummyS{s->sampNear, s->dummyValView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    for (int i = 0; i < 4; i++) {
      int a = i, b = (i + 1) % 4;
      VkDescriptorImageInfo diA{s->samp, s->histView[a], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
      VkDescriptorImageInfo diB{s->samp, s->histView[b], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
      for (int p = 0; p < 2; p++) {
        VkDescriptorSetAllocateInfo daMv{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->dpool, 1, &s->dslFgMv};
        d->allocDs(d->dev, &daMv, &s->dsFgMvSub[i][p]);
        VkDescriptorImageInfo diGmSubOut{VK_NULL_HANDLE, s->gameMvSubView[i][p], VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo diGvSubOut{VK_NULL_HANDLE, s->gameValSubView[i][p], VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet wMs[19]{};
        uint32_t wMsCnt = 0;
        for (int k = 0; k < mvWorkCnt; k++) {
          wMs[wMsCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMvSub[i][p], (uint32_t)k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbMvWork[k], nullptr};
        }
        wMs[wMsCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMvSub[i][p], 9u, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbSplCpu, nullptr};
        wMs[wMsCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMvSub[i][p], 10u, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diDummyS, nullptr, nullptr};
        wMs[wMsCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMvSub[i][p], 11u, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diDummyS, nullptr, nullptr};
        wMs[wMsCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMvSub[i][p], 12u, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diDummyS, nullptr, nullptr};
        wMs[wMsCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMvSub[i][p], 13u, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diGmSubOut, nullptr, nullptr};
        wMs[wMsCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMvSub[i][p], 14u, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diGvSubOut, nullptr, nullptr};
        wMs[wMsCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMvSub[i][p], 15u, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diA, nullptr, nullptr};
        wMs[wMsCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMvSub[i][p], 16u, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diB, nullptr, nullptr};
        wMs[wMsCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMvSub[i][p], 17u, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbSplCpu, nullptr};
        wMs[wMsCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMvSub[i][p], 18u, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbCut0, nullptr};
        d->updateDs(d->dev, wMsCnt, wMs, 0, nullptr);

        VkDescriptorImageInfo diWt{s->samp, s->weightsView[p], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo diGen{VK_NULL_HANDLE, s->genView[p], VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo diHudPrev{s->samp, s->hudMaskView[p ^ 1], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo diHudOut{VK_NULL_HANDLE, s->hudMaskView[p], VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo diGmSlSamp{s->samp, s->gameMvSlotView[p], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo diGvSlNear{s->sampNear, s->gameValSlotView[p], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorSetAllocateInfo daW{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->dpool, 1, &s->dslWarp};
        if (s->genView[p] != VK_NULL_HANDLE) {
          d->allocDs(d->dev, &daW, &s->dsWarpGmSub[i][p]);
          VkWriteDescriptorSet wWgs[8] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmSub[i][p], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diA, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmSub[i][p], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diB, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmSub[i][p], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diGmSlSamp, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmSub[i][p], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diWt, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmSub[i][p], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diGen, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmSub[i][p], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diGvSlNear, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmSub[i][p], 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diHudPrev, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmSub[i][p], 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diHudOut, nullptr, nullptr},
          };
          d->updateDs(d->dev, 8, wWgs, 0, nullptr);
        }
        if (s->canDirectWarp) {
          size_t nImg = s->realViews.size();
          s->dsWarpGmSubDir[i][p].resize(nImg, VK_NULL_HANDLE);
          for (size_t k = 0; k < nImg; k++) {
            VkDescriptorImageInfo diDir{VK_NULL_HANDLE, s->realViews[k], VK_IMAGE_LAYOUT_GENERAL};
            d->allocDs(d->dev, &daW, &s->dsWarpGmSubDir[i][p][k]);
            VkWriteDescriptorSet wDgs[8] = {
              {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmSubDir[i][p][k], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diA, nullptr, nullptr},
              {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmSubDir[i][p][k], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diB, nullptr, nullptr},
              {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmSubDir[i][p][k], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diGmSlSamp, nullptr, nullptr},
              {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmSubDir[i][p][k], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diWt, nullptr, nullptr},
              {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmSubDir[i][p][k], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diDir, nullptr, nullptr},
              {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmSubDir[i][p][k], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diGvSlNear, nullptr, nullptr},
              {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmSubDir[i][p][k], 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diHudPrev, nullptr, nullptr},
              {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpGmSubDir[i][p][k], 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diHudOut, nullptr, nullptr},
            };
            d->updateDs(d->dev, 8, wDgs, 0, nullptr);
          }
        }
      }
    }
    s->gameMvSubResReady = true;
  }
  if (didCompile) d->pipeCache.save(d->dev, d->pcacheFns());
  return true;
}

static bool ensureS3Connected(DevData* d, FgSwapState* s) {
  if (s->s3.h && s->s3.buf != VK_NULL_HANDLE) return true;
  if (s->lazyS3Sock.empty()) return false;
  double nowM = now_ms();
  if (nowM < s->lazyS3RetryAfterMs) return false;
  /* Retry with exponential backoff (never permanently latch gm=0 on transient E_BUSY!) */
  int timeoutMs = (s->lazyS3FailCount == 0) ? 200 : 50;
  if (!connectNpu(d, s->lazyS3Sock, 180ULL * 320 * 24 * 2, 180ULL * 320 * 5 * 2, &s->s3, timeoutMs)) {
    s->lazyS3FailCount++;
    s->lazyS3RetryAfterMs = now_ms() + s->lazyS3BackoffMs;
    if (s->lazyS3FailCount == 1 || (s->lazyS3FailCount % 4) == 0) {
      LOGF("Lazy connect @%s failed (attempt %d, retry in %.0fms); keeping optical-flow fallback",
           s->lazyS3Sock.c_str(), s->lazyS3FailCount, s->lazyS3BackoffMs);
    }
    s->lazyS3BackoffMs = std::min(s->lazyS3BackoffMs * 2.0, 15000.0);
    return false;
  }
  s->lazyS3FailCount = 0;
  s->lazyS3BackoffMs = 2000.0;
  s->lazyS3RetryAfterMs = 0.0;
  for (int p = 0; p < 2; p++) {
    VkDescriptorBufferInfo dbS3Out{s->s3.buf, s->s3.outOff[p][1], s->s3.bytes[1]};
    VkDescriptorBufferInfo dbS3OutOther{s->s3.buf, s->s3.outOff[p ^ 1][1], s->s3.bytes[1]};
    VkDescriptorImageInfo diW{VK_NULL_HANDLE, s->weightsView[p], VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w4[4] = {
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS3[p], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbS3Out, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS3[p], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diW, nullptr, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS3Cross[p], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbS3OutOther, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS3Cross[p], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diW, nullptr, nullptr},
    };
    d->updateDs(d->dev, 4, w4, 0, nullptr);
  }
  if (s->gameMvResReady) {
    for (int i = 0; i < 4; i++) {
      for (int p = 0; p < 3; p++) {
        VkDescriptorBufferInfo dbS3In{s->s3.buf, s->s3.inOff[p], s->s3.bytes[0]};
        VkWriteDescriptorSet wGm[2]{};
        uint32_t wCnt = 0;
        if (s->dsBridgeGm[i][p]) {
          wGm[wCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsBridgeGm[i][p], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbS3In, nullptr};
        }
        if (s->useMv64 && s->dsFgMv[i][p]) {
          wGm[wCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMv[i][p], 17, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbS3In, nullptr};
        }
        if (wCnt > 0) d->updateDs(d->dev, wCnt, wGm, 0, nullptr);
      }
    }
  }
  LOGF("Lazy-connected @%s for GameMV S3 (pp2=%d pp3=%d)", s->lazyS3Sock.c_str(), (int)s->s3.hasPp2, (int)s->s3.hasPp3);
  return true;
}

static bool initFgNpu(DevData* d, FgSwapState* s, bool allowShortWait = true) {
  const char* pfxEnv = getenv("VELA_NPUFG_PREFIX");
  std::string pfx = (pfxEnv && pfxEnv[0]) ? pfxEnv : "fsr4npud_";
  const char* s1Env = getenv("VELA_NPUFG_S1_SOCK");
  const char* s3Env = getenv("VELA_NPUFG_S3_SOCK");
  const char* fusedEnv = getenv("VELA_NPUFG_FUSED_SOCK");
  bool daemonUp = isNpuDaemonListening(pfx.c_str()) ||
                  (fusedEnv && fusedEnv[0] && isNpuDaemonListening(fusedEnv)) ||
                  (s3Env && s3Env[0] && isNpuDaemonListening(s3Env));
  if (!daemonUp) {
    static double lastNotListeningLogMs = 0.0;
    double nowMs = now_ms();
    if (lastNotListeningLogMs == 0.0 || (nowMs - lastNotListeningLogMs) >= 10000.0) {
      lastNotListeningLogMs = nowMs;
      LOGF("vela-npu daemon not listening -> instant passthrough");
    }
    return false;
  }

  initU8Lut();
  s->d = d;
  s->s1.fd = -1; s->s3.fd = -1; s->fused.fd = -1;
  s->hasFusedNpu = false;
  s->fusedFlowIdx = s->fusedWtIdx = s->fusedCutIdx = -1;
  s->fusedS1W = 240; s->fusedS1H = 135; s->fusedIsU8 = false; s->fusedIsRife = false;
  s->fusedSockName.clear();
  s->asyncMode = true;
  s->wStop = false; s->wPending = false; s->wDone = false; s->wNeedFenceWait = false;
  s->hStop = false; s->hGen = 0; s->hDoneCount = 0;
  s->heldRealIdx = UINT32_MAX;
  s->pcStop = false; s->pcFlushNow = false; s->pcCnt = 0;
  s->ddPValid = false; s->lastGmRW = 0; s->lastGmRH = 0; s->lastGmMvW = 0; s->lastGmMvH = 0; s->lastGmRev = -1; s->lastGmFlip = -1;
  s->useS3_320 = false; s->s3W = 480; s->s3H = 270; s->s3HPad = 272;
  s->lazyS3Sock.clear(); s->lazyS3RetryAfterMs = 0.0; s->lazyS3BackoffMs = 2000.0; s->lazyS3FailCount = 0;
  const char* multEnv = getenv("VELA_FG_MULT");
  if (!multEnv || !multEnv[0]) multEnv = getenv("VELA_NPUFG_MULT");
  if (multEnv && (strncmp(multEnv, "auto", 4) == 0 || strncmp(multEnv, "AUTO", 4) == 0)) {
    s->autoMult = true;
    s->activeAutoMult = 2;
    s->fgMult = 2;
  } else {
    s->autoMult = false;
    s->fgMult = (multEnv && multEnv[0]) ? std::clamp(atoi(multEnv), 2, 4) : 2;
    s->activeAutoMult = std::clamp(s->fgMult, 2, 3);
  }
  s->lastAutoMultSwitchMs = 0.0;
  s->autoMultCondStartMs = 0.0;
  const char* lfcEnv = getenv("VELA_NPUFG_LFC_FLOOR_HZ");
  s->lfcFloorHzOverride = (lfcEnv && lfcEnv[0]) ? std::clamp(atof(lfcEnv), 24.0, 60.0) : 0.0;
  const char* tfEnv = getenv("VELA_NPUFG_TARGET_FPS");
  if (tfEnv && tfEnv[0]) {
    int tf = atoi(tfEnv);
    s->targetFps = (tf == 60 || tf == 90 || tf == 120 || tf == 144) ? tf : ((tf >= 45 && tf <= 180) ? tf : 0);
  } else {
    s->targetFps = 0;
  }
  s->pllInit = false;

  std::string sockS1 = (s1Env && s1Env[0]) ? s1Env : (pfx + "mlfi_s1");
  std::string sockS3 = (s3Env && s3Env[0]) ? s3Env : (pfx + "mlfi_s3");
  std::string sockS3Fast = pfx + "mlfi_s3_320";
  /* Package 37 RIFE 4.15 b23 defaults (with 100% backward-compatible Pkg 36/35 graph name fallback!) */
  std::string sockFusedRife415_288B23 = pfx + "rife415_lite_288x160_pyr_gs16_b23";
  std::string sockFusedRife415_256B23 = pfx + "rife415_lite_256x160_pyr_gs16_b23";
  std::string sockFusedRife415_224B23 = pfx + "rife415_lite_224x128_pyr_gs16_b23";
  std::string sockFusedRife415Pyr     = pfx + "rife415_lite_288x160_pyr_gs16";
  std::string sockFusedRife415        = pfx + "rife415_lite_288";
  std::string sockFusedRife415x       = pfx + "rife415_lite_288x160";
  std::string sockFusedRife288Split   = pfx + "rife425_lite_288x160_pyr_gs16_b34_split";
  std::string sockFusedRife288B34     = pfx + "rife425_lite_288_pyr_gs16_b34";
  std::string sockFusedRife288xB34    = pfx + "rife425_lite_288x160_pyr_gs16_b34";
  std::string sockFusedRife288        = pfx + "rife425_lite_288x160_pyr_gs16";
  std::string sockFusedRife256B34     = pfx + "rife425_lite_256x160_pyr_gs16_b34";
  std::string sockFusedRife256        = pfx + "rife425_lite_256x160_pyr_gs16";
  std::string sockFusedRife320B34     = pfx + "rife425_lite_320_pyr_gs16_b34";
  std::string sockFusedRife320        = pfx + "rife425_lite_320_pyr_gs16";
  std::string sockFusedFg2C = pfx + "mlfi_fg2_192_s160_3lvl_u8";
  std::string sockFusedFg2D = pfx + "mlfi_fg2_192_s128_3lvl_u8";
  std::string sockFused320  = (fusedEnv && fusedEnv[0]) ? fusedEnv : (pfx + "mlfi_fused_320_w8a8");
  std::string sockFused     = (fusedEnv && fusedEnv[0]) ? fusedEnv : (pfx + "mlfi_fused");
  const char* fusedModeEnv = getenv("VELA_NPUFG_FUSED");
  int fusedMode = fusedModeEnv ? atoi(fusedModeEnv) : 1; // 0=off, 1=RIFE/FG2 U8 -> 320 fused (default), 2=allow legacy 480 fused
  bool wantFused = (fusedMode != 0);
  bool wantLegacyFused = (fusedMode >= 2);
  const char* qEnv = getenv("VELA_FG_QUALITY");
  if (!qEnv || !qEnv[0]) qEnv = getenv("VELA_NPUFG_QUALITY");
  int wantQualityTier = 1; // 0 = fast (256_b23), 1 = quality (288_b23 default), 2 = ultra (320), 3 = ultrafast/stacked (224_b23)
  if (qEnv && (strncmp(qEnv, "ultrafast", 9) == 0 || strncmp(qEnv, "stacked", 7) == 0)) {
    wantQualityTier = 3;
  } else if ((getenv("VELA_FG_FAST") && atoi(getenv("VELA_FG_FAST")) != 0) ||
             (getenv("VELA_NPUFG_FUSED_FAST") && atoi(getenv("VELA_NPUFG_FUSED_FAST")) != 0) ||
             (qEnv && (strncmp(qEnv, "fast", 4) == 0 || strncmp(qEnv, "eco", 3) == 0))) {
    wantQualityTier = 0;
  } else if (qEnv && strncmp(qEnv, "ultra", 5) == 0) {
    wantQualityTier = 2;
  }
  bool wantS3Fast = !(getenv("VELA_NPUFG_S3_320") && atoi(getenv("VELA_NPUFG_S3_320")) == 0);
  if (getenv("VELA_NPUFG_ASYNC") && atoi(getenv("VELA_NPUFG_ASYNC")) == 0) s->asyncMode = false;
  if (const char* ct = getenv("VELA_NPUFG_CUT_THRESH"); ct && ct[0]) s->cutThresh = (float)atof(ct);
  const char* jitEnv = getenv("VELA_NPUFG_LOWLAT_JIT");
  s->lowLatJit = jitEnv ? (atoi(jitEnv) != 0) : true; // Reflex-style closed-loop GPU-queue draining ON by default
  s->gpuBridge = !(getenv("VELA_NPUFG_GPU_BRIDGE") && atoi(getenv("VELA_NPUFG_GPU_BRIDGE")) == 0);
  s->gpuBridgeGm = !(getenv("VELA_NPUFG_GPU_BRIDGE_GM") && atoi(getenv("VELA_NPUFG_GPU_BRIDGE_GM")) == 0);
  s->gameMvEnabled = !(getenv("VELA_NPUFG_GAMEMV") && atoi(getenv("VELA_NPUFG_GAMEMV")) == 0);
  s->skipS1OnGameMv = !(getenv("VELA_NPUFG_SKIP_S1") && atoi(getenv("VELA_NPUFG_SKIP_S1")) == 0);
  s->hudGuardEnabled = !(getenv("VELA_NPUFG_HUD_GUARD") && atoi(getenv("VELA_NPUFG_HUD_GUARD")) == 0);
  s->profEnabled = s->profEnabled || (getenv("VELA_NPUFG_PROFILE") && atoi(getenv("VELA_NPUFG_PROFILE")) != 0);
  const char* heldEnv = getenv("VELA_NPUFG_HELD_REAL");
  // Never enable heldReal + pacerThread by default: VKD3D-Proton + Gamescope WSI + VK_EXT_swapchain_maintenance1
  // deadlocks if pacerThread blocks in queuePresent while holding d->queueMu (even on MAILBOX with Steam FPS cap!).
  bool wantHeld = heldEnv ? (atoi(heldEnv) != 0) : false;
  const char* ofEnv = getenv("VELA_NPUFG_ONEFRAME");
  bool want1Frame = ofEnv ? (atoi(ofEnv) != 0) : true; // Vela 0.15.0: True 1-frame decoupled presenter ON by default!
  if (s->live1FrameOpt >= 0) want1Frame = (s->live1FrameOpt != 0);
  bool eff1F = want1Frame && s->asyncMode && (s->realImgs.size() >= 5);
  s->use1Frame.store(eff1F, std::memory_order_release);
  s->useHeldReal = (!eff1F) && wantHeld && (s->realImgs.size() >= 6);
  s->lastOutPresMs = 0.0;
  s->outPresCount = 0;
  s->useHwPresentTime = (getenv("VELA_NPUFG_HW_PRESENT_TIME") && atoi(getenv("VELA_NPUFG_HW_PRESENT_TIME")) != 0);
  s->pacerEnabled = (eff1F || s->useHeldReal) && !(getenv("VELA_NPUFG_PACING") && atoi(getenv("VELA_NPUFG_PACING")) == 0);
  if (const char* wsEnv = getenv("VELA_NPUFG_WAIT_SHIFT")) {
    int ws = atoi(wsEnv);
    s->waitPidShift = std::clamp(ws, 0, 4);
  } else {
    s->waitPidShift = 0;
  }
  if (const char* qtEnv = getenv("VELA_NPUFG_QUEUE_TARGET")) {
    s->queueTarget = std::clamp(atoi(qtEnv), 0, 2);
  } else {
    s->queueTarget = 0;
  }
  s->useMv64 = d->hasInt64Atomics && !(getenv("VELA_NPUFG_MV64") && atoi(getenv("VELA_NPUFG_MV64")) == 0);
  if (const char* capEnv = getenv("VELA_NPUFG_BASE_CAP")) {
    int c = atoi(capEnv);
    s->baseFpsCap = (c >= 20 && c <= 120) ? c : 0;
  }
  const char* lfgEnv = getenv("VELA_NPUFG_LOWFPS_GUARD");
  s->lowFpsGuardEnabled = lfgEnv ? (atoi(lfgEnv) != 0) : true;
  if (const char* vrrEnv = getenv("VELA_NPUFG_VRR"); vrrEnv && vrrEnv[0]) {
    s->vrrEnvOverride = (atoi(vrrEnv) != 0) ? 1 : 0;
    s->vrrDetected = (s->vrrEnvOverride == 1);
    s->vrrEnvForced = s->vrrDetected;
  } else {
    s->vrrEnvOverride = -1;
    bool gsVrr = (getenv("GAMESCOPE_ENABLE_ADAPTIVE_SYNC") && atoi(getenv("GAMESCOPE_ENABLE_ADAPTIVE_SYNC")) != 0) ||
                 (getenv("STEAM_GAMESCOPE_VRR") && atoi(getenv("STEAM_GAMESCOPE_VRR")) != 0) ||
                 (getenv("ENABLE_GAMESCOPE_VRR") && atoi(getenv("ENABLE_GAMESCOPE_VRR")) != 0);
    s->vrrDetected = gsVrr;
    s->vrrEnvForced = false;
  }
  s->vrrDevCnt = 0;
  s->vrrGridCnt = 0;
  if (s->liveMode) {
    int gm = -1, pr = -1, jt = -1, pc = -1, ml = -1, cp = -1, hd = -1, of = -1, fq = -1, lg = -1, tf = -1;
    readLiveFgEnabled(s->livePath, &gm, &pr, &jt, &pc, &ml, &cp, &hd, &of, &fq, &lg, &tf);
    if (fq >= 0) s->liveFgQuality = fq;
    if (tf >= 0) s->targetFps = tf;
    if (lg >= 0) s->lowFpsGuardEnabled = (lg != 0);
    if (gm >= 0) s->gameMvEnabled = (gm != 0);
    if (pr >= 0) s->profEnabled = (pr != 0);
    if (jt >= 0 && (jt != 0) != s->lowLatJit) {
      s->lowLatJit = (jt != 0);
      s->jitCtrlMs = 0.0;
      LOGF("LIVE REFLEX-JIT = %d", (int)s->lowLatJit);
    }
    if (hd >= 0) s->hudGuardEnabled = (hd != 0);
    if (of >= 0) {
      s->live1FrameOpt = of;
      eff1F = (of != 0) && s->asyncMode && (s->realImgs.size() >= 5);
      s->use1Frame.store(eff1F, std::memory_order_release);
      if (eff1F) s->useHeldReal = false;
      s->lastOutPresMs = 0.0;
      s->outPresCount = 0;
      s->useHwPresentTime = (getenv("VELA_NPUFG_HW_PRESENT_TIME") && atoi(getenv("VELA_NPUFG_HW_PRESENT_TIME")) != 0);
      s->pacerEnabled = (eff1F || s->useHeldReal) && !(getenv("VELA_NPUFG_PACING") && atoi(getenv("VELA_NPUFG_PACING")) == 0);
    }
    if (pc >= 0) s->pacerEnabled = (eff1F || s->useHeldReal) && (pc != 0);
    if (ml == 0) {
      s->autoMult = true;
      s->activeAutoMult = 2;
      s->fgMult = 2;
    } else if (ml >= 2) {
      s->autoMult = false;
      s->fgMult = std::clamp(ml, 2, 4);
      s->activeAutoMult = std::clamp(s->fgMult, 2, 3);
    }
    if (cp >= 0) s->baseFpsCap = cp;
  }
  if (s->targetFps > 0 && s->baseFpsCap > 0) s->baseFpsCap = 0;
  s->appliedLive1FrameOpt = s->live1FrameOpt;

  if (s->liveFgQuality >= 0 && s->liveFgQuality <= 3) wantQualityTier = s->liveFgQuality;
  /* Auto-select Ultra-Fast 224x128 b23 (~2.15 ms) on slower chips when stacked with FSR 4 / NPU SR + 3x/4x or Target FPS >= 90! */
  bool srStacked = isSrStackedActive();
  bool autoStacked224 = (wantQualityTier == 3) ||
                        (srStacked && wantQualityTier == 1 && (s->fgMult >= 3 || s->autoMult || s->targetFps >= 90));
  if (autoStacked224) wantQualityTier = 3;
  bool wantFusedFast = (wantQualityTier == 0 || wantQualityTier == 3);
  s->activeLiveFgQuality = s->liveFgQuality;
  s->activeFused4x = (s->fgMult >= 4);
  s->activeStacked224 = autoStacked224;

  auto tryConnectFused = [&](const std::string& cand, int timeoutMs) -> bool {
    if (connectNpuFused(d, cand, timeoutMs, &s->fused, &s->fusedFlowIdx, &s->fusedWtIdx, &s->fusedCutIdx,
                        &s->fusedInW, &s->fusedInH, &s->fusedWtW, &s->fusedWtH,
                        &s->fusedS1W, &s->fusedS1H, &s->fusedIsU8, &s->fusedIsRife)) {
      s->fusedSockName = cand;
      s->fusedIsRife415 = (cand.find("rife415") != std::string::npos);
      return true;
    }
    return false;
  };
  if (wantFused) {
    std::vector<std::string> fusedCands;
    if (fusedEnv && fusedEnv[0]) {
      fusedCands.push_back(fusedEnv);
    } else if (wantQualityTier == 3) {
      /* Ultra-Fast Stacked (~2.15 ms): Pkg37 rife415_224x128_b23 -> 256x160_b23 -> 288x160_b23 -> fallbacks */
      fusedCands = {sockFusedRife415_224B23, sockFusedRife415_256B23, sockFusedRife415_288B23, sockFusedRife415Pyr,
                    sockFusedRife256B34, sockFusedRife256, sockFusedFg2C, sockFusedRife288Split,
                    sockFusedRife288B34, sockFusedRife288xB34, sockFusedRife288, sockFused320};
      if (wantLegacyFused && sockFused != sockFused320) fusedCands.push_back(sockFused);
    } else if (wantQualityTier == 0) {
      /* Fast/Eco mode (~3.1 ms): Pkg37 rife415_256x160_b23 -> 224_b23 -> 288_b23 -> Pkg36 rife415 -> fallbacks */
      fusedCands = {sockFusedRife415_256B23, sockFusedRife415_224B23, sockFusedRife415_288B23, sockFusedRife415Pyr,
                    sockFusedRife415, sockFusedRife415x, sockFusedRife256B34, sockFusedRife256,
                    sockFusedFg2C, sockFusedRife288Split, sockFusedRife288B34, sockFusedRife288xB34,
                    sockFusedRife288, sockFusedFg2D, sockFusedRife320, sockFused320};
      if (wantLegacyFused && sockFused != sockFused320) fusedCands.push_back(sockFused);
    } else if (wantQualityTier == 2) {
      /* Ultra mode: Pkg36 rife425_320 -> Pkg37 rife415_288_b23 -> rife425_288_split/b34 -> fallbacks */
      fusedCands = {sockFusedRife320B34, sockFusedRife320, sockFusedRife415_288B23, sockFusedRife288Split,
                    sockFusedRife288B34, sockFusedRife288xB34, sockFusedRife288, sockFusedRife415Pyr,
                    sockFusedRife415, sockFusedRife256, sockFusedFg2C, sockFusedFg2D, sockFused320};
      if (wantLegacyFused && sockFused != sockFused320) fusedCands.push_back(sockFused);
    } else {
      /* Default Quality+Speed (FrameGen 2.4): Pkg37 rife415_288x160_b23 (+1.1 dB over 4.25!) -> 415_pyr -> 425_split/b34 -> fallbacks */
      fusedCands = {sockFusedRife415_288B23, sockFusedRife415Pyr, sockFusedRife288Split, sockFusedRife288B34,
                    sockFusedRife288xB34, sockFusedRife288, sockFusedRife415_256B23, sockFusedRife320B34,
                    sockFusedRife320, sockFusedRife415, sockFusedRife256, sockFusedFg2C, sockFusedFg2D, sockFused320};
      if (wantLegacyFused && sockFused != sockFused320) fusedCands.push_back(sockFused);
    }
    /* Non-blocking 0ms sweep across all fused candidates in priority order (<0.1ms total, never blocks on absent graphs!) */
    for (const auto& cand : fusedCands) {
      if (tryConnectFused(cand, 0)) {
        s->hasFusedNpu = true;
        break;
      }
    }
    /* Only on initial swapchain init or live switch, allow at most ONE short 200ms connect on primary candidate */
    if (!s->hasFusedNpu && allowShortWait && !fusedCands.empty()) {
      s->hasFusedNpu = tryConnectFused(fusedCands[0], 200);
    }
  }
  // Serialize device queues when a background thread submits/presents (1-frame presenter, pacerThread, or non-fused GPU bridge).
  if (eff1F || (s->gpuBridge && !s->hasFusedNpu) || s->useHeldReal) d->useQueueMu.store(true, std::memory_order_release);
  bool okS3 = false;
  std::string fastSock = (s3Env && s3Env[0]) ? std::string(s3Env) : sockS3Fast;
  if (wantS3Fast) {
    if (s->hasFusedNpu) {
      // Defer connecting @mlfi_s3_320 until a real VELAFGM1 GameMV frame arrives so we don't occupy a daemon graph slot in non-GameMV games.
      s->useS3_320 = true;
      s->s3W = 320; s->s3H = 180; s->s3HPad = 180;
      s->lazyS3Sock = fastSock;
      sockS3 = fastSock + "(lazy)";
      okS3 = true;
    } else if (connectNpu(d, fastSock, 180ULL * 320 * 24 * 2, 180ULL * 320 * 5 * 2, &s->s3, 0)) {
      s->useS3_320 = true;
      s->s3W = 320; s->s3H = 180; s->s3HPad = 180;
      sockS3 = fastSock;
      okS3 = true;
    }
  }
  if (!okS3 && connectNpu(d, sockS3, 272ULL * 480 * 24 * 2, 272ULL * 480 * 5 * 2, &s->s3, 0)) {
    s->useS3_320 = false;
    s->s3W = 480; s->s3H = 270; s->s3HPad = 272;
    okS3 = true;
  }
  if (!okS3 && allowShortWait) {
    /* At most ONE short 200ms legacy connect (<=400ms total worst case with primary fused candidate) */
    if (wantS3Fast && connectNpu(d, fastSock, 180ULL * 320 * 24 * 2, 180ULL * 320 * 5 * 2, &s->s3, 200)) {
      s->useS3_320 = true;
      s->s3W = 320; s->s3H = 180; s->s3HPad = 180;
      sockS3 = fastSock;
      okS3 = true;
    } else if (!wantS3Fast && connectNpu(d, sockS3, 272ULL * 480 * 24 * 2, 272ULL * 480 * 5 * 2, &s->s3, 200)) {
      s->useS3_320 = false;
      s->s3W = 480; s->s3H = 270; s->s3HPad = 272;
      okS3 = true;
    }
  }
  if (!okS3) return false;
  bool okS1 = false;
  if (!(s->hasFusedNpu && s->useS3_320)) {
    okS1 = connectNpu(d, sockS1, 144ULL * 240 * 6 * 2, 144ULL * 240 * 4 * 2, &s->s1, 0);
    if (!okS1 && allowShortWait) {
      okS1 = connectNpu(d, sockS1, 144ULL * 240 * 6 * 2, 144ULL * 240 * 4 * 2, &s->s1, 200);
    }
  }
  if (!okS1 && !s->hasFusedNpu) {
    s->hasFusedNpu = tryConnectFused(sockFused, 0);
  }
  if (!okS1 && !s->hasFusedNpu) return false;

  bool is16F   = (s->fmt == VK_FORMAT_R16G16B16A16_SFLOAT);
  bool is10A2  = (s->fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || s->fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
  bool is8BGRA = (s->fmt == VK_FORMAT_B8G8R8A8_UNORM || s->fmt == VK_FORMAT_B8G8R8A8_SRGB);
  bool is8RGBA = (s->fmt == VK_FORMAT_R8G8B8A8_UNORM || s->fmt == VK_FORMAT_R8G8B8A8_SRGB);

  s->canCopy = false; s->canCopyGen = false; s->swapRB = 0; s->swapRBGen = 0; s->isHdrFloat = 0; s->useHdrWarp = false; s->use10BitWarp = false;
  VkFormat genFmt = VK_FORMAT_R8G8B8A8_UNORM;
  VkFormat genViewFmt = VK_FORMAT_R8G8B8A8_UNORM;
  VkImageCreateFlags genFlags = 0;

  if (is16F && d->cmdCopyImage && hasStorageFmt(d, VK_FORMAT_R16G16B16A16_SFLOAT)) {
    /* Native 16-bit HDR (scRGB linear when !isPq, PQ-in-FP16 on Gamescope 3.17 when isPq!) */
    s->histFmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    s->histViewFmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    s->canCopy = true;
    s->canCopyGen = true;
    s->isHdrFloat = (!s->isPq) ? 1 : 0;
    s->useHdrWarp = true;
    genFmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    genViewFmt = VK_FORMAT_R16G16B16A16_SFLOAT;
  } else if (is10A2 && d->cmdCopyImage) {
    /* Native 10-bit HDR10 PQ: direct storage write on A2B10G10R10/A2R10G10B10 when supported, else 10-bit/FP16 staging */
    s->histFmt = s->fmt;
    s->histViewFmt = s->fmt;
    s->canCopy = true;
    s->isHdrFloat = 0;
    bool ok10 = d->hasWriteWithoutFmt &&
                (hasStorageFmt(d, VK_FORMAT_A2B10G10R10_UNORM_PACK32) ||
                 (s->fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32 && hasStorageFmt(d, VK_FORMAT_A2R10G10B10_UNORM_PACK32)));
    if (ok10) {
      s->canCopyGen = (s->fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32);
      s->use10BitWarp = true;
      s->useHdrWarp = false;
      genFmt = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
      genViewFmt = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    } else {
      s->canCopyGen = false;
      s->use10BitWarp = false;
      s->useHdrWarp = true;
      genFmt = VK_FORMAT_R16G16B16A16_SFLOAT;
      genViewFmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    }
  } else if ((is8BGRA || is8RGBA) && d->cmdCopyImage) {
    /* Wave 2.3: Direct BGRA8_UNORM write via shaderStorageImageWriteWithoutFormat (swapRB=0, copy=0, 100% UBWC!)
     * Falls back to R8G8B8A8 staging only when swapchain lacks STORAGE_BIT. */
    bool is8SRGB = (s->fmt == VK_FORMAT_B8G8R8A8_SRGB || s->fmt == VK_FORMAT_R8G8B8A8_SRGB);
    genFmt = is8SRGB ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
    genViewFmt = VK_FORMAT_R8G8B8A8_UNORM;
    genFlags = is8SRGB ? (VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) : 0;
    s->canCopy = true;
    s->canCopyGen = is8RGBA;
    s->histFmt = s->fmt;
    s->histViewFmt = is8BGRA ? VK_FORMAT_B8G8R8A8_UNORM : VK_FORMAT_R8G8B8A8_UNORM;
    s->swapRB = is8BGRA ? 1 : 0;
    s->swapRBGen = 0;
  } else {
    /* Safe HDR-capable RGBA16F fallback for any exotic swapchain format */
    s->histFmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    s->histViewFmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    s->swapRB = 0;
    s->isHdrFloat = (is16F && !s->isPq) ? 1 : 0;
    s->useHdrWarp = true;
    genFmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    genViewFmt = VK_FORMAT_R16G16B16A16_SFLOAT;
  }

  /* Direct-to-swapchain compute warp: eliminates 16.6-49.8 MB/frame blit AND 16.6-32.8 MB genImg VRAM! */
  s->canDirectWarp = false;
  VkFormat directViewFmt = s->fmt;
  bool directEligible = false;
  if (s->swapHasStorage && !s->realImgs.empty() && s->realImgs.size() <= 12) {
    if (s->use10BitWarp && s->fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 && d->hasWriteWithoutFmt) {
      directEligible = true;
      directViewFmt = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
      s->swapRB = 0;
    } else if (s->use10BitWarp && s->fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32 &&
               d->hasWriteWithoutFmt && hasStorageFmt(d, VK_FORMAT_A2R10G10B10_UNORM_PACK32)) {
      directEligible = true;
      directViewFmt = VK_FORMAT_A2R10G10B10_UNORM_PACK32;
      s->swapRB = 0;
    } else if (s->useHdrWarp && s->fmt == VK_FORMAT_R16G16B16A16_SFLOAT) {
      directEligible = true;
      directViewFmt = VK_FORMAT_R16G16B16A16_SFLOAT;
      s->swapRB = 0;
    } else if (!s->useHdrWarp && !s->use10BitWarp) {
      if (s->fmt == VK_FORMAT_R8G8B8A8_UNORM) {
        directEligible = true;
        directViewFmt = VK_FORMAT_R8G8B8A8_UNORM;
        s->swapRB = 0;
      } else if (s->fmt == VK_FORMAT_B8G8R8A8_UNORM && d->hasWriteWithoutFmt &&
                 hasStorageFmt(d, VK_FORMAT_B8G8R8A8_UNORM)) {
        // Native BGRA8_UNORM storage write (VKD3D-Proton DX12!): hardware swizzles RGB->BGRA, swapRB=0!
        directEligible = true;
        directViewFmt = VK_FORMAT_B8G8R8A8_UNORM;
        s->swapRB = 0;
      } else if (s->fmt == VK_FORMAT_B8G8R8A8_SRGB && s->swapHasMutable && d->hasWriteWithoutFmt &&
                 hasStorageFmt(d, VK_FORMAT_B8G8R8A8_UNORM)) {
        directEligible = true;
        directViewFmt = VK_FORMAT_B8G8R8A8_UNORM;
        s->swapRB = 0;
      } else if (s->swapHasMutable && (is8BGRA || is8RGBA)) {
        directEligible = true;
        directViewFmt = VK_FORMAT_R8G8B8A8_UNORM;
        s->swapRB = is8BGRA ? 1 : 0;
      }
    }
  }
  if (directEligible) {
    s->realViews.assign(s->realImgs.size(), VK_NULL_HANDLE);
    bool okV = true;
    for (size_t k = 0; k < s->realImgs.size(); k++) {
      VkImageViewCreateInfo iv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, s->realImgs[k],
                               VK_IMAGE_VIEW_TYPE_2D, directViewFmt,
                               {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                                VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
                               {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      if (d->createImageView(d->dev, &iv, nullptr, &s->realViews[k]) != VK_SUCCESS) { okV = false; break; }
    }
    if (okV) {
      s->canDirectWarp = true;
    } else {
      for (VkImageView v : s->realViews) if (v) d->destroyImageView(d->dev, v, nullptr);
      s->realViews.clear();
    }
  }
  /* Only allocate staging genImg[0..1] when direct-to-swapchain warp is unavailable (saves 16-32 MB VRAM!) */
  if (!s->canDirectWarp) {
    bool okGen = true;
    for (int i = 0; i < 2; i++) {
      if (!createImg2D(d, s->W, s->H, genFmt, genViewFmt, genFlags,
                       VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                       &s->genImg[i], &s->genMem[i], &s->genView[i])) { okGen = false; break; }
    }
    if (!okGen) {
      for (int i = 0; i < 2; i++) {
        if (s->genView[i]) { d->destroyImageView(d->dev, s->genView[i], nullptr); s->genView[i] = VK_NULL_HANDLE; }
        if (s->genImg[i]) { d->destroyImage(d->dev, s->genImg[i], nullptr); s->genImg[i] = VK_NULL_HANDLE; }
        if (s->genMem[i]) { d->freeMem(d->dev, s->genMem[i], nullptr); s->genMem[i] = VK_NULL_HANDLE; }
      }
      s->canCopy = false; s->canCopyGen = false; s->swapRB = 0; s->swapRBGen = 0;
      s->histFmt = VK_FORMAT_R16G16B16A16_SFLOAT;
      s->histViewFmt = VK_FORMAT_R16G16B16A16_SFLOAT;
      s->isHdrFloat = (is16F && !s->isPq) ? 1 : 0;
      s->use10BitWarp = false;
      s->useHdrWarp = true;
      for (int i = 0; i < 2; i++) {
        if (!createImg2D(d, s->W, s->H, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
                         0, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                         &s->genImg[i], &s->genMem[i], &s->genView[i])) return false;
      }
    }
  }

  VkImageCreateFlags histFlags = (s->histFmt != s->histViewFmt) ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
  bool allocCpuBridgeBufs = (!s->hasFusedNpu && !s->gpuBridge) || (s->gameMvEnabled && !s->gpuBridgeGm);
  for (int i = 0; i < 4; i++) {
    if (!createImg2D(d, s->W, s->H, s->histFmt, s->histViewFmt,
                     histFlags,
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                     &s->histImg[i], &s->histMem[i], &s->histView[i])) return false;
    /* FrameGen 2.4: small RIFE-res RGBA8 perceptual cache (fusedInW x fusedInH, ~180 KB/slot) -> -50% pack_rife BW! */
    if (s->hasFusedNpu && s->fusedIsRife) {
      if (!createImg2D(d, s->fusedInW, s->fusedInH, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
                       0, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                       &s->histSmallImg[i], &s->histSmallMem[i], &s->histSmallView[i])) return false;
      s->histSmallValid[i] = false;
    }
    /* Wave 2.6: 480x270 R8_UNORM L2-resident perceptual luma pyramid (127 KB/slot) for decode_mlfi_s1 (>16x BW savings!) */
    if (!createImg2D(d, 480, 270, VK_FORMAT_R8_UNORM, VK_FORMAT_R8_UNORM,
                     0, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                     &s->lumaPyrImg[i], &s->lumaPyrMem[i], &s->lumaPyrView[i])) return false;
    s->lumaPyrValid[i] = false;
    if (allocCpuBridgeBufs) {
      VkBufferCreateInfo qbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 480ULL * 270 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
      if (d->createBuffer(d->dev, &qbci, nullptr, &s->qRgbBuf[i]) != VK_SUCCESS) return false;
      VkMemoryRequirements qmr{}; d->getBufMemReq(d->dev, s->qRgbBuf[i], &qmr);
      VkMemoryAllocateInfo qmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, qmr.size, findHostCachedMem(d->mp, qmr.memoryTypeBits, &s->qRgbNeedInval, &s->qRgbIsCached)};
      if (d->allocMem(d->dev, &qmai, nullptr, &s->qRgbMem[i]) != VK_SUCCESS) return false;
      d->bindBufMem(d->dev, s->qRgbBuf[i], s->qRgbMem[i], 0);
      void* ptr = nullptr;
      if (d->mapMem(d->dev, s->qRgbMem[i], 0, 480ULL * 270 * 4, 0, &ptr) != VK_SUCCESS) return false;
      s->qRgbPtr[i] = (uint32_t*)ptr;
      s->qCpu[i].resize(480 * 270);
    }
  }
  s->lumaPyrInit = false;
  s->histSmallInit = false;
  if (allocCpuBridgeBufs) s->flowCpu.resize(240 * 135 * 4);

  uint32_t hudW = (s->W + 1u) >> 1, hudH = (s->H + 1u) >> 1;
  /* FrameGen 2.2: disable splat_flow in Fast quality mode (-0.45..-0.75 ms GPU), keep in Quality mode (env overrides!) */
  const char* splatEnv = getenv("VELA_NPUFG_SPLAT_FLOW");
  bool wantSplatFlow = splatEnv ? (atoi(splatEnv) != 0) : (!wantFusedFast || s->fgMult >= 3 || s->autoMult || s->targetFps > 0);
  s->useSplatFlow = s->hasFusedNpu && (s->fusedIsRife || s->fusedIsU8) && wantSplatFlow;
  if (s->useSplatFlow) {
    if (!createImg2D(d, 480, 270, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
                     0, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                     &s->flowRawImg, &s->flowRawMem, &s->flowRawView)) return false;
    VkBufferCreateInfo swbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 13ULL * 240 * 135 * 4,
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    if (d->createBuffer(d->dev, &swbci, nullptr, &s->splatWorkBuf) != VK_SUCCESS) return false;
    VkMemoryRequirements swmr{}; d->getBufMemReq(d->dev, s->splatWorkBuf, &swmr);
    VkMemoryAllocateInfo swmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, swmr.size,
                               findMem(d->mp, swmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    if (d->allocMem(d->dev, &swmai, nullptr, &s->splatWorkMem) != VK_SUCCESS) return false;
    d->bindBufMem(d->dev, s->splatWorkBuf, s->splatWorkMem, 0);
  }
  for (int i = 0; i < 2; i++) {
    if (!createImg2D(d, 480, 270, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
                     0, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                     &s->flowImg[i], &s->flowMem[i], &s->flowView[i])) return false;
    if (!createImg2D(d, 480, 270, VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_UNORM,
                     0, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                     &s->splatOccImg[i], &s->splatOccMem[i], &s->splatOccView[i])) return false;
    if (!createImg2D(d, s->s3W, s->s3H, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
                     0, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                     &s->weightsImg[i], &s->weightsMem[i], &s->weightsView[i])) return false;
    if (s->hasFusedNpu && (s->fusedWtW != s->s3W || s->fusedWtH != s->s3H)) {
      if (!createImg2D(d, s->fusedWtW, s->fusedWtH, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
                       0, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                       &s->weightsFusedImg[i], &s->weightsFusedMem[i], &s->weightsFusedView[i])) return false;
    }
    /* Half-res W/2 x H/2 RG8_UNORM HUD mask (.r = HUD confidence, .g = 3-frame quad-static streak; 1 MB @ 1080p L2-resident!) */
    if (!createImg2D(d, hudW, hudH, VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_UNORM,
                     0, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                     &s->hudMaskImg[i], &s->hudMaskMem[i], &s->hudMaskView[i])) return false;
  }
  s->hudMaskInit = false;
  s->hudMaskValid = false;
  s->splatOccInit = false;
  s->flowInit = false;
  s->flowValid = false;

  /* GameMV 4-slot splat resources are LAZY-ALLOCATED on 1st VELAFGM1 frame (-10..14 MB VRAM & -7 shader compiles!). */
  s->mvW = s->gpuBridgeGm ? 320 : 480;
  s->mvH = s->gpuBridgeGm ? 180 : 270;
  s->gameMvResReady = false;
  s->gameMvSubResReady = false;
  if (!createImg2D(d, 1, 1, VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_UNORM,
                   0, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                   &s->dummyValImg, &s->dummyValMem, &s->dummyValView)) return false;
  s->dummyValInit = false;

  VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0, VK_FILTER_LINEAR, VK_FILTER_LINEAR,
                          VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                          VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 0, VK_FALSE, 1, VK_FALSE, VK_COMPARE_OP_NEVER, 0, 0, VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, VK_FALSE};
  d->createSampler(d->dev, &sci, nullptr, &s->samp);
  VkSamplerCreateInfo sciN = sci;
  sciN.magFilter = VK_FILTER_NEAREST; sciN.minFilter = VK_FILTER_NEAREST;
  d->createSampler(d->dev, &sciN, nullptr, &s->sampNear);

  VkDescriptorPoolSize dps[] = {
    {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4096},
    {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1024},
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1024},
  };
  VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1100, 3, dps};
  d->createDescPool(d->dev, &dpci, nullptr, &s->dpool);

  /* Cut stats triple-buffered 3x256B host-coherent buffer (slots 0..2 @ 0/256/512) for lock-free cbPack[3] */
  {
    VkBufferCreateInfo cbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 768,
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    if (d->createBuffer(d->dev, &cbci, nullptr, &s->cutBuf) != VK_SUCCESS) return false;
    VkMemoryRequirements cmr{}; d->getBufMemReq(d->dev, s->cutBuf, &cmr);
    VkMemoryAllocateInfo cmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, cmr.size,
                              findMem(d->mp, cmr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
    if (d->allocMem(d->dev, &cmai, nullptr, &s->cutMem) != VK_SUCCESS) return false;
    d->bindBufMem(d->dev, s->cutBuf, s->cutMem, 0);
    void* cp = nullptr;
    if (d->mapMem(d->dev, s->cutMem, 0, 768, 0, &cp) != VK_SUCCESS) return false;
    s->cutPtr = (volatile uint32_t*)cp;
    for (int k = 0; k < 192; k++) s->cutPtr[k] = 0;
  }

  /* DSLs */
  VkDescriptorSetLayoutBinding bPackS1[3] = {
    {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  };
  VkDescriptorSetLayoutCreateInfo d1{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 3, bPackS1};
  d->createDsl(d->dev, &d1, nullptr, &s->dslPackS1);

  VkDescriptorSetLayoutBinding bPackRife[6] = {
    {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  };
  VkDescriptorSetLayoutCreateInfo d1r{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 6, bPackRife};
  d->createDsl(d->dev, &d1r, nullptr, &s->dslPackRife);

  VkDescriptorSetLayoutBinding bPackQ[3] = {
    {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  };
  VkDescriptorSetLayoutCreateInfo d2{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 3, bPackQ};
  d->createDsl(d->dev, &d2, nullptr, &s->dslPackQrgb);

  VkDescriptorSetLayoutBinding bBridge[5] = {
    {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  };
  VkDescriptorSetLayoutCreateInfo dBr{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 5, bBridge};
  d->createDsl(d->dev, &dBr, nullptr, &s->dslBridge);

  VkDescriptorSetLayoutBinding bBridgeGm[6] = {
    {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  };
  VkDescriptorSetLayoutCreateInfo dBrGm{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 6, bBridgeGm};
  d->createDsl(d->dev, &dBrGm, nullptr, &s->dslBridgeGm);

  VkDescriptorSetLayoutBinding bDecS1[6] = {
    {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  };
  VkDescriptorSetLayoutCreateInfo d3s1{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, s->useSplatFlow ? 6u : 5u, bDecS1};
  d->createDsl(d->dev, &d3s1, nullptr, &s->dslDecS1);

  VkDescriptorSetLayoutBinding bDec[2] = {
    {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  };
  VkDescriptorSetLayoutCreateInfo d3{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, bDec};
  d->createDsl(d->dev, &d3, nullptr, &s->dslDecS3);

  VkDescriptorSetLayoutBinding bDecRife[3] = {
    {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  };
  VkDescriptorSetLayoutCreateInfo d3r{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 3, bDecRife};
  d->createDsl(d->dev, &d3r, nullptr, &s->dslDecRife);

  VkDescriptorSetLayoutBinding bSplatFlow[6] = {
    {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  };
  VkDescriptorSetLayoutCreateInfo dSpFl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 6, bSplatFlow};
  d->createDsl(d->dev, &dSpFl, nullptr, &s->dslSplatFlow);

  VkDescriptorSetLayoutBinding bWarp[8] = {
    {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    {7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  };
  VkDescriptorSetLayoutCreateInfo d4{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 8, bWarp};
  d->createDsl(d->dev, &d4, nullptr, &s->dslWarp);

  VkDescriptorSetLayoutBinding bFgMv[19]{};
  if (s->useMv64) {
    for (uint32_t b = 0; b <= 9; b++) bFgMv[b] = {b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    for (uint32_t b = 10; b <= 12; b++) bFgMv[b] = {b, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    for (uint32_t b = 13; b <= 14; b++) bFgMv[b] = {b, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    for (uint32_t b = 15; b <= 16; b++) bFgMv[b] = {b, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    for (uint32_t b = 17; b <= 18; b++) bFgMv[b] = {b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dMv{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 19, bFgMv};
    d->createDsl(d->dev, &dMv, nullptr, &s->dslFgMv);
  } else {
    for (uint32_t b = 0; b <= 11; b++) bFgMv[b] = {b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    for (uint32_t b = 12; b <= 14; b++) bFgMv[b] = {b, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    for (uint32_t b = 15; b <= 16; b++) bFgMv[b] = {b, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dMv{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 17, bFgMv};
    d->createDsl(d->dev, &dMv, nullptr, &s->dslFgMv);
  }

  VkPushConstantRange pcrP{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
  VkPushConstantRange pcrPRife{VK_SHADER_STAGE_COMPUTE_BIT, 0, 20};
  VkPushConstantRange pcrBrGm{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
  VkPushConstantRange pcrDecS1{VK_SHADER_STAGE_COMPUTE_BIT, 0, 28};
  VkPushConstantRange pcrDecS3{VK_SHADER_STAGE_COMPUTE_BIT, 0, 12};
  VkPushConstantRange pcrDecRife{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
  VkPushConstantRange pcrSpFl{VK_SHADER_STAGE_COMPUTE_BIT, 0, 20};
  VkPushConstantRange pcrW{VK_SHADER_STAGE_COMPUTE_BIT, 0, 28};
  VkPushConstantRange pcrMv{VK_SHADER_STAGE_COMPUTE_BIT, 0, 56};
  VkPipelineLayoutCreateInfo plPS1{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &s->dslPackS1, 1, &pcrP};
  VkPipelineLayoutCreateInfo plPRife{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &s->dslPackRife, 1, &pcrPRife};
  VkPipelineLayoutCreateInfo plPQ{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &s->dslPackQrgb, 1, &pcrP};
  VkPipelineLayoutCreateInfo plBr{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &s->dslBridge, 1, &pcrBrGm};
  VkPipelineLayoutCreateInfo plBrGm{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &s->dslBridgeGm, 1, &pcrBrGm};
  VkPipelineLayoutCreateInfo plDS1{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &s->dslDecS1, 1, &pcrDecS1};
  VkPipelineLayoutCreateInfo plDS3{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &s->dslDecS3, 1, &pcrDecS3};
  VkPipelineLayoutCreateInfo plDRife{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &s->dslDecRife, 1, &pcrDecRife};
  VkPipelineLayoutCreateInfo plSpFl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &s->dslSplatFlow, 1, &pcrSpFl};
  VkPipelineLayoutCreateInfo plW{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &s->dslWarp, 1, &pcrW};
  VkPipelineLayoutCreateInfo plMv{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &s->dslFgMv, 1, &pcrMv};
  d->createPl(d->dev, &plPS1, nullptr, &s->plPackS1);
  d->createPl(d->dev, &plPRife, nullptr, &s->plPackRife);
  d->createPl(d->dev, &plPQ, nullptr, &s->plPackQrgb);
  d->createPl(d->dev, &plBr, nullptr, &s->plBridge);
  d->createPl(d->dev, &plBrGm, nullptr, &s->plBridgeGm);
  d->createPl(d->dev, &plDS1, nullptr, &s->plDecS1);
  d->createPl(d->dev, &plDS3, nullptr, &s->plDecS3);
  d->createPl(d->dev, &plDRife, nullptr, &s->plDecRife);
  d->createPl(d->dev, &plSpFl, nullptr, &s->plSplatFlow);
  d->createPl(d->dev, &plW, nullptr, &s->plWarp);
  d->createPl(d->dev, &plMv, nullptr, &s->plFgMv);

  uint32_t specHdrMode = s->isHdrFloat ? 1u : (s->isPq ? 2u : 0u);
  VkSpecializationMapEntry hdrEnt{0, 0, sizeof(uint32_t)};
  VkSpecializationInfo hdrSpec{1, &hdrEnt, sizeof(specHdrMode), &specHdrMode};
  if (s->s1.buf != VK_NULL_HANDLE) {
    mkCompPipe(d, pack_mlfi_s1_spv, sizeof(pack_mlfi_s1_spv), s->plPackS1, &s->pPackS1, &hdrSpec);
    mkCompPipe(d, kBridgeMlfiSpv, sizeof(kBridgeMlfiSpv), s->plBridge, &s->pBridge);
  }
  if (s->hasFusedNpu) {
    if (s->fusedIsRife) {
      uint32_t prData0[2] = {specHdrMode, 0u};
      uint32_t prData1[2] = {specHdrMode, 1u};
      VkSpecializationMapEntry prEnts[2] = {{0, 0, sizeof(uint32_t)}, {1, 4, sizeof(uint32_t)}};
      VkSpecializationInfo prSpec0{2, prEnts, sizeof(prData0), prData0};
      VkSpecializationInfo prSpec1{2, prEnts, sizeof(prData1), prData1};
      mkCompPipe(d, pack_rife_spv, sizeof(pack_rife_spv), s->plPackRife, &s->pPackRife, &prSpec0);
      mkCompPipe(d, pack_rife_spv, sizeof(pack_rife_spv), s->plPackRife, &s->pPackRifeSmall, &prSpec1);
      mkCompPipe(d, decode_rife_spv, sizeof(decode_rife_spv), s->plDecRife, &s->pDecRife);
    } else {
      mkCompPipe(d, pack_mlfi_fused_spv, sizeof(pack_mlfi_fused_spv), s->plPackS1, &s->pPackFused, &hdrSpec);
    }
  }
  mkCompPipe(d, pack_mlfi_qrgb_spv, sizeof(pack_mlfi_qrgb_spv), s->plPackQrgb, &s->pPackQrgb, &hdrSpec);
  mkCompPipe(d, decode_mlfi_s1_spv, sizeof(decode_mlfi_s1_spv), s->plDecS1, &s->pDecS1);
  if (s->useSplatFlow) {
    uint32_t specFuse = 1u;
    VkSpecializationMapEntry dfEnt{0, 0, sizeof(uint32_t)};
    VkSpecializationInfo dfSpec{1, &dfEnt, sizeof(specFuse), &specFuse};
    mkCompPipe(d, decode_mlfi_s1_spv, sizeof(decode_mlfi_s1_spv), s->plDecS1, &s->pDecS1Splat, &dfSpec);
    uint32_t specSkipOcc = (s->hasFusedNpu && s->fusedIsRife) ? 1u : 0u;
    VkSpecializationMapEntry spEnt{0, 0, sizeof(uint32_t)};
    VkSpecializationInfo spSpec{1, &spEnt, sizeof(specSkipOcc), &specSkipOcc};
    mkCompPipe(d, splat_flow_spv, sizeof(splat_flow_spv), s->plSplatFlow, &s->pSplatFlow, &spSpec);
  }
  if (!s->hasFusedNpu || !s->fusedIsRife) {
    mkCompPipe(d, decode_mlfi_s3_spv, sizeof(decode_mlfi_s3_spv), s->plDecS3, &s->pDecS3);
  }
  /* Keep warp VkShaderModule alive for lazy VkSpecializationInfo pipeline variants (16x8 THREAD128)! */
  {
    const unsigned int* wSpv = s->use10BitWarp ? warp_mlfi_10bit_spv : (s->useHdrWarp ? warp_mlfi_hdr_spv : warp_mlfi_spv);
    size_t wBytes = s->use10BitWarp ? sizeof(warp_mlfi_10bit_spv) : (s->useHdrWarp ? sizeof(warp_mlfi_hdr_spv) : sizeof(warp_mlfi_spv));
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, wBytes, wSpv};
    d->createShaderModule(d->dev, &smci, nullptr, &s->smWarp);
    // Pre-warm primary specialized variant (zero first-frame compile hitch!)
    bool initRife = s->hasFusedNpu && s->fusedIsRife;
    bool initUnb  = s->hasFusedNpu && (s->fusedIsRife || s->fusedIsU8);
    s->pWarp = getWarpPipeline(d, s, initRife, false, initUnb, s->hudGuardEnabled, false);
  }
  d->pipeCache.save(d->dev, d->pcacheFns());

  VkDescriptorBufferInfo dbS1In[3]{}, dbS1Out[2]{}, dbS3In[3]{}, dbS3Out[2]{};
  VkDescriptorBufferInfo dbFusedIn[3]{}, dbFusedFlow[2]{}, dbFusedWt[2]{};
  VkDescriptorBufferInfo dbCut[3]{};
  for (int p = 0; p < 3; p++) {
    dbS1In[p] = {s->s1.buf, s->s1.inOff[p], s->s1.bytes[0]};
    dbS3In[p] = {s->s3.buf, s->s3.inOff[p], s->s3.bytes[0]};
    dbCut[p]  = {s->cutBuf, (VkDeviceSize)p * 256ULL, 16};
    if (s->hasFusedNpu) {
      dbFusedIn[p] = {s->fused.buf, s->fused.inOff[p], s->fused.bytes[0]};
    }
    if (p < 2) {
      dbS1Out[p] = {s->s1.buf, s->s1.outOff[p][1], s->s1.bytes[1]};
      dbS3Out[p] = {s->s3.buf, s->s3.outOff[p][1], s->s3.bytes[1]};
      if (s->hasFusedNpu) {
        dbFusedFlow[p] = {s->fused.buf, s->fused.outOff[p][s->fusedFlowIdx], s->fused.bytes[s->fusedFlowIdx]};
        dbFusedWt[p]   = {s->fused.buf, s->fused.outOff[p][s->fusedWtIdx], s->fused.bytes[s->fusedWtIdx]};
      }
    }
  }

  for (int p = 0; p < 2; p++) {
    VkDescriptorImageInfo diW{VK_NULL_HANDLE, s->weightsView[p], VK_IMAGE_LAYOUT_GENERAL};

    VkDescriptorSetAllocateInfo da2{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->dpool, 1, &s->dslDecS3};
    d->allocDs(d->dev, &da2, &s->dsDecS3[p]);
    d->allocDs(d->dev, &da2, &s->dsDecS3Cross[p]);
    if (s->s3.buf != VK_NULL_HANDLE) {
      VkWriteDescriptorSet w4[4] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS3[p], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbS3Out[p], nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS3[p], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diW, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS3Cross[p], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbS3Out[p ^ 1], nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS3Cross[p], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diW, nullptr, nullptr},
      };
      d->updateDs(d->dev, 4, w4, 0, nullptr);
    }

    if (s->hasFusedNpu) {
      VkDescriptorImageInfo diWF{VK_NULL_HANDLE, s->weightsFusedView[p] ? s->weightsFusedView[p] : s->weightsView[p], VK_IMAGE_LAYOUT_GENERAL};
      if (s->fusedIsRife) {
        VkDescriptorSetAllocateInfo da2r{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->dpool, 1, &s->dslDecRife};
        d->allocDs(d->dev, &da2r, &s->dsDecS3Fused[p]);
        VkWriteDescriptorSet w2r[3] = {
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS3Fused[p], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbFusedWt[p], nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS3Fused[p], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diWF, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS3Fused[p], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbFusedFlow[p], nullptr},
        };
        d->updateDs(d->dev, 3, w2r, 0, nullptr);
      } else {
        VkDescriptorSetAllocateInfo da2f{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->dpool, 1, &s->dslDecS3};
        d->allocDs(d->dev, &da2f, &s->dsDecS3Fused[p]);
        VkWriteDescriptorSet w2f[2] = {
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS3Fused[p], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbFusedWt[p], nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS3Fused[p], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diWF, nullptr, nullptr},
        };
        d->updateDs(d->dev, 2, w2f, 0, nullptr);
      }
    }
  }

  for (int i = 0; i < 4; i++) {
    int a = i, b = (i + 1) % 4;
    VkDescriptorImageInfo diA{s->samp, s->histView[a], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo diB{s->samp, s->histView[b], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo diLumaA{s->samp, s->lumaPyrView[a], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo diLumaB{s->samp, s->lumaPyrView[b], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo diLumaOut{VK_NULL_HANDLE, s->lumaPyrView[i], VK_IMAGE_LAYOUT_GENERAL};

    for (int p = 0; p < 2; p++) {
      VkDescriptorImageInfo diFl{VK_NULL_HANDLE, s->flowView[p], VK_IMAGE_LAYOUT_GENERAL};
      VkDescriptorImageInfo diPrevFl{s->samp, s->flowView[p ^ 1], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
      VkDescriptorBufferInfo dbSpWorkDec{s->splatWorkBuf, 0, 13ULL * 240 * 135 * 4};
      if (s->s1.buf) {
        VkDescriptorSetAllocateInfo da1{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->dpool, 1, &s->dslDecS1};
        d->allocDs(d->dev, &da1, &s->dsDecS1[i][p]);
        VkWriteDescriptorSet w1[6] = {
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS1[i][p], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbS1Out[p], nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS1[i][p], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diFl, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS1[i][p], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diLumaA, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS1[i][p], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diLumaB, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS1[i][p], 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diPrevFl, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS1[i][p], 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbSpWorkDec, nullptr},
        };
        d->updateDs(d->dev, s->useSplatFlow ? 6u : 5u, w1, 0, nullptr);
      }
      if (s->hasFusedNpu) {
        VkDescriptorImageInfo diFlFused{VK_NULL_HANDLE, s->useSplatFlow ? s->flowRawView : s->flowView[p], VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorSetAllocateInfo da1f{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->dpool, 1, &s->dslDecS1};
        d->allocDs(d->dev, &da1f, &s->dsDecS1Fused[i][p]);
        VkWriteDescriptorSet w1f[6] = {
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS1Fused[i][p], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbFusedFlow[p], nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS1Fused[i][p], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diFlFused, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS1Fused[i][p], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diLumaA, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS1Fused[i][p], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diLumaB, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS1Fused[i][p], 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diPrevFl, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsDecS1Fused[i][p], 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbSpWorkDec, nullptr},
        };
        d->updateDs(d->dev, s->useSplatFlow ? 6u : 5u, w1f, 0, nullptr);
      }
      if (s->useSplatFlow) {
        VkDescriptorImageInfo diFlRaw{s->samp, s->flowRawView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo diSpOccOut{VK_NULL_HANDLE, s->splatOccView[p], VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo dbSpWork{s->splatWorkBuf, 0, 13ULL * 240 * 135 * 4};
        VkDescriptorSetAllocateInfo daSp{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->dpool, 1, &s->dslSplatFlow};
        d->allocDs(d->dev, &daSp, &s->dsSplatFlow[i][p]);
        // Wave 2: Bind 480x270 R8 L2-resident diLumaA/B instead of 1080p diA/B (>16x BW cut!)
        VkWriteDescriptorSet wSp[6] = {
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsSplatFlow[i][p], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diFlRaw, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsSplatFlow[i][p], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diLumaA, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsSplatFlow[i][p], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diLumaB, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsSplatFlow[i][p], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diFl, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsSplatFlow[i][p], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diSpOccOut, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsSplatFlow[i][p], 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbSpWork, nullptr},
        };
        d->updateDs(d->dev, 6, wSp, 0, nullptr);
      }
    }

    VkDescriptorSetAllocateInfo daQ{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->dpool, 1, &s->dslPackQrgb};
    d->allocDs(d->dev, &daQ, &s->dsPackQrgb[i]);
    VkDescriptorBufferInfo dbQ = s->qRgbBuf[i] ? VkDescriptorBufferInfo{s->qRgbBuf[i], 0, 480ULL * 270 * 4}
                                               : VkDescriptorBufferInfo{s->cutBuf, 0, 256ULL};
    VkWriteDescriptorSet wQ[3] = {
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPackQrgb[i], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diA, nullptr, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPackQrgb[i], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbQ, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPackQrgb[i], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diLumaOut, nullptr, nullptr},
    };
    d->updateDs(d->dev, 3, wQ, 0, nullptr);

    VkDescriptorImageInfo diSmallPrev{s->sampNear, s->histSmallView[a], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo diSmallCur{VK_NULL_HANDLE, s->histSmallView[b], VK_IMAGE_LAYOUT_GENERAL};

    for (int p = 0; p < 3; p++) {
      if (s->s1.buf) {
        VkDescriptorSetAllocateInfo daS1{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->dpool, 1, &s->dslPackS1};
        d->allocDs(d->dev, &daS1, &s->dsPackS1[i][p]);
        VkWriteDescriptorSet wS1[3] = {
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPackS1[i][p], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diA, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPackS1[i][p], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diB, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPackS1[i][p], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbS1In[p], nullptr},
        };
        d->updateDs(d->dev, 3, wS1, 0, nullptr);

        if (p < 2) {
          VkDescriptorSetAllocateInfo daBr{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->dpool, 1, &s->dslBridge};
          d->allocDs(d->dev, &daBr, &s->dsBridge[i][p]);
          VkWriteDescriptorSet wBr[5] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsBridge[i][p], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diA, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsBridge[i][p], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diB, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsBridge[i][p], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbS1Out[p], nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsBridge[i][p], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbS3In[p], nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsBridge[i][p], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbCut[p], nullptr},
          };
          d->updateDs(d->dev, 5, wBr, 0, nullptr);
        }
      }

      if (s->hasFusedNpu) {
        if (s->fusedIsRife) {
          VkDescriptorSetAllocateInfo daPr{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->dpool, 1, &s->dslPackRife};
          d->allocDs(d->dev, &daPr, &s->dsPackFused[i][p]);
          VkWriteDescriptorSet wPr[6] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPackFused[i][p], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diA, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPackFused[i][p], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diB, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPackFused[i][p], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbFusedIn[p], nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPackFused[i][p], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbCut[p], nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPackFused[i][p], 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diSmallPrev, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPackFused[i][p], 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diSmallCur, nullptr, nullptr},
          };
          d->updateDs(d->dev, 6, wPr, 0, nullptr);
        } else {
          VkDescriptorSetAllocateInfo daPf{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->dpool, 1, &s->dslPackS1};
          d->allocDs(d->dev, &daPf, &s->dsPackFused[i][p]);
          VkWriteDescriptorSet wPf[3] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPackFused[i][p], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diA, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPackFused[i][p], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diB, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPackFused[i][p], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbFusedIn[p], nullptr},
          };
          d->updateDs(d->dev, 3, wPf, 0, nullptr);
        }
      }
    }

    for (int p = 0; p < 2; p++) {
      VkDescriptorImageInfo diFl{s->samp, s->flowView[p], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
      VkDescriptorImageInfo diWtFused{s->samp, s->weightsFusedView[p] ? s->weightsFusedView[p] : s->weightsView[p], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
      VkDescriptorImageInfo diSplatOcc{s->samp, s->splatOccView[p], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
      VkDescriptorImageInfo diGen{VK_NULL_HANDLE, s->genView[p], VK_IMAGE_LAYOUT_GENERAL};
      VkDescriptorImageInfo diHudPrev{s->samp, s->hudMaskView[p ^ 1], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
      VkDescriptorImageInfo diHudOut{VK_NULL_HANDLE, s->hudMaskView[p], VK_IMAGE_LAYOUT_GENERAL};

      VkDescriptorSetAllocateInfo daW{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->dpool, 1, &s->dslWarp};
      if (s->genView[p] != VK_NULL_HANDLE) {
        d->allocDs(d->dev, &daW, &s->dsWarp[i][p]);
        VkWriteDescriptorSet wW[8] = {
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarp[i][p], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diA, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarp[i][p], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diB, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarp[i][p], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diFl, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarp[i][p], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diWtFused, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarp[i][p], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diGen, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarp[i][p], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diSplatOcc, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarp[i][p], 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diHudPrev, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarp[i][p], 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diHudOut, nullptr, nullptr},
        };
        d->updateDs(d->dev, 8, wW, 0, nullptr);
      }

      if (s->canDirectWarp) {
        size_t nImg = s->realViews.size();
        s->dsWarpDir[i][p].resize(nImg, VK_NULL_HANDLE);
        for (size_t k = 0; k < nImg; k++) {
          VkDescriptorImageInfo diDir{VK_NULL_HANDLE, s->realViews[k], VK_IMAGE_LAYOUT_GENERAL};
          d->allocDs(d->dev, &daW, &s->dsWarpDir[i][p][k]);
          VkWriteDescriptorSet wD[8] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpDir[i][p][k], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diA, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpDir[i][p][k], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diB, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpDir[i][p][k], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diFl, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpDir[i][p][k], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diWtFused, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpDir[i][p][k], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diDir, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpDir[i][p][k], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diSplatOcc, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpDir[i][p][k], 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diHudPrev, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsWarpDir[i][p][k], 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diHudOut, nullptr, nullptr},
          };
          d->updateDs(d->dev, 8, wD, 0, nullptr);
        }
      }
    }
  }

  VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, d->qf};
  d->createCmdPool(d->dev, &cpci, nullptr, &s->cmdPool);
  VkCommandBuffer cbs[5]{};
  VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, s->cmdPool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 5};
  d->allocCb(d->dev, &cbai, cbs);
  s->cbPack[0] = cbs[0]; s->cbPack[1] = cbs[1]; s->cbPack[2] = cbs[2];
  s->cbWarp[0] = cbs[3]; s->cbWarp[1] = cbs[4];

  d->createCmdPool(d->dev, &cpci, nullptr, &s->bridgeCmdPool);
  VkCommandBufferAllocateInfo bcbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, s->bridgeCmdPool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  d->allocCb(d->dev, &bcbai, &s->cbBridge);

  s->useDedicatedWarpQ = (d->warpQ != VK_NULL_HANDLE) &&
                         (d->warpQf == d->qf || d->warpQHasGfx || s->canDirectWarp || s->canCopyGen);
  s->warpQCanPresent = false;
  if (s->useDedicatedWarpQ && d->warpQ != VK_NULL_HANDLE && s->surface != VK_NULL_HANDLE && d->id && d->id->getSurfSupport) {
    VkBool32 sup = VK_FALSE;
    if (d->id->getSurfSupport(d->pdev, d->warpQf, s->surface, &sup) == VK_SUCCESS && sup == VK_TRUE) {
      s->warpQCanPresent = true;
    }
  }
  if (eff1F) {
    VkCommandPoolCreateInfo presCpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                     VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                     s->useDedicatedWarpQ ? d->warpQf : d->qf};
    d->createCmdPool(d->dev, &presCpci, nullptr, &s->presCmdPool);
    VkCommandBufferAllocateInfo pcbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, s->presCmdPool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 2};
    d->allocCb(d->dev, &pcbai, s->cbPresWarp);
  }

  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
  d->createFence(d->dev, &fci, nullptr, &s->fenceBridge);
  if (d->createQueryPool && d->tsPeriodNs > 0.0f) {
    VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 30, 0};
    d->createQueryPool(d->dev, &qci, nullptr, &s->qpool);
  }
  VkSemaphoreCreateInfo smci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, nullptr, 0};
  for (int i = 0; i < 3; i++) {
    d->createFence(d->dev, &fci, nullptr, &s->fencePack[i]);
    s->packInFlight[i] = false;
    s->packSubmitMs[i] = 0.0;
    s->packTsValid[i] = false;
    d->createSem(d->dev, &smci, nullptr, &s->semReal[i]);
  }
  for (int i = 0; i < 2; i++) {
    d->createFence(d->dev, &fci, nullptr, &s->fenceWarp[i]);
    d->createSem(d->dev, &smci, nullptr, &s->semPackDone[i]);
    d->createSem(d->dev, &smci, nullptr, &s->semAcq[i]);
    d->createSem(d->dev, &smci, nullptr, &s->semAcq2[i]);
    d->createSem(d->dev, &smci, nullptr, &s->semGen[i]);
    d->createSem(d->dev, &smci, nullptr, &s->semGen2[i]);
  }

  /* Probe VK_EXT_present_timing (read-only refreshDuration/VRR query by default; HW present-time scheduling strictly opt-in via VELA_NPUFG_HW_PRESENT_TIME=1!) */
  s->displayTimingActive = false;
  s->presentTimingActive = false;
  s->refreshDurationNs = 0;
  s->refreshIntervalNs = 0;
  s->ptTimeDomainId = 0;
  s->ptDomainIsMonotonic = false;
  s->ptAutoPid2 = 0;
  s->vrrNativeRefreshInterval = false;
  s->fixedRefreshConfirmed = false;
  s->obsRefreshNs = 0;
  s->obsWinCnt = 0;
  s->obsWinIdx = 0;
  s->obsHigherCnt = 0;
  s->nextDtPresentId = 1;
  s->lastActualPresentNs = 0;
  s->lastTargetPresentNs = 0;
  if (d->hasPresentTiming && s->swapHasPresentTiming &&
      d->getSwapchainTimingPropertiesEXT && s->sc != VK_NULL_HANDLE) {
    if (s->useHwPresentTime && d->setSwapchainPresentTimingQueueSizeEXT) {
      d->setSwapchainPresentTimingQueueSizeEXT(d->dev, s->sc, 16u);
    }
    VelaSwapchainTimingPropsEXT tp{kStSwapchainTimingPropsExt, nullptr, 0, 0};
    uint64_t tpCtr = 0;
    if (d->getSwapchainTimingPropertiesEXT(d->dev, s->sc, &tp, &tpCtr) == VK_SUCCESS &&
        tp.refreshDuration >= 2000000ULL && tp.refreshDuration <= 50000000ULL) {
      s->refreshDurationNs = tp.refreshDuration;
      s->refreshIntervalNs = tp.refreshInterval;
      s->presentTimingActive = true;
      if (s->vrrEnvOverride < 0) {
        bool natVrr = isPresentTimingVrr(tp.refreshDuration, tp.refreshInterval);
        bool natFixed = (tp.refreshInterval > 0ULL && tp.refreshInterval == tp.refreshDuration);
        s->fixedRefreshConfirmed = natFixed;
        if (natVrr) {
          s->vrrDetected = true;
          s->vrrNativeRefreshInterval = true;
        } else if (natFixed && !s->vrrEnvForced) {
          s->vrrDetected = false;
        }
      }
      probePresentTimingDomains(d, s);
    }
  }
  if (d->hasDisplayTiming && d->getRefreshCycleDuration && d->getPastPresentationTiming && s->sc != VK_NULL_HANDLE) {
    VkRefreshCycleDurationGOOGLE rcd{};
    if (d->getRefreshCycleDuration(d->dev, s->sc, &rcd) == VK_SUCCESS &&
        rcd.refreshDuration >= 2000000ULL && rcd.refreshDuration <= 50000000ULL) {
      if (s->refreshDurationNs == 0) s->refreshDurationNs = rcd.refreshDuration;
      s->displayTimingActive = true;
    }
  }

  s->packRingDepth = (eff1F && (s->hasFusedNpu ? s->fused.hasPp3 : (s->s1.hasPp3 && s->s3.hasPp3))) ? 3 : 2;
  for (int i = 0; i < 3; i++) s->helpers[i] = std::thread(bridgeHelperLoop, s, i);
  if (eff1F) {
    s->presStop = false; s->presBusy = false; s->presHead = 0; s->presCnt = 0;
    s->presSlotBusy[0] = s->presSlotBusy[1] = s->presSlotBusy[2] = false;
    s->outStop = false; s->outBusy = false; s->outFlushNow = false;
    s->outSlotBusy[0] = s->outSlotBusy[1] = false;
    s->subOutHead = 0; s->subOutCnt = 0; s->subOutParity = 0; s->presentSeq = 0;
    s->nextSlotTargetNs = 0; s->lastTargetVbNs = 0;
    s->prevDtVrrNs = 0; s->inLfcZone = false; s->lfcDipStartMs = 0.0; s->lfcExitStartMs = 0.0;
    s->lastSubmittedPid.store(0, std::memory_order_relaxed);
    s->lastSubmittedPid2.store(0, std::memory_order_relaxed);
    s->lastPresErr.store((int)VK_SUCCESS, std::memory_order_relaxed);
    s->needSeedHist = false;
    s->outThread = std::thread(outPresenterLoop, s);
    s->presThread = std::thread(presenterLoop, s);
  } else {
    if (s->asyncMode) s->worker = std::thread(npuWorkerLoop, s);
    if (s->useHeldReal) s->pacer = std::thread(pacerLoop, s);
  }
  s->tFirst = now_ms();
  s->retryBackoffMs = 2000.0;
  s->retryAfterMs = 0.0;
  s->active = true;
  {
    std::lock_guard<std::mutex> mlk(d->fgMeta.mu);
    d->fgMeta.enabled = s->gameMvEnabled;
    d->fgMeta.activeSwaps++;
    gFgActive.fetch_add(1, std::memory_order_release);
  }
  double dtHz = s->refreshDurationNs > 0 ? (1e9 / (double)s->refreshDurationNs) : 0.0;
  LOGF("ACTIVE! FrameGen 2.4 %ux%u fmt=%d hdrF=%d pq=%d warp=%s(dir=%d) mult=%dx(auto=%d,tgt=%d) ring=%d s3=%ux%u mv=%ux%u(mv64=%d) 1f=%d held=%d pace=%d dt=%s(%.1fHz,vrr=%d,hwPt=%d,pid2=%d/%d) pm=%d warpQ=%d(hi=%d,pres=%d) wShift=%d qt=%d fused=%d(%s:%ux%u/s1=%ux%u/%s,r415=%d,pp2=%d,pp3=%d,splat=%d) hud=%d(%ux%u) @%s + @%s (async=%d, bridge=%s, gmBr=%s, gamemv=%d, skipS1=%d, copy=%d/%d, swapRB=%d, cut=%.2f, lowLat=%d, %zu swapchain imgs)",
       s->W, s->H, (int)s->fmt, s->isHdrFloat, (int)s->isPq, s->use10BitWarp ? "10bit" : (s->useHdrWarp ? "hdr16f" : "sdr8"),
       (int)s->canDirectWarp, s->fgMult, (int)s->autoMult, s->targetFps, s->packRingDepth, s->s3W, s->s3H, s->mvW, s->mvH, (int)s->useMv64, (int)eff1F, (int)s->useHeldReal, (int)s->pacerEnabled,
       s->presentTimingActive ? "ext" : (s->displayTimingActive ? "google" : "off"), dtHz, (int)s->vrrDetected, (int)s->useHwPresentTime,
       (int)s->swapHasPresentId2, (int)s->swapHasPresentWait2,
       (int)s->presentMode, (int)(d->warpQ != VK_NULL_HANDLE), (int)d->hasHighPrioWarpQ, (int)s->warpQCanPresent,
       s->waitPidShift, s->queueTarget, (int)s->hasFusedNpu,
       s->hasFusedNpu ? s->fusedSockName.c_str() : "none", s->fusedInW, s->fusedInH, s->fusedS1W, s->fusedS1H,
       s->fusedIsRife ? "rife-u8" : (s->fusedIsU8 ? "u8" : "fp16"), (int)s->fusedIsRife415, (int)s->fused.hasPp2, (int)s->fused.hasPp3, (int)s->useSplatFlow,
       (int)s->hudGuardEnabled, hudW, hudH,
       sockS1.c_str(), sockS3.c_str(),
       (int)s->asyncMode, s->gpuBridge ? "gpu" : "cpu", s->gpuBridgeGm ? (s->useMv64 ? "fused-mv64" : "gpu-inpack") : "cpu",
       (int)s->gameMvEnabled, (int)s->skipS1OnGameMv,
       (int)s->canCopy, (int)s->canCopyGen, s->canDirectWarp ? s->swapRB : s->swapRBGen, s->cutThresh, (int)s->lowLatJit, s->realImgs.size());
  return true;
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_CreateSwapchain(VkDevice dev, const VkSwapchainCreateInfoKHR* pCI, const VkAllocationCallbacks* pA, VkSwapchainKHR* pSC) {
  DevData* d = nullptr;
  std::shared_ptr<FgSwapState> oldS;
  bool otherActiveSwap = false;
  uint64_t newArea = (uint64_t)pCI->imageExtent.width * (uint64_t)pCI->imageExtent.height;
  {
    std::lock_guard<std::mutex> lk(gMu);
    d = gDev[dispKey(dev)];
    if (pCI->oldSwapchain != VK_NULL_HANDLE) {
      auto it = gSwap.find(pCI->oldSwapchain);
      if (it != gSwap.end()) oldS = it->second;
    }
    for (const auto& kv : gSwap) {
      if (kv.first == pCI->oldSwapchain || !kv.second || kv.second->d != d) continue;
      uint64_t exArea = (uint64_t)kv.second->W * (uint64_t)kv.second->H;
      if ((kv.second->active || kv.second->wantActive) && exArea >= newArea) {
        otherActiveSwap = true;
        break;
      }
    }
  }
  /* Flush AND teardown oldSwapchain BEFORE allocating new swapchain (halves resize peak VRAM & prevents WSI deadlocks!) */
  if (oldS) {
    teardownFgResources(d, oldS.get());
    if (d) {
      bool hasRetired = false;
      {
        std::lock_guard<std::mutex> mlk(d->fgMeta.mu);
        hasRetired = !d->fgMeta.retired.empty();
      }
      if (hasRetired && d->devWaitIdle) {
        { AllQueuesLock qlk(d); d->devWaitIdle(d->dev); }
        std::lock_guard<std::mutex> mlk(d->fgMeta.mu);
        gcRetiredMetaRings(d, true);
      }
    }
  }

  /* Exclude 2D launchers / helpers, tiny swapchains (< 800*450 unless forced), and secondary aux swapchains! */
  const bool forceEnable = (getenv("VELA_NPUFG_FORCE_ENABLE") && atoi(getenv("VELA_NPUFG_FORCE_ENABLE")) != 0);
  const bool smallSwap = (!forceEnable) &&
                         (pCI->imageExtent.width < 640 || pCI->imageExtent.height < 400 || newArea < 800ULL * 450ULL);
  if (isExcludedProcess() || smallSwap || otherActiveSwap) {
    return d->createSwapchain(dev, pCI, pA, pSC);
  }

  VkSwapchainCreateInfoKHR modCI = *pCI;
  bool canRun = true;
  bool addedStorage = false;
  bool addedMutable = false;
  const char* liveEnv = getenv("VELA_NPUFG_LIVE_FILE");
  /* Check live standby state BEFORE touching presentMode or minImageCount so standby never forces FIFO or extra buffers! */
  int liveMultCreate = -1, liveTgtCreate = -1;
  bool fgEnabledAtCreate = (liveEnv && liveEnv[0])
      ? readLiveFgEnabled(liveEnv, nullptr, nullptr, nullptr, nullptr, &liveMultCreate, nullptr, nullptr, nullptr, nullptr, nullptr, &liveTgtCreate)
      : true;
  const char* multCreateEnv = getenv("VELA_FG_MULT");
  if (!multCreateEnv || !multCreateEnv[0]) multCreateEnv = getenv("VELA_NPUFG_MULT");
  bool envWants3x = multCreateEnv && (strncmp(multCreateEnv, "auto", 4) == 0 || strncmp(multCreateEnv, "AUTO", 4) == 0 || atoi(multCreateEnv) >= 3);
  const char* tfCreateEnv = getenv("VELA_NPUFG_TARGET_FPS");
  bool envWantsTarget = tfCreateEnv && atoi(tfCreateEnv) >= 45;
  bool liveWants3x = (liveMultCreate == 0 || liveMultCreate >= 3 || liveTgtCreate >= 45);
  bool pp3Disabled = (getenv("VELA_NPUFG_PP3") && atoi(getenv("VELA_NPUFG_PP3")) == 0);
  /* B4 fg_2x + VRAM fix: 7 images for 2x (6 only if pp3==0), 8 images for 3x/4x/auto/targetFps! */
  bool want3xPool = fgEnabledAtCreate && (envWants3x || envWantsTarget || liveWants3x);
  uint32_t wantImgs = fgEnabledAtCreate ? (want3xPool ? 8u : (pp3Disabled ? 6u : 7u)) : pCI->minImageCount;
  if (fgEnabledAtCreate) {
    uint32_t minNeed = pCI->minImageCount + 3u;
    if (wantImgs < minNeed) wantImgs = minNeed;
    if (wantImgs > 8u) wantImgs = 8u;
  }
  VkImageUsageFlags needUsage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  bool fmtNativeStorage = (pCI->imageFormat == VK_FORMAT_R16G16B16A16_SFLOAT ||
                           pCI->imageFormat == VK_FORMAT_R8G8B8A8_UNORM ||
                           (d->hasWriteWithoutFmt && (pCI->imageFormat == VK_FORMAT_B8G8R8A8_UNORM ||
                                                      pCI->imageFormat == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
                                                      pCI->imageFormat == VK_FORMAT_A2R10G10B10_UNORM_PACK32))) &&
                          hasStorageFmt(d, pCI->imageFormat);
  bool fmtMutableStorage = (pCI->imageFormat == VK_FORMAT_B8G8R8A8_UNORM ||
                            pCI->imageFormat == VK_FORMAT_B8G8R8A8_SRGB ||
                            pCI->imageFormat == VK_FORMAT_R8G8B8A8_SRGB);
  struct VelaSwapchainPresentModesCI {
    VkStructureType sType;
    const void* pNext;
    uint32_t presentModeCount;
    const VkPresentModeKHR* pPresentModes;
  };
  constexpr VkStructureType kStSwapchainPresentModesCI = (VkStructureType)1000275001;
  bool hasAppFmtList = false;
  bool appFmtListHasBgraUnorm = false;
  bool appFmtListHasRgbaUnorm = false;
  const VelaSwapchainPresentModesCI* appPmCI = nullptr;
  for (const auto* n = (const VkBaseInStructure*)pCI->pNext; n; n = n->pNext) {
    if (n->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) {
      hasAppFmtList = true;
      const auto* fl = (const VkImageFormatListCreateInfo*)n;
      if (fl->pViewFormats) {
        for (uint32_t fi = 0; fi < fl->viewFormatCount; fi++) {
          if (fl->pViewFormats[fi] == VK_FORMAT_B8G8R8A8_UNORM) appFmtListHasBgraUnorm = true;
          if (fl->pViewFormats[fi] == VK_FORMAT_R8G8B8A8_UNORM) appFmtListHasRgbaUnorm = true;
        }
      }
    } else if (n->sType == kStSwapchainPresentModesCI) {
      appPmCI = (const VelaSwapchainPresentModesCI*)n;
    }
  }
  auto pmAllowed = [&](VkPresentModeKHR pm) -> bool {
    if (!appPmCI || appPmCI->presentModeCount == 0 || !appPmCI->pPresentModes) return true;
    for (uint32_t i = 0; i < appPmCI->presentModeCount; i++) {
      if (appPmCI->pPresentModes[i] == pm) return true;
    }
    return false;
  };
  VkFormat viewFmts[2] = { pCI->imageFormat,
                         (d->hasWriteWithoutFmt && pCI->imageFormat == VK_FORMAT_B8G8R8A8_SRGB && hasStorageFmt(d, VK_FORMAT_B8G8R8A8_UNORM))
                             ? VK_FORMAT_B8G8R8A8_UNORM : VK_FORMAT_R8G8B8A8_UNORM };
  VkImageFormatListCreateInfo fmtList{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO, modCI.pNext, 2, viewFmts};
  bool isUpscaledSwap = false;
  uint32_t initSurfW = 0, initSurfH = 0;
  if (d->id->getSurfCaps) {
    VkSurfaceCapabilitiesKHR caps{};
    if (d->id->getSurfCaps(d->pdev, pCI->surface, &caps) == VK_SUCCESS) {
      if (caps.currentExtent.width > 0 && caps.currentExtent.width != UINT32_MAX &&
          caps.currentExtent.height > 0 && caps.currentExtent.height != UINT32_MAX &&
          (caps.currentExtent.width != pCI->imageExtent.width || caps.currentExtent.height != pCI->imageExtent.height)) {
        isUpscaledSwap = true;
        initSurfW = caps.currentExtent.width;
        initSurfH = caps.currentExtent.height;
      }
      if ((caps.supportedUsageFlags & needUsage) == needUsage) {
        modCI.imageUsage |= needUsage;
        /* Standby UBWC Preservation: ONLY inject STORAGE_BIT / MUTABLE_FORMAT_BIT when FrameGen starts ON!
         * Live OFF->ON transitions trigger a clean 1-shot OUT_OF_DATE recreate (with indirect-warp fallback). */
        if (fgEnabledAtCreate && (caps.supportedUsageFlags & VK_IMAGE_USAGE_STORAGE_BIT)) {
          bool srgbViaAppList = (pCI->flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR) &&
                                ((pCI->imageFormat == VK_FORMAT_B8G8R8A8_SRGB && appFmtListHasBgraUnorm && d->hasWriteWithoutFmt && hasStorageFmt(d, VK_FORMAT_B8G8R8A8_UNORM)) ||
                                 (pCI->imageFormat == VK_FORMAT_R8G8B8A8_SRGB && appFmtListHasRgbaUnorm && hasStorageFmt(d, VK_FORMAT_R8G8B8A8_UNORM)));
          if (fmtNativeStorage || srgbViaAppList ||
              ((pCI->imageUsage & VK_IMAGE_USAGE_STORAGE_BIT) && (pCI->flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR))) {
            modCI.imageUsage |= VK_IMAGE_USAGE_STORAGE_BIT;
            addedStorage = true;
          } else if (fmtMutableStorage && d->hasSwapMutableFmt && !hasAppFmtList) {
            modCI.imageUsage |= VK_IMAGE_USAGE_STORAGE_BIT;
            modCI.flags |= VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR;
            modCI.pNext = &fmtList;
            addedStorage = true;
            addedMutable = true;
          }
        }
      } else {
        canRun = false;
      }
      if (canRun && fgEnabledAtCreate) {
        uint32_t clamped = std::max(wantImgs, std::max(caps.minImageCount, pCI->minImageCount));
        if (caps.maxImageCount > 0 && clamped > caps.maxImageCount) clamped = caps.maxImageCount;
        modCI.minImageCount = clamped;
      }
    } else {
      modCI.imageUsage |= needUsage;
      if (fgEnabledAtCreate) modCI.minImageCount = wantImgs;
    }
  } else {
    modCI.imageUsage |= needUsage;
    if (fgEnabledAtCreate) modCI.minImageCount = wantImgs;
  }
  const char* mbEnv = getenv("VELA_NPUFG_MAILBOX");
  // Default false: use FIFO so SteamOS/Gamescope FPS limiters work, generated frames are never overwritten
  // before scanout, and VSync-OFF games (e.g. Kena DX12 requesting MAILBOX) never trigger pacerThread deadlocks.
  bool wantMailbox = mbEnv ? (atoi(mbEnv) != 0) : false;
  const char* flrEnv = getenv("VELA_NPUFG_FIFO_LATEST");
  // Default 0 (VK_PRESENT_MODE_FIFO_KHR): prevents 3x/4x drainNow bursts from silently dropping generated frames!
  bool wantFifoLatest = flrEnv ? (atoi(flrEnv) != 0) : false;
  bool triedFifoLatest = false;
  /* ONLY override presentMode (FIFO_LATEST_READY / FIFO) when FrameGen is actually enabled — NEVER in standby!
   * Gamescope 3.17 / Mesa 26.3.1: if app supplied VkSwapchainPresentModesCreateInfoEXT omitting FIFO_KHR,
   * shallow-clone the pNext chain replacing that node with an extended list appending FIFO_KHR! */
  std::vector<VkPresentModeKHR> extPmList;
  VelaSwapchainPresentModesCI clonedPmCI{};
  std::vector<std::vector<uint8_t>> clonedNodes;
  auto ensureFifoInPmList = [&]() {
    if (!appPmCI || pmAllowed(VK_PRESENT_MODE_FIFO_KHR)) return;
    extPmList.assign(appPmCI->pPresentModes, appPmCI->pPresentModes + appPmCI->presentModeCount);
    extPmList.push_back(VK_PRESENT_MODE_FIFO_KHR);
    clonedPmCI = *appPmCI;
    clonedPmCI.presentModeCount = (uint32_t)extPmList.size();
    clonedPmCI.pPresentModes = extPmList.data();
    /* Shallow-rebuild pNext chain up to appPmCI so we never mutate app's const pNext! */
    std::vector<const VkBaseInStructure*> prefix;
    for (const auto* n = (const VkBaseInStructure*)modCI.pNext; n; n = n->pNext) {
      if (n == (const VkBaseInStructure*)appPmCI) break;
      prefix.push_back(n);
    }
    const void* tail = appPmCI->pNext;
    clonedPmCI.pNext = tail;
    tail = &clonedPmCI;
    /* Only safe to shallow-clone known prefix nodes (fmtList is ours; if unknown app nodes precede appPmCI, leave appPmCI intact). */
    if (prefix.empty()) {
      modCI.pNext = tail;
    } else if (prefix.size() == 1 && prefix[0] == (const VkBaseInStructure*)&fmtList) {
      fmtList.pNext = tail;
      modCI.pNext = &fmtList;
    } else {
      /* Cannot safely clone arbitrary unknown preceding structs -> skip override to avoid VUID violation */
      extPmList.clear();
    }
  };
  if (canRun && fgEnabledAtCreate) {
    if (wantMailbox) {
      bool mbOk = true;
      if (d->id->getSurfPresentModes) {
        uint32_t pmCnt = 0;
        if (d->id->getSurfPresentModes(d->pdev, pCI->surface, &pmCnt, nullptr) == VK_SUCCESS && pmCnt > 0) {
          std::vector<VkPresentModeKHR> pms(pmCnt);
          d->id->getSurfPresentModes(d->pdev, pCI->surface, &pmCnt, pms.data());
          mbOk = (std::find(pms.begin(), pms.end(), VK_PRESENT_MODE_MAILBOX_KHR) != pms.end());
        }
      }
      if (mbOk && pmAllowed(VK_PRESENT_MODE_MAILBOX_KHR)) modCI.presentMode = VK_PRESENT_MODE_MAILBOX_KHR;
    } else if (wantFifoLatest && d->hasFifoLatestReady && d->id->getSurfPresentModes) {
      uint32_t pmCnt = 0;
      bool flrOk = false;
      if (d->id->getSurfPresentModes(d->pdev, pCI->surface, &pmCnt, nullptr) == VK_SUCCESS && pmCnt > 0) {
        std::vector<VkPresentModeKHR> pms(pmCnt);
        d->id->getSurfPresentModes(d->pdev, pCI->surface, &pmCnt, pms.data());
        flrOk = (std::find(pms.begin(), pms.end(), kVelaPresentModeFifoLatestReady) != pms.end());
      }
      if (flrOk && pmAllowed(kVelaPresentModeFifoLatestReady)) {
        modCI.presentMode = kVelaPresentModeFifoLatestReady;
        triedFifoLatest = true;
      } else if (modCI.presentMode == VK_PRESENT_MODE_MAILBOX_KHR ||
                 modCI.presentMode == VK_PRESENT_MODE_IMMEDIATE_KHR) {
        ensureFifoInPmList();
        if (pmAllowed(VK_PRESENT_MODE_FIFO_KHR) || !extPmList.empty()) modCI.presentMode = VK_PRESENT_MODE_FIFO_KHR;
      }
    } else if (modCI.presentMode == VK_PRESENT_MODE_MAILBOX_KHR ||
               modCI.presentMode == VK_PRESENT_MODE_IMMEDIATE_KHR) {
      ensureFifoInPmList();
      if (pmAllowed(VK_PRESENT_MODE_FIFO_KHR) || !extPmList.empty()) modCI.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    }
  }

  bool addedPtFlag = false;
  bool addedPid2Flag = false;
  bool addedPw2Flag = false;
  if (canRun && fgEnabledAtCreate && (d->hasPresentTiming || d->hasPresentId2 || d->hasPresentWait2)) {
    bool surfPtOk = d->hasPresentTiming;
    bool surfPid2Ok = d->hasPresentId2;
    bool surfPw2Ok = d->hasPresentWait2;
    if (d->id && d->id->getSurfCaps2) {
      VelaSurfCapsPresentWait2KHR scPw2{kStSurfCapsPresentWait2Khr, nullptr, VK_FALSE};
      VelaSurfCapsPresentId2KHR scPid2{kStSurfCapsPresentId2Khr, nullptr, VK_FALSE};
      VelaPresentTimingSurfCapsEXT scPt{kStPresentTimingSurfCapsExt, nullptr, VK_FALSE, VK_FALSE, VK_FALSE, 0u};
      void* capChain = nullptr;
      if (d->hasPresentWait2) { scPw2.pNext = capChain; capChain = &scPw2; }
      if (d->hasPresentId2) { scPid2.pNext = capChain; capChain = &scPid2; }
      if (d->hasPresentTiming) { scPt.pNext = capChain; capChain = &scPt; }
      VkPhysicalDeviceSurfaceInfo2KHR si2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR, nullptr, pCI->surface};
      VkSurfaceCapabilities2KHR sc2{VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR, capChain, {}};
      if (d->id->getSurfCaps2(d->pdev, &si2, &sc2) == VK_SUCCESS) {
        surfPtOk = d->hasPresentTiming && (scPt.presentTimingSupported == VK_TRUE);
        surfPid2Ok = d->hasPresentId2 && (scPid2.presentId2Supported == VK_TRUE);
        surfPw2Ok = d->hasPresentWait2 && (scPw2.presentWait2Supported == VK_TRUE);
      }
    }
    if (surfPtOk && !(modCI.flags & kSwapchainCreatePresentTimingBitExt)) {
      modCI.flags |= kSwapchainCreatePresentTimingBitExt;
      addedPtFlag = true;
    }
    if (surfPid2Ok && surfPw2Ok && !(modCI.flags & kSwapchainCreatePresentId2BitKhr)) {
      modCI.flags |= kSwapchainCreatePresentId2BitKhr;
      addedPid2Flag = true;
    }
    if (surfPid2Ok && surfPw2Ok && !(modCI.flags & kSwapchainCreatePresentWait2BitKhr)) {
      modCI.flags |= kSwapchainCreatePresentWait2BitKhr;
      addedPw2Flag = true;
    }
  }

  VkResult r = canRun ? d->createSwapchain(dev, &modCI, pA, pSC) : VK_ERROR_INITIALIZATION_FAILED;
  if (r != VK_SUCCESS && canRun && (addedPtFlag || addedPid2Flag || addedPw2Flag)) {
    if (addedPtFlag) modCI.flags &= ~kSwapchainCreatePresentTimingBitExt;
    if (addedPid2Flag) modCI.flags &= ~kSwapchainCreatePresentId2BitKhr;
    if (addedPw2Flag) modCI.flags &= ~kSwapchainCreatePresentWait2BitKhr;
    addedPtFlag = false;
    addedPid2Flag = false;
    addedPw2Flag = false;
    r = d->createSwapchain(dev, &modCI, pA, pSC);
  }
  if (r != VK_SUCCESS && canRun && triedFifoLatest) {
    triedFifoLatest = false;
    modCI.presentMode = (pmAllowed(VK_PRESENT_MODE_FIFO_KHR) || !extPmList.empty()) ? VK_PRESENT_MODE_FIFO_KHR : pCI->presentMode;
    r = d->createSwapchain(dev, &modCI, pA, pSC);
  }
  if (r != VK_SUCCESS && canRun && (addedStorage || addedMutable)) {
    addedStorage = false;
    addedMutable = false;
    modCI.imageUsage &= ~VK_IMAGE_USAGE_STORAGE_BIT;
    modCI.flags &= ~VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR;
    modCI.pNext = (!extPmList.empty()) ? (const void*)&clonedPmCI : pCI->pNext;
    r = d->createSwapchain(dev, &modCI, pA, pSC);
  }
  if (r != VK_SUCCESS && canRun && modCI.minImageCount > 6) {
    modCI.minImageCount = 6;
    r = d->createSwapchain(dev, &modCI, pA, pSC);
  }
  if (r != VK_SUCCESS) {
    canRun = false;
    r = d->createSwapchain(dev, pCI, pA, pSC);
  }
  if (r == VK_SUCCESS && canRun && pCI->imageExtent.width >= 640 && pCI->imageExtent.height >= 400) {
    auto s = std::make_shared<FgSwapState>();
    s->d = d;
    s->sc = *pSC; s->surface = pCI->surface;
    s->isUpscaledSwap = isUpscaledSwap; s->initSurfW = initSurfW; s->initSurfH = initSurfH;
    s->fmt = pCI->imageFormat; s->colorSpace = pCI->imageColorSpace;
    s->isPq = (pCI->imageColorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT);
    s->W = pCI->imageExtent.width; s->H = pCI->imageExtent.height;
    s->presentMode = modCI.presentMode;
    s->swapHasStorage = addedStorage || ((pCI->imageUsage & VK_IMAGE_USAGE_STORAGE_BIT) != 0);
    s->swapHasMutable = addedMutable || ((pCI->flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR) != 0);
    s->swapHasPresentTiming = addedPtFlag || ((pCI->flags & kSwapchainCreatePresentTimingBitExt) != 0);
    s->swapHasPresentId2 = addedPid2Flag || ((pCI->flags & kSwapchainCreatePresentId2BitKhr) != 0);
    s->swapHasPresentWait2 = addedPw2Flag || ((pCI->flags & kSwapchainCreatePresentWait2BitKhr) != 0);
    s->createdWithFg = fgEnabledAtCreate;
    s->recreateRequested = false;
    s->offRecreateRequested = false;
    s->canRun = true;
    uint32_t cnt = 0; d->getSwapchainImages(dev, *pSC, &cnt, nullptr);
    s->realImgs.resize(cnt); d->getSwapchainImages(dev, *pSC, &cnt, s->realImgs.data());

    if (liveEnv && liveEnv[0]) {
      s->liveMode = true;
      s->livePath = liveEnv;
      s->statusPath = fgStatusPathFromLive(s->livePath);
      s->wantActive = pollLiveFg(s.get(), true);
    } else {
      s->liveMode = false;
      s->wantActive = true;
    }

    if (s->wantActive) {
      if (!initFgNpu(d, s.get(), true)) {
        teardownFgResources(d, s.get());
        s->retryAfterMs = now_ms() + s->retryBackoffMs;
        s->retryBackoffMs = std::min(s->retryBackoffMs * 2.0, 15000.0);
        if (!s->statusPath.empty()) {
          writeFgStatus(s->statusPath, "standby", s->W, s->H, s->fgMult, 0.0, 0.0, 0.0, false);
          s->lastStatusWrite = now_ms();
          s->standbyStatusWritten = true;
        }
        std::lock_guard<std::mutex> lk(gMu);
        gSwap[*pSC] = s;
      } else {
        if (!s->statusPath.empty()) {
          writeFgStatus(s->statusPath, "active", s->W, s->H, s->fgMult, 0.0, 0.0, 0.0, s->hasFusedNpu);
          s->lastStatusWrite = now_ms();
          s->statusLastT = s->lastStatusWrite;
          s->standbyStatusWritten = false;
        }
        std::lock_guard<std::mutex> lk(gMu);
        gSwap[*pSC] = s;
      }
    } else {
      LOGF("STANDBY! AMD FSR 4.0.2 ML FrameGen %ux%u (fg=0 in %s) — 0ms passthrough, toggle fg=1 live to activate",
           s->W, s->H, s->livePath.c_str());
      if (!s->statusPath.empty()) {
        writeFgStatus(s->statusPath, "standby", s->W, s->H, s->fgMult, 0.0, 0.0, 0.0, false);
        s->lastStatusWrite = now_ms();
        s->standbyStatusWritten = true;
      }
      std::lock_guard<std::mutex> lk(gMu);
      gSwap[*pSC] = s;
    }
  }
  return r;
}

static VKAPI_ATTR void VKAPI_CALL vl_DestroySwapchain(VkDevice dev, VkSwapchainKHR sc, const VkAllocationCallbacks* pA) {
  DevData* d = nullptr; std::shared_ptr<FgSwapState> s; bool noMoreSwaps = false;
  {
    std::lock_guard<std::mutex> lk(gMu);
    d = gDev[dispKey(dev)];
    auto it = gSwap.find(sc);
    if (it != gSwap.end()) { s = it->second; gSwap.erase(it); }
    noMoreSwaps = gSwap.empty();
  }
  if (s) {
    if (noMoreSwaps && !s->statusPath.empty()) unlink(s->statusPath.c_str());
    destroyFgState(d, s.get());
  }
  d->destroySwapchain(dev, sc, pA);
}

static void applyBaseCapOrJit(FgSwapState* s, double wMs) {
  thread_local bool tSlackSet = false;
  if (!tSlackSet) {
    tSlackSet = true;
    prctl(PR_SET_TIMERSLACK, 1000ul, 0, 0, 0);
  }
  /* Stamp render/present exit BEFORE sleeping so emaCpuMs never mistakes JIT sleep time for game render time! */
  s->lastPresExitMs = now_ms();
  double jitSlept = 0.0;
  /* Pre-FG Base FPS Cap (cap=30|36|40|45|60): TIMER_ABSTIME leaving only 80 us spin tail (P0-1 power fix!) */
  if (s->baseFpsCap > 0) {
    double targetMs = 1000.0 / (double)s->baseFpsCap;
    if (s->refreshDurationNs >= 2000000ULL && s->refreshDurationNs <= 50000000ULL) {
      double rMs = (double)s->refreshDurationNs * 1e-6;
      double snapped = std::round(targetMs / rMs) * rMs;
      if (snapped >= rMs && std::fabs(snapped - targetMs) <= 0.15) {
        targetMs = snapped;
      }
    }
    double nowC = now_ms();
    if (s->lastCapWakeMs <= 0.0 || (nowC - s->lastCapWakeMs) > targetMs * 2.5) {
      s->lastCapWakeMs = nowC;
    } else {
      double deadline = s->lastCapWakeMs + targetMs;
      double rem = deadline - nowC;
      if (rem > 0.12) {
        uint64_t wakeNs = (uint64_t)((deadline - 0.08) * 1e6);
        struct timespec ts{ (time_t)(wakeNs / 1000000000ULL), (long)(wakeNs % 1000000000ULL) };
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
      }
      while (now_ms() < deadline) {
#if defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#endif
      }
      s->lastCapWakeMs = deadline;
      jitSlept = std::max(0.0, now_ms() - s->lastPresExitMs);
    }
  } else {
    s->lastCapWakeMs = 0.0;
    /* Auto-skip lowLatJit when in-game Reflex (VK_NV_low_latency2) or LatencyFleX pacing is already active! */
    static const bool kForceJit = (getenv("VELA_NPUFG_LOWLAT_JIT") && atoi(getenv("VELA_NPUFG_LOWLAT_JIT")) >= 2);
    static const bool kEnvLfx = (getenv("LFX") && atoi(getenv("LFX")) != 0) ||
                                (getenv("ENABLE_LATENCYFLEX") && atoi(getenv("ENABLE_LATENCYFLEX")) != 0);
    bool reflexOn = !kForceJit && (kEnvLfx || (s->d && s->d->reflexActive.load(std::memory_order_relaxed)));
    if (reflexOn && !s->loggedReflexSkip) {
      s->loggedReflexSkip = true;
      LOGF("Reflex/LatencyFleX pacing detected -> auto-skipping lowLatJit to avoid double-pacing");
    }
    /* FrameGen 2.4 Closed-loop Reflex-style GPU-queue JIT pacer (0 us busy-spin tail, persistent emaWarpMs, softened backoff!) */
    if (s->lowLatJit && !reflexOn && !s->lowFpsBypass && s->realFrames > 30) {
      double cushionMs = 0.0;
      bool haveCushion = false;
      {
        std::lock_guard<std::mutex> wlk(s->wMu);
        haveCushion = s->wHasCushion;
        cushionMs = s->wLastCushionMs;
      }
      if (haveCushion) {
        s->jitBackoffBumpMs = std::max(0.0, s->jitBackoffBumpMs - 0.04);
        int effM = s->autoMult ? std::clamp(s->activeAutoMult, 2, 3) : std::clamp(s->fgMult, 2, 4);
        double fgSelfMs = 0.0;
        {
          std::lock_guard<std::mutex> olk(s->outMu);
          double perWarp = (s->tWarpCnt > 8) ? (s->tWarpTot / (double)s->tWarpCnt) : s->emaWarpMs;
          fgSelfMs = (double)(effM - 1) * perWarp;
        }
        double netCushion = cushionMs - std::min(fgSelfMs, s->emaFrameMs * 0.65);
        double targetCushion = std::clamp(s->emaFrameMs * 0.08 + 1.5 * s->cpuJitterEma + s->jitBackoffBumpMs, 2.5, 5.5);
        double err = netCushion - targetCushion;
        if (wMs > 1.5) {
          s->jitCtrlMs = std::max(0.0, s->jitCtrlMs - wMs * 0.5);
          s->jitBackoffBumpMs = std::min(s->jitBackoffBumpMs + 0.20, 2.5);
        } else if (err > 0.8) {
          double gain = (err > 2.0) ? 0.28 : 0.20;
          s->jitCtrlMs += std::min(err * gain, 1.8);
        } else if (err < -0.3) {
          s->jitCtrlMs = std::max(0.0, s->jitCtrlMs + err * 0.75);
          s->jitBackoffBumpMs = std::min(s->jitBackoffBumpMs + 0.20, 2.5);
        }
        /* Never throttle light/VSync-paced 3x/4x apps (e.g. idle-clocked FIFO scenes where emaCpuMs < 2ms) */
        double maxJit = std::min(std::min(36.0, s->emaFrameMs * 0.78), std::max(0.0, s->emaFrameMs - s->emaCpuMs - 2.0));
        if (effM >= 3 && s->emaCpuMs < 2.0 && s->emaFrameMs <= 30.0) {
          maxJit = std::min(maxJit, 2.0);
        }
        if (s->jitCtrlMs > maxJit) s->jitCtrlMs = maxJit;
      } else if (s->wLastGpuDoneMs > 0.0) {
        /* 2F fallback */
        double earlyArrivalMs = s->wLastGpuDoneMs - s->lastPresEntryMs;
        double targetMargin = std::max(2.5, s->emaFrameMs * 0.16);
        double err = earlyArrivalMs - targetMargin;
        if (wMs > 1.5) s->jitCtrlMs = std::max(0.0, s->jitCtrlMs - wMs * 0.5);
        else if (err > 1.0) s->jitCtrlMs += std::min(err * 0.22, 1.8);
        else if (err < -0.5) s->jitCtrlMs = std::max(0.0, s->jitCtrlMs + err * 0.65);
        double maxJit = std::min(std::min(36.0, s->emaFrameMs * 0.78), std::max(0.0, s->emaFrameMs - s->emaCpuMs - 2.0));
        if (s->jitCtrlMs > maxJit) s->jitCtrlMs = maxJit;
      }
      double effSleepMs = s->jitCtrlMs - std::max(0.0, wMs);
      if (effSleepMs >= 0.4) {
        double tS0 = now_ms();
        uint64_t wakeNs = now_ns() + (uint64_t)(effSleepMs * 1e6);
        struct timespec ts{ (time_t)(wakeNs / 1000000000ULL), (long)(wakeNs % 1000000000ULL) };
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
        jitSlept = std::max(0.0, now_ms() - tS0);
      }
    } else {
      s->jitCtrlMs = 0.0;
    }
  }
  s->lastJitSleptMs = jitSlept;
  s->sumJitSleep += jitSlept;
  s->jitCnt++;
}

static void addFrameAppWait(FgSwapState* s, double dtMs) {
  if (!s || dtMs <= 0.0 || dtMs > 250.0) return;
  double cur = s->frameAppWaitMs.load(std::memory_order_relaxed);
  while (!s->frameAppWaitMs.compare_exchange_weak(cur, cur + dtMs, std::memory_order_relaxed)) {}
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_AcquireNextImage(VkDevice dev, VkSwapchainKHR sc, uint64_t timeout,
                                                          VkSemaphore sem, VkFence fence, uint32_t* pIdx) {
  DevData* d = nullptr; std::shared_ptr<FgSwapState> s;
  {
    std::lock_guard<std::mutex> lk(gMu);
    d = gDev[dispKey(dev)];
    auto it = gSwap.find(sc);
    if (it != gSwap.end()) s = it->second;
  }
  if (!d || !d->acquireNextImage) return VK_ERROR_DEVICE_LOST;
  /* P0-1 Standby Spin Fix: MUST check s->active so standby (fg=0) burns 0.0% CPU! */
  if (!s || !s->active || !s->use1Frame.load(std::memory_order_acquire)) {
    return d->acquireNextImage(dev, sc, timeout, sem, fence, pIdx);
  }
  double tWait0 = now_ms();
  uint64_t tStart = now_ns();
  uint64_t rem = timeout;
  while (true) {
    /* B4 fg_2x priority gate: yield up to 2 ms so presThread wins genIdx before app grabs another real slot! */
    if (timeout > 0 && s->presWantGen.load(std::memory_order_acquire)) {
      std::unique_lock<std::mutex> olk(s->outMu);
      s->outCv.wait_for(olk, std::chrono::milliseconds(2), [&] {
        return !s->presWantGen.load(std::memory_order_acquire) || s->outStop || !s->active ||
               s->swapchainInvalid.load(std::memory_order_acquire);
      });
    }
    uint64_t seenSeq = 0;
    {
      std::lock_guard<std::mutex> olk(s->outMu);
      seenSeq = s->presentSeq;
    }
    VkResult r;
    {
      std::lock_guard<std::mutex> slk(s->swapMu);
      r = d->acquireNextImage(dev, sc, 0ULL, sem, fence, pIdx);
    }
    if (r != VK_TIMEOUT && r != VK_NOT_READY) {
      addFrameAppWait(s.get(), now_ms() - tWait0);
      return r;
    }
    if (timeout == 0) return r;
    if (timeout != UINT64_MAX) {
      uint64_t elapsed = now_ns() - tStart;
      if (elapsed >= timeout) { addFrameAppWait(s.get(), now_ms() - tWait0); return VK_TIMEOUT; }
      rem = timeout - elapsed;
    }
    uint64_t waitUs = (timeout == UINT64_MAX) ? 500ULL : (std::min<uint64_t>(rem, 500000ULL) / 1000ULL);
    if (waitUs < 50ULL) waitUs = 50ULL;
    std::unique_lock<std::mutex> olk(s->outMu);
    s->outCv.wait_for(olk, std::chrono::microseconds(waitUs), [&] {
      return s->presentSeq != seenSeq || s->outStop || !s->active || s->swapchainInvalid.load(std::memory_order_acquire);
    });
  }
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_AcquireNextImage2(VkDevice dev, const VkAcquireNextImageInfoKHR* pInfo, uint32_t* pIdx) {
  DevData* d = nullptr; std::shared_ptr<FgSwapState> s;
  {
    std::lock_guard<std::mutex> lk(gMu);
    d = gDev[dispKey(dev)];
    if (pInfo) {
      auto it = gSwap.find(pInfo->swapchain);
      if (it != gSwap.end()) s = it->second;
    }
  }
  if (!d || !d->acquireNextImage2) return VK_ERROR_DEVICE_LOST;
  if (!pInfo || !s || !s->active || !s->use1Frame.load(std::memory_order_acquire)) {
    return d->acquireNextImage2(dev, pInfo, pIdx);
  }
  double tWait0 = now_ms();
  uint64_t timeout = pInfo->timeout;
  uint64_t tStart = now_ns();
  uint64_t rem = timeout;
  while (true) {
    if (timeout > 0 && s->presWantGen.load(std::memory_order_acquire)) {
      std::unique_lock<std::mutex> olk(s->outMu);
      s->outCv.wait_for(olk, std::chrono::milliseconds(2), [&] {
        return !s->presWantGen.load(std::memory_order_acquire) || s->outStop || !s->active ||
               s->swapchainInvalid.load(std::memory_order_acquire);
      });
    }
    uint64_t seenSeq = 0;
    {
      std::lock_guard<std::mutex> olk(s->outMu);
      seenSeq = s->presentSeq;
    }
    VkAcquireNextImageInfoKHR info = *pInfo;
    info.timeout = 0ULL;
    VkResult r;
    {
      std::lock_guard<std::mutex> slk(s->swapMu);
      r = d->acquireNextImage2(dev, &info, pIdx);
    }
    if (r != VK_TIMEOUT && r != VK_NOT_READY) {
      addFrameAppWait(s.get(), now_ms() - tWait0);
      return r;
    }
    if (timeout == 0) return r;
    if (timeout != UINT64_MAX) {
      uint64_t elapsed = now_ns() - tStart;
      if (elapsed >= timeout) { addFrameAppWait(s.get(), now_ms() - tWait0); return VK_TIMEOUT; }
      rem = timeout - elapsed;
    }
    uint64_t waitUs = (timeout == UINT64_MAX) ? 500ULL : (std::min<uint64_t>(rem, 500000ULL) / 1000ULL);
    if (waitUs < 50ULL) waitUs = 50ULL;
    std::unique_lock<std::mutex> olk(s->outMu);
    s->outCv.wait_for(olk, std::chrono::microseconds(waitUs), [&] {
      return s->presentSeq != seenSeq || s->outStop || !s->active || s->swapchainInvalid.load(std::memory_order_acquire);
    });
  }
}

static void recordPresentIds(FgSwapState* s, const VkPresentInfoKHR* pPI) {
  if (!s || !pPI || !pPI->pNext) return;
  struct VelaPresentId2Khr { VkStructureType sType; const void* pNext; uint32_t swapchainCount; const uint64_t* pPresentIds; };
  constexpr VkStructureType kStPresentId2 = (VkStructureType)1000479001;
  uint64_t p1 = 0, p2 = 0;
  bool hasPf = false;
  for (const auto* n = (const VkBaseInStructure*)pPI->pNext; n; n = n->pNext) {
    if (n->sType == VK_STRUCTURE_TYPE_PRESENT_ID_KHR) {
      const auto* pid = (const VkPresentIdKHR*)n;
      if (pid->swapchainCount >= 1 && pid->pPresentIds && pid->pPresentIds[0] != 0) p1 = pid->pPresentIds[0];
    } else if (n->sType == kStPresentId2) {
      const auto* pid2 = (const VelaPresentId2Khr*)n;
      if (pid2->swapchainCount >= 1 && pid2->pPresentIds && pid2->pPresentIds[0] != 0) p2 = pid2->pPresentIds[0];
    } else if (n->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT) {
      hasPf = true;
    }
  }
  if (p1 || p2 || hasPf) {
    std::lock_guard<std::mutex> plk(s->pidMu);
    if (!s->loggedPresentExt) {
      s->loggedPresentExt = true;
      LOGF("Swapchain present sync detected: pid=%llu pid2=%llu presentFence=%d",
           (unsigned long long)p1, (unsigned long long)p2, (int)hasPf);
    }
    if (p1) { s->pidHist[s->pidHistCnt & 15u] = p1; s->pidHistCnt++; }
    if (p2) { s->pid2Hist[s->pid2HistCnt & 15u] = p2; s->pid2HistCnt++; }
  }
}

static void markDirectPresentSubmitted(FgSwapState* s, const VkPresentInfoKHR* pPI) {
  if (!s || !pPI || !pPI->pNext) return;
  struct VelaPresentId2Khr { VkStructureType sType; const void* pNext; uint32_t swapchainCount; const uint64_t* pPresentIds; };
  constexpr VkStructureType kStPresentId2 = (VkStructureType)1000479001;
  bool updated = false;
  for (const auto* n = (const VkBaseInStructure*)pPI->pNext; n; n = n->pNext) {
    if (n->sType == VK_STRUCTURE_TYPE_PRESENT_ID_KHR) {
      const auto* pid = (const VkPresentIdKHR*)n;
      if (pid->swapchainCount >= 1 && pid->pPresentIds && pid->pPresentIds[0] != 0) {
        s->lastSubmittedPid.store(pid->pPresentIds[0], std::memory_order_release);
        updated = true;
      }
    } else if (n->sType == kStPresentId2) {
      const auto* pid2 = (const VelaPresentId2Khr*)n;
      if (pid2->swapchainCount >= 1 && pid2->pPresentIds && pid2->pPresentIds[0] != 0) {
        uint64_t p2 = pid2->pPresentIds[0];
        s->lastSubmittedPid2.store(p2, std::memory_order_release);
        {
          std::lock_guard<std::mutex> plk(s->pidMu);
          if (p2 > s->nextLayerPid2) s->nextLayerPid2 = p2;
          s->pid2Map[s->pid2MapHead & 31u] = {p2, p2};
          s->pid2MapHead++;
        }
        updated = true;
      }
    }
  }
  if (s) {
    std::lock_guard<std::mutex> olk(s->outMu);
    s->presentSeq++;
  }
  if (updated || s) s->outCv.notify_all();
}

/* Direct-present wrapper that preserves strict VK_KHR_present_id2 monotonicity (VUID-10819)
 * across seed -> active -> lowFpsBypass -> standby transitions on Gamescope 3.17 / Mesa 26.3+. */
static VkResult lockedDirectPresentMonotonic(DevData* d, FgSwapState* s, VkQueue q, const VkPresentInfoKHR* pPI) {
  if (!s || !pPI || !pPI->pNext) {
    VkResult pr = lockedPresent(d, s, q, pPI);
    markDirectPresentSubmitted(s, pPI);
    return pr;
  }
  struct VelaPresentId2Khr { VkStructureType sType; const void* pNext; uint32_t swapchainCount; const uint64_t* pPresentIds; };
  constexpr VkStructureType kStPresentId2 = (VkStructureType)1000479001;
  uint64_t appP2 = 0;
  for (const auto* n = (const VkBaseInStructure*)pPI->pNext; n; n = n->pNext) {
    if (n->sType == kStPresentId2) {
      const auto* pid2 = (const VelaPresentId2Khr*)n;
      if (pid2->swapchainCount >= 1 && pid2->pPresentIds && pid2->pPresentIds[0] != 0) {
        appP2 = pid2->pPresentIds[0];
      }
      break;
    }
  }
  if (appP2 == 0) {
    VkResult pr = lockedPresent(d, s, q, pPI);
    markDirectPresentSubmitted(s, pPI);
    return pr;
  }
  uint64_t effP2 = appP2;
  bool needRemap = false;
  {
    std::lock_guard<std::mutex> plk(s->pidMu);
    if (appP2 <= s->nextLayerPid2) {
      effP2 = ++s->nextLayerPid2;
      needRemap = true;
    } else {
      s->nextLayerPid2 = appP2;
    }
    s->pid2Map[s->pid2MapHead & 31u] = {appP2, effP2};
    s->pid2MapHead++;
  }
  if (!needRemap) {
    VkResult pr = lockedPresent(d, s, q, pPI);
    s->lastSubmittedPid2.store(appP2, std::memory_order_release);
    {
      std::lock_guard<std::mutex> olk(s->outMu);
      s->presentSeq++;
    }
    s->outCv.notify_all();
    return pr;
  }
  /* Clone pNext chain with strictly increasing presentId2 (preserves presentFence and all other structs) */
  VkPresentInfoKHR piMod = *pPI;
  VelaPresentId2Khr pid2Mod{};
  VkSwapchainPresentFenceInfoEXT pfMod{};
  VkPresentIdKHR pid1Mod{};
  void* tail = nullptr;
  for (const auto* n = (const VkBaseInStructure*)pPI->pNext; n; n = n->pNext) {
    if (n->sType == kStPresentId2) {
      pid2Mod = {kStPresentId2, tail, 1, &effP2};
      tail = &pid2Mod;
    } else if (n->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT) {
      pfMod = *(const VkSwapchainPresentFenceInfoEXT*)n;
      pfMod.pNext = tail;
      tail = &pfMod;
    } else if (n->sType == VK_STRUCTURE_TYPE_PRESENT_ID_KHR) {
      pid1Mod = *(const VkPresentIdKHR*)n;
      pid1Mod.pNext = tail;
      tail = &pid1Mod;
    }
  }
  piMod.pNext = tail;
  VkResult pr = lockedPresent(d, s, q, &piMod);
  s->lastSubmittedPid2.store(appP2, std::memory_order_release);
  {
    std::lock_guard<std::mutex> olk(s->outMu);
    s->presentSeq++;
  }
  s->outCv.notify_all();
  return pr;
}

static uint64_t adjustWaitPid(FgSwapState* s, uint64_t reqPid, bool isV2, bool* skipWait) {
  *skipWait = false;
  if (!s || !s->active || !s->use1Frame.load(std::memory_order_acquire) || s->lowFpsBypass || reqPid == 0) return reqPid;
  uint64_t lastSub = isV2 ? s->lastSubmittedPid2.load(std::memory_order_acquire)
                          : s->lastSubmittedPid.load(std::memory_order_acquire);
  int ageFromNewest = -1;
  uint64_t shiftedPid = reqPid;
  bool shiftWouldSkip = false;
  {
    std::lock_guard<std::mutex> plk(s->pidMu);
    const uint64_t* hist = isV2 ? s->pid2Hist : s->pidHist;
    uint32_t cnt = isV2 ? s->pid2HistCnt : s->pidHistCnt;
    uint32_t have = std::min<uint32_t>(cnt, 16u);
    for (uint32_t back = 0; back < have; back++) {
      uint64_t v = hist[(cnt - 1u - back) & 15u];
      if (v == reqPid) { ageFromNewest = (int)back; break; }
      if (v < reqPid) break;
    }
    if (ageFromNewest >= 0 && s->waitPidShift > 0) {
      uint32_t targetBack = (uint32_t)(ageFromNewest + s->waitPidShift);
      if (targetBack >= cnt) {
        shiftWouldSkip = true;
      } else {
        if (targetBack >= have) targetBack = have - 1u;
        shiftedPid = hist[(cnt - 1u - targetBack) & 15u];
      }
    }
  }
  if (s->waitPidShift > 0) {
    if (shiftWouldSkip) {
      *skipWait = true;
      return 0;
    }
    uint64_t adj = (lastSub > 0 && shiftedPid > lastSub) ? lastSub : shiftedPid;
    if (lastSub == 0 && ageFromNewest < 2) { *skipWait = true; return 0; }
    if (!s->loggedPidWait) {
      s->loggedPidWait = true;
      LOGF("1F WaitForPresent%s compensation active: req=%llu -> wait=%llu (age=%d, shift=%d)",
           isV2 ? "2" : "", (unsigned long long)reqPid, (unsigned long long)adj, ageFromNewest, s->waitPidShift);
    }
    return adj;
  }

  /* Default (waitPidShift == 0): VkPresentIdKHR is anchored on Gen0(N) -> exact L_eff with 0 artificial shift! */
  if (reqPid <= lastSub) {
    if (!s->loggedPidWait) {
      s->loggedPidWait = true;
      LOGF("1F Gen0 WaitForPresent%s active: req=%llu <= lastSub=%llu (0 shift, L_eff=app)",
           isV2 ? "2" : "", (unsigned long long)reqPid, (unsigned long long)lastSub);
    }
    return reqPid;
  }
  if (lastSub > 0) return lastSub;
  /* Startup guard: never return VK_SUCCESS prematurely once >= 2 frames are queued (prevents FIFO queue stuffing!) */
  if (ageFromNewest >= 2) {
    std::unique_lock<std::mutex> olk(s->outMu);
    s->outCv.wait_for(olk, std::chrono::milliseconds(50), [&] {
      uint64_t cur = isV2 ? s->lastSubmittedPid2.load(std::memory_order_acquire)
                          : s->lastSubmittedPid.load(std::memory_order_acquire);
      return cur > 0 || s->outStop || !s->active;
    });
    lastSub = isV2 ? s->lastSubmittedPid2.load(std::memory_order_acquire)
                   : s->lastSubmittedPid.load(std::memory_order_acquire);
    if (lastSub > 0) return std::min(reqPid, lastSub);
  }
  *skipWait = true;
  return 0;
}

static uint64_t translateAppPid2ToLayer(FgSwapState* s, uint64_t appPid2) {
  if (!s || appPid2 == 0) return appPid2;
  std::lock_guard<std::mutex> plk(s->pidMu);
  uint32_t cnt = std::min<uint32_t>(s->pid2MapHead, 32u);
  for (uint32_t back = 0; back < cnt; back++) {
    const auto& e = s->pid2Map[(s->pid2MapHead - 1u - back) & 31u];
    if (e.appPid2 == appPid2 && e.layerPid2 > 0) return e.layerPid2;
  }
  return appPid2;
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_WaitForPresentKHR(VkDevice dev, VkSwapchainKHR sc, uint64_t presentId, uint64_t timeout) {
  DevData* d = nullptr; std::shared_ptr<FgSwapState> s;
  {
    std::lock_guard<std::mutex> lk(gMu);
    d = gDev[dispKey(dev)];
    auto it = gSwap.find(sc);
    if (it != gSwap.end()) s = it->second;
  }
  if (!d || !d->waitForPresent) return VK_ERROR_DEVICE_LOST;
  if (s && s->swapchainInvalid.load(std::memory_order_acquire)) {
    int err = s->lastPresErr.load(std::memory_order_acquire);
    return (err != (int)VK_SUCCESS) ? (VkResult)err : VK_ERROR_OUT_OF_DATE_KHR;
  }
  bool skip = false;
  uint64_t adj = adjustWaitPid(s.get(), presentId, false, &skip);
  if (skip) return VK_SUCCESS;
  double tWait0 = now_ms();
  if (!s || !s->active || !s->use1Frame.load(std::memory_order_acquire) || timeout <= 50000000ULL) {
    VkResult r = d->waitForPresent(dev, sc, adj, timeout);
    if (s && s->active) addFrameAppWait(s.get(), now_ms() - tWait0);
    return r;
  }
  uint64_t tStart = now_ns();
  uint64_t rem = timeout;
  while (true) {
    if (s->swapchainInvalid.load(std::memory_order_acquire)) {
      int err = s->lastPresErr.load(std::memory_order_acquire);
      return (err != (int)VK_SUCCESS) ? (VkResult)err : VK_ERROR_OUT_OF_DATE_KHR;
    }
    uint64_t slice = (rem > 50000000ULL) ? 50000000ULL : rem;
    VkResult r = d->waitForPresent(dev, sc, adj, slice);
    if (r != VK_TIMEOUT) { addFrameAppWait(s.get(), now_ms() - tWait0); return r; }
    if (s->outStop || !s->active) { addFrameAppWait(s.get(), now_ms() - tWait0); return VK_SUCCESS; }
    if (timeout != UINT64_MAX) {
      uint64_t elapsed = now_ns() - tStart;
      if (elapsed >= timeout) { addFrameAppWait(s.get(), now_ms() - tWait0); return VK_TIMEOUT; }
      rem = timeout - elapsed;
    }
  }
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_WaitForPresent2KHR(VkDevice dev, VkSwapchainKHR sc, const VelaPresentWait2InfoKHR* pInfo) {
  DevData* d = nullptr; std::shared_ptr<FgSwapState> s;
  {
    std::lock_guard<std::mutex> lk(gMu);
    d = gDev[dispKey(dev)];
    auto it = gSwap.find(sc);
    if (it != gSwap.end()) s = it->second;
  }
  if (!d || !d->waitForPresent2) return VK_ERROR_DEVICE_LOST;
  if (!pInfo) return d->waitForPresent2(dev, sc, pInfo);
  if (s && s->swapchainInvalid.load(std::memory_order_acquire)) {
    int err = s->lastPresErr.load(std::memory_order_acquire);
    return (err != (int)VK_SUCCESS) ? (VkResult)err : VK_ERROR_OUT_OF_DATE_KHR;
  }
  bool skip = false;
  uint64_t adj = adjustWaitPid(s.get(), pInfo->presentId, true, &skip);
  if (skip) return VK_SUCCESS;
  uint64_t mappedPid2 = translateAppPid2ToLayer(s.get(), adj);
  double tWait0 = now_ms();
  uint64_t timeout = pInfo->timeout;
  if (!s || !s->active || !s->use1Frame.load(std::memory_order_acquire) || timeout <= 50000000ULL) {
    if (mappedPid2 == pInfo->presentId) {
      VkResult r = d->waitForPresent2(dev, sc, pInfo);
      if (s && s->active) addFrameAppWait(s.get(), now_ms() - tWait0);
      return r;
    }
    VelaPresentWait2InfoKHR mod = *pInfo;
    mod.presentId = mappedPid2;
    VkResult r = d->waitForPresent2(dev, sc, &mod);
    if (s && s->active) addFrameAppWait(s.get(), now_ms() - tWait0);
    return r;
  }
  uint64_t tStart = now_ns();
  uint64_t rem = timeout;
  while (true) {
    if (s->swapchainInvalid.load(std::memory_order_acquire)) {
      int err = s->lastPresErr.load(std::memory_order_acquire);
      return (err != (int)VK_SUCCESS) ? (VkResult)err : VK_ERROR_OUT_OF_DATE_KHR;
    }
    VelaPresentWait2InfoKHR mod = *pInfo;
    mod.presentId = mappedPid2;
    mod.timeout = (rem > 50000000ULL) ? 50000000ULL : rem;
    VkResult r = d->waitForPresent2(dev, sc, &mod);
    if (r != VK_TIMEOUT) { addFrameAppWait(s.get(), now_ms() - tWait0); return r; }
    if (s->outStop || !s->active) { addFrameAppWait(s.get(), now_ms() - tWait0); return VK_SUCCESS; }
    if (timeout != UINT64_MAX) {
      uint64_t elapsed = now_ns() - tStart;
      if (elapsed >= timeout) { addFrameAppWait(s.get(), now_ms() - tWait0); return VK_TIMEOUT; }
      rem = timeout - elapsed;
    }
  }
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_QueuePresent(VkQueue q, const VkPresentInfoKHR* pPI) {
  DevData* d = nullptr; std::shared_ptr<FgSwapState> sSp;
  {
    std::lock_guard<std::mutex> lk(gMu);
    d = gDev[dispKey(q)];
    if (pPI->swapchainCount >= 1) {
      auto it = gSwap.find(pPI->pSwapchains[0]);
      if (it != gSwap.end()) sSp = it->second;
    }
  }
  FgSwapState* s = sSp.get();
  if (!s || pPI->swapchainCount != 1) {
    if (!d) return VK_ERROR_DEVICE_LOST;
    if (!d->useQueueMu.load(std::memory_order_acquire)) return d->queuePresent(q, pPI);
    std::lock_guard<std::mutex> qlk(d->queueMutexFor(q));
    return d->queuePresent(q, pPI);
  }
  recordPresentIds(s, pPI);

  /* P0-2 NPU Crash / Timeout Auto-Reconnect: safe teardown -> 0ms passthrough -> exponential-backoff reconnect! */
  if (s->active && s->npuReconnectNeeded.exchange(false, std::memory_order_acq_rel)) {
    LOGF("NPU reconnect triggered -> tearing down FG resources cleanly for 0ms passthrough & retry");
    teardownFgResources(d, s);
    s->retryAfterMs = now_ms() + s->retryBackoffMs;
    s->retryBackoffMs = std::min(s->retryBackoffMs * 2.0, 15000.0);
    if (!s->statusPath.empty()) {
      writeFgStatus(s->statusPath, "standby", s->W, s->H, s->fgMult, 0.0, 0.0, 0.0, false);
      s->lastStatusWrite = now_ms();
      s->standbyStatusWritten = true;
    }
  }

  if (s->liveMode) {
    bool want = pollLiveFg(s, false);
    if (want && !s->active) {
      if (!s->createdWithFg && !s->recreateRequested && !s->isUpscaledSwap) {
        s->recreateRequested = true;
        LOGF("LIVE ON from standby swapchain -> requesting 1-shot OUT_OF_DATE recreate for direct-warp & full buffer pool");
        VkResult pr = lockedDirectPresentMonotonic(d, s, q, pPI);
        return (pr == VK_SUCCESS || pr == VK_SUBOPTIMAL_KHR) ? VK_ERROR_OUT_OF_DATE_KHR : pr;
      }
      if (now_ms() >= s->retryAfterMs) {
        bool isFreshSwitch = (s->retryAfterMs == 0.0);
        if (initFgNpu(d, s, isFreshSwitch)) {
          LOGF("LIVE ON! FrameGen 2.4 enabled live on %ux%u", s->W, s->H);
          s->standbyStatusWritten = false;
          if (!s->statusPath.empty()) {
            s->lastStatusWrite = now_ms();
            s->statusLastT = s->lastStatusWrite;
            s->statusLastReal = 0; s->statusLastGen = 0;
            writeFgStatus(s->statusPath, "active", s->W, s->H, s->fgMult, 0.0, 0.0, 0.0, s->hasFusedNpu);
          }
        } else {
          teardownFgResources(d, s);
          s->retryAfterMs = now_ms() + s->retryBackoffMs;
          s->retryBackoffMs = std::min(s->retryBackoffMs * 2.0, 15000.0);
        }
      }
    } else if (!want && s->active) {
      teardownFgResources(d, s);
      s->retryBackoffMs = 2000.0;
      s->retryAfterMs = 0.0;
      LOGF("LIVE OFF! FrameGen 2.4 disabled live -> 0ms passthrough");
      if (!s->statusPath.empty()) {
        s->lastStatusWrite = now_ms();
        writeFgStatus(s->statusPath, "standby", s->W, s->H, s->fgMult, 0.0, 0.0, 0.0, false);
        s->standbyStatusWritten = true;
      }
      if (s->createdWithFg && !s->offRecreateRequested && !s->isUpscaledSwap) {
        s->offRecreateRequested = true;
        LOGF("LIVE OFF from FG swapchain -> requesting 1-shot OUT_OF_DATE recreate to restore app native presentMode & pool");
        VkResult pr = lockedDirectPresentMonotonic(d, s, q, pPI);
        return (pr == VK_SUCCESS || pr == VK_SUBOPTIMAL_KHR) ? VK_ERROR_OUT_OF_DATE_KHR : pr;
      }
    } else if (want && s->active) {
      bool want1F = (s->live1FrameOpt != 0) && s->asyncMode && (s->realImgs.size() >= 5);
      bool need1FReconnect = (s->live1FrameOpt >= 0) && (s->live1FrameOpt != s->appliedLive1FrameOpt) &&
                             (want1F != s->use1Frame.load(std::memory_order_relaxed));
      bool needQualReconnect = (s->liveFgQuality >= 0 && s->liveFgQuality != s->activeLiveFgQuality);
      const char* fusedEnvLive = getenv("VELA_NPUFG_FUSED_SOCK");
      static const bool kForceRifeMultiPassLive = (getenv("VELA_NPUFG_RIFE_MULTIPASS") && atoi(getenv("VELA_NPUFG_RIFE_MULTIPASS")) != 0);
      bool need4xGraphSwap = kForceRifeMultiPassLive && s->hasFusedNpu && s->fusedIsRife && !(fusedEnvLive && fusedEnvLive[0]) &&
                             (s->liveFgQuality != 0) && ((s->fgMult >= 4) != s->activeFused4x);
      bool srStackedLive = isSrStackedActive();
      bool wantStacked224Live = (s->liveFgQuality == 3) ||
                                (srStackedLive && (s->liveFgQuality < 0 || s->liveFgQuality == 1) &&
                                 (s->fgMult >= 3 || s->autoMult || s->targetFps >= 90));
      bool needStackedSwap = s->hasFusedNpu && s->fusedIsRife && !(fusedEnvLive && fusedEnvLive[0]) &&
                             (wantStacked224Live != s->activeStacked224);
      if (s->live1FrameOpt >= 0 && !need1FReconnect) s->appliedLive1FrameOpt = s->live1FrameOpt;
      if (need1FReconnect || needQualReconnect || need4xGraphSwap || needStackedSwap) {
        teardownFgResources(d, s);
        if (initFgNpu(d, s, true)) {
          LOGF("LIVE RECONNECT: oneframe=%d mult=%dx target=%d quality=%s (%s)", (int)s->use1Frame.load(std::memory_order_relaxed),
               s->fgMult, s->targetFps, s->fusedIsRife ? "rife" : (s->fusedIsU8 ? "fast-u8" : "legacy"),
               s->fusedSockName.c_str());
        } else {
          teardownFgResources(d, s);
          s->retryAfterMs = now_ms() + s->retryBackoffMs;
          s->retryBackoffMs = std::min(s->retryBackoffMs * 2.0, 15000.0);
        }
      }
    }
  } else if (s->wantActive && !s->active && now_ms() >= s->retryAfterMs) {
    /* Static mode auto-reconnect after daemon restart / timeout! */
    if (initFgNpu(d, s, false)) {
      LOGF("AUTO-RECONNECT! FrameGen 2.4 restored on %ux%u", s->W, s->H);
    } else {
      teardownFgResources(d, s);
      s->retryAfterMs = now_ms() + s->retryBackoffMs;
      s->retryBackoffMs = std::min(s->retryBackoffMs * 2.0, 15000.0);
    }
  }

  if (!s->active) {
    if (!s->statusPath.empty() && !s->standbyStatusWritten) {
      s->lastStatusWrite = now_ms();
      writeFgStatus(s->statusPath, "standby", s->W, s->H, s->fgMult, 0.0, 0.0, 0.0, false);
      s->standbyStatusWritten = true;
    }
    if (s->profEnabled) {
      if (s->passFrames == 0) s->passT0 = now_ms();
      s->passFrames++;
      if (s->passFrames % 120 == 0) {
        double dt = (now_ms() - s->passT0) / 1000.0;
        LOGF("PASS(n=%llu) %.1f real FPS (%.2f ms/f)", (unsigned long long)s->passFrames,
             dt > 0.01 ? 120.0 / dt : 0.0, dt > 0.01 ? (dt * 1000.0) / 120.0 : 0.0);
        s->passT0 = now_ms();
      }
    } else {
      s->passFrames = 0;
    }
    return lockedDirectPresentMonotonic(d, s, q, pPI);
  }
  s->presentQ = q;
  if (s->useHeldReal) flushPacer(s);

  double c0 = now_ms();
  /* Always update rawBaseEmaMs strictly from inter-base-frame intervals, ignoring >150ms loading-screen hitches! */
  bool wasLoadingHitch = false;
  if (s->lastBasePresMs > 0.0) {
    double dtRaw = c0 - s->lastBasePresMs;
    if (dtRaw > 150.0) {
      wasLoadingHitch = true;
    } else if (dtRaw > 4.0) {
      double rdt = (dtRaw > 120.0) ? 120.0 : dtRaw;
      s->rawBaseEmaMs = s->rawBaseEmaMs * 0.92 + rdt * 0.08;
    }
  }
  s->lastBasePresMs = c0;
  if (s->lastPresEntryMs > 0.0) {
    double dtF = c0 - s->lastPresEntryMs;
    if (dtF > 4.0 && dtF <= 150.0) {
      double cdt = (dtF > 120.0) ? 120.0 : dtF;
      s->emaFrameMs = s->emaFrameMs * 0.85 + cdt * 0.15;
      double gdt = (dtF > 85.0) ? 85.0 : dtF;
      s->guardEmaMs = s->guardEmaMs * 0.90 + gdt * 0.10;
    }
  }
  double appWaitMs = s->frameAppWaitMs.exchange(0.0, std::memory_order_relaxed);
  if (s->lastPresExitMs > 0.0) {
    /* Subtract BOTH JIT/cap sleep AND AcquireNextImage/WaitForPresent wait so emaCpuMs measures pure game render time! */
    double dtC = c0 - (s->lastPresExitMs + s->lastJitSleptMs + appWaitMs);
    if (dtC > 0.5 && dtC < 100.0) {
      s->cpuJitterEma = s->cpuJitterEma * 0.88 + std::fabs(dtC - s->prevCpuMs) * 0.12;
      s->prevCpuMs = dtC;
      s->emaCpuMs = s->emaCpuMs * 0.85 + dtC * 0.15;
    }
  }
  s->lastPresEntryMs = c0;

  /* FrameGen 2.4 Adaptive Multiplier Tier 1 (Auto 2x/3x with thermal GPU throttle & external 60-FPS-cap guards!):
   * - Never promote 2x -> 3x when GPU is thermally throttled (emaGpuQueueMs > 0.75*emaFrameMs or emaWarpMs > 3.5 ms)!
   * - Never promote 2x -> 3x into an external 60 FPS cap (e.g. Steam QAM 60 cap / VSync: 30->60 would drop to 20->60!).
   * - Post-promotion feedback: if 3x fails to raise shown FPS by >=15% after 1.8s, immediately revert to 2x & lock. */
  if (s->autoMult && s->targetFps == 0 && !s->lowFpsBypass && s->realFrames > 45 && !wasLoadingHitch && s->realImgs.size() >= 7) {
    uint64_t effR = (s->refreshDurationNs >= 2000000ULL && s->refreshDurationNs <= 50000000ULL) ? s->refreshDurationNs : 8333333ULL;
    if (s->obsRefreshNs >= 5000000ULL && (double)s->obsRefreshNs < (double)effR * 0.80) effR = s->obsRefreshNs;
    double refreshHz = 1e9 / (double)effR;
    double baseFps = (s->rawBaseEmaMs > 1.0) ? (1000.0 / s->rawBaseEmaMs) : 60.0;
    double curShownFps = baseFps * (double)s->activeAutoMult;
    /* Post-promotion check: catch external FPS caps (e.g. Gamescope 60 FPS limit cutting 30->20 base FPS!) */
    if (s->activeAutoMult == 3 && s->autoMultPromoCheckMs > 0.0 && c0 >= s->autoMultPromoCheckMs) {
      s->autoMultPromoCheckMs = 0.0;
      if (curShownFps < s->autoMultPrePromoShownFps * 1.15) {
        s->activeAutoMult = 2;
        s->fgMult = 2;
        s->autoMultExtCapLock = true;
        s->lastAutoMultSwitchMs = c0;
        s->autoMultCondStartMs = 0.0;
        LOGF("AUTO MULT: external FPS cap detected (shown %.1f -> %.1f, base %.1f) -> reverting 3x -> 2x",
             s->autoMultPrePromoShownFps, curShownFps, baseFps);
      }
    }
    bool gpuThrottled = (s->emaGpuQueueMs > s->emaFrameMs * 0.75) || (s->emaWarpMs > 3.5);
    bool looks60Capped = (s->baseFpsCap == 0) && (s->activeAutoMult == 2) && (baseFps >= 28.5 && baseFps <= 31.5);
    bool wantPromote = (!gpuThrottled) && (!s->autoMultExtCapLock) && (!looks60Capped) &&
                       (s->activeAutoMult == 2) && (baseFps < std::min(refreshHz * 0.28, 34.0)) && (baseFps >= 20.5);
    bool wantDemote  = (s->activeAutoMult == 3) && ((baseFps > std::min(refreshHz * 0.34, 41.0)) || (baseFps < 18.5));
    if (wantPromote || wantDemote) {
      if (s->autoMultCondStartMs <= 0.0) s->autoMultCondStartMs = c0;
      if ((c0 - s->autoMultCondStartMs) >= 2500.0 &&
          (s->lastAutoMultSwitchMs <= 0.0 || (c0 - s->lastAutoMultSwitchMs) >= 2500.0)) {
        int prevM = s->activeAutoMult;
        if (wantPromote) {
          s->autoMultPrePromoShownFps = curShownFps;
          s->autoMultPromoCheckMs = c0 + 1800.0;
        } else {
          s->autoMultPromoCheckMs = 0.0;
        }
        s->activeAutoMult = wantPromote ? 3 : 2;
        s->fgMult = s->activeAutoMult;
        s->lastAutoMultSwitchMs = c0;
        s->autoMultCondStartMs = 0.0;
        LOGF("AUTO MULT: %dx -> %dx (baseFps=%.1f, R=%.0fHz, warp=%.2fms)", prevM, s->fgMult, baseFps, refreshHz, s->emaWarpMs);
      }
    } else {
      s->autoMultCondStartMs = 0.0;
    }
  }
  /* Low-base-FPS auto-guard (FrameGen 2.4: re-trip hysteresis -> >22 FPS / 45f / 60s backoff after >=2 re-trips!) */
  if (!s->lowFpsGuardEnabled) {
    if (s->lowFpsBypass || s->lowFpsConsecSlow > 0 || s->lowFpsBackoff > 0 || s->lowFpsReTrips > 0) {
      s->lowFpsBypass = false;
      s->lowFpsConsecSlow = 0;
      s->lowFpsConsecFast = 0;
      s->lowFpsBackoff = 0;
      s->lowFpsReTrips = 0;
    }
  } else if (s->realFrames > 60 && !wasLoadingHitch && !(s->baseFpsCap > 0 && s->baseFpsCap <= 22)) {
    double rawBaseFps = (s->rawBaseEmaMs > 1.0) ? (1000.0 / s->rawBaseEmaMs) : 60.0;
    if (!s->lowFpsBypass) {
      if (rawBaseFps < 15.5) s->lowFpsConsecSlow++;
      else s->lowFpsConsecSlow = 0;
      if ((s->lowFpsBackoff > 0 || s->lowFpsReTrips > 0) &&
          s->lowFpsLastResumeMs > 0.0 && (c0 - s->lowFpsLastResumeMs) > 20000.0) {
        s->lowFpsBackoff = 0;
        s->lowFpsReTrips = 0;
      }
      if (s->lowFpsConsecSlow >= 30) {
        s->lowFpsBypass = true;
        s->lowFpsConsecSlow = 0;
        s->lowFpsConsecFast = 0;
        if (s->lowFpsLastResumeMs > 0.0 && (c0 - s->lowFpsLastResumeMs) < 20000.0) {
          if (s->lowFpsBackoff < 4) s->lowFpsBackoff++;
          if (s->lowFpsReTrips < 3) s->lowFpsReTrips++;
        } else {
          s->lowFpsBackoff = 0;
          s->lowFpsReTrips = 0;
        }
        static const double kBackoffMs[5] = {3000.0, 8000.0, 15000.0, 30000.0, 60000.0};
        double effBackoff = (s->lowFpsReTrips >= 2) ? 60000.0 : kBackoffMs[std::min(s->lowFpsBackoff, 4)];
        double effResumeFps = (s->lowFpsReTrips >= 2) ? 22.0 : (18.5 + 1.0 * (double)s->lowFpsReTrips);
        s->lowFpsLastTripMs = c0;
        s->lowFpsResumeAfterMs = c0 + effBackoff;
        LOGF("LOW BASE FPS GUARD ON (rawBase=%.1fms ~%.1f FPS < 15.5, backoff=%ds, retrips=%d, resume>%.1f) -> bypassing interpolation",
             s->rawBaseEmaMs, rawBaseFps, (int)(effBackoff / 1000.0), s->lowFpsReTrips, effResumeFps);
      }
    } else {
      double resumeFps = (s->lowFpsReTrips >= 2) ? 22.0 : (18.5 + 1.0 * (double)s->lowFpsReTrips);
      int reqFastFrames = (s->lowFpsReTrips >= 2) ? 45 : 24;
      if (rawBaseFps > resumeFps) s->lowFpsConsecFast++;
      else s->lowFpsConsecFast = 0;
      bool fastRecover = (s->lowFpsReTrips < 2) && (rawBaseFps > 30.0 && s->lowFpsConsecFast >= 16 && c0 >= s->lowFpsLastTripMs + 2000.0);
      if ((c0 >= s->lowFpsResumeAfterMs && s->lowFpsConsecFast >= reqFastFrames) || fastRecover) {
        s->lowFpsBypass = false;
        s->lowFpsConsecSlow = 0;
        s->lowFpsConsecFast = 0;
        s->lowFpsLastResumeMs = c0;
        LOGF("LOW BASE FPS GUARD OFF (rawBase=%.1fms ~%.1f FPS > %.1f) -> resuming FrameGen",
             s->rawBaseEmaMs, rawBaseFps, resumeFps);
      }
    }
  }
  uint32_t realIdx = pPI->pImageIndices[0];
  VkImage realImg = s->realImgs[realIdx];
  int cur = s->curSlot;
  int prev1 = (cur + 3) % 4;
  int p = s->parity;

  /* ---- TRUE 1-FRAME DECOUPLED PRESENTER PATH (FrameGen 2.2: double-buffered cbPack[2]/fencePack[2]/presQ[2]!) ---- */
  if (s->use1Frame.load(std::memory_order_acquire)) {
    /* 1. Wait ONLY for parity slot p from 2 frames ago (0.00ms steady-state stall while Frame N-1 runs NPU+Warp!). */
    double presWaitMs = waitPresSlotFree(s, p);
    if (s->packInFlight[p]) {
      d->waitFences(d->dev, 1, &s->fencePack[p], VK_TRUE, 1000000000ULL);
      s->packInFlight[p] = false;
    }
    s->sumPresWait += presWaitMs;
    s->sumWaitNpu += presWaitMs;

    /* Propagate any WSI resize/out-of-date error from background presenter immediately */
    VkResult prevErr = (VkResult)s->lastPresErr.exchange((int)VK_SUCCESS, std::memory_order_relaxed);
    if (prevErr == VK_ERROR_OUT_OF_DATE_KHR || prevErr == VK_ERROR_SURFACE_LOST_KHR || prevErr == VK_ERROR_DEVICE_LOST) {
      drainPresenter(s);
      return lockedPresent(d, s, q, pPI);
    }

    /* cbPack[p] & fencePack[p] are 100% idle -> collect slot p timestamps & gpuQ EMA */
    if (s->profEnabled && s->packTsValid[p] && s->qpool && d->getQueryPoolResults) {
      uint64_t ts[6]{};
      if (d->getQueryPoolResults(d->dev, s->qpool, (uint32_t)(p * 6), 6, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
        double k = (double)d->tsPeriodNs * 1e-6;
        if (ts[5] >= ts[0]) {
          s->tPackCopy += (ts[1] - ts[0]) * k;
          s->tPackQrgb += (ts[2] - ts[1]) * k;
          s->tPackDec  += (ts[3] - ts[2]) * k;
          s->tPackFgmv += (ts[4] - ts[3]) * k;
          s->tPackS1   += (ts[5] - ts[4]) * k;
          s->tPackTot  += (ts[5] - ts[0]) * k;
          s->tPackCnt++;
        }
      }
      s->packTsValid[p] = false;
    }
    if (s->realFrames > 1 && s->wLastGpuQueueMs > 0.0 && s->wLastGpuQueueMs < 150.0) {
      s->emaGpuQueueMs = (s->emaGpuQueueMs <= 0.0) ? s->wLastGpuQueueMs : (s->emaGpuQueueMs * 0.80 + s->wLastGpuQueueMs * 0.20);
      s->sumGpuQueue += s->wLastGpuQueueMs;
    }
    {
      uint64_t snapGen = 0, snapHoldCnt = 0, snapFgHoldCnt = 0, snapGenHoldCnt = 0, snapWarpCnt = 0;
      double snapWarpTot = 0, snapWarpSh = 0, snapWarpGenCp = 0, snapWarpHistCp = 0;
      double snapHoldSum = 0, snapFgHoldSum = 0, snapGenHoldSum = 0, snapPresSum = 0, snapAcqSum = 0, snapS1 = 0, snapBr = 0, snapS3 = 0, snapBrCp = 0, snapBrNe = 0;
      bool doProfLog = false, doSummaryLog = false;
      {
        std::lock_guard<std::mutex> olk(s->outMu);
        snapGen = s->genFrames;
        snapHoldCnt = s->holdCnt;
        snapHoldSum = s->sumHoldMs;
        snapFgHoldCnt = s->fgHoldCnt;
        snapFgHoldSum = s->sumFgHoldMs;
        snapGenHoldCnt = s->genHoldCnt;
        snapGenHoldSum = s->sumGenHoldMs;
        snapPresSum = s->sumPres;
        snapAcqSum = s->sumAcq;
        snapS1 = s->sumS1; snapBr = s->sumBridge; snapS3 = s->sumS3;
        snapBrCp = s->sumBrCopy; snapBrNe = s->sumBrNeon;
        if (s->profEnabled && s->realFrames > 1 && s->realFrames % 120 == 0 && s->tPackCnt > 0 && s->tWarpCnt > 0) {
          doProfLog = true;
          snapWarpCnt = s->tWarpCnt;
          snapWarpTot = s->tWarpTot; snapWarpSh = s->tWarpSh;
          snapWarpGenCp = s->tWarpGenCp; snapWarpHistCp = s->tWarpHistCp;
          s->tWarpCnt = 0;
          s->tWarpTot = s->tWarpSh = s->tWarpGenCp = s->tWarpHistCp = 0;
        }
        if (s->realFrames > 1 && s->realFrames % 240 == 0 && snapGen > 0 && snapHoldCnt > 0) {
          doSummaryLog = true;
        }
      }
      if (doProfLog && snapHoldCnt > 0) {
        double np = (double)s->tPackCnt, nw = (double)snapWarpCnt;
        double gDen = snapGen > 0 ? (double)snapGen : 1.0;
        LOGF("PROF(n=%llu) gpu_pack=%.2fms (copy=%.2f qrgb=%.2f dec=%.2f fgmv=%.2f s1/brGm=%.2f) | gpu_warp=%.2fms (sh=%.2f genCp=%.2f hCp=%.2f) | br=%.2fms (cp=%.2f neon=%.2f qC=%d splC=%d) | jit=%.2fms gpuQ=%.1fms hold=%.1fms fgHold=%.1fms genHold=%.1fms pW=%.2fms (emaF=%.1f emaC=%.1f)",
             (unsigned long long)snapGen,
             s->tPackTot / np, s->tPackCopy / np, s->tPackQrgb / np, s->tPackDec / np, s->tPackFgmv / np, s->tPackS1 / np,
             snapWarpTot / nw, snapWarpSh / nw, snapWarpGenCp / nw, snapWarpHistCp / nw,
             snapBr / gDen, snapBrCp / gDen, snapBrNe / gDen,
             (int)s->qRgbIsCached, (int)s->splCpuIsCached,
             s->jitCnt > 0 ? s->sumJitSleep / s->jitCnt : 0.0, s->emaGpuQueueMs,
             snapHoldSum / (double)snapHoldCnt,
             snapFgHoldCnt > 0 ? (snapFgHoldSum / (double)snapFgHoldCnt) : 0.0,
             snapGenHoldCnt > 0 ? (snapGenHoldSum / (double)snapGenHoldCnt) : 0.0,
             s->sumPresWait / (double)s->realFrames,
             s->emaFrameMs, s->emaCpuMs);
        s->tPackCnt = 0;
        s->tPackTot = s->tPackCopy = s->tPackQrgb = s->tPackDec = s->tPackFgmv = s->tPackS1 = 0;
        s->sumJitSleep = 0; s->jitCnt = 0;
      }
      if ((snapHoldCnt > 0 || s->lowFpsBypass) && !s->statusPath.empty()) {
        double nowSt = now_ms();
        if (nowSt - s->lastStatusWrite >= 1000.0) {
          double dtS = (s->statusLastT > 0.0) ? ((nowSt - s->statusLastT) / 1000.0) : 0.0;
          double bFps = (dtS > 0.1 && s->realFrames >= s->statusLastReal) ? ((s->realFrames - s->statusLastReal) / dtS) : 0.0;
          double sFps = (dtS > 0.1 && snapGen >= s->statusLastGen) ? (((s->realFrames - s->statusLastReal) + (snapGen - s->statusLastGen)) / dtS) : 0.0;
          double nMs = s->lowFpsBypass ? 0.0 : (s->wLastUsedFused ? s->wLastS3Ms : (s->wLastS1Ms + s->wLastS3Ms));
          double rFps = s->lowFpsBypass ? (18.5 + 1.0 * (double)std::min(s->lowFpsReTrips, 2)) : 0.0;
          writeFgStatus(s->statusPath, s->lowFpsBypass ? "low_fps" : "active", s->W, s->H, s->fgMult, bFps, sFps, nMs, s->wLastUsedFused, rFps,
                        s->emaFrameMs, s->emaCpuMs, s->emaGpuQueueMs);
          s->lastStatusWrite = nowSt;
          s->statusLastT = nowSt;
          s->statusLastReal = s->realFrames;
          s->statusLastGen = snapGen;
        }
      }
      if (doSummaryLog) {
        double dt = (now_ms() - s->tFirst) / 1000.0;
        LOGF("FSR4-MLFG[1F] gen=%llu real=%llu gm=%llu (%.1f shown FPS) | pW=%.2f hold=%.1f acq=%.2f pres=%.2f cpu=%.2f s1=%.2f br=%.2f(%s) s3=%.2f",
             (unsigned long long)snapGen, (unsigned long long)s->realFrames, (unsigned long long)s->gameMvFrames,
             dt > 0.01 ? (snapGen + s->realFrames) / dt : 0.0,
             s->sumPresWait / s->realFrames, snapHoldSum / snapHoldCnt,
             snapAcqSum / snapGen, snapPresSum / snapHoldCnt, s->sumCpu / s->realFrames,
             snapS1 / snapGen, snapBr / snapGen,
             (s->gpuBridgeGm && s->gameMvFrames > 0) ? "gpu-gm" : (s->gpuBridge ? "gpu" : "cpu"),
             snapS3 / snapGen);
      }
    }

    /* 2. Low-FPS bypass: drain presenter for strict chronological order, then 0ms pure passthrough */
    if (s->lowFpsBypass) {
      drainPresenter(s);
      s->needSeedHist = true;
      s->hudMaskValid = false;
      s->flowValid = false;
      VkResult pr = lockedDirectPresentMonotonic(d, s, q, pPI);
      s->realFrames++;
      applyBaseCapOrJit(s, 0.0);
      return pr;
    }

    /* 3. Snapshot VELAFGM1 GameMV + Depth metadata if a fresh FSR4/DittoSR dispatch arrived */
    bool kickNext = (s->realFrames >= 1) && !s->needSeedHist;
    int nextPair = prev1;
    bool nextHasGameMv = false;
    bool nextSkipS1 = false;
    bool nextForceCut = false;
    VkImageView gmMvView = VK_NULL_HANDLE, gmDepCView = VK_NULL_HANDLE, gmDepPView = VK_NULL_HANDLE;
    uint32_t gmRW = 0, gmRH = 0, gmMvW = 0, gmMvH = 0, gmFlags = 0;
    float gmScaleX = 0.0f, gmScaleY = 0.0f;
    uint64_t gmCapDelta = 0;
    {
      std::lock_guard<std::mutex> mlk(d->fgMeta.mu);
      d->fgMeta.completedFrames++;
      gcRetiredMetaRings(d, false);
      if (kickNext && s->gameMvEnabled) {
        auto& fm = d->fgMeta;
        if (fm.ringReady && fm.latestIdx >= 0 && fm.totalCaptured != fm.consumedCaptured) {
          bool delayed1F = (fm.slotMeta[fm.latestIdx].flags & VELA_FG_F_DELAYED_1FRAME) != 0;
          int curMetaIdx = delayed1F ? fm.prevIdx : fm.latestIdx;
          int prevMetaIdx = delayed1F ? fm.prev2Idx : fm.prevIdx;
          if (curMetaIdx >= 0 && prevMetaIdx >= 0 && fm.slotMeta[curMetaIdx].valid &&
              fm.slotMeta[curMetaIdx].rw >= 320 && fm.slotMeta[curMetaIdx].rh >= 180) {
            const auto& sm = fm.slotMeta[curMetaIdx];
            gmCapDelta = fm.totalCaptured - fm.consumedCaptured;
            nextHasGameMv = true;
            nextSkipS1 = s->skipS1OnGameMv;
            nextForceCut = fm.resetSeen || ((sm.flags & VELA_FG_F_RESET) != 0);
            fm.resetSeen = false;
            fm.consumedSeq = sm.seq;
            fm.consumedCaptured = fm.totalCaptured;
            gmMvView   = fm.mvView[curMetaIdx];
            gmDepCView = fm.depView[curMetaIdx];
            gmDepPView = fm.depView[prevMetaIdx];
            gmRW = sm.rw; gmRH = sm.rh;
            gmMvW = (sm.mvW > 0) ? sm.mvW : sm.rw;
            gmMvH = (sm.mvH > 0) ? sm.mvH : sm.rh;
            gmFlags = sm.flags;
            gmScaleX = sm.mvScaleX; gmScaleY = sm.mvScaleY;
          } else {
            fm.consumedCaptured = fm.totalCaptured;
          }
        } else if (fm.resetSeen) {
          nextForceCut = true;
          fm.resetSeen = false;
        }
      }
    }
    if (nextHasGameMv && s->deadGameMvCooldown > 0) {
      s->deadGameMvCooldown--;
      nextHasGameMv = false;
      nextSkipS1 = false;
    }
    if (nextHasGameMv) {
      bool needGmSub = (s->fgMult >= 3 || s->targetFps > 0) && (s->realImgs.size() >= 7);
      if (!ensureGameMvAllocated(d, s, needGmSub)) { nextHasGameMv = false; nextSkipS1 = false; }
    }
    if (nextHasGameMv) {
    if (!ensureGameMvAllocated(d, s, false)) { nextHasGameMv = false; nextSkipS1 = false; }
  }
  if (nextHasGameMv && nextSkipS1 && !ensureS3Connected(d, s)) nextHasGameMv = false;
    bool doGpuBridgeGm = nextHasGameMv && nextSkipS1 && s->gpuBridgeGm && s->pBridgeGm;
    bool fuseGmBridge = doGpuBridgeGm && s->useMv64 && (s->mvW == s->s3W) && (s->mvH == s->s3H) && (s->s3HPad == s->s3H) && (s->s3.buf != VK_NULL_HANDLE);
    bool doFused = kickNext && !(nextHasGameMv && nextSkipS1) && s->hasFusedNpu &&
                   (s->fusedIsRife ? (s->pPackRife != VK_NULL_HANDLE) : (s->pPackFused != VK_NULL_HANDLE));
    bool needPackS1 = kickNext && !(nextHasGameMv && nextSkipS1) && !doFused && (s->s1.buf != VK_NULL_HANDLE);
    bool needQrgbCur = (!doGpuBridgeGm && !doFused) && (!s->gpuBridge || (nextHasGameMv && !doGpuBridgeGm));
    bool needQrgbPrev = needQrgbCur && kickNext && !s->qRgbValid[nextPair];
    bool needLumaCur = doFused || needPackS1 || (!kickNext && !(nextHasGameMv && nextSkipS1));
    bool needLumaPrev = (doFused || needPackS1) && !s->lumaPyrValid[nextPair];
    int inSlot = p;

    bool needPrevNpuDone = (doFused && (!s->fused.hasPp2 || (s->packRingDepth > 2 && !s->fused.hasPp3))) ||
                           (needPackS1 && (!s->s1.hasPp2 || (s->packRingDepth > 2 && !s->s1.hasPp3))) ||
                           (doGpuBridgeGm && (!s->s3.hasPp2 || (s->packRingDepth > 2 && !s->s3.hasPp3))) ||
                           (nextHasGameMv && !doGpuBridgeGm);
    if (needPrevNpuDone) {
      double extraW = waitNpuStage(s);
      s->sumPresWait += extraW;
      s->sumWaitNpu += extraW;
    }

    if (nextHasGameMv) {
      VkDescriptorImageInfo diM{s->sampNear, gmMvView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
      VkDescriptorImageInfo diDC{s->sampNear, gmDepCView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
      VkDescriptorImageInfo diDP{s->sampNear, gmDepPView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
      uint32_t bSamp = s->useMv64 ? 10u : 12u;
      VkWriteDescriptorSet wDyn[3] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMv[nextPair][inSlot], bSamp + 0u, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diM, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMv[nextPair][inSlot], bSamp + 1u, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diDC, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMv[nextPair][inSlot], bSamp + 2u, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diDP, nullptr, nullptr},
      };
      d->updateDs(d->dev, 3, wDyn, 0, nullptr);
    }

    /* 4. Record & submit cbPack[p] (realImg->hist[cur], realImg untouched->PRESENT_SRC_KHR, [qRgb], [fg10_mv + bridge/pack]) */
    VkCommandBuffer cbP = s->cbPack[p];
    VkDeviceSize cutOff = (VkDeviceSize)inSlot * 256ULL;
    uint32_t qBase = (uint32_t)(p * 6);
    d->resetFences(d->dev, 1, &s->fencePack[p]);
    d->resetCb(cbP, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    d->beginCb(cbP, &bi);
    bool doProfPack = s->profEnabled && s->qpool && d->cmdResetQueryPool && d->cmdWriteTimestamp;
    if (doProfPack) {
      d->cmdResetQueryPool(cbP, s->qpool, qBase, 6);
      d->cmdWriteTimestamp(cbP, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, s->qpool, qBase + 0);
    }
    if (!s->dummyValInit || !s->hudMaskInit || !s->flowInit || !s->splatOccInit || !s->lumaPyrInit ||
        (s->hasFusedNpu && s->fusedIsRife && !s->histSmallInit)) {
      VkImageMemoryBarrier initBars[15]{};
      uint32_t initCnt = 0;
      if (!s->dummyValInit) {
        initBars[initCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->dummyValImg, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        s->dummyValInit = true;
      }
      if (!s->hudMaskInit) {
        for (int m = 0; m < 2; m++) {
          initBars[initCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT,
                                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->hudMaskImg[m], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        }
        s->hudMaskInit = true;
        s->hudMaskValid = false;
      }
      if (!s->flowInit) {
        for (int m = 0; m < 2; m++) {
          initBars[initCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT,
                                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->flowImg[m], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        }
        s->flowInit = true;
        s->flowValid = false;
      }
      if (!s->splatOccInit) {
        for (int m = 0; m < 2; m++) {
          initBars[initCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT,
                                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->splatOccImg[m], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        }
        s->splatOccInit = true;
      }
      if (!s->lumaPyrInit) {
        for (int m = 0; m < 4; m++) {
          initBars[initCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT,
                                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->lumaPyrImg[m], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
          s->lumaPyrValid[m] = false;
        }
        s->lumaPyrInit = true;
      }
      if (s->hasFusedNpu && s->fusedIsRife && !s->histSmallInit) {
        for (int m = 0; m < 4; m++) {
          if (s->histSmallImg[m]) {
            initBars[initCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT,
                                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                   VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->histSmallImg[m], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
          }
          s->histSmallValid[m] = false;
        }
        s->histSmallInit = true;
      }
      d->cmdBarrier(cbP, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 0, nullptr, 0, nullptr, initCnt, initBars);
    }

    /* Batched pre-copy and post-copy barriers for realImg + histImg[cur] */
    {
      VkImageMemoryBarrier cpPre[2] = {
        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
         VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, realImg, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
         s->histInit[cur] ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->histImg[cur], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
      };
      d->cmdBarrier(cbP,
                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 0, nullptr, 0, nullptr, 2, cpPre);
    }
    copyOrBlit(d, s, cbP, realImg, s->histImg[cur], s->canCopy);
    s->histInit[cur] = true;
    s->histSmallValid[cur] = false;
    bool hoistedCutFill = false;
    if (doFused && s->fusedIsRife) {
      if (d->cmdFillBuffer) {
        d->cmdFillBuffer(cbP, s->cutBuf, cutOff, 16, 0);
        hoistedCutFill = true;
      } else if (s->cutPtr) {
        volatile uint32_t* cp = s->cutPtr + inSlot * 64;
        for (int k = 0; k < 4; k++) cp[k] = 0;
      }
    }
    {
      VkImageMemoryBarrier cpPost[2] = {
        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->histImg[cur], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_READ_BIT, 0,
         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, realImg, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
      };
      d->cmdBarrier(cbP, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                    0, 0, nullptr, 0, nullptr, 2, cpPost);
    }
    if (doProfPack) d->cmdWriteTimestamp(cbP, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->qpool, qBase + 1);

    int hdrModePack = s->isHdrFloat ? 1 : (s->isPq ? 2 : 0);
    if (needQrgbCur || needLumaCur) {
      bool doPrev = needQrgbPrev || needLumaPrev;
      VkImageMemoryBarrier lPre[2]{};
      uint32_t lPreCnt = 0;
      lPre[lPreCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->lumaPyrImg[cur], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      if (doPrev && nextPair != cur) {
        lPre[lPreCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->lumaPyrImg[nextPair], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      }
      d->cmdBarrier(cbP, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 0, nullptr, 0, nullptr, lPreCnt, lPre);

      struct { int isHdrFloat, writeQrgb; } pcQ{hdrModePack, needQrgbCur ? 1 : 0};
      d->cmdBindPipe(cbP, VK_PIPELINE_BIND_POINT_COMPUTE, s->pPackQrgb);
      d->cmdBindDs(cbP, VK_PIPELINE_BIND_POINT_COMPUTE, s->plPackQrgb, 0, 1, &s->dsPackQrgb[cur], 0, nullptr);
      d->cmdPushConst(cbP, s->plPackQrgb, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcQ), &pcQ);
      d->cmdDispatch(cbP, (480 + 15) / 16, (270 + 7) / 8, 1);
      s->lumaPyrValid[cur] = true;
      s->qRgbValid[cur] = needQrgbCur;
      if (doPrev && nextPair != cur) {
        pcQ.writeQrgb = needQrgbPrev ? 1 : 0;
        d->cmdBindDs(cbP, VK_PIPELINE_BIND_POINT_COMPUTE, s->plPackQrgb, 0, 1, &s->dsPackQrgb[nextPair], 0, nullptr);
        d->cmdPushConst(cbP, s->plPackQrgb, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcQ), &pcQ);
        d->cmdDispatch(cbP, (480 + 15) / 16, (270 + 7) / 8, 1);
        s->lumaPyrValid[nextPair] = true;
        if (needQrgbPrev) s->qRgbValid[nextPair] = true;
      }

      VkImageMemoryBarrier lPost[2]{};
      uint32_t lPostCnt = 0;
      lPost[lPostCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->lumaPyrImg[cur], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      if (doPrev && nextPair != cur) {
        lPost[lPostCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                             VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->lumaPyrImg[nextPair], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      }
      d->cmdBarrier(cbP, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 0, nullptr, 0, nullptr, lPostCnt, lPost);
    } else {
      s->qRgbValid[cur] = false;
      s->lumaPyrValid[cur] = false;
    }
    if (doProfPack) {
      d->cmdWriteTimestamp(cbP, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->qpool, qBase + 2);
      d->cmdWriteTimestamp(cbP, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->qpool, qBase + 3);
    }

    int effGmMult = (s->fgMult >= 3 && s->realImgs.size() >= 7) ? std::clamp(s->fgMult, 2, 4) : 2;
    bool doGmSubPack = nextHasGameMv && s->useMv64 && (effGmMult >= 3) && (s->dsFgMvSub[nextPair][0] != VK_NULL_HANDLE);
    if (nextHasGameMv) {
      if (doGpuBridgeGm && !fuseGmBridge) {
        if (d->cmdFillBuffer) d->cmdFillBuffer(cbP, s->cutBuf, cutOff, 16, 0);
        else if (s->cutPtr) { volatile uint32_t* cp = s->cutPtr + inSlot * 64; for (int k = 0; k < 4; k++) cp[k] = 0; }
      }
      VkImageMemoryBarrier gmPre[6]{};
      uint32_t gmPreCnt = 0;
      gmPre[gmPreCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->gameMvImg[nextPair], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      gmPre[gmPreCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->gameValImg[nextPair], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      if (doGmSubPack) {
        for (int sub = 0; sub < 2; sub++) {
          gmPre[gmPreCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->gameMvSubImg[nextPair][sub], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
          gmPre[gmPreCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->gameValSubImg[nextPair][sub], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        }
      }
      d->cmdBarrier(cbP, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 0, nullptr, 0, nullptr, gmPreCnt, gmPre);
      if (!s->useMv64) d->cmdBindPipe(cbP, VK_PIPELINE_BIND_POINT_COMPUTE, s->pFgMv);
      d->cmdBindDs(cbP, VK_PIPELINE_BIND_POINT_COMPUTE, s->plFgMv, 0, 1, &s->dsFgMv[nextPair][inSlot], 0, nullptr);
      struct FgMvPc {
        int szX, szY, rszX, rszY;
        int mode, which, rev, hasDepth;
        float scalex, scaley;
        int flip, pad;
        int mvszX, mvszY;
      } pcMv{};
      pcMv.szX = (int)s->mvW; pcMv.szY = (int)s->mvH;
      pcMv.rszX = (int)gmRW; pcMv.rszY = (int)gmRH;
      pcMv.mvszX = (int)gmMvW; pcMv.mvszY = (int)gmMvH;
      pcMv.rev = (gmFlags & VELA_FG_F_DEPTH_INVERTED) ? 1 : 0;
      pcMv.hasDepth = 1;
      float mvDivX = (gmFlags & VELA_FG_F_DISPLAY_RES_MV) ? (float)gmMvW : (float)gmRW;
      float mvDivY = (gmFlags & VELA_FG_F_DISPLAY_RES_MV) ? (float)gmMvH : (float)gmRH;
      pcMv.scalex = (gmFlags & VELA_FG_F_MV_NORM_UV) ? gmScaleX : (gmScaleX / mvDivX);
      pcMv.scaley = (gmFlags & VELA_FG_F_MV_NORM_UV) ? gmScaleY : (gmScaleY / mvDivY);
      pcMv.flip = (gmFlags & VELA_FG_F_FLIP_Y) ? 1 : 0;
      pcMv.pad = (fuseGmBridge ? (2 | (s->isHdrFloat ? 4 : 0) | (s->isPq ? 16 : 0)) : (doGpuBridgeGm ? 0 : 1)) | (doGmSubPack ? 8 : 0);
      VkMemoryBarrier compBar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                              VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
      uint32_t mvGx = (s->mvW + 15u) / 16u, mvGy = s->useMv64 ? ((s->mvH + 7u) / 8u) : ((s->mvH + 15u) / 16u);
      auto mv64PipeFor = [&](int mode) -> VkPipeline {
        switch (mode) {
          case 9: return s->pFgMv64Mode[0];
          case 3: return s->pFgMv64Mode[1];
          case 10: return s->pFgMv64Mode[2];
          case 6: return s->pFgMv64Mode[3];
          case 11: return s->pFgMv64Mode[4];
          case 13: return s->pFgMv64Mode[5];
          case 14: return s->pFgMv64Jfa;
          default: return s->pFgMv64Mode[5];
        }
      };
      auto runMvPass = [&](int mode, int which) {
        if (s->useMv64) d->cmdBindPipe(cbP, VK_PIPELINE_BIND_POINT_COMPUTE, mv64PipeFor(mode));
        pcMv.mode = mode; pcMv.which = which;
        d->cmdPushConst(cbP, s->plFgMv, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcMv), &pcMv);
        d->cmdDispatch(cbP, mvGx, mvGy, 1);
        if (mode != 13) {
          d->cmdBarrier(cbP, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        0, 1, &compBar, 0, nullptr, 0, nullptr);
        }
      };
      if (s->useMv64) {
        int reuseDdP = (s->ddPValid && !nextForceCut && gmCapDelta == 1ULL &&
                        gmRW == s->lastGmRW && gmRH == s->lastGmRH &&
                        gmMvW == s->lastGmMvW && gmMvH == s->lastGmMvH &&
                        pcMv.rev == s->lastGmRev && pcMv.flip == s->lastGmFlip) ? 1 : 0;
        runMvPass(9, reuseDdP);
        s->ddPValid = true; s->lastGmRW = gmRW; s->lastGmRH = gmRH;
        s->lastGmMvW = gmMvW; s->lastGmMvH = gmMvH;
        s->lastGmRev = pcMv.rev; s->lastGmFlip = pcMv.flip;
        runMvPass(3, 0); runMvPass(10, 0);
        // FrameGen 2.4: step=8 (A->B) + Fused 3-stage LDS JFA step=4->2->1 (B->A, 0 intermediate SSBO!) -> ends in fA/vA (which=0)!
        int finalWhich = 0;
        if (s->pFgMv64Jfa != VK_NULL_HANDLE) {
          runMvPass(6, (8 << 1) | 0);
          runMvPass(14, 1);
          finalWhich = 0;
        } else {
          runMvPass(6, (4 << 1) | 0);
          runMvPass(6, (2 << 1) | 1);
          runMvPass(6, (1 << 1) | 0);
          finalWhich = 1;
        }
        runMvPass(11, finalWhich); runMvPass(13, finalWhich);
        if (doGmSubPack) {
          float tSub[2] = { (effGmMult == 3) ? (1.0f / 3.0f) : 0.25f,
                            (effGmMult == 3) ? (2.0f / 3.0f) : 0.75f };
          for (int sub = 0; sub < 2; sub++) {
            d->cmdBarrier(cbP, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 1, &compBar, 0, nullptr, 0, nullptr);
            d->cmdBindDs(cbP, VK_PIPELINE_BIND_POINT_COMPUTE, s->plFgMv, 0, 1, &s->dsFgMvSub[nextPair][sub], 0, nullptr);
            uint32_t tU16 = (uint32_t)std::clamp((int)std::lround(tSub[sub] * 65535.0f), 1, 65534);
            pcMv.pad = (int)((tU16 << 16) | ((sub == 0) ? 8u : 0u));
            runMvPass(11, finalWhich);
            runMvPass(13, finalWhich);
          }
        }
      } else {
        runMvPass(9, 0); runMvPass(3, 0); runMvPass(4, 0); runMvPass(10, 0);
        runMvPass(6, (8 << 1) | 0);
        runMvPass(6, (4 << 1) | 1);
        runMvPass(6, (2 << 1) | 0);
        runMvPass(6, (1 << 1) | 1);
        runMvPass(11, 0); runMvPass(12, 0); runMvPass(13, 0);
      }
      VkImageMemoryBarrier gmPost[6]{};
      uint32_t gmPostCnt = 0;
      gmPost[gmPostCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                             VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->gameMvImg[nextPair], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      gmPost[gmPostCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                             VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->gameValImg[nextPair], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      if (doGmSubPack) {
        for (int sub = 0; sub < 2; sub++) {
          gmPost[gmPostCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                 VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->gameMvSubImg[nextPair][sub], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
          gmPost[gmPostCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                 VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->gameValSubImg[nextPair][sub], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        }
      }
      d->cmdBarrier(cbP, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 0, nullptr, 0, nullptr, gmPostCnt, gmPost);
    } else {
      s->ddPValid = false;
    }
    if (doProfPack) d->cmdWriteTimestamp(cbP, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->qpool, qBase + 4);

    if (doGpuBridgeGm || doFused || needPackS1) {
      /* GPU-side ordering for single-slot NPU buffers only (pp2 uses disjoint slots p vs p^1 -> zero stall!) */
      VkBufferMemoryBarrier preNpu[3]{};
      uint32_t preCnt = 0;
      if (doGpuBridgeGm && !fuseGmBridge && s->s3.buf && !s->s3.hasPp2) {
        preNpu[preCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->s3.buf, 0, VK_WHOLE_SIZE};
      }
      if (doFused && s->fused.buf && !s->fused.hasPp2) {
        preNpu[preCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->fused.buf, 0, VK_WHOLE_SIZE};
      }
      if (needPackS1 && s->s1.buf && !s->s1.hasPp2) {
        preNpu[preCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->s1.buf, 0, VK_WHOLE_SIZE};
      }
      if (preCnt > 0) {
        d->cmdBarrier(cbP, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      0, 0, nullptr, preCnt, preNpu, 0, nullptr);
      }
    }

    bool markHistSmallRead = false;
    if (doGpuBridgeGm && !fuseGmBridge) {
      VkBufferMemoryBarrier cutPre{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                                   VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT,
                                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                   VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->cutBuf, cutOff, 16};
      d->cmdBarrier(cbP, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &cutPre, 0, nullptr);
      d->cmdBindPipe(cbP, VK_PIPELINE_BIND_POINT_COMPUTE, s->pBridgeGm);
      d->cmdBindDs(cbP, VK_PIPELINE_BIND_POINT_COMPUTE, s->plBridgeGm, 0, 1, &s->dsBridgeGm[nextPair][inSlot], 0, nullptr);
      struct { int isHdrFloat, s3W, s3H, s3HPad; } pcBrGm{s->isHdrFloat, (int)s->s3W, (int)s->s3H, (int)s->s3HPad};
      d->cmdPushConst(cbP, s->plBridgeGm, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcBrGm), &pcBrGm);
      d->cmdDispatch(cbP, (s->s3W + 15u) / 16u, (s->s3HPad + 7u) / 8u, 1);
    } else if (doFused) {
      if (s->fusedIsRife) {
        if (!hoistedCutFill && !d->cmdFillBuffer && s->cutPtr) {
          volatile uint32_t* cp = s->cutPtr + inSlot * 64;
          for (int k = 0; k < 4; k++) cp[k] = 0;
        }
        VkBufferMemoryBarrier cutPre{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                                     VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT,
                                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                     VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->cutBuf, cutOff, 16};
        bool writeSmall = (s->histSmallImg[cur] != VK_NULL_HANDLE);
        VkImageMemoryBarrier smPre{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                   VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                   VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->histSmallImg[cur],
                                   {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        d->cmdBarrier(cbP, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &cutPre, writeSmall ? 1u : 0u, writeSmall ? &smPre : nullptr);
        bool useSmallPrev = writeSmall && s->histSmallValid[nextPair] && (s->pPackRifeSmall != VK_NULL_HANDLE);
        d->cmdBindPipe(cbP, VK_PIPELINE_BIND_POINT_COMPUTE, useSmallPrev ? s->pPackRifeSmall : s->pPackRife);
        d->cmdBindDs(cbP, VK_PIPELINE_BIND_POINT_COMPUTE, s->plPackRife, 0, 1, &s->dsPackFused[nextPair][inSlot], 0, nullptr);
        static const bool kForceRifeMultiPassPack = (getenv("VELA_NPUFG_RIFE_MULTIPASS") && atoi(getenv("VELA_NPUFG_RIFE_MULTIPASS")) != 0);
        int effMultPack = (s->fgMult >= 3 && s->realImgs.size() >= 7) ? std::clamp(s->fgMult, 2, 4) : 2;
        float tPack = kForceRifeMultiPassPack ? (1.0f / (float)effMultPack) : 0.5f;
        struct { int isHdrFloat, inW, inH; float t; int flags; } pcPr{hdrModePack, (int)s->fusedInW, (int)s->fusedInH, tPack, writeSmall ? 1 : 0};
        d->cmdPushConst(cbP, s->plPackRife, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcPr), &pcPr);
        d->cmdDispatch(cbP, ((s->fusedInW >> 2) + 15u) / 16u, (s->fusedInH + 7u) / 8u, 1);
        if (writeSmall) {
          s->histSmallValid[cur] = true;
          markHistSmallRead = true;
        }
      } else {
        d->cmdBindPipe(cbP, VK_PIPELINE_BIND_POINT_COMPUTE, s->pPackFused);
        d->cmdBindDs(cbP, VK_PIPELINE_BIND_POINT_COMPUTE, s->plPackS1, 0, 1, &s->dsPackFused[nextPair][inSlot], 0, nullptr);
        struct { int isHdrFloat, inW, inH, isU8; } pcPf{hdrModePack, (int)s->fusedInW, (int)s->fusedInH, s->fusedIsU8 ? 1 : 0};
        d->cmdPushConst(cbP, s->plPackS1, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcPf), &pcPf);
        uint32_t pfW = s->fusedIsU8 ? (s->fusedInW >> 1) : s->fusedInW;
        d->cmdDispatch(cbP, (pfW + 15u) / 16u, (s->fusedInH + 7u) / 8u, 1);
      }
    } else if (needPackS1) {
      d->cmdBindPipe(cbP, VK_PIPELINE_BIND_POINT_COMPUTE, s->pPackS1);
      d->cmdBindDs(cbP, VK_PIPELINE_BIND_POINT_COMPUTE, s->plPackS1, 0, 1, &s->dsPackS1[nextPair][inSlot], 0, nullptr);
      d->cmdPushConst(cbP, s->plPackS1, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &hdrModePack);
      d->cmdDispatch(cbP, (60 + 15) / 16, (144 + 7) / 8, 1);
    }
    if (doProfPack) {
      d->cmdWriteTimestamp(cbP, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->qpool, qBase + 5);
      s->packTsValid[p] = true;
    }

    VkBufferMemoryBarrier bbs[5];
    uint32_t bbCnt = 0;
    if (needQrgbCur) {
      bbs[bbCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                      VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->qRgbBuf[cur], 0, 480ULL * 270 * 4};
      if (needQrgbPrev) {
        bbs[bbCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->qRgbBuf[nextPair], 0, 480ULL * 270 * 4};
      }
    }
    if (nextHasGameMv && !doGpuBridgeGm && s->splCpuBuf) {
      bbs[bbCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                      VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->splCpuBuf, 0, VK_WHOLE_SIZE};
    }
    if (doGpuBridgeGm) {
      bbs[bbCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                      VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->s3.buf, s->s3.inOff[inSlot], s->s3.bytes[0]};
      bbs[bbCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                      VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->cutBuf, cutOff, 16};
    } else if (doFused) {
      bbs[bbCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                      VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->fused.buf, s->fused.inOff[inSlot], s->fused.bytes[0]};
      if (s->fusedIsRife) {
        bbs[bbCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->cutBuf, cutOff, 16};
      }
    } else if (needPackS1) {
      bbs[bbCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                      VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->s1.buf, s->s1.inOff[inSlot], s->s1.bytes[0]};
    }
    if (bbCnt > 0 || markHistSmallRead) {
      VkImageMemoryBarrier smPost{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                  VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                  VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                  VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->histSmallImg[cur],
                                  {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      VkPipelineStageFlags dsFinal = (bbCnt > 0 ? VK_PIPELINE_STAGE_HOST_BIT : 0u) |
                                     (markHistSmallRead ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : 0u);
      d->cmdBarrier(cbP, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dsFinal, 0, 0, nullptr,
                    bbCnt, bbCnt > 0 ? bbs : nullptr,
                    markHistSmallRead ? 1u : 0u, markHistSmallRead ? &smPost : nullptr);
    }
    d->endCb(cbP);

    VkPipelineStageFlags wStgBuf[8];
    std::vector<VkPipelineStageFlags> wStgHeap;
    const VkPipelineStageFlags* wStgPtr = nullptr;
    if (pPI->waitSemaphoreCount > 0) {
      if (pPI->waitSemaphoreCount <= 8) {
        for (uint32_t wi = 0; wi < pPI->waitSemaphoreCount; wi++)
          wStgBuf[wi] = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        wStgPtr = wStgBuf;
      } else {
        wStgHeap.assign(pPI->waitSemaphoreCount, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        wStgPtr = wStgHeap.data();
      }
    }
    VkSemaphore sigA = s->semReal[p];
    VkSubmitInfo siA{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, pPI->waitSemaphoreCount, pPI->pWaitSemaphores,
                     wStgPtr, 1, &cbP, kickNext ? 0u : 1u, kickNext ? nullptr : &sigA};
    {
      std::lock_guard<std::mutex> qlk(d->queueMutexFor(q));
      d->queueSubmit(q, 1, &siA, s->fencePack[p]);
    }
    s->packSubmitMs[p] = now_ms();
    uint64_t curSeq = ++s->frameSeq;
    {
      /* P0-4 Latency fix: exchange curFrameFirstSubmitNs atomically INSIDE jitRingMu right after queueSubmit (eliminates bubble race!) */
      std::lock_guard<std::mutex> rlk(s->jitRingMu);
      uint64_t frameFirstSubNs = d->curFrameFirstSubmitNs.exchange(0ULL, std::memory_order_relaxed);
      double fsMs = (frameFirstSubNs > 0ULL) ? ((double)frameFirstSubNs * 1e-6) : s->packSubmitMs[p];
      s->submitRing[curSeq & 3u] = {curSeq, fsMs, s->packSubmitMs[p]};
    }

    /* 5. Seed frame (frame 0 or post-bypass resume): present realImg directly with ZERO synchronous waitFences stall! */
    if (!kickNext) {
      s->needSeedHist = false;
      VkPresentInfoKHR piR = *pPI;
      piR.waitSemaphoreCount = 1;
      piR.pWaitSemaphores = &s->semReal[p];
      VkResult pr = lockedDirectPresentMonotonic(d, s, q, &piR);
      s->packInFlight[p] = true;
      s->realFrames++;
      s->curSlot = (cur + 1) % 4;
      s->parity = (p + 1) % s->packRingDepth;
      applyBaseCapOrJit(s, 0.0);
      return pr;
    }

    FgSwapState::PresJob job{};
    job.pair = nextPair;
    job.realIdx = realIdx;
    job.parity = p;
    job.fgMult = s->fgMult;
    job.gmSubMult = doGmSubPack ? effGmMult : 0;
    job.hasGameMv = nextHasGameMv;
    job.skipS1 = nextSkipS1;
    job.gpuBridgeGmDone = doGpuBridgeGm;
    job.useFused = doFused;
    job.forceCut = nextForceCut;
    job.frameEntryMs = c0;
    job.kickMs = now_ms();
    job.emaFrameMs = s->emaFrameMs;
    job.frameSeq = curSeq;

    /* P1-1 Fractional Target FPS (target_fps = 60 | 90 | 120 | 144): PLL accumulator + VRR/fixed-Hz guardrails! */
    if (s->targetFps >= 45 && !nextForceCut) {
      uint64_t effR = (s->refreshDurationNs >= 2000000ULL && s->refreshDurationNs <= 50000000ULL) ? s->refreshDurationNs : 8333333ULL;
      if (s->obsRefreshNs >= 5000000ULL && (double)s->obsRefreshNs < (double)effR * 0.80) effR = s->obsRefreshNs;
      double refreshHz = 1e9 / (double)effR;
      bool vrrOn = (s->vrrEnvOverride == 1) || (s->vrrEnvOverride != 0 && s->vrrDetected);
      double effTarget = (double)s->targetFps;
      if (!vrrOn) {
        /* Fixed-Hz divisor guardrail: snap target FPS to nearest clean divisor of refreshHz (zero 3:2 pulldown judder!) */
        int div = std::max(1, (int)std::lround(refreshHz / std::max(effTarget, 30.0)));
        effTarget = refreshHz / (double)div;
      } else {
        effTarget = std::min(effTarget, refreshHz * 0.98);
      }
      double tOutMs = 1000.0 / std::max(effTarget, 30.0);
      double dtBase = std::clamp(s->emaFrameMs, 6.0, 50.0);
      job.fracDtNs = (uint64_t)(tOutMs * 1e6);
      if (dtBase <= tOutMs * 1.03) {
        job.fracK = 1;
        job.fracLastIsReal = true;
        job.fracT[0] = 1.0f;
        s->pllInit = false;
      } else {
        if (!s->pllInit) {
          s->pllVirtRealMs = c0;
          s->pllCursorMs = c0;
          s->pllInit = true;
        } else {
          s->pllVirtRealMs = (s->pllVirtRealMs + dtBase) * 0.90 + c0 * 0.10;
        }
        double tPrev = s->pllVirtRealMs - dtBase;
        if (s->pllCursorMs < tPrev) s->pllCursorMs = tPrev;
        if (s->pllCursorMs > s->pllVirtRealMs + tOutMs) s->pllCursorMs = tPrev;
        int kCnt = 0;
        /* Cap fractional synthesis to <= 3 total outputs/real frame (<= 2 gen) so dips never explode to 4x & 200ms hold! */
        while (s->pllCursorMs <= s->pllVirtRealMs + 0.001 && kCnt < 3) {
          float tNorm = (float)std::clamp((s->pllCursorMs - tPrev) / std::max(dtBase, 1.0), 0.01, 1.0);
          job.fracT[kCnt++] = tNorm;
          s->pllCursorMs += tOutMs;
        }
        if (kCnt <= 0) {
          job.fracK = 1;
          job.fracLastIsReal = true;
          job.fracT[0] = 1.0f;
        } else {
          job.fracK = kCnt;
          job.fracLastIsReal = (job.fracT[kCnt - 1] >= 0.93f);
          if (job.fracLastIsReal) job.fracT[kCnt - 1] = 1.0f;
        }
      }
    } else {
      s->pllInit = false;
    }

    /* Deep-copy pPI->pNext values (NEVER stack pointers!) so Presenter Thread owns valid handles after return */
    struct VelaPresentId2Khr { VkStructureType sType; const void* pNext; uint32_t swapchainCount; const uint64_t* pPresentIds; };
    constexpr VkStructureType kStPresentId2 = (VkStructureType)1000479001;
    for (const auto* n = (const VkBaseInStructure*)pPI->pNext; n; n = n->pNext) {
      if (n->sType == VK_STRUCTURE_TYPE_PRESENT_ID_KHR) {
        const auto* pid = (const VkPresentIdKHR*)n;
        if (pid->swapchainCount >= 1 && pid->pPresentIds) { job.hasPid = true; job.pidVal = pid->pPresentIds[0]; }
      } else if (n->sType == kStPresentId2) {
        const auto* pid2 = (const VelaPresentId2Khr*)n;
        if (pid2->swapchainCount >= 1 && pid2->pPresentIds) { job.hasPid2 = true; job.pid2Val = pid2->pPresentIds[0]; }
      } else if (n->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT) {
        const auto* pf = (const VkSwapchainPresentFenceInfoEXT*)n;
        if (pf->swapchainCount >= 1 && pf->pFences && pf->pFences[0] != VK_NULL_HANDLE) {
          job.hasPresentFence = true; job.presentFence = pf->pFences[0];
        }
      }
    }
    if (pPI->pResults) pPI->pResults[0] = (prevErr == VK_SUBOPTIMAL_KHR) ? VK_SUBOPTIMAL_KHR : VK_SUCCESS;

    s->sumCpu += (now_ms() - c0);
    s->realFrames++;
    s->curSlot = (cur + 1) % 4;
    s->parity = (p + 1) % s->packRingDepth;

    {
      std::lock_guard<std::mutex> lk(s->presMu);
      int tailIdx = (s->presHead + s->presCnt) % FgSwapState::kPresQCap;
      s->presQ[tailIdx] = job;
      s->presCnt++;
      s->presSlotBusy[p] = true;
    }
    s->presCv.notify_one();

    applyBaseCapOrJit(s, presWaitMs);
    return (prevErr == VK_SUBOPTIMAL_KHR) ? VK_SUBOPTIMAL_KHR : VK_SUCCESS;
  }

  /* 1. Ensure parity slot from 2 frames ago finished on GPU (~0.00 ms) */
  if (s->warpInFlight[p]) {
    d->waitFences(d->dev, 1, &s->fenceWarp[p], VK_TRUE, 1000000000ULL);
    s->warpInFlight[p] = false;
    if (s->profEnabled && s->warpTsValid[p] && s->qpool && d->getQueryPoolResults) {
      uint64_t ts[4]{};
      if (d->getQueryPoolResults(d->dev, s->qpool, (uint32_t)(18 + p * 4), 4, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
        double k = (double)d->tsPeriodNs * 1e-6;
        if (ts[3] >= ts[0]) {
          s->tWarpSh     += (ts[1] - ts[0]) * k;
          s->tWarpGenCp  += (ts[2] - ts[1]) * k;
          s->tWarpHistCp += (ts[3] - ts[2]) * k;
          s->tWarpTot    += (ts[3] - ts[0]) * k;
          s->tWarpCnt++;
        }
      }
      s->warpTsValid[p] = false;
    }
  }

  /* 2. Wait for previous background AMD FSR 4 ML FG (fused, s1 -> bridge -> s3, or Stage-3-only GameMV!) */
  bool haveReadyFlow = false;
  bool readyCut = false;
  bool readyHasGameMv = false;
  bool readySkipS1 = false;
  bool readyUsedFused = false;
  int readyPair = -1;
  double wMs = 0.0;
  if (s->pendingPair >= 0) {
    wMs = waitNpuAsync(s);
    if (s->wLastRc == 0) {
      haveReadyFlow = true;
      readyCut = s->wLastCut;
      readyHasGameMv = s->wLastHasGameMv;
      readySkipS1 = s->wLastSkipS1;
      readyUsedFused = s->wLastUsedFused;
      readyPair = s->pendingPair;
      if (readyCut) s->sceneCuts++;
      if (readyHasGameMv) s->gameMvFrames++;
    }
    s->pendingPair = -1;
    if (s->profEnabled && s->packTsValid[p] && s->qpool && d->getQueryPoolResults) {
      uint64_t ts[6]{};
      if (d->getQueryPoolResults(d->dev, s->qpool, (uint32_t)(p * 6), 6, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
        double k = (double)d->tsPeriodNs * 1e-6;
        if (ts[5] >= ts[0]) {
          s->tPackCopy += (ts[1] - ts[0]) * k;
          s->tPackQrgb += (ts[2] - ts[1]) * k;
          s->tPackDec  += (ts[3] - ts[2]) * k;
          s->tPackFgmv += (ts[4] - ts[3]) * k;
          s->tPackS1   += (ts[5] - ts[4]) * k;
          s->tPackTot  += (ts[5] - ts[0]) * k;
          s->tPackCnt++;
        }
      }
      s->packTsValid[p] = false;
    }
  }

  /* 3. Acquire extra swapchain image(s) for generated mid-frame(s): 1 for 2x, 2 for 3x MFG */
  uint32_t genIdx = UINT32_MAX;
  uint32_t genIdx2 = UINT32_MAX;
  bool do3x = false;
  double acqMs = 0.0;
  if (s->lowFpsBypass) haveReadyFlow = false;
  if (haveReadyFlow) {
    double a0 = now_ms();
    VkResult ar = d->acquireNextImage(d->dev, s->sc, 5000000ULL, s->semAcq[p], VK_NULL_HANDLE, &genIdx);
    acqMs = now_ms() - a0;
    if (ar != VK_SUCCESS && ar != VK_SUBOPTIMAL_KHR) {
      haveReadyFlow = false;
    } else if (s->fgMult >= 3 && s->realImgs.size() >= 7) {
      VkResult ar2 = d->acquireNextImage(d->dev, s->sc, 2000000ULL, s->semAcq2[p], VK_NULL_HANDLE, &genIdx2);
      if (ar2 == VK_SUCCESS || ar2 == VK_SUBOPTIMAL_KHR) {
        do3x = true;
      }
    }
  }

  bool kickNext = (s->realFrames >= 1) && !s->lowFpsBypass;
  int nextPair = prev1;

  /* Snapshot VELAFGM1 GameMV + Depth metadata if a fresh FSR4/DittoSR dispatch arrived before this Present */
  bool nextHasGameMv = false;
  bool nextSkipS1 = false;
  bool nextForceCut = false;
  VkImageView gmMvView = VK_NULL_HANDLE, gmDepCView = VK_NULL_HANDLE, gmDepPView = VK_NULL_HANDLE;
  uint32_t gmRW = 0, gmRH = 0, gmMvW = 0, gmMvH = 0, gmFlags = 0;
  float gmScaleX = 0.0f, gmScaleY = 0.0f;
  uint64_t gmCapDelta = 0;
  {
    std::lock_guard<std::mutex> mlk(d->fgMeta.mu);
    d->fgMeta.completedFrames++;
    gcRetiredMetaRings(d, false);
    if (kickNext && s->gameMvEnabled) {
      auto& fm = d->fgMeta;
      if (fm.ringReady && fm.latestIdx >= 0 && fm.totalCaptured != fm.consumedCaptured) {
        bool delayed1F = (fm.slotMeta[fm.latestIdx].flags & VELA_FG_F_DELAYED_1FRAME) != 0;
        int curMetaIdx = delayed1F ? fm.prevIdx : fm.latestIdx;
        int prevMetaIdx = delayed1F ? fm.prev2Idx : fm.prevIdx;
        if (curMetaIdx >= 0 && prevMetaIdx >= 0 && fm.slotMeta[curMetaIdx].valid &&
            fm.slotMeta[curMetaIdx].rw >= 320 && fm.slotMeta[curMetaIdx].rh >= 180) {
          const auto& sm = fm.slotMeta[curMetaIdx];
          gmCapDelta = fm.totalCaptured - fm.consumedCaptured;
          nextHasGameMv = true;
          nextSkipS1 = s->skipS1OnGameMv;
          nextForceCut = fm.resetSeen || ((sm.flags & VELA_FG_F_RESET) != 0);
          fm.resetSeen = false;
          fm.consumedSeq = sm.seq;
          fm.consumedCaptured = fm.totalCaptured;
          gmMvView   = fm.mvView[curMetaIdx];
          gmDepCView = fm.depView[curMetaIdx];
          gmDepPView = fm.depView[prevMetaIdx];
          gmRW = sm.rw; gmRH = sm.rh;
          gmMvW = (sm.mvW > 0) ? sm.mvW : sm.rw;
          gmMvH = (sm.mvH > 0) ? sm.mvH : sm.rh;
          gmFlags = sm.flags;
          gmScaleX = sm.mvScaleX; gmScaleY = sm.mvScaleY;
        } else {
          fm.consumedCaptured = fm.totalCaptured;
        }
      } else if (fm.resetSeen) {
        nextForceCut = true;
        fm.resetSeen = false;
      }
    }
  }
  if (nextHasGameMv && s->deadGameMvCooldown > 0) {
    s->deadGameMvCooldown--;
    nextHasGameMv = false;
    nextSkipS1 = false;
  }
  if (nextHasGameMv) {
    if (!ensureGameMvAllocated(d, s, false)) { nextHasGameMv = false; nextSkipS1 = false; }
  }
  if (nextHasGameMv && nextSkipS1 && !ensureS3Connected(d, s)) nextHasGameMv = false;
  bool doGpuBridgeGm = nextHasGameMv && nextSkipS1 && s->gpuBridgeGm && s->pBridgeGm;
  bool fuseGmBridge = doGpuBridgeGm && s->useMv64 && (s->mvW == s->s3W) && (s->mvH == s->s3H) && (s->s3HPad == s->s3H) && (s->s3.buf != VK_NULL_HANDLE);
  bool doFused = kickNext && !(nextHasGameMv && nextSkipS1) && s->hasFusedNpu &&
                 (s->fusedIsRife ? (s->pPackRife != VK_NULL_HANDLE) : (s->pPackFused != VK_NULL_HANDLE));
  bool needPackS1 = kickNext && !(nextHasGameMv && nextSkipS1) && !doFused && (s->s1.buf != VK_NULL_HANDLE);
  bool needQrgbCur = (!doGpuBridgeGm && !doFused) && (!s->gpuBridge || (nextHasGameMv && !doGpuBridgeGm));
  bool needQrgbPrev = needQrgbCur && kickNext && !s->qRgbValid[nextPair];
  bool needLumaCur = doFused || needPackS1 || (!kickNext && !(nextHasGameMv && nextSkipS1));
  bool needLumaPrev = (doFused || needPackS1) && !s->lumaPyrValid[nextPair];
  int inSlot = p ^ 1;

  if (nextHasGameMv) {
    VkDescriptorImageInfo diM{s->sampNear, gmMvView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo diDC{s->sampNear, gmDepCView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo diDP{s->sampNear, gmDepPView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    uint32_t bSamp = s->useMv64 ? 10u : 12u;
    VkWriteDescriptorSet wDyn[3] = {
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMv[nextPair][inSlot], bSamp + 0u, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diM, nullptr, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMv[nextPair][inSlot], bSamp + 1u, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diDC, nullptr, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsFgMv[nextPair][inSlot], bSamp + 2u, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diDP, nullptr, nullptr},
    };
    d->updateDs(d->dev, 3, wDyn, 0, nullptr);
  }

  /* 4. Submit A (cbPack[inSlot]): copy realImg->hist[cur], [qRgb], decode prev s1/s3, splat GameMV + in-pack bridge_gamemv / pack next s1 */
  if (s->packInFlight[inSlot]) {
    d->waitFences(d->dev, 1, &s->fencePack[inSlot], VK_TRUE, 1000000000ULL);
    s->packInFlight[inSlot] = false;
  }
  VkCommandBuffer cbP2 = s->cbPack[inSlot];
  VkDeviceSize cutOff2 = (VkDeviceSize)inSlot * 256ULL;
  uint32_t qBase2 = (uint32_t)(inSlot * 6);
  d->resetFences(d->dev, 1, &s->fencePack[inSlot]);
  d->resetCb(cbP2, 0);
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
  d->beginCb(cbP2, &bi);
  bool doProfPack = s->profEnabled && s->qpool && d->cmdResetQueryPool && d->cmdWriteTimestamp;
  if (doProfPack) {
    d->cmdResetQueryPool(cbP2, s->qpool, qBase2, 6);
    d->cmdWriteTimestamp(cbP2, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, s->qpool, qBase2 + 0);
  }

  if (!s->dummyValInit || !s->hudMaskInit || !s->flowInit || !s->splatOccInit || !s->lumaPyrInit ||
      (s->hasFusedNpu && s->fusedIsRife && !s->histSmallInit)) {
    VkImageMemoryBarrier initBars[15]{};
    uint32_t initCnt = 0;
    if (!s->dummyValInit) {
      initBars[initCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT,
                             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->dummyValImg, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      s->dummyValInit = true;
    }
    if (!s->hudMaskInit) {
      for (int m = 0; m < 2; m++) {
        initBars[initCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->hudMaskImg[m], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      }
      s->hudMaskInit = true;
      s->hudMaskValid = false;
    }
    if (!s->flowInit) {
      for (int m = 0; m < 2; m++) {
        initBars[initCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->flowImg[m], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      }
      s->flowInit = true;
      s->flowValid = false;
    }
    if (!s->splatOccInit) {
      for (int m = 0; m < 2; m++) {
        initBars[initCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->splatOccImg[m], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      }
      s->splatOccInit = true;
    }
    if (!s->lumaPyrInit) {
      for (int m = 0; m < 4; m++) {
        initBars[initCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->lumaPyrImg[m], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        s->lumaPyrValid[m] = false;
      }
      s->lumaPyrInit = true;
    }
    if (s->hasFusedNpu && s->fusedIsRife && !s->histSmallInit) {
      for (int m = 0; m < 4; m++) {
        if (s->histSmallImg[m]) {
          initBars[initCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT,
                                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->histSmallImg[m], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        }
        s->histSmallValid[m] = false;
      }
      s->histSmallInit = true;
    }
    d->cmdBarrier(cbP2, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                  0, 0, nullptr, 0, nullptr, initCnt, initBars);
  }

  {
    VkImageMemoryBarrier cpPre[2] = {
      {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
       VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, realImg, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
      {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
       s->histInit[cur] ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->histImg[cur], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
    };
    d->cmdBarrier(cbP2,
                  VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                  VK_PIPELINE_STAGE_TRANSFER_BIT,
                  0, 0, nullptr, 0, nullptr, 2, cpPre);
  }
  copyOrBlit(d, s, cbP2, realImg, s->histImg[cur], s->canCopy);
  s->histInit[cur] = true;
  s->histSmallValid[cur] = false;
  imgBar(d, cbP2, s->histImg[cur], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  if (doProfPack) d->cmdWriteTimestamp(cbP2, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->qpool, qBase2 + 1);

  /* Downsample hist[cur] -> 480x270 R8 luma pyramid (+ optional qRgbBuf[cur] when CPU bridge is needed) */
  int hdrModePack2F = s->isHdrFloat ? 1 : (s->isPq ? 2 : 0);
  if (needQrgbCur || needLumaCur) {
    bool doPrev = needQrgbPrev || needLumaPrev;
    VkImageMemoryBarrier lPre[2]{};
    uint32_t lPreCnt = 0;
    lPre[lPreCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->lumaPyrImg[cur], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (doPrev && nextPair != cur) {
      lPre[lPreCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->lumaPyrImg[nextPair], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    }
    d->cmdBarrier(cbP2, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                  0, 0, nullptr, 0, nullptr, lPreCnt, lPre);

    struct { int isHdrFloat, writeQrgb; } pcQ{hdrModePack2F, needQrgbCur ? 1 : 0};
    d->cmdBindPipe(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, s->pPackQrgb);
    d->cmdBindDs(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, s->plPackQrgb, 0, 1, &s->dsPackQrgb[cur], 0, nullptr);
    d->cmdPushConst(cbP2, s->plPackQrgb, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcQ), &pcQ);
    d->cmdDispatch(cbP2, (480 + 15) / 16, (270 + 7) / 8, 1);
    s->lumaPyrValid[cur] = true;
    s->qRgbValid[cur] = needQrgbCur;
    if (doPrev && nextPair != cur) {
      pcQ.writeQrgb = needQrgbPrev ? 1 : 0;
      d->cmdBindDs(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, s->plPackQrgb, 0, 1, &s->dsPackQrgb[nextPair], 0, nullptr);
      d->cmdPushConst(cbP2, s->plPackQrgb, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcQ), &pcQ);
      d->cmdDispatch(cbP2, (480 + 15) / 16, (270 + 7) / 8, 1);
      s->lumaPyrValid[nextPair] = true;
      if (needQrgbPrev) s->qRgbValid[nextPair] = true;
    }

    VkImageMemoryBarrier lPost[2]{};
    uint32_t lPostCnt = 0;
    lPost[lPostCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                         VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->lumaPyrImg[cur], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (doPrev && nextPair != cur) {
      lPost[lPostCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->lumaPyrImg[nextPair], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    }
    d->cmdBarrier(cbP2, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                  0, 0, nullptr, 0, nullptr, lPostCnt, lPost);
  } else {
    s->qRgbValid[cur] = false;
    s->lumaPyrValid[cur] = false;
  }
  if (doProfPack) d->cmdWriteTimestamp(cbP2, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->qpool, qBase2 + 2);

  if (haveReadyFlow) {
    bool doSplat = (!readySkipS1 && !readyCut && readyUsedFused && s->useSplatFlow && s->pSplatFlow != VK_NULL_HANDLE);
    bool skipCutSplat = (!readySkipS1 && readyCut && readyUsedFused && s->useSplatFlow);
    if (!skipCutSplat) {
      /* Batched L2 invalidate + concurrent decode_s1 & decode_s3 (zero barrier between independent decodes!) */
      VkImage wtDst = (readyUsedFused && s->weightsFusedImg[p]) ? s->weightsFusedImg[p] : s->weightsImg[p];
      int decW = readyUsedFused ? (int)s->fusedWtW : (int)s->s3W;
      int decH = readyUsedFused ? (int)s->fusedWtH : (int)s->s3H;
      bool useFusedDecSplat = doSplat && (s->pDecS1Splat != VK_NULL_HANDLE) && (d->cmdFillBuffer != nullptr);
      if (useFusedDecSplat) {
        VkBufferMemoryBarrier preFill{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                      VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->splatWorkBuf, 0, 12ULL * 240 * 135 * 4};
        d->cmdBarrier(cbP2, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                      0, 0, nullptr, 1, &preFill, 0, nullptr);
        d->cmdFillBuffer(cbP2, s->splatWorkBuf, 0, 12ULL * 240 * 135 * 4, 0);
      }
      VkBufferMemoryBarrier npuInval[3]{};
      uint32_t invCnt = 0;
      if (readyUsedFused) {
        npuInval[invCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                              VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->fused.buf, s->fused.outOff[p][s->fusedFlowIdx], s->fused.bytes[s->fusedFlowIdx]};
        npuInval[invCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                              VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->fused.buf, s->fused.outOff[p][s->fusedWtIdx], s->fused.bytes[s->fusedWtIdx]};
      } else {
        if (!readySkipS1) {
          npuInval[invCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->s1.buf, s->s1.outOff[p][1], s->s1.bytes[1]};
        }
        npuInval[invCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                              VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->s3.buf, s->s3.outOff[p][1], s->s3.bytes[1]};
      }
      if (useFusedDecSplat) {
        npuInval[invCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
                              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                              VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->splatWorkBuf, 0, 12ULL * 240 * 135 * 4};
      }
      VkImageMemoryBarrier decPre[2]{};
      uint32_t decPreCnt = 0;
      if (!readySkipS1) {
        VkImage flDst = doSplat ? s->flowRawImg : s->flowImg[p];
        decPre[decPreCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, flDst, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      }
      decPre[decPreCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_WRITE_BIT,
                             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, wtDst, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      d->cmdBarrier(cbP2, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT |
                          (useFusedDecSplat ? VK_PIPELINE_STAGE_TRANSFER_BIT : 0u),
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 0, nullptr, invCnt, npuInval, decPreCnt, decPre);

      if (!readySkipS1) {
        d->cmdBindPipe(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, useFusedDecSplat ? s->pDecS1Splat : s->pDecS1);
        VkDescriptorSet d1s = readyUsedFused ? s->dsDecS1Fused[readyPair][p] : s->dsDecS1[readyPair][p];
        d->cmdBindDs(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, s->plDecS1, 0, 1, &d1s, 0, nullptr);
        int decS1W = readyUsedFused ? (int)s->fusedS1W : 240;
        int decS1H = readyUsedFused ? (int)s->fusedS1H : 135;
        struct { int outW, outH, isHdrFloat, s1W, s1H, usePrevFlow; float t; } pcDec1{
          (int)s->W, (int)s->H, s->isHdrFloat, decS1W, decS1H, (s->flowValid && !readyCut) ? 1 : 0, 0.5f
        };
        d->cmdPushConst(cbP2, s->plDecS1, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcDec1), &pcDec1);
        d->cmdDispatch(cbP2, (480 + 15) / 16, (270 + 15) / 16, 1);
      }

      if (readyUsedFused && s->fusedIsRife) {
        d->cmdBindPipe(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, s->pDecRife);
        d->cmdBindDs(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, s->plDecRife, 0, 1, &s->dsDecS3Fused[p], 0, nullptr);
        struct { int s3W, s3H, isU8; float maskK; } pcDec{decW, decH, 1, s->fusedIsRife415 ? 1.733f : 1.0f};
        d->cmdPushConst(cbP2, s->plDecRife, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcDec), &pcDec);
        d->cmdDispatch(cbP2, (((uint32_t)decW >> 2) + 15u) / 16u, ((uint32_t)decH + 7u) / 8u, 1);
      } else {
        d->cmdBindPipe(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, s->pDecS3);
        VkDescriptorSet d3s = readyUsedFused ? s->dsDecS3Fused[p] : s->dsDecS3[p];
        d->cmdBindDs(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, s->plDecS3, 0, 1, &d3s, 0, nullptr);
        int decIsU8 = (readyUsedFused && s->fusedIsU8) ? 1 : 0;
        struct { int s3W, s3H, isU8; } pcDec{decW, decH, decIsU8};
        d->cmdPushConst(cbP2, s->plDecS3, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcDec), &pcDec);
        uint32_t decCols = decIsU8 ? ((uint32_t)decW >> 2) : ((uint32_t)decW >> 1);
        d->cmdDispatch(cbP2, (decCols + 15u) / 16u, ((uint32_t)decH + 7u) / 8u, 1);
      }

      if (doSplat) {
        struct { int mode, flags, outW, outH; float t; } pcSp{0, (readyUsedFused && s->fusedIsRife) ? 1 : 0, (int)s->W, (int)s->H, 0.5f};
        VkMemoryBarrier spBar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                              VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        uint32_t spGx2 = (240u + 15u) / 16u, spGy2 = (135u + 15u) / 16u;
        uint32_t spGx4 = (480u + 15u) / 16u, spGy4 = (270u + 15u) / 16u;
        VkImageMemoryBarrier spPre[3] = {
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->flowRawImg, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_WRITE_BIT,
           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->flowImg[p], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_WRITE_BIT,
           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->splatOccImg[p], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        };
        if (useFusedDecSplat) {
          VkBufferMemoryBarrier workBar{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                                        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->splatWorkBuf, 0, VK_WHOLE_SIZE};
          d->cmdBarrier(cbP2, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &workBar, 3, spPre);
          d->cmdBindPipe(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, s->pSplatFlow);
          d->cmdBindDs(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, s->plSplatFlow, 0, 1, &s->dsSplatFlow[readyPair][p], 0, nullptr);
        } else {
          bool usedFill = false;
          if (d->cmdFillBuffer) {
            d->cmdFillBuffer(cbP2, s->splatWorkBuf, 0, 12ULL * 240 * 135 * 4, 0);
            usedFill = true;
          }
          VkBufferMemoryBarrier fillBar{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->splatWorkBuf, 0, 12ULL * 240 * 135 * 4};
          d->cmdBarrier(cbP2, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, usedFill ? 1u : 0u, usedFill ? &fillBar : nullptr, 3, spPre);

          d->cmdBindPipe(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, s->pSplatFlow);
          d->cmdBindDs(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, s->plSplatFlow, 0, 1, &s->dsSplatFlow[readyPair][p], 0, nullptr);
          if (!usedFill) {
            pcSp.mode = 0;
            d->cmdPushConst(cbP2, s->plSplatFlow, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcSp), &pcSp);
            d->cmdDispatch(cbP2, spGx2, spGy2, 1);
            d->cmdBarrier(cbP2, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &spBar, 0, nullptr, 0, nullptr);
          }
          pcSp.mode = 1;
          d->cmdPushConst(cbP2, s->plSplatFlow, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcSp), &pcSp);
          d->cmdDispatch(cbP2, spGx2, spGy2, 1);
          d->cmdBarrier(cbP2, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &spBar, 0, nullptr, 0, nullptr);
        }
        pcSp.mode = 2;
        d->cmdPushConst(cbP2, s->plSplatFlow, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcSp), &pcSp);
        d->cmdDispatch(cbP2, spGx2, spGy2, 1);
        d->cmdBarrier(cbP2, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &spBar, 0, nullptr, 0, nullptr);
        pcSp.mode = 3;
        d->cmdPushConst(cbP2, s->plSplatFlow, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcSp), &pcSp);
        d->cmdDispatch(cbP2, spGx4, spGy4, 1);
      }

      VkImageMemoryBarrier decPost[3]{};
      uint32_t decPostCnt = 0;
      if (!readySkipS1) {
        decPost[decPostCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                 VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->flowImg[p], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      }
      if (doSplat) {
        decPost[decPostCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                 VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->splatOccImg[p], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      }
      decPost[decPostCnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, wtDst, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      d->cmdBarrier(cbP2, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 0, nullptr, 0, nullptr, decPostCnt, decPost);
    }
    s->flowValid = (!readySkipS1 && !readyCut);
  }
  if (doProfPack) d->cmdWriteTimestamp(cbP2, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->qpool, qBase2 + 3);

  if (nextHasGameMv) {
    /* Depth-dilated GameMV 320x180 splatting with 3-pass jump-flood hole-fill (step=4->2->1) */
    if (doGpuBridgeGm && !fuseGmBridge) {
      if (d->cmdFillBuffer) d->cmdFillBuffer(cbP2, s->cutBuf, cutOff2, 16, 0);
      else if (s->cutPtr) { volatile uint32_t* cp = s->cutPtr + inSlot * 64; for (int k = 0; k < 4; k++) cp[k] = 0; }
    }
    VkImageMemoryBarrier gmPre[2] = {
      {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_WRITE_BIT,
       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->gameMvImg[nextPair], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
      {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_WRITE_BIT,
       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->gameValImg[nextPair], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
    };
    d->cmdBarrier(cbP2, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                  0, 0, nullptr, 0, nullptr, 2, gmPre);
    if (!s->useMv64) d->cmdBindPipe(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, s->pFgMv);
    d->cmdBindDs(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, s->plFgMv, 0, 1, &s->dsFgMv[nextPair][inSlot], 0, nullptr);

    struct FgMvPc {
      int szX, szY, rszX, rszY;
      int mode, which, rev, hasDepth;
      float scalex, scaley;
      int flip, pad; // bit0: write splCpu, bit1: fused S3 bridge (+ zero uCut), bit2: isHdrFloat, bit4: isPq
      int mvszX, mvszY;
    } pcMv{};
    pcMv.szX = (int)s->mvW; pcMv.szY = (int)s->mvH;
    pcMv.rszX = (int)gmRW; pcMv.rszY = (int)gmRH;
    pcMv.mvszX = (int)gmMvW; pcMv.mvszY = (int)gmMvH;
    pcMv.rev = (gmFlags & VELA_FG_F_DEPTH_INVERTED) ? 1 : 0;
    pcMv.hasDepth = 1;
    float mvDivX = (gmFlags & VELA_FG_F_DISPLAY_RES_MV) ? (float)gmMvW : (float)gmRW;
    float mvDivY = (gmFlags & VELA_FG_F_DISPLAY_RES_MV) ? (float)gmMvH : (float)gmRH;
    pcMv.scalex = (gmFlags & VELA_FG_F_MV_NORM_UV) ? gmScaleX : (gmScaleX / mvDivX);
    pcMv.scaley = (gmFlags & VELA_FG_F_MV_NORM_UV) ? gmScaleY : (gmScaleY / mvDivY);
    pcMv.flip = (gmFlags & VELA_FG_F_FLIP_Y) ? 1 : 0;
    pcMv.pad = fuseGmBridge ? (2 | (s->isHdrFloat ? 4 : 0) | (s->isPq ? 16 : 0)) : (doGpuBridgeGm ? 0 : 1);

    VkMemoryBarrier compBar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    uint32_t mvGx = (s->mvW + 15u) / 16u, mvGy = s->useMv64 ? ((s->mvH + 7u) / 8u) : ((s->mvH + 15u) / 16u);
    auto mv64PipeFor2 = [&](int mode) -> VkPipeline {
      switch (mode) {
        case 9: return s->pFgMv64Mode[0];
        case 3: return s->pFgMv64Mode[1];
        case 10: return s->pFgMv64Mode[2];
        case 6: return s->pFgMv64Mode[3];
        case 11: return s->pFgMv64Mode[4];
        case 13: return s->pFgMv64Mode[5];
        case 14: return s->pFgMv64Jfa;
        default: return s->pFgMv64Mode[5];
      }
    };
    auto runMvPass = [&](int mode, int which) {
      if (s->useMv64) d->cmdBindPipe(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, mv64PipeFor2(mode));
      pcMv.mode = mode; pcMv.which = which;
      d->cmdPushConst(cbP2, s->plFgMv, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcMv), &pcMv);
      d->cmdDispatch(cbP2, mvGx, mvGy, 1);
      if (mode != 13) {
        d->cmdBarrier(cbP2, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      0, 1, &compBar, 0, nullptr, 0, nullptr);
      }
    };
    if (s->useMv64) {
      int reuseDdP = (s->ddPValid && !nextForceCut && gmCapDelta == 1ULL &&
                      gmRW == s->lastGmRW && gmRH == s->lastGmRH &&
                      gmMvW == s->lastGmMvW && gmMvH == s->lastGmMvH &&
                      pcMv.rev == s->lastGmRev && pcMv.flip == s->lastGmFlip) ? 1 : 0;
      runMvPass(9, reuseDdP);
      s->ddPValid = true;
      s->lastGmRW = gmRW;
      s->lastGmRH = gmRH;
      s->lastGmMvW = gmMvW;
      s->lastGmMvH = gmMvH;
      s->lastGmRev = pcMv.rev;
      s->lastGmFlip = pcMv.flip;
      runMvPass(3, 0);
      runMvPass(10, 0);
      int finalWhich2 = 0;
      if (s->pFgMv64Jfa != VK_NULL_HANDLE) {
        runMvPass(6, (8 << 1) | 0);
        runMvPass(14, 1);
        finalWhich2 = 0;
      } else {
        runMvPass(6, (4 << 1) | 0);
        runMvPass(6, (2 << 1) | 1);
        runMvPass(6, (1 << 1) | 0);
        finalWhich2 = 1;
      }
      runMvPass(11, finalWhich2);
      runMvPass(13, finalWhich2);
    } else {
      runMvPass(9, 0);
      runMvPass(3, 0);
      runMvPass(4, 0);
      runMvPass(10, 0);
      runMvPass(6, (8 << 1) | 0);
      runMvPass(6, (4 << 1) | 1);
      runMvPass(6, (2 << 1) | 0);
      runMvPass(6, (1 << 1) | 1);
      runMvPass(11, 0);
      runMvPass(12, 0);
      runMvPass(13, 0);
    }

    VkImageMemoryBarrier gmPost[2] = {
      {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
       VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->gameMvImg[nextPair], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
      {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
       VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->gameValImg[nextPair], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
    };
    d->cmdBarrier(cbP2, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                  0, 0, nullptr, 0, nullptr, 2, gmPost);
  } else {
    s->ddPValid = false;
  }
  if (doProfPack) d->cmdWriteTimestamp(cbP2, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->qpool, qBase2 + 4);

  if (doGpuBridgeGm && !fuseGmBridge) {
    /* In-cbPack GPU GameMV -> Stage 3 bridge (~0.14ms GPU @ 320x180, 0.00ms CPU, zero queueMu!) */
    VkBufferMemoryBarrier cutPre{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                                 VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT,
                                 VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->cutBuf, cutOff2, 16};
    d->cmdBarrier(cbP2, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &cutPre, 0, nullptr);
    d->cmdBindPipe(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, s->pBridgeGm);
    d->cmdBindDs(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, s->plBridgeGm, 0, 1, &s->dsBridgeGm[nextPair][inSlot], 0, nullptr);
    struct { int isHdrFloat, s3W, s3H, s3HPad; } pcBrGm{s->isHdrFloat, (int)s->s3W, (int)s->s3H, (int)s->s3HPad};
    d->cmdPushConst(cbP2, s->plBridgeGm, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcBrGm), &pcBrGm);
    d->cmdDispatch(cbP2, (s->s3W + 15u) / 16u, (s->s3HPad + 7u) / 8u, 1);
  } else if (doFused) {
    if (s->fusedIsRife) {
      if (d->cmdFillBuffer) d->cmdFillBuffer(cbP2, s->cutBuf, cutOff2, 16, 0);
      else if (s->cutPtr) { volatile uint32_t* cp = s->cutPtr + inSlot * 64; for (int k = 0; k < 4; k++) cp[k] = 0; }
      VkBufferMemoryBarrier cutPre{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                                   VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT,
                                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                   VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->cutBuf, cutOff2, 16};
      bool writeSmall = (s->histSmallImg[cur] != VK_NULL_HANDLE);
      VkImageMemoryBarrier smPre{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                 VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->histSmallImg[cur],
                                 {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      d->cmdBarrier(cbP2, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &cutPre, writeSmall ? 1u : 0u, writeSmall ? &smPre : nullptr);
      bool useSmallPrev = writeSmall && s->histSmallValid[nextPair] && (s->pPackRifeSmall != VK_NULL_HANDLE);
      d->cmdBindPipe(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, useSmallPrev ? s->pPackRifeSmall : s->pPackRife);
      d->cmdBindDs(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, s->plPackRife, 0, 1, &s->dsPackFused[nextPair][inSlot], 0, nullptr);
      struct { int isHdrFloat, inW, inH; float t; int flags; } pcPr{hdrModePack2F, (int)s->fusedInW, (int)s->fusedInH, 0.5f, writeSmall ? 1 : 0};
      d->cmdPushConst(cbP2, s->plPackRife, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcPr), &pcPr);
      d->cmdDispatch(cbP2, ((s->fusedInW >> 2) + 15u) / 16u, (s->fusedInH + 7u) / 8u, 1);
      if (writeSmall) {
        imgBar(d, cbP2, s->histSmallImg[cur], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        s->histSmallValid[cur] = true;
      }
    } else {
      d->cmdBindPipe(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, s->pPackFused);
      d->cmdBindDs(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, s->plPackS1, 0, 1, &s->dsPackFused[nextPair][inSlot], 0, nullptr);
      struct { int isHdrFloat, inW, inH, isU8; } pcPf{hdrModePack2F, (int)s->fusedInW, (int)s->fusedInH, s->fusedIsU8 ? 1 : 0};
      d->cmdPushConst(cbP2, s->plPackS1, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcPf), &pcPf);
      uint32_t pfW = s->fusedIsU8 ? (s->fusedInW >> 1) : s->fusedInW;
      d->cmdDispatch(cbP2, (pfW + 15u) / 16u, (s->fusedInH + 7u) / 8u, 1);
    }
  } else if (needPackS1) {
    d->cmdBindPipe(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, s->pPackS1);
    d->cmdBindDs(cbP2, VK_PIPELINE_BIND_POINT_COMPUTE, s->plPackS1, 0, 1, &s->dsPackS1[nextPair][inSlot], 0, nullptr);
    d->cmdPushConst(cbP2, s->plPackS1, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &hdrModePack2F);
    d->cmdDispatch(cbP2, (60 + 15) / 16, (144 + 7) / 8, 1);
  }
  if (doProfPack) {
    d->cmdWriteTimestamp(cbP2, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->qpool, qBase2 + 5);
    s->packTsValid[inSlot] = true;
  }

  VkBufferMemoryBarrier bbs[5];
  uint32_t bbCnt = 0;
  if (needQrgbCur) {
    bbs[bbCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->qRgbBuf[cur], 0, 480ULL * 270 * 4};
    if (needQrgbPrev) {
      bbs[bbCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                      VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->qRgbBuf[nextPair], 0, 480ULL * 270 * 4};
    }
  }
  if (nextHasGameMv && !doGpuBridgeGm && s->splCpuBuf) {
    bbs[bbCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->splCpuBuf, 0, VK_WHOLE_SIZE};
  }
  if (doGpuBridgeGm) {
    bbs[bbCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->s3.buf, s->s3.inOff[inSlot], s->s3.bytes[0]};
    bbs[bbCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->cutBuf, cutOff2, 16};
  } else if (doFused) {
    bbs[bbCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->fused.buf, s->fused.inOff[inSlot], s->fused.bytes[0]};
    if (s->fusedIsRife) {
      bbs[bbCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                      VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->cutBuf, cutOff2, 16};
    }
  } else if (needPackS1) {
    bbs[bbCnt++] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->s1.buf, s->s1.inOff[inSlot], s->s1.bytes[0]};
  }
  if (bbCnt > 0) {
    d->cmdBarrier(cbP2, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, bbCnt, bbs, 0, nullptr);
  }

  if (s->useHeldReal || !haveReadyFlow) {
    imgBar(d, cbP2, realImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
           VK_ACCESS_TRANSFER_READ_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
  }
  d->endCb(cbP2);

  VkPipelineStageFlags wStgBuf[8];
  std::vector<VkPipelineStageFlags> wStgHeap;
  const VkPipelineStageFlags* wStgPtr = nullptr;
  if (pPI->waitSemaphoreCount > 0) {
    if (pPI->waitSemaphoreCount <= 8) {
      for (uint32_t wi = 0; wi < pPI->waitSemaphoreCount; wi++)
        wStgBuf[wi] = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      wStgPtr = wStgBuf;
    } else {
      wStgHeap.assign(pPI->waitSemaphoreCount, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
      wStgPtr = wStgHeap.data();
    }
  }
  VkSemaphore sigA = haveReadyFlow ? s->semPackDone[p] : s->semReal[p];
  VkSubmitInfo siA{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, pPI->waitSemaphoreCount, pPI->pWaitSemaphores,
                   wStgPtr, 1, &cbP2, 1, &sigA};
  if (d->useQueueMu.load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> qlk(d->queueMutexFor(q));
    d->queueSubmit(q, 1, &siA, s->fencePack[inSlot]);
  } else {
    d->queueSubmit(q, 1, &siA, s->fencePack[inSlot]);
  }
  s->packSubmitMs[inSlot] = now_ms();

  /* 5. Submit B (cbWarp[p]): 100% ASYNC on Adreno GPU */
  if (haveReadyFlow) {
    d->resetFences(d->dev, 1, &s->fenceWarp[p]);
    d->resetCb(s->cbWarp[p], 0);
    d->beginCb(s->cbWarp[p], &bi);
    bool doProfWarp = s->profEnabled && s->qpool && d->cmdResetQueryPool && d->cmdWriteTimestamp;
    uint32_t qb = (uint32_t)(18 + p * 4);
    if (doProfWarp) {
      d->cmdResetQueryPool(s->cbWarp[p], s->qpool, qb, 4);
      d->cmdWriteTimestamp(s->cbWarp[p], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, s->qpool, qb + 0);
    }

    /* Fused multi-frame temporal HUD mask + full-res FP16 warp (~0.25ms saved, 100% async in cbWarp) */
    bool doUpdHud = (s->hudGuardEnabled || !s->hudMaskValid);
    bool doResetHud = !s->hudMaskValid;
    imgBar(d, s->cbWarp[p], s->hudMaskImg[p], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
           VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    bool isRife = readyUsedFused && s->fusedIsRife;
    bool isUnbiased = isRife || (readyUsedFused && s->fusedIsU8);
    auto recordWarpTarget = [&](uint32_t dstIdx, float tFrac, bool markProf, bool updHud, bool passResetHud) {
      bool doDir = s->canDirectWarp && dstIdx < s->realViews.size();
      bool isNativeT = isRife && !do3x;
      bool is3xWarp = (!isNativeT) && (fabsf(tFrac - 0.5f) > 0.01f);
      VkPipeline warpPipe = getWarpPipeline(d, s, isRife, readyHasGameMv, isUnbiased, s->hudGuardEnabled, is3xWarp);
      bool useSplatOcc = (!isRife && !readyHasGameMv && !readyCut && !readySkipS1 && readyUsedFused && s->useSplatFlow && s->pSplatFlow != VK_NULL_HANDLE);
      int effMvW2 = readyHasGameMv ? (int)s->mvW : 480;
      int effMvH2 = readyHasGameMv ? (int)s->mvH : 270;
      struct { int outW, outH, swapRB, flags; float t; int mvW, mvH; } pcW{
        (int)s->W, (int)s->H, doDir ? s->swapRB : s->swapRBGen,
        (readyCut ? 1 : 0) | (s->isHdrFloat ? 2 : 0) | (readyHasGameMv ? 4 : 0) | (s->hudGuardEnabled ? 8 : 0) |
        (updHud ? 16 : 0) | (passResetHud ? 32 : 0) |
        (isUnbiased ? 64 : 0) | (isRife ? 128 : 0) | (isNativeT ? 256 : 0) | (useSplatOcc ? 512 : 0) |
        ((s->isPq && !s->isHdrFloat) ? 1024 : 0),
        tFrac, effMvW2, effMvH2
      };
      if (doDir) {
        imgBar(d, s->cbWarp[p], s->realImgs[dstIdx], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
               0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        d->cmdBindPipe(s->cbWarp[p], VK_PIPELINE_BIND_POINT_COMPUTE, warpPipe);
        VkDescriptorSet wDs = readyHasGameMv ? s->dsWarpGmDir[readyPair][p][dstIdx] : s->dsWarpDir[readyPair][p][dstIdx];
        d->cmdBindDs(s->cbWarp[p], VK_PIPELINE_BIND_POINT_COMPUTE, s->plWarp, 0, 1, &wDs, 0, nullptr);
        d->cmdPushConst(s->cbWarp[p], s->plWarp, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pcW, &pcW);
        d->cmdDispatch(s->cbWarp[p], (s->W + 15) / 16, (s->H + 7) / 8, 1);
        if (markProf && doProfWarp) d->cmdWriteTimestamp(s->cbWarp[p], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->qpool, qb + 1);

        imgBar(d, s->cbWarp[p], s->realImgs[dstIdx], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
               VK_ACCESS_SHADER_WRITE_BIT, 0, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        if (markProf && doProfWarp) d->cmdWriteTimestamp(s->cbWarp[p], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->qpool, qb + 2);
      } else {
        imgBar(d, s->cbWarp[p], s->genImg[p], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
               0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        d->cmdBindPipe(s->cbWarp[p], VK_PIPELINE_BIND_POINT_COMPUTE, warpPipe);
        VkDescriptorSet wDs = readyHasGameMv ? s->dsWarpGm[readyPair][p] : s->dsWarp[readyPair][p];
        d->cmdBindDs(s->cbWarp[p], VK_PIPELINE_BIND_POINT_COMPUTE, s->plWarp, 0, 1, &wDs, 0, nullptr);
        d->cmdPushConst(s->cbWarp[p], s->plWarp, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pcW, &pcW);
        d->cmdDispatch(s->cbWarp[p], (s->W + 15) / 16, (s->H + 7) / 8, 1);
        if (markProf && doProfWarp) d->cmdWriteTimestamp(s->cbWarp[p], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->qpool, qb + 1);

        VkImageMemoryBarrier cpPre[2] = {
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->genImg[p], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, s->realImgs[dstIdx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        };
        d->cmdBarrier(s->cbWarp[p], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                      0, 0, nullptr, 0, nullptr, 2, cpPre);
        copyOrBlit(d, s, s->cbWarp[p], s->genImg[p], s->realImgs[dstIdx], s->canCopyGen);
        imgBar(d, s->cbWarp[p], s->realImgs[dstIdx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
               VK_ACCESS_TRANSFER_WRITE_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        if (markProf && doProfWarp) d->cmdWriteTimestamp(s->cbWarp[p], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->qpool, qb + 2);
      }
    };

    bool doDirect = s->canDirectWarp && genIdx < s->realViews.size();
    if (do3x) {
      recordWarpTarget(genIdx, 1.0f / 3.0f, true, doUpdHud, doResetHud);
      recordWarpTarget(genIdx2, 2.0f / 3.0f, false, false, false);
    } else {
      recordWarpTarget(genIdx, 0.5f, true, doUpdHud, doResetHud);
    }
    imgBar(d, s->cbWarp[p], s->hudMaskImg[p], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
           VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    if (doUpdHud) s->hudMaskValid = true;

    if (!s->useHeldReal) {
      imgBar(d, s->cbWarp[p], s->histImg[prev1], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
             VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
      imgBar(d, s->cbWarp[p], realImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
             VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
      copyOrBlit(d, s, s->cbWarp[p], s->histImg[prev1], realImg, s->canCopy);
      imgBar(d, s->cbWarp[p], s->histImg[prev1], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
      imgBar(d, s->cbWarp[p], realImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
             VK_ACCESS_TRANSFER_WRITE_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    }
    if (doProfWarp) {
      d->cmdWriteTimestamp(s->cbWarp[p], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->qpool, qb + 3);
      s->warpTsValid[p] = true;
    }
    d->endCb(s->cbWarp[p]);

    VkPipelineStageFlags dstStg = doDirect ? (VkPipelineStageFlags)VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                           : (VkPipelineStageFlags)VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSemaphore wSemsB[3] = { s->semPackDone[p], s->semAcq[p], s->semAcq2[p] };
    VkPipelineStageFlags wStgB[3] = { VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dstStg, dstStg };
    uint32_t wCntB = do3x ? 3u : 2u;
    VkSemaphore sigB[3]{};
    uint32_t sigBCnt = 0;
    sigB[sigBCnt++] = s->semGen[p];
    if (do3x) sigB[sigBCnt++] = s->semGen2[p];
    if (!s->useHeldReal) sigB[sigBCnt++] = s->semReal[p];
    VkSubmitInfo siB{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, wCntB, wSemsB, wStgB, 1, &s->cbWarp[p], sigBCnt, sigB};
    if (d->useQueueMu.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> qlk(d->queueMutexFor(q));
      d->queueSubmit(q, 1, &siB, s->fenceWarp[p]);
    } else {
      d->queueSubmit(q, 1, &siB, s->fenceWarp[p]);
    }
    s->warpInFlight[p] = true;
  } else {
    s->hudMaskValid = false;
    s->flowValid = false;
  }

  /* 6. Kick background worker (waits fencePack[inSlot] -> [fused | s1/bridge | GameMV] -> ZERO CPU stall!) */
  if (kickNext) {
    s->pendingPair = nextPair;
    kickNpuAsync(s, nextPair, inSlot, true, nextHasGameMv, nextSkipS1, doGpuBridgeGm, doFused, nextForceCut);
  } else {
    s->packInFlight[inSlot] = true;
  }

  /* 7. Present generated mid-frame(s) then real T-1 frame (zero-copy heldRealIdx + T/2 or T/3+2T/3 pacer!) */
  double cpuMs = now_ms() - c0;
  double p0 = now_ms();
  VkResult presRes = VK_SUCCESS;
  if (haveReadyFlow) {
    /* Sanitize pPI->pNext: preserve VkPresentIdKHR, VkPresentId2KHR & VkSwapchainPresentFenceInfoEXT, drop VkPresentRegionsKHR */
    struct VelaPresentId2Khr { VkStructureType sType; const void* pNext; uint32_t swapchainCount; const uint64_t* pPresentIds; };
    constexpr VkStructureType kStPresentId2 = (VkStructureType)1000479001;
    VkPresentIdKHR pidCopy{};
    VelaPresentId2Khr pid2Copy{};
    VkSwapchainPresentFenceInfoEXT pfCopy{};
    const void* safePNext = nullptr;
    if (s->useHeldReal && pPI->pNext) {
      void* tail = nullptr;
      for (const auto* n = (const VkBaseInStructure*)pPI->pNext; n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_PRESENT_ID_KHR) {
          pidCopy = *(const VkPresentIdKHR*)n;
          pidCopy.pNext = tail;
          tail = &pidCopy;
        } else if (n->sType == kStPresentId2) {
          pid2Copy = *(const VelaPresentId2Khr*)n;
          pid2Copy.pNext = tail;
          tail = &pid2Copy;
        } else if (n->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT) {
          pfCopy = *(const VkSwapchainPresentFenceInfoEXT*)n;
          pfCopy.pNext = tail;
          tail = &pfCopy;
        }
      }
      safePNext = tail;
    }
    VkPresentInfoKHR piG{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, safePNext,
                         1, &s->semGen[p], 1, &s->sc, &genIdx, s->useHeldReal ? pPI->pResults : nullptr};
    if (d->useQueueMu.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> qlk(d->queueMutexFor(q));
      VkResult gr = d->queuePresent(q, &piG);
      if (s->useHeldReal) presRes = gr;
    } else {
      VkResult gr = d->queuePresent(q, &piG);
      if (s->useHeldReal) presRes = gr;
    }
    if (do3x && !s->useHeldReal) {
      VkPresentInfoKHR piG2{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, nullptr, 1, &s->semGen2[p], 1, &s->sc, &genIdx2, nullptr};
      if (d->useQueueMu.load(std::memory_order_acquire)) { std::lock_guard<std::mutex> qlk(d->queueMutexFor(q)); d->queuePresent(q, &piG2); }
      else d->queuePresent(q, &piG2);
    }
    s->genFrames += do3x ? 2u : 1u;
    s->sumWaitNpu += wMs;
    s->sumCpu += cpuMs;
    s->sumAcq += acqMs;
    s->sumS1 += s->wLastS1Ms;
    s->sumBridge += s->wLastCpuMs;
    s->sumS3 += s->wLastS3Ms;
    s->sumBrCopy += s->wLastBrCopyMs;
    s->sumBrNeon += s->wLastBrNeonMs;
  }

  s->realFrames++;
  s->curSlot = (cur + 1) % 4;
  s->parity = p ^ 1;

  if (s->useHeldReal && haveReadyFlow) {
    uint32_t prevRealIdx = s->heldRealIdx;
    s->heldRealIdx = realIdx;
    if (do3x) {
      if (s->pacerEnabled && s->pacer.joinable() && prevRealIdx != UINT32_MAX) {
        double d1 = s->emaFrameMs * 0.32 - 0.6;
        double d2 = s->emaFrameMs * 0.65 - 0.6;
        if (d1 < 1.5) d1 = 1.5;
        if (d1 > 14.0) d1 = 14.0;
        if (d2 < d1 + 1.5) d2 = d1 + 1.5;
        if (d2 > 28.0) d2 = 28.0;
        schedulePacedPair(s, genIdx2, s->semGen2[p], d1, prevRealIdx, VK_NULL_HANDLE, d2);
      } else {
        VkPresentInfoKHR piG2{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, nullptr, 1, &s->semGen2[p], 1, &s->sc, &genIdx2, nullptr};
        if (d->useQueueMu.load(std::memory_order_acquire)) { std::lock_guard<std::mutex> qlk(d->queueMutexFor(q)); d->queuePresent(q, &piG2); }
        else d->queuePresent(q, &piG2);
        if (prevRealIdx != UINT32_MAX) {
          VkPresentInfoKHR piH{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, nullptr, 0, nullptr, 1, &s->sc, &prevRealIdx, nullptr};
          if (d->useQueueMu.load(std::memory_order_acquire)) { std::lock_guard<std::mutex> qlk(d->queueMutexFor(q)); d->queuePresent(q, &piH); }
          else d->queuePresent(q, &piH);
        }
      }
    } else if (prevRealIdx != UINT32_MAX) {
      if (s->pacerEnabled && s->pacer.joinable()) {
        double delayMs = s->emaFrameMs * 0.48 - 0.8;
        if (delayMs < 2.0) delayMs = 2.0;
        if (delayMs > 20.0) delayMs = 20.0;
        schedulePacedReal(s, prevRealIdx, delayMs);
      } else {
        VkPresentInfoKHR piH{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, nullptr, 0, nullptr, 1, &s->sc, &prevRealIdx, nullptr};
        if (d->useQueueMu.load(std::memory_order_acquire)) {
          std::lock_guard<std::mutex> qlk(d->queueMutexFor(q));
          d->queuePresent(q, &piH);
        } else {
          d->queuePresent(q, &piH);
        }
      }
    }
  } else {
    if (s->heldRealIdx != UINT32_MAX) {
      uint32_t prevRealIdx = s->heldRealIdx;
      s->heldRealIdx = UINT32_MAX;
      VkPresentInfoKHR piH{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, nullptr, 0, nullptr, 1, &s->sc, &prevRealIdx, nullptr};
      if (d->useQueueMu.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> qlk(d->queueMutexFor(q));
        d->queuePresent(q, &piH);
      } else {
        d->queuePresent(q, &piH);
      }
    }
    VkPresentInfoKHR piR = *pPI;
    piR.waitSemaphoreCount = 1;
    piR.pWaitSemaphores = &s->semReal[p];
    if (d->useQueueMu.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> qlk(d->queueMutexFor(q));
      presRes = d->queuePresent(q, &piR);
    } else {
      presRes = d->queuePresent(q, &piR);
    }
  }
  s->sumPres += (now_ms() - p0);
  if (haveReadyFlow && s->wLastGpuQueueMs > 0.0 && s->wLastGpuQueueMs < 150.0) {
    s->emaGpuQueueMs = (s->emaGpuQueueMs <= 0.0) ? s->wLastGpuQueueMs : (s->emaGpuQueueMs * 0.80 + s->wLastGpuQueueMs * 0.20);
    s->sumGpuQueue += s->wLastGpuQueueMs;
  }
  if (haveReadyFlow && s->profEnabled && s->genFrames % 120 == 0 && s->tPackCnt > 0 && s->tWarpCnt > 0) {
    double np = (double)s->tPackCnt, nw = (double)s->tWarpCnt;
    LOGF("PROF(n=%llu) gpu_pack=%.2fms (copy=%.2f qrgb=%.2f dec=%.2f fgmv=%.2f s1/brGm=%.2f) | gpu_warp=%.2fms (sh=%.2f genCp=%.2f hCp=%.2f) | br=%.2fms (cp=%.2f neon=%.2f qC=%d splC=%d) | jit=%.2fms gpuQ=%.1fms (emaF=%.1f emaC=%.1f)",
         (unsigned long long)s->genFrames,
         s->tPackTot / np, s->tPackCopy / np, s->tPackQrgb / np, s->tPackDec / np, s->tPackFgmv / np, s->tPackS1 / np,
         s->tWarpTot / nw, s->tWarpSh / nw, s->tWarpGenCp / nw, s->tWarpHistCp / nw,
         s->sumBridge / s->genFrames, s->sumBrCopy / s->genFrames, s->sumBrNeon / s->genFrames,
         (int)s->qRgbIsCached, (int)s->splCpuIsCached,
         s->jitCnt > 0 ? s->sumJitSleep / s->jitCnt : 0.0, s->emaGpuQueueMs, s->emaFrameMs, s->emaCpuMs);
    s->tPackCnt = s->tWarpCnt = 0;
    s->tPackTot = s->tPackCopy = s->tPackQrgb = s->tPackDec = s->tPackFgmv = s->tPackS1 = 0;
    s->tWarpTot = s->tWarpSh = s->tWarpGenCp = s->tWarpHistCp = 0;
    s->sumJitSleep = 0; s->jitCnt = 0;
  }
  if ((haveReadyFlow || s->lowFpsBypass) && !s->statusPath.empty()) {
    double nowSt = now_ms();
    if (nowSt - s->lastStatusWrite >= 1000.0) {
      double dtS = (s->statusLastT > 0.0) ? ((nowSt - s->statusLastT) / 1000.0) : 0.0;
      double bFps = (dtS > 0.1 && s->realFrames >= s->statusLastReal) ? ((s->realFrames - s->statusLastReal) / dtS) : 0.0;
      double sFps = (dtS > 0.1 && s->genFrames >= s->statusLastGen) ? (((s->realFrames - s->statusLastReal) + (s->genFrames - s->statusLastGen)) / dtS) : 0.0;
      double nMs = s->lowFpsBypass ? 0.0 : (s->wLastUsedFused ? s->wLastS3Ms : (s->wLastS1Ms + s->wLastS3Ms));
      double rFps = s->lowFpsBypass ? (18.5 + 1.0 * (double)std::min(s->lowFpsReTrips, 2)) : 0.0;
      writeFgStatus(s->statusPath, s->lowFpsBypass ? "low_fps" : "active", s->W, s->H, s->fgMult, bFps, sFps, nMs, s->wLastUsedFused, rFps);
      s->lastStatusWrite = nowSt;
      s->statusLastT = nowSt;
      s->statusLastReal = s->realFrames;
      s->statusLastGen = s->genFrames;
    }
  }
  if (haveReadyFlow && s->genFrames % 240 == 0) {
    double dt = (now_ms() - s->tFirst) / 1000.0;
    LOGF("FSR4-MLFG gen=%llu real=%llu gm=%llu (%.1f shown FPS) | wait=%.2f acq=%.2f pres=%.2f cpu=%.2f s1=%.2f br=%.2f(%s) s3=%.2f",
         (unsigned long long)s->genFrames, (unsigned long long)s->realFrames, (unsigned long long)s->gameMvFrames,
         dt > 0.01 ? (s->genFrames + s->realFrames) / dt : 0.0,
         s->sumWaitNpu / s->genFrames, s->sumAcq / s->genFrames, s->sumPres / s->genFrames, s->sumCpu / s->genFrames,
         s->sumS1 / s->genFrames, s->sumBridge / s->genFrames,
         (s->gpuBridgeGm && s->gameMvFrames > 0) ? "gpu-gm" : (s->gpuBridge ? "gpu" : "cpu"),
         s->sumS3 / s->genFrames);
  }

  applyBaseCapOrJit(s, wMs);
  return presRes;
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
  id->getPhysProps = (PFN_vkGetPhysicalDeviceProperties)gipa(*pI, "vkGetPhysicalDeviceProperties");
  id->getPhysFmtProps = (PFN_vkGetPhysicalDeviceFormatProperties)gipa(*pI, "vkGetPhysicalDeviceFormatProperties");
  id->getPhysFeat2 = (PFN_vkGetPhysicalDeviceFeatures2)gipa(*pI, "vkGetPhysicalDeviceFeatures2");
  id->getPhysQueueFamProps = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)gipa(*pI, "vkGetPhysicalDeviceQueueFamilyProperties");
  id->getPhysQueueFamProps2 = (PFN_vkGetPhysicalDeviceQueueFamilyProperties2)gipa(*pI, "vkGetPhysicalDeviceQueueFamilyProperties2");
  id->enumDevExts = (PFN_vkEnumerateDeviceExtensionProperties)gipa(*pI, "vkEnumerateDeviceExtensionProperties");
  id->getSurfCaps = (PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR)gipa(*pI, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
  id->getSurfCaps2 = (PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR)gipa(*pI, "vkGetPhysicalDeviceSurfaceCapabilities2KHR");
  id->getSurfPresentModes = (PFN_vkGetPhysicalDeviceSurfacePresentModesKHR)gipa(*pI, "vkGetPhysicalDeviceSurfacePresentModesKHR");
  id->getSurfSupport = (PFN_vkGetPhysicalDeviceSurfaceSupportKHR)gipa(*pI, "vkGetPhysicalDeviceSurfaceSupportKHR");
  for (uint32_t ei = 0; ei < pCI->enabledExtensionCount; ei++) {
    if (pCI->ppEnabledExtensionNames[ei] && !strcmp(pCI->ppEnabledExtensionNames[ei], "VK_KHR_get_surface_capabilities2")) {
      id->hasSurfCaps2Ext = true;
      break;
    }
  }
  id->isDxvk = (pCI->pApplicationInfo && pCI->pApplicationInfo->pEngineName &&
                strcmp(pCI->pApplicationInfo->pEngineName, "DXVK") == 0);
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
  auto* nextLayerInfo = li->u.pLayerInfo->pNext;
  li->u.pLayerInfo = nextLayerInfo;

  InstData* instData = nullptr;
  { std::lock_guard<std::mutex> lk(gMu); instData = gInst[dispKey(pdev)]; }

  auto createDev = (PFN_vkCreateDevice)gipa(VK_NULL_HANDLE, "vkCreateDevice");
  if (isExcludedProcess()) {
    VkResult r = createDev(pdev, pCI, pA, pD);
    if (r != VK_SUCCESS) return r;
    auto* d = new DevData{};
    d->dev = *pD; d->pdev = pdev; d->gdpa = gdpa; d->id = instData;
    d->destroyDevice = (PFN_vkDestroyDevice)gdpa(*pD, "vkDestroyDevice");
    d->createSwapchain = (PFN_vkCreateSwapchainKHR)gdpa(*pD, "vkCreateSwapchainKHR");
    d->destroySwapchain = (PFN_vkDestroySwapchainKHR)gdpa(*pD, "vkDestroySwapchainKHR");
    d->acquireNextImage = (PFN_vkAcquireNextImageKHR)gdpa(*pD, "vkAcquireNextImageKHR");
    d->acquireNextImage2 = (PFN_vkAcquireNextImage2KHR)gdpa(*pD, "vkAcquireNextImage2KHR");
    d->queuePresent = (PFN_vkQueuePresentKHR)gdpa(*pD, "vkQueuePresentKHR");
    d->waitForPresent = (PFN_VelaWaitForPresentKHR)gdpa(*pD, "vkWaitForPresentKHR");
    d->waitForPresent2 = (PFN_VelaWaitForPresent2KHR)gdpa(*pD, "vkWaitForPresent2KHR");
    d->createImage = (PFN_vkCreateImage)gdpa(*pD, "vkCreateImage");
    d->cmdUpdateBuffer = (PFN_vkCmdUpdateBuffer)gdpa(*pD, "vkCmdUpdateBuffer");
    d->queueSubmit = (PFN_vkQueueSubmit)gdpa(*pD, "vkQueueSubmit");
    d->queueSubmit2 = (PFN_vkQueueSubmit2)gdpa(*pD, "vkQueueSubmit2");
    d->queueSubmit2KHR = (PFN_vkQueueSubmit2KHR)gdpa(*pD, "vkQueueSubmit2KHR");
    d->queueBindSparse = (PFN_vkQueueBindSparse)gdpa(*pD, "vkQueueBindSparse");
    d->queueWaitIdle = (PFN_vkQueueWaitIdle)gdpa(*pD, "vkQueueWaitIdle");
    d->devWaitIdle = (PFN_vkDeviceWaitIdle)gdpa(*pD, "vkDeviceWaitIdle");
    d->getDeviceQueue = (PFN_vkGetDeviceQueue)gdpa(*pD, "vkGetDeviceQueue");
    d->getDeviceQueue2 = (PFN_vkGetDeviceQueue2)gdpa(*pD, "vkGetDeviceQueue2");
    std::lock_guard<std::mutex> lk(gMu);
    gDev[dispKey(*pD)] = d;
    fastDevAdd(dispKey(*pD), d);
    return VK_SUCCESS;
  }

  std::vector<const char*> exts(pCI->ppEnabledExtensionNames, pCI->ppEnabledExtensionNames + pCI->enabledExtensionCount);
  auto addExt = [&](const char* e) { for (auto* x : exts) if (!strcmp(x, e)) return; exts.push_back(e); };
  addExt("VK_KHR_external_memory");
  addExt("VK_KHR_external_memory_fd");
  addExt("VK_EXT_external_memory_dma_buf");

  /* Probe optional display-timing, FIFO_LATEST_READY & global_priority extensions before enabling */
  const char* dtEnv = getenv("VELA_NPUFG_DISPLAY_TIMING");
  bool wantDisplayTiming = dtEnv ? (atoi(dtEnv) != 0) : true; // Default ON when supported
  const char* flrEnv = getenv("VELA_NPUFG_FIFO_LATEST");
  // Default 0 (VK_PRESENT_MODE_FIFO_KHR): prevents 3x/4x drainNow bursts from silently dropping generated frames!
  bool wantFifoLatest = flrEnv ? (atoi(flrEnv) != 0) : false;
  bool wantWarpHiPrio = !(getenv("VELA_NPUFG_WARP_HIPRIO") && atoi(getenv("VELA_NPUFG_WARP_HIPRIO")) == 0);
  bool supDisplayTiming = false;
  bool supPresentTimingExt = false;
  bool supPresentId2Ext = false;
  bool supPresentWait2Ext = false;
  bool supCalibTsExt = false;
  bool supSubgroupSizeCtrlExt = false;
  const char* supFifoLatestName = nullptr;
  const char* supGlobalPrioName = nullptr;
  if (instData && instData->enumDevExts) {
    uint32_t extCnt = 0;
    if (instData->enumDevExts(pdev, nullptr, &extCnt, nullptr) == VK_SUCCESS && extCnt > 0) {
      std::vector<VkExtensionProperties> extProps(extCnt);
      if (instData->enumDevExts(pdev, nullptr, &extCnt, extProps.data()) == VK_SUCCESS) {
        for (const auto& ep : extProps) {
          if (wantDisplayTiming && !strcmp(ep.extensionName, "VK_GOOGLE_display_timing")) {
            supDisplayTiming = true;
          } else if (wantDisplayTiming && instData->hasSurfCaps2Ext && instData->getSurfCaps2 && !strcmp(ep.extensionName, "VK_EXT_present_timing")) {
            supPresentTimingExt = true;
          } else if (wantDisplayTiming && !strcmp(ep.extensionName, "VK_KHR_present_id2")) {
            supPresentId2Ext = true;
          } else if (wantDisplayTiming && !strcmp(ep.extensionName, "VK_KHR_present_wait2")) {
            supPresentWait2Ext = true;
          } else if (wantDisplayTiming && !strcmp(ep.extensionName, "VK_KHR_calibrated_timestamps")) {
            supCalibTsExt = true;
          } else if (!strcmp(ep.extensionName, "VK_EXT_subgroup_size_control")) {
            supSubgroupSizeCtrlExt = true;
          } else if (wantFifoLatest && !strcmp(ep.extensionName, "VK_KHR_present_mode_fifo_latest_ready")) {
            supFifoLatestName = "VK_KHR_present_mode_fifo_latest_ready";
          } else if (wantFifoLatest && !supFifoLatestName && !strcmp(ep.extensionName, "VK_EXT_present_mode_fifo_latest_ready")) {
            supFifoLatestName = "VK_EXT_present_mode_fifo_latest_ready";
          } else if (wantWarpHiPrio && !strcmp(ep.extensionName, "VK_KHR_global_priority")) {
            supGlobalPrioName = "VK_KHR_global_priority";
          } else if (wantWarpHiPrio && !supGlobalPrioName && !strcmp(ep.extensionName, "VK_EXT_global_priority")) {
            supGlobalPrioName = "VK_EXT_global_priority";
          }
        }
      }
    }
  }
  if (supDisplayTiming) addExt("VK_GOOGLE_display_timing");
  struct VelaFifoLatestFeat { VkStructureType sType; void* pNext; VkBool32 presentModeFifoLatestReady; };
  constexpr VkStructureType kStFifoLatestFeat = (VkStructureType)1000361000;
  bool supFifoLatestFeat = false;
  bool supPresentTiming = false;
  bool supPresentAtAbsTime = false;
  bool supPresentAtRelTime = false;
  bool supPresentId2 = false;
  bool supPresentWait2 = false;
  if (instData && instData->getPhysFeat2) {
    VelaFifoLatestFeat qFlr{kStFifoLatestFeat, nullptr, VK_FALSE};
    VelaPhysDevPresentTimingFeatEXT qPt{kStPresentTimingFeaturesExt, nullptr, VK_FALSE, VK_FALSE, VK_FALSE};
    VelaPhysDevPresentId2FeatKHR qPid2{kStPresentId2FeatKhr, nullptr, VK_FALSE};
    VelaPhysDevPresentWait2FeatKHR qPw2{kStPresentWait2FeatKhr, nullptr, VK_FALSE};
    void* qChain = nullptr;
    if (supFifoLatestName) { qFlr.pNext = qChain; qChain = &qFlr; }
    if (supPresentTimingExt) { qPt.pNext = qChain; qChain = &qPt; }
    if (supPresentId2Ext) { qPid2.pNext = qChain; qChain = &qPid2; }
    if (supPresentWait2Ext) { qPw2.pNext = qChain; qChain = &qPw2; }
    if (qChain) {
      VkPhysicalDeviceFeatures2 qf2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, qChain, {}};
      instData->getPhysFeat2(pdev, &qf2);
      if (supFifoLatestName) supFifoLatestFeat = (qFlr.presentModeFifoLatestReady == VK_TRUE);
      if (supPresentTimingExt && qPt.presentTiming == VK_TRUE) {
        supPresentTiming = true;
        supPresentAtAbsTime = (qPt.presentAtAbsoluteTime == VK_TRUE);
        supPresentAtRelTime = (qPt.presentAtRelativeTime == VK_TRUE);
      }
      if (supPresentId2Ext && qPid2.presentId2 == VK_TRUE) {
        supPresentId2 = true;
      }
      if (supPresentWait2Ext && qPw2.presentWait2 == VK_TRUE) {
        supPresentWait2 = true;
      }
    }
  }
  if (supPresentTiming) {
    addExt("VK_EXT_present_timing");
    if (supCalibTsExt) addExt("VK_KHR_calibrated_timestamps");
  }
  bool appReqPidV1 = false;
  bool appReqPidV2 = false;
  for (auto* x : exts) {
    if (!strcmp(x, "VK_KHR_present_id")) appReqPidV1 = true;
    else if (!strcmp(x, "VK_KHR_present_id2")) appReqPidV2 = true;
  }
  /* P0-4: Enable VK_KHR_present_id2 & VK_KHR_present_wait2 independently of VK_EXT_present_timing,
   * but NEVER force-inject present_id2 onto a VK_KHR_present_id v1 device (DXVK) without present_id2,
   * and require both present_id2 + present_wait2 so swapchain present_id v1 tracking is never hijacked! */
  if (appReqPidV1 && !appReqPidV2) {
    supPresentId2 = false;
    supPresentWait2 = false;
  }
  if (supPresentId2 && supPresentWait2) {
    addExt("VK_KHR_present_id2");
    addExt("VK_KHR_present_wait2");
  } else {
    supPresentId2 = false;
    supPresentWait2 = false;
  }
  if (supFifoLatestName && supFifoLatestFeat) addExt(supFifoLatestName);
  else supFifoLatestName = nullptr;

  /* Probe extra exclusive warpQ with strict Vulkan queue validation:
   * - Scan pCI->pQueueCreateInfos for an unprotected (flags==0) queue family supporting COMPUTE (preferring GRAPHICS|COMPUTE).
   * - Sum total requested queueCount per family across ALL pQueueCreateInfos entries (protects VUID-06755).
   * - ONLY attach VK_KHR_global_priority HIGH_KHR when a SEPARATE unused compute-capable queue family exists
   *   (distinct VkDeviceQueueCreateInfo -> NEVER elevates the game's render queue 0..appQCnt-1 to HIGH!).
   * - Otherwise, append a normal-priority (1.0f) extra queue on the primary graphics/compute family if queueCount permits,
   *   or safely fall back to presentQ. */
  uint32_t mainQf = pCI->queueCreateInfoCount ? pCI->pQueueCreateInfos[0].queueFamilyIndex : 0;
  uint32_t warpQf = mainQf;
  bool warpQHasGfx = true;
  int warpQueueIdx = -1;
  bool canExtraWarpQ = false;
  bool canExtraWarpQHi = false;
  uint32_t warpQfHi = 0;
  bool warpQHiHasGfx = false;
  std::vector<VkDeviceQueueCreateInfo> qciExtra;
  std::vector<VkDeviceQueueCreateInfo> qciExtraHi;
  std::vector<float> qExtraPrios;
  static const float kOnePrio = 1.0f;
  struct VelaQueueGlobalPrioInfo { VkStructureType sType; const void* pNext; uint32_t globalPriority; };
  constexpr VkStructureType kStQueueGlobalPrio = (VkStructureType)1000174000;
  constexpr uint32_t kQueueGlobalPrioHigh = 512u; // VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR
  VelaQueueGlobalPrioInfo localGpInfo{kStQueueGlobalPrio, nullptr, kQueueGlobalPrioHigh};
  if (pCI->queueCreateInfoCount > 0 && instData && instData->getPhysQueueFamProps) {
    uint32_t qfCnt = 0;
    instData->getPhysQueueFamProps(pdev, &qfCnt, nullptr);
    if (qfCnt > 0) {
      std::vector<VkQueueFamilyProperties> qfps(qfCnt);
      instData->getPhysQueueFamProps(pdev, &qfCnt, qfps.data());
      std::vector<uint32_t> famUsed(qfCnt, 0u);
      int mainQciIdx = -1;
      for (uint32_t i = 0; i < pCI->queueCreateInfoCount; i++) {
        const auto& qi = pCI->pQueueCreateInfos[i];
        if (qi.queueFamilyIndex < qfCnt) {
          famUsed[qi.queueFamilyIndex] += qi.queueCount;
          if (qi.flags == 0 && qi.queueCount > 0 && (qfps[qi.queueFamilyIndex].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
            bool isGfx = (qfps[qi.queueFamilyIndex].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
            if (mainQciIdx < 0 ||
                (isGfx && !(qfps[pCI->pQueueCreateInfos[mainQciIdx].queueFamilyIndex].queueFlags & VK_QUEUE_GRAPHICS_BIT))) {
              mainQciIdx = (int)i;
            }
          }
        }
      }
      if (mainQciIdx >= 0) {
        mainQf = pCI->pQueueCreateInfos[mainQciIdx].queueFamilyIndex;
      }
      if (wantWarpHiPrio) {
        /* 1. Separate unused compute-capable queue family -> eligible for isolated HIGH_KHR global priority */
        int sepFam = -1;
        for (uint32_t f = 0; f < qfCnt; f++) {
          if (famUsed[f] == 0u && qfps[f].queueCount > 0u && (qfps[f].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
            bool isGfx = (qfps[f].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
            if (sepFam < 0 || (isGfx && !(qfps[sepFam].queueFlags & VK_QUEUE_GRAPHICS_BIT))) {
              sepFam = (int)f;
            }
          }
        }
        if (sepFam >= 0 && supGlobalPrioName) {
          qciExtraHi.assign(pCI->pQueueCreateInfos, pCI->pQueueCreateInfos + pCI->queueCreateInfoCount);
          VkDeviceQueueCreateInfo sepQci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, &localGpInfo, 0,
                                         (uint32_t)sepFam, 1u, &kOnePrio};
          qciExtraHi.push_back(sepQci);
          warpQfHi = (uint32_t)sepFam;
          warpQHiHasGfx = (qfps[sepFam].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
          canExtraWarpQHi = true;
        }
        /* 2. Normal-priority extra queue on unprotected primary graphics/compute family (NEVER elevates app render queue!) */
        if (mainQciIdx >= 0 && famUsed[mainQf] < qfps[mainQf].queueCount) {
          const auto& mqi = pCI->pQueueCreateInfos[mainQciIdx];
          warpQf = mainQf;
          warpQHasGfx = (qfps[mainQf].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
          warpQueueIdx = (int)mqi.queueCount;
          canExtraWarpQ = true;
          qciExtra.assign(pCI->pQueueCreateInfos, pCI->pQueueCreateInfos + pCI->queueCreateInfoCount);
          qExtraPrios.assign(mqi.pQueuePriorities, mqi.pQueuePriorities + mqi.queueCount);
          qExtraPrios.push_back(1.0f);
          qciExtra[mainQciIdx].queueCount = mqi.queueCount + 1u;
          qciExtra[mainQciIdx].pQueuePriorities = qExtraPrios.data();
        } else if (sepFam >= 0) {
          warpQf = (uint32_t)sepFam;
          warpQHasGfx = (qfps[sepFam].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
          warpQueueIdx = 0;
          canExtraWarpQ = true;
          qciExtra.assign(pCI->pQueueCreateInfos, pCI->pQueueCreateInfos + pCI->queueCreateInfoCount);
          VkDeviceQueueCreateInfo sepQci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0,
                                         (uint32_t)sepFam, 1u, &kOnePrio};
          qciExtra.push_back(sepQci);
        }
      }
    }
  }

  std::vector<const char*> extsMut = exts;
  auto addExtM = [&](const char* e) { for (auto* x : extsMut) if (!strcmp(x, e)) return; extsMut.push_back(e); };
  addExtM("VK_KHR_swapchain_mutable_format");
  addExtM("VK_KHR_image_format_list");

  bool wantInt64Atom = !(getenv("VELA_NPUFG_MV64") && atoi(getenv("VELA_NPUFG_MV64")) == 0);
  bool supInt64Atom = false;
  bool supWriteWithoutFmt = false;
  bool supShaderInt16 = false;
  bool supSubgroupSizeCtrl = false;
  uint32_t physApiVer = 0;
  if (instData && instData->getPhysProps) {
    VkPhysicalDeviceProperties pp0{};
    instData->getPhysProps(pdev, &pp0);
    physApiVer = pp0.apiVersion;
  }
  bool coreVk13 = (physApiVer >= VK_API_VERSION_1_3);
  struct VelaSubgroupSizeCtrlFeat { VkStructureType sType; void* pNext; VkBool32 subgroupSizeControl; VkBool32 computeFullSubgroups; };
  constexpr VkStructureType kStSubgroupSizeCtrlFeat = (VkStructureType)1000225002;
  if (instData && instData->getPhysFeat2) {
    VelaSubgroupSizeCtrlFeat qSsc{kStSubgroupSizeCtrlFeat, nullptr, VK_FALSE, VK_FALSE};
    VkPhysicalDeviceShaderAtomicInt64Features q64{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES, (supSubgroupSizeCtrlExt || coreVk13) ? (void*)&qSsc : nullptr, VK_FALSE, VK_FALSE};
    VkPhysicalDeviceFeatures2 qf2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &q64, {}};
    instData->getPhysFeat2(pdev, &qf2);
    supInt64Atom = wantInt64Atom && (q64.shaderBufferInt64Atomics == VK_TRUE && qf2.features.shaderInt64 == VK_TRUE);
    supWriteWithoutFmt = (qf2.features.shaderStorageImageWriteWithoutFormat == VK_TRUE);
    supShaderInt16 = (qf2.features.shaderInt16 == VK_TRUE);
    supSubgroupSizeCtrl = (supSubgroupSizeCtrlExt || coreVk13) && (qSsc.subgroupSizeControl == VK_TRUE);
  }

  VkDeviceCreateInfo modCI = *pCI;
  VelaFifoLatestFeat localFlr{kStFifoLatestFeat, (void*)modCI.pNext, VK_TRUE};
  bool appHasFlrFeat = false;
  VkPhysicalDeviceVulkan13Features* appV13 = nullptr;
  VelaSubgroupSizeCtrlFeat* appSsc = nullptr;
  VelaPhysDevPresentTimingFeatEXT* appPt = nullptr;
  VelaPhysDevPresentId2FeatKHR* appPid2 = nullptr;
  VelaPhysDevPresentWait2FeatKHR* appPw2 = nullptr;
  for (auto* node = (VkBaseOutStructure*)pCI->pNext; node; node = node->pNext) {
    if (node->sType == kStFifoLatestFeat) appHasFlrFeat = true;
    else if (node->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES) appV13 = (VkPhysicalDeviceVulkan13Features*)node;
    else if (node->sType == kStSubgroupSizeCtrlFeat) appSsc = (VelaSubgroupSizeCtrlFeat*)node;
    else if (node->sType == kStPresentTimingFeaturesExt) appPt = (VelaPhysDevPresentTimingFeatEXT*)node;
    else if (node->sType == kStPresentId2FeatKhr) appPid2 = (VelaPhysDevPresentId2FeatKHR*)node;
    else if (node->sType == kStPresentWait2FeatKhr) appPw2 = (VelaPhysDevPresentWait2FeatKHR*)node;
  }
  if (supFifoLatestName && !appHasFlrFeat) {
    modCI.pNext = &localFlr;
  }
  VelaPhysDevPresentTimingFeatEXT localPt{
    kStPresentTimingFeaturesExt, (void*)modCI.pNext,
    VK_TRUE, supPresentAtAbsTime ? VK_TRUE : VK_FALSE, supPresentAtRelTime ? VK_TRUE : VK_FALSE
  };
  VelaPhysDevPresentTimingFeatEXT savedAppPt{};
  if (appPt) savedAppPt = *appPt;
  if (supPresentTiming) {
    if (appPt) {
      appPt->presentTiming = VK_TRUE;
      if (supPresentAtAbsTime) appPt->presentAtAbsoluteTime = VK_TRUE;
      if (supPresentAtRelTime) appPt->presentAtRelativeTime = VK_TRUE;
    } else {
      localPt.pNext = (void*)modCI.pNext;
      modCI.pNext = &localPt;
    }
  }
  VelaPhysDevPresentId2FeatKHR localPid2{kStPresentId2FeatKhr, (void*)modCI.pNext, VK_TRUE};
  VkBool32 savedAppPid2 = appPid2 ? appPid2->presentId2 : VK_FALSE;
  if (supPresentId2) {
    if (appPid2) {
      appPid2->presentId2 = VK_TRUE;
    } else {
      localPid2.pNext = (void*)modCI.pNext;
      modCI.pNext = &localPid2;
    }
  }
  VelaPhysDevPresentWait2FeatKHR localPw2{kStPresentWait2FeatKhr, (void*)modCI.pNext, VK_TRUE};
  VkBool32 savedAppPw2 = appPw2 ? appPw2->presentWait2 : VK_FALSE;
  if (supPresentId2 && supPresentWait2) {
    if (appPw2) {
      appPw2->presentWait2 = VK_TRUE;
    } else {
      localPw2.pNext = (void*)modCI.pNext;
      modCI.pNext = &localPw2;
    }
  }
  VelaSubgroupSizeCtrlFeat localSsc{kStSubgroupSizeCtrlFeat, (void*)modCI.pNext, VK_TRUE, VK_FALSE};
  VkBool32 savedV13Ssc = appV13 ? appV13->subgroupSizeControl : VK_FALSE;
  VkBool32 savedAppSsc = appSsc ? appSsc->subgroupSizeControl : VK_FALSE;
  if (supSubgroupSizeCtrl) {
    if (appV13) {
      appV13->subgroupSizeControl = VK_TRUE;
    } else if (appSsc) {
      appSsc->subgroupSizeControl = VK_TRUE;
      if (supSubgroupSizeCtrlExt) { addExt("VK_EXT_subgroup_size_control"); addExtM("VK_EXT_subgroup_size_control"); }
    } else if (supSubgroupSizeCtrlExt || coreVk13) {
      localSsc.pNext = (void*)modCI.pNext;
      modCI.pNext = &localSsc;
      if (supSubgroupSizeCtrlExt) { addExt("VK_EXT_subgroup_size_control"); addExtM("VK_EXT_subgroup_size_control"); }
    }
  }
  VkResult r = VK_ERROR_INITIALIZATION_FAILED;
  bool enabledInt64Atom = false;
  bool enabledSwapMut = false;
  bool enabledWriteWithoutFmt = false;
  bool enabledShaderInt16 = false;
  bool enabledSubgroupSizeCtrl = false;
  bool enabledOptExts = false;
  bool enabledWarpQ = false;
  bool enabledHighPrioWarpQ = false;
  bool enabledGlobalPrio = false;

  /* Locate app's VkPhysicalDeviceFeatures2 in pCI->pNext once for clean save/restore */
  VkPhysicalDeviceFeatures2* appF2 = nullptr;
  for (auto* node = (VkBaseOutStructure*)pCI->pNext; node; node = node->pNext) {
    if (node->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2) { appF2 = (VkPhysicalDeviceFeatures2*)node; break; }
  }

  auto tryCreateWithWarpQ = [&](VkDeviceCreateInfo ciBase, const std::vector<const char*>& extBase) -> VkResult {
    if (canExtraWarpQHi) {
      std::vector<const char*> extHi = extBase;
      bool hasGp = false;
      for (auto* x : extHi) if (!strcmp(x, supGlobalPrioName)) { hasGp = true; break; }
      if (!hasGp) extHi.push_back(supGlobalPrioName);
      VkDeviceCreateInfo ciHi = ciBase;
      ciHi.queueCreateInfoCount = (uint32_t)qciExtraHi.size();
      ciHi.pQueueCreateInfos = qciExtraHi.data();
      ciHi.enabledExtensionCount = (uint32_t)extHi.size();
      ciHi.ppEnabledExtensionNames = extHi.data();
      li->u.pLayerInfo = nextLayerInfo;
      VkResult res = createDev(pdev, &ciHi, pA, pD);
      if (res == VK_SUCCESS) {
        enabledWarpQ = true; enabledHighPrioWarpQ = true; enabledGlobalPrio = true;
        return VK_SUCCESS;
      }
    }
    if (canExtraWarpQ) {
      VkDeviceCreateInfo ciEx = ciBase;
      ciEx.queueCreateInfoCount = (uint32_t)qciExtra.size();
      ciEx.pQueueCreateInfos = qciExtra.data();
      ciEx.enabledExtensionCount = (uint32_t)extBase.size();
      ciEx.ppEnabledExtensionNames = extBase.data();
      li->u.pLayerInfo = nextLayerInfo;
      VkResult res = createDev(pdev, &ciEx, pA, pD);
      if (res == VK_SUCCESS) {
        enabledWarpQ = true;
        return VK_SUCCESS;
      }
    }
    ciBase.enabledExtensionCount = (uint32_t)extBase.size();
    ciBase.ppEnabledExtensionNames = extBase.data();
    li->u.pLayerInfo = nextLayerInfo;
    return createDev(pdev, &ciBase, pA, pD);
  };

  if (supInt64Atom) {
    for (int tryMut = 1; tryMut >= 0 && r != VK_SUCCESS; --tryMut) {
      std::vector<const char*> exts64 = tryMut ? extsMut : exts;
      auto addExt64 = [&](const char* e) { for (auto* x : exts64) if (!strcmp(x, e)) return; exts64.push_back(e); };
      VkPhysicalDeviceVulkan12Features* v12 = nullptr;
      VkPhysicalDeviceShaderAtomicInt64Features* a64 = nullptr;
      for (auto* node = (VkBaseOutStructure*)pCI->pNext; node; node = node->pNext) {
        if (node->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) v12 = (VkPhysicalDeviceVulkan12Features*)node;
        else if (node->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES) a64 = (VkPhysicalDeviceShaderAtomicInt64Features*)node;
      }
      VkBool32 savedV12 = v12 ? v12->shaderBufferInt64Atomics : VK_FALSE;
      VkBool32 savedA64 = a64 ? a64->shaderBufferInt64Atomics : VK_FALSE;
      VkBool32 savedF2Int64 = appF2 ? appF2->features.shaderInt64 : VK_FALSE;
      VkBool32 savedF2Int16 = appF2 ? appF2->features.shaderInt16 : VK_FALSE;
      VkBool32 savedF2Wwf   = appF2 ? appF2->features.shaderStorageImageWriteWithoutFormat : VK_FALSE;
      VkPhysicalDeviceShaderAtomicInt64Features localA64{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES, (void*)modCI.pNext, VK_TRUE, VK_FALSE
      };
      VkPhysicalDeviceFeatures localFeats{};
      VkDeviceCreateInfo ci64 = modCI;
      if (v12) {
        v12->shaderBufferInt64Atomics = VK_TRUE;
      } else if (a64) {
        a64->shaderBufferInt64Atomics = VK_TRUE;
        addExt64("VK_KHR_shader_atomic_int64");
      } else {
        ci64.pNext = &localA64;
        addExt64("VK_KHR_shader_atomic_int64");
      }
      if (appF2) {
        appF2->features.shaderInt64 = VK_TRUE;
        if (supShaderInt16) appF2->features.shaderInt16 = VK_TRUE;
        if (supWriteWithoutFmt) appF2->features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
      } else {
        if (ci64.pEnabledFeatures) localFeats = *ci64.pEnabledFeatures;
        localFeats.shaderInt64 = VK_TRUE;
        if (supShaderInt16) localFeats.shaderInt16 = VK_TRUE;
        if (supWriteWithoutFmt) localFeats.shaderStorageImageWriteWithoutFormat = VK_TRUE;
        ci64.pEnabledFeatures = &localFeats;
      }
      r = tryCreateWithWarpQ(ci64, exts64);
      if (v12) v12->shaderBufferInt64Atomics = savedV12;
      if (a64) a64->shaderBufferInt64Atomics = savedA64;
      if (appF2) {
        appF2->features.shaderInt64 = savedF2Int64;
        appF2->features.shaderInt16 = savedF2Int16;
        appF2->features.shaderStorageImageWriteWithoutFormat = savedF2Wwf;
      }
      if (r == VK_SUCCESS) {
        enabledInt64Atom = true;
        enabledSwapMut = (tryMut != 0);
        enabledWriteWithoutFmt = supWriteWithoutFmt;
        enabledShaderInt16 = supShaderInt16;
        enabledSubgroupSizeCtrl = supSubgroupSizeCtrl;
        enabledOptExts = true;
      }
    }
  }

  auto tryCreateModWithWwf = [&](const std::vector<const char*>& extVec) -> VkResult {
    VkPhysicalDeviceFeatures localFeats{};
    VkDeviceCreateInfo ciW = modCI;
    VkBool32 savedF2Wwf = appF2 ? appF2->features.shaderStorageImageWriteWithoutFormat : VK_FALSE;
    VkBool32 savedF2Int16 = appF2 ? appF2->features.shaderInt16 : VK_FALSE;
    if (supWriteWithoutFmt || supShaderInt16) {
      if (appF2) {
        if (supWriteWithoutFmt) appF2->features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
        if (supShaderInt16) appF2->features.shaderInt16 = VK_TRUE;
      } else {
        if (ciW.pEnabledFeatures) localFeats = *ciW.pEnabledFeatures;
        if (supWriteWithoutFmt) localFeats.shaderStorageImageWriteWithoutFormat = VK_TRUE;
        if (supShaderInt16) localFeats.shaderInt16 = VK_TRUE;
        ciW.pEnabledFeatures = &localFeats;
      }
    }
    VkResult res = tryCreateWithWarpQ(ciW, extVec);
    if (appF2) {
      appF2->features.shaderStorageImageWriteWithoutFormat = savedF2Wwf;
      appF2->features.shaderInt16 = savedF2Int16;
    }
    if (res == VK_SUCCESS) {
      enabledWriteWithoutFmt = supWriteWithoutFmt;
      enabledShaderInt16 = supShaderInt16;
      enabledSubgroupSizeCtrl = supSubgroupSizeCtrl;
    }
    return res;
  };

  if (r != VK_SUCCESS) {
    r = tryCreateModWithWwf(extsMut);
    if (r == VK_SUCCESS) { enabledSwapMut = true; enabledOptExts = true; }
  }
  if (r != VK_SUCCESS) {
    r = tryCreateModWithWwf(exts);
    if (r == VK_SUCCESS) enabledOptExts = true;
  }
  /* Restore app's feature struct flags before any unmodified fallback */
  if (appV13) appV13->subgroupSizeControl = savedV13Ssc;
  if (appSsc) appSsc->subgroupSizeControl = savedAppSsc;
  if (appPt) *appPt = savedAppPt;
  if (appPid2) appPid2->presentId2 = savedAppPid2;
  if (appPw2) appPw2->presentWait2 = savedAppPw2;
  if (r != VK_SUCCESS) {
    li->u.pLayerInfo = nextLayerInfo;
    r = createDev(pdev, pCI, pA, pD);
    if (r == VK_SUCCESS) {
      enabledWriteWithoutFmt = (appF2 && appF2->features.shaderStorageImageWriteWithoutFormat == VK_TRUE) ||
                               (pCI->pEnabledFeatures && pCI->pEnabledFeatures->shaderStorageImageWriteWithoutFormat == VK_TRUE);
      enabledShaderInt16 = (appF2 && appF2->features.shaderInt16 == VK_TRUE) ||
                           (pCI->pEnabledFeatures && pCI->pEnabledFeatures->shaderInt16 == VK_TRUE);
      enabledSubgroupSizeCtrl = (appV13 && appV13->subgroupSizeControl == VK_TRUE) ||
                                (appSsc && appSsc->subgroupSizeControl == VK_TRUE);
    }
  }
  if (r != VK_SUCCESS) return r;

  auto* d = new DevData{};
  d->dev = *pD; d->pdev = pdev; d->gdpa = gdpa;
  d->id = instData;
  d->hasInt64Atomics = enabledInt64Atom;
  d->hasShaderInt16 = enabledShaderInt16;
  d->hasSubgroupSizeControl = enabledSubgroupSizeCtrl;
  d->hasSwapMutableFmt = enabledSwapMut;
  d->hasWriteWithoutFmt = enabledWriteWithoutFmt;
  d->hasDisplayTiming = enabledOptExts && supDisplayTiming;
  d->hasPresentTiming = enabledOptExts && supPresentTiming;
  d->hasPresentAtAbsTime = d->hasPresentTiming && supPresentAtAbsTime;
  d->hasPresentAtRelTime = d->hasPresentTiming && supPresentAtRelTime;
  d->hasPresentId2 = enabledOptExts && supPresentId2;
  d->hasPresentWait2 = d->hasPresentId2 && supPresentWait2;
  d->hasFifoLatestReady = enabledOptExts && (supFifoLatestName != nullptr);
  d->hasHighPrioWarpQ = enabledHighPrioWarpQ;
  d->hasGlobalPriority = enabledGlobalPrio;
  d->id->getPhysMemProps(pdev, &d->mp);
  if (d->id->getPhysProps) {
    VkPhysicalDeviceProperties pp{};
    d->id->getPhysProps(pdev, &pp);
    d->tsPeriodNs = pp.limits.timestampPeriod;
  }
  d->qf = mainQf;

#define LD(f, n) d->f = (decltype(d->f))gdpa(*pD, n)
  LD(destroyDevice, "vkDestroyDevice");
  LD(createSwapchain, "vkCreateSwapchainKHR");
  LD(destroySwapchain, "vkDestroySwapchainKHR");
  LD(getSwapchainImages, "vkGetSwapchainImagesKHR");
  LD(acquireNextImage, "vkAcquireNextImageKHR");
  LD(acquireNextImage2, "vkAcquireNextImage2KHR");
  LD(queuePresent, "vkQueuePresentKHR");
  LD(waitForPresent, "vkWaitForPresentKHR");
  LD(waitForPresent2, "vkWaitForPresent2KHR");
  LD(setLatencySleepModeNV, "vkSetLatencySleepModeNV");
  LD(latencySleepNV, "vkLatencySleepNV");
  LD(getMemFdProps, "vkGetMemoryFdPropertiesKHR");
  LD(createImage, "vkCreateImage"); LD(destroyImage, "vkDestroyImage");
  LD(getImageMemReq, "vkGetImageMemoryRequirements");
  LD(allocMem, "vkAllocateMemory"); LD(freeMem, "vkFreeMemory");
  LD(mapMem, "vkMapMemory"); LD(unmapMem, "vkUnmapMemory");
  LD(invalMem, "vkInvalidateMappedMemoryRanges");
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
  LD(createPipeCache, "vkCreatePipelineCache");
  LD(destroyPipeCache, "vkDestroyPipelineCache");
  LD(getPipeCacheData, "vkGetPipelineCacheData");
  LD(createCmdPool, "vkCreateCommandPool"); LD(destroyCmdPool, "vkDestroyCommandPool");
  LD(allocCb, "vkAllocateCommandBuffers"); LD(beginCb, "vkBeginCommandBuffer");
  LD(endCb, "vkEndCommandBuffer"); LD(resetCb, "vkResetCommandBuffer");
  LD(cmdBarrier, "vkCmdPipelineBarrier"); LD(cmdBindPipe, "vkCmdBindPipeline");
  LD(cmdBindDs, "vkCmdBindDescriptorSets"); LD(cmdPushConst, "vkCmdPushConstants");
  LD(cmdDispatch, "vkCmdDispatch"); LD(cmdBlitImage, "vkCmdBlitImage");
  LD(cmdCopyImage, "vkCmdCopyImage"); LD(cmdFillBuffer, "vkCmdFillBuffer");
  LD(cmdUpdateBuffer, "vkCmdUpdateBuffer");
  LD(queueSubmit, "vkQueueSubmit");
  LD(queueSubmit2, "vkQueueSubmit2");
  LD(queueSubmit2KHR, "vkQueueSubmit2KHR");
  LD(queueBindSparse, "vkQueueBindSparse");
  LD(queueWaitIdle, "vkQueueWaitIdle");
  LD(getDeviceQueue, "vkGetDeviceQueue");
  LD(getDeviceQueue2, "vkGetDeviceQueue2");
  LD(createFence, "vkCreateFence"); LD(destroyFence, "vkDestroyFence");
  LD(waitFences, "vkWaitForFences"); LD(resetFences, "vkResetFences");
  LD(getFenceStatus, "vkGetFenceStatus");
  LD(createSem, "vkCreateSemaphore"); LD(destroySem, "vkDestroySemaphore");
  LD(createQueryPool, "vkCreateQueryPool"); LD(destroyQueryPool, "vkDestroyQueryPool");
  LD(cmdResetQueryPool, "vkCmdResetQueryPool"); LD(cmdWriteTimestamp, "vkCmdWriteTimestamp");
  LD(getQueryPoolResults, "vkGetQueryPoolResults");
  LD(devWaitIdle, "vkDeviceWaitIdle");
  if (d->hasDisplayTiming) {
    LD(getRefreshCycleDuration, "vkGetRefreshCycleDurationGOOGLE");
    LD(getPastPresentationTiming, "vkGetPastPresentationTimingGOOGLE");
  }
  if (d->hasPresentTiming) {
    LD(setSwapchainPresentTimingQueueSizeEXT, "vkSetSwapchainPresentTimingQueueSizeEXT");
    LD(getSwapchainTimingPropertiesEXT, "vkGetSwapchainTimingPropertiesEXT");
    LD(getSwapchainTimeDomainPropertiesEXT, "vkGetSwapchainTimeDomainPropertiesEXT");
    LD(getPastPresentationTimingEXT, "vkGetPastPresentationTimingEXT");
  }
#undef LD

  /* P0-2 Persistent on-disk Turnip pipeline cache (tag="npufg") — eliminates cold shader compile hitches! */
  {
    VkPhysicalDeviceProperties props{};
    if (d->id && d->id->getPhysProps) d->id->getPhysProps(d->pdev, &props);
    uint32_t bh = vela_pcache::fnv1a_str("vela_npufg_v0220");
    const uint32_t spvLens[] = {
      (uint32_t)sizeof(warp_mlfi_spv), (uint32_t)sizeof(warp_mlfi_hdr_spv), (uint32_t)sizeof(warp_mlfi_10bit_spv),
      (uint32_t)sizeof(pack_rife_spv), (uint32_t)sizeof(decode_rife_spv), (uint32_t)sizeof(splat_flow_spv),
      (uint32_t)sizeof(fg10_mv64_spv), (uint32_t)sizeof(fg10_mv64_jfa_spv), (uint32_t)sizeof(decode_mlfi_s1_spv),
    };
    bh = vela_pcache::fnv1a_step(bh, spvLens, sizeof(spvLens));
    d->pipeCache.init(d->dev, d->pcacheFns(), "npufg", props, bh);
  }

  d->warpQf = enabledHighPrioWarpQ ? warpQfHi : warpQf;
  d->warpQHasGfx = enabledHighPrioWarpQ ? warpQHiHasGfx : warpQHasGfx;
  uint32_t finalWarpQi = enabledHighPrioWarpQ ? 0u : (uint32_t)warpQueueIdx;
  if (enabledWarpQ && (enabledHighPrioWarpQ || warpQueueIdx >= 0) && d->getDeviceQueue) {
    d->getDeviceQueue(d->dev, d->warpQf, finalWarpQi, &d->warpQ);
  }

  std::lock_guard<std::mutex> lk(gMu);
  gDev[dispKey(*pD)] = d;
  fastDevAdd(dispKey(*pD), d);
  if (d->warpQ != VK_NULL_HANDLE) {
    gDev[dispKey(d->warpQ)] = d;
    fastDevAdd(dispKey(d->warpQ), d);
  }
  return VK_SUCCESS;
}

/* Commit VELAFGM1 captures recorded in submitted command buffers into active ring metadata (eliminates record-vs-submit race!) */
static void commitPendingMetaForCb(DevData* d, VkCommandBuffer cb) {
  auto& fm = d->fgMeta;
  auto it = fm.pendingByCb.find(cb);
  if (it == fm.pendingByCb.end()) return;
  auto cap = it->second;
  fm.pendingByCb.erase(it);
  uint32_t prevCnt = fm.pendingCbCnt.load(std::memory_order_relaxed);
  if (prevCnt > 0) fm.pendingCbCnt.store(prevCnt - 1u, std::memory_order_release);
  if (cap.ringGen != fm.ringGen || !fm.ringReady || cap.slot < 0 || cap.slot >= 4) return;
  fm.prev2Idx = fm.prevIdx;
  fm.prevIdx = fm.latestIdx;
  fm.latestIdx = cap.slot;
  fm.slotMeta[cap.slot] = {
    cap.rw, cap.rh, cap.mvW, cap.mvH, cap.displayW, cap.displayH,
    cap.mvScaleX, cap.mvScaleY, cap.flags, cap.seq, true
  };
  fm.rw = cap.rw; fm.rh = cap.rh;
  fm.mvW = cap.mvW; fm.mvH = cap.mvH;
  fm.mvScaleX = cap.mvScaleX; fm.mvScaleY = cap.mvScaleY;
  fm.flags = cap.flags;
  if (cap.flags & VELA_FG_F_RESET) fm.resetSeen = true;
  fm.latestSeq = cap.seq;
  fm.totalCaptured++;
}

static void commitPendingMetaForSubmit1(DevData* d, uint32_t cnt, const VkSubmitInfo* si) {
  if (!d || !si || d->fgMeta.pendingCbCnt.load(std::memory_order_acquire) == 0) return;
  std::lock_guard<std::mutex> mlk(d->fgMeta.mu);
  for (uint32_t i = 0; i < cnt; i++) {
    for (uint32_t j = 0; j < si[i].commandBufferCount; j++) {
      commitPendingMetaForCb(d, si[i].pCommandBuffers[j]);
    }
  }
}

static void commitPendingMetaForSubmit2(DevData* d, uint32_t cnt, const VkSubmitInfo2* si) {
  if (!d || !si || d->fgMeta.pendingCbCnt.load(std::memory_order_acquire) == 0) return;
  std::lock_guard<std::mutex> mlk(d->fgMeta.mu);
  for (uint32_t i = 0; i < cnt; i++) {
    for (uint32_t j = 0; j < si[i].commandBufferInfoCount; j++) {
      commitPendingMetaForCb(d, si[i].pCommandBufferInfos[j].commandBuffer);
    }
  }
}

static inline void stampFirstFrameSubmit(DevData* d, uint32_t cnt) {
  if (cnt > 0 && d->curFrameFirstSubmitNs.load(std::memory_order_relaxed) == 0ULL) {
    uint64_t zero = 0ULL;
    d->curFrameFirstSubmitNs.compare_exchange_strong(zero, now_ns(), std::memory_order_relaxed);
  }
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_QueueSubmit(VkQueue q, uint32_t cnt, const VkSubmitInfo* si, VkFence f) {
  DevData* d = findDevFast(q);
  if (!d) return VK_ERROR_DEVICE_LOST;
  stampFirstFrameSubmit(d, cnt);
  VkResult r;
  if (!d->useQueueMu.load(std::memory_order_acquire)) {
    r = d->queueSubmit(q, cnt, si, f);
  } else {
    std::lock_guard<std::mutex> qlk(d->queueMutexFor(q));
    r = d->queueSubmit(q, cnt, si, f);
  }
  if (r == VK_SUCCESS) commitPendingMetaForSubmit1(d, cnt, si);
  return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_QueueSubmit2(VkQueue q, uint32_t cnt, const VkSubmitInfo2* si, VkFence f) {
  DevData* d = findDevFast(q);
  if (!d || !d->queueSubmit2) return VK_ERROR_DEVICE_LOST;
  stampFirstFrameSubmit(d, cnt);
  VkResult r;
  if (!d->useQueueMu.load(std::memory_order_acquire)) {
    r = d->queueSubmit2(q, cnt, si, f);
  } else {
    std::lock_guard<std::mutex> qlk(d->queueMutexFor(q));
    r = d->queueSubmit2(q, cnt, si, f);
  }
  if (r == VK_SUCCESS) commitPendingMetaForSubmit2(d, cnt, si);
  return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_QueueSubmit2KHR(VkQueue q, uint32_t cnt, const VkSubmitInfo2* si, VkFence f) {
  DevData* d = findDevFast(q);
  if (!d || !d->queueSubmit2KHR) return VK_ERROR_DEVICE_LOST;
  stampFirstFrameSubmit(d, cnt);
  VkResult r;
  if (!d->useQueueMu.load(std::memory_order_acquire)) {
    r = d->queueSubmit2KHR(q, cnt, si, f);
  } else {
    std::lock_guard<std::mutex> qlk(d->queueMutexFor(q));
    r = d->queueSubmit2KHR(q, cnt, si, f);
  }
  if (r == VK_SUCCESS) commitPendingMetaForSubmit2(d, cnt, si);
  return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_QueueBindSparse(VkQueue q, uint32_t cnt, const VkBindSparseInfo* bi, VkFence f) {
  DevData* d = findDevFast(q);
  if (!d || !d->queueBindSparse) return VK_ERROR_DEVICE_LOST;
  if (!d->useQueueMu.load(std::memory_order_acquire)) return d->queueBindSparse(q, cnt, bi, f);
  std::lock_guard<std::mutex> qlk(d->queueMutexFor(q));
  return d->queueBindSparse(q, cnt, bi, f);
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_SetLatencySleepModeNV(VkDevice dev, VkSwapchainKHR sc, const VelaLatencySleepModeInfoNV* pSleepModeInfo) {
  DevData* d = findDevFast(dev);
  if (!d || !d->setLatencySleepModeNV) return VK_ERROR_DEVICE_LOST;
  bool active = (pSleepModeInfo != nullptr && pSleepModeInfo->lowLatencyMode != VK_FALSE);
  d->reflexActive.store(active, std::memory_order_release);
  return d->setLatencySleepModeNV(dev, sc, pSleepModeInfo);
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_LatencySleepNV(VkDevice dev, VkSwapchainKHR sc, const void* pSleepInfo) {
  DevData* d = findDevFast(dev);
  if (!d || !d->latencySleepNV) return VK_ERROR_DEVICE_LOST;
  d->reflexActive.store(true, std::memory_order_release);
  return d->latencySleepNV(dev, sc, pSleepInfo);
}

static VKAPI_ATTR void VKAPI_CALL vl_GetDeviceQueue(VkDevice dev, uint32_t qf, uint32_t qi, VkQueue* pQ) {
  DevData* d = findDevFast(dev);
  if (!d || !d->getDeviceQueue) return;
  d->getDeviceQueue(dev, qf, qi, pQ);
  if (pQ && *pQ) {
    std::lock_guard<std::mutex> lk(gMu);
    gDev[dispKey(*pQ)] = d;
    fastDevAdd(dispKey(*pQ), d);
  }
}

static VKAPI_ATTR void VKAPI_CALL vl_GetDeviceQueue2(VkDevice dev, const VkDeviceQueueInfo2* pInfo, VkQueue* pQ) {
  DevData* d = findDevFast(dev);
  if (!d || !d->getDeviceQueue2) return;
  d->getDeviceQueue2(dev, pInfo, pQ);
  if (pQ && *pQ) {
    std::lock_guard<std::mutex> lk(gMu);
    gDev[dispKey(*pQ)] = d;
    fastDevAdd(dispKey(*pQ), d);
  }
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_QueueWaitIdle(VkQueue q) {
  DevData* d = nullptr;
  { std::lock_guard<std::mutex> lk(gMu); d = gDev[dispKey(q)]; }
  if (!d || !d->queueWaitIdle) return VK_ERROR_DEVICE_LOST;
  drainDevicePresenters(d);
  if (!d->useQueueMu.load(std::memory_order_acquire)) return d->queueWaitIdle(q);
  std::lock_guard<std::mutex> qlk(d->queueMutexFor(q));
  return d->queueWaitIdle(q);
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_DeviceWaitIdle(VkDevice dev) {
  DevData* d = nullptr;
  { std::lock_guard<std::mutex> lk(gMu); d = gDev[dispKey(dev)]; }
  if (!d || !d->devWaitIdle) return VK_ERROR_DEVICE_LOST;
  drainDevicePresenters(d);
  if (!d->useQueueMu.load(std::memory_order_acquire)) return d->devWaitIdle(dev);
  AllQueuesLock qlk(d);
  return d->devWaitIdle(dev);
}

static bool isDepthFormat(VkFormat f) {
  switch (f) {
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_X8_D24_UNORM_PACK32:
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_D16_UNORM_S8_UINT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
      return true;
    default:
      return false;
  }
}

static bool hasStencilAspect(VkFormat f) {
  switch (f) {
    case VK_FORMAT_D16_UNORM_S8_UINT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
      return true;
    default:
      return false;
  }
}

static bool isMvOrDepthFormat(VkFormat f) {
  if (isDepthFormat(f)) return true;
  switch (f) {
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R16_SFLOAT:
      return true;
    default:
      return false;
  }
}

static void gcRetiredMetaRings(DevData* d, bool forceAll) {
  auto& fm = d->fgMeta;
  if (fm.retired.empty()) return;
  size_t writePos = 0;
  for (size_t idx = 0; idx < fm.retired.size(); idx++) {
    auto& ret = fm.retired[idx];
    if (forceAll || (fm.completedFrames >= ret.retireFrame + 12ULL)) {
      for (int i = 0; i < 4; i++) {
        if (ret.mvView[i]) d->destroyImageView(d->dev, ret.mvView[i], nullptr);
        if (ret.mvRing[i]) d->destroyImage(d->dev, ret.mvRing[i], nullptr);
        if (ret.mvMem[i])  d->freeMem(d->dev, ret.mvMem[i], nullptr);
        if (ret.depView[i]) d->destroyImageView(d->dev, ret.depView[i], nullptr);
        if (ret.depRing[i]) d->destroyImage(d->dev, ret.depRing[i], nullptr);
        if (ret.depMem[i])  d->freeMem(d->dev, ret.depMem[i], nullptr);
      }
    } else {
      if (writePos != idx) fm.retired[writePos] = ret;
      writePos++;
    }
  }
  fm.retired.resize(writePos);
}

static void destroyFgMetaRing(DevData* d) {
  auto& fm = d->fgMeta;
  for (int i = 0; i < 4; i++) {
    if (fm.mvView[i]) { d->destroyImageView(d->dev, fm.mvView[i], nullptr); fm.mvView[i] = VK_NULL_HANDLE; }
    if (fm.mvRing[i]) { d->destroyImage(d->dev, fm.mvRing[i], nullptr); fm.mvRing[i] = VK_NULL_HANDLE; }
    if (fm.mvMem[i])  { d->freeMem(d->dev, fm.mvMem[i], nullptr); fm.mvMem[i] = VK_NULL_HANDLE; }
    if (fm.depView[i]) { d->destroyImageView(d->dev, fm.depView[i], nullptr); fm.depView[i] = VK_NULL_HANDLE; }
    if (fm.depRing[i]) { d->destroyImage(d->dev, fm.depRing[i], nullptr); fm.depRing[i] = VK_NULL_HANDLE; }
    if (fm.depMem[i])  { d->freeMem(d->dev, fm.depMem[i], nullptr); fm.depMem[i] = VK_NULL_HANDLE; }
    fm.slotMeta[i] = {};
  }
  gcRetiredMetaRings(d, true);
  fm.pendingByCb.clear();
  fm.pendingCbCnt.store(0, std::memory_order_release);
  fm.ringReady = false;
  fm.latestIdx = -1;
  fm.prevIdx = -1;
  fm.prev2Idx = -1;
}

static bool createMetaImg2D(DevData* d, uint32_t w, uint32_t h, VkFormat fmt, VkImageAspectFlags asp,
                            VkImage* img, VkDeviceMemory* mem, VkImageView* view) {
  VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, fmt,
                        {w, h, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                        VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
  if (d->createImage(d->dev, &ici, nullptr, img) != VK_SUCCESS) return false;
  VkMemoryRequirements imr{}; d->getImageMemReq(d->dev, *img, &imr);
  VkMemoryAllocateInfo imai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, imr.size,
                            findMem(d->mp, imr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
  if (d->allocMem(d->dev, &imai, nullptr, mem) != VK_SUCCESS) return false;
  d->bindImageMem(d->dev, *img, *mem, 0);
  VkImageViewCreateInfo iv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, *img, VK_IMAGE_VIEW_TYPE_2D, fmt,
                           {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
                           {asp, 0, 1, 0, 1}};
  if (d->createImageView(d->dev, &iv, nullptr, view) != VK_SUCCESS) return false;
  return true;
}

static VKAPI_ATTR VkResult VKAPI_CALL vl_CreateImage(VkDevice dev, const VkImageCreateInfo* pCI, const VkAllocationCallbacks* pA, VkImage* pImg) {
  DevData* d = findDevFast(dev);
  if (!d) return VK_ERROR_DEVICE_LOST;
  // Restrict TRANSFER_SRC_BIT injection strictly to single-mip, single-layer, >=320x180 optimal render/storage MV or Depth targets
  // so static textures, mipmapped/array/cube textures, small LUTs, and RGBA16F/RGBA8_SNORM color/normal buffers retain full Adreno UBWC.
  if (pCI && pCI->imageType == VK_IMAGE_TYPE_2D && pCI->tiling == VK_IMAGE_TILING_OPTIMAL &&
      pCI->mipLevels == 1 && pCI->arrayLayers == 1 && pCI->samples == VK_SAMPLE_COUNT_1_BIT &&
      !(pCI->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
      pCI->extent.width >= 320 && pCI->extent.height >= 180 &&
      (pCI->usage & VK_IMAGE_USAGE_SAMPLED_BIT) && !(pCI->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
      isMvOrDepthFormat(pCI->format)) {
    const VkImageUsageFlags writeMask = isDepthFormat(pCI->format)
        ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
        : (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT);
    if (pCI->usage & writeMask) {
      VkImageCreateInfo mod = *pCI;
      mod.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
      VkResult r = d->createImage(dev, &mod, pA, pImg);
      if (r == VK_SUCCESS) return r;
    }
  }
  return d->createImage(dev, pCI, pA, pImg);
}

static VKAPI_ATTR void VKAPI_CALL vl_CmdUpdateBuffer(VkCommandBuffer cb, VkBuffer dstBuffer, VkDeviceSize dstOffset, VkDeviceSize dataSize, const void* pData) {
  DevData* d = findDevFast(cb);
  if (!d) return;

  // Lock-free atomic fast-path: skip gMu and fgMeta.mu completely when FG is in standby (fg=0) or for non-marker updates
  if (gFgActive.load(std::memory_order_relaxed) <= 0 || dataSize != sizeof(VelaFgMetaCmd) || !pData) {
    d->cmdUpdateBuffer(cb, dstBuffer, dstOffset, dataSize, pData);
    return;
  }

  {
    const auto* cmd = (const VelaFgMetaCmd*)pData;
    if (cmd->magic == VELA_FG_MAGIC_META && cmd->ver == VELA_FG_ABI_VER) {
      if (cmd->op == VELA_FG_OP_MOTION && cmd->mvImage && cmd->depthImage && cmd->renderW >= 320 && cmd->renderH >= 180) {
        std::lock_guard<std::mutex> mlk(d->fgMeta.mu);
        auto& fm = d->fgMeta;
        if (!fm.enabled || fm.activeSwaps <= 0 || !d->cmdCopyImage) return;

        VkFormat mvFmt = (VkFormat)cmd->mvFormat;
        VkFormat depFmt = (VkFormat)cmd->depthFormat;
        /* Honor VELA_FG_F_DISPLAY_RES_MV: copy full display-res MV extent instead of cropping to renderW x renderH! */
        bool dispResMv = (cmd->flags & VELA_FG_F_DISPLAY_RES_MV) != 0;
        uint32_t mvCopyW = dispResMv
            ? ((cmd->displayW >= 320 && (cmd->mvW == 0 || cmd->displayW <= cmd->mvW)) ? cmd->displayW : (cmd->mvW > 0 ? cmd->mvW : cmd->renderW))
            : ((cmd->mvW > 0) ? std::min(cmd->renderW, cmd->mvW) : cmd->renderW);
        uint32_t mvCopyH = dispResMv
            ? ((cmd->displayH >= 180 && (cmd->mvH == 0 || cmd->displayH <= cmd->mvH)) ? cmd->displayH : (cmd->mvH > 0 ? cmd->mvH : cmd->renderH))
            : ((cmd->mvH > 0) ? std::min(cmd->renderH, cmd->mvH) : cmd->renderH);
        uint32_t depCopyW = (cmd->depthW > 0) ? std::min(cmd->renderW, cmd->depthW) : cmd->renderW;
        uint32_t depCopyH = (cmd->depthH > 0) ? std::min(cmd->renderH, cmd->depthH) : cmd->renderH;
        uint32_t allocMvW = std::max(cmd->mvW, mvCopyW);
        uint32_t allocMvH = std::max(cmd->mvH, mvCopyH);
        uint32_t allocDepW = std::max(cmd->depthW, depCopyW);
        uint32_t allocDepH = std::max(cmd->depthH, depCopyH);

        if (fm.ringReady &&
            (mvFmt != fm.mvFmt || depFmt != fm.depFmt ||
             mvCopyW > fm.mvAllocW || mvCopyH > fm.mvAllocH ||
             depCopyW > fm.depAllocW || depCopyH > fm.depAllocH)) {
          /* Dynamic ring reallocation: retire old ring with frame age for safe GC (no VRAM leak!) */
          DevData::RetiredMetaRing ret{};
          ret.retireFrame = fm.completedFrames;
          for (int i = 0; i < 4; i++) {
            ret.mvRing[i] = fm.mvRing[i]; ret.mvMem[i] = fm.mvMem[i]; ret.mvView[i] = fm.mvView[i];
            ret.depRing[i] = fm.depRing[i]; ret.depMem[i] = fm.depMem[i]; ret.depView[i] = fm.depView[i];
            fm.mvRing[i] = VK_NULL_HANDLE; fm.mvMem[i] = VK_NULL_HANDLE; fm.mvView[i] = VK_NULL_HANDLE;
            fm.depRing[i] = VK_NULL_HANDLE; fm.depMem[i] = VK_NULL_HANDLE; fm.depView[i] = VK_NULL_HANDLE;
            fm.slotMeta[i] = {};
          }
          fm.retired.push_back(ret);
          fm.ringGen++;
          fm.ringReady = false;
          fm.latestIdx = -1;
          fm.prevIdx = -1;
          fm.prev2Idx = -1;
          fm.resetSeen = true;
          LOGF("VELAFGM1 ring realloc: %ux%u -> mv=%ux%u dep=%ux%u (mvFmt=%u depFmt=%u, retired=%zu)",
               fm.mvAllocW, fm.mvAllocH, allocMvW, allocMvH, allocDepW, allocDepH,
               cmd->mvFormat, cmd->depthFormat, fm.retired.size());
        }

        if (!fm.ringReady) {
          VkImageAspectFlags depAsp = isDepthFormat(depFmt) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
          bool ok = true;
          for (int i = 0; i < 4; i++) {
            if (!createMetaImg2D(d, allocMvW, allocMvH, mvFmt, VK_IMAGE_ASPECT_COLOR_BIT,
                                 &fm.mvRing[i], &fm.mvMem[i], &fm.mvView[i]) ||
                !createMetaImg2D(d, allocDepW, allocDepH, depFmt, depAsp,
                                 &fm.depRing[i], &fm.depMem[i], &fm.depView[i])) {
              ok = false; break;
            }
          }
          if (!ok) {
            for (int i = 0; i < 4; i++) {
              if (fm.mvView[i]) { d->destroyImageView(d->dev, fm.mvView[i], nullptr); fm.mvView[i] = VK_NULL_HANDLE; }
              if (fm.mvRing[i]) { d->destroyImage(d->dev, fm.mvRing[i], nullptr); fm.mvRing[i] = VK_NULL_HANDLE; }
              if (fm.mvMem[i])  { d->freeMem(d->dev, fm.mvMem[i], nullptr); fm.mvMem[i] = VK_NULL_HANDLE; }
              if (fm.depView[i]) { d->destroyImageView(d->dev, fm.depView[i], nullptr); fm.depView[i] = VK_NULL_HANDLE; }
              if (fm.depRing[i]) { d->destroyImage(d->dev, fm.depRing[i], nullptr); fm.depRing[i] = VK_NULL_HANDLE; }
              if (fm.depMem[i])  { d->freeMem(d->dev, fm.depMem[i], nullptr); fm.depMem[i] = VK_NULL_HANDLE; }
            }
            return;
          }
          fm.mvFmt = mvFmt; fm.depFmt = depFmt;
          fm.mvAllocW = allocMvW; fm.mvAllocH = allocMvH;
          fm.depAllocW = allocDepW; fm.depAllocH = allocDepH;
          fm.ringReady = true;
        }

        int slot = fm.writeIdx;
        fm.writeIdx = (slot + 1) & 3;

        VkImage mvSrc = (VkImage)cmd->mvImage;
        VkImage depSrc = (VkImage)cmd->depthImage;
        VkImageLayout mvLay = (VkImageLayout)cmd->mvLayout;
        VkImageLayout depLay = (VkImageLayout)cmd->depthLayout;
        VkImageAspectFlags depAsp = isDepthFormat(depFmt) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        VkImageAspectFlags depBarAsp = hasStencilAspect(depFmt) ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) : depAsp;

        VkAccessFlags mvSrcAcc = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        VkAccessFlags depSrcAcc = isDepthFormat(depFmt)
            ? (VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT)
            : (VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        VkImageMemoryBarrier pre[4] = {
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, mvSrcAcc, VK_ACCESS_TRANSFER_READ_BIT,
           mvLay, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
           mvSrc, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
           fm.mvRing[slot], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, depSrcAcc, VK_ACCESS_TRANSFER_READ_BIT,
           depLay, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
           depSrc, {depBarAsp, 0, 1, 0, 1}},
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
           fm.depRing[slot], {depBarAsp, 0, 1, 0, 1}},
        };
        VkPipelineStageFlags preSrcStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                           VK_PIPELINE_STAGE_TRANSFER_BIT;
        d->cmdBarrier(cb, preSrcStage, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 4, pre);

        VkImageCopy cMv{};
        cMv.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cMv.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cMv.extent = {mvCopyW, mvCopyH, 1};
        d->cmdCopyImage(cb, mvSrc, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, fm.mvRing[slot], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cMv);

        VkImageCopy cDep{};
        cDep.srcSubresource = {depAsp, 0, 0, 1};
        cDep.dstSubresource = {depAsp, 0, 0, 1};
        cDep.extent = {depCopyW, depCopyH, 1};
        d->cmdCopyImage(cb, depSrc, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, fm.depRing[slot], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cDep);

        VkImageMemoryBarrier post[4] = {
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, mvLay, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
           mvSrc, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
           fm.mvRing[slot], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, depLay, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
           depSrc, {depBarAsp, 0, 1, 0, 1}},
          {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
           fm.depRing[slot], {depBarAsp, 0, 1, 0, 1}},
        };
        d->cmdBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 4, post);

        /* Defer metadata commit until vkQueueSubmit(cb) — eliminates record-vs-submit race on multi-threaded renderers! */
        if (fm.pendingByCb.size() > 256) {
          fm.pendingByCb.clear();
          fm.pendingCbCnt.store(0, std::memory_order_release);
        }
        bool wasNew = (fm.pendingByCb.find(cb) == fm.pendingByCb.end());
        fm.pendingByCb[cb] = {
          slot, depCopyW, depCopyH, mvCopyW, mvCopyH, cmd->displayW, cmd->displayH,
          cmd->mvScaleX, cmd->mvScaleY, cmd->flags, cmd->seq, fm.ringGen
        };
        if (wasNew) {
          fm.pendingCbCnt.store((uint32_t)fm.pendingByCb.size(), std::memory_order_release);
        }
        if (!fm.loggedFirst) {
          fm.loggedFirst = true;
          LOGF("VELAFGM1 GameMV+Depth active! render=%ux%u mvCopy=%ux%u backing=%ux%u mvFmt=%u depFmt=%u scale=%.6f,%.6f flags=0x%x",
               depCopyW, depCopyH, mvCopyW, mvCopyH, allocMvW, allocMvH, cmd->mvFormat, cmd->depthFormat,
               cmd->mvScaleX, cmd->mvScaleY, cmd->flags);
        }
      }
      return; /* Consumed VELAFGM1 marker cleanly */
    }
  }
  d->cmdUpdateBuffer(cb, dstBuffer, dstOffset, dataSize, pData);
}

static VKAPI_ATTR void VKAPI_CALL vl_DestroyDevice(VkDevice dev, const VkAllocationCallbacks* pA) {
  DevData* d = nullptr;
  std::vector<std::shared_ptr<FgSwapState>> liveSwaps;
  bool noMoreSwaps = false;
  {
    std::lock_guard<std::mutex> lk(gMu);
    auto it = gDev.find(dispKey(dev));
    if (it != gDev.end()) {
      d = it->second;
      fastDevRemove(d);
      for (auto git = gDev.begin(); git != gDev.end(); ) {
        if (git->second == d) git = gDev.erase(git);
        else ++git;
      }
      for (auto sit = gSwap.begin(); sit != gSwap.end(); ) {
        if (sit->second && sit->second->d == d) {
          liveSwaps.push_back(sit->second);
          sit = gSwap.erase(sit);
        } else {
          ++sit;
        }
      }
      noMoreSwaps = gSwap.empty();
    }
  }
  if (d) {
    /* P0-2 Lifecycle fix: cleanly teardown any live swapchains still owned by this device BEFORE vkDestroyDevice! */
    for (auto& sw : liveSwaps) {
      if (noMoreSwaps && !sw->statusPath.empty()) unlink(sw->statusPath.c_str());
      destroyFgState(d, sw.get());
    }
    liveSwaps.clear();
    if (d->fgMeta.activeSwaps > 0) {
      gFgActive.fetch_sub(d->fgMeta.activeSwaps, std::memory_order_release);
      d->fgMeta.activeSwaps = 0;
    }
    if (d->fgMeta.ringReady || !d->fgMeta.retired.empty()) destroyFgMetaRing(d);
    d->pipeCache.destroy(d->dev, d->pcacheFns(), true);
    d->destroyDevice(dev, pA);
    delete d;
  }
}

extern "C" {
__attribute__((visibility("default")))
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL npufg_GetDeviceProcAddr(VkDevice dev, const char* name) {
  if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)npufg_GetDeviceProcAddr;
  if (!strcmp(name, "vkDestroyDevice")) return (PFN_vkVoidFunction)vl_DestroyDevice;
  if (!strcmp(name, "vkCreateImage")) return (PFN_vkVoidFunction)vl_CreateImage;
  if (!strcmp(name, "vkCmdUpdateBuffer")) return (PFN_vkVoidFunction)vl_CmdUpdateBuffer;
  if (!strcmp(name, "vkCreateSwapchainKHR")) return (PFN_vkVoidFunction)vl_CreateSwapchain;
  if (!strcmp(name, "vkDestroySwapchainKHR")) return (PFN_vkVoidFunction)vl_DestroySwapchain;
  if (!strcmp(name, "vkAcquireNextImageKHR")) return (PFN_vkVoidFunction)vl_AcquireNextImage;
  if (!strcmp(name, "vkQueuePresentKHR")) return (PFN_vkVoidFunction)vl_QueuePresent;
  if (!strcmp(name, "vkQueueSubmit")) return (PFN_vkVoidFunction)vl_QueueSubmit;
  if (!strcmp(name, "vkQueueBindSparse")) return (PFN_vkVoidFunction)vl_QueueBindSparse;
  if (!strcmp(name, "vkQueueWaitIdle")) return (PFN_vkVoidFunction)vl_QueueWaitIdle;
  if (!strcmp(name, "vkDeviceWaitIdle")) return (PFN_vkVoidFunction)vl_DeviceWaitIdle;
  if (!strcmp(name, "vkGetDeviceQueue")) return (PFN_vkVoidFunction)vl_GetDeviceQueue;
  DevData* d = nullptr;
  { std::lock_guard<std::mutex> lk(gMu); d = gDev[dispKey(dev)]; }
  if (!d) return nullptr;
  if (!strcmp(name, "vkAcquireNextImage2KHR")) return d->acquireNextImage2 ? (PFN_vkVoidFunction)vl_AcquireNextImage2 : nullptr;
  if (!strcmp(name, "vkWaitForPresentKHR")) return d->waitForPresent ? (PFN_vkVoidFunction)vl_WaitForPresentKHR : nullptr;
  if (!strcmp(name, "vkWaitForPresent2KHR")) return d->waitForPresent2 ? (PFN_vkVoidFunction)vl_WaitForPresent2KHR : nullptr;
  if (!strcmp(name, "vkSetLatencySleepModeNV")) return d->setLatencySleepModeNV ? (PFN_vkVoidFunction)vl_SetLatencySleepModeNV : nullptr;
  if (!strcmp(name, "vkLatencySleepNV")) return d->latencySleepNV ? (PFN_vkVoidFunction)vl_LatencySleepNV : nullptr;
  if (!strcmp(name, "vkGetDeviceQueue2")) return d->getDeviceQueue2 ? (PFN_vkVoidFunction)vl_GetDeviceQueue2 : nullptr;
  if (!strcmp(name, "vkQueueSubmit2")) return d->queueSubmit2 ? (PFN_vkVoidFunction)vl_QueueSubmit2 : nullptr;
  if (!strcmp(name, "vkQueueSubmit2KHR")) return d->queueSubmit2KHR ? (PFN_vkVoidFunction)vl_QueueSubmit2KHR : nullptr;
  return d->gdpa(dev, name);
}

__attribute__((visibility("default")))
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL npufg_GetInstanceProcAddr(VkInstance inst, const char* name) {
  if (!strcmp(name, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)npufg_GetInstanceProcAddr;
  if (!strcmp(name, "vkCreateInstance")) return (PFN_vkVoidFunction)vl_CreateInstance;
  if (!strcmp(name, "vkDestroyInstance")) return (PFN_vkVoidFunction)vl_DestroyInstance;
  if (!strcmp(name, "vkCreateDevice")) return (PFN_vkVoidFunction)vl_CreateDevice;
  if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)npufg_GetDeviceProcAddr;
  if (!inst) return nullptr;
  InstData* id = nullptr;
  { std::lock_guard<std::mutex> lk(gMu); id = gInst[dispKey(inst)]; }
  return id ? id->gipa(inst, name) : nullptr;
}
}
