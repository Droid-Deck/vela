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
#include "unpack_rgb8_spv.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <unistd.h>
#include <time.h>

static double now_ms() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
#define LOGF(fmt, ...) do { fprintf(stderr, "[VELA_NPUSR] " fmt "\n", ##__VA_ARGS__); fflush(stderr); } while (0)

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
  VkFormat fmt = VK_FORMAT_B8G8R8A8_UNORM;
  uint32_t outW = 0, outH = 0, inW = 0, inH = 0;
  std::vector<VkImage> realImgs;
  std::vector<VkImage> virtImgs;
  std::vector<VkDeviceMemory> virtMems;
  std::vector<VkImageView> virtViews;
  VkImage outTmpImg = VK_NULL_HANDLE;
  VkDeviceMemory outTmpMem = VK_NULL_HANDLE;
  VkImageView outTmpView = VK_NULL_HANDLE;
  VkSampler samp = VK_NULL_HANDLE;

  fsr4npu* npu = nullptr;
  int dmabufFd = -1;
  uint64_t npuTot = 0, npuOff[FSR4NPU_MAXT] = {}, npuBytes[FSR4NPU_MAXT] = {};
  VkBuffer npuBuf = VK_NULL_HANDLE;
  VkDeviceMemory npuMem = VK_NULL_HANDLE;

  VkDescriptorPool dpool = VK_NULL_HANDLE;
  VkDescriptorSetLayout dslPack = VK_NULL_HANDLE, dslUnpack = VK_NULL_HANDLE;
  VkPipelineLayout plPack = VK_NULL_HANDLE, plUnpack = VK_NULL_HANDLE;
  VkPipeline pPack = VK_NULL_HANDLE, pUnpack = VK_NULL_HANDLE;
  std::vector<VkDescriptorSet> dsPack;
  VkDescriptorSet dsUnpack = VK_NULL_HANDLE;

  VkCommandPool cmdPool = VK_NULL_HANDLE;
  VkCommandBuffer cbPack = VK_NULL_HANDLE, cbUnpack = VK_NULL_HANDLE;
  VkFence fencePack = VK_NULL_HANDLE, fenceUnpack = VK_NULL_HANDLE;
  VkSemaphore semDone = VK_NULL_HANDLE;

  uint64_t frames = 0;
  double sumPack = 0, sumNpu = 0, sumUnpack = 0;
  bool active = false;
};

struct DevData {
  VkDevice dev;
  VkPhysicalDevice pdev;
  InstData* id;
  uint32_t qf = 0;
  VkPhysicalDeviceMemoryProperties mp{};
  PFN_vkGetDeviceProcAddr gdpa;
  PFN_vkDestroyDevice destroyDevice;
  PFN_vkCreateSwapchainKHR createSwapchain;
  PFN_vkDestroySwapchainKHR destroySwapchain;
  PFN_vkGetSwapchainImagesKHR getSwapchainImages;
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
  PFN_vkQueueSubmit queueSubmit;
  PFN_vkCreateFence createFence;
  PFN_vkDestroyFence destroyFence;
  PFN_vkWaitForFences waitFences;
  PFN_vkResetFences resetFences;
  PFN_vkCreateSemaphore createSem;
  PFN_vkDestroySemaphore destroySem;
  PFN_vkDeviceWaitIdle devWaitIdle;
};

static std::mutex gMu;
static std::unordered_map<void*, InstData*> gInst;
static std::unordered_map<void*, DevData*> gDev;
static std::unordered_map<VkSwapchainKHR, SwapState*> gSwap;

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

static void destroySwapState(DevData* d, SwapState* s) {
  if (!s) return;
  if (d->devWaitIdle) d->devWaitIdle(d->dev);
  if (s->frames > 0) {
    LOGF("Swapchain closed after %llu NPU-upscaled frames (avg pack=%.2fms npu=%.2fms unpack=%.2fms)",
         (unsigned long long)s->frames, s->sumPack / s->frames, s->sumNpu / s->frames, s->sumUnpack / s->frames);
  }
  if (s->semDone) d->destroySem(d->dev, s->semDone, nullptr);
  if (s->fencePack) d->destroyFence(d->dev, s->fencePack, nullptr);
  if (s->fenceUnpack) d->destroyFence(d->dev, s->fenceUnpack, nullptr);
  if (s->cmdPool) d->destroyCmdPool(d->dev, s->cmdPool, nullptr);
  if (s->pPack) d->destroyPipe(d->dev, s->pPack, nullptr);
  if (s->pUnpack) d->destroyPipe(d->dev, s->pUnpack, nullptr);
  if (s->plPack) d->destroyPl(d->dev, s->plPack, nullptr);
  if (s->plUnpack) d->destroyPl(d->dev, s->plUnpack, nullptr);
  if (s->dslPack) d->destroyDsl(d->dev, s->dslPack, nullptr);
  if (s->dslUnpack) d->destroyDsl(d->dev, s->dslUnpack, nullptr);
  if (s->dpool) d->destroyDescPool(d->dev, s->dpool, nullptr);
  if (s->samp) d->destroySampler(d->dev, s->samp, nullptr);
  if (s->outTmpView) d->destroyImageView(d->dev, s->outTmpView, nullptr);
  if (s->outTmpImg) d->destroyImage(d->dev, s->outTmpImg, nullptr);
  if (s->outTmpMem) d->freeMem(d->dev, s->outTmpMem, nullptr);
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

static bool initSwapNpu(DevData* d, SwapState* s, const VkSwapchainCreateInfoKHR* origCI) {
  const char* sockEnv = getenv("VELA_NPUSR_SOCK");
  bool wantUltra = getenv("VELA_NPUSR_ULTRA") && atoi(getenv("VELA_NPUSR_ULTRA")) != 0;
  std::string sockName, fallbackSock;
  if (sockEnv && sockEnv[0]) sockName = sockEnv;
  else if (s->inW == 1280 && s->inH == 720 && s->outW == 1920 && s->outH == 1080) sockName = "fsr4npud_qsr_m15x_720";
  else if (s->outW == 1920 && s->outH == 1080) {
    sockName = wantUltra ? "fsr4npud_sesr_xl_540" : "fsr4npud_qsr_m2x_540_qat";
    if (wantUltra) fallbackSock = "fsr4npud_qsr_m2x_540_qat";
  } else if (s->outW == 1280 && s->outH == 720) {
    sockName = wantUltra ? "fsr4npud_qsr_l2x_360_qat" : "fsr4npud_qsr_m2x_360_qat";
    if (wantUltra) fallbackSock = "fsr4npud_qsr_m2x_360_qat";
  } else return false;

  fsr4npu_info info{};
  if (fsr4npu_connect(sockName.c_str(), 1500, &s->npu, &info) != 0) {
    if (!fallbackSock.empty() && fsr4npu_connect(fallbackSock.c_str(), 1500, &s->npu, &info) == 0) {
      LOGF("Ultra graph @%s unavailable -> fell back to @%s", sockName.c_str(), fallbackSock.c_str());
      sockName = fallbackSock;
    } else {
      LOGF("Could not connect to @%s -> passthrough", sockName.c_str());
      return false;
    }
  }
  if (fsr4npu_alloc(s->npu, 1, &s->dmabufFd, &s->npuTot, s->npuOff) != 0) {
    LOGF("fsr4npu_alloc failed -> passthrough");
    return false;
  }
  s->npuBytes[0] = info.bytes[0]; s->npuBytes[1] = info.bytes[1];
  uint64_t wantIn = (uint64_t)s->inW * s->inH * 3, wantOut = (uint64_t)s->outW * s->outH * 3;
  if (info.bytes[0] != wantIn || info.bytes[1] != wantOut) {
    LOGF("Graph @%s tensor size mismatch (%llu/%llu vs %llu/%llu)", sockName.c_str(),
         (unsigned long long)info.bytes[0], (unsigned long long)info.bytes[1],
         (unsigned long long)wantIn, (unsigned long long)wantOut);
    return false;
  }

  /* Zero-copy import fsr4npud dma-buf into Adreno Vulkan SSBO */
  VkExternalMemoryBufferCreateInfo emb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &emb, 0, s->npuTot, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
  if (d->createBuffer(d->dev, &bci, nullptr, &s->npuBuf) != VK_SUCCESS) return false;
  VkMemoryRequirements mr{}; d->getBufMemReq(d->dev, s->npuBuf, &mr);
  uint32_t bits = mr.memoryTypeBits;
  if (d->getMemFdProps) {
    VkMemoryFdPropertiesKHR fp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR, nullptr, 0};
    if (d->getMemFdProps(d->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, s->dmabufFd, &fp) == VK_SUCCESS && fp.memoryTypeBits)
      bits &= fp.memoryTypeBits;
  }
  int dupfd = dup(s->dmabufFd);
  VkMemoryDedicatedAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, nullptr, VK_NULL_HANDLE, s->npuBuf};
  VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, &dai, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dupfd};
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp, mr.size > s->npuTot ? mr.size : s->npuTot, findMem(d->mp, bits, 0)};
  if (d->allocMem(d->dev, &mai, nullptr, &s->npuMem) != VK_SUCCESS) { close(dupfd); return false; }
  d->bindBufMem(d->dev, s->npuBuf, s->npuMem, 0);

  /* Create virtual render images (MUTABLE_FORMAT so sRGB swapchains can be sampled as raw UNORM bytes!) */
  uint32_t nImg = (uint32_t)s->realImgs.size();
  VkFormat sampFmt = toUnorm(s->fmt);
  VkImageUsageFlags vUse = origCI->imageUsage | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  s->virtImgs.resize(nImg); s->virtMems.resize(nImg); s->virtViews.resize(nImg);
  for (uint32_t i = 0; i < nImg; i++) {
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, VK_IMAGE_TYPE_2D, s->fmt,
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

  /* Full-res storage output image: use SRGB-matching format if swapchain is SRGB so vkCmdBlitImage copies raw sRGB bytes 1:1 without gamma conversion! */
  VkFormat outImgFmt = (s->fmt == VK_FORMAT_B8G8R8A8_SRGB || s->fmt == VK_FORMAT_R8G8B8A8_SRGB) ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
  VkImageCreateInfo oci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, VK_IMAGE_TYPE_2D, outImgFmt,
                        {s->outW, s->outH, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
  if (d->createImage(d->dev, &oci, nullptr, &s->outTmpImg) != VK_SUCCESS) return false;
  VkMemoryRequirements omr{}; d->getImageMemReq(d->dev, s->outTmpImg, &omr);
  VkMemoryAllocateInfo omai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, omr.size, findMem(d->mp, omr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
  if (d->allocMem(d->dev, &omai, nullptr, &s->outTmpMem) != VK_SUCCESS) return false;
  d->bindImageMem(d->dev, s->outTmpImg, s->outTmpMem, 0);
  VkImageViewCreateInfo oiv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, s->outTmpImg, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
                            {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
  if (d->createImageView(d->dev, &oiv, nullptr, &s->outTmpView) != VK_SUCCESS) return false;

  VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0, VK_FILTER_NEAREST, VK_FILTER_NEAREST,
                          VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                          VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 0, VK_FALSE, 1, VK_FALSE, VK_COMPARE_OP_NEVER, 0, 0, VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, VK_FALSE};
  d->createSampler(d->dev, &sci, nullptr, &s->samp);

  /* Pipelines from embedded SPIR-V */
  VkDescriptorPoolSize dps[] = {
    {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, nImg + 2},
    {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nImg + 4},
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4},
  };
  VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, nImg + 4, 3, dps};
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

  VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
  VkPipelineLayoutCreateInfo pl1{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &s->dslPack, 1, &pcr};
  VkPipelineLayoutCreateInfo pl2{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &s->dslUnpack, 1, &pcr};
  d->createPl(d->dev, &pl1, nullptr, &s->plPack);
  d->createPl(d->dev, &pl2, nullptr, &s->plUnpack);

  VkShaderModule sm1 = VK_NULL_HANDLE, sm2 = VK_NULL_HANDLE;
  VkShaderModuleCreateInfo smci1{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sizeof(pack_rgb8_spv), pack_rgb8_spv};
  VkShaderModuleCreateInfo smci2{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sizeof(unpack_rgb8_spv), unpack_rgb8_spv};
  d->createShaderModule(d->dev, &smci1, nullptr, &sm1);
  d->createShaderModule(d->dev, &smci2, nullptr, &sm2);

  VkComputePipelineCreateInfo cp1{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                                  {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm1, "main", nullptr}, s->plPack, VK_NULL_HANDLE, -1};
  VkComputePipelineCreateInfo cp2{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                                  {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm2, "main", nullptr}, s->plUnpack, VK_NULL_HANDLE, -1};
  d->createCompPipes(d->dev, VK_NULL_HANDLE, 1, &cp1, nullptr, &s->pPack);
  d->createCompPipes(d->dev, VK_NULL_HANDLE, 1, &cp2, nullptr, &s->pUnpack);
  d->destroyShaderModule(d->dev, sm1, nullptr);
  d->destroyShaderModule(d->dev, sm2, nullptr);

  s->dsPack.resize(nImg);
  VkDescriptorBufferInfo dbIn{s->npuBuf, s->npuOff[0], s->npuBytes[0]};
  for (uint32_t i = 0; i < nImg; i++) {
    VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->dpool, 1, &s->dslPack};
    d->allocDs(d->dev, &da, &s->dsPack[i]);
    VkDescriptorImageInfo di{s->samp, s->virtViews[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w[2] = {
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPack[i], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &di, nullptr, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsPack[i], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbIn, nullptr},
    };
    d->updateDs(d->dev, 2, w, 0, nullptr);
  }
  {
    VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s->dpool, 1, &s->dslUnpack};
    d->allocDs(d->dev, &da, &s->dsUnpack);
    VkDescriptorBufferInfo dbOut{s->npuBuf, s->npuOff[1], s->npuBytes[1]};
    VkDescriptorImageInfo diOut{VK_NULL_HANDLE, s->outTmpView, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[2] = {
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsUnpack, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbOut, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s->dsUnpack, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diOut, nullptr, nullptr},
    };
    d->updateDs(d->dev, 2, w, 0, nullptr);
  }

  VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, d->qf};
  d->createCmdPool(d->dev, &cpci, nullptr, &s->cmdPool);
  VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, s->cmdPool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 2};
  VkCommandBuffer cbs[2]; d->allocCb(d->dev, &cbai, cbs);
  s->cbPack = cbs[0]; s->cbUnpack = cbs[1];

  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
  d->createFence(d->dev, &fci, nullptr, &s->fencePack);
  d->createFence(d->dev, &fci, nullptr, &s->fenceUnpack);
  VkSemaphoreCreateInfo smci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, nullptr, 0};
  d->createSem(d->dev, &smci, nullptr, &s->semDone);

  s->active = true;
  LOGF("ACTIVE! Virtual %ux%u -> Hexagon NPU @%s -> Real Swapchain %ux%u (%u images, zero-copy dma-buf)",
       s->inW, s->inH, sockName.c_str(), s->outW, s->outH, nImg);
  return true;
}

/* ---- Intercepted Vulkan Entrypoints ---- */

static void spoofSurfCaps(VkSurfaceCapabilitiesKHR* caps) {
  bool want15x = getenv("VELA_NPUSR_15X") && atoi(getenv("VELA_NPUSR_15X")) != 0;
  if (!getenv("VELA_NPUSR_NO_SPOOF")) {
    if (caps->currentExtent.width == 1920 && caps->currentExtent.height == 1080) {
      caps->currentExtent.width  = want15x ? 1280 : 960;
      caps->currentExtent.height = want15x ? 720  : 540;
      if (caps->minImageExtent.width > caps->currentExtent.width) caps->minImageExtent.width = caps->currentExtent.width;
      if (caps->minImageExtent.height > caps->currentExtent.height) caps->minImageExtent.height = caps->currentExtent.height;
    } else if (caps->currentExtent.width == 1280 && caps->currentExtent.height == 720 && !want15x) {
      caps->currentExtent.width  = 640;
      caps->currentExtent.height = 360;
      if (caps->minImageExtent.width > caps->currentExtent.width) caps->minImageExtent.width = caps->currentExtent.width;
      if (caps->minImageExtent.height > caps->currentExtent.height) caps->minImageExtent.height = caps->currentExtent.height;
    }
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

  VkSwapchainCreateInfoKHR modCI = *pCI;
  bool wantUpscale = false;
  uint32_t inW = pCI->imageExtent.width, inH = pCI->imageExtent.height;
  uint32_t outW = inW, outH = inH;
  bool want15x = getenv("VELA_NPUSR_15X") && atoi(getenv("VELA_NPUSR_15X")) != 0;
  bool surfIs1080 = false;
  if (d->id->getSurfCaps) {
    VkSurfaceCapabilitiesKHR caps{};
    if (d->id->getSurfCaps(d->pdev, pCI->surface, &caps) == VK_SUCCESS &&
        caps.currentExtent.width == 1920 && caps.currentExtent.height == 1080) {
      surfIs1080 = true;
    }
  }
  LOGF("vkCreateSwapchainKHR req %ux%u fmt=%d usage=0x%x (15x=%d surf1080=%d)", inW, inH, (int)pCI->imageFormat, (unsigned)pCI->imageUsage, (int)want15x, (int)surfIs1080);
  if ((inW == 960 && inH == 540) || (inW == 640 && inH == 360)) {
    outW = inW * 2; outH = inH * 2;
    modCI.imageExtent = {outW, outH};
    modCI.imageUsage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    wantUpscale = true;
  } else if (inW == 1280 && inH == 720 && (want15x || surfIs1080)) {
    outW = 1920; outH = 1080;
    modCI.imageExtent = {outW, outH};
    modCI.imageUsage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    wantUpscale = true;
  }

  VkResult r = d->createSwapchain(dev, &modCI, pA, pSC);
  if (r != VK_SUCCESS && wantUpscale) {
    /* Fallback to original createInfo if surface rejected 2x extent */
    wantUpscale = false;
    r = d->createSwapchain(dev, pCI, pA, pSC);
  }
  if (r == VK_SUCCESS && wantUpscale) {
    SwapState* s = new SwapState();
    s->sc = *pSC; s->fmt = pCI->imageFormat; s->inW = inW; s->inH = inH; s->outW = outW; s->outH = outH;
    uint32_t cnt = 0; d->getSwapchainImages(dev, *pSC, &cnt, nullptr);
    s->realImgs.resize(cnt); d->getSwapchainImages(dev, *pSC, &cnt, s->realImgs.data());
    if (!initSwapNpu(d, s, pCI)) {
      destroySwapState(d, s);
    } else {
      std::lock_guard<std::mutex> lk(gMu);
      gSwap[*pSC] = s;
    }
  }
  return r;
}

static VKAPI_ATTR void VKAPI_CALL vl_DestroySwapchain(VkDevice dev, VkSwapchainKHR sc, const VkAllocationCallbacks* pA) {
  DevData* d = nullptr; SwapState* s = nullptr;
  { std::lock_guard<std::mutex> lk(gMu); d = gDev[dispKey(dev)]; auto it = gSwap.find(sc); if (it != gSwap.end()) { s = it->second; gSwap.erase(it); } }
  if (s) destroySwapState(d, s);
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

static VKAPI_ATTR VkResult VKAPI_CALL vl_QueuePresent(VkQueue q, const VkPresentInfoKHR* pPI) {
  DevData* d = nullptr; SwapState* s = nullptr;
  {
    std::lock_guard<std::mutex> lk(gMu);
    d = gDev[dispKey(q)];
    if (pPI->swapchainCount >= 1) {
      auto it = gSwap.find(pPI->pSwapchains[0]);
      if (it != gSwap.end()) s = it->second;
    }
  }
  if (!s || !s->active || pPI->swapchainCount != 1) return d->queuePresent(q, pPI);

  uint32_t idx = pPI->pImageIndices[0];
  VkImage vImg = s->virtImgs[idx];
  VkImage rImg = s->realImgs[idx];

  /* Pass 1: GPU pack virtual half-res image -> fsr4npud dma-buf input */
  double t0 = now_ms();
  d->resetFences(d->dev, 1, &s->fencePack);
  d->resetCb(s->cbPack, 0);
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
  d->beginCb(s->cbPack, &bi);
  imgBar(d, s->cbPack, vImg, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  d->cmdBindPipe(s->cbPack, VK_PIPELINE_BIND_POINT_COMPUTE, s->pPack);
  d->cmdBindDs(s->cbPack, VK_PIPELINE_BIND_POINT_COMPUTE, s->plPack, 0, 1, &s->dsPack[idx], 0, nullptr);
  int pc1[2] = {(int)s->inW, (int)s->inH};
  d->cmdPushConst(s->cbPack, s->plPack, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc1);
  d->cmdDispatch(s->cbPack, (s->inW / 4 + 15) / 16, (s->inH + 15) / 16, 1);
  VkBufferMemoryBarrier bb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                           s->npuBuf, s->npuOff[0], s->npuBytes[0]};
  d->cmdBarrier(s->cbPack, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &bb, 0, nullptr);
  imgBar(d, s->cbPack, vImg, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
         VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
  d->endCb(s->cbPack);

  std::vector<VkPipelineStageFlags> wStages(pPI->waitSemaphoreCount, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  VkSubmitInfo si1{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, pPI->waitSemaphoreCount, pPI->pWaitSemaphores,
                   wStages.empty() ? nullptr : wStages.data(), 1, &s->cbPack, 0, nullptr};
  d->queueSubmit(q, 1, &si1, s->fencePack);
  d->waitFences(d->dev, 1, &s->fencePack, VK_TRUE, 1000000000ULL);
  double t1 = now_ms();

  /* Pass 2: Hexagon NPU QuickSRNet 2x! */
  fsr4npu_stats nst{};
  fsr4npu_run(s->npu, -1, 1000, &nst);
  double t2 = now_ms();

  /* Pass 3: GPU unpack NPU output -> outTmpImg -> blit to real 1080p/720p swapchain */
  d->resetFences(d->dev, 1, &s->fenceUnpack);
  d->resetCb(s->cbUnpack, 0);
  d->beginCb(s->cbUnpack, &bi);
  imgBar(d, s->cbUnpack, s->outTmpImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
         0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  d->cmdBindPipe(s->cbUnpack, VK_PIPELINE_BIND_POINT_COMPUTE, s->pUnpack);
  d->cmdBindDs(s->cbUnpack, VK_PIPELINE_BIND_POINT_COMPUTE, s->plUnpack, 0, 1, &s->dsUnpack, 0, nullptr);
  int pc2[2] = {(int)s->outW, (int)s->outH};
  d->cmdPushConst(s->cbUnpack, s->plUnpack, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc2);
  d->cmdDispatch(s->cbUnpack, (s->outW / 4 + 15) / 16, (s->outH + 15) / 16, 1);

  imgBar(d, s->cbUnpack, s->outTmpImg, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
  imgBar(d, s->cbUnpack, rImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
  VkImageBlit blit{};
  blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  blit.srcOffsets[1] = {(int32_t)s->outW, (int32_t)s->outH, 1};
  blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  blit.dstOffsets[1] = {(int32_t)s->outW, (int32_t)s->outH, 1};
  d->cmdBlitImage(s->cbUnpack, s->outTmpImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
  imgBar(d, s->cbUnpack, rImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
         VK_ACCESS_TRANSFER_WRITE_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
  d->endCb(s->cbUnpack);

  VkSubmitInfo si2{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &s->cbUnpack, 1, &s->semDone};
  d->queueSubmit(q, 1, &si2, s->fenceUnpack);
  d->waitFences(d->dev, 1, &s->fenceUnpack, VK_TRUE, 1000000000ULL);
  double t3 = now_ms();

  s->frames++; s->sumPack += (t1 - t0); s->sumNpu += nst.exec_ns / 1e6; s->sumUnpack += (t3 - t2);
  if (s->frames % 300 == 0) {
    LOGF("%llu frames: avg pack=%.2fms npu=%.2fms unpack+blit=%.2fms",
         (unsigned long long)s->frames, s->sumPack / s->frames, s->sumNpu / s->frames, s->sumUnpack / s->frames);
  }

  VkPresentInfoKHR pi = *pPI;
  pi.waitSemaphoreCount = 1;
  pi.pWaitSemaphores = &s->semDone;
  return d->queuePresent(q, &pi);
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
  VkDeviceCreateInfo modCI = *pCI;
  modCI.enabledExtensionCount = (uint32_t)exts.size();
  modCI.ppEnabledExtensionNames = exts.data();

  auto createDev = (PFN_vkCreateDevice)gipa(VK_NULL_HANDLE, "vkCreateDevice");
  VkResult r = createDev(pdev, &modCI, pA, pD);
  if (r != VK_SUCCESS) r = createDev(pdev, pCI, pA, pD);
  if (r != VK_SUCCESS) return r;

  auto* d = new DevData{};
  d->dev = *pD; d->pdev = pdev; d->gdpa = gdpa;
  { std::lock_guard<std::mutex> lk(gMu); d->id = gInst[dispKey(pdev)]; }
  d->id->getPhysMemProps(pdev, &d->mp);
  d->qf = pCI->queueCreateInfoCount ? pCI->pQueueCreateInfos[0].queueFamilyIndex : 0;

#define LD(f, n) d->f = (decltype(d->f))gdpa(*pD, n)
  LD(destroyDevice, "vkDestroyDevice");
  LD(createSwapchain, "vkCreateSwapchainKHR");
  LD(destroySwapchain, "vkDestroySwapchainKHR");
  LD(getSwapchainImages, "vkGetSwapchainImagesKHR");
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
  LD(cmdDispatch, "vkCmdDispatch"); LD(cmdBlitImage, "vkCmdBlitImage");
  LD(queueSubmit, "vkQueueSubmit");
  LD(createFence, "vkCreateFence"); LD(destroyFence, "vkDestroyFence");
  LD(waitFences, "vkWaitForFences"); LD(resetFences, "vkResetFences");
  LD(createSem, "vkCreateSemaphore"); LD(destroySem, "vkDestroySemaphore");
  LD(devWaitIdle, "vkDeviceWaitIdle");
#undef LD

  std::lock_guard<std::mutex> lk(gMu);
  gDev[dispKey(*pD)] = d;
  return VK_SUCCESS;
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
  if (!strcmp(name, "vkQueuePresentKHR")) return (PFN_vkVoidFunction)vl_QueuePresent;
  DevData* d = nullptr;
  { std::lock_guard<std::mutex> lk(gMu); d = gDev[dispKey(dev)]; }
  return d ? d->gdpa(dev, name) : nullptr;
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
