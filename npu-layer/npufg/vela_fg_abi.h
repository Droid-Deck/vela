#pragma once
#include <stdint.h>

/* Shared 256-byte metadata command tunneled via core Vulkan 1.0 vkCmdUpdateBuffer
 * from Vela FSR4/DittoSR provider (PE under Wine/Proton) to native ARM64
 * libVkLayer_VELA_npufg.so. Harmless 256-byte scratch write when layer is absent. */

#define VELA_FG_MAGIC_META 0x314D4746414C4556ull /* "VELAFGM1" */
#define VELA_FG_ABI_VER    1u

enum VelaFgOp {
  VELA_FG_OP_MOTION  = 1u,
  VELA_FG_OP_HUDLESS = 2u,
};

enum VelaFgFlags {
  VELA_FG_F_DEPTH_INVERTED = 1u << 0, /* 1.0 = near, 0.0 = far */
  VELA_FG_F_DISPLAY_RES_MV = 1u << 1, /* MV at display res rather than render res */
  VELA_FG_F_JITTERED_MV    = 1u << 2,
  VELA_FG_F_FLIP_Y         = 1u << 3,
  VELA_FG_F_RESET          = 1u << 4, /* camera cut / history reset */
  VELA_FG_F_HDR_PQ         = 1u << 5,
  VELA_FG_F_HDR_SCRGB      = 1u << 6,
  VELA_FG_F_MV_NORM_UV     = 1u << 7, /* mvScale converts raw MV directly to UV delta (prev - curr) */
  VELA_FG_F_DELAYED_1FRAME = 1u << 8, /* Upscaler outputs Frame N-1 color while emitting Frame N MV/Depth (FSR 4 Exact / ANF Late) */
};

typedef struct VelaFgMetaCmd {
  uint64_t magic;        /* VELA_FG_MAGIC_META ("VELAFGM1") */
  uint32_t ver;          /* VELA_FG_ABI_VER (1) */
  uint32_t op;           /* VELA_FG_OP_MOTION | VELA_FG_OP_HUDLESS */
  uint32_t flags;        /* VelaFgFlags bitmask */
  uint32_t seq;          /* monotonically increasing dispatch seq */
  uint64_t mvImage;      /* raw VkImage handle (non-dispatchable) */
  uint64_t depthImage;   /* raw VkImage handle (non-dispatchable) */
  uint64_t hudlessImage; /* raw VkImage handle (optional, 0 if absent) */
  uint64_t uiImage;      /* raw VkImage handle (optional, 0 if absent) */
  uint32_t mvFormat;     /* VkFormat */
  uint32_t depthFormat;  /* VkFormat */
  uint32_t mvW, mvH;     /* MV image extent */
  uint32_t depthW, depthH; /* Depth image extent */
  uint32_t renderW, renderH; /* active render rect inside MV/Depth */
  uint32_t displayW, displayH; /* target display extent */
  uint32_t mvLayout;     /* VkImageLayout at emit time */
  uint32_t depthLayout;  /* VkImageLayout at emit time */
  float    mvScaleX;     /* multiply raw MV.x -> UV delta (F_MV_NORM_UV) or px delta */
  float    mvScaleY;     /* multiply raw MV.y -> UV delta (F_MV_NORM_UV) or px delta */
  float    jitterX;
  float    jitterY;
  uint32_t hudlessFormat;
  uint32_t hudlessLayout;
  uint32_t hudlessW, hudlessH;
  uint32_t reserved[30];
} VelaFgMetaCmd;

#ifdef __cplusplus
static_assert(sizeof(VelaFgMetaCmd) == 256, "VelaFgMetaCmd must be 256 bytes");
#endif
