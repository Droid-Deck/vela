#!/usr/bin/env python3
"""Generate Standard FSR 4 prepass pl_v2_{p,u}.comp from q1mkb_{p,u}.comp exact weights:
- local_size_x = 128 + pre_wg (0% wasted odd-Y WGs, 0% dead threads, 0 QuadSwap!)
- Exact log-domain 2x2 render-color Gaussian with named f16vec3 3x3 block dedup (4..9 fetches vs 16)
- Exact 3x3 depth-dilated MV with per-block MV dedup
- 5-tap HW-bilinear Catmull-Rom history reprojection (cr5, hoisted gInvOut) + exact recurrent bilinear
- Uniform gSameExp fast path (skips 24 exp2/log2 per thread when exposure unchanged)
- Packed f16vec2 baked 16x28 matmul + 128-bit uvec4 coalesced X0 & HTP DMA-BUF stores (with X0 flag)
"""
import re, struct, pathlib, numpy as np

ROOT = pathlib.Path(r"C:\src\ext\fsr4r\PUB\r0101\provider\spirv-sources\fast")

def u32_to_f32(h):
    return struct.unpack("<f", struct.pack("<I", int(h, 16)))[0]

def parse_q1mkb_weights(path: pathlib.Path):
    txt = path.read_text()
    blocks = re.findall(
        r'vec2 a = vec2\(uintBitsToFloat\(0x([0-9a-f]+)u\), uintBitsToFloat\(0x([0-9a-f]+)u\)\); '
        r'vec2 b = vec2\(uintBitsToFloat\(0x([0-9a-f]+)u\), uintBitsToFloat\(0x([0-9a-f]+)u\)\); '
        r'vec2 cc = vec2\(uintBitsToFloat\(0x([0-9a-f]+)u\), uintBitsToFloat\(0x([0-9a-f]+)u\)\); '
        r'vec2 d = vec2\(uintBitsToFloat\(0x([0-9a-f]+)u\), uintBitsToFloat\(0x([0-9a-f]+)u\)\);',
        txt
    )
    assert len(blocks) == 64, f"Expected 64 weight blocks in {path}, got {len(blocks)}"
    rows = []
    for r in range(16):
        w = []
        for k in range(4):
            vals = [u32_to_f32(h) for h in blocks[r * 4 + k]]
            w.extend(vals[:7])
        rows.append(w)
    return rows

def emit_pl_v2(rows, out_path: pathlib.Path):
    hdr = r"""#version 450
// Derived from AMD FidelityFX SDK shaders (MIT); see ../amd/NOTICE.md. Modifications: GPL-3.0.
// pl_v2: Standard FSR 4 prepass (exact log-domain 2x2 Gaussian + exact 3x3 depth-dilated MV +
// 5-tap Catmull-Rom history reprojection + gSameExp fast path + local_size_x=128 pre_wg +
// baked f16vec2 16x28 matmul + uvec4 coalesced X0 & HTP stores).
#if defined(GL_AMD_gpu_shader_half_float)
#extension GL_AMD_gpu_shader_half_float : require
#elif defined(GL_EXT_shader_explicit_arithmetic_types_float16)
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#else
#error No extension available for FP16.
#endif
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_samplerless_texture_functions : require
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, buffer_reference_align = 16, std430) readonly buffer CBVf { vec4 value[4096]; };
layout(buffer_reference, buffer_reference_align = 16, std430) readonly buffer CBVu { uvec4 value[4096]; };
layout(buffer_reference, buffer_reference_align = 16, std430) writeonly buffer HtpOut { uvec4 value[]; };

layout(set = 2, binding = 0, std430) restrict readonly buffer BiasBuf { uvec4 value[]; } gBias[];
layout(set = 2, binding = 0, std430) writeonly buffer X0Buf { uvec4 value[]; } gX0[];

layout(push_constant, std430) uniform RootConstants
{
    uvec2 cbAddr;
    uint uavBase;
    uint srvBase;
    uvec2 htpAddr;
} pc;

layout(set = 1, binding = 1) uniform texture2D gTex32[];
layout(set = 1, binding = 1) uniform mediump texture2D gTex16[];
layout(set = 3, binding = 0) uniform sampler gSamp;
layout(set = 1, binding = 1) uniform writeonly mediump image2D gImg16[];

vec4 cb0, cb1, cb2, cb5f;
uvec4 cb4u, cb5u;
float gScale150, gCurExp, gPrevExp;
bool gSameExp;
vec2 gInvOut;
int gRwMax, gRhMax;

const float kLogScale = 0.08137547969818115234375;
const float kExpScale = 12.28870391845703125;
const float kInv150   = 0.006666666828095912933349609375;
const float kGaussK   = -3.2654933929443359375;

f16vec3 loadRenderLog(int x, int y)
{
    vec3 raw = texelFetch(gTex32[pc.srvBase + 3u], ivec2(x, y), 0).xyz;
    return f16vec3(max(log2(raw * gScale150 + 1.0) * kLogScale, vec3(0.0)));
}

ivec2 dilateDepth3x3(float fx, float fy, float s116, float s118)
{
    int rcX = clamp(int(roundEven(s116 + cb1.x * fx)), 0, gRwMax);
    int rcY = clamp(int(roundEven(s118 + cb1.y * fy)), 0, gRhMax);
    int rmX = clamp(int(roundEven(s116 + cb1.x * (fx - 1.0))), 0, gRwMax);
    int rpX = clamp(int(roundEven(s116 + cb1.x * (fx + 1.0))), 0, gRwMax);
    int rmY = clamp(int(roundEven(s118 + cb1.y * (fy - 1.0))), 0, gRhMax);
    int rpY = clamp(int(roundEven(s118 + cb1.y * (fy + 1.0))), 0, gRhMax);

    uint tDep = pc.srvBase + 2u;
    float d00 = texelFetch(gTex32[tDep], ivec2(rmX, rmY), 0).x;
    float d20 = texelFetch(gTex32[tDep], ivec2(rpX, rmY), 0).x;
    float d02 = texelFetch(gTex32[tDep], ivec2(rmX, rpY), 0).x;
    float d22 = texelFetch(gTex32[tDep], ivec2(rpX, rpY), 0).x;

    // Fast 4-corner check when center lies on the corner grid (exact match to AMD pl/d)
    if ((rcX == rmX || rcX == rpX) && (rcY == rmY || rcY == rpY))
    {
        float bestD = (rcX == rmX) ? (rcY == rmY ? d00 : d02) : (rcY == rmY ? d20 : d22);
        int bx = rcX, by = rcY;
        if (d00 > bestD) { bestD = d00; bx = rmX; by = rmY; }
        if (d02 > bestD) { bestD = d02; bx = rmX; by = rpY; }
        if (d20 > bestD) { bestD = d20; bx = rpX; by = rmY; }
        if (d22 > bestD) { bx = rpX; by = rpY; }
        return ivec2(bx, by);
    }

    float bestD = texelFetch(gTex32[tDep], ivec2(rcX, rcY), 0).x;
    int bx = rcX, by = rcY;
    float d01 = texelFetch(gTex32[tDep], ivec2(rmX, rcY), 0).x;
    float d10 = texelFetch(gTex32[tDep], ivec2(rcX, rmY), 0).x;
    float d12 = texelFetch(gTex32[tDep], ivec2(rcX, rpY), 0).x;
    float d21 = texelFetch(gTex32[tDep], ivec2(rpX, rcY), 0).x;

    if (d00 > bestD) { bestD = d00; bx = rmX; by = rmY; }
    if (d01 > bestD) { bestD = d01; bx = rmX; by = rcY; }
    if (d02 > bestD) { bestD = d02; bx = rmX; by = rpY; }
    if (d10 > bestD) { bestD = d10; bx = rcX; by = rmY; }
    if (d12 > bestD) { bestD = d12; bx = rcX; by = rpY; }
    if (d20 > bestD) { bestD = d20; bx = rpX; by = rmY; }
    if (d21 > bestD) { bestD = d21; bx = rpX; by = rcY; }
    if (d22 > bestD) { bx = rpX; by = rpY; }
    return ivec2(bx, by);
}

void mvpart(ivec2 mp, out bool valid, out float mvx, out float mvy)
{
    vec2 mv = texelFetch(gTex32[pc.srvBase + 1u], mp, 0).xy * cb2.xy;
    bool bad = isnan(mv.x) || isnan(mv.y) || isinf(mv.x) || isinf(mv.y) || (mv.x > 1000000.0) || (mv.y > 1000000.0);
    valid = !bad;
    mvx = bad ? 0.0 : mv.x;
    mvy = bad ? 0.0 : mv.y;
}

vec3 sampleHistoryCR5(float px, float py)
{
    vec2 p = vec2(px, py);
    vec2 tc = floor(p - 0.5) + 0.5;
    vec2 f  = p - tc;
    vec2 f2 = f * f;
    vec2 f3 = f2 * f;

    vec2 w0  = -0.5 * f3 + f2 - 0.5 * f;
    vec2 w1  =  1.5 * f3 - 2.5 * f2 + 1.0;
    vec2 w2  = -1.5 * f3 + 2.0 * f2 + 0.5 * f;
    vec2 w3  =  0.5 * f3 - 0.5 * f2;
    vec2 w12 = w1 + w2;

    vec2 tc0  = (tc - 1.0) * gInvOut;
    vec2 tc12 = (tc + w2 / w12) * gInvOut;
    vec2 tc3  = (tc + 2.0) * gInvOut;

    vec3 c0 = vec3(f16vec3(textureLod(sampler2D(gTex16[pc.srvBase], gSamp), vec2(tc12.x, tc0.y),  0.0).xyz));
    vec3 c1 = vec3(f16vec3(textureLod(sampler2D(gTex16[pc.srvBase], gSamp), vec2(tc0.x,  tc12.y), 0.0).xyz));
    vec3 c2 = vec3(f16vec3(textureLod(sampler2D(gTex16[pc.srvBase], gSamp), vec2(tc12.x, tc12.y), 0.0).xyz));
    vec3 c3 = vec3(f16vec3(textureLod(sampler2D(gTex16[pc.srvBase], gSamp), vec2(tc3.x,  tc12.y), 0.0).xyz));
    vec3 c4 = vec3(f16vec3(textureLod(sampler2D(gTex16[pc.srvBase], gSamp), vec2(tc12.x, tc3.y),  0.0).xyz));

    float wt0 = w12.x * w0.y;
    float wt1 = w0.x  * w12.y;
    float wt2 = w12.x * w12.y;
    float wt3 = w3.x  * w12.y;
    float wt4 = w12.x * w3.y;
    return (c0 * wt0 + c1 * wt1 + c2 * wt2 + c3 * wt3 + c4 * wt4) / (wt0 + wt1 + wt2 + wt3 + wt4);
}

void frontpix(uint px, uint py, float sx, float sy, int ix0, int iy0,
              f16vec3 lc00, f16vec3 lc10, f16vec3 lc01, f16vec3 lc11,
              bool mvValid, float mvx, float mvy,
              out f16vec4 fA, out f16vec3 fB)
{
    float dx0 = abs(float(ix0) - sx) * cb0.z;
    float dx1 = abs(float(ix0 + 1) - sx) * cb0.z;
    float dy0 = abs(float(iy0) - sy) * cb0.w;
    float dy1 = abs(float(iy0 + 1) - sy) * cb0.w;

    float wx0 = exp2((dx0 * dx0) * kGaussK);
    float wx1 = exp2((dx1 * dx1) * kGaussK);
    float wy0 = exp2((dy0 * dy0) * kGaussK);
    float wy1 = exp2((dy1 * dy1) * kGaussK);

    float w00 = wy0 * wx0;
    float w10 = wy0 * wx1;
    float w01 = wy1 * wx0;
    float w11 = wy1 * wx1;
    float invSum = 1.0 / ((w00 + w10) + (w01 + w11));

    vec3 curLog = (vec3(lc00) * w00 + vec3(lc10) * w10 + vec3(lc01) * w01 + vec3(lc11) * w11) * invSum;
    float maxW = max(max(w00, w10), max(w01, w11)) * 0.100000001490116119384765625;

    bool isReset = (cb4u.z != 0u);
    vec3 fbLog = isReset ? curLog : vec3(0.0);
    vec3 repLog = fbLog;
    vec4 recVal = vec4(0.0);

    if (mvValid && !isReset)
    {
        float rx = ((abs(mvx) <= (cb0.x * 0.03125)) ? 0.0 : mvx) * float(cb4u.x) + float(px);
        float ry = ((abs(mvy) <= (cb0.y * 0.03125)) ? 0.0 : mvy) * float(cb4u.y) + float(py);
        vec3 hLog = fbLog;
        if (rx >= 0.0 && rx <= float(cb4u.x - 1u) && ry >= 0.0 && ry <= float(cb4u.y - 1u))
        {
            float pHx = rx + 0.5;
            float pHy = ry + 0.5;
            hLog = sampleHistoryCR5(pHx, pHy);
            recVal = vec4(f16vec4(textureLod(sampler2D(gTex16[pc.srvBase + 4u], gSamp), vec2(pHx, pHy) * gInvOut, 0.0)));
        }
        vec3 adjLog;
        if (gSameExp)
        {
            adjLog = max(hLog, vec3(0.0));
        }
        else
        {
            vec3 lin = max((exp2(max(hLog, vec3(0.0)) * kExpScale) - 1.0) * kInv150, vec3(0.0));
            adjLog = max(log2((lin / gPrevExp) * gScale150 + 1.0) * kLogScale, vec3(0.0));
        }
        repLog = adjLog * (1.0 - maxW) + curLog * maxW;
    }

    imageStore(gImg16[pc.uavBase + 3u], ivec2(px, py), vec4(f16vec4(float16_t(repLog.x), float16_t(repLog.y), float16_t(repLog.z), float16_t(repLog.x))));

    float lumC = curLog.x * 0.2125999927520751953125 + curLog.y * 0.715200006961822509765625 + curLog.z * 0.072200000286102294921875;
    float lumR = repLog.x * 0.2125999927520751953125 + repLog.y * 0.715200006961822509765625 + repLog.z * 0.072200000286102294921875;
    float cb = ((curLog.z - lumC) - (repLog.z - lumR)) * 0.538909256458282470703125;
    float cr = ((curLog.x - lumC) - (repLog.x - lumR)) * 0.635001242160797119140625;

    float16_t o0 = float16_t(lumC) * float16_t(2.0) - float16_t(1.0);
    float16_t o1 = float16_t(lumR) * float16_t(2.0) - float16_t(1.0);
    float16_t o2 = float16_t(sqrt(cr * cr + cb * cb + 9.9999999747524270787835121154785e-07));
    float16_t o3 = float16_t(recVal.x) * float16_t(2.0) - float16_t(1.0);
    float16_t o4 = float16_t(recVal.y) * float16_t(2.0) - float16_t(1.0);
    float16_t o5 = float16_t(recVal.z) * float16_t(2.0) - float16_t(1.0);
    float16_t o6 = float16_t(recVal.w) * float16_t(2.0) - float16_t(1.0);
    fA = f16vec4(o0, o1, o2, o3);
    fB = f16vec3(o4, o5, o6);
}

void main()
{
    cb0  = CBVf(pc.cbAddr).value[0u];
    cb1  = CBVf(pc.cbAddr).value[1u];
    cb2  = CBVf(pc.cbAddr).value[2u];
    cb5f = CBVf(pc.cbAddr).value[5u];
    cb4u = CBVu(pc.cbAddr).value[4u];
    cb5u = CBVu(pc.cbAddr).value[5u];

    uint wy = gl_WorkGroupID.y << 1u;
    uint qx = gl_LocalInvocationID.x & 7u;
    uint qy = gl_LocalInvocationID.x >> 3u;
    uint x0 = (gl_WorkGroupID.x << 4u) + (qx << 1u);
    uint y0 = (wy << 4u) + (qy << 1u);
    uint ex = cb4u.x & 4294967294u;
    uint ey = cb4u.y & 4294967294u;
    if (x0 >= ex || y0 >= ey) return;

    float fpE0 = texelFetch(gTex32[pc.srvBase + 17u], ivec2(0, 0), 0).x;
    float fpE1 = texelFetch(gTex32[pc.srvBase + 17u], ivec2(1, 0), 0).x;
    gCurExp = fpE0 / cb5f.y;
    gPrevExp = fpE1 / cb5f.z;
    gScale150 = gCurExp * 150.0;
    gSameExp = abs(gCurExp - gPrevExp) <= (1e-6 * max(abs(gCurExp), 1e-6));
    gInvOut = vec2(1.0 / cb2.z, 1.0 / cb2.w);
    gRwMax = int(cb4u.w - 1u);
    gRhMax = int(cb5u.x - 1u);

    // 2x2-block render-color log patch dedup (4..9 texelFetch instead of 16!)
    float s116 = cb1.x * 0.5 - 0.5;
    float s118 = cb1.y * 0.5 - 0.5;
    float fx0 = float(x0), fy0 = float(y0);
    float sx0 = s116 + cb1.x * fx0 + cb1.z;
    float sx1 = sx0 + cb1.x;
    float sy0 = s118 + cb1.y * fy0 + cb1.w;
    float sy1 = sy0 + cb1.y;

    int ix0 = int(floor(sx0));
    int ix1 = int(floor(sx1));
    int iy0 = int(floor(sy0));
    int iy1 = int(floor(sy1));
    bool shiftX = (ix1 != ix0);
    bool shiftY = (iy1 != iy0);

    int rx0 = clamp(ix0,     0, gRwMax);
    int rx1 = clamp(ix0 + 1, 0, gRwMax);
    int rx2 = clamp(ix1 + 1, 0, gRwMax);
    int ry0 = clamp(iy0,     0, gRhMax);
    int ry1 = clamp(iy0 + 1, 0, gRhMax);
    int ry2 = clamp(iy1 + 1, 0, gRhMax);

    f16vec3 c00 = loadRenderLog(rx0, ry0);
    f16vec3 c10 = loadRenderLog(rx1, ry0);
    f16vec3 c01 = loadRenderLog(rx0, ry1);
    f16vec3 c11 = loadRenderLog(rx1, ry1);
    f16vec3 c20 = c10, c21 = c11;
    if (shiftX)
    {
        c20 = loadRenderLog(rx2, ry0);
        c21 = loadRenderLog(rx2, ry1);
    }
    f16vec3 c02 = c01, c12 = c11, c22 = c21;
    if (shiftY)
    {
        c02 = loadRenderLog(rx0, ry2);
        c12 = loadRenderLog(rx1, ry2);
        if (shiftX) c22 = loadRenderLog(rx2, ry2);
    }

    // Exact 3x3 depth-dilated MV with per-block MV dedup
    ivec2 mp0 = dilateDepth3x3(fx0,       fy0,       s116, s118);
    ivec2 mp1 = dilateDepth3x3(fx0 + 1.0, fy0,       s116, s118);
    ivec2 mp2 = dilateDepth3x3(fx0,       fy0 + 1.0, s116, s118);
    ivec2 mp3 = dilateDepth3x3(fx0 + 1.0, fy0 + 1.0, s116, s118);

    bool mvV0, mvV1, mvV2, mvV3;
    float mvX0, mvY0, mvX1, mvY1, mvX2, mvY2, mvX3, mvY3;
    mvpart(mp0, mvV0, mvX0, mvY0);
    if (mp1 == mp0) { mvV1 = mvV0; mvX1 = mvX0; mvY1 = mvY0; } else mvpart(mp1, mvV1, mvX1, mvY1);
    if (mp2 == mp0) { mvV2 = mvV0; mvX2 = mvX0; mvY2 = mvY0; } else if (mp2 == mp1) { mvV2 = mvV1; mvX2 = mvX1; mvY2 = mvY1; } else mvpart(mp2, mvV2, mvX2, mvY2);
    if (mp3 == mp0) { mvV3 = mvV0; mvX3 = mvX0; mvY3 = mvY0; } else if (mp3 == mp1) { mvV3 = mvV1; mvX3 = mvX1; mvY3 = mvY1; } else if (mp3 == mp2) { mvV3 = mvV2; mvX3 = mvX2; mvY3 = mvY2; } else mvpart(mp3, mvV3, mvX3, mvY3);

    f16vec4 f0A, f1A, f2A, f3A;
    f16vec3 f0B, f1B, f2B, f3B;
    frontpix(x0,      y0,      sx0, sy0, ix0, iy0, c00, c10, c01, c11, mvV0, mvX0, mvY0, f0A, f0B);
    frontpix(x0 + 1u, y0,      sx1, sy0, ix1, iy0,
             shiftX ? c10 : c00, shiftX ? c20 : c10, shiftX ? c11 : c01, shiftX ? c21 : c11,
             mvV1, mvX1, mvY1, f1A, f1B);
    frontpix(x0,      y0 + 1u, sx0, sy1, ix0, iy1,
             shiftY ? c01 : c00, shiftY ? c11 : c10, shiftY ? c02 : c01, shiftY ? c12 : c11,
             mvV2, mvX2, mvY2, f2A, f2B);
    frontpix(x0 + 1u, y0 + 1u, sx1, sy1, ix1, iy1,
             shiftY ? (shiftX ? c11 : c01) : (shiftX ? c10 : c00),
             shiftY ? (shiftX ? c21 : c11) : (shiftX ? c20 : c10),
             shiftY ? (shiftX ? c12 : c02) : (shiftX ? c11 : c01),
             shiftY ? (shiftX ? c22 : c12) : (shiftX ? c21 : c11),
             mvV3, mvX3, mvY3, f3A, f3B);

    f16vec2 x00 = f0A.xy, x01 = f0A.zw, x02 = f0B.xy, x03 = f16vec2(f0B.z, f1A.x);
    f16vec2 x04 = f1A.yz, x05 = f16vec2(f1A.w, f1B.x), x06 = f1B.yz;
    f16vec2 x07 = f2A.xy, x08 = f2A.zw, x09 = f2B.xy, x10 = f16vec2(f2B.z, f3A.x);
    f16vec2 x11 = f3A.yz, x12 = f16vec2(f3A.w, f3B.x), x13 = f3B.yz;

    uint jw = pc.srvBase + 18u;
    uint jo = pc.uavBase + 11u;
    vec4 b0 = uintBitsToFloat(gBias[jw].value[64u]);
    vec4 b1 = uintBitsToFloat(gBias[jw].value[65u]);
    vec4 b2 = uintBitsToFloat(gBias[jw].value[66u]);
    vec4 b3 = uintBitsToFloat(gBias[jw].value[67u]);
"""
    lines = [hdr]
    for r in range(16):
        w = rows[r]
        g, c = r // 4, r % 4
        lines.append(f"    float t{g}{c}; {{ f16vec2 acc = f16vec2(0.0);")
        for k in range(14):
            w0 = float(np.float16(w[k * 2]))
            w1 = float(np.float16(w[k * 2 + 1]))
            lines.append(f"        acc = fma(f16vec2(float16_t({w0!r}), float16_t({w1!r})), x{k:02d}, acc);")
        lines.append(f"        t{g}{c} = float(acc.x) + float(acc.y); }}")

    tail = r"""
    uint pk0 = pack32(u8vec4(i8vec4(clamp(ivec4(roundEven((vec4(t00, t01, t02, t03) + b0) * 64.0)), ivec4(-128), ivec4(127)))));
    uint pk1 = pack32(u8vec4(i8vec4(clamp(ivec4(roundEven((vec4(t10, t11, t12, t13) + b1) * 64.0)), ivec4(-128), ivec4(127)))));
    uint pk2 = pack32(u8vec4(i8vec4(clamp(ivec4(roundEven((vec4(t20, t21, t22, t23) + b2) * 64.0)), ivec4(-128), ivec4(127)))));
    uint pk3 = pack32(u8vec4(i8vec4(clamp(ivec4(roundEven((vec4(t30, t31, t32, t33) + b3) * 64.0)), ivec4(-128), ivec4(127)))));
    uvec4 pk = uvec4(pk0, pk1, pk2, pk3);

    uint nr = ((wy << 3u) | 1u) + qy;
    uint jv = 962u * nr + (qx | (gl_WorkGroupID.x << 3u)) + 1u;
    if ((pc.htpAddr.x & 1u) == 0u)
    {
        gX0[jo].value[jv] = pk;
    }
    if (((pc.htpAddr.x & 4294967294u) | pc.htpAddr.y) != 0u)
    {
        uint hv = jv - ((nr << 1u) + 961u);
        HtpOut(uvec2(pc.htpAddr.x & 4294967294u, pc.htpAddr.y)).value[hv] = pk ^ uvec4(2155905152u);
    }
}
"""
    lines.append(tail)
    out_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"Wrote {out_path} ({out_path.stat().st_size} B)")

for suf in ("p", "u"):
    rows = parse_q1mkb_weights(ROOT / f"q1mkb_{suf}.comp")
    emit_pl_v2(rows, ROOT / f"pl_v2_{suf}.comp")
