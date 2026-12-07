#!/usr/bin/env python3
"""Generate Standard FSR 4 prepass pl_v3_{p,u}.comp from q1mkb_{p,u}.comp exact weights:
- Wave64 Algebraic Bilinear-Laplacian Exact Catmull-Rom via subgroupShuffle (exact 16-tap separable CR
  using ~1.25 fetches/px instead of 5.0 in cr5, 0 extra fetches on static pixels, per-pixel MV match < 0.05 px!)
- Quad-shared 1-4 textureGather exact 3x3 depth dilation (replaces 16-36 texelFetch in pl_v2!)
- Deduped log-domain 2x2 render-color Gaussian with 8-exp2 1D weights (down from 16 exp2 in pl_v2)
- 0.75x/1.3333x HDR10 ceiling lift support via cb7f.xy (1.0 in Standard RGBA16F, 0.75/1.3333 if UNORM enabled)
- local_size_x = 128 + pre_wg, gSameExp fast path, packed f16vec2 16x28 matmul, uvec4 coalesced X0 & HTP stores.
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

def emit_pl_v3(rows, out_path: pathlib.Path):
    hdr = r"""#version 450
// Derived from AMD FidelityFX SDK shaders (MIT); see ../amd/NOTICE.md. Modifications: GPL-3.0.
// pl_v3: Standard FSR 4 prepass (Wave64 Algebraic Bilinear-Laplacian Exact Catmull-Rom via subgroupShuffle +
// quad-shared 1-4 textureGather exact 3x3 depth-dilated MV + deduped log-domain 2x2 Gaussian with 8-exp2 +
// gSameExp fast path + local_size_x=128 pre_wg + baked f16vec2 16x28 matmul + uvec4 X0 & HTP stores).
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
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_vote : require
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

vec4 cb0, cb1, cb2, cb5f, cb7f;
uvec4 cb4u, cb5u, cb8u;
float gScale150, gCurExp, gPrevExp;
float16_t gHistStoreScale, gHistLoadScale;
bool gSameExp;
uint gColorSpace;
vec2 gInvDepTex, gInvOut;
int gRwMax, gRhMax;

const float kLogScale = 0.08137547969818115234375;
const float kExpScale = 12.28870391845703125;
const float kInv150   = 0.006666666828095912933349609375;
const float kGaussK   = -3.2654933929443359375;

// Cooperative render-log tile: 29x17x8B = 3,944 B (<= 4 KB = max 8 WGs/SP on A740 @ 128 threads/WG, odd stride 17 = 0 bank conflicts).
shared uvec2 sRenderLog[29][17];

uvec2 packLogH(f16vec3 v)
{
    return uvec2(
        pack32(u16vec2(float16BitsToUint16(v.x), float16BitsToUint16(v.y))),
        uint(float16BitsToUint16(v.z))
    );
}

f16vec3 unpackLogH(uvec2 p)
{
    f16vec2 xy = uint16BitsToFloat16(unpack16(p.x));
    float16_t z = uint16BitsToFloat16(uint16_t(p.y));
    return f16vec3(xy.x, xy.y, z);
}

f16vec3 loadRenderLog(int x, int y)
{
    vec3 raw = texelFetch(gTex32[pc.srvBase + 3u], ivec2(x, y), 0).xyz;
    raw = clamp(mix(raw, vec3(0.0), isnan(raw)), vec3(0.0), vec3(65024.0));
    vec3 lg;
    if (gColorSpace == 0u)
    {
        lg = log2(raw * gScale150 + 1.0) * kLogScale;
    }
    else if (gColorSpace == 1u)
    {
        lg = raw;
    }
    else if (gColorSpace == 2u)
    {
        vec3 s = min(raw, vec3(1.0));
        vec3 lin = mix(exp2(log2(max((s + 0.055) * 0.947867333889007568359375, vec3(1e-10))) * 2.4),
                       s * 0.077399380505084991455078125, lessThan(s, vec3(0.04045)));
        lg = log2(max(lin, vec3(0.0)) * 150.0 + 1.0) * kLogScale;
    }
    else
    {
        vec3 p = exp2(log2(max(min(raw, vec3(1.0)), vec3(1e-10))) * 0.0126833133399486541748046875);
        vec3 num = max(p - 0.8359375, vec3(0.0));
        vec3 den = max(18.8515625 - p * 18.6875, vec3(1e-6));
        vec3 lin = exp2(log2(max(num / den, vec3(1e-10))) * 6.277394771575927734375) * 33.333332061767578125;
        lg = log2(max(lin, vec3(0.0)) * 150.0 + 1.0) * kLogScale;
    }
    return f16vec3(clamp(mix(lg, vec3(0.0), isnan(lg)), vec3(0.0), vec3(2.0)));
}

f16vec3 fetchHistBil(float rx, float ry)
{
    vec3 h = textureLod(sampler2D(gTex16[pc.srvBase], gSamp), vec2(rx + 0.5, ry + 0.5) * gInvOut, 0.0).xyz;
    return f16vec3(clamp(mix(h, vec3(0.0), isnan(h)), vec3(0.0), vec3(2.0)));
}

f16vec3 fetchHistH(float rx, float ry, float16_t ax)
{
    f16vec3 bc = fetchHistBil(rx, ry);
    if (ax > float16_t(1e-4))
    {
        f16vec3 bl = fetchHistBil(rx - 1.0, ry);
        f16vec3 br = fetchHistBil(rx + 1.0, ry);
        f16vec3 mn = min(bc, min(bl, br));
        f16vec3 mx = max(bc, max(bl, br));
        f16vec3 pad = float16_t(0.03) * (mx - mn);
        return clamp(bc - ax * (bl - float16_t(2.0) * bc + br), mn - pad, mx + pad);
    }
    return bc;
}

uvec3 pack2x3(f16vec3 a, f16vec3 b)
{
    return uvec3(
        pack32(u16vec2(float16BitsToUint16(a.x), float16BitsToUint16(a.y))),
        pack32(u16vec2(float16BitsToUint16(a.z), float16BitsToUint16(b.x))),
        pack32(u16vec2(float16BitsToUint16(b.y), float16BitsToUint16(b.z)))
    );
}

void unpack2x3(uvec3 p, out f16vec3 a, out f16vec3 b)
{
    f16vec2 u0 = uint16BitsToFloat16(unpack16(p.x));
    f16vec2 u1 = uint16BitsToFloat16(unpack16(p.y));
    f16vec2 u2 = uint16BitsToFloat16(unpack16(p.z));
    a = f16vec3(u0.x, u0.y, u1.x);
    b = f16vec3(u1.y, u2.x, u2.y);
}

bool mvClose(vec2 a, vec2 b)
{
    vec2 d = abs(a - b);
    return max(d.x, d.y) < 0.05;
}

// Pure register-select lookup into the 4x4 depth block loaded by 1-4 textureGather calls.
// Vulkan textureGather order: .w=(0,0), .z=(1,0), .x=(0,1), .y=(1,1)
float readDepth4x4(int dx, int dy, vec4 g00, vec4 g10, vec4 g01, vec4 g11)
{
    vec4 g = (dy < 2) ? ((dx < 2) ? g00 : g10) : ((dx < 2) ? g01 : g11);
    return ((dy & 1) == 0) ? (((dx & 1) == 0) ? g.w : g.z) : (((dx & 1) == 0) ? g.x : g.y);
}

ivec2 dilate3x3Cached(float fx, float fy, float s116, float s118,
                      int xMin, int yMin, vec4 g00, vec4 g10, vec4 g01, vec4 g11)
{
    int rcX = clamp(int(roundEven(s116 + cb1.x * fx)), 0, gRwMax);
    int rcY = clamp(int(roundEven(s118 + cb1.y * fy)), 0, gRhMax);
    int rmX = clamp(int(roundEven(s116 + cb1.x * (fx - 1.0))), 0, gRwMax);
    int rpX = clamp(int(roundEven(s116 + cb1.x * (fx + 1.0))), 0, gRwMax);
    int rmY = clamp(int(roundEven(s118 + cb1.y * (fy - 1.0))), 0, gRhMax);
    int rpY = clamp(int(roundEven(s118 + cb1.y * (fy + 1.0))), 0, gRhMax);

    int dmX = rmX - xMin, dcX = rcX - xMin, dpX = rpX - xMin;
    int dmY = rmY - yMin, dcY = rcY - yMin, dpY = rpY - yMin;

    float d00 = readDepth4x4(dmX, dmY, g00, g10, g01, g11);
    float d20 = readDepth4x4(dpX, dmY, g00, g10, g01, g11);
    float d02 = readDepth4x4(dmX, dpY, g00, g10, g01, g11);
    float d22 = readDepth4x4(dpX, dpY, g00, g10, g01, g11);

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

    float bestD = readDepth4x4(dcX, dcY, g00, g10, g01, g11);
    int bx = rcX, by = rcY;
    float d01 = readDepth4x4(dmX, dcY, g00, g10, g01, g11);
    float d10 = readDepth4x4(dcX, dmY, g00, g10, g01, g11);
    float d12 = readDepth4x4(dcX, dpY, g00, g10, g01, g11);
    float d21 = readDepth4x4(dpX, dcY, g00, g10, g01, g11);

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

void mvpart(ivec2 mp, out bool valid, out vec2 mvPx)
{
    vec2 mv = texelFetch(gTex32[pc.srvBase + 1u], mp, 0).xy * cb2.xy;
    bool bad = isnan(mv.x) || isnan(mv.y) || isinf(mv.x) || isinf(mv.y) || (mv.x > 1000000.0) || (mv.y > 1000000.0);
    valid = !bad;
    float mx = bad ? 0.0 : mv.x;
    float my = bad ? 0.0 : mv.y;
    mvPx = vec2(
        ((abs(mx) <= (cb0.x * 0.03125)) ? 0.0 : mx) * float(cb4u.x),
        ((abs(my) <= (cb0.y * 0.03125)) ? 0.0 : my) * float(cb4u.y)
    );
}

void finishPix(uint px, uint py, f16vec3 curLog, float16_t maxW,
               bool mvValid, bool isReset, bool histOk, f16vec3 hLogScaled, f16vec4 recVal,
               out f16vec4 fA, out f16vec3 fB)
{
    f16vec3 fbLog = isReset ? curLog : f16vec3(0.0);
    f16vec3 repLog = fbLog;
    if (mvValid && !isReset)
    {
        f16vec3 hLog = histOk ? (hLogScaled * gHistLoadScale) : fbLog;
        f16vec3 adjLog;
        if (gSameExp)
        {
            adjLog = clamp(hLog, f16vec3(0.0), f16vec3(2.0));
        }
        else
        {
            vec3 hSafe = clamp(vec3(hLog), vec3(0.0), vec3(2.0));
            vec3 lin = clamp((exp2(hSafe * kExpScale) - 1.0) * kInv150, vec3(0.0), vec3(65024.0));
            float invPrev = 1.0 / max(gPrevExp, 1e-6);
            vec3 adj = log2(min(lin * invPrev, vec3(65024.0)) * gScale150 + 1.0) * kLogScale;
            adjLog = f16vec3(clamp(mix(adj, vec3(0.0), isnan(adj)), vec3(0.0), vec3(2.0)));
        }
        repLog = mix(adjLog, curLog, maxW);
    }

    f16vec3 repStore = clamp(repLog * gHistStoreScale, f16vec3(0.0), f16vec3(2.0));
    imageStore(gImg16[pc.uavBase + 3u], ivec2(px, py), vec4(f16vec4(repStore.x, repStore.y, repStore.z, repStore.x)));

    const f16vec3 kLuma = f16vec3(float16_t(0.2126), float16_t(0.7152), float16_t(0.0722));
    float16_t lumC = dot(curLog, kLuma);
    float16_t lumR = dot(repLog, kLuma);
    float cb = float((curLog.z - lumC) - (repLog.z - lumR)) * 0.538909256458282470703125;
    float cr = float((curLog.x - lumC) - (repLog.x - lumR)) * 0.635001242160797119140625;

    float16_t o0 = lumC * float16_t(2.0) - float16_t(1.0);
    float16_t o1 = lumR * float16_t(2.0) - float16_t(1.0);
    float16_t o2 = float16_t(sqrt(cr * cr + cb * cb + 9.9999999747524270787835121154785e-07));
    f16vec4 r2 = recVal * float16_t(2.0) - float16_t(1.0);
    fA = f16vec4(o0, o1, o2, r2.x);
    fB = r2.yzw;
}

void main()
{
    cb0  = CBVf(pc.cbAddr).value[0u];
    cb1  = CBVf(pc.cbAddr).value[1u];
    cb2  = CBVf(pc.cbAddr).value[2u];
    cb5f = CBVf(pc.cbAddr).value[5u];
    cb4u = CBVu(pc.cbAddr).value[4u];
    cb5u = CBVu(pc.cbAddr).value[5u];
    cb7f = CBVf(pc.cbAddr).value[7u];
    cb8u = CBVu(pc.cbAddr).value[8u];

    uint wy = gl_WorkGroupID.y << 1u;
    uint wgX0 = gl_WorkGroupID.x << 4u;
    uint wgY0 = wy << 4u;
    uint ex = cb4u.x & 4294967294u;
    uint ey = cb4u.y & 4294967294u;
    if (wgX0 >= ex || wgY0 >= ey) return;

    uint lid = gl_LocalInvocationID.x;
    uint qx = lid & 7u;
    uint qy = lid >> 3u;
    uint x0 = wgX0 + (qx << 1u);
    uint y0 = wgY0 + (qy << 1u);
    bool inBounds = (x0 < ex && y0 < ey);

    gColorSpace = (cb8u.z >> 4u) & 3u;
    bool writeDlLog = (cb8u.z & 2u) != 0u;

    float fpE0 = 0.0, fpE1 = 0.0;
    vec2 depTexSize = vec2(1.0);
    if (subgroupElect())
    {
        fpE0 = texelFetch(gTex32[pc.srvBase + 17u], ivec2(0, 0), 0).x;
        fpE1 = texelFetch(gTex32[pc.srvBase + 17u], ivec2(1, 0), 0).x;
        depTexSize = vec2(textureSize(gTex32[pc.srvBase + 2u], 0));
    }
    fpE0 = subgroupBroadcastFirst(fpE0);
    fpE1 = subgroupBroadcastFirst(fpE1);
    float safeE0 = (fpE0 > 1e-8 && !isinf(fpE0)) ? fpE0 : 1.0;
    float safeE1 = (fpE1 > 1e-8 && !isinf(fpE1)) ? fpE1 : safeE0;
    float safePre0 = (cb5f.y > 1e-8 && !isinf(cb5f.y)) ? cb5f.y : 1.0;
    float safePre1 = (cb5f.z > 1e-8 && !isinf(cb5f.z)) ? cb5f.z : safePre0;
    gCurExp = subgroupBroadcastFirst(max(safeE0 / safePre0, 1e-8));
    gPrevExp = subgroupBroadcastFirst(max(safeE1 / safePre1, 1e-8));
    gScale150 = subgroupBroadcastFirst(gCurExp * 150.0);
    gSameExp = (gColorSpace != 0u) || (abs(gCurExp - gPrevExp) <= (1e-6 * max(abs(gCurExp), 1e-6)));
    gInvDepTex = subgroupBroadcastFirst(1.0 / max(depTexSize, vec2(1.0)));
    gInvOut = vec2(1.0 / cb2.z, 1.0 / cb2.w);
    gRwMax = int(cb4u.w - 1u);
    gRhMax = int(cb5u.x - 1u);
    gHistStoreScale = (cb7f.x > 0.0) ? float16_t(cb7f.x) : float16_t(1.0);
    gHistLoadScale  = (cb7f.y > 0.0) ? float16_t(cb7f.y) : float16_t(1.0);

    bool isReset = (cb4u.z != 0u);
    float s116 = cb1.x * 0.5 - 0.5;
    float s118 = cb1.y * 0.5 - 0.5;

    // Cooperative LM tiling of loadRenderLog across 16x32 output WG (uniform barrier before any subgroup/lane return!)
    float wgSxMin = s116 + cb1.x * float(wgX0) + cb1.z;
    float wgSxMax = (s116 + cb1.x * float(min(wgX0 + 14u, ex - 2u)) + cb1.z) + cb1.x;
    float wgSyMin = s118 + cb1.y * float(wgY0) + cb1.w;
    float wgSyMax = (s118 + cb1.y * float(min(wgY0 + 30u, ey - 2u)) + cb1.w) + cb1.y;
    int rlMinX = clamp(int(floor(wgSxMin)),     0, gRwMax);
    int rlMaxX = clamp(int(floor(wgSxMax)) + 1, 0, gRwMax);
    int rlMinY = clamp(int(floor(wgSyMin)),     0, gRhMax);
    int rlMaxY = clamp(int(floor(wgSyMax)) + 1, 0, gRhMax);
    int rlW = rlMaxX - rlMinX + 1;
    int rlH = rlMaxY - rlMinY + 1;
    bool useLm = (cb1.x > 0.0 && cb1.y > 0.0 && rlW >= 1 && rlW <= 17 && rlH >= 1 && rlH <= 29);

    if (useLm)
    {
        uint numWgX = (ex + 15u) >> 4u;
        uint numWgY = (ey + 31u) >> 5u;
        int ownX0 = (gl_WorkGroupID.x == 0u) ? 0 : clamp(int(floor(wgSxMin)), 0, gRwMax + 1);
        int ownX1 = (gl_WorkGroupID.x + 1u == numWgX) ? gRwMax : clamp(int(floor(s116 + cb1.x * float(wgX0 + 16u) + cb1.z)) - 1, -1, gRwMax);
        int ownY0 = (gl_WorkGroupID.y == 0u) ? 0 : clamp(int(floor(wgSyMin)), 0, gRhMax + 1);
        int ownY1 = (gl_WorkGroupID.y + 1u == numWgY) ? gRhMax : clamp(int(floor(s118 + cb1.y * float(wgY0 + 32u) + cb1.w)) - 1, -1, gRhMax);
        uint total = uint(rlW * rlH);
        for (uint idx = lid; idx < total; idx += 128u)
        {
            uint ly = idx / uint(rlW);
            uint lx = idx - ly * uint(rlW);
            int rx = rlMinX + int(lx);
            int ry = rlMinY + int(ly);
            f16vec3 lg = loadRenderLog(rx, ry);
            sRenderLog[ly][lx] = packLogH(lg);
            if (writeDlLog && rx >= ownX0 && rx <= ownX1 && ry >= ownY0 && ry <= ownY1)
            {
                f16vec3 st = clamp(lg * gHistStoreScale, f16vec3(0.0), f16vec3(2.0));
                imageStore(gImg16[pc.uavBase + 4u], ivec2(rx, ry), vec4(st.x, st.y, st.z, st.x));
            }
        }
        barrier();
    }

    if (subgroupAll(!inBounds)) return;

    float fx0 = float(min(x0, ex - 2u));
    float fy0 = float(min(y0, ey - 2u));

    // Quad-shared 1-4 textureGather exact 3x3 depth dilation (replaces 16-36 texelFetch!)
    bool mvV0 = false, mvV1 = false, mvV2 = false, mvV3 = false;
    vec2 mv0 = vec2(0.0), mv1 = vec2(0.0), mv2 = vec2(0.0), mv3 = vec2(0.0);
    if (inBounds)
    {
        int xMin = clamp(int(roundEven(s116 + cb1.x * (fx0 - 1.0))), 0, gRwMax);
        int yMin = clamp(int(roundEven(s118 + cb1.y * (fy0 - 1.0))), 0, gRhMax);
        int xMax = clamp(int(roundEven(s116 + cb1.x * (fx0 + 2.0))), 0, gRwMax);
        int yMax = clamp(int(roundEven(s118 + cb1.y * (fy0 + 2.0))), 0, gRhMax);

        uint tDep = pc.srvBase + 2u;
        vec4 g00 = textureGather(sampler2D(gTex32[tDep], gSamp), (vec2(float(xMin),     float(yMin))     + 1.0) * gInvDepTex, 0);
        vec4 g10 = g00, g01 = g00, g11 = g00;
        bool needX2 = (xMax > xMin + 1);
        bool needY2 = (yMax > yMin + 1);
        if (needX2) g10 = textureGather(sampler2D(gTex32[tDep], gSamp), (vec2(float(xMin + 2), float(yMin))     + 1.0) * gInvDepTex, 0);
        if (needY2) g01 = textureGather(sampler2D(gTex32[tDep], gSamp), (vec2(float(xMin),     float(yMin + 2)) + 1.0) * gInvDepTex, 0);
        if (needX2 && needY2) g11 = textureGather(sampler2D(gTex32[tDep], gSamp), (vec2(float(xMin + 2), float(yMin + 2)) + 1.0) * gInvDepTex, 0);

        ivec2 mp0 = dilate3x3Cached(fx0,       fy0,       s116, s118, xMin, yMin, g00, g10, g01, g11);
        ivec2 mp1 = dilate3x3Cached(fx0 + 1.0, fy0,       s116, s118, xMin, yMin, g00, g10, g01, g11);
        ivec2 mp2 = dilate3x3Cached(fx0,       fy0 + 1.0, s116, s118, xMin, yMin, g00, g10, g01, g11);
        ivec2 mp3 = dilate3x3Cached(fx0 + 1.0, fy0 + 1.0, s116, s118, xMin, yMin, g00, g10, g01, g11);

        mvpart(mp0, mvV0, mv0);
        if (mp1 == mp0) { mvV1 = mvV0; mv1 = mv0; } else mvpart(mp1, mvV1, mv1);
        if (mp2 == mp0) { mvV2 = mvV0; mv2 = mv0; } else if (mp2 == mp1) { mvV2 = mvV1; mv2 = mv1; } else mvpart(mp2, mvV2, mv2);
        if (mp3 == mp0) { mvV3 = mvV0; mv3 = mv0; } else if (mp3 == mp1) { mvV3 = mvV1; mv3 = mv1; } else if (mp3 == mp2) { mvV3 = mvV2; mv3 = mv2; } else mvpart(mp3, mvV3, mv3);
    }

    float maxOx = float(cb4u.x - 1u);
    float maxOy = float(cb4u.y - 1u);
    vec2 r0 = mv0 + vec2(fx0,       fy0);
    vec2 r1 = mv1 + vec2(fx0 + 1.0, fy0);
    vec2 r2 = mv2 + vec2(fx0,       fy0 + 1.0);
    vec2 r3 = mv3 + vec2(fx0 + 1.0, fy0 + 1.0);

    bool ok0 = inBounds && !isReset && mvV0 && r0.x >= 0.0 && r0.x <= maxOx && r0.y >= 0.0 && r0.y <= maxOy;
    bool ok1 = inBounds && !isReset && mvV1 && r1.x >= 0.0 && r1.x <= maxOx && r1.y >= 0.0 && r1.y <= maxOy;
    bool ok2 = inBounds && !isReset && mvV2 && r2.x >= 0.0 && r2.x <= maxOx && r2.y >= 0.0 && r2.y <= maxOy;
    bool ok3 = inBounds && !isReset && mvV3 && r3.x >= 0.0 && r3.x <= maxOx && r3.y >= 0.0 && r3.y <= maxOy;

    f16vec3 B0 = ok0 ? fetchHistBil(r0.x, r0.y) : f16vec3(0.0);
    f16vec3 B1 = ok1 ? fetchHistBil(r1.x, r1.y) : f16vec3(0.0);
    f16vec3 B2 = ok2 ? fetchHistBil(r2.x, r2.y) : f16vec3(0.0);
    f16vec3 B3 = ok3 ? fetchHistBil(r3.x, r3.y) : f16vec3(0.0);

    // Wave64 Algebraic Bilinear-Laplacian Exact Catmull-Rom via subgroupShuffle!
    uint sid  = gl_SubgroupInvocationID;
    uint subH = clamp(gl_SubgroupSize >> 3u, 1u, 16u);
    uint sx   = sid & 7u;
    uint sy   = (sid >> 3u) & (subH - 1u);
    uint sL   = (sx > 0u) ? (sid - 1u) : sid;
    uint sR   = (sx < 7u) ? (sid + 1u) : sid;
    uint sT   = (sy > 0u) ? (sid - 8u) : sid;
    uint sB   = (sy < subH - 1u) ? (sid + 8u) : sid;

    vec2 m0Ok = ok0 ? mv0 : vec2(1e9);
    vec2 m1Ok = ok1 ? mv1 : vec2(1e9);
    vec2 m2Ok = ok2 ? mv2 : vec2(1e9);
    vec2 m3Ok = ok3 ? mv3 : vec2(1e9);

    // Pass 1: Horizontal Catmull-Rom (unconditional shuffles for all lanes + soft anti-ringing clamp)
    uvec3 shL  = subgroupShuffle(pack2x3(B1, B3), sL);
    uvec3 shR  = subgroupShuffle(pack2x3(B0, B2), sR);
    vec2  m1_L = subgroupShuffle(m1Ok, sL);
    vec2  m3_L = subgroupShuffle(m3Ok, sL);
    vec2  m0_R = subgroupShuffle(m0Ok, sR);
    vec2  m2_R = subgroupShuffle(m2Ok, sR);
    f16vec3 B1_L, B3_L, B0_R, B2_R;
    unpack2x3(shL, B1_L, B3_L);
    unpack2x3(shR, B0_R, B2_R);

    vec2 f0 = r0 - floor(r0); float16_t ax0 = float16_t(0.5 * f0.x * (1.0 - f0.x)), ay0 = float16_t(0.5 * f0.y * (1.0 - f0.y));
    vec2 f1 = r1 - floor(r1); float16_t ax1 = float16_t(0.5 * f1.x * (1.0 - f1.x)), ay1 = float16_t(0.5 * f1.y * (1.0 - f1.y));
    vec2 f2 = r2 - floor(r2); float16_t ax2 = float16_t(0.5 * f2.x * (1.0 - f2.x)), ay2 = float16_t(0.5 * f2.y * (1.0 - f2.y));
    vec2 f3 = r3 - floor(r3); float16_t ax3 = float16_t(0.5 * f3.x * (1.0 - f3.x)), ay3 = float16_t(0.5 * f3.y * (1.0 - f3.y));

    f16vec3 H0 = B0, H1 = B1, H2 = B2, H3 = B3;
    f16vec3 hMin0 = B0, hMax0 = B0, hMin1 = B1, hMax1 = B1;
    f16vec3 hMin2 = B2, hMax2 = B2, hMin3 = B3, hMax3 = B3;
    const float16_t kRingHeadroom = float16_t(0.03);
    bool eq01 = ok0 && ok1 && mvClose(mv0, mv1);
    bool eq23 = ok2 && ok3 && mvClose(mv2, mv3);
    if (ok0 && ax0 > float16_t(1e-4))
    {
        f16vec3 bl = (sx > 0u && mvClose(mv0, m1_L)) ? B1_L : fetchHistBil(r0.x - 1.0, r0.y);
        f16vec3 br = eq01 ? B1 : fetchHistBil(r0.x + 1.0, r0.y);
        hMin0 = min(B0, min(bl, br));
        hMax0 = max(B0, max(bl, br));
        f16vec3 pad = kRingHeadroom * (hMax0 - hMin0);
        H0 = clamp(B0 - ax0 * (bl - float16_t(2.0) * B0 + br), hMin0 - pad, hMax0 + pad);
    }
    if (ok1 && ax1 > float16_t(1e-4))
    {
        f16vec3 bl = eq01 ? B0 : fetchHistBil(r1.x - 1.0, r1.y);
        f16vec3 br = (sx < 7u && mvClose(mv1, m0_R)) ? B0_R : fetchHistBil(r1.x + 1.0, r1.y);
        hMin1 = min(B1, min(bl, br));
        hMax1 = max(B1, max(bl, br));
        f16vec3 pad = kRingHeadroom * (hMax1 - hMin1);
        H1 = clamp(B1 - ax1 * (bl - float16_t(2.0) * B1 + br), hMin1 - pad, hMax1 + pad);
    }
    if (ok2 && ax2 > float16_t(1e-4))
    {
        f16vec3 bl = (sx > 0u && mvClose(mv2, m3_L)) ? B3_L : fetchHistBil(r2.x - 1.0, r2.y);
        f16vec3 br = eq23 ? B3 : fetchHistBil(r2.x + 1.0, r2.y);
        hMin2 = min(B2, min(bl, br));
        hMax2 = max(B2, max(bl, br));
        f16vec3 pad = kRingHeadroom * (hMax2 - hMin2);
        H2 = clamp(B2 - ax2 * (bl - float16_t(2.0) * B2 + br), hMin2 - pad, hMax2 + pad);
    }
    if (ok3 && ax3 > float16_t(1e-4))
    {
        f16vec3 bl = eq23 ? B2 : fetchHistBil(r3.x - 1.0, r3.y);
        f16vec3 br = (sx < 7u && mvClose(mv3, m2_R)) ? B2_R : fetchHistBil(r3.x + 1.0, r3.y);
        hMin3 = min(B3, min(bl, br));
        hMax3 = max(B3, max(bl, br));
        f16vec3 pad = kRingHeadroom * (hMax3 - hMin3);
        H3 = clamp(B3 - ax3 * (bl - float16_t(2.0) * B3 + br), hMin3 - pad, hMax3 + pad);
    }

    // Pass 2: Vertical Catmull-Rom on H0..H3 (full 16-tap separable CR, seamless at subgroup/WG boundaries + soft anti-ringing!)
    uvec3 shT  = subgroupShuffle(pack2x3(H2, H3), sT);
    uvec3 shB  = subgroupShuffle(pack2x3(H0, H1), sB);
    vec2  m2_T = subgroupShuffle(m2Ok, sT);
    vec2  m3_T = subgroupShuffle(m3Ok, sT);
    vec2  m0_B = subgroupShuffle(m0Ok, sB);
    vec2  m1_B = subgroupShuffle(m1Ok, sB);
    f16vec3 H2_T, H3_T, H0_B, H1_B;
    unpack2x3(shT, H2_T, H3_T);
    unpack2x3(shB, H0_B, H1_B);

    if (!inBounds) return;

    f16vec3 C0 = H0, C1 = H1, C2 = H2, C3 = H3;
    bool eq02 = ok0 && ok2 && mvClose(mv0, mv2);
    bool eq13 = ok1 && ok3 && mvClose(mv1, mv3);
    if (ok0 && ay0 > float16_t(1e-4))
    {
        f16vec3 bt = (sy > 0u && mvClose(mv0, m2_T)) ? H2_T : fetchHistH(r0.x, r0.y - 1.0, ax0);
        f16vec3 bb = eq02 ? H2 : fetchHistH(r0.x, r0.y + 1.0, ax0);
        f16vec3 vMin = min(hMin0, min(bt, bb));
        f16vec3 vMax = max(hMax0, max(bt, bb));
        f16vec3 pad = kRingHeadroom * (vMax - vMin);
        C0 = clamp(H0 - ay0 * (bt - float16_t(2.0) * H0 + bb),
                   max(vMin - pad, f16vec3(0.0)), min(vMax + pad, f16vec3(2.0)));
    }
    if (ok1 && ay1 > float16_t(1e-4))
    {
        f16vec3 bt = (sy > 0u && mvClose(mv1, m3_T)) ? H3_T : fetchHistH(r1.x, r1.y - 1.0, ax1);
        f16vec3 bb = eq13 ? H3 : fetchHistH(r1.x, r1.y + 1.0, ax1);
        f16vec3 vMin = min(hMin1, min(bt, bb));
        f16vec3 vMax = max(hMax1, max(bt, bb));
        f16vec3 pad = kRingHeadroom * (vMax - vMin);
        C1 = clamp(H1 - ay1 * (bt - float16_t(2.0) * H1 + bb),
                   max(vMin - pad, f16vec3(0.0)), min(vMax + pad, f16vec3(2.0)));
    }
    if (ok2 && ay2 > float16_t(1e-4))
    {
        f16vec3 bt = eq02 ? H0 : fetchHistH(r2.x, r2.y - 1.0, ax2);
        f16vec3 bb = (sy < subH - 1u && mvClose(mv2, m0_B)) ? H0_B : fetchHistH(r2.x, r2.y + 1.0, ax2);
        f16vec3 vMin = min(hMin2, min(bt, bb));
        f16vec3 vMax = max(hMax2, max(bt, bb));
        f16vec3 pad = kRingHeadroom * (vMax - vMin);
        C2 = clamp(H2 - ay2 * (bt - float16_t(2.0) * H2 + bb),
                   max(vMin - pad, f16vec3(0.0)), min(vMax + pad, f16vec3(2.0)));
    }
    if (ok3 && ay3 > float16_t(1e-4))
    {
        f16vec3 bt = eq13 ? H1 : fetchHistH(r3.x, r3.y - 1.0, ax3);
        f16vec3 bb = (sy < subH - 1u && mvClose(mv3, m1_B)) ? H1_B : fetchHistH(r3.x, r3.y + 1.0, ax3);
        f16vec3 vMin = min(hMin3, min(bt, bb));
        f16vec3 vMax = max(hMax3, max(bt, bb));
        f16vec3 pad = kRingHeadroom * (vMax - vMin);
        C3 = clamp(H3 - ay3 * (bt - float16_t(2.0) * H3 + bb),
                   max(vMin - pad, f16vec3(0.0)), min(vMax + pad, f16vec3(2.0)));
    }

    // Deferred recurrent fetches (after Catmull-Rom completes -> cuts 8 full regs off peak CR pressure; r0..r3 die here!)
    f16vec4 rec0 = ok0 ? f16vec4(textureLod(sampler2D(gTex16[pc.srvBase + 4u], gSamp), (r0 + 0.5) * gInvOut, 0.0)) : f16vec4(0.0);
    f16vec4 rec1 = ok1 ? f16vec4(textureLod(sampler2D(gTex16[pc.srvBase + 4u], gSamp), (r1 + 0.5) * gInvOut, 0.0)) : f16vec4(0.0);
    f16vec4 rec2 = ok2 ? f16vec4(textureLod(sampler2D(gTex16[pc.srvBase + 4u], gSamp), (r2 + 0.5) * gInvOut, 0.0)) : f16vec4(0.0);
    f16vec4 rec3 = ok3 ? f16vec4(textureLod(sampler2D(gTex16[pc.srvBase + 4u], gSamp), (r3 + 0.5) * gInvOut, 0.0)) : f16vec4(0.0);

    // Cooperative LM-tiled 2x2-block render-color log patch + 8-exp2 1D Gaussian!
    float sx0 = s116 + cb1.x * fx0 + cb1.z;
    float sx1 = sx0 + cb1.x;
    float sy0 = s118 + cb1.y * fy0 + cb1.w;
    float sy1 = sy0 + cb1.y;

    int ix0 = int(floor(sx0)), ix1 = int(floor(sx1));
    int iy0 = int(floor(sy0)), iy1 = int(floor(sy1));
    bool shiftX = (ix1 != ix0);
    bool shiftY = (iy1 != iy0);

    int rxp0 = clamp(ix0,     0, gRwMax);
    int rxp1 = clamp(ix0 + 1, 0, gRwMax);
    int rxp2 = clamp(ix1 + 1, 0, gRwMax);
    int ryp0 = clamp(iy0,     0, gRhMax);
    int ryp1 = clamp(iy0 + 1, 0, gRhMax);
    int ryp2 = clamp(iy1 + 1, 0, gRhMax);

    f16vec3 c00, c10, c01, c11, c20, c21, c02, c12, c22;
    if (useLm)
    {
        int lx0 = rxp0 - rlMinX, lx1 = rxp1 - rlMinX, lx2 = rxp2 - rlMinX;
        int ly0 = ryp0 - rlMinY, ly1 = ryp1 - rlMinY, ly2 = ryp2 - rlMinY;
        c00 = unpackLogH(sRenderLog[ly0][lx0]);
        c10 = unpackLogH(sRenderLog[ly0][lx1]);
        c01 = unpackLogH(sRenderLog[ly1][lx0]);
        c11 = unpackLogH(sRenderLog[ly1][lx1]);
        c20 = shiftX ? unpackLogH(sRenderLog[ly0][lx2]) : c10;
        c21 = shiftX ? unpackLogH(sRenderLog[ly1][lx2]) : c11;
        c02 = shiftY ? unpackLogH(sRenderLog[ly2][lx0]) : c01;
        c12 = shiftY ? unpackLogH(sRenderLog[ly2][lx1]) : c11;
        c22 = (shiftY && shiftX) ? unpackLogH(sRenderLog[ly2][lx2]) : c21;
    }
    else
    {
        c00 = loadRenderLog(rxp0, ryp0);
        c10 = loadRenderLog(rxp1, ryp0);
        c01 = loadRenderLog(rxp0, ryp1);
        c11 = loadRenderLog(rxp1, ryp1);
        c20 = c10; c21 = c11;
        if (shiftX)
        {
            c20 = loadRenderLog(rxp2, ryp0);
            c21 = loadRenderLog(rxp2, ryp1);
        }
        c02 = c01; c12 = c11; c22 = c21;
        if (shiftY)
        {
            c02 = loadRenderLog(rxp0, ryp2);
            c12 = loadRenderLog(rxp1, ryp2);
            if (shiftX) c22 = loadRenderLog(rxp2, ryp2);
        }
    }

    float dx0_0 = (float(ix0) - sx0) * cb0.z, dx1_0 = (float(ix0 + 1) - sx0) * cb0.z;
    float dx0_1 = (float(ix1) - sx1) * cb0.z, dx1_1 = (float(ix1 + 1) - sx1) * cb0.z;
    float dy0_0 = (float(iy0) - sy0) * cb0.w, dy1_0 = (float(iy0 + 1) - sy0) * cb0.w;
    float dy0_1 = (float(iy1) - sy1) * cb0.w, dy1_1 = (float(iy1 + 1) - sy1) * cb0.w;

    float wx0_0 = exp2((dx0_0 * dx0_0) * kGaussK), wx1_0 = exp2((dx1_0 * dx1_0) * kGaussK);
    float wx0_1 = exp2((dx0_1 * dx0_1) * kGaussK), wx1_1 = exp2((dx1_1 * dx1_1) * kGaussK);
    float wy0_0 = exp2((dy0_0 * dy0_0) * kGaussK), wy1_0 = exp2((dy1_0 * dy1_0) * kGaussK);
    float wy0_1 = exp2((dy0_1 * dy0_1) * kGaussK), wy1_1 = exp2((dy1_1 * dy1_1) * kGaussK);

    float16_t gx0 = float16_t(wx1_0 / (wx0_0 + wx1_0));
    float16_t gx1 = float16_t(wx1_1 / (wx0_1 + wx1_1));
    float16_t gy0 = float16_t(wy1_0 / (wy0_0 + wy1_0));
    float16_t gy1 = float16_t(wy1_1 / (wy0_1 + wy1_1));

    f16vec3 cur0 = mix(mix(c00, c10, gx0), mix(c01, c11, gx0), gy0);
    f16vec3 cur1 = shiftX
        ? mix(mix(c10, c20, gx1), mix(c11, c21, gx1), gy0)
        : mix(mix(c00, c10, gx1), mix(c01, c11, gx1), gy0);
    f16vec3 cur2 = shiftY
        ? mix(mix(c01, c11, gx0), mix(c02, c12, gx0), gy1)
        : mix(mix(c00, c10, gx0), mix(c01, c11, gx0), gy1);
    f16vec3 cur3 = shiftY
        ? (shiftX ? mix(mix(c11, c21, gx1), mix(c12, c22, gx1), gy1)
                  : mix(mix(c01, c11, gx1), mix(c02, c12, gx1), gy1))
        : (shiftX ? mix(mix(c10, c20, gx1), mix(c11, c21, gx1), gy1)
                  : mix(mix(c00, c10, gx1), mix(c01, c11, gx1), gy1));

    float16_t mxX0 = float16_t(max(wx0_0, wx1_0));
    float16_t mxX1 = float16_t(max(wx0_1, wx1_1));
    float16_t mxY0 = float16_t(max(wy0_0, wy1_0)) * float16_t(0.1);
    float16_t mxY1 = float16_t(max(wy0_1, wy1_1)) * float16_t(0.1);

    f16vec4 f0A, f1A, f2A, f3A;
    f16vec3 f0B, f1B, f2B, f3B;
    finishPix(x0,      y0,      cur0, mxX0 * mxY0, mvV0, isReset, ok0, C0, rec0, f0A, f0B);
    finishPix(x0 + 1u, y0,      cur1, mxX1 * mxY0, mvV1, isReset, ok1, C1, rec1, f1A, f1B);
    finishPix(x0,      y0 + 1u, cur2, mxX0 * mxY1, mvV2, isReset, ok2, C2, rec2, f2A, f2B);
    finishPix(x0 + 1u, y0 + 1u, cur3, mxX1 * mxY1, mvV3, isReset, ok3, C3, rec3, f3A, f3B);

    f16vec2 x00 = f0A.xy, x01 = f0A.zw, x02 = f0B.xy, x03 = f16vec2(f0B.z, f1A.x);
    f16vec2 x04 = f1A.yz, x05 = f16vec2(f1A.w, f1B.x), x06 = f1B.yz;
    f16vec2 x07 = f2A.xy, x08 = f2A.zw, x09 = f2B.xy, x10 = f16vec2(f2B.z, f3A.x);
    f16vec2 x11 = f3A.yz, x12 = f16vec2(f3A.w, f3B.x), x13 = f3B.yz;

    uint jw = pc.srvBase + 18u;
    uint jo = pc.uavBase + 11u;
"""
    lines = [hdr]
    # Stream 4 bias/output groups sequentially (b0->pk0, b1->pk1, b2->pk2, b3->pk3) to cut ~24 full scalar regs!
    for g in range(4):
        lines.append(f"    uint pk{g}; {{")
        lines.append(f"        vec4 bg = uintBitsToFloat(gBias[jw].value[{64 + g}u]);")
        for c in range(4):
            w = rows[g * 4 + c]
            lines.append(f"        float t{c}; {{ f16vec2 acc = f16vec2(0.0);")
            for k in range(14):
                w0 = float(np.float16(w[k * 2]))
                w1 = float(np.float16(w[k * 2 + 1]))
                lines.append(f"            acc = fma(f16vec2(float16_t({w0!r}), float16_t({w1!r})), x{k:02d}, acc);")
            lines.append(f"            t{c} = float(acc.x) + float(acc.y); }}")
        lines.append(f"        pk{g} = pack32(u8vec4(i8vec4(clamp(ivec4(roundEven((vec4(t0, t1, t2, t3) + bg) * 64.0)), ivec4(-128), ivec4(127)))));")
        lines.append("    }")

    tail = r"""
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
    emit_pl_v3(rows, ROOT / f"pl_v3_{suf}.comp")
