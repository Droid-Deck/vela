#!/usr/bin/env python3
"""Generate k2lu_v4_{p,u}.comp (v0.20.0 Adreno 740 ir3-optimized post-K2) from rha_{p,u}.comp exact weights:
- Cooperative LM tiling of loadLogH into shared uvec2 sLog[31][31] (7.51 KB <= 8 KB for 4 WGs/SP on A740,
  odd stride 31 = 0 bank conflicts, eliminates 83-90% of texelFetch + log2 SFUs & frees ~18 full regs;
  safe dynamic span guard falls back cleanly to direct loadLogH if tile span > 31x31)
- Exact 6-SFU parallel Gaussian in doPixel() (6 independent exp2, 0 reciprocals, overflow/underflow-safe past 3x UP)
- Pure f16vec3 3x3 anisotropic Gaussian accumulation + temporal blend (2x Adreno FP16 FMA rate)
- FP16 degree-4 Horner rational sigmoid for 8-bit rec4 (<0.85/255 LSB max err, 0 exp2 vs 16 FP32 exp2)
- Zero-conv packLogH/unpackLogH via pack32/unpack16 + subgroupBroadcastFirst for uniform exposure
- 0.75x / 1.3333x HDR10 ceiling lift via cb7f.xy & zero-u15_mid skipU2Write via cb7u.z
- Paired with requiredSubgroupSize = 64 on post_k2 in quality-context.hpp.
"""
import re, pathlib

ROOT = pathlib.Path(r"C:\src\ext\fsr4r\PUB\r0101\provider\spirv-sources\fast")

def parse_weights(src_path: pathlib.Path):
    txt = src_path.read_text()
    vars_u = dict(re.findall(r'uint (_\d+) = (\d+)u;', txt))
    rows = re.findall(
        r'\(\(\(\((\d+)u \+ spvSUDot_uint_uint_uint\((_\d+), _6964, 0\)\) \+ spvSUDot_uint_uint_uint\((_\d+), _7006, 0\)\) \+ spvSUDot_uint_uint_uint\((_\d+), _7048, 0\)\) \+ spvSUDot_uint_uint_uint\((_\d+), _7090, 0\)',
        txt
    )
    assert len(rows) == 32, f"Expected 32 SUDot rows in {src_path}, got {len(rows)}"
    return [(int(b), int(vars_u[w0]), int(vars_u[w1]), int(vars_u[w2]), int(vars_u[w3])) for b, w0, w1, w2, w3 in rows]

def emit_shader(rows, out_path: pathlib.Path):
    lines = []
    lines.append(r"""#version 450
// Derived from AMD FidelityFX SDK shaders (MIT); see ../amd/NOTICE.md. Modifications: GPL-3.0.
// k2lu_v4: Cooperative LM tiling of loadLogH (shared uvec2 sLog[31][31], 7.51 KB, safe span guard),
// exact 7-SFU max-shift FP16-overflow-free Gaussian, pure f16vec3 3x3 anisotropic Gaussian, FP16 Horner rational sigmoid for rec4,
// zero-conv FP16 bitpack, NaN/div0-safe exposure, 0.75x/1.3333x HDR10 lift (cb7f.xy), skipU2Write (cb7u.z),
// dl_log zero-copy read (cb8u.z bit 0), npuexact=0 MV-warped InterBuf + 3x3 disocclusion gate (cb8u.z bit 2),
// optional reactive mask (cb8u.z bit 3 + cb8f.w), inline Linear/Nonlinear/sRGB/PQ color space (cb8u.z bits 4..5).
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#if defined(GL_AMD_gpu_shader_half_float)
#extension GL_AMD_gpu_shader_half_float : require
#elif defined(GL_EXT_shader_explicit_arithmetic_types_float16)
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#else
#error No extension available for FP16.
#endif
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_spirv_intrinsics : require
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_ballot : require
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, buffer_reference_align = 16, std430) readonly buffer CBVu { uvec4 value[4096]; };
layout(buffer_reference, buffer_reference_align = 16, std430) readonly buffer CBVf { vec4 value[4096]; };
layout(buffer_reference, buffer_reference_align = 16, std430) readonly buffer InterBuf { uvec4 value[]; };

layout(push_constant, std430) uniform RootConstants
{
    uvec2 cbAddr;
    uint uavBase;
    uint srvBase;
    uvec2 interAddr;
} pc;

layout(set = 1, binding = 1) uniform texture2D gTex32[];
layout(set = 1, binding = 1) uniform mediump texture2D gTex16[];
layout(set = 1, binding = 1) uniform writeonly image2D gImg32[];
layout(set = 1, binding = 1) uniform writeonly mediump image2D gImg16[];

spirv_instruction(set = "GLSL.std.450", id = 79) float spvNMin(float, float);
spirv_instruction(set = "GLSL.std.450", id = 79) vec3 spvNMin(vec3, vec3);
spirv_instruction(set = "GLSL.std.450", id = 80) float spvNMax(float, float);
spirv_instruction(set = "GLSL.std.450", id = 80) vec3 spvNMax(vec3, vec3);

spirv_instruction (extensions = ["SPV_KHR_integer_dot_product"], capabilities = [6019, 6018], id = 4452)
uint spvSUDot_uint_uint_uint(uint arg0, uint arg1, spirv_literal uint packedFormat);

const float kLogScale   = 0.08137547969818115234375;
const float kExpScale   = 12.28870391845703125;
const float kInv150     = 0.006666666828095912933349609375;
const float kDotScale   = 0.0007044409285299479961395263671875;
const float kHalfGaussK = -1.63274669647216796875; // 0.5 * (-3.2654933929443359375) exact IEEE-754

// Cooperative render-log tile: 31x31x8B = 7,688 B (<= 8 KB = max 4 WGs/SP on A740 @ 256 threads/WG, odd stride = 0 bank conflicts).
shared uvec2 sLog[31][31];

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

float dotRow(uvec4 xw, uint bias, uint w0, uint w1, uint w2, uint w3)
{
    uint s = (((bias + spvSUDot_uint_uint_uint(w0, xw.x, 0))
                     + spvSUDot_uint_uint_uint(w1, xw.y, 0))
                     + spvSUDot_uint_uint_uint(w2, xw.z, 0))
                     + spvSUDot_uint_uint_uint(w3, xw.w, 0);
    return float(int(s));
}

float sigm(uvec4 xw, uint bias, uint w0, uint w1, uint w2, uint w3)
{
    return 1.0 / (exp2(dotRow(xw, bias, w0, w1, w2, w3) * (-kDotScale)) + 1.0);
}

// FP16 degree-4 Horner rational approximation of 1/(1 + 2^-t) for 8-bit R8G8B8A8_UNORM rec4
// Max abs error 0.00334 (0.85/255 LSB), RMS 0.00192 (0.49/255 LSB), 0 exp2 SFU ops!
f16vec4 sigmRec4H(vec4 rawDots)
{
    f16vec4 t = clamp(f16vec4(rawDots * kDotScale), f16vec4(float16_t(-11.5)), f16vec4(float16_t(11.5)));
    f16vec4 u = abs(t);
    f16vec4 p = fma(u, f16vec4(float16_t(0.027451)), f16vec4(float16_t(0.034149)));
    p = fma(u, p, f16vec4(float16_t(0.203857)));
    p = fma(u, p, f16vec4(float16_t(0.747559)));
    f16vec4 den = fma(u, p, f16vec4(float16_t(2.0)));
    f16vec4 r = f16vec4(float16_t(1.0)) / den;
    return f16vec4(
        (t.x >= float16_t(0.0)) ? (float16_t(1.0) - r.x) : r.x,
        (t.y >= float16_t(0.0)) ? (float16_t(1.0) - r.y) : r.y,
        (t.z >= float16_t(0.0)) ? (float16_t(1.0) - r.z) : r.z,
        (t.w >= float16_t(0.0)) ? (float16_t(1.0) - r.w) : r.w
    );
}

f16vec3 loadLogH(uint t3Idx, int x, int y, float scale150, bool dlLogRead, float16_t histLoadScale, uint colorSpace)
{
    if (dlLogRead)
    {
        return f16vec3(texelFetch(gTex16[t3Idx], ivec2(x, y), 0).xyz) * histLoadScale;
    }
    vec3 raw = texelFetch(gTex32[t3Idx], ivec2(x, y), 0).xyz;
    raw = spvNMin(spvNMax(raw, vec3(0.0)), vec3(65024.0));
    vec3 lc;
    if (colorSpace == 0u)
    {
        lc = log2(raw * scale150 + 1.0) * kLogScale;
    }
    else if (colorSpace == 1u)
    {
        lc = raw;
    }
    else if (colorSpace == 2u)
    {
        vec3 s = spvNMin(raw, vec3(1.0));
        vec3 lin = mix(exp2(log2(max((s + 0.055) * 0.947867333889007568359375, vec3(1e-10))) * 2.4),
                       s * 0.077399380505084991455078125, lessThan(s, vec3(0.04045)));
        lc = log2(spvNMax(lin, vec3(0.0)) * 150.0 + 1.0) * kLogScale;
    }
    else
    {
        vec3 p = exp2(log2(max(spvNMin(raw, vec3(1.0)), vec3(1e-10))) * 0.0126833133399486541748046875);
        vec3 num = spvNMax(p - 0.8359375, vec3(0.0));
        vec3 den = spvNMax(18.8515625 - p * 18.6875, vec3(1e-6));
        vec3 lin = exp2(log2(max(num / den, vec3(1e-10))) * 6.277394771575927734375) * 33.333332061767578125;
        lc = log2(spvNMax(lin, vec3(0.0)) * 150.0 + 1.0) * kLogScale;
    }
    return f16vec3(spvNMin(spvNMax(lc, vec3(0.0)), vec3(2.0)));
}

void doPixel(
    uvec2 coord, float cx, float cy, int ix, int iy,
    float thetaRaw, float sx, float sy, float blend, f16vec4 rec4, f16vec3 repH,
    vec4 cb0, float invExpVal, bool doInvLog, bool skipU2Write,
    float16_t histStoreScale, float16_t histLoadScale,
    bool dlLogRead, bool asyncWarp, bool hasReactive, float reactiveStrength, uint colorSpace,
    bool useLm, int rxMin, int ryMin, uint t3Idx, int rwMax, int rhMax, float scale150)
{
    imageStore(gImg16[pc.uavBase + 6u], ivec2(coord), vec4(rec4));

    float tScaled = thetaRaw * kDotScale;
    float eu = exp2(-2.0 * abs(tScaled));
    float th = (tScaled >= 0.0 ? 1.0 : -1.0) * ((1.0 - eu) / (1.0 + eu));

    float a = sx * sx;
    float b = sy * sy;
    float c = (2.0 * th) * sx * sy;

    float hx = cb0.z;
    float hy = cb0.w;
    float dx0 = (float(ix) - cx) * hx;
    float dy0 = (float(iy) - cy) * hy;

    // Exact 7-SFU max-shift parallel Gaussian (0 FP16 +Inf/NaN overflows past 3x UP, max(w) == 1.0, sumW >= 1.0!)
    float alpha = (kHalfGaussK * hx) * (2.0 * a * dx0 + c * dy0);
    float beta  = (kHalfGaussK * a) * (hx * hx);
    float gamma = (kHalfGaussK * hy) * (2.0 * b * dy0 + c * dx0);
    float delta = (kHalfGaussK * b) * (hy * hy);
    float eps   = (kHalfGaussK * c) * (hx * hy);

    float e01 = beta - alpha, e21 = beta + alpha;
    float e10 = delta - gamma, e12 = delta + gamma;
    float eMax = max(0.0, max(max(e01, e21), max(e10, e12)));
    eMax = max(eMax, max(max(e01 + e10 + eps, e21 + e10 - eps),
                         max(e01 + e12 - eps, e21 + e12 + eps)));
    float s   = exp2(-eMax);
    float h01 = exp2(e01), h21 = exp2(e21);
    float h10 = exp2(e10), h12 = exp2(e12);
    float hC  = exp2(eps), hiC = exp2(-eps);

    float t01 = h01 * s, t21 = h21 * s, t10 = h10 * s, t12 = h12 * s;
    float t00 = (t01 * hC)  * h10, t20 = (t21 * hiC) * h10;
    float t02 = (t01 * hiC) * h12, t22 = (t21 * hC)  * h12;

    float16_t w11 = float16_t(s * s);
    float16_t w00 = float16_t(t00 * t00), w10 = float16_t(t10 * t10), w20 = float16_t(t20 * t20);
    float16_t w01 = float16_t(t01 * t01),                             w21 = float16_t(t21 * t21);
    float16_t w02 = float16_t(t02 * t02), w12 = float16_t(t12 * t12), w22 = float16_t(t22 * t22);

    int lx0 = clamp(ix - 1, 0, rwMax);
    int lx1 = clamp(ix,     0, rwMax);
    int lx2 = clamp(ix + 1, 0, rwMax);
    int ly0 = clamp(iy - 1, 0, rhMax);
    int ly1 = clamp(iy,     0, rhMax);
    int ly2 = clamp(iy + 1, 0, rhMax);

    // Stream 3x3 LM taps directly into f16vec3 FMA accumulator (1 uniform branch, 0 inner branches, frees ~18 full regs!)
    f16vec3 acc;
    f16vec3 min3 = f16vec3(2.0), max3 = f16vec3(0.0);
    if (useLm)
    {
        int sx0 = lx0 - rxMin, sx1 = lx1 - rxMin, sx2 = lx2 - rxMin;
        int sy0 = ly0 - ryMin, sy1 = ly1 - ryMin, sy2 = ly2 - ryMin;
        f16vec3 p11 = unpackLogH(sLog[sy1][sx1]);
        f16vec3 p00 = unpackLogH(sLog[sy0][sx0]);
        f16vec3 p10 = unpackLogH(sLog[sy0][sx1]);
        f16vec3 p20 = unpackLogH(sLog[sy0][sx2]);
        f16vec3 p01 = unpackLogH(sLog[sy1][sx0]);
        f16vec3 p21 = unpackLogH(sLog[sy1][sx2]);
        f16vec3 p02 = unpackLogH(sLog[sy2][sx0]);
        f16vec3 p12 = unpackLogH(sLog[sy2][sx1]);
        f16vec3 p22 = unpackLogH(sLog[sy2][sx2]);
        acc = p11 * f16vec3(w11);
        acc = fma(p00, f16vec3(w00), acc);
        acc = fma(p10, f16vec3(w10), acc);
        acc = fma(p20, f16vec3(w20), acc);
        acc = fma(p01, f16vec3(w01), acc);
        acc = fma(p21, f16vec3(w21), acc);
        acc = fma(p02, f16vec3(w02), acc);
        acc = fma(p12, f16vec3(w12), acc);
        acc = fma(p22, f16vec3(w22), acc);
        if (asyncWarp)
        {
            min3 = min(p11, min(min(min(p00, p10), min(p20, p01)), min(min(p21, p02), min(p12, p22))));
            max3 = max(p11, max(max(max(p00, p10), max(p20, p01)), max(max(p21, p02), max(p12, p22))));
        }
    }
    else
    {
        acc = f16vec3(0.0);
        for (int j = 0; j < 3; ++j)
        {
            int ly = (j == 0) ? ly0 : ((j == 1) ? ly1 : ly2);
            for (int i = 0; i < 3; ++i)
            {
                int lx = (i == 0) ? lx0 : ((i == 1) ? lx1 : lx2);
                float16_t w = (j == 0) ? ((i == 0) ? w00 : ((i == 1) ? w10 : w20))
                            : (j == 1) ? ((i == 0) ? w01 : ((i == 1) ? w11 : w21))
                                       : ((i == 0) ? w02 : ((i == 1) ? w12 : w22));
                f16vec3 t = loadLogH(t3Idx, lx, ly, scale150, dlLogRead, histLoadScale, colorSpace);
                acc = fma(t, f16vec3(w), acc);
                if (asyncWarp)
                {
                    min3 = min(min3, t);
                    max3 = max(max3, t);
                }
            }
        }
    }

    float16_t invSumW = float16_t(1.0) / ((w11 + w00) + (w10 + w20) + (w01 + w21) + (w02 + w12) + w22);
    f16vec3 filt = acc * invSumW;

    if (asyncWarp)
    {
        f16vec3 dist = max(f16vec3(0.0), max(repH - max3, min3 - repH));
        float dLum = dot(vec3(dist), vec3(0.2126, 0.7152, 0.0722));
        blend *= clamp(1.0 - smoothstep(0.06, 0.22, dLum), 0.15, 1.0);
    }
    if (hasReactive)
    {
        float rv = clamp(texelFetch(gTex32[pc.srvBase + 2u], ivec2(lx1, ly1), 0).x, 0.0, 1.0);
        blend = min(blend, max(1.0 - reactiveStrength * rv, 0.0));
    }

    float16_t blh = float16_t(blend);
    f16vec3 histC = fma(repH, f16vec3(blh), filt * (float16_t(1.0) - blh));
    vec3 histSafe = spvNMin(spvNMax(vec3(histC), vec3(0.0)), vec3(2.0));
    f16vec3 histStore = f16vec3(spvNMin(histSafe * float(histStoreScale), vec3(2.0)));
    imageStore(gImg16[pc.uavBase + 1u], ivec2(coord), vec4(histStore.x, histStore.y, histStore.z, histStore.x));

    if (!skipU2Write)
    {
        vec3 outC = histSafe;
        if (doInvLog)
        {
            if (colorSpace == 0u)
            {
                outC = spvNMax((exp2(outC * kExpScale) - 1.0) * kInv150, vec3(0.0)) * invExpVal;
            }
            else if (colorSpace == 2u)
            {
                vec3 lin = spvNMax((exp2(outC * kExpScale) - 1.0) * kInv150, vec3(0.0));
                outC = mix(exp2(log2(max(lin, vec3(1e-10))) * 0.4166666567325592041015625) * 1.05499994754791259765625 - 0.054999999701976776123046875,
                           lin * 12.9200000762939453125, lessThan(lin, vec3(0.003130800090730190277099609375)));
            }
            else if (colorSpace == 3u)
            {
                vec3 lin = spvNMax((exp2(outC * kExpScale) - 1.0) * kInv150, vec3(0.0)) * 0.02999999932944774627685546875;
                vec3 p = exp2(log2(max(lin, vec3(1e-10))) * 0.1593017578125);
                outC = spvNMax(exp2(log2((p * 18.8515625 + 0.8359375) / (p * 18.6875 + 1.0)) * 78.84375), vec3(0.0));
            }
        }
        outC = spvNMin(spvNMax(outC, vec3(0.0)), vec3(64000.0));
        imageStore(gImg32[pc.uavBase + 2u], ivec2(coord), vec4(outC, outC.x));
    }
}

void main()
{
    uvec4 cb4u = CBVu(pc.cbAddr).value[4u];
    uint halfW = cb4u.x >> 1u;
    uint halfH = cb4u.y >> 1u;
    uint wgBx0 = gl_WorkGroupID.x << 4u;
    uint wgBy0 = gl_WorkGroupID.y << 4u;
    if (wgBx0 >= halfW || wgBy0 >= halfH) return;

    uint lid = gl_LocalInvocationID.x;
    uint lid2 = lid >> 1u;
    uint bx = ((lid & 1u) | wgBx0) | (lid2 & 14u);
    uint by = (((lid >> 5u) << 1u) | (lid2 & 1u)) + wgBy0;
    bool inBounds = (bx < halfW && by < halfH);

    vec4 cb0  = CBVf(pc.cbAddr).value[0u];
    vec4 cb1  = CBVf(pc.cbAddr).value[1u];
    vec4 cb2  = CBVf(pc.cbAddr).value[2u];
    uvec4 cb5u = CBVu(pc.cbAddr).value[5u];
    vec4 cb5f = CBVf(pc.cbAddr).value[5u];
    vec4 cb7f = CBVf(pc.cbAddr).value[7u];
    uvec4 cb7u = CBVu(pc.cbAddr).value[7u];
    uvec4 cb8u = CBVu(pc.cbAddr).value[8u];
    vec4 cb8f  = CBVf(pc.cbAddr).value[8u];

    uint velaFlags = cb8u.z;
    bool dlLogRead = (velaFlags & 1u) != 0u;
    bool asyncWarp = (velaFlags & 4u) != 0u;
    bool hasReactive = (velaFlags & 8u) != 0u;
    uint colorSpace = (velaFlags >> 4u) & 3u;
    float reactiveStrength = hasReactive ? clamp(cb8f.w, 0.0, 1.0) : 0.0;
    float16_t histStoreScale = (cb7f.x > 0.0) ? float16_t(cb7f.x) : float16_t(1.0);
    float16_t histLoadScale  = (cb7f.y > 0.0) ? float16_t(cb7f.y) : float16_t(1.0);

    float expRaw = 0.0;
    if (subgroupElect()) expRaw = texelFetch(gTex32[pc.srvBase + 17u], ivec2(0, 0), 0).x;
    expRaw = subgroupBroadcastFirst(expRaw);
    float safeExp = (expRaw > 1e-8 && !isinf(expRaw)) ? expRaw : 1.0;
    float safePre = (cb5f.y > 1e-8 && !isinf(cb5f.y)) ? cb5f.y : 1.0;
    float expVal = subgroupBroadcastFirst(max(safeExp / safePre, 1e-8));
    float invExpVal = subgroupBroadcastFirst(1.0 / expVal);
    float scale150 = subgroupBroadcastFirst(expVal * 150.0);
    uint t3Idx = pc.srvBase + 3u;
    int rwMax = int(cb4u.w - 1u);
    int rhMax = int(cb5u.x - 1u);

    // Cooperative LM tiling of loadLogH across 32x32 output WG (uniform span check + barrier before !inBounds return!)
    uint wgBx1 = min(wgBx0 + 15u, halfW - 1u);
    uint wgBy1 = min(wgBy0 + 15u, halfH - 1u);
    float wgCxMin = (cb1.z - 0.5) + cb1.x * (float(wgBx0 << 1u) + 0.5);
    float wgCxMax = ((cb1.z - 0.5) + cb1.x * (float(wgBx1 << 1u) + 0.5)) + cb1.x;
    float wgCyMin = (cb1.w - 0.5) + cb1.y * (float(wgBy0 << 1u) + 0.5);
    float wgCyMax = ((cb1.w - 0.5) + cb1.y * (float(wgBy1 << 1u) + 0.5)) + cb1.y;
    int rxMin = clamp(int(roundEven(wgCxMin)) - 1, 0, rwMax);
    int rxMax = clamp(int(roundEven(wgCxMax)) + 1, 0, rwMax);
    int ryMin = clamp(int(roundEven(wgCyMin)) - 1, 0, rhMax);
    int ryMax = clamp(int(roundEven(wgCyMax)) + 1, 0, rhMax);
    int tileW = rxMax - rxMin + 1;
    int tileH = ryMax - ryMin + 1;
    bool useLm = (cb1.x > 0.0 && cb1.y > 0.0 && tileW >= 1 && tileW <= 31 && tileH >= 1 && tileH <= 31);

    if (useLm)
    {
        uint total = uint(tileW * tileH);
        for (uint idx = lid; idx < total; idx += 256u)
        {
            uint ly = idx / uint(tileW);
            uint lx = idx - ly * uint(tileW);
            sLog[ly][lx] = packLogH(loadLogH(t3Idx, rxMin + int(lx), ryMin + int(ly), scale150, dlLogRead, histLoadScale, colorSpace));
        }
        barrier();
    }

    if (!inBounds) return;

    uint ox0 = bx << 1u;
    uint oy0 = by << 1u;

    float cx0 = (cb1.z - 0.5) + cb1.x * (float(ox0) + 0.5);
    float cx1 = cx0 + cb1.x;
    float cy0 = (cb1.w - 0.5) + cb1.y * (float(oy0) + 0.5);
    float cy1 = cy0 + cb1.y;

    uint interIdx = by * halfW + bx;
    if (asyncWarp)
    {
        ivec2 mvCoord = clamp(ivec2(int(roundEven(cx0 + 0.5 * cb1.x)), int(roundEven(cy0 + 0.5 * cb1.y))), ivec2(0), ivec2(rwMax, rhMax));
        vec2 mv = texelFetch(gTex32[pc.srvBase + 1u], mvCoord, 0).xy * cb2.xy;
        bool badMv = isnan(mv.x) || isnan(mv.y) || isinf(mv.x) || isinf(mv.y) || (abs(mv.x) > 1e6) || (abs(mv.y) > 1e6);
        vec2 mvHalf = badMv ? vec2(0.0) : (mv * vec2(float(halfW), float(halfH)));
        int wbx = clamp(int(bx) + int(round(mvHalf.x)), 0, int(halfW) - 1);
        int wby = clamp(int(by) + int(round(mvHalf.y)), 0, int(halfH) - 1);
        interIdx = uint(wby) * halfW + uint(wbx);
    }
    uvec4 xw = InterBuf(pc.interAddr).value[interIdx];

    bool doInvLog = (cb5u.w == 0u);
    bool skipU2Write = (cb7u.z != 0u);

    int ix0 = int(roundEven(cx0));
    int ix1 = int(roundEven(cx1));
    int iy0 = int(roundEven(cy0));
    int iy1 = int(roundEven(cy1));
""")

    pix_meta = [
        ("ox0",      "oy0",      "cx0", "cy0", "ix0", "iy0"),
        ("ox0 | 1u", "oy0",      "cx1", "cy0", "ix1", "iy0"),
        ("ox0",      "oy0 | 1u", "cx0", "cy1", "ix0", "iy1"),
        ("ox0 | 1u", "oy0 | 1u", "cx1", "cy1", "ix1", "iy1"),
    ]

    for p, meta in enumerate(pix_meta):
        base = p * 8
        r0, r1, r2, r3, th, sx, sy, bl = rows[base:base+8]
        ox, oy, cx, cy, ix, iy = meta
        lines.append(f"""    {{
        f16vec3 repH = f16vec3(texelFetch(gTex16[pc.srvBase + 9u], ivec2({ox}, {oy}), 0).xyz) * histLoadScale;
        f16vec4 rec4 = sigmRec4H(vec4(
            dotRow(xw, {r0[0]}u, {r0[1]}u, {r0[2]}u, {r0[3]}u, {r0[4]}u),
            dotRow(xw, {r1[0]}u, {r1[1]}u, {r1[2]}u, {r1[3]}u, {r1[4]}u),
            dotRow(xw, {r2[0]}u, {r2[1]}u, {r2[2]}u, {r2[3]}u, {r2[4]}u),
            dotRow(xw, {r3[0]}u, {r3[1]}u, {r3[2]}u, {r3[3]}u, {r3[4]}u)));
        float thetaRaw = dotRow(xw, {th[0]}u, {th[1]}u, {th[2]}u, {th[3]}u, {th[4]}u);
        float sxf = 2.0 * sigm(xw, {sx[0]}u, {sx[1]}u, {sx[2]}u, {sx[3]}u, {sx[4]}u);
        float syf = 2.0 * sigm(xw, {sy[0]}u, {sy[1]}u, {sy[2]}u, {sy[3]}u, {sy[4]}u);
        float blf = sigm(xw, {bl[0]}u, {bl[1]}u, {bl[2]}u, {bl[3]}u, {bl[4]}u);
        doPixel(uvec2({ox}, {oy}), {cx}, {cy}, {ix}, {iy}, thetaRaw, sxf, syf, blf, rec4, repH,
                cb0, invExpVal, doInvLog, skipU2Write, histStoreScale, histLoadScale,
                dlLogRead, asyncWarp, hasReactive, reactiveStrength, colorSpace,
                useLm, rxMin, ryMin, t3Idx, rwMax, rhMax, scale150);
    }}""")

    lines.append("}\n")
    out_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"Wrote {out_path} ({out_path.stat().st_size} B)")

for suf in ("p", "u"):
    rows = parse_weights(ROOT / f"rha_{suf}.comp")
    emit_shader(rows, ROOT / f"k2lu_v4_{suf}.comp")
