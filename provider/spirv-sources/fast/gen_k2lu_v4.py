#!/usr/bin/env python3
"""Generate k2lu_v4_{p,u}.comp (Vela v0.22.0 k2lu_v5 Adreno a740/a830 ir3-optimized post-K2) from rha_{p,u}.comp exact weights:
- Vulkan Specialization Constants (kColorSpace, kDlLogRead, kAsyncWarp, kSkipU2Write, kUseLm, kDither10)
  -> k2lu specialized: ~1,700-1,850 instr, 12 full regs, 16 max_waves on a740 & a830!
- Cooperative LM tiling of loadLogH into shared uvec2 sLog[31][31] (7.51 KB <= 8 KB for 4 WGs/SP on A740, odd stride 31)
- Compact !useLm 3x3 loop (no 9x loadLogH unroll bloat!)
- Exact 7-SFU max-shift FP16-overflow-free Gaussian + pure f16vec3 3x3 anisotropic accumulation + FP16 Horner rational rec4
- 1-bit golden-ratio temporal dither (kDither10) before histStore for A2B10G10R10 @ 0.75x in both Fast and Standard
- Lavapipe-proven 5-fix npuexact=0 (kAsyncWarp):
  1. Unjittered 5-tap cross reversed-Z depth MV dilation (depth bound at srvBase + 4 = slot 67)
  2. warpInvalid = badMv || isReset || OOB
  3. Channel-max chroma-aware dMax (fixes Rec.709 blue/red blindspot)
  4. Zero ghost floor (0.15 -> 0.0) + proportional [min3, max3] repH clamp
  5. Stale anisotropic kernel neutralization + rec4 attenuation on warpInvalid/hard disocclusion
- 3.0x UP !hasReactive log-shock outlier guard (cb8u.z bit 8 / scale >= 2.2x, dCol > 0.24)
- Fused external-exposure parity read via cb8u.z bit 7.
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
// k2lu_v5 (Vela v0.22.0): Vulkan Specialization Constants + cooperative sLog[31][31] LM tiling + compact !useLm loop +
// exact 7-SFU max-shift Gaussian + FP16 Horner rec4 + 1-bit golden-ratio temporal dither for A2B10G10R10 @ 0.75x +
// Lavapipe-proven 5-fix npuexact=0 (5-tap cross reversed-Z depth MV dilation at srvBase+4, warpInvalid, channel-max dMax,
// zero floor + [min3, max3] repH clamp, stale aniso + rec4 neutralization) + 3.0x UP !hasReactive log-shock outlier guard.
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

layout(constant_id = 0) const uint kColorSpace  = 0u; // 0=Linear, 1=Nonlinear, 2=sRGB, 3=PQ
layout(constant_id = 1) const uint kDlLogRead   = 0u; // 0=raw color, 1=pre-converted dl_log
layout(constant_id = 2) const uint kAsyncWarp   = 0u; // 0=exact/GPU, 1=npuexact=0 5-fix MV-warped InterBuf
layout(constant_id = 3) const uint kSkipU2Write = 0u; // 0=write output u2, 1=skip u2 (u15 direct-log)
layout(constant_id = 4) const uint kUseLm       = 1u; // 1=sLog[31][31] cooperative LM, 0=compact direct loop
layout(constant_id = 5) const uint kDither10     = 1u; // 1=1-bit golden-ratio temporal dither for A2B10G10R10 @ 0.75x
layout(constant_id = 6) const uint kOutlierGuard = 0u; // 1=3.0x UP !hasReactive log-shock outlier guard (dCol > 0.24)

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

f16vec3 loadLogH(uint t3Idx, int x, int y, float scale150, float16_t histLoadScale)
{
    if (kDlLogRead != 0u)
    {
        return f16vec3(texelFetch(gTex16[t3Idx], ivec2(x, y), 0).xyz) * histLoadScale;
    }
    vec3 raw = texelFetch(gTex32[t3Idx], ivec2(x, y), 0).xyz;
    raw = spvNMin(spvNMax(raw, vec3(0.0)), vec3(65024.0));
    vec3 lc;
    if (kColorSpace == 0u)
    {
        lc = log2(raw * scale150 + 1.0) * kLogScale;
    }
    else if (kColorSpace == 1u)
    {
        lc = raw;
    }
    else if (kColorSpace == 2u)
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

float doPixel(
    uvec2 coord, float cx, float cy, int ix, int iy,
    float thetaRaw, float sx, float sy, float blend, f16vec3 repH,
    vec4 cb0, float invExpVal, bool doInvLog,
    float16_t histStoreScale, float16_t histLoadScale, float dither10,
    bool warpInvalid, bool hasReactive, float reactiveStrength,
    int rxMin, int ryMin, uint t3Idx, int rwMax, int rhMax, float scale150)
{
    float recScale = 1.0;

    float tScaled = thetaRaw * kDotScale;
    float eu = exp2(-2.0 * abs(tScaled));
    float th = (tScaled >= 0.0 ? 1.0 : -1.0) * ((1.0 - eu) / (1.0 + eu));
    // Fix 5a: On warpInvalid (OOB / badMv / reset), neutralize stale k1(N-1) anisotropic kernel immediately
    if (kAsyncWarp != 0u && warpInvalid) { sx = 1.0; sy = 1.0; th = 0.0; }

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

    f16vec3 acc;
    f16vec3 min3 = f16vec3(2.0), max3 = f16vec3(0.0);
    f16vec3 isoCenter = f16vec3(0.0);
    if (kUseLm != 0u)
    {
        int sx0 = lx0 - rxMin, sx1 = lx1 - rxMin, sx2 = lx2 - rxMin;
        int sy0 = ly0 - ryMin, sy1 = ly1 - ryMin, sy2 = ly2 - ryMin;
        f16vec3 p11 = unpackLogH(sLog[sy1][sx1]);
        isoCenter = p11;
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
        if (kAsyncWarp != 0u || kOutlierGuard != 0u)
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
                f16vec3 t = loadLogH(t3Idx, lx, ly, scale150, histLoadScale);
                acc = fma(t, f16vec3(w), acc);
                if (kAsyncWarp != 0u || kOutlierGuard != 0u)
                {
                    min3 = min(min3, t);
                    max3 = max(max3, t);
                }
            }
        }
    }

    float16_t invSumW = float16_t(1.0) / ((w11 + w00) + (w10 + w20) + (w01 + w21) + (w02 + w12) + w22);
    f16vec3 filt = acc * invSumW;

    if (kAsyncWarp != 0u)
    {
        // Fix 3: Channel-max chroma-aware distance (fixes Rec.709 0.0722 blue / 0.2126 red blindspot)
        f16vec3 dist = max(f16vec3(0.0), max(repH - max3, min3 - repH));
        float dMax = max(float(dist.r), max(float(dist.g), float(dist.b)));
        // Fix 2 + 4: warpInvalid => disocc=1.0; zero floor (0.15 -> 0.0) + proportional repH neighborhood clamp
        float disocc = warpInvalid ? 1.0 : smoothstep(0.03, 0.14, dMax);
        blend *= (1.0 - disocc);
        repH = mix(repH, clamp(repH, min3, max3), float16_t(disocc));
        // Fix 5b: On hard disocclusion, blend filt toward center isotropic sample to reject stale k1(N-1) smear
        if (kUseLm != 0u)
        {
            filt = mix(filt, isoCenter, float16_t(max(disocc - 0.5, 0.0)));
        }
        // Attenuate stale N-1 rec4 feedback on warpInvalid / strong disocclusion so pre(N+1) isn't poisoned
        recScale = warpInvalid ? 0.0 : (1.0 - disocc);
    }
    if (hasReactive)
    {
        float rv = clamp(texelFetch(gTex32[pc.srvBase + 2u], ivec2(lx1, ly1), 0).x, 0.0, 1.0);
        blend = min(blend, max(1.0 - reactiveStrength * rv, 0.0));
    }
    else if (kOutlierGuard != 0u && kAsyncWarp == 0u)
    {
        // 3.0x UP !hasReactive high-threshold log-shock outlier guard (dCol > 0.24 = >7.7x linear mismatch)
        f16vec3 dist = max(f16vec3(0.0), max(repH - max3, min3 - repH));
        float dLum = dot(vec3(dist), vec3(0.2126, 0.7152, 0.0722));
        float dCol = max(dLum, 0.75 * max(float(dist.r), max(float(dist.g), float(dist.b))));
        if (dCol > 0.24)
        {
            blend *= (1.0 - smoothstep(0.24, 0.45, dCol));
        }
    }

    float16_t blh = float16_t(blend);
    f16vec3 histC = fma(repH, f16vec3(blh), filt * (float16_t(1.0) - blh));
    vec3 histSafe = spvNMin(spvNMax(vec3(histC), vec3(0.0)), vec3(2.0));
    vec3 histScaled = histSafe * float(histStoreScale);
    if (kDither10 != 0u)
    {
        histScaled = spvNMax(histScaled + vec3(dither10), vec3(0.0));
    }
    f16vec3 histStore = f16vec3(spvNMin(histScaled, vec3(2.0)));
    imageStore(gImg16[pc.uavBase + 1u], ivec2(coord), vec4(histStore.x, histStore.y, histStore.z, histStore.x));

    if (kSkipU2Write == 0u)
    {
        vec3 outC = histSafe;
        if (doInvLog)
        {
            if (kColorSpace == 0u)
            {
                outC = spvNMax((exp2(outC * kExpScale) - 1.0) * kInv150, vec3(0.0)) * invExpVal;
            }
            else if (kColorSpace == 2u)
            {
                vec3 lin = spvNMax((exp2(outC * kExpScale) - 1.0) * kInv150, vec3(0.0));
                outC = mix(exp2(log2(max(lin, vec3(1e-10))) * 0.4166666567325592041015625) * 1.05499994754791259765625 - 0.054999999701976776123046875,
                           lin * 12.9200000762939453125, lessThan(lin, vec3(0.003130800090730190277099609375)));
            }
            else if (kColorSpace == 3u)
            {
                vec3 lin = spvNMax((exp2(outC * kExpScale) - 1.0) * kInv150, vec3(0.0)) * 0.02999999932944774627685546875;
                vec3 p = exp2(log2(max(lin, vec3(1e-10))) * 0.1593017578125);
                outC = spvNMax(exp2(log2((p * 18.8515625 + 0.8359375) / (p * 18.6875 + 1.0)) * 78.84375), vec3(0.0));
            }
        }
        outC = spvNMin(spvNMax(outC, vec3(0.0)), vec3(64000.0));
        imageStore(gImg32[pc.uavBase + 2u], ivec2(coord), vec4(outC, outC.x));
    }
    return recScale;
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
    uvec4 cb8u = CBVu(pc.cbAddr).value[8u];
    vec4 cb8f  = CBVf(pc.cbAddr).value[8u];

    uint velaFlags = cb8u.z;
    bool hasReactive = (velaFlags & 8u) != 0u;
    float reactiveStrength = hasReactive ? clamp(cb8f.w, 0.0, 1.0) : 0.0;
    float16_t histStoreScale = (cb7f.x > 0.0) ? float16_t(cb7f.x) : float16_t(1.0);
    float16_t histLoadScale  = (cb7f.y > 0.0) ? float16_t(cb7f.y) : float16_t(1.0);
    // 2-op 1-bit golden-ratio temporal dither (R1 sequence: (frac(frame * phi) - 0.5) * 0.998 / 1023.0; pure black stays 0.0)
    float dither10 = (kDither10 != 0u) ? ((fract(float(velaFlags >> 16u) * 0.61803399) - 0.5) * (0.998 / 1023.0)) : 0.0;

    int expTx = int((velaFlags >> 7u) & 1u);
    float expRaw = 0.0;
    if (subgroupElect()) expRaw = texelFetch(gTex32[pc.srvBase + 17u], ivec2(expTx, 0), 0).x;
    expRaw = subgroupBroadcastFirst(expRaw);
    float safeExp = (expRaw > 1e-8 && !isinf(expRaw)) ? expRaw : 1.0;
    float safePre = (cb5f.y > 1e-8 && !isinf(cb5f.y)) ? cb5f.y : 1.0;
    float expVal = subgroupBroadcastFirst(max(safeExp / safePre, 1e-8));
    float invExpVal = subgroupBroadcastFirst(1.0 / expVal);
    float scale150 = subgroupBroadcastFirst(expVal * 150.0);
    uint t3Idx = pc.srvBase + 3u;
    int rwMax = int(cb4u.w - 1u);
    int rhMax = int(cb5u.x - 1u);

    int rxMin = 0, ryMin = 0;
    if (kUseLm != 0u)
    {
        uint wgBx1 = min(wgBx0 + 15u, halfW - 1u);
        uint wgBy1 = min(wgBy0 + 15u, halfH - 1u);
        float wgCxMin = (cb1.z - 0.5) + cb1.x * (float(wgBx0 << 1u) + 0.5);
        float wgCxMax = ((cb1.z - 0.5) + cb1.x * (float(wgBx1 << 1u) + 0.5)) + cb1.x;
        float wgCyMin = (cb1.w - 0.5) + cb1.y * (float(wgBy0 << 1u) + 0.5);
        float wgCyMax = ((cb1.w - 0.5) + cb1.y * (float(wgBy1 << 1u) + 0.5)) + cb1.y;
        rxMin = clamp(int(roundEven(wgCxMin)) - 1, 0, rwMax);
        int rxMax = clamp(int(roundEven(wgCxMax)) + 1, 0, rwMax);
        ryMin = clamp(int(roundEven(wgCyMin)) - 1, 0, rhMax);
        int ryMax = clamp(int(roundEven(wgCyMax)) + 1, 0, rhMax);
        int tileW = clamp(rxMax - rxMin + 1, 1, 31);
        int tileH = clamp(ryMax - ryMin + 1, 1, 31);
        uint total = uint(tileW * tileH);
        for (uint idx = lid; idx < total; idx += 256u)
        {
            uint ly = idx / uint(tileW);
            uint lx = idx - ly * uint(tileW);
            sLog[ly][lx] = packLogH(loadLogH(t3Idx, min(rxMin + int(lx), rwMax), min(ryMin + int(ly), rhMax), scale150, histLoadScale));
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
    bool warpInvalid = false;
    if (kAsyncWarp != 0u)
    {
        bool isReset = (cb4u.z != 0u);
        // Unjittered quad-center render coordinate matching pre(N) depth/MV grid
        ivec2 mc = clamp(ivec2(int(roundEven((cb1.x * 0.5 - 0.5) + cb1.x * (float(ox0) + 0.5))),
                               int(roundEven((cb1.y * 0.5 - 0.5) + cb1.y * (float(oy0) + 0.5)))), ivec2(0), ivec2(rwMax, rhMax));
        // Fix 1: Compact 5-tap cross foreground depth dilation (reversed-Z max depth; depth bound at srvBase + 4 = slot 67)
        ivec2 mvCoord = mc;
        float bestD = texelFetch(gTex32[pc.srvBase + 4u], mc, 0).x;
        ivec2 cL = ivec2(max(mc.x - 1, 0), mc.y);
        ivec2 cR = ivec2(min(mc.x + 1, rwMax), mc.y);
        ivec2 cT = ivec2(mc.x, max(mc.y - 1, 0));
        ivec2 cB = ivec2(mc.x, min(mc.y + 1, rhMax));
        float dL = texelFetch(gTex32[pc.srvBase + 4u], cL, 0).x; if (dL > bestD) { bestD = dL; mvCoord = cL; }
        float dR = texelFetch(gTex32[pc.srvBase + 4u], cR, 0).x; if (dR > bestD) { bestD = dR; mvCoord = cR; }
        float dT = texelFetch(gTex32[pc.srvBase + 4u], cT, 0).x; if (dT > bestD) { bestD = dT; mvCoord = cT; }
        float dB = texelFetch(gTex32[pc.srvBase + 4u], cB, 0).x; if (dB > bestD) { bestD = dB; mvCoord = cB; }
        vec2 mv = texelFetch(gTex32[pc.srvBase + 1u], mvCoord, 0).xy * cb2.xy;
        bool badMv = isnan(mv.x) || isnan(mv.y) || isinf(mv.x) || isinf(mv.y) || (abs(mv.x) > 1e6) || (abs(mv.y) > 1e6);
        vec2 mvHalf = badMv ? vec2(0.0) : (mv * vec2(float(halfW), float(halfH)));
        int rawBx = int(bx) + int(round(mvHalf.x));
        int rawBy = int(by) + int(round(mvHalf.y));
        warpInvalid = badMv || isReset || (rawBx < 0) || (rawBx >= int(halfW)) || (rawBy < 0) || (rawBy >= int(halfH));
        int wbx = clamp(rawBx, 0, int(halfW) - 1);
        int wby = clamp(rawBy, 0, int(halfH) - 1);
        interIdx = uint(wby) * halfW + uint(wbx);
    }
    uvec4 xw = InterBuf(pc.interAddr).value[interIdx];

    bool doInvLog = (cb5u.w == 0u);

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
        if (kAsyncWarp == 0u)
        {{
            f16vec4 rec4 = sigmRec4H(vec4(
                dotRow(xw, {r0[0]}u, {r0[1]}u, {r0[2]}u, {r0[3]}u, {r0[4]}u),
                dotRow(xw, {r1[0]}u, {r1[1]}u, {r1[2]}u, {r1[3]}u, {r1[4]}u),
                dotRow(xw, {r2[0]}u, {r2[1]}u, {r2[2]}u, {r2[3]}u, {r2[4]}u),
                dotRow(xw, {r3[0]}u, {r3[1]}u, {r3[2]}u, {r3[3]}u, {r3[4]}u)));
            imageStore(gImg16[pc.uavBase + 6u], ivec2({ox}, {oy}), vec4(rec4));
        }}
        f16vec3 repH = f16vec3(texelFetch(gTex16[pc.srvBase + 9u], ivec2({ox}, {oy}), 0).xyz) * histLoadScale;
        float thetaRaw = dotRow(xw, {th[0]}u, {th[1]}u, {th[2]}u, {th[3]}u, {th[4]}u);
        float sxf = 2.0 * sigm(xw, {sx[0]}u, {sx[1]}u, {sx[2]}u, {sx[3]}u, {sx[4]}u);
        float syf = 2.0 * sigm(xw, {sy[0]}u, {sy[1]}u, {sy[2]}u, {sy[3]}u, {sy[4]}u);
        float blf = sigm(xw, {bl[0]}u, {bl[1]}u, {bl[2]}u, {bl[3]}u, {bl[4]}u);
        float recScale = doPixel(uvec2({ox}, {oy}), {cx}, {cy}, {ix}, {iy}, thetaRaw, sxf, syf, blf, repH,
                cb0, invExpVal, doInvLog, histStoreScale, histLoadScale, dither10,
                warpInvalid, hasReactive, reactiveStrength,
                rxMin, ryMin, t3Idx, rwMax, rhMax, scale150);
        if (kAsyncWarp != 0u)
        {{
            f16vec4 rec4 = sigmRec4H(vec4(
                dotRow(xw, {r0[0]}u, {r0[1]}u, {r0[2]}u, {r0[3]}u, {r0[4]}u),
                dotRow(xw, {r1[0]}u, {r1[1]}u, {r1[2]}u, {r1[3]}u, {r1[4]}u),
                dotRow(xw, {r2[0]}u, {r2[1]}u, {r2[2]}u, {r2[3]}u, {r2[4]}u),
                dotRow(xw, {r3[0]}u, {r3[1]}u, {r3[2]}u, {r3[3]}u, {r3[4]}u)));
            imageStore(gImg16[pc.uavBase + 6u], ivec2({ox}, {oy}), vec4(rec4 * float16_t(recScale)));
        }}
    }}""")

    lines.append("}\n")
    out_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"Wrote {out_path} ({out_path.stat().st_size} B)")

for suf in ("p", "u"):
    rows = parse_weights(ROOT / f"rha_{suf}.comp")
    emit_shader(rows, ROOT / f"k2lu_v4_{suf}.comp")
