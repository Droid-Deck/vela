#!/usr/bin/env python3
"""Generate zero-LDS, FP16-cached, 5-exp2 Gaussian k2lu_v3_{p,u}.comp from rha_{p,u}.comp exact weights.
Fixes k2lu_v2's Adreno 740 LDS occupancy collapse:
  - 0 B shared memory, no barrier() -> full wave occupancy on Adreno 740
  - Named f16vec3 4x4 render-color log cache (no dynamic indexing -> zero scratch/lmem, 24 regs vs 48 in rha)
  - Skips fetching col 3 / row 3 when dx1 == 0 / dy1 == 0 (saves 25-44% texelFetch + log2)
  - Immediate per-pixel imageStore(rec4) to keep peak register pressure minimal
  - Exact 5-exp2 quarter-exponent 3x3 anisotropic Gaussian + 1-exp2 overflow-proof tanh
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
// k2lu_v3: Zero-LDS FP16 4x4 register log-cache, conditional col/row-3 skip, immediate rec4 imageStore,
// exact 5-exp2 quarter-exponent 3x3 anisotropic Gaussian, 1-exp2 overflow-proof tanh.
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_8bit_storage : require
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

const float kLogScale = 0.08137547969818115234375;
const float kExpScale = 12.28870391845703125;
const float kInv150   = 0.006666666828095912933349609375;
const float kDotScale = 0.0007044409285299479961395263671875;
const float kGaussK   = -3.2654933929443359375;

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

f16vec3 loadLogH(uint t3Idx, int x, int y, float scale150)
{
    vec3 raw = texelFetch(gTex32[t3Idx], ivec2(x, y), 0).xyz;
    vec3 lc = spvNMax(log2(raw * scale150 + 1.0) * kLogScale, vec3(0.0));
    return f16vec3(lc);
}

float q4(float v)
{
    float v2 = v * v;
    return v2 * v2;
}

void doPixel(
    uvec2 coord, float cx, float cy, int ix, int iy,
    float thetaRaw, float sx, float sy, float blend, vec4 rec4, f16vec3 repH,
    vec4 cb0, float invExpVal, bool doInvLog,
    f16vec3 c00, f16vec3 c10, f16vec3 c20,
    f16vec3 c01, f16vec3 c11, f16vec3 c21,
    f16vec3 c02, f16vec3 c12, f16vec3 c22)
{
    imageStore(gImg16[pc.uavBase + 6u], ivec2(coord), rec4);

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

    float alpha = (kGaussK * hx) * (2.0 * a * dx0 + c * dy0);
    float beta  = (kGaussK * a) * (hx * hx);
    float gamma = (kGaussK * hy) * (2.0 * b * dy0 + c * dx0);
    float delta = (kGaussK * b) * (hy * hy);
    float eps   = (kGaussK * c) * (hx * hy);

    float Ax = exp2(0.25 * alpha); float invAx = 1.0 / Ax;
    float Bx = exp2(0.25 * beta);
    float Ay = exp2(0.25 * gamma); float invAy = 1.0 / Ay;
    float By = exp2(0.25 * delta);
    float Cq = exp2(0.25 * eps);   float invCq = 1.0 / Cq;

    float xm = invAx * Bx;
    float xp = Ax * Bx;
    float ym = invAy * By;
    float yp = Ay * By;

    float w00 = q4((xm * ym) * Cq);
    float w10 = q4(ym);
    float w20 = q4((xp * ym) * invCq);
    float w01 = q4(xm);
    float w21 = q4(xp);
    float w02 = q4((xm * yp) * invCq);
    float w12 = q4(yp);
    float w22 = q4((xp * yp) * Cq);

    vec3 acc = vec3(c11);
    acc += vec3(c00) * w00;
    acc += vec3(c10) * w10;
    acc += vec3(c20) * w20;
    acc += vec3(c01) * w01;
    acc += vec3(c21) * w21;
    acc += vec3(c02) * w02;
    acc += vec3(c12) * w12;
    acc += vec3(c22) * w22;

    float invSumW = 1.0 / (1.0 + w00 + w10 + w20 + w01 + w21 + w02 + w12 + w22);
    vec3 filt = acc * invSumW;

    vec3 rep = vec3(repH);
    vec3 histC = rep * blend + filt * (1.0 - blend);
    imageStore(gImg32[pc.uavBase + 1u], ivec2(coord), vec4(histC, histC.x));

    vec3 outC = histC;
    if (doInvLog)
    {
        outC = spvNMax((exp2(histC * kExpScale) - 1.0) * kInv150, vec3(0.0)) * invExpVal;
    }
    outC = spvNMin(spvNMax(outC, vec3(0.0)), vec3(64000.0));
    imageStore(gImg32[pc.uavBase + 2u], ivec2(coord), vec4(outC, outC.x));
}

void main()
{
    uvec4 cb4u = CBVu(pc.cbAddr).value[4u];
    uint halfW = cb4u.x >> 1u;
    uint halfH = cb4u.y >> 1u;
    uint lid = gl_LocalInvocationID.x;
    uint lid2 = lid >> 1u;
    uint bx = ((lid & 1u) | (gl_WorkGroupID.x << 4u)) | (lid2 & 14u);
    uint by = (((lid >> 5u) << 1u) | (lid2 & 1u)) + (gl_WorkGroupID.y << 4u);
    if (bx >= halfW || by >= halfH) return;

    vec4 cb0 = CBVf(pc.cbAddr).value[0u];
    vec4 cb1 = CBVf(pc.cbAddr).value[1u];
    uvec4 cb5u = CBVu(pc.cbAddr).value[5u];
    vec4 cb5f = CBVf(pc.cbAddr).value[5u];

    uvec4 xw = InterBuf(pc.interAddr).value[by * halfW + bx];

    float expVal = texelFetch(gTex32[pc.srvBase + 17u], ivec2(0, 0), 0).x / cb5f.y;
    float invExpVal = 1.0 / expVal;
    float scale150 = expVal * 150.0;
    uint t3Idx = pc.srvBase + 3u;
    int rwMax = int(cb4u.w - 1u);
    int rhMax = int(cb5u.x - 1u);
    bool doInvLog = (cb5u.w == 0u);

    uint ox0 = bx << 1u;
    uint oy0 = by << 1u;

    // Prefetch all 4 reprojected history pixels upfront to hide texture latency
    f16vec3 rep0 = f16vec3(texelFetch(gTex16[pc.srvBase + 9u], ivec2(ox0,      oy0),      0).xyz);
    f16vec3 rep1 = f16vec3(texelFetch(gTex16[pc.srvBase + 9u], ivec2(ox0 | 1u, oy0),      0).xyz);
    f16vec3 rep2 = f16vec3(texelFetch(gTex16[pc.srvBase + 9u], ivec2(ox0,      oy0 | 1u), 0).xyz);
    f16vec3 rep3 = f16vec3(texelFetch(gTex16[pc.srvBase + 9u], ivec2(ox0 | 1u, oy0 | 1u), 0).xyz);

    float cx0 = (cb1.z - 0.5) + cb1.x * (float(ox0) + 0.5);
    float cx1 = cx0 + cb1.x;
    float cy0 = (cb1.w - 0.5) + cb1.y * (float(oy0) + 0.5);
    float cy1 = cy0 + cb1.y;

    int ix0 = int(roundEven(cx0));
    int ix1 = int(roundEven(cx1));
    int iy0 = int(roundEven(cy0));
    int iy1 = int(roundEven(cy1));
    bool shiftX = (ix1 != ix0);
    bool shiftY = (iy1 != iy0);

    int x0 = clamp(ix0 - 1, 0, rwMax);
    int x1 = clamp(ix0,     0, rwMax);
    int x2 = clamp(ix0 + 1, 0, rwMax);
    int x3 = clamp(ix1 + 1, 0, rwMax);
    int y0 = clamp(iy0 - 1, 0, rhMax);
    int y1 = clamp(iy0,     0, rhMax);
    int y2 = clamp(iy0 + 1, 0, rhMax);
    int y3 = clamp(iy1 + 1, 0, rhMax);

    f16vec3 p00 = loadLogH(t3Idx, x0, y0, scale150);
    f16vec3 p10 = loadLogH(t3Idx, x1, y0, scale150);
    f16vec3 p20 = loadLogH(t3Idx, x2, y0, scale150);
    f16vec3 p01 = loadLogH(t3Idx, x0, y1, scale150);
    f16vec3 p11 = loadLogH(t3Idx, x1, y1, scale150);
    f16vec3 p21 = loadLogH(t3Idx, x2, y1, scale150);
    f16vec3 p02 = loadLogH(t3Idx, x0, y2, scale150);
    f16vec3 p12 = loadLogH(t3Idx, x1, y2, scale150);
    f16vec3 p22 = loadLogH(t3Idx, x2, y2, scale150);

    f16vec3 p30 = p20, p31 = p21, p32 = p22;
    if (shiftX)
    {
        p30 = loadLogH(t3Idx, x3, y0, scale150);
        p31 = loadLogH(t3Idx, x3, y1, scale150);
        p32 = loadLogH(t3Idx, x3, y2, scale150);
    }
    f16vec3 p03 = p02, p13 = p12, p23 = p22, p33 = p32;
    if (shiftY)
    {
        p03 = loadLogH(t3Idx, x0, y3, scale150);
        p13 = loadLogH(t3Idx, x1, y3, scale150);
        p23 = loadLogH(t3Idx, x2, y3, scale150);
        if (shiftX) p33 = loadLogH(t3Idx, x3, y3, scale150);
    }
""")

    # Pixel (0,0): p00..p22
    # Pixel (1,0): shiftX ? (p10..p32) : (p00..p22)
    # Pixel (0,1): shiftY ? (p01..p23) : (p00..p22)
    # Pixel (1,1): shiftX + shiftY select
    pix_meta = [
        ("ox0",      "oy0",      "cx0", "cy0", "ix0", "iy0",
         "p00", "p10", "p20", "p01", "p11", "p21", "p02", "p12", "p22"),
        ("ox0 | 1u", "oy0",      "cx1", "cy0", "ix1", "iy0",
         "shiftX ? p10 : p00", "shiftX ? p20 : p10", "shiftX ? p30 : p20",
         "shiftX ? p11 : p01", "shiftX ? p21 : p11", "shiftX ? p31 : p21",
         "shiftX ? p12 : p02", "shiftX ? p22 : p12", "shiftX ? p32 : p22"),
        ("ox0",      "oy0 | 1u", "cx0", "cy1", "ix0", "iy1",
         "shiftY ? p01 : p00", "shiftY ? p11 : p10", "shiftY ? p21 : p20",
         "shiftY ? p02 : p01", "shiftY ? p12 : p11", "shiftY ? p22 : p21",
         "shiftY ? p03 : p02", "shiftY ? p13 : p12", "shiftY ? p23 : p22"),
        ("ox0 | 1u", "oy0 | 1u", "cx1", "cy1", "ix1", "iy1",
         "shiftY ? (shiftX ? p11 : p01) : (shiftX ? p10 : p00)",
         "shiftY ? (shiftX ? p21 : p11) : (shiftX ? p20 : p10)",
         "shiftY ? (shiftX ? p31 : p21) : (shiftX ? p30 : p20)",
         "shiftY ? (shiftX ? p12 : p02) : (shiftX ? p11 : p01)",
         "shiftY ? (shiftX ? p22 : p12) : (shiftX ? p21 : p11)",
         "shiftY ? (shiftX ? p32 : p22) : (shiftX ? p31 : p21)",
         "shiftY ? (shiftX ? p13 : p03) : (shiftX ? p12 : p02)",
         "shiftY ? (shiftX ? p23 : p13) : (shiftX ? p22 : p12)",
         "shiftY ? (shiftX ? p33 : p23) : (shiftX ? p32 : p22)"),
    ]

    for p in range(4):
        base = p * 8
        r0, r1, r2, r3, th, sx, sy, bl = rows[base:base+8]
        ox, oy, cx, cy, ix, iy, *c9 = pix_meta[p]
        lines.append(f"""    {{
        vec4 rec4 = vec4(f16vec4(
            float16_t(sigm(xw, {r0[0]}u, {r0[1]}u, {r0[2]}u, {r0[3]}u, {r0[4]}u)),
            float16_t(sigm(xw, {r1[0]}u, {r1[1]}u, {r1[2]}u, {r1[3]}u, {r1[4]}u)),
            float16_t(sigm(xw, {r2[0]}u, {r2[1]}u, {r2[2]}u, {r2[3]}u, {r2[4]}u)),
            float16_t(sigm(xw, {r3[0]}u, {r3[1]}u, {r3[2]}u, {r3[3]}u, {r3[4]}u))));
        float thetaRaw = dotRow(xw, {th[0]}u, {th[1]}u, {th[2]}u, {th[3]}u, {th[4]}u);
        float sxf = 2.0 * sigm(xw, {sx[0]}u, {sx[1]}u, {sx[2]}u, {sx[3]}u, {sx[4]}u);
        float syf = 2.0 * sigm(xw, {sy[0]}u, {sy[1]}u, {sy[2]}u, {sy[3]}u, {sy[4]}u);
        float blf = sigm(xw, {bl[0]}u, {bl[1]}u, {bl[2]}u, {bl[3]}u, {bl[4]}u);
        doPixel(uvec2({ox}, {oy}), {cx}, {cy}, {ix}, {iy}, thetaRaw, sxf, syf, blf, rec4, rep{p},
                cb0, invExpVal, doInvLog,
                {c9[0]}, {c9[1]}, {c9[2]},
                {c9[3]}, {c9[4]}, {c9[5]},
                {c9[6]}, {c9[7]}, {c9[8]});
    }}""")
    lines.append("}\n")
    out_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"Wrote {out_path} ({out_path.stat().st_size} B)")

for suf in ("p", "u"):
    rows = parse_weights(ROOT / f"rha_{suf}.comp")
    emit_shader(rows, ROOT / f"k2lu_v3_{suf}.comp")
