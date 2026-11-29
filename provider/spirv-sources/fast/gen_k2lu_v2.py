#!/usr/bin/env python3
"""Generate register-lean, LDS-tiled, 5-exp2 Gaussian k2lu_v2_{p,u}.comp from rha_{p,u}.comp exact weights."""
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
// k2lu_v2: Cooperative LDS render-color+log2 tile, immediate per-pixel imageStore,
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

shared f16vec4 sTile[36 * 36];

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

vec3 fetchLog(int rx, int ry, int rxMin, int ryMin, int tileW, bool useLds,
              uint t3Idx, int rwMax, int rhMax, float scale150)
{
    if (useLds)
    {
        return vec3(sTile[(ry - ryMin) * tileW + (rx - rxMin)].xyz);
    }
    int cx = clamp(rx, 0, rwMax);
    int cy = clamp(ry, 0, rhMax);
    vec3 raw = texelFetch(gTex32[t3Idx], ivec2(cx, cy), 0).xyz;
    return spvNMax(log2(raw * scale150 + 1.0) * kLogScale, vec3(0.0));
}

float q4(float v)
{
    float v2 = v * v;
    return v2 * v2;
}

void doPixel(
    uvec2 coord, uvec4 xw,
    float thetaRaw, float sx, float sy, float blend, vec4 rec4,
    vec4 cb0, vec4 cb1,
    int rxMin, int ryMin, int tileW, bool useLds,
    uint t3Idx, int rwMax, int rhMax,
    float expVal, float scale150, bool doInvLog)
{
    // Immediately write recurrent output to free rec4 registers!
    imageStore(gImg16[pc.uavBase + 6u], ivec2(coord), rec4);

    // 1-exp2 overflow-proof exact tanh(thetaRaw * kDotScale * ln2)
    float tScaled = thetaRaw * kDotScale;
    float eu = exp2(-2.0 * abs(tScaled));
    float th = (tScaled >= 0.0 ? 1.0 : -1.0) * ((1.0 - eu) / (1.0 + eu));

    float a = sx * sx;
    float b = sy * sy;
    float c = (2.0 * th) * sx * sy;

    float cx = (cb1.z - 0.5) + cb1.x * (float(coord.x) + 0.5);
    float cy = (cb1.w - 0.5) + cb1.y * (float(coord.y) + 0.5);
    int ix = int(roundEven(cx));
    int iy = int(roundEven(cy));

    float hx = cb0.z;
    float hy = cb0.w;
    float dx0 = (float(ix) - cx) * hx;
    float dy0 = (float(iy) - cy) * hy;

    // Exact 5-exp2 quarter-exponent 3x3 Gaussian (overflow/underflow-proof up to 3x+ UltraPerf!)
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

    vec3 acc = fetchLog(ix, iy, rxMin, ryMin, tileW, useLds, t3Idx, rwMax, rhMax, scale150);
    acc += fetchLog(ix - 1, iy - 1, rxMin, ryMin, tileW, useLds, t3Idx, rwMax, rhMax, scale150) * w00;
    acc += fetchLog(ix,     iy - 1, rxMin, ryMin, tileW, useLds, t3Idx, rwMax, rhMax, scale150) * w10;
    acc += fetchLog(ix + 1, iy - 1, rxMin, ryMin, tileW, useLds, t3Idx, rwMax, rhMax, scale150) * w20;
    acc += fetchLog(ix - 1, iy,     rxMin, ryMin, tileW, useLds, t3Idx, rwMax, rhMax, scale150) * w01;
    acc += fetchLog(ix + 1, iy,     rxMin, ryMin, tileW, useLds, t3Idx, rwMax, rhMax, scale150) * w21;
    acc += fetchLog(ix - 1, iy + 1, rxMin, ryMin, tileW, useLds, t3Idx, rwMax, rhMax, scale150) * w02;
    acc += fetchLog(ix,     iy + 1, rxMin, ryMin, tileW, useLds, t3Idx, rwMax, rhMax, scale150) * w12;
    acc += fetchLog(ix + 1, iy + 1, rxMin, ryMin, tileW, useLds, t3Idx, rwMax, rhMax, scale150) * w22;

    float invSumW = 1.0 / (1.0 + w00 + w10 + w20 + w01 + w21 + w02 + w12 + w22);
    vec3 filt = acc * invSumW;

    vec3 rep = vec3(f16vec3(texelFetch(gTex16[pc.srvBase + 9u], ivec2(coord), 0).xyz));
    vec3 histC = rep * blend + filt * (1.0 - blend);
    imageStore(gImg32[pc.uavBase + 1u], ivec2(coord), vec4(histC, histC.x));

    vec3 outC = histC;
    if (doInvLog)
    {
        outC = spvNMax((exp2(histC * kExpScale) - 1.0) * kInv150, vec3(0.0)) / expVal;
    }
    outC = spvNMin(spvNMax(outC, vec3(0.0)), vec3(64000.0));
    imageStore(gImg32[pc.uavBase + 2u], ivec2(coord), vec4(outC, outC.x));
}

void main()
{
    vec4 cb0 = CBVf(pc.cbAddr).value[0u];
    vec4 cb1 = CBVf(pc.cbAddr).value[1u];
    uvec4 cb4u = CBVu(pc.cbAddr).value[4u];
    uvec4 cb5u = CBVu(pc.cbAddr).value[5u];
    vec4 cb5f = CBVf(pc.cbAddr).value[5u];

    float expVal = texelFetch(gTex32[pc.srvBase + 17u], ivec2(0, 0), 0).x / cb5f.y;
    float scale150 = expVal * 150.0;
    uint t3Idx = pc.srvBase + 3u;
    int rwMax = int(cb4u.w - 1u);
    int rhMax = int(cb5u.x - 1u);

    // Cooperative workgroup LDS load of render-color + log2 tile
    uint gx0 = gl_WorkGroupID.x << 5u;
    uint gy0 = gl_WorkGroupID.y << 5u;
    int rxMin = int(roundEven((cb1.z - 0.5) + cb1.x * (float(gx0) + 0.5))) - 1;
    int rxMax = int(roundEven((cb1.z - 0.5) + cb1.x * (float(gx0 + 31u) + 0.5))) + 1;
    int ryMin = int(roundEven((cb1.w - 0.5) + cb1.y * (float(gy0) + 0.5))) - 1;
    int ryMax = int(roundEven((cb1.w - 0.5) + cb1.y * (float(gy0 + 31u) + 0.5))) + 1;
    int tileW = rxMax - rxMin + 1;
    int tileH = ryMax - ryMin + 1;
    bool useLds = (tileW > 0 && tileH > 0 && tileW <= 36 && tileH <= 36);

    if (useLds)
    {
        int total = tileW * tileH;
        for (int idx = int(gl_LocalInvocationID.x); idx < total; idx += 256)
        {
            int ty = idx / tileW;
            int tx = idx - ty * tileW;
            int px = clamp(rxMin + tx, 0, rwMax);
            int py = clamp(ryMin + ty, 0, rhMax);
            vec3 raw = texelFetch(gTex32[t3Idx], ivec2(px, py), 0).xyz;
            vec3 lc = spvNMax(log2(raw * scale150 + 1.0) * kLogScale, vec3(0.0));
            sTile[idx] = f16vec4(float16_t(lc.x), float16_t(lc.y), float16_t(lc.z), float16_t(0.0));
        }
    }
    barrier();

    uint halfW = cb4u.x >> 1u;
    uint halfH = cb4u.y >> 1u;
    uint lid = gl_LocalInvocationID.x;
    uint lid2 = lid >> 1u;
    uint bx = ((lid & 1u) | (gl_WorkGroupID.x << 4u)) | (lid2 & 14u);
    uint by = (((lid >> 5u) << 1u) | (lid2 & 1u)) + (gl_WorkGroupID.y << 4u);
    if (bx >= halfW || by >= halfH) return;

    uvec4 xw = InterBuf(pc.interAddr).value[by * halfW + bx];
    bool doInvLog = (cb5u.w == 0u);
    uint ox0 = bx << 1u;
    uint oy0 = by << 1u;
""")

    coords = [
        ("ox0", "oy0"),
        ("ox0 | 1u", "oy0"),
        ("ox0", "oy0 | 1u"),
        ("ox0 | 1u", "oy0 | 1u"),
    ]
    for p in range(4):
        base = p * 8
        r0, r1, r2, r3, th, sx, sy, bl = rows[base:base+8]
        cx_expr, cy_expr = coords[p]
        lines.append(f"""    {{
        vec4 rec4 = vec4(f16vec4(
            float16_t(sigm(xw, {r0[0]}u, {r0[1]}u, {r0[2]}u, {r0[3]}u, {r0[4]}u)),
            float16_t(sigm(xw, {r1[0]}u, {r1[1]}u, {r1[2]}u, {r1[3]}u, {r1[4]}u)),
            float16_t(sigm(xw, {r2[0]}u, {r2[1]}u, {r2[2]}u, {r2[3]}u, {r2[4]}u)),
            float16_t(sigm(xw, {r3[0]}u, {r3[1]}u, {r3[2]}u, {r3[3]}u, {r3[4]}u))));
        float th = dotRow(xw, {th[0]}u, {th[1]}u, {th[2]}u, {th[3]}u, {th[4]}u);
        float sx = 2.0 * sigm(xw, {sx[0]}u, {sx[1]}u, {sx[2]}u, {sx[3]}u, {sx[4]}u);
        float sy = 2.0 * sigm(xw, {sy[0]}u, {sy[1]}u, {sy[2]}u, {sy[3]}u, {sy[4]}u);
        float bl = sigm(xw, {bl[0]}u, {bl[1]}u, {bl[2]}u, {bl[3]}u, {bl[4]}u);
        doPixel(uvec2({cx_expr}, {cy_expr}), xw, th, sx, sy, bl, rec4, cb0, cb1,
                rxMin, ryMin, tileW, useLds, t3Idx, rwMax, rhMax, expVal, scale150, doInvLog);
    }}""")

    lines.append("}\n")
    out_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"Wrote {out_path} ({out_path.stat().st_size} B)")

for suf in ("p", "u"):
    rows = parse_weights(ROOT / f"rha_{suf}.comp")
    emit_shader(rows, ROOT / f"k2lu_v2_{suf}.comp")
