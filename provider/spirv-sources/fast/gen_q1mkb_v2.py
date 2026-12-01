#!/usr/bin/env python3
"""Generate optimized q1mkb_v2_{p,u}.comp from q1mkb_{p,u}.comp exact weights:
- local_size_x = 128 + pre_wg (wy = gl_WorkGroupID.y << 1) -> 0% dead threads (vs 75% dead!)
- Strip 180 lines of dead 3x3 depth texelFetch + 26 lines of dead Catmull-Rom math
- Uniform sameExp fast path skips 24 exp2/log2 per thread when exposure unchanged
- Packed f16vec2 16x28 matmul (2x Adreno FP16 ALU throughput, half regs)
- 128-bit uvec4 coalesced stores for X0 and HTP DMA-BUF
"""
import re, struct, pathlib, numpy as np

ROOT = pathlib.Path(r"C:\src\ext\fsr4r\PUB\r0101\provider\spirv-sources\fast")

def u32_to_f32(h):
    return struct.unpack("<f", struct.pack("<I", int(h, 16)))[0]

def parse_q1mkb_weights(path: pathlib.Path):
    txt = path.read_text()
    # Extract all 16 rows (_t00.._t33), each has 4 blocks of 7 weights (a.x, a.y, b.x, b.y, cc.x, cc.y, d.x)
    blocks = re.findall(
        r'vec2 a = vec2\(uintBitsToFloat\(0x([0-9a-f]+)u\), uintBitsToFloat\(0x([0-9a-f]+)u\)\); '
        r'vec2 b = vec2\(uintBitsToFloat\(0x([0-9a-f]+)u\), uintBitsToFloat\(0x([0-9a-f]+)u\)\); '
        r'vec2 cc = vec2\(uintBitsToFloat\(0x([0-9a-f]+)u\), uintBitsToFloat\(0x([0-9a-f]+)u\)\); '
        r'vec2 d = vec2\(uintBitsToFloat\(0x([0-9a-f]+)u\), uintBitsToFloat\(0x([0-9a-f]+)u\)\);',
        txt
    )
    assert len(blocks) == 64, f"Expected 64 weight blocks (16*4) in {path}, got {len(blocks)}"
    rows = []
    for r in range(16):
        w = []
        for k in range(4):
            vals = [u32_to_f32(h) for h in blocks[r * 4 + k]]
            assert vals[7] == 0.0
            w.extend(vals[:7])
        rows.append(w)
    return rows

def verify_fp16_matmul(rows, name):
    W32 = np.array(rows, dtype=np.float32)
    W16 = W32.astype(np.float16)
    # Check if weights are exact FP16
    w_diff = np.abs(W32 - W16.astype(np.float32)).max()
    rng = np.random.default_rng(7)
    X16 = rng.uniform(-1.0, 1.0, (28, 4096)).astype(np.float16)
    Y32 = W32 @ X16.astype(np.float32)
    # Simulate f16vec2 pairwise FMA accumulation
    acc0 = np.zeros((16, 4096), dtype=np.float16)
    acc1 = np.zeros((16, 4096), dtype=np.float16)
    for k in range(0, 28, 2):
        acc0 = (acc0 + W16[:, k:k+1] * X16[k:k+1, :]).astype(np.float16)
        acc1 = (acc1 + W16[:, k+1:k+2] * X16[k+1:k+2, :]).astype(np.float16)
    Y16 = acc0.astype(np.float32) + acc1.astype(np.float32)
    q32 = np.clip(np.rint(Y32 * 64.0), -128, 127)
    q16 = np.clip(np.rint(Y16 * 64.0), -128, 127)
    err_f = np.abs(Y32 - Y16).max()
    err_q = np.abs(q32 - q16).max()
    exact_pct = (q32 == q16).mean() * 100.0
    print(f"{name}: weight_fp16_diff={w_diff:.1e} max_float_err={err_f:.4e} max_int8_err={int(err_q)} exact_int8={exact_pct:.2f}%")

def emit_q1mkb_v2(rows, out_path: pathlib.Path):
    hdr = r"""#version 450
// Derived from AMD FidelityFX SDK shaders (MIT); see ../amd/NOTICE.md. Modifications: GPL-3.0.
// q1mkb_v2: local_size_x=128 + pre_wg (0% dead threads), dead depth/Catmull-Rom stripped,
// uniform sameExp fast path, packed f16vec2 16x28 matmul, 128-bit uvec4 stores.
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
vec2 gInvRender, gInvOut;

const float kLogScale = 0.08137547969818115234375;
const float kExpScale = 12.28870391845703125;
const float kInv150   = 0.006666666828095912933349609375;
const float kGaussK   = -3.2654933929443359375;

void mvpart(uint ma, uint mb, out bool valid, out float mvpx, out float mvpy)
{
    vec2 mv = texelFetch(gTex32[pc.srvBase + 1u], ivec2(ma, mb), 0).xy * cb2.xy;
    bool bad = isnan(mv.x) || isnan(mv.y) || isinf(mv.x) || isinf(mv.y) || (mv.x > 1000000.0) || (mv.y > 1000000.0);
    valid = !bad;
    float mx = bad ? 0.0 : mv.x;
    float my = bad ? 0.0 : mv.y;
    mvpx = ((abs(mx) <= (cb0.x * 0.03125)) ? 0.0 : mx) * float(cb4u.x);
    mvpy = ((abs(my) <= (cb0.y * 0.03125)) ? 0.0 : my) * float(cb4u.y);
}

void frontpix(uint px, uint py, float uC, float vC, float16_t maxW,
              bool mvValid, float mvpx, float mvpy,
              out f16vec4 fA, out f16vec3 fB)
{
    vec3 ltb = textureLod(sampler2D(gTex32[pc.srvBase + 3u], gSamp), vec2(uC, vC), 0.0).xyz;
    f16vec3 curLog = f16vec3(max(log2(ltb * gScale150 + 1.0) * kLogScale, vec3(0.0)));

    bool isReset = (cb4u.z != 0u);
    f16vec3 fbLog = isReset ? curLog : f16vec3(0.0);
    f16vec3 repLog = fbLog;
    f16vec4 recVal = f16vec4(0.0);

    if (mvValid && !isReset)
    {
        float rx = mvpx + float(px);
        float ry = mvpy + float(py);
        f16vec3 hLog = fbLog;
        if (rx >= 0.0 && rx <= float(cb4u.x - 1u) && ry >= 0.0 && ry <= float(cb4u.y - 1u))
        {
            vec2 uvH = vec2(rx + 0.5, ry + 0.5) * gInvOut;
            hLog = f16vec3(textureLod(sampler2D(gTex16[pc.srvBase], gSamp), uvH, 0.0).xyz);
            recVal = f16vec4(textureLod(sampler2D(gTex16[pc.srvBase + 4u], gSamp), uvH, 0.0));
        }
        f16vec3 adjLog;
        if (gSameExp)
        {
            adjLog = max(hLog, f16vec3(0.0));
        }
        else
        {
            vec3 lin = max((exp2(max(vec3(hLog), vec3(0.0)) * kExpScale) - 1.0) * kInv150, vec3(0.0));
            adjLog = f16vec3(max(log2((lin / gPrevExp) * gScale150 + 1.0) * kLogScale, vec3(0.0)));
        }
        repLog = mix(adjLog, curLog, maxW);
    }

    imageStore(gImg16[pc.uavBase + 3u], ivec2(px, py), vec4(f16vec4(repLog.x, repLog.y, repLog.z, repLog.x)));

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

    // pre_wg: recorder dispatches half as many Y workgroups; wy = gl_WorkGroupID.y << 1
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
    gInvRender = vec2(1.0 / float(cb4u.w), 1.0 / float(cb5u.x));
    gInvOut = vec2(1.0 / cb2.z, 1.0 / cb2.w);

    float s116 = cb1.x * 0.5 - 0.5;
    float s118 = cb1.y * 0.5 - 0.5;
    uint ma0 = uint(int(roundEven(s116 + cb1.x * float(x0))));
    uint mb0 = uint(int(roundEven(s118 + cb1.y * float(y0))));

    bool mvV0, mvV1, mvV2, mvV3;
    float mvX0, mvY0, mvX1, mvY1, mvX2, mvY2, mvX3, mvY3;
    mvpart(ma0, mb0, mvV0, mvX0, mvY0);
    if (cb1.x == 0.5 && cb1.y == 0.5)
    {
        mvV1 = mvV0; mvX1 = mvX0; mvY1 = mvY0;
        mvV2 = mvV0; mvX2 = mvX0; mvY2 = mvY0;
        mvV3 = mvV0; mvX3 = mvX0; mvY3 = mvY0;
    }
    else
    {
        uint ma1 = uint(int(roundEven(s116 + cb1.x * float(x0 + 1u))));
        uint mb2 = uint(int(roundEven(s118 + cb1.y * float(y0 + 1u))));
        if (ma1 == ma0) { mvV1 = mvV0; mvX1 = mvX0; mvY1 = mvY0; } else mvpart(ma1, mb0, mvV1, mvX1, mvY1);
        if (mb2 == mb0) { mvV2 = mvV0; mvX2 = mvX0; mvY2 = mvY0; mvV3 = mvV1; mvX3 = mvX1; mvY3 = mvY1; }
        else {
            mvpart(ma0, mb2, mvV2, mvX2, mvY2);
            if (ma1 == ma0) { mvV3 = mvV2; mvX3 = mvX2; mvY3 = mvY2; } else mvpart(ma1, mb2, mvV3, mvX3, mvY3);
        }
    }

    // Deduplicated 1D Gaussian weights & bilinear UVs: 8 exp2 + 4 divs (vs 16 exp2 + 8 divs)
    float sx0 = s116 + cb1.x * float(x0) + cb1.z;
    float sx1 = sx0 + cb1.x;
    float sy0 = s118 + cb1.y * float(y0) + cb1.w;
    float sy1 = sy0 + cb1.y;
    int ix0 = int(floor(sx0)), ix1 = int(floor(sx1));
    int iy0 = int(floor(sy0)), iy1 = int(floor(sy1));

    float dx0_0 = (float(ix0) - sx0) * cb0.z, dx1_0 = (float(ix0 + 1) - sx0) * cb0.z;
    float dx0_1 = (float(ix1) - sx1) * cb0.z, dx1_1 = (float(ix1 + 1) - sx1) * cb0.z;
    float dy0_0 = (float(iy0) - sy0) * cb0.w, dy1_0 = (float(iy0 + 1) - sy0) * cb0.w;
    float dy0_1 = (float(iy1) - sy1) * cb0.w, dy1_1 = (float(iy1 + 1) - sy1) * cb0.w;

    float wx0_0 = exp2((dx0_0 * dx0_0) * kGaussK), wx1_0 = exp2((dx1_0 * dx1_0) * kGaussK);
    float wx0_1 = exp2((dx0_1 * dx0_1) * kGaussK), wx1_1 = exp2((dx1_1 * dx1_1) * kGaussK);
    float wy0_0 = exp2((dy0_0 * dy0_0) * kGaussK), wy1_0 = exp2((dy1_0 * dy1_0) * kGaussK);
    float wy0_1 = exp2((dy0_1 * dy0_1) * kGaussK), wy1_1 = exp2((dy1_1 * dy1_1) * kGaussK);

    float uC0 = (float(ix0) + 0.5 + wx1_0 / (wx0_0 + wx1_0)) * gInvRender.x;
    float uC1 = (float(ix1) + 0.5 + wx1_1 / (wx0_1 + wx1_1)) * gInvRender.x;
    float vC0 = (float(iy0) + 0.5 + wy1_0 / (wy0_0 + wy1_0)) * gInvRender.y;
    float vC1 = (float(iy1) + 0.5 + wy1_1 / (wy0_1 + wy1_1)) * gInvRender.y;

    float16_t mxX0 = float16_t(max(wx0_0, wx1_0));
    float16_t mxX1 = float16_t(max(wx0_1, wx1_1));
    float16_t mxY0 = float16_t(max(wy0_0, wy1_0)) * float16_t(0.1);
    float16_t mxY1 = float16_t(max(wy0_1, wy1_1)) * float16_t(0.1);

    f16vec4 f0A, f1A, f2A, f3A;
    f16vec3 f0B, f1B, f2B, f3B;
    frontpix(x0,      y0,      uC0, vC0, mxX0 * mxY0, mvV0, mvX0, mvY0, f0A, f0B);
    frontpix(x0 + 1u, y0,      uC1, vC0, mxX1 * mxY0, mvV1, mvX1, mvY1, f1A, f1B);
    frontpix(x0,      y0 + 1u, uC0, vC1, mxX0 * mxY1, mvV2, mvX2, mvY2, f2A, f2B);
    frontpix(x0 + 1u, y0 + 1u, uC1, vC1, mxX1 * mxY1, mvV3, mvX3, mvY3, f3A, f3B);

    // Pack 28 FP16 features into 14 f16vec2 for dual-issue Adreno FP16 FMA!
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
    // uvec4 index (original uint index >> 2; original was ((15392*nr) + ((qx|(gx<<3))<<4) + 16) >> 2)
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
    verify_fp16_matmul(rows, f"q1mkb_{suf}")
    emit_q1mkb_v2(rows, ROOT / f"q1mkb_v2_{suf}.comp")
