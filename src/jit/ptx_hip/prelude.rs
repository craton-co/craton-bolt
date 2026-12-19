// SPDX-License-Identifier: Apache-2.0

//! Source preludes prepended to every translated module.
//!
//! The common part is plain C++ that both hiprtc (clang) and NVRTC accept. It
//! spells out PTX semantics that C++ leaves undefined or different: shifts by
//! >= the width, integer division by zero and `MIN / -1`, saturating
//! float→int conversion with NaN → 0, ordered/unordered float compares, and
//! the PTX `shfl.sync` lane arithmetic (segment mask + clamp) on top of a plain
//! indexed shuffle.
//!
//! The dialect parts supply the handful of vendor intrinsics. On HIP, every
//! warp-level primitive is scoped to an aligned group of **32** lanes, so a
//! 64-wide CDNA wavefront behaves as two 32-lane warps — exactly what the PTX
//! (written for 32-lane warps, `0xffffffff` masks, five-step `shfl.down`
//! trees) assumes. On RDNA (wave32) the same code is the identity.

/// Prelude shared by both dialects. Expects the dialect part first.
pub const COMMON: &str = r#"
typedef unsigned char bu8;
typedef unsigned short bu16;
typedef unsigned int bu32;
typedef unsigned long long bu64;
typedef signed char bs8;
typedef short bs16;
typedef int bs32;
typedef long long bs64;
typedef float bf32;
typedef double bf64;

#define BOLT_INL __device__ __forceinline__

BOLT_INL bu32 bolt_div_u32(bu32 a, bu32 b) { return b == 0u ? 0xffffffffu : a / b; }
BOLT_INL bu64 bolt_div_u64(bu64 a, bu64 b) { return b == 0ull ? ~0ull : a / b; }
BOLT_INL bu32 bolt_rem_u32(bu32 a, bu32 b) { return b == 0u ? a : a % b; }
BOLT_INL bu64 bolt_rem_u64(bu64 a, bu64 b) { return b == 0ull ? a : a % b; }
BOLT_INL bs32 bolt_div_s32(bs32 a, bs32 b) {
    if (b == 0) return -1;
    if (b == -1) return (bs32)(0u - (bu32)a);
    return a / b;
}
BOLT_INL bs64 bolt_div_s64(bs64 a, bs64 b) {
    if (b == 0) return -1;
    if (b == -1) return (bs64)(0ull - (bu64)a);
    return a / b;
}
BOLT_INL bs32 bolt_rem_s32(bs32 a, bs32 b) { return (b == 0 || b == -1) ? (b == 0 ? a : 0) : a % b; }
BOLT_INL bs64 bolt_rem_s64(bs64 a, bs64 b) { return (b == 0 || b == -1) ? (b == 0 ? a : 0) : a % b; }

BOLT_INL bu32 bolt_bfe_u32(bu32 a, bu32 pos, bu32 len) {
    pos &= 0xffu; len &= 0xffu;
    if (len == 0u || pos >= 32u) return 0u;
    bu64 v = ((bu64)a) >> pos;
    return len >= 32u ? (bu32)v : (bu32)(v & ((1ull << len) - 1ull));
}
BOLT_INL bu64 bolt_bfe_u64(bu64 a, bu32 pos, bu32 len) {
    pos &= 0xffu; len &= 0xffu;
    if (len == 0u || pos >= 64u) return 0ull;
    bu64 v = a >> pos;
    return len >= 64u ? v : (v & ((1ull << len) - 1ull));
}
BOLT_INL bs32 bolt_bfe_s32(bs32 a, bu32 pos, bu32 len) {
    pos &= 0xffu; len &= 0xffu;
    if (len == 0u) return 0;
    bu32 msb_pos = pos + len - 1u; if (msb_pos > 31u) msb_pos = 31u;
    bu32 sign = (((bu32)a) >> msb_pos) & 1u;
    bu32 r = 0u;
    for (bu32 i = 0u; i < 32u; ++i) {
        bu32 bit = i < len ? ((pos + i < 32u) ? ((((bu32)a) >> (pos + i)) & 1u) : sign) : sign;
        r |= bit << i;
    }
    return (bs32)r;
}
BOLT_INL bs64 bolt_bfe_s64(bs64 a, bu32 pos, bu32 len) {
    pos &= 0xffu; len &= 0xffu;
    if (len == 0u) return 0;
    bu32 msb_pos = pos + len - 1u; if (msb_pos > 63u) msb_pos = 63u;
    bu64 sign = (((bu64)a) >> msb_pos) & 1ull;
    bu64 r = 0ull;
    for (bu32 i = 0u; i < 64u; ++i) {
        bu64 bit = i < len ? ((pos + i < 64u) ? ((((bu64)a) >> (pos + i)) & 1ull) : sign) : sign;
        r |= bit << i;
    }
    return (bs64)r;
}
BOLT_INL bu32 bolt_bfi_b32(bu32 a, bu32 b, bu32 pos, bu32 len) {
    pos &= 0xffu; len &= 0xffu;
    if (len == 0u || pos >= 32u) return b;
    bu64 mask = (len >= 32u ? 0xffffffffull : ((1ull << len) - 1ull)) << pos;
    return (bu32)((((bu64)b) & ~mask) | ((((bu64)a) << pos) & mask));
}
BOLT_INL bu64 bolt_bfi_b64(bu64 a, bu64 b, bu32 pos, bu32 len) {
    pos &= 0xffu; len &= 0xffu;
    if (len == 0u || pos >= 64u) return b;
    bu64 mask = len >= 64u ? ~0ull : ((1ull << len) - 1ull);
    mask <<= pos;
    return (b & ~mask) | ((a << pos) & mask);
}

/* Saturating float -> int, NaN -> 0 (PTX cvt semantics). Input already rounded. */
BOLT_INL bs32 bolt_f2i_s32(bf64 x) { if (x != x) return 0; if (x >= 2147483648.0) return 2147483647; if (x < -2147483648.0) return (bs32)0x80000000u; return (bs32)x; }
BOLT_INL bu32 bolt_f2i_u32(bf64 x) { if (x != x) return 0u; if (x >= 4294967296.0) return 0xffffffffu; if (x <= 0.0) return 0u; return (bu32)x; }
BOLT_INL bs64 bolt_f2i_s64(bf64 x) { if (x != x) return 0; if (x >= 9223372036854775808.0) return (bs64)0x7fffffffffffffffull; if (x < -9223372036854775808.0) return (bs64)0x8000000000000000ull; return (bs64)x; }
BOLT_INL bu64 bolt_f2i_u64(bf64 x) { if (x != x) return 0ull; if (x >= 18446744073709551616.0) return ~0ull; if (x <= 0.0) return 0ull; return (bu64)x; }
BOLT_INL bs16 bolt_f2i_s16(bf64 x) { if (x != x) return 0; if (x >= 32767.0) return 32767; if (x <= -32768.0) return -32768; return (bs16)x; }
BOLT_INL bu16 bolt_f2i_u16(bf64 x) { if (x != x) return 0; if (x >= 65535.0) return 65535; if (x <= 0.0) return 0; return (bu16)x; }
BOLT_INL bs8 bolt_f2i_s8(bf64 x) { if (x != x) return 0; if (x >= 127.0) return 127; if (x <= -128.0) return -128; return (bs8)x; }
BOLT_INL bu8 bolt_f2i_u8(bf64 x) { if (x != x) return 0; if (x >= 255.0) return 255; if (x <= 0.0) return 0; return (bu8)x; }

BOLT_INL bool bolt_isnan(bf32 x) { return x != x; }
BOLT_INL bool bolt_isnan(bf64 x) { return x != x; }
BOLT_INL bool bolt_isinf(bf32 x) { return (__float_as_uint(x) & 0x7fffffffu) == 0x7f800000u; }
BOLT_INL bool bolt_isinf(bf64 x) { return (((bu64)__double_as_longlong(x)) & 0x7fffffffffffffffull) == 0x7ff0000000000000ull; }
BOLT_INL bool bolt_isfinite(bf32 x) { return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u; }
BOLT_INL bool bolt_isfinite(bf64 x) { return (((bu64)__double_as_longlong(x)) & 0x7ff0000000000000ull) != 0x7ff0000000000000ull; }
BOLT_INL bool bolt_isnormal(bf32 x) { bu32 e = (__float_as_uint(x) >> 23) & 0xffu; return e != 0u && e != 0xffu; }
BOLT_INL bool bolt_isnormal(bf64 x) { bu64 e = (((bu64)__double_as_longlong(x)) >> 52) & 0x7ffull; return e != 0ull && e != 0x7ffull; }
BOLT_INL bool bolt_issubnormal(bf32 x) { bu32 b = __float_as_uint(x); return ((b >> 23) & 0xffu) == 0u && (b & 0x7fffffu) != 0u; }
BOLT_INL bool bolt_issubnormal(bf64 x) { bu64 b = (bu64)__double_as_longlong(x); return ((b >> 52) & 0x7ffull) == 0ull && (b & 0xfffffffffffffull) != 0ull; }
BOLT_INL bf32 bolt_sat(bf32 x) { return x != x ? 0.0f : (x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x)); }
BOLT_INL bf64 bolt_sat(bf64 x) { return x != x ? 0.0 : (x < 0.0 ? 0.0 : (x > 1.0 ? 1.0 : x)); }

/* IEEE binary16 <-> binary32, round-to-nearest-even, in plain integer code. */
BOLT_INL bf32 bolt_h2f(bu16 h) {
    bu32 s = ((bu32)h & 0x8000u) << 16, e = ((bu32)h >> 10) & 0x1fu, m = (bu32)h & 0x3ffu;
    if (e == 0u) {
        if (m == 0u) return __uint_as_float(s);
        while ((m & 0x400u) == 0u) { m <<= 1; e -= 1u; }
        e += 1u; m &= 0x3ffu;
    } else if (e == 31u) {
        return __uint_as_float(s | 0x7f800000u | (m << 13));
    }
    return __uint_as_float(s | ((e + 112u) << 23) | (m << 13));
}
BOLT_INL bu16 bolt_f2h_rn(bf32 f) {
    bu32 x = __float_as_uint(f), s = (x >> 16) & 0x8000u, a = x & 0x7fffffffu;
    if (a > 0x7f800000u) return (bu16)(s | 0x7e00u);
    if (a >= 0x477ff000u) return (bu16)(s | 0x7c00u);
    if (a < 0x38800000u) {
        if (a < 0x33000000u) return (bu16)s;
        bu32 e = a >> 23, m = (a & 0x7fffffu) | 0x800000u, sh = 126u - e;
        bu32 r = m >> sh, rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1u);
        if (rem > half || (rem == half && (r & 1u))) r += 1u;
        return (bu16)(s | r);
    }
    bu32 r = ((a - 0x38000000u) >> 13), rem = a & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) r += 1u;
    return (bu16)(s | r);
}

/* PTX shfl.sync lane selection (PTX ISA "shfl.sync"), mode: 0 up, 1 down, 2 bfly, 3 idx. */
BOLT_INL bu32 bolt_shfl(bu32 mode, bu32 a, bu32 b, bu32 c, bool* pv) {
    bu32 lane = bolt_laneid();
    bu32 bval = b & 0x1fu, cval = c & 0x1fu, segmask = (c >> 8) & 0x1fu;
    bu32 max_lane = (lane & segmask) | (cval & ~segmask);
    bu32 min_lane = lane & segmask;
    bs32 j; bool p;
    if (mode == 0u) { j = (bs32)lane - (bs32)bval; p = j >= (bs32)max_lane; }
    else if (mode == 1u) { j = (bs32)(lane + bval); p = j <= (bs32)max_lane; }
    else if (mode == 2u) { j = (bs32)(lane ^ bval); p = j <= (bs32)max_lane; }
    else { j = (bs32)(min_lane | (bval & ~segmask)); p = j <= (bs32)max_lane; }
    if (!p) j = (bs32)lane;
    *pv = p;
    return bolt_shfl_raw(a, (bu32)j);
}
BOLT_INL bool bolt_vote_any(bool p) { return bolt_ballot(p) != 0u; }
BOLT_INL bool bolt_vote_all(bool p) { return bolt_ballot(!p) == 0u; }
BOLT_INL bool bolt_vote_uni(bool p) { return bolt_vote_all(p) || !bolt_vote_any(p); }
"#;

/// HIP (AMD, hiprtc) intrinsics. 32-lane groups inside any wavefront width.
pub const HIP: &str = r#"
#pragma clang fp contract(off)
#define BOLT_GLOBAL __attribute__((address_space(1)))
__device__ __forceinline__ unsigned int bolt_hw_lane() { return (unsigned int)__lane_id(); }
__device__ __forceinline__ unsigned int bolt_laneid() { return bolt_hw_lane() & 31u; }
__device__ __forceinline__ unsigned int bolt_ballot(bool p) {
    return (unsigned int)(((unsigned long long)__ballot((int)p)) >> (bolt_hw_lane() & 32u));
}
__device__ __forceinline__ unsigned int bolt_activemask() { return bolt_ballot(true); }
__device__ __forceinline__ unsigned int bolt_shfl_raw(unsigned int v, unsigned int src) {
    return (unsigned int)__shfl((int)v, (int)src, 32);
}
__device__ __forceinline__ void bolt_nanosleep(unsigned int ns) { (void)ns; __builtin_amdgcn_s_sleep(1); }
__device__ __forceinline__ void bolt_syncwarp() { __builtin_amdgcn_wave_barrier(); }
#define BOLT_TRAP() __builtin_trap()
"#;

/// CUDA (NVRTC oracle) intrinsics.
pub const CUDA: &str = r#"
#define BOLT_GLOBAL
__device__ __forceinline__ unsigned int bolt_laneid() { unsigned int r; asm volatile("mov.u32 %0, %%laneid;" : "=r"(r)); return r; }
__device__ __forceinline__ unsigned int bolt_ballot(bool p) { return __ballot_sync(0xffffffffu, p); }
__device__ __forceinline__ unsigned int bolt_activemask() { return __activemask(); }
__device__ __forceinline__ unsigned int bolt_shfl_raw(unsigned int v, unsigned int src) {
    return __shfl_sync(0xffffffffu, v, (int)src, 32);
}
__device__ __forceinline__ void bolt_nanosleep(unsigned int ns) { __nanosleep(ns); }
__device__ __forceinline__ void bolt_syncwarp() { __syncwarp(); }
#define BOLT_TRAP() __trap()
"#;
