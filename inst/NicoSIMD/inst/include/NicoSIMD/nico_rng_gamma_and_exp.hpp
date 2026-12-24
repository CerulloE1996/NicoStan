#pragma once

#include "stan_external_functions.hpp"
#include "math/nico_double_probability.hpp"
#include "math/nico_double_exp_log.hpp"

#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace nico::math {

#if BMVP_LANES == 8
#define NICO_DRAW_OP(name) _mm512_##name
#elif BMVP_LANES == 4
#define NICO_DRAW_OP(name) _mm256_##name
#endif

////
//// ---- One xoshiro256+ state per lane, initialised once from the study seed -----------------------------------
////
struct NicoSimdRngState {

#if BMVP_LANES == 8
    using word = __m512i;
#elif BMVP_LANES == 4
    using word = __m256i;
#else
    using word = std::uint64_t;
#endif
    word s0, s1, s2, s3;

    explicit NicoSimdRngState(std::uint64_t seed) {

        for (int lane = 0; lane < BMVP_LANES; ++lane) {
            for (int j = 0; j < 4; ++j) {
                std::uint64_t x = (seed += 0x9e3779b97f4a7c15ULL);
                x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
                x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
                x ^= x >> 31;
                word& part = j == 0 ? s0 : j == 1 ? s1 : j == 2 ? s2 : s3;
                std::memcpy(reinterpret_cast<unsigned char*>(&part) + lane * sizeof(x), &x, sizeof(x));
            }
        }

    }

    inline simd_t nico_open_uniform() {

        //// Odd mantissas exclude both endpoints, including after rounding.
#if BMVP_LANES == 1
        const word result = s0 + s3;
        const word t = s1 << 17;
        s2 ^= s0;
        s3 ^= s1;
        s1 ^= s2;
        s0 ^= s3;
        s2 ^= t;
        s3 = (s3 << 45) | (s3 >> 19);
        const word bits = (result >> 12) | 0x3ff0000000000001ULL;
        double u;
        std::memcpy(&u, &bits, sizeof(u));
        return u - 1.0;
#else
        const word result = NICO_DRAW_OP(add_epi64)(s0, s3);
        const word t = NICO_DRAW_OP(slli_epi64)(s1, 17);
#if BMVP_LANES == 8
        s2 = _mm512_xor_si512(s2, s0);
        s3 = _mm512_xor_si512(s3, s1);
        s1 = _mm512_xor_si512(s1, s2);
        s0 = _mm512_xor_si512(s0, s3);
        s2 = _mm512_xor_si512(s2, t);
        s3 = _mm512_rol_epi64(s3, 45);
        const word bits = _mm512_or_si512(_mm512_srli_epi64(result, 12),
                                          _mm512_set1_epi64(0x3ff0000000000001LL));
        return _mm512_sub_pd(_mm512_castsi512_pd(bits), _mm512_set1_pd(1.0));
#else
        s2 = _mm256_xor_si256(s2, s0);
        s3 = _mm256_xor_si256(s3, s1);
        s1 = _mm256_xor_si256(s1, s2);
        s0 = _mm256_xor_si256(s0, s3);
        s2 = _mm256_xor_si256(s2, t);
        s3 = _mm256_or_si256(_mm256_slli_epi64(s3, 45), _mm256_srli_epi64(s3, 19));
        const word bits = _mm256_or_si256(_mm256_srli_epi64(result, 12),
                                          _mm256_set1_epi64x(0x3ff0000000000001LL));
        return _mm256_sub_pd(_mm256_castsi256_pd(bits), _mm256_set1_pd(1.0));
#endif
#endif

    }

};

////
//// ---- Unit exponential draws ---------------------------------------------------------------------------------
////
inline void nico_copy_unit_exponential_draw(double* out,
                                            const int n,
                                            NicoSimdRngState& rng) {

    int i = 0;
    for (; n - i >= BMVP_LANES; i += BMVP_LANES) {
#if BMVP_LANES == 1
        out[i] = -nico_log_1_double_precision(rng.nico_open_uniform());
#else
        simd_storeu(out + i, simd_negative_of(BMVP_KERNEL_NAME(nico_log_1_double_precision)(
            rng.nico_open_uniform())));
#endif
    }
#if BMVP_LANES > 1
    if (i < n) {
        const simd_t u = rng.nico_open_uniform();
        const simd_t draw = simd_negative_of(BMVP_KERNEL_NAME(nico_log_1_double_precision)(u));
        std::memcpy(out + i, &draw, (n - i) * sizeof(double));
    }
#endif

}

#if BMVP_LANES == 8
#define NICO_DRAW_LT(a,b)       _mm512_cmp_pd_mask(a, b, _CMP_LT_OQ)
#define NICO_DRAW_PICK(m,a,b)   _mm512_mask_blend_pd(m, b, a)
#define NICO_DRAW_MASK(m)       static_cast<unsigned>(m)
#elif BMVP_LANES == 4
#define NICO_DRAW_LT(a,b)       _mm256_cmp_pd(a, b, _CMP_LT_OQ)
#define NICO_DRAW_PICK(m,a,b)   _mm256_blendv_pd(b, a, m)
#define NICO_DRAW_MASK(m)       static_cast<unsigned>(_mm256_movemask_pd(m))
#endif

#if BMVP_LANES == 1
#define NICO_DRAW_CONST(x)      (x)
#define NICO_DRAW_LT(a,b)       ((a) < (b))
#define NICO_DRAW_PICK(m,a,b)   ((m) ? (a) : (b))
#define NICO_DRAW_MASK(m)       static_cast<unsigned>(m)
#define NICO_DRAW_MUL(a,b)      ((a) * (b))
#define NICO_DRAW_ADD(a,b)      ((a) + (b))
#define NICO_DRAW_SUB(a,b)      ((a) - (b))
#define NICO_DRAW_DIV(a,b)      ((a) / (b))
#define NICO_DRAW_SQRT(x)       std::sqrt(x)
#define NICO_DRAW_FN(name)      name
#else
#define NICO_DRAW_CONST(x)      NICO_DRAW_OP(set1_pd)(x)
#define NICO_DRAW_MUL(a,b)      NICO_DRAW_OP(mul_pd)(a,b)
#define NICO_DRAW_ADD(a,b)      NICO_DRAW_OP(add_pd)(a,b)
#define NICO_DRAW_SUB(a,b)      NICO_DRAW_OP(sub_pd)(a,b)
#define NICO_DRAW_DIV(a,b)      NICO_DRAW_OP(div_pd)(a,b)
#define NICO_DRAW_SQRT(x)       simd_square_root_of(x)
#define NICO_DRAW_FN(name)      BMVP_KERNEL_NAME(name)
#endif

////
//// ---- Gamma draws with unit scale, by the rejection method of Marsaglia and Tsang ----------------------------
////
inline void nico_copy_gamma_draw(const double* alpha,
                                 const int n,
                                 double* out,
                                 NicoSimdRngState& rng) {

    const simd_t zero = NICO_DRAW_CONST(0.0);
    const simd_t one = NICO_DRAW_CONST(1.0);
    const simd_t infinity = NICO_DRAW_CONST(std::numeric_limits<double>::infinity());
    for (int i = 0; i < n; ) {
        const int count = std::min(n - i, BMVP_LANES);
        const unsigned active = (1u << count) - 1u;
        simd_t a = one;
        if (count == BMVP_LANES) a = simd_loadu(alpha + i);
        else std::memcpy(&a, alpha + i, count * sizeof(double));
        if ((NICO_DRAW_MASK(NICO_DRAW_LT(zero, a)) & NICO_DRAW_MASK(NICO_DRAW_LT(a, infinity)) & active)
            != active) throw std::domain_error("Gamma shapes must be positive and finite.");

        const auto small = NICO_DRAW_LT(a, one);
        const simd_t shape = NICO_DRAW_PICK(small, NICO_DRAW_ADD(a, one), a);
        const simd_t d = NICO_DRAW_SUB(shape, NICO_DRAW_CONST(1.0 / 3.0));
        const simd_t c = NICO_DRAW_DIV(one, NICO_DRAW_MUL(NICO_DRAW_CONST(3.0), NICO_DRAW_SQRT(d)));
        simd_t draw = zero;
        unsigned pending = active;
        do {
            const simd_t z = NICO_DRAW_FN(nico_inv_Phi_wo_checks)(rng.nico_open_uniform());
            const simd_t u = rng.nico_open_uniform();
            const simd_t x = NICO_DRAW_ADD(one, NICO_DRAW_MUL(c, z));
            const auto valid = NICO_DRAW_LT(zero, x);
            const simd_t v = NICO_DRAW_PICK(valid, NICO_DRAW_MUL(NICO_DRAW_MUL(x, x), x), one);
            const simd_t log_v = NICO_DRAW_FN(nico_log_1_double_precision)(v);
            const simd_t log_u = NICO_DRAW_FN(nico_log_1_double_precision)(u);
            const simd_t half_z2 = NICO_DRAW_MUL(NICO_DRAW_CONST(0.5), NICO_DRAW_MUL(z, z));
            const simd_t residual = NICO_DRAW_ADD(NICO_DRAW_SUB(one, v), log_v);
            const simd_t bound = NICO_DRAW_ADD(half_z2, NICO_DRAW_MUL(d, residual));
            const unsigned take = pending & NICO_DRAW_MASK(valid) & NICO_DRAW_MASK(NICO_DRAW_LT(log_u, bound));
#if BMVP_LANES == 4
            const __m256i bits = _mm256_and_si256(_mm256_set1_epi64x(take), _mm256_set_epi64x(8, 4, 2, 1));
            const simd_t keep = _mm256_castsi256_pd(_mm256_cmpgt_epi64(bits, _mm256_setzero_si256()));
#else
            const auto keep = take;
#endif
            draw = NICO_DRAW_PICK(keep, NICO_DRAW_MUL(d, v), draw);
            pending &= ~take;
        } while (pending != 0);

        if (NICO_DRAW_MASK(small) & active) {
            const simd_t log_u = NICO_DRAW_FN(nico_log_1_double_precision)(rng.nico_open_uniform());
            const simd_t scale = NICO_DRAW_FN(nico_exp_1)(NICO_DRAW_DIV(log_u, a));
            draw = NICO_DRAW_PICK(small, NICO_DRAW_MUL(draw, scale), draw);
        }
        if (count == BMVP_LANES) simd_storeu(out + i, draw);
        else std::memcpy(out + i, &draw, count * sizeof(double));
        i += count;
    }

}

#undef NICO_DRAW_CONST
#undef NICO_DRAW_LT
#undef NICO_DRAW_PICK
#undef NICO_DRAW_MASK
#undef NICO_DRAW_MUL
#undef NICO_DRAW_ADD
#undef NICO_DRAW_SUB
#undef NICO_DRAW_DIV
#undef NICO_DRAW_SQRT
#undef NICO_DRAW_FN
#undef NICO_DRAW_OP

} // namespace nico::math
