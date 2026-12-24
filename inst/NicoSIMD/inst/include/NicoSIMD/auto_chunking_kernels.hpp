#pragma once
//
// -| --------- The value and derivative kernels of the nico_ elementwise functions, one chunk at a time --------
//
// For each nico_ elementwise function f, a struct kernel_<name> (name = the nico_ function's own name) with
//
//     static void value(const double* x, double* y, int n);                                  y[k]  = f(x[k])
//     static void derivative(const double* x, const double* y, const double* dy, double* dx, int n);
//                                                                                          dx[k] = dy[k] f'(x[k])
//
// (dx is written, not added; y = f(x) of the same chunk; dy is the node's adjoint of the chunk). Both go through
//// NicoSIMD's own buffer functions v_<name> and d_<name> of stan_external_functions.hpp, i.e. the same kernels
//// (and the same lanes: AVX-512, AVX2 or NEON through SIMDe) as the nico_ functions of the Stan model, so a chunk
// gives exactly the values and derivatives of the unchunked call. n is at most the chunk size; the pointers need
//// no alignment. Only the expensive functions are here: square, sqrt, pow and products stay on Stan.
//
// Then the kernels of the nico_ functions with two arguments (value(a, b, y, n), derivative(a, b, y, dy, da, db,
//// n)), of the row-wise log_sum_exp of a matrix's rows, and of the row sums (chunk(in, d, n, settings, work): the
//// sum of the chunk's terms, and d[j][k] = d term_k / d operand j where d[j] is not nullptr), each with the
//// formulas, branches and checks of its nico_ function.
//
// ------------------------------------------------------------------------------------------------------------

#include "stan_external_functions.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <ostream>
#include <vector>

//// (functions of other NicoSIMD headers that the kernels call, declared here so that the headers may be included
////  in any order; each is defined in its own header, which a model calling that nico_ function includes)
namespace nico::math {

inline void v_sinh(const double* x,
                   int n,
                   double* f);
inline void v_cosh(const double* x,
                   int n,
                   double* f);
inline void v_asinh(const double* x,
                    int n,
                    double* f);
inline void v_acosh(const double* x,
                    int n,
                    double* f);
inline void v_atanh(const double* x,
                    int n,
                    double* f);
inline void d_sinh(const double* x,
                   const double* f,
                   int n,
                   double* d);
inline void d_cosh(const double* x,
                   const double* f,
                   int n,
                   double* d);
inline void d_asinh(const double* x,
                    const double* f,
                    int n,
                    double* d);
inline void d_acosh(const double* x,
                    const double* f,
                    int n,
                    double* d);
inline void d_atanh(const double* x,
                    const double* f,
                    int n,
                    double* d);
inline double nico_erfc_value_and_exp_of_minus_x_squared(const double x,
                                                         double* exp_of_minus_x_squared);
template <bool with_digamma>
inline void k_lgamma_and_digamma(const double* x,
                                 const int n,
                                 double* lgamma_of_x,
                                 double* digamma_of_x);
inline void k_log_into(const double* x,
                       const int n,
                       double* out);
inline void k_log1m_into(const double* y,
                         const int n,
                         double* out);
inline double nico_std_normal_log_qf_value(const double log_p,
                                           std::ostream* pstream__);

}  // namespace nico::math

namespace nico::chunked_var {

// dx[k] = dy[k] * dx[k], in place
inline void multiply_by_the_adjoints(const double* dy,
                                     double* dx,
                                     const int n) {

    for (int k = 0; k < n; k++) dx[k] *= dy[k];

}

#define NICO_CHUNKED_VAR_UNARY_KERNEL(NAME, V, D)                                                             \
struct kernel_##NAME {                                                                                       \
    static void value(const double* x,                                                                       \
                      double* y,                                                                             \
                      const int n) {                                                                         \
                                                                                                              \
        nico::math::V(x, n, y);                                                                              \
                                                                                                              \
    }                                                                                                        \
    static void derivative(const double* x,                                                                  \
                           const double* y,                                                                  \
                           const double* dy,                                                                 \
                           double* dx,                                                                       \
                           const int n) {                                                                    \
                                                                                                              \
        nico::math::D(x, y, n, dx);                                                                          \
        multiply_by_the_adjoints(dy, dx, n);                                                                 \
                                                                                                              \
    }                                                                                                        \
};

NICO_CHUNKED_VAR_UNARY_KERNEL(nico_exp, v_exp, d_exp)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_expm1, v_expm1, d_expm1)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_log, v_log, d_log)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_log1p, v_log1p, d_log1p)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_log1m, v_log1m, d_log1m)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_log1p_exp, v_log1p_exp, d_log1p_exp)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_log1m_exp, v_log1m_exp, d_log1m_exp)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_inv_logit, v_inv_logit, d_inv_logit)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_log_inv_logit, v_log_inv_logit, d_log_inv_logit)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_log1m_inv_logit, v_log1m_inv_logit, d_log1m_inv_logit)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_logit, v_logit, d_logit)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_tanh, v_tanh, d_tanh)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_square, v_square, d_square)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_sqrt, v_sqrt, d_sqrt)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_Phi, v_Phi, d_Phi)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_log_Phi, v_log_Phi, d_log_Phi)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_inv_Phi, v_inv_Phi, d_inv_Phi)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_Phi_approx, v_Phi_approx, d_Phi_approx)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_log_Phi_approx, v_log_Phi_approx, d_log_Phi_approx)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_inv_Phi_approx, v_inv_Phi_approx, d_inv_Phi_approx)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_inv_Phi_approx_from_logit_prob, v_inv_Phi_approx_from_logit_prob,
                              d_inv_Phi_approx_from_logit_prob)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_sinh, v_sinh, d_sinh)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_cosh, v_cosh, d_cosh)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_asinh, v_asinh, d_asinh)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_acosh, v_acosh, d_acosh)
NICO_CHUNKED_VAR_UNARY_KERNEL(nico_atanh, v_atanh, d_atanh)

#undef NICO_CHUNKED_VAR_UNARY_KERNEL

// ---- buffers of one chunk, per thread (slot: which buffer)
inline double* nico_kernel_buffer(const int slot,
                                  const int n) {

    thread_local std::vector<double> buffers[4];
    if (static_cast<int>(buffers[slot].size()) < n) buffers[slot].resize(n);
    return buffers[slot].data();

}

// ---- erfc: the value and exp(-x^2) of each element from nico_erfc's own scalar function (as its var overload)
struct kernel_nico_erfc {

    static void value(const double* x,
                      double* y,
                      const int n) {

        double exp_of_minus_x_squared;
        for (int k = 0; k < n; k++) {
            y[k] = nico::math::nico_erfc_value_and_exp_of_minus_x_squared(x[k], &exp_of_minus_x_squared);
        }

    }
    static void derivative(const double* x,
                           const double* y,
                           const double* dy,
                           double* dx,
                           const int n) {

        double exp_of_minus_x_squared;
        for (int k = 0; k < n; k++) {
            nico::math::nico_erfc_value_and_exp_of_minus_x_squared(x[k], &exp_of_minus_x_squared);
            dx[k] = -dy[k] * stan::math::TWO_OVER_SQRT_PI * exp_of_minus_x_squared;
        }

    }

};

// ---- lgamma: lgamma and digamma of a chunk in one SIMD pass (nico_lgamma's own kernel)
struct kernel_nico_lgamma {

    static void value(const double* x,
                      double* y,
                      const int n) {

        nico::math::k_lgamma_and_digamma<false>(x, n, y, nullptr);

    }
    static void derivative(const double* x,
                           const double* y,
                           const double* dy,
                           double* dx,
                           const int n) {

        double* lgamma_of_x = nico_kernel_buffer(0, n);
        nico::math::k_lgamma_and_digamma<true>(x, n, lgamma_of_x, dx);
        multiply_by_the_adjoints(dy, dx, n);

    }

};

// ---- std_normal_log_qf: z from log p, and d z / d log p = exp(log p - normal_lpdf(z | 0, 1)), as its scalar
struct kernel_nico_std_normal_log_qf {

    static void value(const double* x,
                      double* y,
                      const int n) {

        for (int k = 0; k < n; k++) y[k] = nico::math::nico_std_normal_log_qf_value(x[k], nullptr);

    }
    static void derivative(const double* x,
                           const double* y,
                           const double* dy,
                           double* dx,
                           const int n) {

        //// log p - normal_lpdf(z | 0, 1) = log p + 0.5 z^2 + 0.5 log(2 pi)
        for (int k = 0; k < n; k++) dx[k] = x[k] + 0.5 * y[k] * y[k] - stan::math::NEG_LOG_SQRT_TWO_PI;
        nico::math::k_exp(dx, n);
        multiply_by_the_adjoints(dy, dx, n);

    }

};

////
//// ---- Two arguments ------------------------------------------------------------------------------------------
////

// ---- log_sum_exp(a, b) = max + log1p_exp(min - max); d / da = inv_logit(a - b), d / db = inv_logit(b - a)
struct kernel_nico_log_sum_exp_pair {

    static void value(const double* a,
                      const double* b,
                      double* y,
                      const int n) {

        constexpr double negative_infinity = -std::numeric_limits<double>::infinity();
        for (int k = 0; k < n; k++) {
            const double largest = std::fmax(a[k], b[k]);
            y[k] = std::isfinite(largest) ? std::fmin(a[k], b[k]) - largest : negative_infinity;
        }
        nico::math::k_log1p_exp(y, n);
        for (int k = 0; k < n; k++) {
            const double largest = std::fmax(a[k], b[k]);
            y[k] = std::isfinite(largest) ? largest + y[k] : largest;
        }

    }
    static void derivative(const double* a,
                           const double* b,
                           const double* y,
                           const double* dy,
                           double* da,
                           double* db,
                           const int n) {

        for (int k = 0; k < n; k++) {
            da[k] = a[k] - b[k];
            db[k] = b[k] - a[k];
        }
        nico::math::k_inv_logit(da, n);
        nico::math::k_inv_logit(db, n);
        for (int k = 0; k < n; k++) {
            //// both -inf: the whole adjoint to each argument, as the one-parameter case
            if (y[k] == -std::numeric_limits<double>::infinity()) {
                da[k] = 1.0;
                db[k] = 1.0;
            }
            da[k] *= dy[k];
            db[k] *= dy[k];
        }

    }

};

// ---- log_diff_exp(x, y) = x + log1m_exp(y - x); d / dx = -1 / expm1(y - x), d / dy = -1 / expm1(x - y)
struct kernel_nico_log_diff_exp {

    static void value(const double* a,
                      const double* b,
                      double* y,
                      const int n) {

        for (int k = 0; k < n; k++) y[k] = b[k] - a[k];
        nico::math::k_log1m_exp(y, n);
        for (int k = 0; k < n; k++) {
            if (a[k] <= b[k]) {
                y[k] = (a[k] < stan::math::INFTY && a[k] == b[k]) ? stan::math::NEGATIVE_INFTY
                                                                  : stan::math::NOT_A_NUMBER;
            } else {
                y[k] += a[k];
            }
        }

    }
    static void derivative(const double* a,
                           const double* b,
                           const double* y,
                           const double* dy,
                           double* da,
                           double* db,
                           const int n) {

        for (int k = 0; k < n; k++) {
            da[k] = b[k] - a[k];
            db[k] = a[k] - b[k];
        }
        nico::math::k_expm1(da, n);
        nico::math::k_expm1(db, n);
        for (int k = 0; k < n; k++) {
            da[k] = -dy[k] / da[k];
            db[k] = -dy[k] / db[k];
        }

    }

};

// ---- inv_Phi_from_log_p(log_p, log_1m_p): z and both derivatives from NicoSIMD's own SIMD function, one vector
//      at a time (a partial last vector padded with its last valid element, as nico_inv_Phi_from_log_p)
inline void nico_kernel_inv_Phi_from_log_p(const double* log_p,
                                           const double* log_1m_p,
                                           double* z,
                                           double* dz_dlog_p,
                                           double* dz_dlog_1m_p,
                                           const int n) {

    alignas(64) double log_p_lanes[BMVP_LANES], log_1m_p_lanes[BMVP_LANES];
    alignas(64) double z_lanes[BMVP_LANES], dlog_p_lanes[BMVP_LANES], dlog_1m_p_lanes[BMVP_LANES];
    for (int first = 0; first < n; first += BMVP_LANES) {
        const int count = std::min(BMVP_LANES, n - first);
        for (int lane = 0; lane < BMVP_LANES; lane++) {
            const int i = first + (lane < count ? lane : count - 1);
            log_p_lanes[lane] = log_p[i];
            log_1m_p_lanes[lane] = log_1m_p[i];
        }
        nico::math::simd_t z_simd, dlog_p_simd, dlog_1m_p_simd;
        nico::math::inv_Phi_from_log_p_and_its_derivatives_simd(nico::math::simd_load(log_p_lanes),
                                                                nico::math::simd_load(log_1m_p_lanes), z_simd,
                                                                dlog_p_simd, dlog_1m_p_simd);
        nico::math::simd_store(z_lanes, z_simd);
        nico::math::simd_store(dlog_p_lanes, dlog_p_simd);
        nico::math::simd_store(dlog_1m_p_lanes, dlog_1m_p_simd);
        for (int lane = 0; lane < count; lane++) {
            if (z != nullptr) z[first + lane] = z_lanes[lane];
            if (dz_dlog_p != nullptr) dz_dlog_p[first + lane] = dlog_p_lanes[lane];
            if (dz_dlog_1m_p != nullptr) dz_dlog_1m_p[first + lane] = dlog_1m_p_lanes[lane];
        }
    }

}

struct kernel_nico_inv_Phi_from_log_p {

    static void value(const double* a,
                      const double* b,
                      double* y,
                      const int n) {

        nico_kernel_inv_Phi_from_log_p(a, b, y, nullptr, nullptr, n);

    }
    static void derivative(const double* a,
                           const double* b,
                           const double* y,
                           const double* dy,
                           double* da,
                           double* db,
                           const int n) {

        nico_kernel_inv_Phi_from_log_p(a, b, nullptr, da, db, n);
        multiply_by_the_adjoints(dy, da, n);
        multiply_by_the_adjoints(dy, db, n);

    }

};

////
//// ---- The log_sum_exp of each row of a matrix (column-major, R x C), rows b to b + n - 1 ---------------------
////
struct kernel_nico_log_sum_exp_2d {

    static void value(const double* x,
                      const int R,
                      const int C,
                      const int b,
                      const int n,
                      double* y) {

        constexpr double negative_infinity = -std::numeric_limits<double>::infinity();
        double* sums = nico_kernel_buffer(0, n);
        double* shifted = nico_kernel_buffer(1, n);
        for (int k = 0; k < n; k++) {
            y[k] = negative_infinity;
            sums[k] = 0.0;
        }
        for (int j = 0; j < C; j++) {
            const double* column = x + static_cast<std::ptrdiff_t>(j) * R + b;
            for (int k = 0; k < n; k++) y[k] = std::fmax(y[k], column[k]);
        }
        for (int j = 0; j < C; j++) {
            const double* column = x + static_cast<std::ptrdiff_t>(j) * R + b;
            for (int k = 0; k < n; k++) shifted[k] = std::isfinite(y[k]) ? column[k] - y[k] : negative_infinity;
            nico::math::k_exp(shifted, n);
            for (int k = 0; k < n; k++) sums[k] += shifted[k];
        }
        for (int k = 0; k < n; k++) if (!std::isfinite(y[k])) sums[k] = 1.0;
        nico::math::k_log(sums, n);
        //// else: -inf or +inf (the largest value)
        for (int k = 0; k < n; k++) if (std::isfinite(y[k])) y[k] += sums[k];

    }
    static void derivative(const double* x,
                           const int R,
                           const int C,
                           const int b,
                           const int n,
                           const double* y,
                           const double* dy,
                           double* partials) {

        double* weights = nico_kernel_buffer(0, n);
        for (int j = 0; j < C; j++) {
            const double* column = x + static_cast<std::ptrdiff_t>(j) * R + b;
            for (int k = 0; k < n; k++) weights[k] = column[k] - y[k];
            nico::math::k_exp(weights, n);
            double* partials_of_column = partials + static_cast<std::ptrdiff_t>(j) * R + b;
            for (int k = 0; k < n; k++) partials_of_column[k] += dy[k] * weights[k];
        }

    }

};

////
//// ---- Row sums -----------------------------------------------------------------------------------------------
////

// ---- normal(y | mu, sigma), z = (y - mu) / sigma: -0.5 z^2 - log(sigma) per row (log(sigma) as
//      nico_normal_lpdf: when propto is false or sigma is a parameter); d mu = z / sigma, d y = -z / sigma,
//      d sigma = (z^2 - 1) / sigma
struct kernel_nico_normal_lpdf {

    struct settings {
        bool include_log_sigma = true;
    };
    static constexpr int n_work = 1;

    static double chunk(const double* const* in, double* const* d, const int n, const settings& s, double* work) {

        static constexpr const char* function_name = "nico_normal_lpdf";
        const double* y = in[0];
        const double* mu = in[1];
        const double* sigma = in[2];
        stan::math::check_not_nan(function_name, "Random variable", Eigen::Map<const Eigen::Matrix<double, -1, 1>>(y, n));
        stan::math::check_finite(function_name, "Location parameter", Eigen::Map<const Eigen::Matrix<double, -1, 1>>(mu, n));
        stan::math::check_positive(function_name, "Scale parameter", Eigen::Map<const Eigen::Matrix<double, -1, 1>>(sigma, n));
        double total = 0.0;
        if (s.include_log_sigma) {
            nico::math::v_log(sigma, n, work);
            for (int k = 0; k < n; k++) total -= work[k];
        }
        const double one_if_log_sigma = s.include_log_sigma ? 1.0 : 0.0;
        for (int k = 0; k < n; k++) {
            const double inverse_of_sigma = 1.0 / sigma[k];
            const double z = (y[k] - mu[k]) * inverse_of_sigma;
            total -= 0.5 * z * z;
            if (d[0] != nullptr) d[0][k] = -z * inverse_of_sigma;
            if (d[1] != nullptr) d[1][k] = z * inverse_of_sigma;
            if (d[2] != nullptr) d[2][k] = (z * z - one_if_log_sigma) * inverse_of_sigma;
        }
        return total;

    }

};

// ---- the normal identity GLM: the normal's terms with mu = alpha + x beta (in[1])
struct kernel_nico_normal_id_glm_lpdf {

    using settings = kernel_nico_normal_lpdf::settings;
    static constexpr int n_work = 1;

    static double chunk(const double* const* in, double* const* d, const int n, const settings& s, double* work) {

        return kernel_nico_normal_lpdf::chunk(in, d, n, s, work);

    }

};

// ---- beta(y | a, b): the terms of nico_beta_lpdf (lgamma and digamma of a, b and a + b in one SIMD pass each)
struct kernel_nico_beta_lpdf {

    struct settings {
        bool include_lgamma_a = true;
        bool include_lgamma_b = true;
        bool include_log_y = true;
        bool include_log1m_y = true;
        bool include_lgamma_a_plus_b = true;
    };
    static constexpr int n_work = 9;

    static double chunk(const double* const* in, double* const* d, const int n, const settings& s, double* work) {

        static constexpr const char* function_name = "beta_lpdf";
        const double* y = in[0];
        const double* a = in[1];
        const double* b = in[2];
        stan::math::check_positive_finite(function_name, "First shape parameter",
                                          Eigen::Map<const Eigen::Matrix<double, -1, 1>>(a, n));
        stan::math::check_positive_finite(function_name, "Second shape parameter",
                                          Eigen::Map<const Eigen::Matrix<double, -1, 1>>(b, n));
        stan::math::check_bounded(function_name, "Random variable", Eigen::Map<const Eigen::Matrix<double, -1, 1>>(y, n), 0.0,
                                  1.0);
        const int capacity = n;
        double* log_y = work;
        double* log1m_y = work + capacity;
        double* a_plus_b = work + 2 * capacity;
        double* lgamma_a = work + 3 * capacity;
        double* digamma_a = work + 4 * capacity;
        double* lgamma_b = work + 5 * capacity;
        double* digamma_b = work + 6 * capacity;
        double* lgamma_a_plus_b = work + 7 * capacity;
        double* digamma_a_plus_b = work + 8 * capacity;
        nico::math::k_log_into(y, n, log_y);
        nico::math::k_log1m_into(y, n, log1m_y);
        for (int k = 0; k < n; k++) a_plus_b[k] = a[k] + b[k];
        nico::math::k_lgamma_and_digamma<true>(a, n, lgamma_a, digamma_a);
        nico::math::k_lgamma_and_digamma<true>(b, n, lgamma_b, digamma_b);
        nico::math::k_lgamma_and_digamma<true>(a_plus_b, n, lgamma_a_plus_b, digamma_a_plus_b);
        double total = 0.0;
        for (int k = 0; k < n; k++) {
            if (s.include_lgamma_a) total -= lgamma_a[k];
            if (s.include_lgamma_b) total -= lgamma_b[k];
            if (s.include_log_y) total += (a[k] - 1.0) * log_y[k];
            if (s.include_log1m_y) total += (b[k] - 1.0) * log1m_y[k];
            if (s.include_lgamma_a_plus_b) total += lgamma_a_plus_b[k];
            if (d[0] != nullptr) d[0][k] = (a[k] - 1.0) / y[k] + (b[k] - 1.0) / (y[k] - 1.0);
            if (d[1] != nullptr) d[1][k] = log_y[k] + digamma_a_plus_b[k] - digamma_a[k];
            if (d[2] != nullptr) d[2][k] = log1m_y[k] + digamma_a_plus_b[k] - digamma_b[k];
        }
        return total;

    }

};

// ---- the Student-t identity GLM, f = alpha + x beta, z = (y - f) / sigma, r = z^2 / nu, w = 1 / (1 + r):
//      -((nu + 1) / 2) log1p(r) [+ lgamma((nu + 1) / 2) - lgamma(nu / 2) - 0.5 log(nu)] [- log(sqrt(pi))]
//      [- log(sigma)] per row, as nico_student_t_id_glm_lpdf; nu and sigma are scalars (in[2][0], in[3][0])
struct kernel_nico_student_t_id_glm_lpdf {

    struct settings {
        bool include_log_sqrt_pi = true;
        bool include_terms_of_nu = true;
        bool include_log_sigma = true;
    };
    static constexpr int n_work = 1;

    static double chunk(const double* const* in, double* const* d, const int n, const settings& s, double* work) {

        static constexpr const char* function_name = "nico_student_t_id_glm_lpdf";
        const double* y = in[0];
        const double* f = in[1];
        const double nu = in[2][0];
        const double sigma = in[3][0];
        const double half_nu = 0.5 * nu;
        const double inverse_of_sigma = 1.0 / sigma;
        const double inverse_of_nu = 1.0 / nu;
        const double factor_of_partial_of_f = (nu + 1.0) / (nu * sigma);
        double* log1p_r = work;
        for (int k = 0; k < n; k++) {
            const double z = (y[k] - f[k]) * inverse_of_sigma;
            log1p_r[k] = z * z * inverse_of_nu;
        }
        nico::math::k_log1p(log1p_r, n);
        double sum_of_log1p_r = 0.0;
        for (int k = 0; k < n; k++) sum_of_log1p_r += log1p_r[k];
        double total = -(half_nu + 0.5) * sum_of_log1p_r;
        if (s.include_log_sqrt_pi) total -= n * 0.5723649429247001;
        if (s.include_terms_of_nu) {
            //// (lgamma: libm's, as nico_lgamma of a double)
            total += n * (std::lgamma(half_nu + 0.5) - std::lgamma(half_nu) - 0.5 * std::log(nu));
        }
        if (s.include_log_sigma) total -= n * std::log(sigma);
        const double digamma_terms = (d[2] != nullptr)
                                         ? stan::math::digamma(half_nu + 0.5) - stan::math::digamma(half_nu) + 1.0
                                         : 0.0;
        for (int k = 0; k < n; k++) {
            const double z = (y[k] - f[k]) * inverse_of_sigma;
            const double w = 1.0 / (1.0 + z * z * inverse_of_nu);
            const double partial_of_f = factor_of_partial_of_f * z * w;
            if (d[0] != nullptr) d[0][k] = -partial_of_f;
            if (d[1] != nullptr) d[1][k] = partial_of_f;
            if (d[2] != nullptr) d[2][k] = 0.5 * (digamma_terms - log1p_r[k] - (nu + 1.0) * w * inverse_of_nu);
            if (d[3] != nullptr) d[3][k] = (nu - (nu + 1.0) * w) * inverse_of_sigma;
        }
        //// the checks of Stan's student_t_lpdf when the sum is not finite
        if (!std::isfinite(total)) {
            stan::math::check_not_nan(function_name, "Random variable", Eigen::Map<const Eigen::Matrix<double, -1, 1>>(y, n));
            stan::math::check_finite(function_name, "Location parameter",
                                     Eigen::Map<const Eigen::Matrix<double, -1, 1>>(f, n));
        }
        return total;

    }

};

// ---- the Weibull GLM, scale exp(f): L = log(y), u = L - f, w = exp(shape u); log p = log(shape) + (shape - 1) L
//      - shape f - w (the first two when propto is false or shape is a parameter); a negative y gives -inf
template <bool is_lccdf>
struct kernel_nico_weibull_log_glm {

    struct settings {
        bool include_terms_of_shape = true;
    };
    static constexpr int n_work = 2;

    static double chunk(const double* const* in, double* const* d, const int n, const settings& s, double* work) {

        static constexpr const char* function_name = is_lccdf ? "nico_weibull_log_glm_lccdf"
                                                              : "nico_weibull_log_glm_lpdf";
        const double* y = in[0];
        const double* f = in[1];
        const double shape = in[2][0];
        double* log_y = work;
        double* w = work + n;
        nico::math::v_log(y, n, log_y);
        for (int k = 0; k < n; k++) w[k] = shape * (log_y[k] - f[k]);
        nico::math::k_exp(w, n);
        double total = 0.0;
        if constexpr (is_lccdf) {
            for (int k = 0; k < n; k++) total -= w[k];
        } else {
            for (int k = 0; k < n; k++) total -= shape * f[k] + w[k];
            if (s.include_terms_of_shape) {
                total += n * std::log(shape);
                double sum_of_log_y = 0.0;
                for (int k = 0; k < n; k++) sum_of_log_y += log_y[k];
                total += (shape - 1.0) * sum_of_log_y;
            }
        }
        for (int k = 0; k < n; k++) {
            const double u = log_y[k] - f[k];
            if constexpr (is_lccdf) {
                if (d[1] != nullptr) d[1][k] = shape * w[k];
                if (d[2] != nullptr) d[2][k] = -u * w[k];
            } else {
                if (d[1] != nullptr) d[1][k] = shape * (w[k] - 1.0);
                if (d[2] != nullptr) d[2][k] = 1.0 / shape + u * (1.0 - w[k]);
            }
        }
        //// the checks of Stan's weibull_lpdf / weibull_lccdf when the sum is not finite
        if (!std::isfinite(total)) {
            const Eigen::Map<const Eigen::Array<double, -1, 1>> y_of_chunk(y, n);
            for (int k = 0; k < n; k++) {
                if constexpr (is_lccdf) {
                    stan::math::check_nonnegative(function_name, "Random variable", y[k]);
                } else {
                    stan::math::check_finite(function_name, "Random variable", y[k]);
                }
            }
            if (!is_lccdf && (y_of_chunk < 0.0).any()) return -std::numeric_limits<double>::infinity();
            for (int k = 0; k < n; k++) {
                stan::math::check_positive_finite(function_name, "Scale parameter", std::exp(f[k]));
            }
        }
        return total;

    }

};

struct kernel_nico_weibull_log_glm_lpdf : public kernel_nico_weibull_log_glm<false> {};
struct kernel_nico_weibull_log_glm_lccdf : public kernel_nico_weibull_log_glm<true> {};

// ---- the ordered logistic GLM, F = inv_logit, u = eta - c_(y-1), v = eta - c_y: log(F(u) - F(v)) per row
//      (category 1: log F(-v); category K: log F(u)), as Stan's ordered_logistic; d eta = F(-u) - F(v),
//      d c_y += F(v) + 1 / expm1(c_y - c_(y-1)), d c_(y-1) -= F(-u) + 1 / expm1(c_y - c_(y-1))
struct kernel_nico_ordered_logistic_glm_lpmf {

    static double chunk(const double* eta,
                        const int* y,
                        const double* cuts,
                        const int n_cuts,
                        const int n,
                        double* d_eta,
                        double* d_cuts) {

        static constexpr const char* function_name = "nico_ordered_logistic_glm_lpmf";
        stan::math::check_finite(function_name, "Linear predictor", Eigen::Map<const Eigen::Matrix<double, -1, 1>>(eta, n));
        double* minus_u = nico_kernel_buffer(0, n);
        double* v = nico_kernel_buffer(1, n);
        double* F_of_minus_u = nico_kernel_buffer(2, n);
        double* F_of_v = nico_kernel_buffer(3, n);
        //// (c_0 = -inf and c_K = +inf: their terms are zero; 0 is put in their place for the kernels)
        for (int k = 0; k < n; k++) {
            const int category = y[k];
            minus_u[k] = category > 1 ? cuts[category - 2] - eta[k] : 0.0;
            v[k] = category <= n_cuts ? eta[k] - cuts[category - 1] : 0.0;
        }
        nico::math::v_inv_logit(minus_u, n, F_of_minus_u);
        nico::math::v_inv_logit(v, n, F_of_v);
        for (int k = 0; k < n; k++) {
            if (y[k] == 1) F_of_minus_u[k] = 0.0;
            if (y[k] == n_cuts + 1) F_of_v[k] = 0.0;
        }
        //// the value: -log1p_exp(v) (category 1), -log1p_exp(-u) (category K), else log_inv_logit_diff(u, v)
        double total = 0.0;
        double* log1p_exp_of_v = nico_kernel_buffer(1, n);
        double* log1p_exp_of_minus_u = nico_kernel_buffer(0, n);
        for (int k = 0; k < n; k++) {
            const double the_v = v[k];
            const double the_minus_u = minus_u[k];
            log1p_exp_of_v[k] = the_v;
            log1p_exp_of_minus_u[k] = the_minus_u;
            if (d_eta != nullptr) d_eta[k] = F_of_minus_u[k] - F_of_v[k];
        }
        nico::math::k_log1p_exp(log1p_exp_of_v, n);
        nico::math::k_log1p_exp(log1p_exp_of_minus_u, n);
        for (int k = 0; k < n; k++) {
            const int category = y[k];
            if (category == 1) {
                total -= log1p_exp_of_v[k];
            } else if (category == n_cuts + 1) {
                total -= log1p_exp_of_minus_u[k];
            } else {
                //// log(F(u) - F(v)) = log F(u) + log F(-v) + log1m_exp(v - u), u - v = c_y - c_(y-1)
                const double width = cuts[category - 1] - cuts[category - 2];
                total += -log1p_exp_of_minus_u[k] - log1p_exp_of_v[k] + stan::math::log1m_exp(-width);
            }
        }
        if (d_cuts != nullptr) {
            for (int k = 0; k < n; k++) {
                const int category = y[k];
                const double A = (category > 1 && category <= n_cuts)
                                     ? 1.0 / std::expm1(cuts[category - 1] - cuts[category - 2])
                                     : 0.0;
                if (category <= n_cuts) d_cuts[category - 1] += F_of_v[k] + A;
                if (category > 1) d_cuts[category - 2] -= F_of_minus_u[k] + A;
            }
        }
        return total;

    }

};

// ---- log_sum_exp of R rows: the largest value, then sum(exp(x - largest)) with the weights exp(x - largest)
struct kernel_nico_log_sum_exp {

    static double largest(const double* x,
                          const int n) {

        double m = -std::numeric_limits<double>::infinity();
        for (int k = 0; k < n; k++) m = std::fmax(m, x[k]);
        return m;

    }
    static double sum_and_weights(const double* x,
                                  const double largest,
                                  const int n,
                                  double* weights) {

        for (int k = 0; k < n; k++) weights[k] = x[k] - largest;
        nico::math::k_exp(weights, n);
        double sum = 0.0;
        for (int k = 0; k < n; k++) sum += weights[k];
        return sum;

    }
    static double log_of_sum(const double sum) {

        return std::log(sum);

    }

};

// ---- sum of log(x): log(x) per row, d x = 1 / x
struct kernel_nico_sum_log {

    struct settings {};
    static constexpr int n_work = 1;

    static double chunk(const double* const* in, double* const* d, const int n, const settings& s, double* work) {

        const double* x = in[0];
        nico::math::v_log(x, n, work);
        double total = 0.0;
        for (int k = 0; k < n; k++) {
            total += work[k];
            if (d[0] != nullptr) d[0][k] = 1.0 / x[k];
        }
        return total;

    }

};

// ---- dot_product(w, exp(x)): w exp(x) per row, d w = exp(x), d x = w exp(x)
struct kernel_nico_dot_product_exp {

    struct settings {};
    static constexpr int n_work = 1;

    static double chunk(const double* const* in, double* const* d, const int n, const settings& s, double* work) {

        const double* w = in[0];
        const double* x = in[1];
        nico::math::v_exp(x, n, work);
        double total = 0.0;
        for (int k = 0; k < n; k++) {
            total += w[k] * work[k];
            if (d[0] != nullptr) d[0][k] = work[k];
            if (d[1] != nullptr) d[1][k] = w[k] * work[k];
        }
        return total;

    }

};

}  // namespace nico::chunked_var






















