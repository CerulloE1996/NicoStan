#pragma once
//
// -| --------- NicoSIMD log inv_logit and log1m inv_logit of the same values, in one autodiff node ---------
//
//     nico_log_inv_logit_and_log1m_inv_logit(x)
//
// For a vector x of n values, the n x 2 matrix whose first column is log_inv_logit(x) = log(1 / (1 + exp(-x)))
//// and whose second column is log1m_inv_logit(x) = log(1 - 1 / (1 + exp(-x))), computed together from one exp and
//// one log1p per element:
//
//     e = exp(-|x|),   l = log1p(e),
//     log_inv_logit(x)   = min(x, 0) - l,
//     log1m_inv_logit(x) = min(-x, 0) - l,
//
// with the derivatives d / dx log_inv_logit(x) = inv_logit(-x) and d / dx log1m_inv_logit(x) = -inv_logit(x),
//// both from e (1 / (1 + e) and e / (1 + e)), computed in the forward pass and kept on the arena, so that the
//// reverse pass is the adjoint update alone. One node for the 2 n values, in place of two nodes (each with its own
//// exp and log1p of every element) for nico_log_inv_logit(x) and nico_log_inv_logit(-x).
//
//// A general function: any model that needs the log probability of an event and of its complement from the same
// logistic linear predictor (latent class and mixture models with logistic class or mixing probabilities,
//// zero-inflated and hurdle models, cure models, two binary latent conditions with logistic margins).
//// exp and log1p are BayesMVP's SIMD kernels (AVX2 / AVX-512 packets, the same kernels as nico_exp and nico_log1p).
//
// Declared in the Stan functions block (no body; stanc --allow-undefined) as
//
//     matrix nico_log_inv_logit_and_log1m_inv_logit(vector x);
//
//// It uses the namespace nico::math and the kernels of stan_external_functions.hpp, which it includes
//// (#pragma once).
//
// -----------------------------------------------------------------------------------------------------------

#include "stan_external_functions.hpp"

#include <stan/math/rev.hpp>
#include <stan/math/prim.hpp>

#include <Eigen/Dense>
#include <cmath>
#include <ostream>
#include <type_traits>

namespace nico::math {

//
// ---- the values of both columns and, when wanted, both derivatives, from the n values of x
//
inline void log_inv_logit_and_log1m_inv_logit_values(const double* x,
                                                     const int n,
                                                     double* e,
                                                     double* l,
                                                     double* log_inv_logit_of_x,
                                                     double* log1m_inv_logit_of_x,
                                                     double* inv_logit_of_minus_x,
                                                     double* inv_logit_of_x) {

    for (int i = 0; i < n; i++) e[i] = -std::abs(x[i]);
    nico::math::nico_inplace_exp(e, n);
    for (int i = 0; i < n; i++) l[i] = e[i];
    nico::math::nico_inplace_log1p(l, n);
    for (int i = 0; i < n; i++) {
        log_inv_logit_of_x[i] = std::fmin(x[i], 0.0) - l[i];
        log1m_inv_logit_of_x[i] = std::fmin(-x[i], 0.0) - l[i];
    }
    if (inv_logit_of_x != nullptr) {
        for (int i = 0; i < n; i++) {
            const double one_over_one_plus_e = 1.0 / (1.0 + e[i]);
            const double e_over_one_plus_e = e[i] * one_over_one_plus_e;
            const bool x_is_nonnegative = (x[i] >= 0.0);
            inv_logit_of_x[i] = x_is_nonnegative ? one_over_one_plus_e : e_over_one_plus_e;
            inv_logit_of_minus_x[i] = x_is_nonnegative ? e_over_one_plus_e : one_over_one_plus_e;
        }
    }

}
//
// ---- numbers: the n x 2 matrix of values
//
template <typename T_x, stan::require_eigen_col_vector_vt<std::is_arithmetic, T_x>* = nullptr>
inline Eigen::Matrix<double, -1, -1> nico_log_inv_logit_and_log1m_inv_logit(const T_x& x,
                                                                             std::ostream* /*pstream__*/) {

    const int n = static_cast<int>(x.size());
    Eigen::Matrix<double, -1, -1> out(n, 2);
    if (n == 0) return out;
    const auto& x_ref = stan::math::to_ref(x);
    scratch_t& buffers = scratch();
    buffers.ensure(n);
    double* x_values = buffers.a.data();
    double* e = buffers.b.data();
    double* l = buffers.c.data();
    for (int i = 0; i < n; i++) x_values[i] = x_ref.coeff(i);
    log_inv_logit_and_log1m_inv_logit_values(x_values, n, e, l, out.data(), out.data() + n, nullptr, nullptr);
    return out;

}
//
// ---- autodiff values: one node for the n x 2 results
//
template <typename T_x, stan::require_eigen_col_vector_vt<stan::is_var, T_x>* = nullptr>
inline Eigen::Matrix<stan::math::var, -1, -1> nico_log_inv_logit_and_log1m_inv_logit(
        const T_x& x,
        std::ostream* /*pstream__*/) {

    const int n = static_cast<int>(x.size());
    Eigen::Matrix<stan::math::var, -1, -1> out(n, 2);
    if (n == 0) return out;
    const auto& x_ref = stan::math::to_ref(x);
    auto& arena = stan::math::ChainableStack::instance_->memalloc_;
    //// (on the arena: the input nodes, the 2 n result nodes, the two derivatives of each element)
    stan::math::vari** x_nodes = arena.alloc_array<stan::math::vari*>(n);
    stan::math::vari* result_nodes = arena.alloc_array<stan::math::vari>(2 * n);
    double* derivatives = arena.alloc_array<double>(2 * n);
    scratch_t& buffers = scratch();
    buffers.ensure(2 * n);
    double* x_values = buffers.a.data();
    double* e = buffers.b.data();
    double* l = buffers.c.data();
    double* values = buffers.b.data() + n;
    for (int i = 0; i < n; i++) {
        x_nodes[i] = x_ref.coeff(i).vi_;
        x_values[i] = x_nodes[i]->val_;
    }
    //// (the second column's values into the upper half of buffer c, after l)
    log_inv_logit_and_log1m_inv_logit_values(x_values, n, e, l, values, buffers.c.data() + n,
                                             derivatives, derivatives + n);
    for (int i = 0; i < n; i++) ::new (static_cast<void*>(result_nodes + i)) stan::math::vari(values[i], false);
    for (int i = 0; i < n; i++) {
        ::new (static_cast<void*>(result_nodes + n + i)) stan::math::vari(buffers.c.data()[n + i], false);
    }
    stan::math::var* out_vars = out.data();
    for (int i = 0; i < 2 * n; i++) out_vars[i] = stan::math::var(result_nodes + i);
    stan::math::reverse_pass_callback([x_nodes, result_nodes, derivatives, n]() {

        //// d / dx log_inv_logit(x) = inv_logit(-x);  d / dx log1m_inv_logit(x) = -inv_logit(x)
        for (int i = 0; i < n; i++) {
            x_nodes[i]->adj_ += result_nodes[i].adj_ * derivatives[i]
                                - result_nodes[n + i].adj_ * derivatives[n + i];
        }

    });
    return out;

}

}  // namespace nico::math

using nico::math::nico_log_inv_logit_and_log1m_inv_logit;
