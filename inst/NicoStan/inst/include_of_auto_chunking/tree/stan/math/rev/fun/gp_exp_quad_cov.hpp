#ifndef STAN_MATH_REV_FUN_GP_EXP_QUAD_COV_HPP
#define STAN_MATH_REV_FUN_GP_EXP_QUAD_COV_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gp_exp_quad_cov_declared.hpp>
#include <algorithm>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/adjoint_of.hpp>
#include <stan/math/rev/fun/exp.hpp>
#include <stan/math/rev/fun/squared_distance.hpp>
#include <stan/math/rev/fun/value_of.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/gp_exp_quad_cov.hpp>
#include <cmath>
#include <type_traits>
#include <vector>

namespace stan {
namespace math {

/**
 * Returns a squared exponential kernel.
 *
 * @tparam T_x type of elements in the vector
 * @param x std::vector input that can be used in square distance
 *    Assumes each element of x is the same size
 * @param sigma standard deviation
 * @param length_scale length scale
 * @return squared distance
 * @throw std::domain_error if sigma <= 0, l <= 0, or
 *   x is nan or infinite
 */
template <typename T_x, typename T_sigma, require_st_arithmetic<T_x>* = nullptr,
          require_stan_scalar_t<T_sigma>* = nullptr>
inline Eigen::Matrix<var, -1, -1> gp_exp_quad_cov(const std::vector<T_x>& x,
                                                  const T_sigma sigma,
                                                  const var length_scale) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the chunked route, functions/gp_exp_quad_cov.hpp: its x.size() x x.size() result chunk by chunk over the
  ////  columns; sigma a number or a var, length_scale a var, as this overload takes them)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()) * static_cast<long>(x.size()))) {
    //// (the result a handle the engine fills in onto the two stores of the evaluation: no element made)
    return ::nico::chunked_functions::gp_exp_quad_cov_by_chunks<matrix_v>(x, sigma, length_scale);
  }
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<stan::math::var, -1, -1> {
  //// (no chunked route took the call: Stan's own whole body, its x.size() x x.size() covariance, never runs above
  ////  min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("gp_exp_quad_cov", static_cast<long>(x.size()) * static_cast<long>(x.size()));
#endif

  check_positive("gp_exp_quad_cov", "sigma", sigma);
  check_positive("gp_exp_quad_cov", "length_scale", length_scale);
  size_t x_size = x.size();
  for (size_t i = 0; i < x_size; ++i) {
    check_not_nan("gp_exp_quad_cov", "x", x[i]);
  }

  Eigen::Matrix<var, -1, -1> cov(x_size, x_size);
  if (x_size == 0) {
    return cov;
  }
  size_t l_tri_size = x_size * (x_size - 1) / 2;
  arena_matrix<Eigen::Matrix<double, -1, 1>> sq_dists_lin(l_tri_size);
  arena_matrix<Eigen::Matrix<var, -1, 1>> cov_l_tri_lin(l_tri_size);
  arena_matrix<Eigen::Matrix<var, -1, 1>> cov_diag(
      is_constant<T_sigma>::value ? 0 : x_size);

  double l_val = value_of(length_scale);
  double sigma_sq = square(value_of(sigma));
  double neg_half_inv_l_sq = -0.5 / square(l_val);

  size_t block_size = 10;
  size_t pos = 0;
  for (size_t jb = 0; jb < x_size; jb += block_size) {
    size_t j_end = std::min(x_size, jb + block_size);
    size_t j_size = j_end - jb;
    cov.diagonal().segment(jb, j_size)
        = Eigen::Matrix<double, -1, 1>::Constant(j_size, sigma_sq);
    if (!is_constant<T_sigma>::value) {
      cov_diag.segment(jb, j_size) = cov.diagonal().segment(jb, j_size);
    }
    for (size_t ib = jb; ib < x_size; ib += block_size) {
      size_t i_end = std::min(x_size, ib + block_size);
      for (size_t j = jb; j < j_end; ++j) {
        for (size_t i = std::max(ib, j + 1); i < i_end; ++i) {
          sq_dists_lin.coeffRef(pos) = squared_distance(x[i], x[j]);
          cov_l_tri_lin.coeffRef(pos) = cov.coeffRef(j, i) = cov.coeffRef(i, j)
              = sigma_sq * exp(sq_dists_lin.coeff(pos) * neg_half_inv_l_sq);
          pos++;
        }
      }
    }
  }

  reverse_pass_callback(
      [cov_l_tri_lin, cov_diag, sq_dists_lin, sigma, length_scale, x_size]() {
        size_t l_tri_size = x_size * (x_size - 1) / 2;
        double adjl = 0;
        double adjsigma = 0;
        for (Eigen::Index pos = 0; pos < l_tri_size; pos++) {
          double prod_add
              = cov_l_tri_lin.coeff(pos).val() * cov_l_tri_lin.coeff(pos).adj();
          adjl += prod_add * sq_dists_lin.coeff(pos);
          if (!is_constant<T_sigma>::value) {
            adjsigma += prod_add;
          }
        }
        if (!is_constant<T_sigma>::value) {
          adjsigma += (cov_diag.val().array() * cov_diag.adj().array()).sum();
          adjoint_of(sigma) += adjsigma * 2 / value_of(sigma);
        }
        double l_val = value_of(length_scale);
        length_scale.adj() += adjl / (l_val * l_val * l_val);
      });

  return cov;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(sigma), decltype(length_scale)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gp_exp_quad_cov>(x, sigma, length_scale)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gp_exp_quad_cov, false>(
          [](const auto&... nico_a) { return gp_exp_quad_cov(nico_a...); }, x, sigma, length_scale);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(sigma), decltype(length_scale)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return gp_exp_quad_cov(nico_a...); }(x, sigma, length_scale));
    } else {
      if (::nico::auto_chunking::more_than_one_chunk()
          && x.size() > 0
          && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(x.size()))
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))) {
        return gp_exp_quad_cov<T_x, T_sigma, stan::math::var>(x, sigma, length_scale);
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    if (::nico::auto_chunking::more_than_one_chunk()
        && x.size() > 0
        && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(x.size()))
        && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))) {
      return gp_exp_quad_cov<T_x, T_sigma, stan::math::var>(x, sigma, length_scale);
    }
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan
#endif
