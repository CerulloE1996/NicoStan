#ifndef STAN_MATH_PRIM_PROB_MULTI_STUDENT_T_LPDF_HPP
#define STAN_MATH_PRIM_PROB_MULTI_STUDENT_T_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/is_inf.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/max_size_mvt.hpp>
#include <stan/math/prim/fun/size_mvt.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/vector_seq_view.hpp>
#include <cmath>
#include <cstdlib>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup multivar_dists
 * The log of the multivariate student t density for the given y, mu,
 * nu, and scale matrix.
 *
 * This version of the function is vectorized on y and mu.
 *
 * @param y scalar vector of random variates
 * @param nu scalar degrees of freedom
 * @param mu location vector
 * @param Sigma scale matrix
 * @return The log of the multivariate student t density.
 * @throw std::domain_error if LL' is not square, not symmetric,
 * or not semi-positive definite.
 * @tparam T_y Type of scalar.
 * @tparam T_dof Type of scalar.
 * @tparam T_loc Type of location.
 * @tparam T_scale Type of scale.
 * @return log probability of the multivariate student t distribution.
 */
template <bool propto, typename T_y, typename T_dof, typename T_loc,
          typename T_scale>
return_type_t<T_y, T_dof, T_loc, T_scale> multi_student_t_lpdf(
    const T_y& y, const T_dof& nu, const T_loc& mu, const T_scale& Sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/multi_student_t_lpdf.hpp: observations more than
  ////  min(50, chunk_size); y, mu and Sigma plain buffers, nu one number or one var)
  if constexpr (::nico::chunked_functions::takes_plain_multivariate_operands_and_one_nu<T_y, T_dof, T_loc,
                                                                                         T_scale>::value
                || (::nico::chunked_functions::is_plain_cutpoints<T_y>::value
                    && ::nico::chunked_functions::is_plain_cutpoints<T_loc>::value
                    && ::nico::chunked_functions::is_a_plain_matrix_of_numbers_or_vars<T_scale>::value
                    && (std::is_arithmetic<std::decay_t<T_dof>>::value
                        || std::is_same<std::decay_t<T_dof>, stan::math::var>::value)
                    && !stan::is_constant_all<T_y, T_dof, T_loc, T_scale>::value)) {
    //// (Rule 0's size test on the call's total element count, y's, mu's and the K x K matrix's elements together,
    ////  never the number of observations alone; agent 1's test on max_size_mvt(y, mu) kept as a comment)
    // if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size_mvt(y, mu)))
    if (size_mvt(y) > 0 && size_mvt(mu) > 0
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(
            (size_mvt(y) + size_mvt(mu)) * Sigma.rows() + Sigma.rows() * Sigma.cols()))
        && ::nico::chunked_functions::columns_are_read_by_the_body(y)
        && ::nico::chunked_functions::columns_are_read_by_the_body(mu)
        && ::nico::chunked_functions::a_matrix_is_a_plain_buffer(Sigma)) {
      return ::nico::chunked_functions::multi_student_t_lpdf_by_chunks<propto>(y, nu, mu, Sigma);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; the stop
  ////  sits before the lambda, so it fires before the every_call path too (agent 097, 25 Nov; it was inside the lambda))
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("multi_student_t_lpdf",
      static_cast<long>((size_mvt(y) + size_mvt(mu)) * Sigma.rows() + Sigma.rows() * Sigma.cols()));
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_dof, T_loc, T_scale> {
#endif

  using T_scale_elem = typename scalar_type<T_scale>::type;
  using lp_type = return_type_t<T_y, T_dof, T_loc, T_scale>;
  using Eigen::Matrix;
  using std::log;
  using std::vector;
  static constexpr const char* function = "multi_student_t";
  check_not_nan(function, "Degrees of freedom parameter", nu);
  check_positive(function, "Degrees of freedom parameter", nu);
  check_finite(function, "Degrees of freedom parameter", nu);

  check_consistent_sizes_mvt(function, "y", y, "mu", mu);

  vector_seq_view<T_y> y_vec(y);
  vector_seq_view<T_loc> mu_vec(mu);
  size_t size_vec = max_size_mvt(y, mu);
  if (size_vec == 0) {
    return 0;
  }

  int num_dims = y_vec[0].size();
  if (num_dims == 0) {
    return 0;
  }

  for (size_t i = 1, size_mvt_y = size_mvt(y); i < size_mvt_y; i++) {
    check_size_match(
        function, "Size of one of the vectors of the random variable",
        y_vec[i].size(), "Size of another vector of the random variable",
        y_vec[i - 1].size());
  }

  for (size_t i = 1, size_mvt_mu = size_mvt(mu); i < size_mvt_mu; i++) {
    check_size_match(function,
                     "Size of one of the vectors "
                     "of the location variable",
                     mu_vec[i].size(),
                     "Size of another vector of "
                     "the location variable",
                     mu_vec[i - 1].size());
  }

  check_size_match(function, "Size of random variable", num_dims,
                   "size of location parameter", mu_vec[0].size());
  check_size_match(function, "Size of random variable", num_dims,
                   "rows of scale parameter", Sigma.rows());
  check_size_match(function, "Size of random variable", num_dims,
                   "columns of scale parameter", Sigma.cols());

  for (size_t i = 0; i < size_vec; i++) {
    check_finite(function, "Location parameter", mu_vec[i]);
    check_not_nan(function, "Random variable", y_vec[i]);
  }
  const auto& Sigma_ref = to_ref(Sigma);
  check_symmetric(function, "Scale parameter", Sigma_ref);

  auto ldlt_Sigma = make_ldlt_factor(Sigma_ref);
  check_ldlt_factor(function, "LDLT_Factor of scale parameter", ldlt_Sigma);

  lp_type lp(0);

  if (include_summand<propto, T_dof>::value) {
    lp += lgamma(0.5 * (nu + num_dims)) * size_vec;
    lp -= lgamma(0.5 * nu) * size_vec;
    lp -= (0.5 * num_dims) * log(nu) * size_vec;
  }

  if (include_summand<propto>::value) {
    lp -= (0.5 * num_dims) * LOG_PI * size_vec;
  }

  using Eigen::Array;

  if (include_summand<propto, T_scale_elem>::value) {
    lp -= 0.5 * log_determinant_ldlt(ldlt_Sigma) * size_vec;
  }

  if (include_summand<propto, T_y, T_dof, T_loc, T_scale_elem>::value) {
    lp_type sum_lp_vec(0.0);
    for (size_t i = 0; i < size_vec; i++) {
      const auto& y_col = as_column_vector_or_scalar(y_vec[i]);
      const auto& mu_col = as_column_vector_or_scalar(mu_vec[i]);
      sum_lp_vec
          += log1p(trace_inv_quad_form_ldlt(ldlt_Sigma, y_col - mu_col) / nu);
    }
    lp -= 0.5 * (nu + num_dims) * sum_lp_vec;
  }
  return lp;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(nu), decltype(mu), decltype(Sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_student_t_lpdf>(y, nu, mu, Sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_student_t_lpdf, propto>(
          [](const auto&... nico_a) { return multi_student_t_lpdf<propto>(nico_a...); }, y, nu, mu, Sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(nu), decltype(mu), decltype(Sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multi_student_t_lpdf<propto>(nico_a...); }(y, nu, mu, Sigma));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_dof, typename T_loc, typename T_scale>
inline return_type_t<T_y, T_dof, T_loc, T_scale> multi_student_t_lpdf(
    const T_y& y, const T_dof& nu, const T_loc& mu, const T_scale& Sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the call without propto, Stan's propto false: chunk by chunk as above, before the engine's route)
  if constexpr (::nico::chunked_functions::takes_plain_multivariate_operands_and_one_nu<T_y, T_dof, T_loc,
                                                                                         T_scale>::value
                || (::nico::chunked_functions::is_plain_cutpoints<T_y>::value
                    && ::nico::chunked_functions::is_plain_cutpoints<T_loc>::value
                    && ::nico::chunked_functions::is_a_plain_matrix_of_numbers_or_vars<T_scale>::value
                    && (std::is_arithmetic<std::decay_t<T_dof>>::value
                        || std::is_same<std::decay_t<T_dof>, stan::math::var>::value)
                    && !stan::is_constant_all<T_y, T_dof, T_loc, T_scale>::value)) {
    //// (Rule 0's size test on the call's total element count, y's, mu's and the K x K matrix's elements together,
    ////  never the number of observations alone; agent 1's test on max_size_mvt(y, mu) kept as a comment)
    // if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size_mvt(y, mu)))
    if (size_mvt(y) > 0 && size_mvt(mu) > 0
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(
            (size_mvt(y) + size_mvt(mu)) * Sigma.rows() + Sigma.rows() * Sigma.cols()))
        && ::nico::chunked_functions::columns_are_read_by_the_body(y)
        && ::nico::chunked_functions::columns_are_read_by_the_body(mu)
        && ::nico::chunked_functions::a_matrix_is_a_plain_buffer(Sigma)) {
      return ::nico::chunked_functions::multi_student_t_lpdf_by_chunks<false>(y, nu, mu, Sigma);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; the stop
  ////  sits before the lambda, so it fires before the every_call path too (agent 097, 25 Nov; it was inside the lambda))
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("multi_student_t_lpdf",
      static_cast<long>((size_mvt(y) + size_mvt(mu)) * Sigma.rows() + Sigma.rows() * Sigma.cols()));
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_dof, T_loc, T_scale> {
#endif

  return multi_student_t_lpdf<false>(y, nu, mu, Sigma);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(nu), decltype(mu), decltype(Sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_student_t_lpdf>(y, nu, mu, Sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_student_t_lpdf, false>(
          [](const auto&... nico_a) { return multi_student_t_lpdf(nico_a...); }, y, nu, mu, Sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(nu), decltype(mu), decltype(Sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multi_student_t_lpdf(nico_a...); }(y, nu, mu, Sigma));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan
#endif
