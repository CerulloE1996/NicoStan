#ifndef STAN_MATH_PRIM_PROB_MULTI_NORMAL_PREC_LPDF_HPP
#define STAN_MATH_PRIM_PROB_MULTI_NORMAL_PREC_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/log_determinant_ldlt.hpp>
#include <stan/math/prim/fun/max_size_mvt.hpp>
#include <stan/math/prim/fun/size_mvt.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/trace_quad_form.hpp>
#include <stan/math/prim/fun/vector_seq_view.hpp>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

template <bool propto, typename T_y, typename T_loc, typename T_covar>
return_type_t<T_y, T_loc, T_covar> multi_normal_prec_lpdf(
    const T_y& y, const T_loc& mu, const T_covar& Sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/multi_normal_prec_lpdf.hpp: observations more than
  ////  min(50, chunk_size); y, mu and the precision plain buffers)
  //// (one plain vector y and mu too: the chunked body takes one observation (its N_y == 1 / N_mu == 1 branches,
  ////  functions/multi_normal_prec_lpdf.hpp), so only the array test of the shared trait is left out here)
  if constexpr (::nico::chunked_functions::takes_plain_multivariate_operands<T_y, T_loc, T_covar>::value
                || (::nico::chunked_functions::is_plain_cutpoints<T_y>::value
                    && ::nico::chunked_functions::is_plain_cutpoints<T_loc>::value
                    && ::nico::chunked_functions::is_a_plain_matrix_of_numbers_or_vars<T_covar>::value
                    && !stan::is_constant_all<T_y, T_loc, T_covar>::value)) {
    //// (Rule 0's size test on the call's total element count, y's, mu's and the K x K matrix's elements together,
    ////  never the number of observations alone; agent 1's test on max_size_mvt(y, mu) kept as a comment)
    // if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size_mvt(y, mu)))
    if (size_mvt(y) > 0 && size_mvt(mu) > 0
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(
            (size_mvt(y) + size_mvt(mu)) * Sigma.rows() + Sigma.rows() * Sigma.cols()))
        && ::nico::chunked_functions::columns_are_read_by_the_body(y)
        && ::nico::chunked_functions::columns_are_read_by_the_body(mu)
        && ::nico::chunked_functions::a_matrix_is_a_plain_buffer(Sigma)) {
      return ::nico::chunked_functions::multi_normal_prec_lpdf_by_chunks<propto>(y, mu, Sigma);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; the stop
  ////  sits before the lambda, so it fires before the every_call path too (agent 097, 25 Nov; it was inside the lambda))
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("multi_normal_prec_lpdf",
      static_cast<long>((size_mvt(y) + size_mvt(mu)) * Sigma.rows() + Sigma.rows() * Sigma.cols()));
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_covar> {
#endif

  using T_covar_elem = typename scalar_type<T_covar>::type;
  using lp_type = return_type_t<T_y, T_loc, T_covar>;
  using Eigen::Matrix;
  using std::vector;
  static constexpr const char* function = "multi_normal_prec_lpdf";
  check_positive(function, "Precision matrix rows", Sigma.rows());

  size_t number_of_y = size_mvt(y);
  size_t number_of_mu = size_mvt(mu);
  if (number_of_y == 0 || number_of_mu == 0) {
    return 0;
  }
  check_consistent_sizes_mvt(function, "y", y, "mu", mu);

  lp_type lp(0);
  vector_seq_view<T_y> y_vec(y);
  vector_seq_view<T_loc> mu_vec(mu);
  size_t size_vec = max_size_mvt(y, mu);

  int size_y = y_vec[0].size();
  int size_mu = mu_vec[0].size();
  if (size_vec > 1) {
    for (size_t i = 1, size_mvt_y = size_mvt(y); i < size_mvt_y; i++) {
      check_size_match(function,
                       "Size of one of the vectors "
                       "of the random variable",
                       y_vec[i].size(),
                       "Size of the first vector of "
                       "the random variable",
                       size_y);
    }
    for (size_t i = 1, size_mvt_mu = size_mvt(mu); i < size_mvt_mu; i++) {
      check_size_match(function,
                       "Size of one of the vectors "
                       "of the location variable",
                       mu_vec[i].size(),
                       "Size of the first vector of "
                       "the location variable",
                       size_mu);
    }
  }

  check_size_match(function, "Size of random variable", size_y,
                   "size of location parameter", size_mu);
  check_size_match(function, "Size of random variable", size_y,
                   "rows of covariance parameter", Sigma.rows());
  check_size_match(function, "Size of random variable", size_y,
                   "columns of covariance parameter", Sigma.cols());

  for (size_t i = 0; i < size_vec; i++) {
    check_finite(function, "Location parameter", mu_vec[i]);
    check_not_nan(function, "Random variable", y_vec[i]);
  }
  const auto& Sigma_ref = to_ref(Sigma);
  check_symmetric(function, "Precision matrix", Sigma_ref);

  auto ldlt_Sigma = make_ldlt_factor(Sigma_ref);
  check_ldlt_factor(function, "LDLT_Factor of precision parameter", ldlt_Sigma);

  if (size_y == 0) {
    return lp;
  }

  if (include_summand<propto, T_covar_elem>::value) {
    lp += 0.5 * log_determinant_ldlt(ldlt_Sigma) * size_vec;
  }

  if (include_summand<propto>::value) {
    lp += NEG_LOG_SQRT_TWO_PI * size_y * size_vec;
  }

  if (include_summand<propto, T_y, T_loc, T_covar_elem>::value) {
    lp_type sum_lp_vec(0.0);
    for (size_t i = 0; i < size_vec; i++) {
      const auto& y_col = as_column_vector_or_scalar(y_vec[i]);
      const auto& mu_col = as_column_vector_or_scalar(mu_vec[i]);
      sum_lp_vec += trace_quad_form(Sigma_ref, y_col - mu_col);
    }
    lp -= 0.5 * sum_lp_vec;
  }
  return lp;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(Sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_normal_prec_lpdf>(y, mu, Sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_normal_prec_lpdf, propto>(
          [](const auto&... nico_a) { return multi_normal_prec_lpdf<propto>(nico_a...); }, y, mu, Sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(Sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multi_normal_prec_lpdf<propto>(nico_a...); }(y, mu, Sigma));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_loc, typename T_covar>
inline return_type_t<T_y, T_loc, T_covar> multi_normal_prec_lpdf(
    const T_y& y, const T_loc& mu, const T_covar& Sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the call without propto, Stan's propto false: chunk by chunk as above, before the engine's route)
  //// (one plain vector y and mu too: the chunked body takes one observation (its N_y == 1 / N_mu == 1 branches,
  ////  functions/multi_normal_prec_lpdf.hpp), so only the array test of the shared trait is left out here)
  if constexpr (::nico::chunked_functions::takes_plain_multivariate_operands<T_y, T_loc, T_covar>::value
                || (::nico::chunked_functions::is_plain_cutpoints<T_y>::value
                    && ::nico::chunked_functions::is_plain_cutpoints<T_loc>::value
                    && ::nico::chunked_functions::is_a_plain_matrix_of_numbers_or_vars<T_covar>::value
                    && !stan::is_constant_all<T_y, T_loc, T_covar>::value)) {
    //// (Rule 0's size test on the call's total element count, y's, mu's and the K x K matrix's elements together,
    ////  never the number of observations alone; agent 1's test on max_size_mvt(y, mu) kept as a comment)
    // if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size_mvt(y, mu)))
    if (size_mvt(y) > 0 && size_mvt(mu) > 0
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(
            (size_mvt(y) + size_mvt(mu)) * Sigma.rows() + Sigma.rows() * Sigma.cols()))
        && ::nico::chunked_functions::columns_are_read_by_the_body(y)
        && ::nico::chunked_functions::columns_are_read_by_the_body(mu)
        && ::nico::chunked_functions::a_matrix_is_a_plain_buffer(Sigma)) {
      return ::nico::chunked_functions::multi_normal_prec_lpdf_by_chunks<false>(y, mu, Sigma);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; the stop
  ////  sits before the lambda, so it fires before the every_call path too (agent 097, 25 Nov; it was inside the lambda))
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("multi_normal_prec_lpdf",
      static_cast<long>((size_mvt(y) + size_mvt(mu)) * Sigma.rows() + Sigma.rows() * Sigma.cols()));
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_covar> {
#endif

  return multi_normal_prec_lpdf<false>(y, mu, Sigma);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(Sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_normal_prec_lpdf>(y, mu, Sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_normal_prec_lpdf, false>(
          [](const auto&... nico_a) { return multi_normal_prec_lpdf(nico_a...); }, y, mu, Sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(Sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multi_normal_prec_lpdf(nico_a...); }(y, mu, Sigma));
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
