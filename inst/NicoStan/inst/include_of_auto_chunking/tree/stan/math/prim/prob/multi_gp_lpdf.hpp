#ifndef STAN_MATH_PRIM_PROB_MULTI_GP_LPDF_HPP
#define STAN_MATH_PRIM_PROB_MULTI_GP_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multi_gp_lpdf_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/log_determinant_ldlt.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/fun/trace_gen_inv_quad_form_ldlt.hpp>
#include <stan/math/prim/fun/constants.hpp>

namespace stan {
namespace math {

/** \ingroup multivar_dists
 * The log of a multivariate Gaussian Process for the given y, Sigma, and
 * w.  y is a dxN matrix, where each column is a different observation and each
 * row is a different output dimension.  The Gaussian Process is assumed to
 * have a scaled kernel matrix with a different scale for each output dimension.
 * This distribution is equivalent to:
 *    for (i in 1:d) row(y, i) ~ multi_normal(0, (1/w[i])*Sigma).
 *
 * @tparam T_y type of scalar
 * @tparam T_covar type of kernel
 * @tparam T_w type of weight
 * @param y A dxN matrix
 * @param Sigma The NxN kernel matrix
 * @param w A d-dimensional vector of positive inverse scale parameters for each
 * output.
 * @return The log of the multivariate GP density.
 * @throw std::domain_error if Sigma is not square, not symmetric,
 * or not semi-positive definite.
 */
template <bool propto, typename T_y, typename T_covar, typename T_w,
          require_all_matrix_t<T_y, T_covar>* = nullptr,
          require_col_vector_t<T_w>* = nullptr>
return_type_t<T_y, T_covar, T_w> multi_gp_lpdf(const T_y& y,
                                               const T_covar& Sigma,
                                               const T_w& w) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/multi_gp_lpdf.hpp, agent 103: y's or Sigma's elements more than
  ////  min(50, chunk_size); y and Sigma plain matrices, w a plain column, of vars or of numbers)
  if constexpr ((std::is_same<std::decay_t<T_y>, Eigen::Matrix<stan::math::var, -1, -1>>::value
                 || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, -1>>::value
                 || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                 || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value)
                && (std::is_same<std::decay_t<T_covar>, Eigen::Matrix<stan::math::var, -1, -1>>::value
                    || std::is_same<std::decay_t<T_covar>, Eigen::Matrix<double, -1, -1>>::value
                    || std::is_same<std::decay_t<T_covar>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                    || std::is_same<std::decay_t<T_covar>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value)
                && (std::is_same<std::decay_t<T_w>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    || std::is_same<std::decay_t<T_w>, Eigen::Matrix<double, -1, 1>>::value
                    || std::is_same<std::decay_t<T_w>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                    || std::is_same<std::decay_t<T_w>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)
                && !is_constant_all<T_y, T_covar, T_w>::value) {
    if (::nico::chunked_functions::runs_by_chunks(std::max(static_cast<long>(y.size()), static_cast<long>(Sigma.size())))
        && ::nico::chunked_functions::a_matrix_is_a_plain_buffer(y)
        && ::nico::chunked_functions::a_matrix_is_a_plain_buffer(Sigma)
        && ::nico::chunked_functions::rows_are_read_by_chunks(w)) {
      return ::nico::chunked_functions::multi_gp_lpdf_by_chunks<propto>(y, Sigma, w);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_covar, T_w> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("multi_gp_lpdf", std::max(::nico::chunked_functions::elements_of_an_operand(y), ::nico::chunked_functions::elements_of_an_operand(Sigma)));
#endif

  using T_lp = return_type_t<T_y, T_covar, T_w>;
  static constexpr const char* function = "multi_gp_lpdf";
  check_size_match(function, "Size of random variable (rows y)", y.rows(),
                   "Size of kernel scales (w)", w.size());
  check_size_match(function, "Size of random variable", y.cols(),
                   "rows of covariance parameter", Sigma.rows());
  check_positive(function, "Kernel rows", Sigma.rows());

  const auto& Sigma_ref = to_ref(Sigma);
  const auto& w_ref = to_ref(w);
  const auto& y_t_ref = to_ref(y.transpose());

  check_finite(function, "Kernel", Sigma_ref);
  check_symmetric(function, "Kernel", Sigma_ref);
  check_positive_finite(function, "Kernel scales", w_ref);
  check_finite(function, "Random variable", y_t_ref);

  auto ldlt_Sigma = make_ldlt_factor(Sigma_ref);
  check_ldlt_factor(function, "LDLT_Factor of Sigma", ldlt_Sigma);

  T_lp lp(0.0);

  if (y.rows() == 0) {
    return lp;
  }

  if (include_summand<propto>::value) {
    lp += NEG_LOG_SQRT_TWO_PI * y.size();
  }

  if (include_summand<propto, T_covar>::value) {
    lp -= 0.5 * log_determinant_ldlt(ldlt_Sigma) * y.rows();
  }

  if (include_summand<propto, T_w>::value) {
    lp += (0.5 * y.cols()) * sum(log(w_ref));
  }

  if (include_summand<propto, T_y, T_w, T_covar>::value) {
    lp -= 0.5 * trace_gen_inv_quad_form_ldlt(w_ref, ldlt_Sigma, y_t_ref);
  }

  return lp;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(Sigma), decltype(w)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_gp_lpdf>(y, Sigma, w)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_gp_lpdf, propto>(
          [](const auto&... nico_a) { return multi_gp_lpdf<propto>(nico_a...); }, y, Sigma, w);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(Sigma), decltype(w)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multi_gp_lpdf<propto>(nico_a...); }(y, Sigma, w));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_covar, typename T_w>
inline return_type_t<T_y, T_covar, T_w> multi_gp_lpdf(const T_y& y,
                                                      const T_covar& Sigma,
                                                      const T_w& w) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 103: above min(50, chunk_size) straight to the overload that holds the chunked route, with its own types)
  if (::nico::chunked_functions::runs_by_chunks(std::max(static_cast<long>(y.size()), static_cast<long>(Sigma.size())))) {
    return multi_gp_lpdf<false>(y, Sigma, w);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_covar, T_w> {
#endif

  return multi_gp_lpdf<false>(y, Sigma, w);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(Sigma), decltype(w)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_gp_lpdf>(y, Sigma, w)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_gp_lpdf, false>(
          [](const auto&... nico_a) { return multi_gp_lpdf(nico_a...); }, y, Sigma, w);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(Sigma), decltype(w)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multi_gp_lpdf(nico_a...); }(y, Sigma, w));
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
