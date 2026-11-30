#ifndef STAN_MATH_PRIM_PROB_LKJ_COV_LPDF_HPP
#define STAN_MATH_PRIM_PROB_LKJ_COV_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/lkj_cov_lpdf_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/prob/lognormal_lpdf.hpp>
#include <stan/math/prim/prob/lkj_corr_lpdf.hpp>

namespace stan {
namespace math {

/**
  @deprecated
  */
// LKJ_cov(y|mu, sigma, eta) [ y covariance matrix (not correlation matrix)
//                         mu vector, sigma > 0 vector, eta > 0 ]
template <bool propto, typename T_y, typename T_loc, typename T_scale,
          typename T_shape, require_eigen_matrix_dynamic_t<T_y>* = nullptr,
          require_all_eigen_col_vector_t<T_loc, T_scale>* = nullptr>
return_type_t<T_y, T_loc, T_scale, T_shape> lkj_cov_lpdf(const T_y& y,
                                                         const T_loc& mu,
                                                         const T_scale& sigma,
                                                         const T_shape& eta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/lkj_cov_lpdf.hpp, agent 103: K K elements more than
  ////  min(50, chunk_size); y a plain matrix, mu and sigma plain columns, of vars or numbers; eta a var or a number)
  if constexpr ((std::is_same<std::decay_t<T_y>, Eigen::Matrix<stan::math::var, -1, -1>>::value
                 || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, -1>>::value
                 || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                 || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value)
                && (std::is_same<std::decay_t<T_loc>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    || std::is_same<std::decay_t<T_loc>, Eigen::Matrix<double, -1, 1>>::value
                    || std::is_same<std::decay_t<T_loc>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                    || std::is_same<std::decay_t<T_loc>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)
                && (std::is_same<std::decay_t<T_scale>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    || std::is_same<std::decay_t<T_scale>, Eigen::Matrix<double, -1, 1>>::value
                    || std::is_same<std::decay_t<T_scale>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                    || std::is_same<std::decay_t<T_scale>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)
                && (std::is_same<std::decay_t<T_shape>, stan::math::var>::value
                    || std::is_arithmetic<std::decay_t<T_shape>>::value)
                && !is_constant_all<T_y, T_loc, T_scale, T_shape>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(y.size()))
        && ::nico::chunked_functions::a_matrix_is_a_plain_buffer(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)) {
      return ::nico::chunked_functions::lkj_cov_lpdf_by_chunks<propto>(y, mu, sigma, eta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale, T_shape> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lkj_cov_lpdf", ::nico::chunked_functions::elements_of_an_operand(y));
#endif

  static constexpr const char* function = "lkj_cov_lpdf";
  check_size_match(function, "Rows of location parameter", mu.rows(),
                   "columns of scale parameter", sigma.rows());
  check_square(function, "random variable", y);
  check_size_match(function, "Rows of random variable", y.rows(),
                   "rows of location parameter", mu.rows());
  const auto& y_ref = to_ref(y);
  const auto& mu_ref = to_ref(mu);
  const auto& sigma_ref = to_ref(sigma);
  check_positive(function, "Shape parameter", eta);
  check_finite(function, "Location parameter", mu_ref);
  check_finite(function, "Scale parameter", sigma_ref);
  check_finite(function, "Covariance matrix", y_ref);

  return_type_t<T_y, T_loc, T_scale, T_shape> lp(0.0);

  const unsigned int K = y.rows();
  const Eigen::Array<value_type_t<T_y>, -1, 1> sds
      = y_ref.diagonal().array().sqrt();
  for (unsigned int k = 0; k < K; k++) {
    lp += lognormal_lpdf<propto>(sds(k), mu_ref(k), sigma_ref(k));
  }
  if (stan::is_constant_all<T_shape>::value && eta == 1.0) {
    // no need to rescale y into a correlation matrix
    lp += lkj_corr_lpdf<propto>(y_ref, eta);
    return lp;
  }
  Eigen::DiagonalMatrix<value_type_t<T_y>, -1> D(K);
  D.diagonal() = sds.inverse();
  lp += lkj_corr_lpdf<propto>(D * y_ref * D, eta);
  return lp;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(sigma), decltype(eta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lkj_cov_lpdf>(y, mu, sigma, eta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lkj_cov_lpdf, propto>(
          [](const auto&... nico_a) { return lkj_cov_lpdf<propto>(nico_a...); }, y, mu, sigma, eta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(sigma), decltype(eta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return lkj_cov_lpdf<propto>(nico_a...); }(y, mu, sigma, eta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
  @deprecated
  */
// LKJ_Cov(y|mu, sigma, eta) [ y covariance matrix (not correlation matrix)
//                         mu scalar, sigma > 0 scalar, eta > 0 ]
template <bool propto, typename T_y, typename T_loc, typename T_scale,
          typename T_shape, require_eigen_matrix_dynamic_t<T_y>* = nullptr,
          require_all_stan_scalar_t<T_loc, T_scale>* = nullptr>
return_type_t<T_y, T_loc, T_scale, T_shape> lkj_cov_lpdf(const T_y& y,
                                                         const T_loc& mu,
                                                         const T_scale& sigma,
                                                         const T_shape& eta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/lkj_cov_lpdf.hpp, agent 103: K K elements more than
  ////  min(50, chunk_size); y a plain square matrix of vars or numbers; mu, sigma, eta vars or numbers)
  if constexpr ((std::is_same<std::decay_t<T_y>, Eigen::Matrix<stan::math::var, -1, -1>>::value
                 || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, -1>>::value
                 || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                 || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value)
                && (std::is_same<std::decay_t<T_loc>, stan::math::var>::value
                    || std::is_arithmetic<std::decay_t<T_loc>>::value)
                && (std::is_same<std::decay_t<T_scale>, stan::math::var>::value
                    || std::is_arithmetic<std::decay_t<T_scale>>::value)
                && (std::is_same<std::decay_t<T_shape>, stan::math::var>::value
                    || std::is_arithmetic<std::decay_t<T_shape>>::value)
                && !is_constant_all<T_y, T_loc, T_scale, T_shape>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(y.size()))
        && ::nico::chunked_functions::a_matrix_is_a_plain_buffer(y) && y.rows() == y.cols()) {
      return ::nico::chunked_functions::lkj_cov_lpdf_by_chunks<propto>(y, mu, sigma, eta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale, T_shape> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lkj_cov_lpdf", ::nico::chunked_functions::elements_of_an_operand(y));
#endif

  static constexpr const char* function = "lkj_cov_lpdf";
  check_positive(function, "Shape parameter", eta);
  check_finite(function, "Location parameter", mu);
  check_finite(function, "Scale parameter", sigma);
  const auto& y_ref = to_ref(y);
  check_finite(function, "Covariance matrix", y_ref);

  return_type_t<T_y, T_loc, T_scale, T_shape> lp(0.0);

  const unsigned int K = y.rows();
  const Eigen::Array<value_type_t<T_y>, -1, 1> sds
      = y_ref.diagonal().array().sqrt();
  for (unsigned int k = 0; k < K; k++) {
    lp += lognormal_lpdf<propto>(sds(k), mu, sigma);
  }
  if (stan::is_constant_all<T_shape>::value && eta == 1.0) {
    // no need to rescale y into a correlation matrix
    lp += lkj_corr_lpdf<propto>(y_ref, eta);
    return lp;
  }
  Eigen::DiagonalMatrix<value_type_t<T_y>, -1> D(K);
  D.diagonal() = sds.inverse();
  lp += lkj_corr_lpdf<propto>(D * y_ref * D, eta);
  return lp;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(sigma), decltype(eta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lkj_cov_lpdf>(y, mu, sigma, eta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lkj_cov_lpdf, propto>(
          [](const auto&... nico_a) { return lkj_cov_lpdf<propto>(nico_a...); }, y, mu, sigma, eta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(sigma), decltype(eta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return lkj_cov_lpdf<propto>(nico_a...); }(y, mu, sigma, eta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
  @deprecated
  */
template <typename T_y, typename T_loc, typename T_scale, typename T_shape>
inline return_type_t<T_y, T_loc, T_scale, T_shape> lkj_cov_lpdf(
    const T_y& y, const T_loc& mu, const T_scale& sigma, const T_shape& eta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 103: above min(50, chunk_size) straight to the overload that holds the chunked route, with its own types)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(y.size()))) {
    return lkj_cov_lpdf<false>(y, mu, sigma, eta);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale, T_shape> {
#endif

  return lkj_cov_lpdf<false>(y, mu, sigma, eta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(sigma), decltype(eta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lkj_cov_lpdf>(y, mu, sigma, eta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lkj_cov_lpdf, false>(
          [](const auto&... nico_a) { return lkj_cov_lpdf(nico_a...); }, y, mu, sigma, eta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(sigma), decltype(eta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return lkj_cov_lpdf(nico_a...); }(y, mu, sigma, eta));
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
