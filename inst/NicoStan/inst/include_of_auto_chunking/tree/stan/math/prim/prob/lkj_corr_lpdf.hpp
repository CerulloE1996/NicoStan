#ifndef STAN_MATH_PRIM_PROB_LKJ_CORR_LPDF_HPP
#define STAN_MATH_PRIM_PROB_LKJ_CORR_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/lkj_corr_lpdf_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/fun/to_ref.hpp>

namespace stan {
namespace math {

template <typename T_shape>
return_type_t<double, T_shape> do_lkj_constant(const T_shape& eta,
                                               const unsigned int& K) {
  // Lewandowski, Kurowicka, and Joe (2009) theorem 5
  return_type_t<double, T_shape> constant;
  const int Km1 = K - 1;
  using stan::math::lgamma;
  if (eta == 1.0) {
    // C++ integer division is appropriate in this block
    Eigen::Matrix<double, -1, 1> denominator(Km1 / 2);
    for (int k = 1; k <= denominator.rows(); k++) {
      denominator(k - 1) = lgamma(2.0 * k);
    }
    constant = -denominator.sum();
    if ((K % 2) == 1) {
      constant -= 0.25 * (K * K - 1) * LOG_PI - 0.25 * (Km1 * Km1) * LOG_TWO
                  - Km1 * lgamma(0.5 * (K + 1));
    } else {
      constant -= 0.25 * K * (K - 2) * LOG_PI
                  + 0.25 * (3 * K * K - 4 * K) * LOG_TWO + K * lgamma(0.5 * K)
                  - Km1 * lgamma(static_cast<double>(K));
    }
  } else {
    constant = Km1 * lgamma(eta + 0.5 * Km1);
    for (int k = 1; k <= Km1; k++) {
      constant -= 0.5 * k * LOG_PI + lgamma(eta + 0.5 * (Km1 - k));
    }
  }
  return constant;
}

// LKJ_Corr(y|eta) [ y correlation matrix (not covariance matrix)
//                  eta > 0; eta == 1 <-> uniform]
template <bool propto, typename T_y, typename T_shape>
return_type_t<T_y, T_shape> lkj_corr_lpdf(const T_y& y, const T_shape& eta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/lkj_corr_lpdf.hpp, agent 103: K K elements more than
  ////  min(50, chunk_size); y a plain matrix of vars or of numbers, eta a var or a number)
  if constexpr ((std::is_same<std::decay_t<T_y>, Eigen::Matrix<stan::math::var, -1, -1>>::value
                 || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, -1>>::value
                 || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                 || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value)
                && (std::is_same<std::decay_t<T_shape>, stan::math::var>::value
                    || std::is_arithmetic<std::decay_t<T_shape>>::value)
                && !is_constant_all<T_y, T_shape>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(y.size()))
        && ::nico::chunked_functions::a_matrix_is_a_plain_buffer(y)) {
      return ::nico::chunked_functions::lkj_corr_lpdf_by_chunks<propto>(y, eta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_shape> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lkj_corr_lpdf", static_cast<long>(y.size()));
#endif

  static constexpr const char* function = "lkj_corr_lpdf";

  return_type_t<T_y, T_shape> lp(0.0);
  const auto& y_ref = to_ref(y);
  check_positive(function, "Shape parameter", eta);
  check_corr_matrix(function, "Correlation matrix", y_ref);

  const unsigned int K = y.rows();
  if (K == 0) {
    return 0.0;
  }

  if (include_summand<propto, T_shape>::value) {
    lp += do_lkj_constant(eta, K);
  }

  if (eta == 1.0 && is_constant_all<scalar_type<T_shape>>::value) {
    return lp;
  }

  if (!include_summand<propto, T_y, T_shape>::value) {
    return lp;
  }

  value_type_t<T_y> sum_values = sum(log(y_ref.ldlt().vectorD()));
  lp += (eta - 1.0) * sum_values;
  return lp;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(eta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lkj_corr_lpdf>(y, eta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lkj_corr_lpdf, propto>(
          [](const auto&... nico_a) { return lkj_corr_lpdf<propto>(nico_a...); }, y, eta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(eta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return lkj_corr_lpdf<propto>(nico_a...); }(y, eta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_shape>
inline return_type_t<T_y, T_shape> lkj_corr_lpdf(const T_y& y,
                                                 const T_shape& eta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 103: above min(50, chunk_size) straight to the overload that holds the chunked route, with its own types,
  ////  as agent 022's wishart_cholesky_lpdf wiring does)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(y.size()))) {
    return lkj_corr_lpdf<false>(y, eta);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_shape> {
#endif

  return lkj_corr_lpdf<false>(y, eta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(eta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lkj_corr_lpdf>(y, eta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lkj_corr_lpdf, false>(
          [](const auto&... nico_a) { return lkj_corr_lpdf(nico_a...); }, y, eta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(eta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return lkj_corr_lpdf(nico_a...); }(y, eta));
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
