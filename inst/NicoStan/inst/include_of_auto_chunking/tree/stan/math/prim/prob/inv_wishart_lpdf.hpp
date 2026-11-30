#ifndef STAN_MATH_PRIM_PROB_INV_WISHART_LPDF_HPP
#define STAN_MATH_PRIM_PROB_INV_WISHART_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_wishart_lpdf_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/log_determinant_ldlt.hpp>
#include <stan/math/prim/fun/mdivide_left_ldlt.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/lmgamma.hpp>
#include <stan/math/prim/fun/trace.hpp>

namespace stan {
namespace math {

/** \ingroup multivar_dists
 * The log of the Inverse-Wishart density for the given W, degrees
 * of freedom, and scale matrix.
 *
 * The scale matrix, S, must be k x k, symmetric, and semi-positive
 * definite.
 *
 * \f{eqnarray*}{
 W &\sim& \mbox{\sf{Inv-Wishart}}_{\nu} (S) \\
 \log (p (W \, |\, \nu, S) ) &=& \log \left( \left(2^{\nu k/2} \pi^{k (k-1) /4}
 \prod_{i=1}^k{\Gamma (\frac{\nu + 1 - i}{2})} \right)^{-1} \times \left| S
 \right|^{\nu/2} \left| W \right|^{-(\nu + k + 1) / 2}
 \times \exp (-\frac{1}{2} \mbox{tr} (S W^{-1})) \right) \\
 &=& -\frac{\nu k}{2}\log(2) - \frac{k (k-1)}{4} \log(\pi) - \sum_{i=1}^{k}{\log
 (\Gamma (\frac{\nu+1-i}{2}))}
 +\frac{\nu}{2} \log(\det(S)) - \frac{\nu+k+1}{2}\log (\det(W)) - \frac{1}{2}
 \mbox{tr}(S W^{-1}) \f}
 *
 * @tparam T_y type of scalar
 * @tparam T_dof type of degrees of freedom
 * @tparam T_scale type of scale
 * @param W A scalar matrix
 * @param nu Degrees of freedom
 * @param S The scale matrix
 * @return The log of the Inverse-Wishart density at W given nu and S.
 * @throw std::domain_error if nu is not greater than k-1
 * @throw std::domain_error if S is not square, not symmetric, or not
 * semi-positive definite.
 */
template <bool propto, typename T_y, typename T_dof, typename T_scale>
return_type_t<T_y, T_dof, T_scale> inv_wishart_lpdf(const T_y& W,
                                                    const T_dof& nu,
                                                    const T_scale& S) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/inv_wishart_lpdf.hpp, agent 103: k k elements more than
  ////  min(50, chunk_size); W and S plain matrices of vars or of numbers, nu a var or a number)
  if constexpr ((std::is_same<std::decay_t<T_y>, Eigen::Matrix<stan::math::var, -1, -1>>::value
                 || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, -1>>::value
                 || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                 || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value)
                && (std::is_same<std::decay_t<T_scale>, Eigen::Matrix<stan::math::var, -1, -1>>::value
                    || std::is_same<std::decay_t<T_scale>, Eigen::Matrix<double, -1, -1>>::value
                    || std::is_same<std::decay_t<T_scale>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                    || std::is_same<std::decay_t<T_scale>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value)
                && (std::is_same<std::decay_t<T_dof>, stan::math::var>::value
                    || std::is_arithmetic<std::decay_t<T_dof>>::value)
                && !is_constant_all<T_y, T_dof, T_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(W.size()))
        && ::nico::chunked_functions::a_matrix_is_a_plain_buffer(W)
        && ::nico::chunked_functions::a_matrix_is_a_plain_buffer(S)) {
      return ::nico::chunked_functions::inv_wishart_lpdf_by_chunks<propto>(W, nu, S);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_dof, T_scale> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("inv_wishart_lpdf", static_cast<long>(W.size()));
#endif

  using Eigen::Matrix;
  using T_W_ref = ref_type_t<T_y>;
  using T_nu_ref = ref_type_t<T_dof>;
  using T_S_ref = ref_type_t<T_scale>;
  static constexpr const char* function = "inv_wishart_lpdf";
  check_size_match(function, "Rows of random variable", W.rows(),
                   "columns of scale parameter", S.rows());
  check_square(function, "random variable", W);
  check_square(function, "scale parameter", S);
  Eigen::Index k = S.rows();
  T_nu_ref nu_ref = nu;
  T_S_ref S_ref = S;
  T_W_ref W_ref = W;
  check_greater(function, "Degrees of freedom parameter", nu_ref, k - 1);
  check_symmetric(function, "random variable", W_ref);
  check_symmetric(function, "scale parameter", S_ref);

  auto ldlt_W = make_ldlt_factor(W_ref);
  check_ldlt_factor(function, "LDLT_Factor of random variable", ldlt_W);
  auto ldlt_S = make_ldlt_factor(S_ref);
  check_ldlt_factor(function, "LDLT_Factor of scale parameter", ldlt_S);

  return_type_t<T_y, T_dof, T_scale> lp(0.0);

  if (include_summand<propto, T_dof>::value) {
    lp -= lmgamma(k, 0.5 * nu_ref);
  }
  if (include_summand<propto, T_dof, T_scale>::value) {
    lp += 0.5 * nu_ref * log_determinant_ldlt(ldlt_S);
  }
  if (include_summand<propto, T_y, T_dof, T_scale>::value) {
    lp -= 0.5 * (nu_ref + k + 1.0) * log_determinant_ldlt(ldlt_W);
  }
  if (include_summand<propto, T_y, T_scale>::value) {
    lp -= 0.5 * trace(mdivide_left_ldlt(ldlt_W, S_ref));
  }
  if (include_summand<propto, T_dof, T_scale>::value) {
    lp -= nu_ref * k * HALF_LOG_TWO;
  }
  return lp;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(W), decltype(nu), decltype(S)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_wishart_lpdf>(W, nu, S)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_wishart_lpdf, propto>(
          [](const auto&... nico_a) { return inv_wishart_lpdf<propto>(nico_a...); }, W, nu, S);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(W), decltype(nu), decltype(S)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return inv_wishart_lpdf<propto>(nico_a...); }(W, nu, S));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_dof, typename T_scale>
inline return_type_t<T_y, T_dof, T_scale> inv_wishart_lpdf(const T_y& W,
                                                           const T_dof& nu,
                                                           const T_scale& S) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 103: above min(50, chunk_size) straight to the overload that holds the chunked route, with its own types)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(W.size()))) {
    return inv_wishart_lpdf<false>(W, nu, S);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_dof, T_scale> {
#endif

  return inv_wishart_lpdf<false>(W, nu, S);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(W), decltype(nu), decltype(S)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_wishart_lpdf>(W, nu, S)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_wishart_lpdf, false>(
          [](const auto&... nico_a) { return inv_wishart_lpdf(nico_a...); }, W, nu, S);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(W), decltype(nu), decltype(S)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return inv_wishart_lpdf(nico_a...); }(W, nu, S));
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
