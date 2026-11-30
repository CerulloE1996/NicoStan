#ifndef STAN_MATH_PRIM_PROB_WISHART_LPDF_HPP
#define STAN_MATH_PRIM_PROB_WISHART_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/LDLT_factor.hpp>
#include <stan/math/prim/fun/lmgamma.hpp>
#include <stan/math/prim/fun/trace.hpp>
#include <stan/math/prim/fun/log_determinant_ldlt.hpp>
#include <stan/math/prim/fun/mdivide_left_ldlt.hpp>
#include <stan/math/prim/fun/constants.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/wishart_lpdf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup multivar_dists
 * The log of the Wishart density for the given W, degrees of freedom,
 * and scale matrix.
 *
 * The scale matrix, S, must be k x k, symmetric, and semi-positive definite.
 * Dimension, k, is implicit.
 * nu must be greater than k-1
 *
 * \f{eqnarray*}{
 W &\sim& \mbox{\sf{Wishart}}_{\nu} (S) \\
 \log (p (W \, |\, \nu, S) ) &=& \log \left( \left(2^{\nu k/2} \pi^{k (k-1) /4}
 \prod_{i=1}^k{\Gamma (\frac{\nu + 1 - i}{2})} \right)^{-1} \times \left| S
 \right|^{-\nu/2} \left| W \right|^{(\nu - k - 1) / 2}
 \times \exp (-\frac{1}{2} \mbox{tr} (S^{-1} W)) \right) \\
 &=& -\frac{\nu k}{2}\log(2) - \frac{k (k-1)}{4} \log(\pi) - \sum_{i=1}^{k}{\log
 (\Gamma (\frac{\nu+1-i}{2}))}
 -\frac{\nu}{2} \log(\det(S)) + \frac{\nu-k-1}{2}\log (\det(W)) - \frac{1}{2}
 \mbox{tr} (S^{-1}W) \f}
 *
 * @tparam T_y type of matrix
 * @tparam T_dof type of degrees of freedom
 * @tparam T_scale type of scale
 * @param W A scalar matrix
 * @param nu Degrees of freedom
 * @param S The scale matrix
 * @return The log of the Wishart density at W given nu and S.
 * @throw std::domain_error if nu is not greater than k-1
 * @throw std::domain_error if S is not square, not symmetric, or not
 * semi-positive definite.
 */
template <bool propto, typename T_y, typename T_dof, typename T_scale,
          require_stan_scalar_t<T_dof>* = nullptr,
          require_all_matrix_t<T_y, T_scale>* = nullptr>
return_type_t<T_y, T_dof, T_scale> wishart_lpdf(const T_y& W, const T_dof& nu,
                                                const T_scale& S) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/wishart_lpdf.hpp: W and S plain K x K matrices of numbers or of
  ////  vars, nu a number or a var, K x K elements more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::is_a_plain_square_operand_of_wishart<T_y>::value
                && ::nico::chunked_functions::is_a_plain_square_operand_of_wishart<T_scale>::value
                && (std::is_arithmetic<std::decay_t<T_dof>>::value || is_var<std::decay_t<T_dof>>::value)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(W.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(W)
        && ::nico::chunked_functions::rows_are_read_by_chunks(S)) {
      return ::nico::chunked_functions::wishart_lpdf_by_chunks<propto>(W, nu, S);
    }
  }
  //// (cut SB6 (2): the stop inside the body; the every_call path here is the held route, which hands on every call
  ////  with an operand of min(49, chunk_size) elements or more, so the stop before the lambda is not needed for it)
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_dof, T_scale> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  //// (no SB5 guard: stock makes ldlt_W and ldlt_S whole before any include_summand test, so even an all-data propto
  ////  call makes them, and the stop stands for every call)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("wishart_lpdf", static_cast<long>(W.size()));
#endif

  using Eigen::Lower;
  using Eigen::Matrix;
  using T_W_ref = ref_type_t<T_y>;
  using T_nu_ref = ref_type_t<T_dof>;
  using T_S_ref = ref_type_t<T_scale>;
  static constexpr const char* function = "wishart_lpdf";
  Eigen::Index k = W.rows();
  check_size_match(function, "Rows of random variable", W.rows(),
                   "columns of scale parameter", S.rows());

  T_W_ref W_ref = W;
  T_nu_ref nu_ref = nu;
  T_S_ref S_ref = S;

  check_greater(function, "Degrees of freedom parameter", nu_ref, k - 1);
  check_square(function, "random variable", W_ref);
  check_square(function, "scale parameter", S_ref);
  check_symmetric(function, "random variable", W_ref);
  check_symmetric(function, "scale parameter", S_ref);

  auto ldlt_W = make_ldlt_factor(W_ref);
  check_ldlt_factor(function, "LDLT_Factor of random variable", ldlt_W);
  auto ldlt_S = make_ldlt_factor(S_ref);
  check_ldlt_factor(function, "LDLT_Factor of scale parameter", ldlt_S);

  return_type_t<T_y, T_dof, T_scale> lp(0.0);

  if (include_summand<propto, T_dof>::value) {
    lp -= nu_ref * k * HALF_LOG_TWO;
  }

  if (include_summand<propto, T_dof>::value) {
    lp -= lmgamma(k, 0.5 * nu_ref);
  }

  if (include_summand<propto, T_dof, T_scale>::value) {
    lp -= 0.5 * nu_ref * log_determinant_ldlt(ldlt_S);
  }

  if (include_summand<propto, T_scale, T_y>::value) {
    lp -= 0.5 * trace(mdivide_left_ldlt(ldlt_S, W_ref));
  }

  if (include_summand<propto, T_y, T_dof>::value && nu_ref != (k + 1)) {
    lp += 0.5 * (nu_ref - k - 1.0) * log_determinant_ldlt(ldlt_W);
  }
  return lp;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(W), decltype(nu), decltype(S)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_wishart_lpdf>(W, nu, S)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_wishart_lpdf, propto>(
          [](const auto&... nico_a) { return wishart_lpdf<propto>(nico_a...); }, W, nu, S);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(W), decltype(nu), decltype(S)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return wishart_lpdf<propto>(nico_a...); }(W, nu, S));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_dof, typename T_scale>
inline return_type_t<T_y, T_dof, T_scale> wishart_lpdf(const T_y& W,
                                                       const T_dof& nu,
                                                       const T_scale& S) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the same route as wishart_lpdf<propto>'s above, with propto = false, before the every_call wiring below,
  ////  which stops a call of more than min(50, chunk_size) elements before it reaches wishart_lpdf<false>)
  if constexpr (::nico::chunked_functions::is_a_plain_square_operand_of_wishart<T_y>::value
                && ::nico::chunked_functions::is_a_plain_square_operand_of_wishart<T_scale>::value
                && (std::is_arithmetic<std::decay_t<T_dof>>::value || is_var<std::decay_t<T_dof>>::value)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(W.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(W)
        && ::nico::chunked_functions::rows_are_read_by_chunks(S)) {
      return ::nico::chunked_functions::wishart_lpdf_by_chunks<false>(W, nu, S);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_dof, T_scale> {
#endif

  return wishart_lpdf<false>(W, nu, S);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(W), decltype(nu), decltype(S)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_wishart_lpdf>(W, nu, S)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_wishart_lpdf, false>(
          [](const auto&... nico_a) { return wishart_lpdf(nico_a...); }, W, nu, S);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(W), decltype(nu), decltype(S)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return wishart_lpdf(nico_a...); }(W, nu, S));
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
