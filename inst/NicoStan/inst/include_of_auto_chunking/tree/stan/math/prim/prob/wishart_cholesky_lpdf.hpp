#ifndef STAN_MATH_PRIM_PROB_WISHART_CHOLESKY_LPDF_HPP
#define STAN_MATH_PRIM_PROB_WISHART_CHOLESKY_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/wishart_cholesky_lpdf_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/dot_self.hpp>
#include <stan/math/prim/fun/dot_product.hpp>
#include <stan/math/prim/fun/lmgamma.hpp>
#include <stan/math/prim/fun/mdivide_left_tri.hpp>
#include <stan/math/prim/fun/constants.hpp>

namespace stan {
namespace math {
/** \ingroup multivar_dists
 * Return the natural logarithm of the unnormalized
 * Wishart density of the specified lower-triangular
 * Cholesky factor variate, positive degrees of freedom,
 * and lower-triangular Cholesky factor of the scale matrix.
 *
 * The scale matrix, `L_S`, must be a lower Cholesky factor
 * dimension, k, is implicit
 * nu must be greater than k-1
 *
 * The change of variables from the input positive-definite matrix to
 * the Cholesky factor is given in Theorem 2.1.9 in
 * Muirhead, R. J. (2005).
 * Aspects of Multivariate Statistical Theory. Wiley-Interscience.

 * @tparam T_y Cholesky factor matrix
 * @tparam T_dof scalar degrees of freedom
 * @tparam T_scale Cholesky factor matrix
 * @param L_Y lower triangular Cholesky factor of the inverse covariance matrix
 * @param nu scalar degrees of freedom
 * @param L_S lower triangular Cholesky factor of the scale matrix
 * @return natural logarithm of the Wishart density at L_Y given nu and L_S
 * @throw std::domain_error if nu is not greater than k-1
 * @throw std::domain_error if L_S is not a valid Cholesky factor
 */
template <bool propto, typename T_y, typename T_dof, typename T_scale,
          require_stan_scalar_t<T_dof>* = nullptr,
          require_all_matrix_t<T_y, T_scale>* = nullptr>
return_type_t<T_y, T_dof, T_scale> wishart_cholesky_lpdf(const T_y& L_Y,
                                                         const T_dof& nu,
                                                         const T_scale& L_S) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/wishart_cholesky_lpdf.hpp: k k elements more than min(50, chunk_size);
  ////  each factor a plain matrix of vars or of numbers, nu a var or a number)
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
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(L_Y.size()))) {
      return ::nico::chunked_functions::wishart_cholesky_lpdf_by_chunks<propto>(L_Y, nu, L_S);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_dof, T_scale> {
  //// (cut SB6: no chunked route took the call, so Stan's own whole body never runs above min(50, chunk_size) elements.
  ////  The stop stands under stock's union include_summand (T_dof's block is inside it), and also when ref_type_t
  ////  evaluates L_Y or L_S, because stock's T_L_Y_ref / T_L_S_ref copies come before both include_summand blocks)
  if constexpr (include_summand<propto, T_dof, T_scale, T_y>::value
                || !std::is_same<std::decay_t<ref_type_t<T_y>>, std::decay_t<T_y>>::value
                || !std::is_same<std::decay_t<ref_type_t<T_scale>>, std::decay_t<T_scale>>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("wishart_cholesky_lpdf", static_cast<long>(L_Y.size()));
  }
#endif

  using Eigen::Lower;
  using T_L_Y_ref = ref_type_t<T_y>;
  using T_nu_ref = ref_type_t<T_dof>;
  using T_L_S_ref = ref_type_t<T_scale>;
  using T_return = return_type_t<T_y, T_dof, T_scale>;
  static constexpr const char* function = "wishart_cholesky_lpdf";
  Eigen::Index k = L_Y.rows();

  check_greater(function, "Degrees of freedom parameter", nu, k - 1);

  check_square(function, "Cholesky random variable", L_Y);
  check_square(function, "Cholesky scale parameter", L_S);
  check_size_match(function, "side length of random variable", L_Y.rows(),
                   "side length of scale parameter", L_S.rows());

  T_L_Y_ref L_Y_ref = L_Y;
  check_cholesky_factor(function, "Cholesky random variable", L_Y_ref);

  T_L_S_ref L_S_ref = L_S;
  check_cholesky_factor(function, "Cholesky scale matrix", L_S_ref);

  T_nu_ref nu_ref = nu;
  T_return lp(0.0);

  if (include_summand<propto, T_dof>::value) {
    lp += k * LOG_TWO * (1 - 0.5 * nu_ref);
    lp += -lmgamma(k, 0.5 * nu_ref);
  }
  if (include_summand<propto, T_dof, T_scale, T_y>::value) {
    auto L_SinvL_Y = mdivide_left_tri<Eigen::Lower>(L_S_ref, L_Y_ref);
    T_return dot_LSinvLY(0.0);
    Eigen::Matrix<T_return, 1, -1> linspaced_rv(k);
    T_return nu_minus_1 = nu_ref - 1;

    for (int i = 0; i < k; i++) {
      dot_LSinvLY += dot_self(L_SinvL_Y.row(i).head(i + 1));
      linspaced_rv(i) = nu_minus_1 - i;
    }
    lp += -0.5 * dot_LSinvLY
          + dot_product(linspaced_rv, log(L_Y_ref.diagonal()))
          - nu_ref * sum(log(L_S_ref.diagonal()));
  }
  return lp;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(L_Y), decltype(nu), decltype(L_S)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_wishart_cholesky_lpdf>(L_Y, nu, L_S)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_wishart_cholesky_lpdf, propto>(
          [](const auto&... nico_a) { return wishart_cholesky_lpdf<propto>(nico_a...); }, L_Y, nu, L_S);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(L_Y), decltype(nu), decltype(L_S)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return wishart_cholesky_lpdf<propto>(nico_a...); }(L_Y, nu, L_S));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_dof, typename T_scale>
inline return_type_t<T_y, T_dof, T_scale> wishart_cholesky_lpdf(
    const T_y& LW, const T_dof& nu, const T_scale& L_S) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 022, 25 Nov: above min(50, chunk_size) the call goes straight to the overload that holds the chunked
  ////  route, with its own types; through the every_call path below it reached that overload with other types and
  ////  stopped, run_check_of_agent_022.run.log 21:48)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(LW.size()))) {
    return wishart_cholesky_lpdf<false>(LW, nu, L_S);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_dof, T_scale> {
#endif

  return wishart_cholesky_lpdf<false>(LW, nu, L_S);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(LW), decltype(nu), decltype(L_S)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_wishart_cholesky_lpdf>(LW, nu, L_S)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_wishart_cholesky_lpdf, false>(
          [](const auto&... nico_a) { return wishart_cholesky_lpdf(nico_a...); }, LW, nu, L_S);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(LW), decltype(nu), decltype(L_S)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return wishart_cholesky_lpdf(nico_a...); }(LW, nu, L_S));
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
