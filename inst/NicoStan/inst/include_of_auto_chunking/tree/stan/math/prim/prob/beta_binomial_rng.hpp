#ifndef STAN_MATH_PRIM_PROB_BETA_BINOMIAL_RNG_HPP
#define STAN_MATH_PRIM_PROB_BETA_BINOMIAL_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/prob/binomial_rng.hpp>
#include <stan/math/prim/prob/beta_rng.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/beta_binomial_rng.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Return a beta-binomial random variate with the specified population size,
 * success, and failure parameters using the given random number generator.
 *
 * N, alpha, and beta can each be a scalar or a one-dimensional container. Any
 * non-scalar inputs must be the same size.
 *
 * @tparam T_N Type of population size parameter
 * @tparam T_shape1 Type of success parameter
 * @tparam T_shape2 Type of failure parameter
 * @tparam RNG type of random number generator
 * @param N (Sequence of) population size parameter(s)
 * @param alpha (Sequence of) positive success parameter(s)
 * @param beta (Sequence of) positive failure parameter(s)
 * @param rng random number generator
 * @return (Sequence of) beta-binomial random variate(s)
 * @throw std::domain_error if N is negative, or alpha or beta are nonpositive
 * @throw std::invalid_argument if non-scalar arguments are of different
 * sizes
 */
template <typename T_N, typename T_shape1, typename T_shape2, class RNG>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (an array of draws given as a view of them in the storage made once: functions/beta_binomial_rng.hpp; a number as Stan)
inline ::nico::chunked_functions::result_of_an_rng_t<typename VectorBuilder<true, int, T_N, T_shape1, T_shape2>::type>
#else
inline typename VectorBuilder<true, int, T_N, T_shape1, T_shape2>::type
#endif
beta_binomial_rng(const T_N &N, const T_shape1 &alpha, const T_shape2 &beta,
                  RNG &rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_functions::is_an_array_of_draws<
                    typename VectorBuilder<true, int, T_N, T_shape1, T_shape2>::type>::value) {
    return ::nico::chunked_functions::beta_binomial_rng_into_storage_made_once(N, alpha, beta, rng);
  } else {
  auto nico_body_of_the_call = [&]() -> typename VectorBuilder<true, int, T_N, T_shape1, T_shape2>::type {
#endif

  using T_N_ref = ref_type_t<T_N>;
  using T_alpha_ref = ref_type_t<T_shape1>;
  using T_beta_ref = ref_type_t<T_shape2>;
  static constexpr const char *function = "beta_binomial_rng";
  check_consistent_sizes(function, "First prior sample size parameter", alpha,
                         "Second prior sample size parameter", beta);

  T_N_ref N_ref = N;
  T_alpha_ref alpha_ref = alpha;
  T_beta_ref beta_ref = beta;
  check_nonnegative(function, "Population size parameter", N_ref);
  check_positive_finite(function, "First prior sample size parameter",
                        alpha_ref);
  check_positive_finite(function, "Second prior sample size parameter",
                        beta_ref);

  auto p = beta_rng(alpha_ref, beta_ref, rng);
  return binomial_rng(N_ref, p, rng);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(N), decltype(alpha), decltype(beta), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_binomial_rng>(N, alpha, beta, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_binomial_rng, false>(
          [](const auto&... nico_a) { return beta_binomial_rng(nico_a...); }, N, alpha, beta, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(N), decltype(alpha), decltype(beta), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return beta_binomial_rng(nico_a...); }(N, alpha, beta, rng));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
  }
#endif
}

}  // namespace math
}  // namespace stan
#endif
