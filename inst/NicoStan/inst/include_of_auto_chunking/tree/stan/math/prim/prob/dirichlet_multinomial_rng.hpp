#ifndef STAN_MATH_PRIM_PROB_DIRICHLET_MULTINOMIAL_RNG_HPP
#define STAN_MATH_PRIM_PROB_DIRICHLET_MULTINOMIAL_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/prob/dirichlet_rng.hpp>
#include <stan/math/prim/prob/multinomial_rng.hpp>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/dirichlet_multinomial_rng.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup multivar_dists
 * Return a draw from a Dirichlet-Multinomial distribution with specified
 * parameters \f$\alpha\f$ and \f$N\f$ and pseudo-random number generator rng.
 *
 * The Dirichlet-Multinomial distribution is a continuous mixture of
 * Multinomial distirbutions, where the mixing distribution is the Dirichlet
 * distribution. This fact is used for generating DirMult random draws.
 * First, we sample a probability vector
 * \f$\theta \sim \mbox{Dirichlet}(\alpha)\f$.
 * Then, we sample a \f$n \sim \mbox{Multinomial}(\theta, N)\f$,
 * and return \f$n\f$.
 *
 * @tparam RNG type of pseudo-random number generator
 * @param alpha Prior sample sizes (or intensity vector).
 * @param N Number of trials.
 * @param rng Pseudo-random number generator.
 * @return A non-negative integer vector n with sum(n) = N.
 * @throw std::domain_error if any element of alpha is less than
 * or equal to 0, or infinite.
 * @throw std::domain_error is N is less than 0.
 */

template <class RNG>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (the K counts given as a view of them in the storage made once: functions/dirichlet_multinomial_rng.hpp)
inline ::nico::chunked_functions::result_of_an_rng_t<std::vector<int>> dirichlet_multinomial_rng(
#else
inline std::vector<int> dirichlet_multinomial_rng(
#endif
    const Eigen::Matrix<double, -1, 1>& alpha, int N, RNG& rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_functions::is_an_array_of_draws<std::vector<int>>::value) {
    return ::nico::chunked_functions::dirichlet_multinomial_rng_into_storage_made_once(alpha, N, rng);
  } else {
  auto nico_body_of_the_call = [&]() -> std::vector<int> {
#endif

  static const char* function = "dirichlet_multinomial_rng";
  const auto& alpha_ref = to_ref(alpha);
  check_positive_finite(function, "prior size variable", alpha_ref);
  check_nonnegative(function, "number of trials variables", N);

  // special case N = 0
  if (N == 0) {
    return std::vector<int>(alpha.size(), 0);
  }

  // sample a simplex theta from the Dirichlet distribution
  auto theta = dirichlet_rng(alpha_ref, rng);

  // using the simplex theta, sample from the multinomial distribution
  return multinomial_rng(theta, N, rng);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(alpha), decltype(N), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dirichlet_multinomial_rng>(alpha, N, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dirichlet_multinomial_rng, false>(
          [](const auto&... nico_a) { return dirichlet_multinomial_rng(nico_a...); }, alpha, N, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(alpha), decltype(N), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return dirichlet_multinomial_rng(nico_a...); }(alpha, N, rng));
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
