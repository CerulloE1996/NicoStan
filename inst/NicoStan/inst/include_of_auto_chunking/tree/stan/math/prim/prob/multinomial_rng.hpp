#ifndef STAN_MATH_PRIM_PROB_MULTINOMIAL_RNG_HPP
#define STAN_MATH_PRIM_PROB_MULTINOMIAL_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/prob/binomial_rng.hpp>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/multinomial_rng.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup multivar_dists
 * Return a draw from a Multinomial distribution given a
 * probability simplex, a total count, and a pseudo-random
 * number generator.
 *
 * @tparam RNG Type of pseudo-random number generator.
 * @param theta Vector of normalized probabilities.
 * @param N Total count.
 * @param rng Pseudo-random number generator.
 * @return Multinomial random variate.
 * @throw std::domain_error if theta is not a simplex.
 * @throw std::domain_error is N is less than 0.
 */
template <class T_theta, class RNG,
          require_eigen_col_vector_t<T_theta>* = nullptr>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (the K counts given as a view of them in the storage made once: functions/multinomial_rng.hpp)
inline ::nico::chunked_functions::result_of_an_rng_t<std::vector<int>> multinomial_rng(const T_theta& theta, int N,
                                                                                        RNG& rng) {
#else
inline std::vector<int> multinomial_rng(const T_theta& theta, int N, RNG& rng) {
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_functions::is_an_array_of_draws<std::vector<int>>::value) {
    return ::nico::chunked_functions::multinomial_rng_into_storage_made_once(theta, N, rng);
  } else {
  auto nico_body_of_the_call = [&]() -> std::vector<int> {
#endif

  static constexpr const char* function = "multinomial_rng";
  const auto& theta_ref = to_ref(theta);
  check_simplex(function, "Probabilities parameter", theta_ref);
  check_nonnegative(function, "number of trials variables", N);

  std::vector<int> result(theta.size(), 0);
  double mass_left = 1.0;
  int n_left = N;
  for (int k = 0; n_left > 0 && k < theta.size(); ++k) {
    double p = theta_ref.coeff(k) / mass_left;
    if (p > 1.0) {
      p = 1.0;
    }
    result[k] = binomial_rng(n_left, p, rng);
    n_left -= result[k];
    mass_left -= theta_ref(k);
  }
  return result;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(theta), decltype(N), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multinomial_rng>(theta, N, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multinomial_rng, false>(
          [](const auto&... nico_a) { return multinomial_rng(nico_a...); }, theta, N, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(theta), decltype(N), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multinomial_rng(nico_a...); }(theta, N, rng));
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
