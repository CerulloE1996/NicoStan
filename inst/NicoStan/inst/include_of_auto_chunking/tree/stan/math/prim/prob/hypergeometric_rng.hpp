#ifndef STAN_MATH_PRIM_PROB_HYPERGEOMETRIC_RNG_HPP
#define STAN_MATH_PRIM_PROB_HYPERGEOMETRIC_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <boost/math/distributions/hypergeometric.hpp>

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/prob/uniform_rng.hpp>

namespace stan {
namespace math {

template <class RNG>
inline int hypergeometric_rng(int N, int a, int b, RNG& rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> int {
#endif

  using boost::variate_generator;
  using boost::math::hypergeometric_distribution;
  static constexpr const char* function = "hypergeometric_rng";
  check_bounded(function, "Draws parameter", value_of(N), 0, a + b);
  check_positive(function, "Draws parameter", N);
  check_positive(function, "Successes in population parameter", a);
  check_positive(function, "Failures in population parameter", b);

  hypergeometric_distribution<> dist(b, N, a + b);

  double u = uniform_rng(0.0, 1.0, rng);
  int min = 0;
  int max = a - 1;
  while (min < max) {
    int mid = (min + max) / 2;
    if (cdf(dist, mid + 1) > u) {
      max = mid;
    } else {
      min = mid + 1;
    }
  }
  return min + 1;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(N), decltype(a), decltype(b), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_hypergeometric_rng>(N, a, b, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_hypergeometric_rng, false>(
          [](const auto&... nico_a) { return hypergeometric_rng(nico_a...); }, N, a, b, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(N), decltype(a), decltype(b), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return hypergeometric_rng(nico_a...); }(N, a, b, rng));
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
