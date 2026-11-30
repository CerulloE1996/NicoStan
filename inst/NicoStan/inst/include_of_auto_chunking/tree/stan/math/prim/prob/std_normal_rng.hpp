#ifndef STAN_MATH_PRIM_PROB_STD_NORMAL_RNG_HPP
#define STAN_MATH_PRIM_PROB_STD_NORMAL_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/random/variate_generator.hpp>

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Return a standard Normal random variate using the specified
 * random number generator.
 *
 * @tparam RNG type of random number generator
 * @param rng random number generator
 * @return A standard normal random variate
 */
template <class RNG>
inline double std_normal_rng(RNG& rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> double {
#endif

  using boost::normal_distribution;
  using boost::variate_generator;

  variate_generator<RNG&, normal_distribution<>> norm_rng(
      rng, normal_distribution<>(0, 1));

  return norm_rng();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_std_normal_rng>(rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_std_normal_rng, false>(
          [](const auto&... nico_a) { return std_normal_rng(nico_a...); }, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return std_normal_rng(nico_a...); }(rng));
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
