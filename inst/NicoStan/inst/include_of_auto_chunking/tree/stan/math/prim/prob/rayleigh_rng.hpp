#ifndef STAN_MATH_PRIM_PROB_RAYLEIGH_RNG_HPP
#define STAN_MATH_PRIM_PROB_RAYLEIGH_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/rayleigh_rng.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Return a Rayleigh random variate with scale parameter sigma
 * using the specified random number generator.
 *
 * sigma can be a scalar or a one-dimensional container.
 *
 * @tparam T_scale Type of scale parameter
 * @tparam RNG class of random number generator
 * @param sigma (Sequence of) positive scale parameter(s)
 * @param rng random number generator
 * @return (Sequence of) Rayleigh random variate(s)
 * @throw std::domain_error if sigma is nonpositive
 */
template <typename T_scale, class RNG>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (an array of draws given as a view of them in the storage made once: functions/rayleigh_rng.hpp; a number as Stan)
inline ::nico::chunked_functions::result_of_an_rng_t<typename VectorBuilder<true, double, T_scale>::type>
rayleigh_rng(
#else
inline typename VectorBuilder<true, double, T_scale>::type rayleigh_rng(
#endif
    const T_scale& sigma, RNG& rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_functions::is_an_array_of_draws<
                    typename VectorBuilder<true, double, T_scale>::type>::value) {
    return ::nico::chunked_functions::rayleigh_rng_into_storage_made_once(sigma, rng);
  } else {
  auto nico_body_of_the_call = [&]() -> typename VectorBuilder<true, double, T_scale>::type {
#endif

  using boost::variate_generator;
  using boost::random::uniform_real_distribution;
  static constexpr const char* function = "rayleigh_rng";
  const auto& sigma_ref = to_ref(sigma);
  check_positive_finite(function, "Scale parameter", sigma_ref);

  scalar_seq_view<T_scale> sigma_vec(sigma_ref);
  size_t N = stan::math::size(sigma);
  VectorBuilder<true, double, T_scale> output(N);

  variate_generator<RNG&, uniform_real_distribution<> > uniform_rng(
      rng, uniform_real_distribution<>(0.0, 1.0));
  for (size_t n = 0; n < N; ++n) {
    output[n] = sigma_vec[n] * std::sqrt(-2.0 * std::log(uniform_rng()));
  }

  return output.data();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(sigma), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rayleigh_rng>(sigma, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rayleigh_rng, false>(
          [](const auto&... nico_a) { return rayleigh_rng(nico_a...); }, sigma, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(sigma), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return rayleigh_rng(nico_a...); }(sigma, rng));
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
