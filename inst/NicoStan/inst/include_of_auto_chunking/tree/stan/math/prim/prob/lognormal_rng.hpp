#ifndef STAN_MATH_PRIM_PROB_LOGNORMAL_RNG_HPP
#define STAN_MATH_PRIM_PROB_LOGNORMAL_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <boost/random/lognormal_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/lognormal_rng.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Return a lognormal random variate for the given location and scale
 * using the specified random number generator.
 *
 * mu and sigma can each be a scalar or a one-dimensional container. Any
 * non-scalar inputs must be the same size.
 *
 * @tparam T_loc type of location parameter
 * @tparam T_scale type of scale parameter
 * @tparam RNG type of random number generator
 * @param mu (Sequence of) location parameter(s)
 * @param sigma (Sequence of) positive scale parameter(s)
 * @param rng random number generator
 * @return (Sequence of) Normal random variate(s)
 * @throw std::domain_error if mu is infinite or sigma is nonpositive
 * @throw std::invalid_argument if non-scalar arguments are of different
 * sizes
 */
template <typename T_loc, typename T_scale, class RNG>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (an array of draws given as a view of them in the storage made once: functions/lognormal_rng.hpp; a number as Stan)
inline ::nico::chunked_functions::result_of_an_rng_t<typename VectorBuilder<true, double, T_loc, T_scale>::type>
lognormal_rng(
#else
inline typename VectorBuilder<true, double, T_loc, T_scale>::type lognormal_rng(
#endif
    const T_loc& mu, const T_scale& sigma, RNG& rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_functions::is_an_array_of_draws<
                    typename VectorBuilder<true, double, T_loc, T_scale>::type>::value) {
    return ::nico::chunked_functions::lognormal_rng_into_storage_made_once(mu, sigma, rng);
  } else {
  auto nico_body_of_the_call = [&]() -> typename VectorBuilder<true, double, T_loc, T_scale>::type {
#endif

  using boost::variate_generator;
  using boost::random::lognormal_distribution;
  using T_mu_ref = ref_type_t<T_loc>;
  using T_sigma_ref = ref_type_t<T_scale>;
  static constexpr const char* function = "lognormal_rng";
  check_consistent_sizes(function, "Location parameter", mu, "Scale Parameter",
                         sigma);
  T_mu_ref mu_ref = mu;
  T_sigma_ref sigma_ref = sigma;
  check_finite(function, "Location parameter", mu_ref);
  check_positive_finite(function, "Scale parameter", sigma_ref);

  scalar_seq_view<T_mu_ref> mu_vec(mu_ref);
  scalar_seq_view<T_sigma_ref> sigma_vec(sigma_ref);
  size_t N = max_size(mu, sigma);
  VectorBuilder<true, double, T_loc, T_scale> output(N);

  for (size_t n = 0; n < N; ++n) {
    variate_generator<RNG&, lognormal_distribution<> > lognorm_rng(
        rng, lognormal_distribution<>(mu_vec[n], sigma_vec[n]));
    output[n] = lognorm_rng();
  }

  return output.data();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(mu), decltype(sigma), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lognormal_rng>(mu, sigma, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lognormal_rng, false>(
          [](const auto&... nico_a) { return lognormal_rng(nico_a...); }, mu, sigma, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(mu), decltype(sigma), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return lognormal_rng(nico_a...); }(mu, sigma, rng));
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
