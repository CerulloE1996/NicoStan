#ifndef STAN_MATH_PRIM_PROB_UNIFORM_RNG_HPP
#define STAN_MATH_PRIM_PROB_UNIFORM_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/uniform_rng.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Return a uniform random variate for the given upper and lower bounds using
 * the specified random number generator.
 *
 * alpha and beta can each be a scalar or a one-dimensional container. Any
 * non-scalar inputs must be the same size.
 *
 * @tparam T_alpha type of shape parameter
 * @tparam T_beta type of inverse scale parameter
 * @tparam RNG type of random number generator
 * @param alpha (Sequence of) lower bound parameter(s)
 * @param beta (Sequence of) upper bound parameter(s)
 * @param rng random number generator
 * @return (Sequence of) uniform random variate(s)
 * @throw std::domain_error if alpha or beta are non-finite
 * @throw std::invalid_argument if non-scalar arguments are of different
 * sizes
 */
template <typename T_alpha, typename T_beta, class RNG>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (an array of draws given as a view of them in the storage made once: functions/uniform_rng.hpp; a number as Stan)
inline ::nico::chunked_functions::result_of_an_rng_t<typename VectorBuilder<true, double, T_alpha, T_beta>::type>
uniform_rng(
#else
inline typename VectorBuilder<true, double, T_alpha, T_beta>::type uniform_rng(
#endif
    const T_alpha& alpha, const T_beta& beta, RNG& rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_functions::is_an_array_of_draws<
                    typename VectorBuilder<true, double, T_alpha, T_beta>::type>::value) {
    return ::nico::chunked_functions::uniform_rng_into_storage_made_once(alpha, beta, rng);
  } else {
  auto nico_body_of_the_call = [&]() -> typename VectorBuilder<true, double, T_alpha, T_beta>::type {
#endif

  using T_alpha_ref = ref_type_t<T_alpha>;
  using T_beta_ref = ref_type_t<T_beta>;
  using boost::variate_generator;
  using boost::random::uniform_real_distribution;
  static constexpr const char* function = "uniform_rng";
  check_consistent_sizes(function, "Lower bound parameter", alpha,
                         "Upper bound parameter", beta);
  T_alpha_ref alpha_ref = alpha;
  T_beta_ref beta_ref = beta;
  check_finite(function, "Lower bound parameter", alpha_ref);
  check_finite(function, "Upper bound parameter", beta_ref);
  check_greater(function, "Upper bound parameter", beta_ref, alpha_ref);

  scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
  scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
  size_t N = max_size(alpha, beta);
  VectorBuilder<true, double, T_alpha, T_beta> output(N);

  variate_generator<RNG&, uniform_real_distribution<> > uniform_rng(
      rng, uniform_real_distribution<>(0.0, 1.0));
  for (size_t n = 0; n < N; ++n) {
    output[n] = (beta_vec[n] - alpha_vec[n]) * uniform_rng() + alpha_vec[n];
  }

  return output.data();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(alpha), decltype(beta), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_uniform_rng>(alpha, beta, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_uniform_rng, false>(
          [](const auto&... nico_a) { return uniform_rng(nico_a...); }, alpha, beta, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(alpha), decltype(beta), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return uniform_rng(nico_a...); }(alpha, beta, rng));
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
