#ifndef STAN_MATH_PRIM_PROB_POISSON_LOG_RNG_HPP
#define STAN_MATH_PRIM_PROB_POISSON_LOG_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <boost/random/poisson_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/poisson_log_rng.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Return a Poisson random variate with specified log rate parameter
 * using the given random number generator.
 *
 * lambda can be a scalar or a one-dimensional container.
 *
 * @tparam T_rate type of log rate parameter
 * @tparam RNG type of random number generator
 * @param alpha (Sequence of) log rate parameter(s)
 * @param rng random number generator
 * @return (Sequence of) Poisson random variate(s)
 * @throw std::domain_error if alpha is nonfinite
 */
template <typename T_rate, class RNG>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (an array of draws given as a view of them in the storage made once: functions/poisson_log_rng.hpp; a number as Stan)
inline ::nico::chunked_functions::result_of_an_rng_t<typename VectorBuilder<true, int, T_rate>::type>
poisson_log_rng(
#else
inline typename VectorBuilder<true, int, T_rate>::type poisson_log_rng(
#endif
    const T_rate& alpha, RNG& rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_functions::is_an_array_of_draws<
                    typename VectorBuilder<true, int, T_rate>::type>::value) {
    return ::nico::chunked_functions::poisson_log_rng_into_storage_made_once(alpha, rng);
  } else {
  auto nico_body_of_the_call = [&]() -> typename VectorBuilder<true, int, T_rate>::type {
#endif

  using boost::variate_generator;
  using boost::random::poisson_distribution;
  static constexpr const char* function = "poisson_log_rng";
  static constexpr double POISSON_MAX_LOG_RATE = 30 * LOG_TWO;
  const auto& alpha_ref = to_ref(alpha);
  check_finite(function, "Log rate parameter", alpha_ref);
  check_less(function, "Log rate parameter", alpha_ref, POISSON_MAX_LOG_RATE);

  scalar_seq_view<T_rate> alpha_vec(alpha_ref);
  size_t N = stan::math::size(alpha);
  VectorBuilder<true, int, T_rate> output(N);

  for (size_t n = 0; n < N; ++n) {
    variate_generator<RNG&, poisson_distribution<> > poisson_rng(
        rng, poisson_distribution<>(std::exp(alpha_vec[n])));
    output[n] = poisson_rng();
  }

  return output.data();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(alpha), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_log_rng>(alpha, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_log_rng, false>(
          [](const auto&... nico_a) { return poisson_log_rng(nico_a...); }, alpha, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(alpha), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return poisson_log_rng(nico_a...); }(alpha, rng));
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
