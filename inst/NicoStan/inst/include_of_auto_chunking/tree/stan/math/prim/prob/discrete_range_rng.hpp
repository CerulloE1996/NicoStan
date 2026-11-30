#ifndef STAN_MATH_PRIM_PROB_DISCRETE_RANGE_RNG_HPP
#define STAN_MATH_PRIM_PROB_DISCRETE_RANGE_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <boost/random/uniform_int_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/discrete_range_rng.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Return an integer random variate between the given lower and upper bounds
 * (inclusive) using the specified random number generator.
 *
 * `lower` and `upper` can each be a scalar or a one-dimensional container.
 * Any non-scalar inputs must be the same size.
 *
 * @tparam T_lower type of lower bound, either int or std::vector<int>
 * @tparam T_upper type of upper bound, either int or std::vector<int>
 * @tparam RNG type of random number generator
 *
 * @param lower lower bound
 * @param upper upper bound
 * @param rng random number generator
 * @return A (sequence of) integer random variate(s) between `lower` and
 * `upper`, both bounds included.
 * @throw std::domain_error if upper is smaller than lower.
 * @throw std::invalid_argument if non-scalar arguments are of different
 * sizes.
 */
template <typename T_lower, typename T_upper, class RNG>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (an array of draws given as a view of them in the storage made once: functions/discrete_range_rng.hpp; a number as Stan)
inline ::nico::chunked_functions::result_of_an_rng_t<typename VectorBuilder<true, int, T_lower, T_upper>::type>
#else
inline typename VectorBuilder<true, int, T_lower, T_upper>::type
#endif
discrete_range_rng(const T_lower& lower, const T_upper& upper, RNG& rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_functions::is_an_array_of_draws<
                    typename VectorBuilder<true, int, T_lower, T_upper>::type>::value) {
    return ::nico::chunked_functions::discrete_range_rng_into_storage_made_once(lower, upper, rng);
  } else {
  auto nico_body_of_the_call = [&]() -> typename VectorBuilder<true, int, T_lower, T_upper>::type {
#endif

  static constexpr const char* function = "discrete_range_rng";
  using boost::variate_generator;
  using boost::random::uniform_int_distribution;
  check_consistent_sizes(function, "Lower bound parameter", lower,
                         "Upper bound parameter", upper);
  check_greater_or_equal(function, "Upper bound parameter", upper, lower);

  scalar_seq_view<T_lower> lower_vec(lower);
  scalar_seq_view<T_upper> upper_vec(upper);
  size_t N = max_size(lower, upper);
  VectorBuilder<true, int, T_lower, T_upper> output(N);

  for (size_t n = 0; n < N; ++n) {
    variate_generator<RNG&, uniform_int_distribution<>> discrete_range_rng(
        rng, uniform_int_distribution<>(lower_vec[n], upper_vec[n]));

    output[n] = discrete_range_rng();
  }

  return output.data();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(lower), decltype(upper), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_discrete_range_rng>(lower, upper, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_discrete_range_rng, false>(
          [](const auto&... nico_a) { return discrete_range_rng(nico_a...); }, lower, upper, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(lower), decltype(upper), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return discrete_range_rng(nico_a...); }(lower, upper, rng));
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
