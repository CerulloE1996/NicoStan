#ifndef STAN_MATH_PRIM_PROB_CATEGORICAL_LOGIT_RNG_HPP
#define STAN_MATH_PRIM_PROB_CATEGORICAL_LOGIT_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/cumulative_sum.hpp>
#include <stan/math/prim/fun/softmax.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <boost/random/uniform_01.hpp>
#include <boost/random/variate_generator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/categorical_logit_rng.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup multivar_dists
 * Return a draw from a Categorical distribution given a
 * a vector of unnormalized log probabilities and a psuedo-random
 * number generator.
 *
 * This is a convenience wrapper around
 * <code>categorical_rng(softmax(beta), rng)</code>.
 *
 * @tparam RNG Type of pseudo-random number generator.
 * @param beta Vector of unnormalized log probabilities.
 * @param rng Pseudo-random number generator.
 * @return Categorical random variate
 */
template <class RNG>
inline int categorical_logit_rng(const Eigen::Matrix<double, -1, 1>& beta, RNG& rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (Stan's own body with theta and its K running sums in the storage made once: functions/categorical_logit_rng.hpp;
  ////  every call takes it, so the two K-vectors below are never made)
  if constexpr (true) {
    return ::nico::chunked_functions::categorical_logit_rng_with_storage_made_once(beta, rng);
  } else {
  auto nico_body_of_the_call = [&]() -> int {
#endif

  using boost::uniform_01;
  using boost::variate_generator;
  static constexpr const char* function = "categorical_logit_rng";
  check_finite(function, "Log odds parameter", beta);

  variate_generator<RNG&, uniform_01<> > uniform01_rng(rng, uniform_01<>());
  Eigen::Matrix<double, -1, 1> theta = softmax(beta);
  Eigen::Matrix<double, -1, 1> index = cumulative_sum(theta);

  double c = uniform01_rng();
  int b = 0;
  while (c > index(b)) {
    b++;
  }
  return b + 1;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(beta), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_categorical_logit_rng>(beta, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_categorical_logit_rng, false>(
          [](const auto&... nico_a) { return categorical_logit_rng(nico_a...); }, beta, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(beta), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return categorical_logit_rng(nico_a...); }(beta, rng));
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
