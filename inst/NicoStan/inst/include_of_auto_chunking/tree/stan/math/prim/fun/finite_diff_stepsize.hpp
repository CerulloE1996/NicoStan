#ifndef STAN_MATH_PRIM_FUN_FINITE_DIFF_STEPSIZE_HPP
#define STAN_MATH_PRIM_FUN_FINITE_DIFF_STEPSIZE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/fabs.hpp>
#include <cmath>

namespace stan {
namespace math {

/**
 * Return the stepsize for finite difference evaluations at the
 * specified scalar.
 *
 * <p>The formula used is `stepsize(u) = cbrt(epsilon) * max(1,
 * abs(u)).`
 *
 * @param u initial value to increment
 * @return stepsize away from u for finite differences
 */
inline double finite_diff_stepsize(double u) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> double {
#endif
  using std::fabs;
  static const double cbrt_epsilon = std::cbrt(EPSILON);
  return cbrt_epsilon * std::fmax(1, fabs(u));
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(u)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_finite_diff_stepsize>(u)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_finite_diff_stepsize, false>(
          [](const auto&... nico_a) { return finite_diff_stepsize(nico_a...); }, u);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(u)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return finite_diff_stepsize(nico_a...); }(u));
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
