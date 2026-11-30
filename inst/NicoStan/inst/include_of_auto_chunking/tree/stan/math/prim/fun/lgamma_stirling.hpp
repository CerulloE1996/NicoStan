#ifndef STAN_MATH_PRIM_FUN_LGAMMA_STIRLING_HPP
#define STAN_MATH_PRIM_FUN_LGAMMA_STIRLING_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <cmath>

namespace stan {
namespace math {

/**
 * Return the Stirling approximation to the lgamma function.
 *
   \f[
   \mbox{lgamma_stirling}(x) =
    \frac{1}{2} \log(2\pi) + (x-\frac{1}{2})*\log(x) - x
   \f]
 *
 * @tparam T type of value
 * @param x value
 * @return Stirling's approximation to lgamma(x).
 */
template <typename T>
return_type_t<T> lgamma_stirling(const T x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T> {
#endif
  return HALF_LOG_TWO_PI + (x - 0.5) * log(x) - x;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lgamma_stirling>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lgamma_stirling, false>(
          [](const auto&... nico_a) { return lgamma_stirling(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return lgamma_stirling(nico_a...); }(x));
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
