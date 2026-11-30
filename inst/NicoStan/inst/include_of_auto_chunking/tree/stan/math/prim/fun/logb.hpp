#ifndef STAN_MATH_PRIM_FUN_LOGB_HPP
#define STAN_MATH_PRIM_FUN_LOGB_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <cmath>

namespace stan {
namespace math {

/**
 * Returns the value of the unbiased radix-independent exponent from
 * the floating-point argument.
 *
 * Implementation note: This implementation works for all autodiff
 * types because it is a step function, so can return a `double` which
 * will produce the correct zero derivative if promoted to an autodiff
 * variable.
 *
 * @tparam T floating-point type
 * @param[in] x floating-point argument
 * @return unbiased radix-independent exponent of the argument
 */
template <typename T, typename = require_autodiff_t<T>>
double logb(const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> double {
#endif
  return std::logb(value_of_rec(x));
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_logb>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_logb, false>(
          [](const auto&... nico_a) { return logb(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return logb(nico_a...); }(x));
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
