#ifndef STAN_MATH_PRIM_FUN_MODULUS_HPP
#define STAN_MATH_PRIM_FUN_MODULUS_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <cstddef>
#include <cstdlib>

namespace stan {
namespace math {

inline int modulus(int x, int y) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> int {
#endif
  if (unlikely(y == 0)) {
    throw_domain_error("modulus", "divisor is", 0, "");
  }
  return x % y;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(y)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_modulus>(x, y)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_modulus, false>(
          [](const auto&... nico_a) { return modulus(nico_a...); }, x, y);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(y)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return modulus(nico_a...); }(x, y));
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
