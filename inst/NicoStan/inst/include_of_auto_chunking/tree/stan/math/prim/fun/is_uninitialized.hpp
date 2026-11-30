#ifndef STAN_MATH_PRIM_FUN_IS_UNINITIALIZED_HPP
#define STAN_MATH_PRIM_FUN_IS_UNINITIALIZED_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
namespace stan {
namespace math {

/**
 * Returns <code>true</code> if the specified variable is
 * uninitialized.  Arithmetic types are always initialized
 * by definition (the value is not specified).
 *
 * @tparam T Type of object to test.
 * @param x Object to test.
 * @return <code>true</code> if the specified object is uninitialized.
 * @return false if input is NaN.
 */
template <typename T>
inline bool is_uninitialized(T x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> bool {
#endif
  return false;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_is_uninitialized>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_is_uninitialized, false>(
          [](const auto&... nico_a) { return is_uninitialized(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return is_uninitialized(nico_a...); }(x));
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
