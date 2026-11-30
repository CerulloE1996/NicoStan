#ifndef STAN_MATH_PRIM_FUN_PRIMITIVE_VALUE_HPP
#define STAN_MATH_PRIM_FUN_PRIMITIVE_VALUE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <type_traits>

namespace stan {
namespace math {

/**
 * Return the value of the specified arithmetic argument
 * unmodified with its own declared type.
 *
 * <p>This template function can only be instantiated with
 * arithmetic types as defined by std library's
 * <code>is_arithmetic</code> trait metaprogram.
 *
 * <p>This function differs from <code>value_of</code> in that it
 * does not cast all return types to <code>double</code>.
 *
 * @tparam T type of arithmetic input.
 * @param x input.
 * @return input unmodified.
 */
template <typename T>
inline typename std::enable_if<std::is_arithmetic<T>::value, T>::type
primitive_value(T x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> typename std::enable_if<std::is_arithmetic<T>::value, T>::type {
#endif
  return x;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_primitive_value>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_primitive_value, false>(
          [](const auto&... nico_a) { return primitive_value(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return primitive_value(nico_a...); }(x));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the primitive value of the specified argument.
 *
 * <p>This implementation only applies to non-arithmetic types as
 * defined by std library's <code>is_arithmetic</code> trait metaprogram.
 *
 * @tparam T type of non-arithmetic input.
 * @param x input.
 * @return value of input.
 */
template <typename T>
inline typename std::enable_if<!std::is_arithmetic<T>::value, double>::type
primitive_value(const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> typename std::enable_if<!std::is_arithmetic<T>::value, double>::type {
#endif
  return value_of(x);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_primitive_value>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_primitive_value, false>(
          [](const auto&... nico_a) { return primitive_value(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return primitive_value(nico_a...); }(x));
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
