#ifndef STAN_MATH_PRIM_SCAL_FUN_COPYSIGN_HPP
#define STAN_MATH_PRIM_SCAL_FUN_COPYSIGN_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/value_of_rec.hpp>
#include <cmath>
#include <complex>

namespace stan {
namespace math {

/**
 * Return the negation of the first argument if the first and second
 * argument have different signs, otherwise return a copy of the first
 * argument.  For the sake of this function, zero is considered
 * positive.  This function uses negation rather than literally copying
 * signs to preserve derivatives.
 *
 * Overload of `std::copysign` from `cmath` for argument-dependent
 * lookup.
 *
 * @tparam T type of first argument
 * @tparam U type of second argument
 * @param[in] x first complex argument
 * @param[in] y second complex argument
 * @return copy of the first argument, negated if necessary to match
 * the sign of the second argument
 */
template <typename T, typename U>
inline T copysign(const T& x, const U& y) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> T {
#endif
  return (std::signbit(value_of_rec(x)) != std::signbit(value_of_rec(y))) ? -x
                                                                          : x;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(y)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_copysign>(x, y)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_copysign, false>(
          [](const auto&... nico_a) { return copysign(nico_a...); }, x, y);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(y)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return copysign(nico_a...); }(x, y));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the negation of the first argument if the first and second
 * arguments have different signs and the first argument is not zero,
 * otherwise return a copy of the first argument.
 *
 * @tparam T type of first argument
 * @tparam U type of second argument
 * @param[in] x first complex argument
 * @param[in] y second complex argument
 * @return copy of the first argument, negated if necessary to match
 * the sign of the second argument
 * @see copysign
 */
template <typename T, typename U>
inline T copysign_non_zero(const T& x, const U& y) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> T {
#endif
  return x != 0 ? stan::math::copysign(x, y) : x;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(y)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_copysign_non_zero>(x, y)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_copysign_non_zero, false>(
          [](const auto&... nico_a) { return copysign_non_zero(nico_a...); }, x, y);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(y)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return copysign_non_zero(nico_a...); }(x, y));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the complex number composed of the real and complex parts
 * with signs copied from the real and complex parts of the first
 * arguments to the real and complex parts of the second.
 *
 * This is an overload of the standard libary `copysign` for complex
 * numbers that will be used with argument-dependent lookup.  Rather
 * than using the standard library `copysign`, it uses
 * `copysign_non_zero`, which does not change sign if the reference
 * value is zero (`-0.0` or `0.0`).
 *
 * @tparam T value type of first argument
 * @tparam U value type of second argument
 * @param[in] x first complex argument
 * @param[in] y second complex argument
 * @return copy of second argument, with components negated if
 * necessary to match sign of first argument
 */
template <typename T, typename U>
inline std::complex<T> copysign(const std::complex<T>& x,
                                const std::complex<U>& y) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::complex<T> {
#endif
  return {copysign_non_zero(x.real(), y.real()),
          copysign_non_zero(x.imag(), y.imag())};
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(y)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_copysign>(x, y)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_copysign, false>(
          [](const auto&... nico_a) { return copysign(nico_a...); }, x, y);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(y)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return copysign(nico_a...); }(x, y));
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
