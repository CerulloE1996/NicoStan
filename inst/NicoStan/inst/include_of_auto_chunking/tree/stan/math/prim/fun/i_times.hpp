#ifndef STAN_MATH_PRIM_SCAL_FUN_I_TIMES_HPP
#define STAN_MATH_PRIM_SCAL_FUN_I_TIMES_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <complex>

namespace stan {
namespace math {

/**
 * Return the specified complex number multiplied by `i`.
 *
 * This compound function is more efficient than mulitplying by a
 * constant `i` because it involves only a single arithmetic negation.
 *
 * @tparam value type of complex argument
 * @param[in] z complex argument
 * @return argument multipled by `i`
 */
template <typename T>
inline std::complex<T> i_times(const std::complex<T>& z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::complex<T> {
#endif
  return {-z.imag(), z.real()};
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(z)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_i_times>(z)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_i_times, false>(
          [](const auto&... nico_a) { return i_times(nico_a...); }, z);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(z)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return i_times(nico_a...); }(z));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the specified complex number multiplied by `-i`.
 *
 * This compound function is more efficient than mulitplying by the
 * constant `-i` because it involves only a single arithmetic
 * negation.
 *
 * @tparam value type of complex argument
 * @param[in] z complex argument
 * @return argument multipled by `-i`
 */
template <typename T>
inline std::complex<T> neg_i_times(const std::complex<T>& z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::complex<T> {
#endif
  return {z.imag(), -z.real()};
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(z)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_neg_i_times>(z)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_neg_i_times, false>(
          [](const auto&... nico_a) { return neg_i_times(nico_a...); }, z);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(z)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return neg_i_times(nico_a...); }(z));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the complex negation of the specified complex argument.
 *
 * @tparam V value type of complex argument
 * @param[in] z argument
 * @return negation of argument
 */
template <typename V>
inline std::complex<V> complex_negate(const std::complex<V>& z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::complex<V> {
#endif
  return {-z.real(), -z.imag()};
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(z)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_complex_negate>(z)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_complex_negate, false>(
          [](const auto&... nico_a) { return complex_negate(nico_a...); }, z);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(z)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return complex_negate(nico_a...); }(z));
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
