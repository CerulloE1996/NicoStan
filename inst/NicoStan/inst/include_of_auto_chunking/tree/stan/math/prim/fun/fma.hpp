#ifndef STAN_MATH_PRIM_FUN_FMA_HPP
#define STAN_MATH_PRIM_FUN_FMA_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <cmath>

namespace stan {
namespace math {

/**
 * Return the product of the first two arguments plus the third
 * argument.
 *
 * <p><i>Warning:</i> This does not delegate to the high-precision
 * platform-specific <code>fma()</code> implementation.
 *
 * @param x First argument.
 * @param y Second argument.
 * @param z Third argument.
 * @return The product of the first two arguments plus the third
 * argument.
 */
template <typename T1, typename T2, typename T3,
          require_all_arithmetic_t<T1, T2, T3>* = nullptr>
inline double fma(T1 x, T2 y, T3 z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> double {
#endif

  using std::fma;
  return fma(x, y, z);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(y), decltype(z)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_fma>(x, y, z)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_fma, false>(
          [](const auto&... nico_a) { return fma(nico_a...); }, x, y, z);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(y), decltype(z)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return fma(nico_a...); }(x, y, z));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T1, typename T2, typename T3,
          require_any_matrix_t<T1, T2, T3>* = nullptr,
          require_not_var_t<return_type_t<T1, T2, T3>>* = nullptr>
inline auto fma(T1&& x, T2&& y, T3&& z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
  //// (cut SB6 (4): numbers too, Stan's own whole body never runs above min(50, chunk_size) elements, the largest operand)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("fma", std::max({::nico::chunked_functions::elements_of_an_operand(x),
                                                                               ::nico::chunked_functions::elements_of_an_operand(y),
                                                                               ::nico::chunked_functions::elements_of_an_operand(z)}));
#endif

  if (is_matrix<T1>::value && is_matrix<T2>::value) {
    check_matching_dims("fma", "x", x, "y", y);
  }
  if (is_matrix<T1>::value && is_matrix<T3>::value) {
    check_matching_dims("fma", "x", x, "z", z);
  } else if (is_matrix<T2>::value && is_matrix<T3>::value) {
    check_matching_dims("fma", "y", y, "z", z);
  }
  return make_holder(
      [](auto&& x, auto&& y, auto&& z) {
        return ((as_array_or_scalar(x) * as_array_or_scalar(y))
                + as_array_or_scalar(z))
            .matrix();
      },
      std::forward<T1>(x), std::forward<T2>(y), std::forward<T3>(z));

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(y), decltype(z)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_fma>(x, y, z)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_fma, false>(
          [](const auto&... nico_a) { return fma(nico_a...); }, x, y, z);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(y), decltype(z)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return fma(nico_a...); }(x, y, z));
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
