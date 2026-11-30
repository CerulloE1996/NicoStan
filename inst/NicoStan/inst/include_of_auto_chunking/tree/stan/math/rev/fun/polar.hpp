#ifndef STAN_MATH_REV_FUN_POLAR_HPP
#define STAN_MATH_REV_FUN_POLAR_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/is_inf.hpp>
#include <stan/math/rev/fun/cos.hpp>
#include <stan/math/rev/fun/sin.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/isinf.hpp>
#include <stan/math/prim/fun/isfinite.hpp>
#include <stan/math/prim/fun/is_inf.hpp>
#include <stan/math/prim/fun/polar.hpp>
#include <complex>
#include <type_traits>

namespace stan {
namespace math {

/**
 * Returns complex number with specified magnitude and phase angle.
 *
 * @param[in] r magnitude
 * @param[in] theta phase angle
 * @return complex number with magnitude and phase angle
 */
inline std::complex<var> polar(const var& r, const var& theta) {
  return internal::complex_polar(r, theta);
}

/**
 * Returns complex number with specified magnitude and phase angle.
 *
 * @tparam T arithmetic type of magnitude
 * @param[in] r magnitude
 * @param[in] theta phase angle
 * @return complex number with magnitude and phase angle
 */
template <typename T>
inline std::complex<var> polar(T r, const var& theta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::complex<var> {
#endif

  return internal::complex_polar(r, theta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(r), decltype(theta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_polar>(r, theta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_polar, false>(
          [](const auto&... nico_a) { return polar(nico_a...); }, r, theta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(r), decltype(theta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return polar(nico_a...); }(r, theta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns complex number with specified magnitude and phase angle.
 *
 * @tparam T arithmetic type of phase angle
 * @param[in] r magnitude
 * @param[in] theta phase angle
 * @return complex number with magnitude and phase angle
 */
template <typename T>
inline std::complex<var> polar(const var& r, T theta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::complex<var> {
#endif

  return internal::complex_polar(r, theta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(r), decltype(theta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_polar>(r, theta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_polar, false>(
          [](const auto&... nico_a) { return polar(nico_a...); }, r, theta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(r), decltype(theta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return polar(nico_a...); }(r, theta));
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
