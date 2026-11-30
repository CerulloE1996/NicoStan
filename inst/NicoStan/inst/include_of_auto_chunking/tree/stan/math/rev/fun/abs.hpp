#ifndef STAN_MATH_REV_FUN_ABS_HPP
#define STAN_MATH_REV_FUN_ABS_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/fun/fabs.hpp>
#include <stan/math/rev/fun/hypot.hpp>
#include <stan/math/prim/fun/abs.hpp>
#include <complex>

namespace stan {
namespace math {

/**
 * Return the absolute value of the variable (std).
 *
 * Delegates to <code>fabs()</code> (see for doc).
 *
   \f[
   \mbox{abs}(x) =
   \begin{cases}
     |x| & \mbox{if } -\infty\leq x\leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{abs}(x)}{\partial x} =
   \begin{cases}
     -1 & \mbox{if } x < 0 \\
     0 & \mbox{if } x = 0 \\
     1 & \mbox{if } x > 0 \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]
 *
 * @tparam T A floating point type or an Eigen type with floating point scalar.
 * @param a Variable input.
 * @return Absolute value of variable.
 */
template <typename T>
inline auto abs(const var_value<T>& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<T, double>::value) {
    if (::nico::chunked_var::scalar_call_reads_a_handle(a, 0.0)) {
      return ::nico::chunked_var::scalar_call_recorded<
          stan::math::var, ::nico::chunked_var::call::of_abs>(a, 0.0);
    }
  }
  auto nico_body_of_the_call = [&]() {
#endif

  return fabs(a);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_abs>(a)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_abs, false>(
          [](const auto&... nico_a) { return abs(nico_a...); }, a);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return abs(nico_a...); }(a));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(a)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("abs", ::nico::chunked_functions::elements_of_an_operand(a));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the absolute value of the complex argument.
 *
 * @param[in] z argument
 * @return absolute value of the argument
 */
inline var abs(const std::complex<var>& z) { return internal::complex_abs(z); }

}  // namespace math
}  // namespace stan
#endif
