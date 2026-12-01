#ifndef STAN_MATH_REV_FUN_SQRT_HPP
#define STAN_MATH_REV_FUN_SQRT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/atan2.hpp>
#include <stan/math/rev/fun/cos.hpp>
#include <stan/math/rev/fun/hypot.hpp>
#include <stan/math/rev/fun/sin.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <cmath>
#include <complex>

namespace stan {
namespace math {

/**
 * Return the square root of the specified variable (cmath).
 *
 * The derivative is defined by
 *
 * \f$\frac{d}{dx} \sqrt{x} = \frac{1}{2 \sqrt{x}}\f$.
 *
   \f[
   \mbox{sqrt}(x) =
   \begin{cases}
     \textrm{NaN} & x < 0 \\
     \sqrt{x} & \mbox{if } x\geq 0\\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{sqrt}(x)}{\partial x} =
   \begin{cases}
     \textrm{NaN} & x < 0 \\
     \frac{1}{2\sqrt{x}} & x\geq 0\\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]
 *
 * @param a Variable whose square root is taken.
 * @return Square root of variable.
 */
__attribute__((always_inline)) inline stan::math::var sqrt(const stan::math::var& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, 0.0)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_sqrt>(a);
  }
  auto* const avi = a.vi_.plain();
  return make_callback_var(std::sqrt(avi->val_), [avi](auto& vi) noexcept {
    if (vi.adj_ != 0.0 && vi.val_ != 0.0) {
      avi->adj_ += vi.adj_ / (2.0 * vi.val_);
    }
  });
#else
  return make_callback_var(std::sqrt(a.val()), [a](auto& vi) mutable {
    if (vi.val() != 0.0) {
      a.adj() += vi.adj() / (2.0 * vi.val());
    }
  });
#endif
}

/**
 * Return elementwise square root of vector
 *
 * @tparam T a `var_value` with inner Eigen type
 * @param a input
 * @return elementwise square root of vector
 */
template <typename T, require_var_matrix_t<T>* = nullptr>
inline auto sqrt(const T& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_functions::var_matrix_runs_by_chunks(a)) {
    return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<::nico::chunked_functions::sqrt_run_by_chunks>(a);
  }
  auto nico_body_of_the_call = [&]() {
#endif

  //// (the old route of a fixed width of 32 rows, with result stores of every row made inside the call, is removed
  ////  (25 Nov): this var_value matrix runs Stan's own body below; a column of vars runs by chunks through
  ////  NicoStan/auto_chunking_in_var/functions/sqrt.hpp at the calculator's chunk size; the copy of this file before
  ////  the edit is in /tmp/chat_d_task1/stan_functions/fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
  //// (corrected 25 Nov, no fallback, his rules B03 / G04: a var_value matrix's result is itself a whole container,
  ////  so above min(50, chunk_size) it stops with the error naming it, never Stan's whole-size body during sampling)
#ifdef NICOSTAN_AUTO_CHUNKING
  ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
      "auto-chunking: sqrt of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet",
      static_cast<long>(a.size()));
#endif
  return make_callback_var(
      a.val().array().sqrt().matrix(), [a](auto& vi) mutable {
        a.adj().array()
            += (vi.val_op().array() == 0.0)
                   .select(0.0, vi.adj().array() / (2.0 * vi.val_op().array()));
      });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sqrt>(a)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sqrt, false>(
          [](const auto&... nico_a) { return sqrt(nico_a...); }, a);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return sqrt(nico_a...); }(a));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(a)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("sqrt", ::nico::chunked_functions::elements_of_an_operand(a));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the square root of the complex argument.
 *
 * @param[in] z argument
 * @return square root of the argument
 */
inline std::complex<var> sqrt(const std::complex<var>& z) {
  return internal::complex_sqrt(z);
}

}  // namespace math
}  // namespace stan
#endif
