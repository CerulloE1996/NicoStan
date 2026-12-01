#ifndef STAN_MATH_REV_FUN_ATANH_HPP
#define STAN_MATH_REV_FUN_ATANH_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <stdexcept>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/value_of_rec.hpp>
#include <stan/math/rev/fun/atan2.hpp>
#include <stan/math/rev/fun/cosh.hpp>
#include <stan/math/rev/fun/log.hpp>
#include <stan/math/rev/fun/sinh.hpp>
#include <stan/math/rev/fun/hypot.hpp>
#include <stan/math/prim/fun/atanh.hpp>
#include <cmath>
#include <complex>

namespace stan {
namespace math {

/**
 * The inverse hyperbolic tangent function for variables (C99).
 *
 * The derivative is defined by
 *
 * \f$\frac{d}{dx} \mbox{atanh}(x) = \frac{1}{1 - x^2}\f$.
 *
   \f[
   \mbox{atanh}(x) =
   \begin{cases}
     \textrm{NaN} & \mbox{if } x < -1\\
     \tanh^{-1}(x) & \mbox{if } -1\leq x \leq 1 \\
     \textrm{NaN} & \mbox{if } x > 1\\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{atanh}(x)}{\partial x} =
   \begin{cases}
     \textrm{NaN} & \mbox{if } x < -1\\
     \frac{\partial\, \tanh^{-1}(x)}{\partial x} & \mbox{if } -1\leq x\leq 1 \\
     \textrm{NaN} & \mbox{if } x > 1\\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \tanh^{-1}(x)=\frac{1}{2}\ln\left(\frac{1+x}{1-x}\right)
   \f]

   \f[
   \frac{\partial \, \tanh^{-1}(x)}{\partial x} = \frac{1}{1-x^2}
   \f]
   *
   * @param x The variable.
   * @return Inverse hyperbolic tangent of the variable.
   * @throw std::domain_error if a < -1 or a > 1
   */
inline var atanh(const var& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(x, 0.0)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_atanh>(x, 0.0);
  }
#endif
  return make_callback_var(atanh(x.val()), [x](const auto& vi) mutable {
#ifdef NICOSTAN_AUTO_CHUNKING
    if (vi.adj() == 0.0) {
      return;
    }
#endif
    x.adj() += vi.adj() / (1.0 - x.val() * x.val());
  });
}

/**
 * The inverse hyperbolic tangent function for variables (C99).
 *
 * @tparam Varmat a `var_value` with inner Eigen type
 * @param x The variable.
 * @return Inverse hyperbolic tangent of the variable.
 * @throw std::domain_error if a < -1 or a > 1
 */
template <typename VarMat, require_var_matrix_t<VarMat>* = nullptr>
inline auto atanh(const VarMat& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_functions::var_matrix_runs_by_chunks(x)) {
    return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<::nico::chunked_functions::atanh_run_by_chunks>(x);
  }
  auto nico_body_of_the_call = [&]() {
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value matrix's result is itself a whole container: above min(50, chunk_size) a named error, never Stan's
  ////  whole-size body during sampling, his rules B03 / G04; the old fixed 32-row block with its two whole arena results
  ////  is gone (25 Nov); a column of vars runs by chunks through functions/atanh.hpp; the copy of this file before the
  ////  edit is in /tmp/chat_d_task1/stan_functions/fixed_width_part_0_copies_of_the_31_files_before_the_edits_25_Nov)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))) {
    throw std::domain_error(
        "auto-chunking: atanh of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
  }
#endif
  return make_callback_var(
      x.val().unaryExpr([](const auto x) { return atanh(x); }),
      [x](const auto& vi) mutable {
        x.adj().array() += vi.adj().array() / (1.0 - x.val().array().square());
      });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_atanh>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_atanh, false>(
          [](const auto&... nico_a) { return atanh(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return atanh(nico_a...); }(x));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(x)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("atanh", ncf::elements_of_an_operand(x));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the hyperbolic arc tangent of the complex argument.
 *
 * @param[in] z argument
 * @return hyperbolic arc tangent of the argument
 */
inline std::complex<var> atanh(const std::complex<var>& z) {
  return stan::math::internal::complex_atanh(z);
}

}  // namespace math
}  // namespace stan
#endif
