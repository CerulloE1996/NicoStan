#ifndef STAN_MATH_REV_FUN_ASINH_HPP
#define STAN_MATH_REV_FUN_ASINH_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stdexcept>
namespace nico {
namespace chunked_functions {
struct asinh_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/rev/core.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/fun/value_of_rec.hpp>
#include <stan/math/rev/fun/abs.hpp>
#include <stan/math/rev/fun/arg.hpp>
#include <stan/math/rev/fun/cosh.hpp>
#include <stan/math/rev/fun/is_inf.hpp>
#include <stan/math/rev/fun/is_nan.hpp>
#include <stan/math/rev/fun/log.hpp>
#include <stan/math/rev/fun/polar.hpp>
#include <stan/math/rev/fun/sqrt.hpp>
#include <stan/math/prim/core.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/asinh.hpp>
#include <cmath>
#include <complex>

namespace stan {
namespace math {

/**
 * The inverse hyperbolic sine function for variables (C99).
 *
 * The derivative is defined by
 *
 * \f$\frac{d}{dx} \mbox{asinh}(x) = \frac{x}{x^2 + 1}\f$.
 *
 *
   \f[
   \mbox{asinh}(x) =
   \begin{cases}
     \sinh^{-1}(x) & \mbox{if } -\infty\leq x \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{asinh}(x)}{\partial x} =
   \begin{cases}
     \frac{\partial\, \sinh^{-1}(x)}{\partial x} & \mbox{if } -\infty\leq x\leq
 \infty \\[6pt] \textrm{NaN} & \mbox{if } x = \textrm{NaN} \end{cases} \f]

   \f[
   \sinh^{-1}(x)=\ln\left(x+\sqrt{x^2+1}\right)
   \f]

   \f[
   \frac{\partial \, \sinh^{-1}(x)}{\partial x} = \frac{1}{\sqrt{x^2+1}}
   \f]
 *
 * @param x The variable.
 * @return Inverse hyperbolic sine of the variable.
 */
inline var asinh(const var& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(x, 0.0)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_asinh>(x, 0.0);
  }
#endif
  return make_callback_var(std::asinh(x.val()), [x](const auto& vi) mutable {
#ifdef NICOSTAN_AUTO_CHUNKING
    if (vi.adj() == 0.0) {
      return;
    }
#endif
    x.adj() += vi.adj() / std::sqrt(x.val() * x.val() + 1.0);
  });
}

/**
 * The inverse hyperbolic sine function for variables (C99).
 *
 * @tparam Varmat a `var_value` with inner Eigen type
 * @param x The variable.
 * @return Inverse hyperbolic sine of the variable.
 */
template <typename VarMat, require_var_matrix_t<VarMat>* = nullptr>
inline auto asinh(const VarMat& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value matrix's result is itself a whole container: above min(50, chunk_size) a named error, never Stan's
  ////  whole-size body during sampling, his rules B03 / G04; the old fixed 32-row block with its two whole arena results
  ////  is gone (25 Nov); a column of vars runs by chunks through functions/asinh.hpp; the copy of this file before the
  ////  edit is in /tmp/chat_d_task1/stan_functions/fixed_width_part_0_copies_of_the_31_files_before_the_edits_25_Nov)
  //// (25 Nov, agent 025: the named error below is replaced by the chunked route, as rev/fun/lgamma.hpp:51-54 does:
  ////  Stan's own asinh of functions/asinh.hpp chunk by chunk through var_matrix_elementwise_by_chunks
  ////  (functions/elementwise_function_run_by_chunks.hpp), its values and adjoints in the store of the evaluation)
  //// if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))) {
  ////   throw std::domain_error(
  ////       "auto-chunking: asinh of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
  //// }
  if (::nico::chunked_functions::var_matrix_runs_by_chunks(x)) {
    return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<
        ::nico::chunked_functions::asinh_run_by_chunks>(x);
  }
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("asinh", static_cast<long>(x.size()));
#endif
  return make_callback_var(
      x.val().unaryExpr([](const auto x) { return asinh(x); }),
      [x](const auto& vi) mutable {
        x.adj().array()
            += vi.adj().array() / (x.val().array().square() + 1.0).sqrt();
      });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_asinh>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_asinh, false>(
          [](const auto&... nico_a) { return asinh(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return asinh(nico_a...); }(x));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the hyperbolic arcsine of the complex argument.
 *
 * @param[in] z argument
 * @return hyperbolic arcsine of the argument
 */
inline std::complex<var> asinh(const std::complex<var>& z) {
  return stan::math::internal::complex_asinh(z);
}

}  // namespace math
}  // namespace stan
#endif
