#ifndef STAN_MATH_REV_FUN_CBRT_HPP
#define STAN_MATH_REV_FUN_CBRT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <cmath>
#include <stdexcept>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/fun/cbrt.hpp>

namespace stan {
namespace math {

/**
 * Returns the cube root of the specified variable (C99).
 *
 * The derivative is
 *
 * \f$\frac{d}{dx} x^{1/3} = \frac{1}{3 x^{2/3}}\f$.
 *
   \f[
   \mbox{cbrt}(x) =
   \begin{cases}
     \sqrt[3]{x} & \mbox{if } -\infty\leq x \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{cbrt}(x)}{\partial x} =
   \begin{cases}
     \frac{1}{3x^{2/3}} & \mbox{if } -\infty\leq x\leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]
 *
 * @param a Specified variable.
 * @return Cube root of the variable.
 */
inline var cbrt(const var& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, 0.0)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_cbrt>(a, 0.0);
  }
#endif
  return make_callback_var(cbrt(a.val()), [a](const auto& vi) mutable {
#ifdef NICOSTAN_AUTO_CHUNKING
    if (vi.adj() == 0.0) {
      return;
    }
#endif
    a.adj() += vi.adj() / (3.0 * vi.val() * vi.val());
  });
}

/**
 * Returns the cube root of the specified variable (C99).
 * @tparam Varmat a `var_value` with inner Eigen type
 * @param a Specified variable.
 * @return Cube root of the variable.
 */
template <typename VarMat, require_var_matrix_t<VarMat>* = nullptr>
inline auto cbrt(const VarMat& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut CB1 b, d766ab3d's finding: the elementwise route of a var_value matrix, functions/cbrt.hpp, with stock's
  ////  var_value arm, adjoint_of_a_var_value, at the overload's top, before Stan's body and its named stop, as
  ////  rev/fun/inv_cloglog.hpp; what it does not take stops by name below)
  if (::nico::chunked_functions::var_matrix_runs_by_chunks(a)) {
    return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<::nico::chunked_functions::cbrt_run_by_chunks>(a);
  }
  auto nico_body_of_the_call = [&]() {
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value matrix's result is itself a whole container: above min(50, chunk_size) a named error, never Stan's
  ////  whole-size body during sampling, his rules B03 / G04; the old fixed 32-row block with its two whole arena results
  ////  is gone (25 Nov); a column of vars runs by chunks through functions/cbrt.hpp; the copy of this file before the
  ////  edit is in /tmp/chat_d_task1/stan_functions/fixed_width_part_0_copies_of_the_31_files_before_the_edits_25_Nov)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(a.size()))) {
    throw std::domain_error(
        "auto-chunking: cbrt of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
  }
#endif
  return make_callback_var(
      a.val().unaryExpr([](const auto x) { return cbrt(x); }),
      [a](const auto& vi) mutable {
        a.adj().array() += vi.adj().array() / (3.0 * vi.val().array().square());
      });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_cbrt>(a)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_cbrt, false>(
          [](const auto&... nico_a) { return cbrt(nico_a...); }, a);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return cbrt(nico_a...); }(a));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(a)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("cbrt", ncf::elements_of_an_operand(a));
      }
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
