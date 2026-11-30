#ifndef STAN_MATH_REV_FUN_TANH_HPP
#define STAN_MATH_REV_FUN_TANH_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/cosh.hpp>
#include <stan/math/rev/fun/exp.hpp>
#include <stan/math/prim/fun/tanh.hpp>
#include <cmath>
#include <complex>

namespace stan {
namespace math {

/**
 * Return the hyperbolic tangent of the specified variable (cmath).
 *
 * The derivative is defined by
 *
 * \f$\frac{d}{dx} \tanh x = \frac{1}{\cosh^2 x}\f$.
 *
 *
   \f[
   \mbox{tanh}(x) =
   \begin{cases}
     \tanh(x) & \mbox{if } -\infty\leq x \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{tanh}(x)}{\partial x} =
   \begin{cases}
     \mbox{sech}^2(x) & \mbox{if } -\infty\leq x\leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]
 *
 * @param a Variable.
 * @return Hyperbolic tangent of variable.
 */
inline var tanh(const var& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, 0.0)) {
    return ::nico::chunked_var::scalar_call_recorded<stan::math::var,
        ::nico::chunked_var::call::of_tanh>(a);
  }
#endif
  return make_callback_var(std::tanh(a.val()), [a](const auto& vi) mutable {
#ifdef NICOSTAN_AUTO_CHUNKING
    if (vi.adj_ == 0.0) {
      return;
    }
#endif
    const auto a_cosh = std::cosh(a.val());
    a.adj() += vi.adj_ / (a_cosh * a_cosh);
  });
}

/**
 * Return the hyperbolic tangent of elements of a
 *
 * @tparam T type of a
 * @param a argument
 * @return elementwise hyperbolic tangent of a
 */
template <typename VarMat, require_var_matrix_t<VarMat>* = nullptr>
inline auto tanh(const VarMat& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

  //// (the old route of a fixed width of 32 rows, with result stores of every row made inside the call, is removed
  ////  (25 Nov): this var_value matrix runs Stan's own body below; a column of vars runs by chunks through
  ////  NicoStan/auto_chunking_in_var/functions/tanh.hpp at the calculator's chunk size; the copy of this file before
  ////  the edit is in /tmp/chat_d_task1/stan_functions/fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
  //// (corrected 25 Nov, no fallback, his rules B03 / G04: a var_value matrix's result is itself a whole container,
  ////  so above min(50, chunk_size) it stops with the error naming it, never Stan's whole-size body during sampling)
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 100, 25 Nov: the stop that said "cannot run by chunks yet" is replaced by the route; kept as a comment)
  // ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
  //     "auto-chunking: tanh of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet",
  //     static_cast<long>(a.size()));
  //// (a var_value matrix bigger than min(50, chunk_size): Stan's own std::tanh and this file's own partial,
  ////  1 / cosh(x)^2 (functions/tanh.hpp), chunk by chunk at the calculator's chunk size through the elementwise route
  ////  of functions/elementwise_function_run_by_chunks.hpp, as rev/fun/acos.hpp)
  if (::nico::chunked_functions::var_matrix_runs_by_chunks(a)) {
    return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<
        ::nico::chunked_functions::tanh_run_by_chunks>(a);
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements whilst an
  ////  evaluation runs outside a chunk, B03 / G04)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("tanh", static_cast<long>(a.size()));
#endif
  return make_callback_var(
      a.val().array().tanh().matrix(), [a](const auto& vi) mutable {
        a.adj().array() += vi.adj_.array() / (a.val().array().cosh().square());
      });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_tanh>(a)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_tanh, false>(
          [](const auto&... nico_a) { return tanh(nico_a...); }, a);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return tanh(nico_a...); }(a));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the hyperbolic tangent of the complex argument.
 *
 * @param[in] z argument
 * @return hyperbolic tangent of the argument
 */
inline std::complex<var> tanh(const std::complex<var>& z) {
  return stan::math::internal::complex_tanh(z);
}

}  // namespace math
}  // namespace stan
#endif
