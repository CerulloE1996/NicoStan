#ifndef STAN_MATH_REV_FUN_TGAMMA_HPP
#define STAN_MATH_REV_FUN_TGAMMA_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/digamma.hpp>
#include <stan/math/prim/fun/tgamma.hpp>

namespace stan {
namespace math {

/**
 * Return the Gamma function applied to the specified variable (C99).
 *
 * The derivative with respect to the argument is
 *
 * \f$\frac{d}{dx} \Gamma(x) = \Gamma(x) \Psi^{(0)}(x)\f$
 *
 * where \f$\Psi^{(0)}(x)\f$ is the digamma function.
 *
   \f[
   \mbox{tgamma}(x) =
   \begin{cases}
     \textrm{error} & \mbox{if } x\in \{\dots, -3, -2, -1, 0\}\\
     \Gamma(x) & \mbox{if } x\not\in \{\dots, -3, -2, -1, 0\}\\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{tgamma}(x)}{\partial x} =
   \begin{cases}
     \textrm{error} & \mbox{if } x\in \{\dots, -3, -2, -1, 0\}\\
     \frac{\partial\, \Gamma(x)}{\partial x} & \mbox{if } x\not\in \{\dots, -3,
 -2, -1, 0\}\\[6pt] \textrm{NaN} & \mbox{if } x = \textrm{NaN} \end{cases} \f]

   \f[
   \Gamma(x)=\int_0^{\infty} u^{x - 1} \exp(-u) \, du
   \f]

   \f[
   \frac{\partial \, \Gamma(x)}{\partial x} = \Gamma(x)\Psi(x)
   \f]
 *
 * @param a Argument to function.
 * @return The Gamma function applied to the specified argument.
 */
inline var tgamma(const var& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, 0.0)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_tgamma>(a, 0.0);
  }
  return make_callback_var(tgamma(a.val()), [a](auto& vi) mutable {
    const double g = vi.adj();
    if (g == 0.0) {
      return;
    }
    a.adj() += g * vi.val() * digamma(a.val());
  });
#else
  return make_callback_var(tgamma(a.val()), [a](auto& vi) mutable {
    a.adj() += vi.adj() * vi.val() * digamma(a.val());
  });
#endif
}

/**
 * Return elementwise gamma function
 *
 * @tparam T a `var_value` with inner Eigen type
 * @param a input
 * @return elementwise gamma
 */
template <typename T, require_var_matrix_t<T>* = nullptr>
inline auto tgamma(const T& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

  //// (the old route of a fixed width of 32 rows, with result stores of every row made inside the call, is removed
  ////  (25 Nov): this var_value matrix runs Stan's own body below; a column of vars runs by chunks through
  ////  NicoStan/auto_chunking_in_var/functions/tgamma.hpp at the calculator's chunk size; the copy of this file before
  ////  the edit is in /tmp/chat_d_task1/stan_functions/fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
  //// (corrected 25 Nov, no fallback, his rules B03 / G04: a var_value matrix's result is itself a whole container,
  ////  so above min(50, chunk_size) it stops with the error naming it, never Stan's whole-size body during sampling)
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 100, 25 Nov: the stop that said "cannot run by chunks yet" is replaced by the route; kept as a comment)
  // ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
  //     "auto-chunking: tgamma of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet",
  //     static_cast<long>(a.size()));
  //// (a var_value matrix bigger than min(50, chunk_size): Stan's own double tgamma and this file's own partial,
  ////  vi.val() * digamma(a.val()) (functions/tgamma.hpp), chunk by chunk at the calculator's chunk size through the
  ////  elementwise route of functions/elementwise_function_run_by_chunks.hpp, as rev/fun/acos.hpp)
  if (::nico::chunked_functions::var_matrix_runs_by_chunks(a)) {
    return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<
        ::nico::chunked_functions::tgamma_run_by_chunks>(a);
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements whilst an
  ////  evaluation runs outside a chunk, B03 / G04)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("tgamma", static_cast<long>(a.size()));
#endif
  return make_callback_var(tgamma(a.val()), [a](auto& vi) mutable {
    a.adj().array()
        += vi.adj().array() * vi.val().array() * digamma(a.val()).array();
  });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_tgamma>(a)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_tgamma, false>(
          [](const auto&... nico_a) { return tgamma(nico_a...); }, a);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return tgamma(nico_a...); }(a));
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
