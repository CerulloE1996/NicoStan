#ifndef STAN_MATH_REV_FUN_LOG2_HPP
#define STAN_MATH_REV_FUN_LOG2_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
namespace nico {
namespace chunked_functions {
struct log2_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#include <cmath>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/log2.hpp>

namespace stan {
namespace math {

/**
 * Returns the base 2 logarithm of the specified variable (C99).
 *
 * See log2() for the double-based version.
 *
 * The derivative is
 *
 * \f$\frac{d}{dx} \log_2 x = \frac{1}{x \log 2}\f$.
 *
   \f[
   \mbox{log2}(x) =
   \begin{cases}
     \textrm{NaN} & \mbox{if } x < 0 \\
     \log_2(x) & \mbox{if } x\geq 0 \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{log2}(x)}{\partial x} =
   \begin{cases}
     \textrm{NaN} & \mbox{if } x < 0 \\
     \frac{1}{x\ln2} & \mbox{if } x\geq 0 \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]
 *
 * @tparam T Arithmetic or a type inheriting from `EigenBase`.
 * @param a The variable.
 * @return Base 2 logarithm of the variable.
 */
template <typename T, require_stan_scalar_or_eigen_t<T>* = nullptr>
inline auto log2(const var_value<T>& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<T, double>::value) {
    if (::nico::chunked_var::scalar_call_reads_a_handle(a, 0.0)) {
      return ::nico::chunked_var::scalar_call_recorded<
          stan::math::var, ::nico::chunked_var::call::of_log2>(a, 0.0);
    }
  }
  auto nico_body_of_the_call = [&]() {
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (!is_stan_scalar<T>::value) {
    //// (a var_value matrix bigger than min(50, chunk_size): Stan's own log2, functions/log2.hpp, chunk by chunk at the
    ////  calculator's chunk size through the elementwise route (functions/elementwise_function_run_by_chunks.hpp), its
    ////  values and adjoints in the store of the evaluation; the old fixed 32-element block with its two whole arena
    ////  results is gone (25 Nov), copy in /tmp/chat_d_task1/stan_functions/
    ////  fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
    if (::nico::chunked_functions::var_matrix_runs_by_chunks(a)) {
      return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<
          ::nico::chunked_functions::log2_run_by_chunks>(a);
    }
  }
#endif
  return make_callback_var(log2(a.val()), [a](auto& vi) mutable {
    as_array_or_scalar(a.adj()) += as_array_or_scalar(vi.adj())
                                   / (LOG_TWO * as_array_or_scalar(a.val()));
  });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log2>(a)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log2, false>(
          [](const auto&... nico_a) { return log2(nico_a...); }, a);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log2(nico_a...); }(a));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
      if constexpr (!is_stan_scalar<T>::value) {
        if (!::nico::chunked_functions::var_matrix_runs_by_chunks(a)) {
          ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log2", static_cast<long>(a.size()));
        }
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    if constexpr (!is_stan_scalar<T>::value) {
      if (!::nico::chunked_functions::var_matrix_runs_by_chunks(a)) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log2", static_cast<long>(a.size()));
      }
    }
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan
#endif
