#ifndef STAN_MATH_REV_FUN_LOG1P_EXP_HPP
#define STAN_MATH_REV_FUN_LOG1P_EXP_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
namespace nico {
namespace chunked_functions {
struct log1p_exp_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#include <type_traits>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/inv_logit.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>

namespace stan {
namespace math {

/**
 * Return the log of 1 plus the exponential of the specified
 * variable.
 * @tparam T Arithmetic or a type inheriting from `EigenBase`.
 * @param a The variable.
 */
template <typename T, require_stan_scalar_or_eigen_t<T>* = nullptr>
__attribute__((always_inline)) inline auto log1p_exp(const var_value<T>& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<T, double>::value) {
    if (::nico::chunked_var::scalar_call_reads_a_handle(a, 0.0)) {
      return ::nico::chunked_var::scalar_call_recorded<
          stan::math::var, ::nico::chunked_var::call::of_log1p_exp>(a);
    }
    auto* const avi = a.vi_.plain();
    const double av = avi->val_;
    const double e = std::exp(-std::abs(av));
    const double l1p = std::log1p(e);
    const double out_v = (av >= 0.0) ? (av + l1p) : l1p;
    const double p = (av >= 0.0) ? (1.0 / (1.0 + e)) : (e / (1.0 + e));
    return make_callback_var(out_v, [avi, p](auto& vi) noexcept {
      avi->adj_ += vi.adj_ * p;
    });
  }
  auto nico_body_of_the_call = [&]() {
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (!std::is_arithmetic<T>::value) {
    //// (a var_value matrix bigger than min(50, chunk_size): Stan's own log1p_exp, functions/log1p_exp.hpp, chunk by
    ////  chunk at the calculator's chunk size through the elementwise route
    ////  (functions/elementwise_function_run_by_chunks.hpp), its values and adjoints in the store of the evaluation; the
    ////  old fixed 32-element block with its two whole arena results is gone (25 Nov), copy in
    ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
    if (::nico::chunked_functions::var_matrix_runs_by_chunks(a)) {
      return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<
          ::nico::chunked_functions::log1p_exp_run_by_chunks>(a);
    }
  }
#endif
  auto precomp_inv_logit = to_arena(as_array_or_scalar(inv_logit(a.val())));
  return make_callback_var(
      log1p_exp(a.val()), [a, precomp_inv_logit](auto& vi) mutable {
        as_array_or_scalar(a.adj())
            += as_array_or_scalar(vi.adj()) * precomp_inv_logit;
      });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log1p_exp>(a)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log1p_exp, false>(
          [](const auto&... nico_a) { return log1p_exp(nico_a...); }, a);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log1p_exp(nico_a...); }(a));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
      if constexpr (!is_stan_scalar<T>::value) {
        if (!::nico::chunked_functions::var_matrix_runs_by_chunks(a)) {
          ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log1p_exp", static_cast<long>(a.size()));
        }
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    if constexpr (!is_stan_scalar<T>::value) {
      if (!::nico::chunked_functions::var_matrix_runs_by_chunks(a)) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log1p_exp", static_cast<long>(a.size()));
      }
    }
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan
#endif
