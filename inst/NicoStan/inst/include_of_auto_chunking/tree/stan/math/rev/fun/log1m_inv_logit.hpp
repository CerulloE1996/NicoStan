#ifndef STAN_MATH_REV_FUN_LOG1M_INV_LOGIT_HPP
#define STAN_MATH_REV_FUN_LOG1M_INV_LOGIT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
namespace nico {
namespace chunked_functions {
struct log1m_inv_logit_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#include <type_traits>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/fun/inv_logit.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/fun/log1m_inv_logit.hpp>

namespace stan {
namespace math {

/**
 * Return the natural logarithm of one minus the inverse logit of
 * the specified argument.
 *
 * @tparam T Arithmetic or a type inheriting from `EigenBase`.
 * @param u argument
 * @return log of one minus the inverse logit of the argument
 */
template <typename T, require_stan_scalar_or_eigen_t<T>* = nullptr>
inline auto log1m_inv_logit(const var_value<T>& u) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<T, double>::value) {
    if (::nico::chunked_var::scalar_call_reads_a_handle(u, 0.0)) {
      return ::nico::chunked_var::scalar_call_recorded<stan::math::var,
          ::nico::chunked_var::call::of_log1m_inv_logit>(u);
    }
    auto* const uvi = u.vi_.plain();
    const double uv = uvi->val_;
    const double e = std::exp(-std::abs(uv));
    const double l1p = std::log1p(e);
    const double out_v = (uv >= 0.0) ? (-uv - l1p) : (-l1p);
    const double d = (uv >= 0.0) ? (-1.0 / (1.0 + e)) : (-e / (1.0 + e));
    return make_callback_var(out_v, [uvi, d](auto& vi) noexcept {
      uvi->adj_ += vi.adj_ * d;
    });
  }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (!std::is_arithmetic<T>::value) {
    //// (a var_value matrix bigger than min(50, chunk_size): Stan's own log1m_inv_logit, functions/log1m_inv_logit.hpp,
    ////  chunk by chunk at the calculator's chunk size through the elementwise route
    ////  (functions/elementwise_function_run_by_chunks.hpp), its values and adjoints in the store of the evaluation; the
    ////  old fixed 32-element block with its two whole arena results is gone (25 Nov), copy in
    ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
    if (::nico::chunked_functions::var_matrix_runs_by_chunks(u)) {
      return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<
          ::nico::chunked_functions::log1m_inv_logit_run_by_chunks>(u);
    }
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log1m_inv_logit", ::nico::chunked_functions::elements_of_an_operand(u));
  }
#endif
  auto precomp_inv_logit = to_arena(as_array_or_scalar(-inv_logit(u.val())));
  return make_callback_var(
      log1m_inv_logit(u.val()), [u, precomp_inv_logit](auto& vi) mutable {
        as_array_or_scalar(u.adj())
            += as_array_or_scalar(vi.adj()) * precomp_inv_logit;
      });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(u)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log1m_inv_logit>(u)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log1m_inv_logit, false>(
          [](const auto&... nico_a) { return log1m_inv_logit(nico_a...); }, u);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(u)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log1m_inv_logit(nico_a...); }(u));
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
