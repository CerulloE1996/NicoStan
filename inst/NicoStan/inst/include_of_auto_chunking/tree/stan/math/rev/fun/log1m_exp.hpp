#ifndef STAN_MATH_REV_FUN_LOG1M_EXP_HPP
#define STAN_MATH_REV_FUN_LOG1M_EXP_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
namespace nico {
namespace chunked_functions {
struct log1m_exp_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/expm1.hpp>
#include <stan/math/prim/fun/log1m_exp.hpp>

namespace stan {
namespace math {

/**
 * Return the log of 1 minus the exponential of the specified
 * variable.
 *
 * <p>The derivative of <code>log(1 - exp(x))</code> with respect
 * to <code>x</code> is <code>-1 / expm1(-x)</code>.
 *
 * @tparam T Arithmetic or a type inheriting from `EigenBase`.
 * @param[in] x Argument.
 * @return Natural logarithm of one minus the exponential of the
 * argument.
 */
template <typename T, require_stan_scalar_or_eigen_t<T>* = nullptr>
inline auto log1m_exp(const var_value<T>& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<T, double>::value) {
    if (::nico::chunked_var::scalar_call_reads_a_handle(x, 0.0)) {
      return ::nico::chunked_var::scalar_call_recorded<stan::math::var,
          ::nico::chunked_var::call::of_log1m_exp>(x);
    }
    auto* const xvi = x.vi_.plain();
    const double xv = xvi->val_;
    double out_v = 0.0;
    double d = 0.0;
    if (xv < -0.693147) {
      const double e = std::exp(xv);
      out_v = std::log1p(-e);
      d = -e / (1.0 - e);
    } else if (xv < 0.0) {
      const double em1 = std::expm1(xv);
      out_v = std::log(-em1);
      d = (1.0 + em1) / em1;
    } else {
      out_v = stan::math::log1m_exp(xv);
      d = -1.0 / std::expm1(-xv);
    }
    return make_callback_var(out_v, [xvi, d](auto& vi) noexcept {
      xvi->adj_ += vi.adj_ * d;
    });
  }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (!is_stan_scalar<T>::value) {
    //// (a var_value matrix bigger than min(50, chunk_size): Stan's own log1m_exp, functions/log1m_exp.hpp, chunk by
    ////  chunk at the calculator's chunk size through the elementwise route
    ////  (functions/elementwise_function_run_by_chunks.hpp), its values and adjoints in the store of the evaluation; the
    ////  old fixed 32-element block with its two whole arena results is gone (25 Nov), copy in
    ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
    if (::nico::chunked_functions::var_matrix_runs_by_chunks(x)) {
      return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<
          ::nico::chunked_functions::log1m_exp_run_by_chunks>(x);
    }
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log1m_exp", ::nico::chunked_functions::elements_of_an_operand(x));
  }
#endif
  return make_callback_var(log1m_exp(x.val()), [x](auto& vi) mutable {
    as_array_or_scalar(x.adj())
        -= as_array_or_scalar(vi.adj()) / as_array_or_scalar(expm1(-x.val()));
  });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log1m_exp>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log1m_exp, false>(
          [](const auto&... nico_a) { return log1m_exp(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log1m_exp(nico_a...); }(x));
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
