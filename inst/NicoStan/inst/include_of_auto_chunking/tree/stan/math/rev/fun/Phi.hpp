#ifndef STAN_MATH_REV_FUN_PHI_HPP
#define STAN_MATH_REV_FUN_PHI_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
namespace nico {
namespace chunked_functions {
struct Phi_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/fun/Phi.hpp>
#include <cmath>

namespace stan {
namespace math {

/**
 * The unit normal cumulative density function for variables (stan).
 *
 * See Phi() for the double-based version.
 *
 * The derivative is the unit normal density function,
 *
 * \f$\frac{d}{dx} \Phi(x) = \mbox{\sf Norm}(x|0, 1) = \frac{1}{\sqrt{2\pi}}
 \exp(-\frac{1}{2} x^2)\f$.
 *
 *
   \f[
   \mbox{Phi}(x) =
   \begin{cases}
     0 & \mbox{if } x < -37.5 \\
     \Phi(x) & \mbox{if } -37.5 \leq x \leq 8.25 \\
     1 & \mbox{if } x > 8.25 \\[6pt]
     \textrm{error} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{Phi}(x)}{\partial x} =
   \begin{cases}
     0 & \mbox{if } x < -27.5 \\
     \frac{\partial\, \Phi(x)}{\partial x} & \mbox{if } -27.5 \leq x \leq 27.5
 \\ 0 & \mbox{if } x > 27.5 \\[6pt] \textrm{error} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \Phi(x) = \frac{1}{\sqrt{2\pi}} \int_{0}^{x} e^{-t^2/2} dt
   \f]

   \f[
   \frac{\partial \, \Phi(x)}{\partial x} = \frac{e^{-x^2/2}}{\sqrt{2\pi}}
   \f]
 *
 * @param a Variable argument.
 * @return The unit normal cdf evaluated at the specified argument.
 */
__attribute__((always_inline)) inline stan::math::var Phi(const stan::math::var& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, 0.0)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_Phi>(a);
  }
  auto* const avi = a.vi_.plain();
  return make_callback_var(Phi(avi->val_), [avi](auto& vi) noexcept {
    if (vi.adj_ == 0.0) {
      return;
    }
    const double av = avi->val_;
    avi->adj_ += vi.adj_ * INV_SQRT_TWO_PI * std::exp(-0.5 * av * av);
  });
#else
  return make_callback_var(Phi(a.val()), [a](auto& vi) mutable {
    a.adj() += vi.adj() * INV_SQRT_TWO_PI * std::exp(-0.5 * a.val() * a.val());
  });
#endif
}

/**
 * Elementwise unit normal cumulative density function for varmat types.
 *
 * @tparam T a `var_value` with inner Eigen type
 * @param a input
 * @return The vectorized unit normal cdf
 */
template <typename T, require_var_matrix_t<T>* = nullptr>
inline auto Phi(const T& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value matrix bigger than min(50, chunk_size): Stan's own Phi, functions/Phi.hpp, chunk by chunk at the
  ////  calculator's chunk size through the elementwise route (functions/elementwise_function_run_by_chunks.hpp), its
  ////  values and adjoints in the store of the evaluation; the old fixed 32-element block with its two whole arena
  ////  results is gone (25 Nov), copy in /tmp/chat_d_task1/stan_functions/
  ////  fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  if (::nico::chunked_functions::var_matrix_runs_by_chunks(a)) {
    return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<
        ::nico::chunked_functions::Phi_run_by_chunks>(a);
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("Phi", static_cast<long>(a.size()));
#endif
  return make_callback_var(Phi(a.val()), [a](auto& vi) mutable {
    a.adj().array() += vi.adj().array() * INV_SQRT_TWO_PI
                       * (-0.5 * a.val().array().square()).exp();
  });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_Phi>(a)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_Phi, false>(
          [](const auto&... nico_a) { return Phi(nico_a...); }, a);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return Phi(nico_a...); }(a));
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
