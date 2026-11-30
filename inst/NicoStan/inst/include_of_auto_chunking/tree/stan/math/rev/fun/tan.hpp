#ifndef STAN_MATH_REV_FUN_TAN_HPP
#define STAN_MATH_REV_FUN_TAN_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/is_inf.hpp>
#include <stan/math/rev/fun/sinh.hpp>
#include <stan/math/rev/fun/tanh.hpp>
#include <stan/math/prim/fun/isinf.hpp>
#include <stan/math/prim/fun/tan.hpp>
#include <cmath>
#include <complex>

namespace stan {
namespace math {

/**
 * Return the tangent of a radian-scaled variable (cmath).
 *
 * The derivative is defined by
 *
 * \f$\frac{d}{dx} \tan x = \sec^2 x\f$.
 *
 * Where we use the trig identity
 *
 * \f$ \tan^2 x + 1 = \sec^2 x\f$.
 *
   \f[
   \mbox{tan}(x) =
   \begin{cases}
     \tan(x) & \mbox{if } -\infty\leq x \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{tan}(x)}{\partial x} =
   \begin{cases}
     \sec^2(x) & \mbox{if } -\infty\leq x\leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]
 *
 * @param a Variable for radians of angle.
 * @return Tangent of variable.
 */
inline var tan(const var& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, 0.0)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_tan>(a, 0.0);
  }
#endif
  return make_callback_var(std::tan(a.val()), [a](const auto& vi) mutable {
#ifdef NICOSTAN_AUTO_CHUNKING
    if (vi.adj() == 0.0) {
      return;
    }
#endif
    a.adj() += vi.adj() * (1.0 + vi.val() * vi.val());
  });
}

/**
 * Return the tangent of a radian-scaled variable (cmath).
 *
 *
 * @tparam Varmat a `var_value` with inner Eigen type
 * @param a Variable for radians of angle.
 * @return Tangent of variable.
 */
template <typename VarMat, require_var_matrix_t<VarMat>* = nullptr>
inline auto tan(const VarMat& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

  //// (the old route of a fixed width of 32 rows, with result stores of every row made inside the call, is removed
  ////  (25 Nov): this var_value matrix runs Stan's own body below; a column of vars runs by chunks through
  ////  NicoStan/auto_chunking_in_var/functions/tan.hpp at the calculator's chunk size; the copy of this file before
  ////  the edit is in /tmp/chat_d_task1/stan_functions/fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
  //// (corrected 25 Nov, no fallback, his rules B03 / G04: a var_value matrix's result is itself a whole container,
  ////  so above min(50, chunk_size) it stops with the error naming it, never Stan's whole-size body during sampling)
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value matrix bigger than min(50, chunk_size): Stan's own tan, functions/tan.hpp, chunk by chunk at the
  ////  calculator's chunk size through the elementwise route (functions/elementwise_function_run_by_chunks.hpp), its
  ////  values and adjoints in the store of the evaluation (numbers_of_the_evaluation), as rev/fun/acosh.hpp does; a
  ////  view of a var_value matrix above that size stops with a named error inside var_matrix_runs_by_chunks)
  if (::nico::chunked_functions::var_matrix_runs_by_chunks(a)) {
    return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<
        ::nico::chunked_functions::tan_run_by_chunks>(a);
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements whilst an
  ////  evaluation runs outside a chunk, B03 / G04)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("tan", static_cast<long>(a.size()));
#endif
  return make_callback_var(a.val().array().tan().matrix(),
                           [a](const auto& vi) mutable {
                             a.adj() += vi.adj().cwiseProduct(
                                 (1.0 + vi.val().array().square()).matrix());
                           });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_tan>(a)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_tan, false>(
          [](const auto&... nico_a) { return tan(nico_a...); }, a);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return tan(nico_a...); }(a));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the tangent of the complex argument.
 *
 * @param[in] z argument
 * @return tangent of the argument
 */
inline std::complex<var> tan(const std::complex<var>& z) {
  return stan::math::internal::complex_tan(z);
}

}  // namespace math
}  // namespace stan
#endif
