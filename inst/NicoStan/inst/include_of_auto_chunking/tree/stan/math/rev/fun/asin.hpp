#ifndef STAN_MATH_REV_FUN_ASIN_HPP
#define STAN_MATH_REV_FUN_ASIN_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stdexcept>
namespace nico {
namespace chunked_functions {
struct asin_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/rev/core.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/fun/abs.hpp>
#include <stan/math/rev/fun/asinh.hpp>
#include <stan/math/rev/fun/value_of_rec.hpp>
#include <stan/math/prim/fun/asin.hpp>
#include <cmath>
#include <complex>

namespace stan {
namespace math {

/**
 * Return the principal value of the arc sine, in radians, of the
 * specified variable (cmath).
 *
 * The derivative is defined by
 *
 * \f$\frac{d}{dx} \arcsin x = \frac{1}{\sqrt{1 - x^2}}\f$.
 *
 *
   \f[
   \mbox{asin}(x) =
   \begin{cases}
     \textrm{NaN} & \mbox{if } x < -1\\
     \arcsin(x) & \mbox{if } -1\leq x\leq 1 \\
     \textrm{NaN} & \mbox{if } x > 1\\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{asin}(x)}{\partial x} =
   \begin{cases}
     \textrm{NaN} & \mbox{if } x < -1\\
     \frac{\partial\, \arcsin(x)}{\partial x} & \mbox{if } -1\leq x\leq 1 \\
     \textrm{NaN} & \mbox{if } x < -1\\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial \, \arcsin(x)}{\partial x} = \frac{1}{\sqrt{1-x^2}}
   \f]
 *
 * @param x Variable in range [-1, 1].
 * @return Arc sine of variable, in radians.
 */
inline var asin(const var& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(x, 0.0)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_asin>(x, 0.0);
  }
#endif
  return make_callback_var(std::asin(x.val()), [x](const auto& vi) mutable {
#ifdef NICOSTAN_AUTO_CHUNKING
    if (vi.adj() == 0.0) {
      return;
    }
#endif
    x.adj() += vi.adj() / std::sqrt(1.0 - (x.val() * x.val()));
  });
}

/**
 * Return the principal value of the arc sine, in radians, of the
 * specified variable (cmath).
 *
 * @tparam Varmat a `var_value` with inner Eigen type
 * @param x Variable with cells in range [-1, 1].
 * @return Arc sine of variable, in radians.
 */
template <typename VarMat, require_var_matrix_t<VarMat>* = nullptr>
inline auto asin(const VarMat& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value matrix's result is itself a whole container: above min(50, chunk_size) a named error, never Stan's
  ////  whole-size body during sampling, his rules B03 / G04; the old fixed 32-row block with its two whole arena results
  ////  is gone (25 Nov); a column of vars runs by chunks through functions/asin.hpp; the copy of this file before the
  ////  edit is in /tmp/chat_d_task1/stan_functions/fixed_width_part_0_copies_of_the_31_files_before_the_edits_25_Nov)
  //// (25 Nov, agent 025: the named error below is replaced by the chunked route, as rev/fun/lgamma.hpp:51-54 does:
  ////  Stan's own asin of functions/asin.hpp chunk by chunk through var_matrix_elementwise_by_chunks
  ////  (functions/elementwise_function_run_by_chunks.hpp), its values and adjoints in the store of the evaluation)
  //// if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))) {
  ////   throw std::domain_error(
  ////       "auto-chunking: asin of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
  //// }
  if (::nico::chunked_functions::var_matrix_runs_by_chunks(x)) {
    return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<
        ::nico::chunked_functions::asin_run_by_chunks>(x);
  }
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("asin", static_cast<long>(x.size()));
#endif
  return make_callback_var(
      x.val().array().asin().matrix(), [x](const auto& vi) mutable {
        x.adj().array()
            += vi.adj().array() / (1.0 - (x.val().array().square())).sqrt();
      });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_asin>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_asin, false>(
          [](const auto&... nico_a) { return asin(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return asin(nico_a...); }(x));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the arc sine of the complex argument.
 *
 * @param[in] z argument
 * @return arc sine of the argument
 */
inline std::complex<var> asin(const std::complex<var>& z) {
  return stan::math::internal::complex_asin(z);
}

}  // namespace math
}  // namespace stan
#endif
