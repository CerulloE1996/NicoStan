#ifndef STAN_MATH_REV_FUN_ACOS_HPP
#define STAN_MATH_REV_FUN_ACOS_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stdexcept>
#endif

#include <stan/math/rev/core.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/fun/abs.hpp>
#include <stan/math/rev/fun/arg.hpp>
#include <stan/math/rev/fun/asin.hpp>
#include <stan/math/rev/fun/is_inf.hpp>
#include <stan/math/rev/fun/is_nan.hpp>
#include <stan/math/rev/fun/polar.hpp>
#include <stan/math/prim/fun/acos.hpp>
#include <cmath>
#include <complex>

namespace stan {
namespace math {

/**
 * Return the principal value of the arc cosine of a variable,
 * in radians (cmath).
 *
 * The derivative is defined by
 *
 * \f$\frac{d}{dx} \arccos x = \frac{-1}{\sqrt{1 - x^2}}\f$.
 *
 *
   \f[
   \mbox{acos}(x) =
   \begin{cases}
     \textrm{NaN} & \mbox{if } x < -1\\
     \arccos(x) & \mbox{if } -1\leq x\leq 1 \\
     \textrm{NaN} & \mbox{if } x > 1\\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{acos}(x)}{\partial x} =
   \begin{cases}
     \textrm{NaN} & \mbox{if } x < -1\\
     \frac{\partial\, \arccos(x)}{\partial x} & \mbox{if } -1\leq x\leq 1 \\
     \textrm{NaN} & \mbox{if } x < -1\\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial \, \arccos(x)}{\partial x} = -\frac{1}{\sqrt{1-x^2}}
   \f]
 *
 * @param x argument
 * @return Arc cosine of variable, in radians.
 */
inline var acos(const var& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(x, 0.0)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_acos>(x, 0.0);
  }
  //// (one element: the stop's own test never stops it, kept so every overload has it; agent 024, 25 Nov)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("acos", 1);
#endif
  return make_callback_var(std::acos(x.val()), [x](const auto& vi) mutable {
    x.adj() -= vi.adj() / std::sqrt(1.0 - (x.val() * x.val()));
  });
}

/**
 * Return the principal value of the arc cosine of a variable,
 * in radians (cmath).
 *
 * @param x a `var_value` with inner Eigen type
 * @return Arc cosine of variable, in radians.
 */
template <typename VarMat, require_var_matrix_t<VarMat>* = nullptr>
inline auto acos(const VarMat& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value matrix bigger than min(50, chunk_size): Stan's own acos, functions/acos.hpp, chunk by chunk at the
  ////  calculator's chunk size through the elementwise route (functions/elementwise_function_run_by_chunks.hpp), its
  ////  values and adjoints in the store of the evaluation, as rev/fun/lambert_w.hpp does; a view of a var_value matrix
  ////  above that size stops with a named error inside var_matrix_runs_by_chunks (agent 024, 25 Nov; the named error
  ////  this replaces said "cannot run by chunks yet")
  if (::nico::chunked_functions::var_matrix_runs_by_chunks(x)) {
    return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<
        ::nico::chunked_functions::acos_run_by_chunks>(x);
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements whilst an
  ////  evaluation runs outside a chunk, B03 / G04; agent 024, 25 Nov)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("acos", static_cast<long>(x.size()));
#endif
  return make_callback_var(
      x.val().array().acos().matrix(), [x](const auto& vi) mutable {
        x.adj().array()
            -= vi.adj().array() / (1.0 - (x.val().array().square())).sqrt();
      });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_acos>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_acos, false>(
          [](const auto&... nico_a) { return acos(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return acos(nico_a...); }(x));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the arc cosine of the complex argument.
 *
 * @param x argument
 * @return arc cosine of the argument
 */
inline std::complex<var> acos(const std::complex<var>& x) {
  return stan::math::internal::complex_acos(x);
}

}  // namespace math
}  // namespace stan
#endif
