#ifndef STAN_MATH_REV_FUN_ERF_HPP
#define STAN_MATH_REV_FUN_ERF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/erf.hpp>
#include <cmath>

namespace stan {
namespace math {

/**
 * The error function for variables (C99).
 *
 * The derivative is
 *
 * \f$\frac{d}{dx} \mbox{erf}(x) = \frac{2}{\sqrt{\pi}} \exp(-x^2)\f$.
 *
 *
   \f[
   \mbox{erf}(x) =
   \begin{cases}
     \operatorname{erf}(x) & \mbox{if } -\infty\leq x \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{erf}(x)}{\partial x} =
   \begin{cases}
     \frac{\partial\, \operatorname{erf}(x)}{\partial x} & \mbox{if }
 -\infty\leq x\leq \infty \\[6pt] \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \operatorname{erf}(x)=\frac{2}{\sqrt{\pi}}\int_0^x e^{-t^2}dt
   \f]

   \f[
   \frac{\partial \, \operatorname{erf}(x)}{\partial x} = \frac{2}{\sqrt{\pi}}
 e^{-x^2} \f]
 *
 * @param a The variable.
 * @return Error function applied to the variable.
 */
inline var erf(const var& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, 0.0)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_erf>(a, 0.0);
  }
  return make_callback_var(erf(a.val()), [a](auto& vi) mutable {
    const double g = vi.adj();
    if (g == 0.0) {
      return;
    }
    const double av = a.val();
    a.adj() += g * TWO_OVER_SQRT_PI * std::exp(-av * av);
  });
#else
  auto precomp_erf = TWO_OVER_SQRT_PI * std::exp(-a.val() * a.val());
  return make_callback_var(erf(a.val()), [a, precomp_erf](auto& vi) mutable {
    a.adj() += vi.adj() * precomp_erf;
  });
#endif
}

template <typename T, require_matrix_t<T>* = nullptr>
inline auto erf(const var_value<T>& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
  //// (agent 100, 25 Nov: a var_value matrix bigger than min(50, chunk_size): Stan's own erf and its own partial of
  ////  this file, TWO_OVER_SQRT_PI * exp(-x^2) (functions/erf.hpp), chunk by chunk at the calculator's chunk size
  ////  through the elementwise route of functions/elementwise_function_run_by_chunks.hpp, as rev/fun/acos.hpp)
  if (::nico::chunked_functions::var_matrix_runs_by_chunks(a)) {
    return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<
        ::nico::chunked_functions::erf_run_by_chunks>(a);
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("erf", ::nico::chunked_functions::elements_of_an_operand(a));
#endif

  auto precomp_erf
      = to_arena(TWO_OVER_SQRT_PI * (-a.val().array().square()).exp());
  return make_callback_var(erf(a.val()), [a, precomp_erf](auto& vi) mutable {
    a.adj().array() += vi.adj().array() * precomp_erf;
  });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_erf>(a)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_erf, false>(
          [](const auto&... nico_a) { return erf(nico_a...); }, a);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return erf(nico_a...); }(a));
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
