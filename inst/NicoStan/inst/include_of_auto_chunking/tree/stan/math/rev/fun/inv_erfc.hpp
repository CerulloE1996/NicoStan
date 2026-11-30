#ifndef STAN_MATH_REV_FUN_INV_ERFC_HPP
#define STAN_MATH_REV_FUN_INV_ERFC_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#endif

#include <stan/math/rev/core.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/fun/square.hpp>
#include <stan/math/rev/fun/exp.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/inv_erfc.hpp>
#include <cmath>

namespace stan {
namespace math {

/**
 * The inverse complementary error function for variables.
 *
 * The derivative is:
 \f[
    \frac{d}{dx} \left(\mbox{erfc}^{-1}(x)\right) =
      -\frac{\sqrt{\pi}}{2}e^{\mbox{erfc}^{-1}(x)^2}
 \f].
 *
 *
 * @param a The variable.
 * @return Inverse complementary error function applied to the variable.
 */
inline var inv_erfc(const var& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, 0.0)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_inv_erfc>(a, 0.0);
  }
  auto precomp_inv_erfc = inv_erfc(a.val());
  return make_callback_var(
      precomp_inv_erfc, [a, precomp_inv_erfc](auto& vi) mutable {
        const double g = vi.adj();
        if (g == 0.0) {
          return;
        }
        a.adj() -= g * exp(LOG_SQRT_PI - LOG_TWO + square(precomp_inv_erfc));
      });
#else
  auto precomp_inv_erfc = inv_erfc(a.val());
  return make_callback_var(
      precomp_inv_erfc, [a, precomp_inv_erfc](auto& vi) mutable {
        a.adj()
            -= vi.adj() * exp(LOG_SQRT_PI - LOG_TWO + square(precomp_inv_erfc));
      });
#endif
}

template <typename T, require_matrix_t<T>* = nullptr>
inline auto inv_erfc(const var_value<T>& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
  //// (agent 100, 25 Nov: a var_value matrix bigger than min(50, chunk_size): Stan's own inv_erfc and this file's own
  ////  partial, -exp(LOG_SQRT_PI - LOG_TWO + square(inv_erfc(x))) (functions/inv_erfc.hpp), chunk by chunk at the
  ////  calculator's chunk size through the elementwise route of functions/elementwise_function_run_by_chunks.hpp, as
  ////  rev/fun/acos.hpp)
  if (::nico::chunked_functions::var_matrix_runs_by_chunks(a)) {
    return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<
        ::nico::chunked_functions::inv_erfc_run_by_chunks>(a);
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("inv_erfc", ::nico::chunked_functions::elements_of_an_operand(a));
#endif

  auto precomp_inv_erfc = to_arena(inv_erfc(a.val()));
  return make_callback_var(
      precomp_inv_erfc, [a, precomp_inv_erfc](auto& vi) mutable {
        a.adj().array()
            -= vi.adj().array()
               * exp(LOG_SQRT_PI - LOG_TWO + square(precomp_inv_erfc).array());
      });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_erfc>(a)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_erfc, false>(
          [](const auto&... nico_a) { return inv_erfc(nico_a...); }, a);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return inv_erfc(nico_a...); }(a));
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
