#ifndef STAN_MATH_REV_FUN_INV_PHI_HPP
#define STAN_MATH_REV_FUN_INV_PHI_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/inv_Phi.hpp>
#include <cmath>

namespace stan {
namespace math {

/**
 * The inverse of unit normal cumulative density function.
 *
 * The derivative is the reciprocal of unit normal density function,
 *
 * @param p Probability
 * @return The unit normal inverse cdf evaluated at p
 */
__attribute__((always_inline)) inline stan::math::var inv_Phi(const stan::math::var& p) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(p, 0.0)) {
    return ::nico::chunked_var::scalar_call_recorded<stan::math::var,
        ::nico::chunked_var::call::of_inv_Phi>(p);
  }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  return make_callback_var(inv_Phi(p.val()), [p](auto& vi) mutable {
    const double g = vi.adj();
    if (g == 0.0) {
      return;
    }
    const double vv = vi.val();
    p.adj() += g * SQRT_TWO_PI / std::exp(-0.5 * vv * vv);
  });
#else
  return make_callback_var(inv_Phi(p.val()), [p](auto& vi) mutable {
    p.adj() += vi.adj() * SQRT_TWO_PI / std::exp(-0.5 * vi.val() * vi.val());
  });
#endif
}

/**
 * Return the elementwise inverse of unit normal cumulative density function.
 *
 * @tparam T a `var_value` with inner Eigen type
 * @param p Probability vector
 * @return Elementwise unit normal inverse cdf
 */
template <typename T, require_var_matrix_t<T>* = nullptr>
inline auto inv_Phi(const T& p) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
  //// (a var_value matrix bigger than min(50, chunk_size): Stan's own inv_Phi, functions/inv_Phi.hpp, chunk by chunk
  ////  at the calculator's chunk size through the elementwise route, as rev/fun/acos.hpp; agent 043, 25 Nov)
  if (::nico::chunked_functions::var_matrix_runs_by_chunks(p)) {
    return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<
        ::nico::chunked_functions::inv_Phi_run_by_chunks>(p);
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("inv_Phi", ::nico::chunked_functions::elements_of_an_operand(p));
#endif

  return make_callback_var(inv_Phi(p.val()), [p](auto& vi) mutable {
    p.adj().array() += vi.adj().array() * SQRT_TWO_PI
                       / (-0.5 * vi.val().array().square()).exp();
  });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(p)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_Phi>(p)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_Phi, false>(
          [](const auto&... nico_a) { return inv_Phi(nico_a...); }, p);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(p)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return inv_Phi(nico_a...); }(p));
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
