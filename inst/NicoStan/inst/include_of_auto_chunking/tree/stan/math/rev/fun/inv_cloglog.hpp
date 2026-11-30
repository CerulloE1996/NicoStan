#ifndef STAN_MATH_REV_FUN_INV_CLOGLOG_HPP
#define STAN_MATH_REV_FUN_INV_CLOGLOG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <type_traits>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/exp.hpp>
#include <stan/math/prim/fun/inv_cloglog.hpp>
#include <cmath>

namespace stan {
namespace math {

/**
 * Return the inverse complementary log-log function applied
 * specified variable (stan).
 *
 * See inv_cloglog() for the double-based version.
 *
 * The derivative is given by
 *
 * \f$\frac{d}{dx} \mbox{cloglog}^{-1}(x) = \exp (x - \exp (x))\f$.
 *
 * @tparam T Arithmetic or a type inheriting from `EigenBase`.
 * @param a Variable argument.
 * @return The inverse complementary log-log of the specified
 * argument.
 */
template <typename T, require_stan_scalar_or_eigen_t<T>* = nullptr>
inline auto inv_cloglog(const var_value<T>& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<T, double>::value) {
    if (::nico::chunked_var::scalar_call_reads_a_handle(a, 0.0)) {
      return ::nico::chunked_var::scalar_call_recorded<
          stan::math::var, ::nico::chunked_var::call::of_inv_cloglog>(a, 0.0);
    }
  }
  auto nico_body_of_the_call = [&]() {
  //// (agent 100, 25 Nov: a var_value matrix bigger than min(50, chunk_size): Stan's own inv_cloglog and this file's
  ////  own partial, exp(x - exp(x)) (functions/inv_cloglog.hpp), chunk by chunk at the calculator's chunk size through
  ////  the elementwise route of functions/elementwise_function_run_by_chunks.hpp, as rev/fun/acos.hpp)
  if constexpr (is_eigen<T>::value) {
    if (::nico::chunked_functions::var_matrix_runs_by_chunks(a)) {
      return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<
          ::nico::chunked_functions::inv_cloglog_run_by_chunks>(a);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("inv_cloglog", ::nico::chunked_functions::elements_of_an_operand(a));
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_arithmetic<T>::value) {
    return make_callback_var(inv_cloglog(a.val()), [a](auto& vi) mutable {
      const double g = vi.adj();
      if (g == 0.0) {
        return;
      }
      const double av = a.val();
      a.adj() += g * std::exp(av - std::exp(av));
    });
  }
#endif
  auto precomp_exp = to_arena(as_array_or_scalar(exp(a.val() - exp(a.val()))));
  return make_callback_var(inv_cloglog(a.val()),
                           [a, precomp_exp](auto& vi) mutable {
                             as_array_or_scalar(a.adj())
                                 += as_array_or_scalar(vi.adj()) * precomp_exp;
                           });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_cloglog>(a)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_cloglog, false>(
          [](const auto&... nico_a) { return inv_cloglog(nico_a...); }, a);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return inv_cloglog(nico_a...); }(a));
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
