#ifndef STAN_MATH_REV_FUN_DIGAMMA_HPP
#define STAN_MATH_REV_FUN_DIGAMMA_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
namespace nico {
namespace chunked_functions {
struct digamma_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/trigamma.hpp>
#include <stan/math/prim/fun/digamma.hpp>

namespace stan {
namespace math {

/**
 * Return the derivative of the log gamma function
 * at the specified value.
 *
 * @param[in] a argument
 * @return derivative of log gamma function at argument
 */
inline var digamma(const var& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, 0.0)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_digamma>(a, 0.0);
  }
  return make_callback_var(digamma(a.val()), [a](auto& vi) {
    const double g = vi.adj();
    if (g == 0.0) {
      return;
    }
    a.adj() += g * trigamma(a.val());
  });
#else
  return make_callback_var(digamma(a.val()), [a](auto& vi) {
    a.adj() += vi.adj() * trigamma(a.val());
  });
#endif
}

/**
 * Return the elementwise derivative of the log gamma function
 * at the given input vector
 *
 * @tparam T a `var_value` with inner Eigen type
 * @param[in] a vector
 * @return elementwise derivative of log gamma function
 */
template <typename T, require_var_matrix_t<T>* = nullptr>
inline auto digamma(const T& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value matrix bigger than min(50, chunk_size): Stan's own digamma, functions/digamma.hpp (value digamma,
  ////  partial trigamma, as stock's callback below), chunk by chunk at the calculator's chunk size through the
  ////  elementwise route, as rev/fun/lgamma.hpp:44-55; agent 032, 25 Nov)
  if (::nico::chunked_functions::var_matrix_runs_by_chunks(a)) {
    return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<
        ::nico::chunked_functions::digamma_run_by_chunks>(a);
  }
  auto nico_body_of_the_call = [&]() {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("digamma", ::nico::chunked_functions::elements_of_an_operand(a));
#endif

  return make_callback_var(
      a.val()
          .array()
          .unaryExpr([](auto& x) { return digamma(x); })
          .matrix()
          .eval(),
      [a](auto& vi) mutable {
        a.adj().array()
            += vi.adj().array()
               * a.val().array().unaryExpr([](auto& x) { return trigamma(x); });
      });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_digamma>(a)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_digamma, false>(
          [](const auto&... nico_a) { return digamma(nico_a...); }, a);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return digamma(nico_a...); }(a));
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
