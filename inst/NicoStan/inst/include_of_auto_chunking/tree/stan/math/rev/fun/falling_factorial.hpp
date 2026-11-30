#ifndef STAN_MATH_REV_FUN_FALLING_FACTORIAL_HPP
#define STAN_MATH_REV_FUN_FALLING_FACTORIAL_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
namespace nico {
namespace chunked_functions {
struct falling_factorial_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/digamma.hpp>
#include <stan/math/prim/fun/falling_factorial.hpp>

namespace stan {
namespace math {

inline var falling_factorial(const var& a, int b) {
  auto digamma_ab = digamma(a.val() + 1) - digamma(a.val() - b + 1);
  return make_callback_var(falling_factorial(a.val(), b),
                           [a, digamma_ab](auto& vi) mutable {
                             a.adj() += vi.adj() * vi.val() * digamma_ab;
                           });
}

template <typename T1, typename T2, require_eigen_t<T1>* = nullptr,
          require_st_integral<T2>* = nullptr>
inline auto falling_factorial(const var_value<T1>& a, const T2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
  //// (a var_value matrix bigger than min(50, chunk_size) with an int: Stan's own falling_factorial,
  ////  functions/falling_factorial.hpp, chunk by chunk at the calculator's chunk size through the elementwise route of
  ////  a pair (functions/elementwise_function_run_by_chunks.hpp), the result's values and adjoints in the store of the
  ////  evaluation, as rev/fun/owens_t.hpp does)
  if (::nico::chunked_functions::var_matrix_pair_runs_by_chunks(a, b)) {
    return ::nico::chunked_functions::var_matrix_elementwise_of_a_pair_by_chunks<
        ::nico::chunked_functions::falling_factorial_run_by_chunks>(a, b);
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("falling_factorial", ::nico::chunked_functions::elements_of_an_operand(a));
#endif

  auto b_map = as_array_or_scalar(b);
  auto digamma_ab = to_arena(digamma(a.val().array() + 1)
                             - digamma(a.val().array() - b_map + 1));
  return make_callback_var(
      falling_factorial(a.val(), b), [a, digamma_ab](auto& vi) mutable {
        a.adj().array() += vi.adj().array() * vi.val().array() * digamma_ab;
      });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_falling_factorial>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_falling_factorial, false>(
          [](const auto&... nico_a) { return falling_factorial(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return falling_factorial(nico_a...); }(a, b));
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
