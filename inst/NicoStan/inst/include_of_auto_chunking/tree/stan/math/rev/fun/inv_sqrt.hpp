#ifndef STAN_MATH_REV_FUN_INV_SQRT_HPP
#define STAN_MATH_REV_FUN_INV_SQRT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <type_traits>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/to_arena.hpp>
#include <stan/math/rev/fun/inv.hpp>
#include <stan/math/rev/fun/sqrt.hpp>
#include <stan/math/prim/fun/inv_sqrt.hpp>
#include <cmath>

namespace stan {
namespace math {

/**
 * @tparam T Arithmetic or a type inheriting from `EigenBase`.
 *
   \f[
   \mbox{inv\_sqrt}(x) =
   \begin{cases}
     \frac{1}{\sqrt{x}} & \mbox{if } -\infty\leq x \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{inv\_sqrt}(x)}{\partial x} =
   \begin{cases}
     -\frac{1}{2\sqrt{x^3}} & \mbox{if } -\infty\leq x\leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]
 *
 */
template <typename T, require_stan_scalar_or_eigen_t<T>* = nullptr>
inline auto inv_sqrt(const var_value<T>& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<T, double>::value) {
    if (::nico::chunked_var::scalar_call_reads_a_handle(a, 0.0)) {
      return ::nico::chunked_var::scalar_call_recorded<
          stan::math::var, ::nico::chunked_var::call::of_inv_sqrt>(a, 0.0);
    }
  }
  auto nico_body_of_the_call = [&]() {
  //// (a var_value matrix bigger than min(50, chunk_size): Stan's own inv_sqrt, functions/inv_sqrt.hpp, chunk by
  ////  chunk at the calculator's chunk size through the elementwise route, as rev/fun/acos.hpp; agent 043, 25 Nov)
  if constexpr (!std::is_same<T, double>::value) {
    if (::nico::chunked_functions::var_matrix_runs_by_chunks(a)) {
      return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<
          ::nico::chunked_functions::inv_sqrt_run_by_chunks>(a);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("inv_sqrt", ::nico::chunked_functions::elements_of_an_operand(a));
#endif

  auto denom = to_arena(as_array_or_scalar(a.val())
                        * as_array_or_scalar(sqrt(a.val())));
  return make_callback_var(inv_sqrt(a.val()), [a, denom](auto& vi) mutable {
    as_array_or_scalar(a.adj()) -= 0.5 * as_array_or_scalar(vi.adj()) / denom;
  });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_sqrt>(a)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_sqrt, false>(
          [](const auto&... nico_a) { return inv_sqrt(nico_a...); }, a);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return inv_sqrt(nico_a...); }(a));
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
