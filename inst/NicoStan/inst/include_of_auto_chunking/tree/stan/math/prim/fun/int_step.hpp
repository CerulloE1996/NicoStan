#ifndef STAN_MATH_PRIM_FUN_INT_STEP_HPP
#define STAN_MATH_PRIM_FUN_INT_STEP_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
namespace stan {
namespace math {

/**
 * The integer step, or Heaviside, function.
 *
 * For double NaN input, int_step(NaN) returns 0.
 *
 * \f[
     \mbox{int\_step}(x) =
     \begin{cases}
       0 & \mbox{if } x \leq 0 \\
       1 & \mbox{if } x > 0 \\[6pt]
       0 & \mbox{if } x = \textrm{NaN}
     \end{cases}
     \f]
 *
 * @tparam T value type
 * @param[in] y value
 * @return 1 if value is greater than 0 and 0 otherwise
 */
template <typename T>
inline int int_step(const T& y) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> int {
#endif

  return y > 0;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_int_step>(y)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_int_step, false>(
          [](const auto&... nico_a) { return int_step(nico_a...); }, y);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return int_step(nico_a...); }(y));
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
