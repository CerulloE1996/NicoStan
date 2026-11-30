#ifndef STAN_MATH_PRIM_FUN_LOGICAL_AND_HPP
#define STAN_MATH_PRIM_FUN_LOGICAL_AND_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
namespace stan {
namespace math {

/**
 * The logical and function which returns 1 if both arguments
 * are unequal to zero and 0 otherwise.
 * Equivalent
 * to <code>x1 != 0 && x2 != 0</code>.
 *
   \f[
   \mbox{operator\&\&}(x, y) =
   \begin{cases}
     0 & \mbox{if } x = 0 \textrm{ or } y=0 \\
     1 & \mbox{if } x, y \neq 0 \\[6pt]
     1 & \mbox{if } x = \textrm{NaN or } y = \textrm{NaN}
   \end{cases}
   \f]
 *
 * @tparam T1 type of first argument
 * @tparam T2 type of second argument
 * @param x1 first argument
 * @param x2 second argument
 * @return <code>true</code> if both x1 and x2 are not equal to 0.
 */
template <typename T1, typename T2>
inline int logical_and(const T1 x1, const T2 x2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> int {
#endif

  return (x1 != 0) && (x2 != 0);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x1), decltype(x2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_logical_and>(x1, x2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_logical_and, false>(
          [](const auto&... nico_a) { return logical_and(nico_a...); }, x1, x2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x1), decltype(x2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return logical_and(nico_a...); }(x1, x2));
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
