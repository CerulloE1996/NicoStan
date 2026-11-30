#ifndef STAN_MATH_PRIM_FUN_LOGICAL_NEQ_HPP
#define STAN_MATH_PRIM_FUN_LOGICAL_NEQ_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
namespace stan {
namespace math {

/**
 * Return 1 if the first argument is unequal to the second.
 * Equivalent to <code>x1 != x2</code>.
 *
 * @tparam T1 type of first argument
 * @tparam T2 type of second argument
 * @param x1 first argument
 * @param x2 second argument
 * @return <code>true</code> iff <code>x1 != x2</code>
 */
template <typename T1, typename T2>
inline int logical_neq(const T1 x1, const T2 x2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> int {
#endif

  return x1 != x2;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x1), decltype(x2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_logical_neq>(x1, x2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_logical_neq, false>(
          [](const auto&... nico_a) { return logical_neq(nico_a...); }, x1, x2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x1), decltype(x2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return logical_neq(nico_a...); }(x1, x2));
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
