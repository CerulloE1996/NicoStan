#ifndef STAN_MATH_PRIM_FUN_IF_ELSE_HPP
#define STAN_MATH_PRIM_FUN_IF_ELSE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>

namespace stan {
namespace math {

/**
 * Return the second argument if the first argument is true
 * and otherwise return the second argument.
 *
 * <p>This is just a convenience method to provide a function
 * with the same behavior as the built-in ternary operator.
 * In general, this function behaves as if defined by
 *
 * <p><code>if_else(c, y1, y0) = c ? y1 : y0</code>.
 *
 * @tparam T_true type of the true argument
 * @tparam T_false type of the false argument
 * @param c Boolean condition value.
 * @param y_true Value to return if condition is true.
 * @param y_false Value to return if condition is false.
 */
template <typename T_true, typename T_false>
inline return_type_t<T_true, T_false> if_else(const bool c, const T_true y_true,
                                              const T_false y_false) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T_true, T_false> {
#endif
  return c ? y_true : y_false;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(c), decltype(y_true), decltype(y_false)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_if_else>(c, y_true, y_false)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_if_else, false>(
          [](const auto&... nico_a) { return if_else(nico_a...); }, c, y_true, y_false);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(c), decltype(y_true), decltype(y_false)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return if_else(nico_a...); }(c, y_true, y_false));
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
