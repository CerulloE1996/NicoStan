#ifndef STAN_MATH_PRIM_FUN_ZEROS_ARRAY_HPP
#define STAN_MATH_PRIM_FUN_ZEROS_ARRAY_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/err.hpp>
#include <vector>

namespace stan {
namespace math {

/**
 * Return an array of zeros.
 *
 * @param K size of the array
 * @return an array of size K with all elements initialized to 0.
 * @throw std::domain_error if K is negative.
 */
inline std::vector<double> zeros_array(int K) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::vector<double> {
#endif

  check_nonnegative("zeros_array", "size", K);
  return std::vector<double>(K, 0);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(K)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_zeros_array>(K)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_zeros_array, false>(
          [](const auto&... nico_a) { return zeros_array(nico_a...); }, K);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(K)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return zeros_array(nico_a...); }(K));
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
