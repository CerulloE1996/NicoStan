#ifndef STAN_MATH_PRIM_FUN_ONE_HOT_INT_ARRAY_HPP
#define STAN_MATH_PRIM_FUN_ONE_HOT_INT_ARRAY_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/one_hot_int_array_declared.hpp>
#endif

#include <stan/math/prim/err.hpp>
#include <vector>

namespace stan {
namespace math {

/**
 * Return an integer array with 1 in the k-th position and zero elsewhere.
 *
 * @param K size of the array
 * @param k position of the 1 (indexing from 1)
 * @return An integer array of size K with all elements initialized to zero
 * and a 1 in the k-th position.
 * @throw std::domain_error if K is not positive, or if k is less than 1 or
 * greater than K.
 */
inline std::vector<int> one_hot_int_array(int K, int k) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::vector<int> {
#endif

  static constexpr const char* function = "one_hot_int_array";
  check_positive(function, "size", K);
  check_bounded(function, "k", k, 1, K);

  std::vector<int> v(K, 0);
  v[k - 1] = 1;
  return v;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(K), decltype(k)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_one_hot_int_array>(K, k)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_one_hot_int_array, false>(
          [](const auto&... nico_a) { return one_hot_int_array(nico_a...); }, K, k);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(K), decltype(k)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return one_hot_int_array(nico_a...); }(K, k));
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
