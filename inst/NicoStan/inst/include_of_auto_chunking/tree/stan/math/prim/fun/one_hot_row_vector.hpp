#ifndef STAN_MATH_PRIM_FUN_ONE_HOT_ROW_VECTOR_HPP
#define STAN_MATH_PRIM_FUN_ONE_HOT_ROW_VECTOR_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/one_hot_row_vector_declared.hpp>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

namespace stan {
namespace math {

/**
 * Return a row vector with 1 in the k-th position and zero elsewhere
 *
 * @param K size of the row vector
 * @param k position of the 1 (indexing from 1)
 * @return A row vector of size K with all elements initialized to zero
 * and a 1 in the k-th position.
 * @throw std::domain_error if K is not positive, or if k is less than 1 or
 * greater than K.
 */
inline Eigen::Matrix<double, 1, -1> one_hot_row_vector(int K, int k) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<double, 1, -1> {
#endif

  static constexpr const char* function = "one_hot_row_vector";
  check_positive(function, "size", K);
  check_bounded(function, "k", k, 1, K);

  Eigen::Matrix<double, 1, -1> ret = Eigen::Matrix<double, 1, -1>::Zero(K);
  ret(k - 1) = 1;
  return ret;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(K), decltype(k)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_one_hot_row_vector>(K, k)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_one_hot_row_vector, false>(
          [](const auto&... nico_a) { return one_hot_row_vector(nico_a...); }, K, k);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(K), decltype(k)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return one_hot_row_vector(nico_a...); }(K, k));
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
