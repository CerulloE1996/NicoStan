#ifndef STAN_MATH_PRIM_FUN_IDENTITY_MATRIX_HPP
#define STAN_MATH_PRIM_FUN_IDENTITY_MATRIX_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

namespace stan {
namespace math {

/**
 * Return a square identity matrix
 *
 * @param K size of the matrix
 * @return An identity matrix of size K.
 * @throw std::domain_error if K is negative.
 */
template <typename T = Eigen::Matrix<double, -1, -1>, require_eigen_t<T>* = nullptr>
inline auto identity_matrix(int K) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
  //// (cut SB6 (4): the result is K x K, so its count is K * K, Stan's own whole body never above min(50, chunk_size))
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("identity_matrix", static_cast<long>(K) * static_cast<long>(K));
#endif
  check_nonnegative("identity_matrix", "size", K);
  return T::Identity(K, K);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(K)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_identity_matrix>(K)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_identity_matrix, false>(
          [](const auto&... nico_a) { return identity_matrix<T>(nico_a...); }, K);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(K)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return identity_matrix<T>(nico_a...); }(K));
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
