#ifndef STAN_MATH_PRIM_FUN_UNIFORM_SIMPLEX_HPP
#define STAN_MATH_PRIM_FUN_UNIFORM_SIMPLEX_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

namespace stan {
namespace math {

/**
 * Return a uniform simplex of size K
 *
 * @param K size of the simplex
 * @return A vector of size K with all elements initialized to 1 / K,
 * so that their sum is equal to 1.
 * @throw std::domain_error if K is not positive.
 */
inline auto uniform_simplex(int K) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

  check_positive("uniform_simplex", "size", K);
  return Eigen::Matrix<double, -1, 1>::Constant(K, 1.0 / K);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (!::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(K)>::value) {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  } else {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_uniform_simplex>(K)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_uniform_simplex, false>(
          [](const auto&... nico_a) { return uniform_simplex(nico_a...); }, K);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(K)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return uniform_simplex(nico_a...); }(K));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
