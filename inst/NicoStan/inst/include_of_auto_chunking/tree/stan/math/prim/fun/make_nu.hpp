#ifndef STAN_MATH_PRIM_FUN_MAKE_NU_HPP
#define STAN_MATH_PRIM_FUN_MAKE_NU_HPP

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <cstddef>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Return the degrees of freedom for the t distribution that
 * corresponds to the shape parameter in the LKJ distribution.
 *
 * @tparam T scalar type
 * @param eta LKJ distribution parameter in (0, inf)
 * @param K number of variables in correlation matrix
 */
template <typename T>
Eigen::Array<T, -1, 1> make_nu(const T& eta, size_t K) {
  using size_type = index_type_t<Eigen::Matrix<T, -1, 1>>;
#ifdef NICOSTAN_AUTO_CHUNKING
      //// -------------------------------------------------------------------------------------
      //// Materialize LKJ nu array inside single body without deferred array handles
      if constexpr (std::is_same<
                        typename std::decay<T>::type,
                        stan::math::var_value<double>>::value) {
          const size_t total_len = (K >= 2)
                                       ? (K * (K - 1) / 2)
                                       : 0;
          return ::nico::chunked_var::stans_own_body(
              [&]() -> Eigen::Array<stan::math::var, -1, 1> {
                  Eigen::Array<stan::math::var, -1, 1> nu(
                      static_cast<Eigen::Index>(total_len));
                  if (total_len == 0) {
                      return nu;
                  }
                  stan::math::var alpha = eta + 0.5 * (K - 2.0);
                  stan::math::var alpha2 = 2.0 * alpha;
                  for (Eigen::Index j = 0;
                       j < static_cast<Eigen::Index>(K - 1);
                       j++) {
                      nu(j) = alpha2;
                  }
                  Eigen::Index counter = static_cast<Eigen::Index>(K - 1);
                  for (Eigen::Index i = 1;
                       i < static_cast<Eigen::Index>(K - 1);
                       i++) {
                      alpha -= 0.5;
                      alpha2 = 2.0 * alpha;
                      for (Eigen::Index j = i + 1;
                           j < static_cast<Eigen::Index>(K);
                           j++) {
                          nu(counter) = alpha2;
                          counter++;
                      }
                  }
                  return nu;
              });
      }
#endif

  // Best (1978) implies nu = 2 * alpha for the dof in a t
  // distribution that generates a beta variate on (-1, 1)
  Eigen::Array<T, -1, 1> nu(K * (K - 1) / 2);
  T alpha = eta + 0.5 * (K - 2.0);  // from Lewandowski et. al.
  T alpha2 = 2.0 * alpha;
  for (size_type j = 0; j < (K - 1); ++j) {
    nu(j) = alpha2;
  }
  size_t counter = K - 1;
  for (size_type i = 1; i < (K - 1); ++i) {
    alpha -= 0.5;
    alpha2 = 2.0 * alpha;
    for (size_type j = i + 1; j < K; ++j, ++counter) {
      nu(counter) = alpha2;
    }
  }
  return nu;
}

}  // namespace math
}  // namespace stan

#endif
