#ifndef STAN_MATH_PRIM_FUN_MATRIX_EXP_2X2_HPP
#define STAN_MATH_PRIM_FUN_MATRIX_EXP_2X2_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif
#include <stan/math/prim/fun/cosh.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/sinh.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <stan/math/prim/fun/square.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/inv.hpp>
#include <type_traits>
#endif
#include <cmath>

namespace stan {
namespace math {

/**
 * Return the matrix exponential of a 2x2 matrix. Reference for
 * algorithm: http://mathworld.wolfram.com/MatrixExponential.html
 * Note: algorithm only works if delta > 0;
 *
 * @tparam EigMat type of the matrix
 * @param[in] A 2x2 matrix to exponentiate.
 * @return Matrix exponential of A.
 */
template <typename EigMat, require_eigen_t<EigMat>* = nullptr>
Eigen::Matrix<value_type_t<EigMat>, -1, -1>
matrix_exp_2x2(const EigMat& A) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<value_type_t<EigMat>, stan::math::var_value<double>>::value) {
    using T = value_type_t<EigMat>;
    const T a = A(0, 0), b = A(0, 1), c = A(1, 0), d = A(1, 1);
    const T a_minus_d = a - d;
    const T delta = sqrt(square(a_minus_d) + 4.0 * b * c);

    Eigen::Matrix<T, -1, -1> B = ::nico::chunked_var::stans_own_body([]() { return Eigen::Matrix<T, -1, -1>(2, 2); });
    const T half_delta = 0.5 * delta;
    const T cosh_half_delta = cosh(half_delta);
    const T sinh_half_delta = sinh(half_delta);
    const T exp_half_a_plus_d = exp(0.5 * (a + d));
    const T Two_exp_sinh = 2.0 * exp_half_a_plus_d * sinh_half_delta;
    const T delta_cosh = delta * cosh_half_delta;
    const T ad_sinh_half_delta = a_minus_d * sinh_half_delta;

    B.coeffRef(0, 0) = exp_half_a_plus_d * (delta_cosh + ad_sinh_half_delta);
    B.coeffRef(0, 1) = b * Two_exp_sinh;
    B.coeffRef(1, 0) = c * Two_exp_sinh;
    B.coeffRef(1, 1) = exp_half_a_plus_d * (delta_cosh - ad_sinh_half_delta);

    if (B.hasNaN()) {
      return matrix_exp_pade(A);
    } else {
      const T inv_delta = inv(delta);
      B.coeffRef(0, 0) *= inv_delta;
      B.coeffRef(0, 1) *= inv_delta;
      B.coeffRef(1, 0) *= inv_delta;
      B.coeffRef(1, 1) *= inv_delta;
      return B;
    }
  }
#endif
  using T = value_type_t<EigMat>;
  T a = A(0, 0), b = A(0, 1), c = A(1, 0), d = A(1, 1), delta;
  delta = sqrt(square(a - d) + 4 * b * c);

  Eigen::Matrix<T, -1, -1> B(2, 2);
  T half_delta = 0.5 * delta;
  T cosh_half_delta = cosh(half_delta);
  T sinh_half_delta = sinh(half_delta);
  T exp_half_a_plus_d = exp(0.5 * (a + d));
  T Two_exp_sinh = 2 * exp_half_a_plus_d * sinh_half_delta;
  T delta_cosh = delta * cosh_half_delta;
  T ad_sinh_half_delta = (a - d) * sinh_half_delta;

  B(0, 0) = exp_half_a_plus_d * (delta_cosh + ad_sinh_half_delta);
  B(0, 1) = b * Two_exp_sinh;
  B(1, 0) = c * Two_exp_sinh;
  B(1, 1) = exp_half_a_plus_d * (delta_cosh - ad_sinh_half_delta);

  // use pade approximation if cosh & sinh ops overflow to NaN
  if (B.hasNaN()) {
    return matrix_exp_pade(A);
  } else {
    return B / delta;
  }
}

}  // namespace math
}  // namespace stan

#endif
