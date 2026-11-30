#ifndef STAN_MATH_PRIM_FUN_MATRIX_POWER_HPP
#define STAN_MATH_PRIM_FUN_MATRIX_POWER_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

namespace stan {
namespace math {

/**
 * Returns the nth power of the specific matrix. M^n = M * M * ... * M.
 *
 * @tparam T type of the matrix
 *
 * @param[in] M a square matrix
 * @param[in] n exponent
 * @return nth power of M
 * @throw std::domain_error if the matrix contains NaNs or infinities.
 * @throw std::invalid_argument if the exponent is negative or the matrix is not
 * square.
 */
template <typename EigMat, require_eigen_t<EigMat>* = nullptr,
          require_not_vt_var<EigMat>* = nullptr>
inline Eigen::Matrix<value_type_t<EigMat>, EigMat::RowsAtCompileTime,
                     EigMat::ColsAtCompileTime>
matrix_power(const EigMat& M, const int n) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 090, 25 Nov: numbers (or fvar) only, the vars go to rev/fun/matrix_power.hpp; Stan's signature returns a
  ////  whole Eigen::Matrix of K x K, so no route here yet: Stan's own whole body never runs above min(50, chunk_size)
  ////  elements whilst an evaluation runs)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("matrix_power", static_cast<long>(M.size()));
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<value_type_t<EigMat>, EigMat::RowsAtCompileTime, EigMat::ColsAtCompileTime> {
#endif
  using T = value_type_t<EigMat>;
  constexpr int R = EigMat::RowsAtCompileTime;
  constexpr int C = EigMat::ColsAtCompileTime;

  check_square("matrix_power", "M", M);
  check_nonnegative("matrix_power", "n", n);
  Eigen::Matrix<T, R, C> MM = M;
  check_finite("matrix_power", "M", MM);
  if (n == 0)
    return Eigen::Matrix<T, R, C>::Identity(M.rows(), M.cols());
#ifdef NICOSTAN_AUTO_CHUNKING
  if (n == 1) {
    return MM;
  }
  Eigen::Matrix<T, R, C> result = MM;
  for (int nn = n - 1; nn > 0; nn /= 2) {
    if (nn % 2 == 1) {
      result = result * MM;
      --nn;
    }
    if (nn > 0) {
      MM = MM * MM;
    }
  }
  return result;
#else
  Eigen::Matrix<T, R, C> result = MM;
  for (int nn = n - 1; nn > 0; nn /= 2) {
    if (nn % 2 == 1) {
      result = result * MM;
      --nn;
    }
    MM = MM * MM;
  }
  return result;
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(M), decltype(n)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_matrix_power>(M, n)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_matrix_power, false>(
          [](const auto&... nico_a) { return matrix_power(nico_a...); }, M, n);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(M), decltype(n)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return matrix_power(nico_a...); }(M, n));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename EigMat, require_eigen_t<EigMat>* = nullptr>
inline Eigen::Matrix<value_type_t<EigMat>, EigMat::RowsAtCompileTime,
                     EigMat::ColsAtCompileTime>
operator^(const EigMat& M, const int n) {
  return matrix_power(M, n);
}

}  // namespace math
}  // namespace stan

#endif
