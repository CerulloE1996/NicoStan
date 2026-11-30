#ifndef STAN_MATH_PRIM_FUN_MATRIX_EXP_PADE_HPP
#define STAN_MATH_PRIM_FUN_MATRIX_EXP_PADE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/MatrixExponential.h>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/mdivide_left.hpp>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Computes the matrix exponential, using a Pade
 * approximation, coupled with scaling and
 * squaring.
 *
 * @tparam MatrixType type of the matrix
 * @param[in] arg matrix to exponentiate.
 * @return Matrix exponential of input matrix.
 */
template <typename EigMat, require_eigen_t<EigMat>* = nullptr>
Eigen::Matrix<value_type_t<EigMat>, EigMat::RowsAtCompileTime,
              EigMat::ColsAtCompileTime>
matrix_exp_pade(const EigMat& arg) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 090, 25 Nov: no chunked route takes the Pade body yet (its U, V, A2..A6, numer, denom, LU and squarings
  ////  are whole K x K matrices of Eigen's MatrixExponential.h): Stan's own whole body never runs above
  ////  min(50, chunk_size) elements whilst an evaluation runs)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("matrix_exp_pade", static_cast<long>(arg.size()));
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<value_type_t<EigMat>, EigMat::RowsAtCompileTime, EigMat::ColsAtCompileTime> {
#endif

  using MatrixType
      = Eigen::Matrix<value_type_t<EigMat>, EigMat::RowsAtCompileTime,
                      EigMat::ColsAtCompileTime>;
  check_square("matrix_exp_pade", "arg", arg);
  if (arg.size() == 0) {
    return {};
  }

  MatrixType U, V;
  int squarings;

  Eigen::matrix_exp_computeUV<MatrixType>::run(arg, U, V, squarings, arg(0, 0));
  // Pade approximant is
  // (U+V) / (-U+V)
  MatrixType numer = U + V;
  MatrixType denom = -U + V;
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<value_type_t<EigMat>, stan::math::var_value<double>>::value
                && EigMat::RowsAtCompileTime == -1 && EigMat::ColsAtCompileTime == -1) {
    MatrixType pade_approximation = mdivide_left(denom, numer);
    for (int i = 0; i < squarings; i++) {
      pade_approximation *= pade_approximation;  // undo scaling by repeated squaring
    }
    return pade_approximation;
  }
#endif
  MatrixType pade_approximation = denom.partialPivLu().solve(numer);
  for (int i = 0; i < squarings; ++i) {
    pade_approximation *= pade_approximation;  // undo scaling by
  }
  // repeated squaring
  return pade_approximation;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (stan::is_plain_type<std::decay_t<EigMat>>::value && ::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(arg)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_matrix_exp_pade>(arg)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_matrix_exp_pade, false>(
          [](const auto&... nico_a) { return matrix_exp_pade(nico_a...); }, arg);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(arg)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return matrix_exp_pade(nico_a...); }(arg));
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
