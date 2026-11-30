#ifndef STAN_MATH_PRIM_FUN_MDIVIDE_RIGHT_LDLT_HPP
#define STAN_MATH_PRIM_FUN_MDIVIDE_RIGHT_LDLT_HPP

#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/mdivide_right_ldlt_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <utility>
#include <stan/math/prim/fun/multiply.hpp>
#include <type_traits>
#endif
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/LDLT_factor.hpp>
#include <stan/math/prim/fun/mdivide_left_ldlt.hpp>
#include <stan/math/prim/fun/transpose.hpp>

namespace stan {
namespace math {

/**
 * Returns the solution of the system xA=b given an LDLT_factor of A
 *
 * @tparam EigMat type of the right hand side
 * @tparam T type of matrix in the LDLT_factor
 *
 * @param A LDLT_factor
 * @param b Right hand side matrix or vector.
 * @return x = b A^-1, solution of the linear system.
 * @throws std::domain_error if rows of b don't match the size of A.
 */
template <typename EigMat, typename T,
          require_all_matrix_t<EigMat, T>* = nullptr,
          require_any_not_st_arithmetic<EigMat, T>* = nullptr>
inline auto mdivide_right_ldlt(const EigMat& b, LDLT_factor<T>& A) {
  check_multiplicable("mdivide_right_ldlt", "b", b, "A", A.matrix());
  check_ldlt_factor("mdivide_right_ldlt", "A", A);

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 101, 25 Nov: the rows of b solved through the LDLT stock was given, held once, functions/mdivide_right_ldlt.hpp)
  const long nico_elements = ::nico::chunked_functions::elements_of_rows_solved(
      static_cast<long>(b.rows()), static_cast<long>(A.matrix().rows()));
  if constexpr (::nico::chunked_functions::is_an_operand_of_rows_solved<EigMat>()
                && ::nico::chunked_functions::is_an_operand_of_rows_solved<T>()
                && std::decay_t<T>::RowsAtCompileTime == -1) {
    using nico_plain_of_the_result = promote_scalar_t<return_type_t<EigMat, T>, plain_type_t<EigMat>>;
    if (::nico::chunked_functions::runs_by_chunks(nico_elements)
        && ::nico::chunked_functions::is_read_in_place_by_rows(b)
        && ::nico::chunked_functions::is_read_in_place_by_rows(A.matrix())
        && b.rows() > 0 && A.matrix().rows() > 0) {
      return ::nico::chunked_functions::mdivide_right_ldlt_by_chunks<nico_plain_of_the_result>(b, A);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; the
  ////  engine's held route below for a held b runs mdivide_left_ldlt and multiply, each with its own route and stop)
  if (::nico::chunked_functions::is_read_in_place_by_rows(b)) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("mdivide_right_ldlt", nico_elements);
  }
  if constexpr (std::is_same<return_type_t<EigMat, T>,
                             stan::math::var_value<double>>::value
                && std::is_same<std::decay_t<EigMat>,
                                Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    using mat_st_t = Eigen::DenseStorage<value_type_t<EigMat>, -1, -1, -1, 0>;
    const auto& b_st = reinterpret_cast<const mat_st_t&>(b);
    const Eigen::Index R = b.rows();
    const Eigen::Index K = A.matrix().rows();
    if (R > 0 && K > 0
        && !b_st.nico_in_rows() && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || b_st.nico_in_columns())
        && ::nico::auto_chunking::buffer_can_wait(R)
        && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
      const auto A_inv = mdivide_left_ldlt(
          A, Eigen::Matrix<double, -1, -1>::Identity(K, K));
      return multiply(b, A_inv);
    }
    return Eigen::Matrix<stan::math::var_value<double>, -1, -1>(
        mdivide_left_ldlt(A, b.transpose()).transpose());
  } else {
    //// (agent 101, 25 Nov: stock's result as stock's column-major type, the one type the chunked route above returns, so
    ////  the auto return type is the same on every path; stock's .eval() of a transpose is row-major)
    // return mdivide_left_ldlt(A, b.transpose()).transpose().eval();
    return promote_scalar_t<return_type_t<EigMat, T>, plain_type_t<EigMat>>(
        mdivide_left_ldlt(A, b.transpose()).transpose());
  }
#else
  return mdivide_left_ldlt(A, b.transpose()).transpose().eval();
#endif
}

/**
 * Returns the solution of the system xA=b given an LDLT_factor of A
 *
 * Overload for arithmetic types
 *
 * @tparam EigMat type of the right hand side
 * @tparam T type of matrix in the LDLT_factor
 *
 * @param A LDLT_factor
 * @param b Right hand side matrix or vector.
 * @return x = b A^-1, solution of the linear system.
 * @throws std::domain_error if rows of b don't match the size of A.
 */
template <typename EigMat, typename T,
          require_all_matrix_t<EigMat, T>* = nullptr,
          require_all_st_arithmetic<EigMat, T>* = nullptr>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (agent 101, 25 Nov: the result of numbers is a view of its numbers in the storage made once, as tcrossprod's and the
////  _rng results of numbers are, so no R x K matrix is made)
inline Eigen::Map<plain_type_t<decltype(std::declval<const EigMat&>() * std::declval<const T&>())>>
#else
inline Eigen::Matrix<double, EigMat::RowsAtCompileTime, T::ColsAtCompileTime>
#endif
mdivide_right_ldlt(const EigMat& b, LDLT_factor<T>& A) {
  check_multiplicable("mdivide_right_ldlt", "b", b, "A", A.matrix());
  check_ldlt_factor("mdivide_right_ldlt", "A", A);
#ifdef NICOSTAN_AUTO_CHUNKING
  using nico_plain_of_the_result = plain_type_t<decltype(std::declval<const EigMat&>() * std::declval<const T&>())>;
  const long nico_elements = ::nico::chunked_functions::elements_of_rows_solved(
      static_cast<long>(b.rows()), static_cast<long>(A.matrix().rows()));
  if constexpr (::nico::chunked_functions::is_an_operand_of_rows_solved<EigMat>()
                && ::nico::chunked_functions::is_an_operand_of_rows_solved<T>()
                && std::decay_t<T>::RowsAtCompileTime == -1) {
    if (::nico::chunked_functions::runs_by_chunks(nico_elements) && b.rows() > 0 && A.matrix().rows() > 0) {
      return ::nico::chunked_functions::mdivide_right_ldlt_by_chunks<nico_plain_of_the_result>(b, A);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("mdivide_right_ldlt", nico_elements);
  //// (at most min(50, chunk_size) elements, or no evaluation runs: Stan's own body, its result given in the storage
  ////  made once, as tcrossprod does)
  Eigen::Map<nico_plain_of_the_result> nico_view
      = ::nico::chunked_functions::eigen_of_draws_in_storage_made_once<nico_plain_of_the_result>(
          b.rows(), A.matrix().rows());
  if (A.matrix().rows() == 0) {
    return nico_view;
  }
  nico_view = A.ldlt().solve(b.transpose()).transpose();
  return nico_view;
#else

  if (A.matrix().rows() == 0) {
    return {b.rows(), 0};
  }

  return A.ldlt().solve(b.transpose()).transpose();
#endif
}

}  // namespace math
}  // namespace stan

#endif
