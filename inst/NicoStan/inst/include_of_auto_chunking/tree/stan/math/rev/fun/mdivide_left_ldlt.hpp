#ifndef STAN_MATH_REV_FUN_MDIVIDE_LEFT_LDLT_HPP
#define STAN_MATH_REV_FUN_MDIVIDE_LEFT_LDLT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
// #include <NicoStan/auto_chunking_in_var/functions/matrix_functions_run_by_chunks_declared.hpp>  //// (withdrawn 25 Nov)
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/solve_of_a_column_through_a_factor_held_once_declared.hpp>
#include <type_traits>
#include <array>
#include <stdexcept>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/LDLT_factor.hpp>
#include <stan/math/rev/core/typedefs.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/mdivide_left_ldlt.hpp>
#include <memory>

namespace stan {
namespace math {

/**
 * Returns the solution of the system Ax=b given an LDLT_factor of A
 *
 * @tparam T type of B
 * @param A LDLT_factor
 * @param B Right hand side matrix or vector.
 * @return x = A^-1 B, solution of the linear system.
 * @throws std::domain_error if rows of B don't match the size of A.
 */
template <typename T1, typename T2, require_all_matrix_t<T1, T2>* = nullptr,
          require_any_st_var<T1, T2>* = nullptr>
inline auto mdivide_left_ldlt(LDLT_factor<T1>& A, const T2& B) {
  using ret_val_type
      = Eigen::Matrix<double, -1, T2::ColsAtCompileTime>;
  using ret_type = promote_var_matrix_t<ret_val_type, T1, T2>;

  check_multiplicable("mdivide_left_ldlt", "A", A.matrix().val(), "B", B);

  if (A.matrix().size() == 0) {
    return ret_type(ret_val_type(0, B.cols()));
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value matrix or right-hand side, A or B bigger than min(50, chunk_size): X = A^{-1} B by blocks of columns
  ////  of B at the calculator's chunk size, A^{-1} solved from the factor given a block of columns at a time, X and the
  ////  reverse's blocks in the store of the evaluation, functions/matrix_functions_run_by_chunks.hpp; Stan's own
  ////  reverse adjB = A^{-1} adjX, adjA -= adjB X^T; the old fixed 32-column blocks with whole arena results are gone
  ////  (25 Nov), copy in /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  const long nico_size_of_the_call = static_cast<long>(
      A.matrix().size() > B.size() ? A.matrix().size() : B.size());
  //// (WITHDRAWN 25 Nov, commented out: the Codex oversight chat failed this design (a whole factorisation in one
  ////  workspace block is still unchunked maths); the named error below runs until a design trace passes review,
  ////  /tmp/chat_d_task1/stan_functions/design_traces_of_part_2.md)
#if 0
  if constexpr (::nico::chunked_functions::both_are_operands_of_a_matrix_function<T1, T2>()) {
    if (::nico::chunked_functions::runs_by_chunks(nico_size_of_the_call)) {
      return ret_type(::nico::chunked_functions::left_division_of_a_factor_by_chunks(A, B));
    }
  }
#endif
  //// (agent 089, 25 Nov: the factor of a plain matrix (vars or numbers) and a plain column (vars or numbers), not both
  ////  numbers: the factor given copied into a block of the storage made once and the column solved through it,
  ////  Stan's own reverse through the same held factor, functions/solve_of_a_column_through_a_factor_held_once.hpp)
  if constexpr ((std::is_same<std::decay_t<T1>, Eigen::Matrix<var, -1, -1>>::value
                 || std::is_same<std::decay_t<T1>, Eigen::Matrix<double, -1, -1>>::value)
                && (std::is_same<std::decay_t<T2>, Eigen::Matrix<var, -1, 1>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Matrix<double, -1, 1>>::value)
                && !(std::is_same<std::decay_t<T1>, Eigen::Matrix<double, -1, -1>>::value
                     && std::is_same<std::decay_t<T2>, Eigen::Matrix<double, -1, 1>>::value)) {
    if (::nico::chunked_functions::runs_by_chunks(nico_size_of_the_call)
        && ::nico::chunked_functions::rows_are_read_by_chunks(B)) {
      return ::nico::chunked_functions::mdivide_left_ldlt_by_chunks<Eigen::Matrix<var, -1, 1>>(A, B);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; the named
  ////  error before it kept as a comment)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("mdivide_left_ldlt", nico_size_of_the_call);
  // if (::nico::chunked_functions::runs_by_chunks(nico_size_of_the_call)) {
  //   throw std::domain_error(
  //       "auto-chunking: mdivide_left_ldlt bigger than min(50, chunk_size) cannot run by chunks yet");
  // }
#endif

  if (!is_constant<T1>::value && !is_constant<T2>::value) {
    arena_t<promote_scalar_t<var, T2>> arena_B = B;
    arena_t<promote_scalar_t<var, T1>> arena_A = A.matrix();
    arena_t<ret_type> res = A.ldlt().solve(arena_B.val());
    const auto* ldlt_ptr = make_chainable_ptr(A.ldlt());

    reverse_pass_callback([arena_A, arena_B, ldlt_ptr, res]() mutable {
      promote_scalar_t<double, T2> adjB = ldlt_ptr->solve(res.adj());

      arena_A.adj() -= adjB * res.val_op().transpose();
      arena_B.adj() += adjB;
    });

    return ret_type(res);
  } else if (!is_constant<T1>::value) {
    arena_t<promote_scalar_t<var, T1>> arena_A = A.matrix();
    arena_t<ret_type> res = A.ldlt().solve(value_of(B));
    const auto* ldlt_ptr = make_chainable_ptr(A.ldlt());

    reverse_pass_callback([arena_A, ldlt_ptr, res]() mutable {
      arena_A.adj() -= ldlt_ptr->solve(res.adj()) * res.val_op().transpose();
    });

    return ret_type(res);
  } else {
    arena_t<promote_scalar_t<var, T2>> arena_B = B;
    arena_t<ret_type> res = A.ldlt().solve(arena_B.val());
    const auto* ldlt_ptr = make_chainable_ptr(A.ldlt());

    reverse_pass_callback([arena_B, ldlt_ptr, res]() mutable {
      arena_B.adj() += ldlt_ptr->solve(res.adj());
    });

    return ret_type(res);
  }
}

}  // namespace math
}  // namespace stan
#endif
