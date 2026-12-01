#pragma once
//// mdivide_left_tri_low(A, B) of a K x K A and a K x M right-hand side B (a matrix or a column), numbers or vars, by
//// chunks of B's columns. Stock's body (prim/fun/mdivide_left_tri_low.hpp: mdivide_left_tri<Eigen::Lower>(A, B);
//// rev/fun/mdivide_left_tri.hpp): the value X = A.triangularView<Lower>().solve(B.val()); the reverse
//// adjB = A.triangularView<Lower>().transpose().solve(X.adj()), B's adjoints += adjB, A's adjoints -= (adjB X^T) on the
//// lower triangle. Column j of X reads only column j of B, so stock's own lines run here on one chunk of columns after
//// another (the calculator's chunk length over the M columns), forward and reverse; A's part is the sum of the chunks'
//// parts. A's values, X's values and adjoints, the adjB of a chunk and A's K x K adjoint work sit in the store of the
//// evaluation made once (numbers_of_the_evaluation, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562); B is
//// read through matrix_operand_of (a matrix the engine holds in columns or rows one line after another, never whole).
//// Reached through functions/mdivide_right_tri_low.hpp, which the one worker's included file brings in.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/rows_solved_through_a_matrix_held_once.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

//// (the engine's block sizes of Eigen's blocked products for this machine, gp_block_sizes_of_this_machine; the file is
////  included inside nico::auto_chunking, as it asks, and only by a NicoSIMD build otherwise, operations_piece_06.hpp:1568)
namespace nico {
namespace auto_chunking {
#include <NicoStan/auto_chunking_in_var/gp_blocking_of_a_thread.hpp>
}  // namespace auto_chunking
}  // namespace nico

namespace nico {
namespace chunked_functions {

//// Eigen's level3_blocking of stock's own blocked kernels (internal::general_matrix_matrix_product and
//// internal::triangular_solve_matrix), its block sizes the engine's kc, mc, nc, its two packing panels carved from the
//// store of the evaluation (numbers_of_the_evaluation), so Eigen packs into them and makes none of its own: blockA
//// kc x mc, blockB kc x the larger of nc and the widest right-hand side a call solves (Eigen's triangular solve packs
//// all its right-hand side's columns at once, TriangularSolverMatrix.h:71-72 and 224-225)
struct level3_blocking_in_the_store : ::Eigen::internal::level3_blocking<double, double> {

      //// (cut MW1: the block sizes Eigen gives the product, depth x rows x cols, then capped by the run's share of the
      ////  cache from his calculator, the one form of every packed product (cap_the_blocking_by_one_chunk); no read of
      ////  this machine's L2 / L3)
      level3_blocking_in_the_store(const long depth,
                                   const long rows,
                                   const long cols,
                                   const long widest_right_hand_side) {
            namespace ac = ::nico::auto_chunking;
            ::Eigen::Index kc = std::max(1L, depth);
            ::Eigen::Index mc = std::max(1L, rows);
            ::Eigen::Index nc = std::max(1L, cols);
            ::Eigen::internal::computeProductBlockingSizes<double, double, 1>(kc, mc, nc);
            long mc_capped = static_cast<long>(mc);
            long nc_capped = static_cast<long>(nc);
            ac::cap_the_blocking_by_one_chunk(static_cast<long>(kc), mc_capped, nc_capped,
                                              static_cast<long>(::Eigen::internal::gebp_traits<double, double>::nr));
            this->m_kc = kc;
            this->m_mc = mc_capped;
            this->m_nc = nc_capped;
            this->m_blockA = ac::numbers_of_the_evaluation(static_cast<long>(kc) * mc_capped);
            this->m_blockB = ac::numbers_of_the_evaluation(static_cast<long>(kc)
                                                           * std::max(nc_capped, widest_right_hand_side));
      }

};

//// (C += alpha op(A) op(B) by Eigen's own blocked product on column-major numbers in place; the storage orders say
////  whether A and B are read as they are or as the row-major view of the same numbers, their transposes)
template <int order_of_A, int order_of_B>
inline void blocked_product_into(double* C,
                                 const long ldc,
                                 const long rows,
                                 const long cols,
                                 const long depth,
                                 const double* A,
                                 const long lda,
                                 const double* B,
                                 const long ldb,
                                 const double alpha,
                                 level3_blocking_in_the_store& blocking) {

      if (rows <= 0 || cols <= 0 || depth <= 0) return;
      ::Eigen::internal::general_matrix_matrix_product<long, double, order_of_A, false, double, order_of_B, false, Eigen::ColMajor, 1>::run(rows, cols, depth, A, lda, B, ldb, C, 1, ldc, alpha, blocking, 0);

}

//// (X <- T^{-1} X by Eigen's own blocked triangular solve, X K x m in place; T the lower triangle of the column-major
////  K x K numbers F, or (as Upper of the row-major view of F) its transpose)
template <int mode, int order_of_F>
inline void blocked_triangle_solved_into(const double* F,
                                         const long K,
                                         double* X,
                                         const long m,
                                         level3_blocking_in_the_store& blocking) {

      if (K <= 0 || m <= 0) return;
      ::Eigen::internal::triangular_solve_matrix<double, long, Eigen::OnTheLeft, mode, false, order_of_F, Eigen::ColMajor, 1>::run(K, m, F, K, X, 1, K, blocking);

}

class node_of_mdivide_left_tri_low_by_columns final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks a_;
      matrix_operand_run_by_chunks b_;
      const double* a_values_;
      const double* x_values_;
      const double* x_adjoints_;
      double* work_of_a_chunk_;
      double* a_adjoint_work_;
      level3_blocking_in_the_store blocking_;
      const long K_;
      const long M_;
      const long columns_of_a_chunk_;

      node_of_mdivide_left_tri_low_by_columns(const matrix_operand_run_by_chunks& a,
                                              const matrix_operand_run_by_chunks& b,
                                              const double* a_values,
                                              const double* x_values,
                                              const double* x_adjoints,
                                              double* work_of_a_chunk,
                                              double* a_adjoint_work,
                                              const level3_blocking_in_the_store& blocking,
                                              const long K,
                                              const long M,
                                              const long columns_of_a_chunk)
          : stan::math::vari(0.0),
            a_(a),
            b_(b),
            a_values_(a_values),
            x_values_(x_values),
            x_adjoints_(x_adjoints),
            work_of_a_chunk_(work_of_a_chunk),
            a_adjoint_work_(a_adjoint_work),
            blocking_(blocking),
            K_(K),
            M_(M),
            columns_of_a_chunk_(columns_of_a_chunk) {}

      void chain() final {

            //// (stock's level-3 kernels on each chunk of columns, their packing panels in the store)
            const long K = K_;
            if (a_.has_vars) {
                  for (long k = 0; k < K * K; k++) a_adjoint_work_[k] = 0.0;
            }
            for (long s = 0; s < M_; s += columns_of_a_chunk_) {
                  const long m = std::min(M_ - s, columns_of_a_chunk_);
                  //// (stock: adjB = arena_A.triangularView<Lower>().transpose().solve(res.adj()), the chunk's columns)
                  double* const adjB = work_of_a_chunk_;
                  for (long k = 0; k < K * m; k++) adjB[k] = x_adjoints_[s * K + k];
                  blocked_triangle_solved_into<Eigen::Upper, Eigen::RowMajor>(a_values_, K, adjB, m, blocking_);
                  //// (stock: arena_B.adj() += adjB)
                  if (b_.has_vars) {
                        for (long k = 0; k < K * m; k++) b_.add_to_the_adjoint(s * K + k, adjB[k]);
                  }
                  //// (stock: arena_A.adj() -= (adjB * res.val().transpose()).triangularView<Lower>(), the chunk's part)
                  if (a_.has_vars) {
                        blocked_product_into<Eigen::ColMajor, Eigen::RowMajor>(a_adjoint_work_, K, K, K, m, adjB, K,
                                                                               x_values_ + s * K, K, -1.0, blocking_);
                  }
            }
            if (a_.has_vars) {
                  for (long q = 0; q < K; q++) {
                        for (long i = q; i < K; i++) a_.add_to_the_adjoint(i + q * K, a_adjoint_work_[i + q * K]);
                  }
            }

      }

};

template <typename Result, typename TA, typename TB>
inline Result mdivide_left_tri_low_by_columns(const TA& A,
                                              const TB& B) {

      namespace ac = ::nico::auto_chunking;
      const long K = static_cast<long>(A.rows());
      const long M = static_cast<long>(B.cols());
      //// (cut CC3: the calculator's elements of one chunk over K elements a column of B, as CC1)
      //// (cut MD1, as QF3: size column chunks by exact per-column stores x_values, x_adjoints, work_of_a_chunk = 3*K
      ////  doubles = 24*K bytes instead of 0 bytes, avoiding thin-panel TRSM/GEMM repacking)
      // const long columns_of_a_chunk = std::max(1L, rows_of_a_chunk_by_the_calculator(K * M, 0) / std::max(1L, K));
      const long columns_of_a_chunk = std::max(1L, rows_of_a_chunk_by_the_calculator(M, 24L * std::max(1L, K)));
      const long m_of_a_chunk = std::min(M, columns_of_a_chunk);
      const long elements_of_a_read = rows_of_a_chunk_by_the_calculator(K * K, 0);
      matrix_operand_run_by_chunks a_o = matrix_operand_of(A);
      matrix_operand_run_by_chunks b_o = matrix_operand_of(B);
      //// (A's values, column-major, in the store: read in the reverse, when A itself may be gone, as stock's arena_A)
      double* const a_values = ac::numbers_of_the_evaluation(K * K);
      values_into_a_block(a_o, A, a_values, K * K, elements_of_a_read);
      double* const x_values = ac::numbers_of_the_evaluation(K * M);
      double* const x_adjoints = ac::numbers_of_the_evaluation(K * M);
      double* const work_of_a_chunk = ac::numbers_of_the_evaluation(K * m_of_a_chunk);
      double* const a_adjoint_work = a_o.has_vars ? ac::numbers_of_the_evaluation(K * K) : nullptr;
      level3_blocking_in_the_store blocking(K, K, m_of_a_chunk, m_of_a_chunk);
      for (long s = 0; s < M; s += columns_of_a_chunk) {
            const long m = std::min(M - s, columns_of_a_chunk);
            fill_the_elements_of(b_o, B, s * K, K * m);
            for (long k = s * K; k < (s + m) * K; k++) {
                  x_values[k] = b_o.value(k);
                  x_adjoints[k] = 0.0;
            }
            //// (stock: res = arena_A_val.triangularView<Lower>().solve(arena_B.val()), the chunk's columns)
            blocked_triangle_solved_into<Eigen::Lower, Eigen::ColMajor>(a_values, K, x_values + s * K, m, blocking);
      }
      (void)(new node_of_mdivide_left_tri_low_by_columns(a_o, b_o, a_values, x_values, x_adjoints, work_of_a_chunk,
                                                         a_adjoint_work, blocking, K, M, columns_of_a_chunk));
      //// (the result holds no rows of its own: the engine's handle onto X's values and adjoints in the store, as the
      ////  rows route and functions/mdivide_left_tri.hpp hold theirs)
      if constexpr (Result::ColsAtCompileTime == 1) {
            Result result;
            ac::storage_of(result).nico_hold(ac::hold_an_arena_column_with_adjoints(x_values, x_adjoints, K, 1), K);
            return result;
      } else {
            return result_of_vars_held_over_the_store<Result>(x_values, x_adjoints, K, M);
      }

}

}  // namespace chunked_functions
}  // namespace nico
