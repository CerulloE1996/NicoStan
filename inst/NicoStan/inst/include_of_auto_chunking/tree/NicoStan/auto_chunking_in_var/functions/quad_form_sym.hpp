#pragma once
//// quad_form_sym(A, B) of a K x K A (numbers or vars) and a K x M matrix B of vars, by chunks of B's columns. Stock's
//// body (rev/fun/quad_form_sym.hpp: check_multiplicable, check_symmetric(A), then quad_form(A, B, true);
//// rev/fun/quad_form.hpp, the branches with B of vars): res = B^T A B, then res += res^T (stock's symmetric form);
//// the reverse C_adj_B_t = res.adj() B^T, A.adj() += B C_adj_B_t (A of vars), B.adj() += A C_adj_B_t^T
//// + A^T B res.adj(). Columns s, ..., s + m - 1 of A B, of res, and of B's adjoint read only those columns of B (or
//// of res.adj() and its transpose), so stock's own products run here on one chunk of columns after another (the
//// calculator's chunk length over the M columns); A's adjoint is the sum of the chunks' parts. A's values, B's values,
//// A B, res's values and adjoints, and the works of a chunk sit in the store of the evaluation made once
//// (numbers_of_the_evaluation, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562); B is read through
//// matrix_operand_of (a matrix the engine holds in columns or rows one line after another, never whole).
//// Reached through functions/mdivide_right_tri_low.hpp, which the one worker's included file brings in.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/rows_solved_through_a_matrix_held_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/mdivide_left_tri_low.hpp>
#include <stan/math/prim/err/check_multiplicable.hpp>
#include <algorithm>
#include <type_traits>

namespace nico {
namespace chunked_functions {

class node_of_quad_form_sym_by_columns final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks a_;
      matrix_operand_run_by_chunks b_;
      const double* a_values_;
      const double* b_values_;
      const double* res_adjoints_;
      double* work_1_;
      double* work_2_;
      double* work_3_;
      double* a_adjoint_work_;
      level3_blocking_in_the_store blocking_;
      const long K_;
      const long M_;
      const long columns_of_a_chunk_;

      node_of_quad_form_sym_by_columns(const matrix_operand_run_by_chunks& a,
                                       const matrix_operand_run_by_chunks& b,
                                       const double* a_values,
                                       const double* b_values,
                                       const double* res_adjoints,
                                       double* work_1,
                                       double* work_2,
                                       double* work_3,
                                       double* a_adjoint_work,
                                       const level3_blocking_in_the_store& blocking,
                                       const long K,
                                       const long M,
                                       const long columns_of_a_chunk)
          : stan::math::vari(0.0),
            a_(a),
            b_(b),
            a_values_(a_values),
            b_values_(b_values),
            res_adjoints_(res_adjoints),
            work_1_(work_1),
            work_2_(work_2),
            work_3_(work_3),
            a_adjoint_work_(a_adjoint_work),
            blocking_(blocking),
            K_(K),
            M_(M),
            columns_of_a_chunk_(columns_of_a_chunk) {}

      void chain() final {

            //// (stock's level-3 products on each chunk of columns, their packing panels in the store)
            const long K = K_;
            const long M = M_;
            if (a_.has_vars) {
                  for (long k = 0; k < K * K; k++) a_adjoint_work_[k] = 0.0;
            }
            for (long s = 0; s < M; s += columns_of_a_chunk_) {
                  const long m = std::min(M - s, columns_of_a_chunk_);
                  //// (stock: C_adj_B_t = res.adj() * B^T; columns s.. of its transpose are B * (rows s.. of res.adj())^T)
                  for (long k = 0; k < K * m; k++) work_1_[k] = 0.0;
                  blocked_product_into<Eigen::ColMajor, Eigen::RowMajor>(work_1_, K, K, m, M, b_values_, K, res_adjoints_ + s, M,
                                                                         1.0, blocking_);
                  //// (stock: B * res.adj(), its columns s..)
                  for (long k = 0; k < K * m; k++) work_2_[k] = 0.0;
                  blocked_product_into<Eigen::ColMajor, Eigen::ColMajor>(work_2_, K, K, m, M, b_values_, K, res_adjoints_ + s * M,
                                                                         M, 1.0, blocking_);
                  //// (stock: B.adj() += A * C_adj_B_t^T + A^T * B * res.adj(), its columns s..)
                  if (b_.has_vars) {
                        for (long k = 0; k < K * m; k++) work_3_[k] = 0.0;
                        blocked_product_into<Eigen::ColMajor, Eigen::ColMajor>(work_3_, K, K, m, K, a_values_, K, work_1_, K, 1.0,
                                                                               blocking_);
                        blocked_product_into<Eigen::RowMajor, Eigen::ColMajor>(work_3_, K, K, m, K, a_values_, K, work_2_, K, 1.0,
                                                                               blocking_);
                        for (long k = 0; k < K * m; k++) b_.add_to_the_adjoint(s * K + k, work_3_[k]);
                  }
                  //// (stock: A.adj() += B * C_adj_B_t = B * res.adj() * B^T, the part of B's columns s..: (B res.adj())(:, s..)
                  ////  times B(:, s..)^T)
                  if (a_.has_vars) {
                        blocked_product_into<Eigen::ColMajor, Eigen::RowMajor>(a_adjoint_work_, K, K, K, m, work_2_, K,
                                                                               b_values_ + s * K, K, 1.0, blocking_);
                  }
            }
            if (a_.has_vars) {
                  for (long k = 0; k < K * K; k++) a_.add_to_the_adjoint(k, a_adjoint_work_[k]);
            }

      }

};

template <typename Result, typename TA, typename TB>
inline Result quad_form_sym_by_columns(const TA& A,
                                       const TB& B) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_multiplicable("quad_form_sym", "A", A, "B", B);
      const long K = static_cast<long>(A.rows());
      const long M = static_cast<long>(B.cols());
      //// (cut CC3: the calculator's elements of one chunk over the longer line, B's K or res's M, as CC1)
      //// (cut QF3: the columns of a chunk from the calculator's bytes, those one column of the chunk touches:
      ////  a_times_b, work_1, work_2 and work_3, K numbers each, and res_values and res_adjoints, M each. Before it,
      ////  0 bytes split the rows by N_chunks, so m was M / N_chunks, a GEMM a few columns wide that repacked all of B
      ////  for every chunk)
      // const long columns_of_a_chunk
      //     = std::max(1L, rows_of_a_chunk_by_the_calculator(std::max(K, M) * M, 0) / std::max(1L, std::max(K, M)));
      const long columns_of_a_chunk = std::max(1L, rows_of_a_chunk_by_the_calculator(M, 8L * (4L * K + 2L * M)));
      const long elements_of_a_read = rows_of_a_chunk_by_the_calculator(K * K, 0);
      matrix_operand_run_by_chunks a_o = matrix_operand_of(A);
      matrix_operand_run_by_chunks b_o = matrix_operand_of(B);
      //// (A's values in the store; stock's check_symmetric(A) and stock quad_form's check_not_nan on them in place,
      ////  stock's own check on the whole operand only when one fails, for stock's message)
      double* const a_values = ac::numbers_of_the_evaluation(K * K);
      values_of_A_into_the_block(a_o, A, a_values, K, elements_of_a_read, "quad_form_sym", "A", true);
      double* const b_values = ac::numbers_of_the_evaluation(K * M);
      const long m_of_a_chunk = std::min(M, columns_of_a_chunk);
      //// (cut QS2: A B a chunk of columns at once, in a room of one chunk, K m: its columns s.. are read only by res's
      ////  columns s.., in the same chunk, and never by the node, as MU2's room)
      double* const a_times_b = ac::numbers_of_the_evaluation(K * m_of_a_chunk);
      double* const res_values = ac::numbers_of_the_evaluation(M * M);
      double* const res_adjoints = ac::numbers_of_the_evaluation(M * M);
      double* const work_1 = ac::numbers_of_the_evaluation(K * m_of_a_chunk);
      double* const work_2 = ac::numbers_of_the_evaluation(K * m_of_a_chunk);
      double* const work_3 = ac::numbers_of_the_evaluation(K * m_of_a_chunk);
      double* const a_adjoint_work = a_o.has_vars ? ac::numbers_of_the_evaluation(K * K) : nullptr;
      level3_blocking_in_the_store blocking(K, std::max(K, M), M, 0);
      //// (B's values, a chunk of columns after another)
      for (long s = 0; s < M; s += columns_of_a_chunk) {
            const long m = std::min(M - s, columns_of_a_chunk);
            fill_the_elements_of(b_o, B, s * K, K * m);
            for (long k = s * K; k < (s + m) * K; k++) b_values[k] = b_o.value(k);
      }
      //// (stock quad_form's check_not_nan("multiply", "B", value_of(arena_B)), on B's values in the store: the same K x M
      ////  numbers, so stock's own check gives stock's own message)
      const Eigen::Map<const Eigen::Matrix<double, -1, -1>> B_values(b_values, K, M);
      stan::math::check_not_nan("multiply", "B", B_values);
      //// (stock: res = B^T * A * B, its columns s.. from A B's columns s.., worked out here into the room, stock's level-3
      ////  product; B^T the row-major view of B's numbers)
      for (long s = 0; s < M; s += columns_of_a_chunk) {
            const long m = std::min(M - s, columns_of_a_chunk);
            for (long k = 0; k < K * m; k++) a_times_b[k] = 0.0;
            blocked_product_into<Eigen::ColMajor, Eigen::ColMajor>(a_times_b, K, K, m, K, a_values, K, b_values + s * K, K, 1.0,
                                                                   blocking);
            for (long k = s * M; k < (s + m) * M; k++) {
                  res_values[k] = 0.0;
                  res_adjoints[k] = 0.0;
            }
            blocked_product_into<Eigen::RowMajor, Eigen::ColMajor>(res_values + s * M, M, M, m, K, b_values, K, a_times_b, K, 1.0,
                                                                   blocking);
      }
      //// (cut QS1: stock's symmetric form for a plain matrix B of vars, quad_form_vari_alloc::compute,
      ////  M = 0.5 * (Cd + Cd') (rev/fun/quad_form.hpp :23-26), in place: the diagonal 0.5 (d + d) = d stays as it is)
      for (long j = 0; j < M; j++) {
            for (long i = j + 1; i < M; i++) {
                  const double both = 0.5 * (res_values[i + j * M] + res_values[j + i * M]);
                  res_values[i + j * M] = both;
                  res_values[j + i * M] = both;
            }
      }
      (void)(new node_of_quad_form_sym_by_columns(a_o, b_o, a_values, b_values, res_adjoints, work_1, work_2, work_3,
                                                  a_adjoint_work, blocking, K, M, columns_of_a_chunk));
      //// (the result holds no rows of its own: the engine's handle onto res's values and adjoints in the store)
      return result_of_vars_held_over_the_store<Result>(res_values, res_adjoints, M, M);

}

}  // namespace chunked_functions
}  // namespace nico
