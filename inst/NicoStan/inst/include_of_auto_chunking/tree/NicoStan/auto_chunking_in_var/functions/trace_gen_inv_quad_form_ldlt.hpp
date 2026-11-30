#pragma once
//// trace_gen_inv_quad_form_ldlt(D, A, B) = trace(D B^T A^-1 B) of D (an M x M matrix, or a column of M read as
//// diag(D)), Stan's LDLT_factor A (K x K) and a K x M matrix B (vars, a var_value or numbers, any mix), chunk by chunk
//// over the M columns (agent 102, 25 Nov; his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562).
//// X = A^-1 B (stock's AsolveB) is solved column by column through the factor stock was given, held once in the store
//// (held_ldlt_factor_of, functions/trace_inv_quad_form_ldlt.hpp, agent 089's held factor and solve).
//// Forward, numbers only: Stan's own body of stan/math/prim/fun/trace_gen_inv_quad_form_ldlt.hpp on each block of
//// columns: multiply(B, D^T).cwiseProduct(X).sum() (matrix D: B times the block's rows of D transposed), or
//// (B * D.asDiagonal()).cwiseProduct(X).sum() (column D: B_blk times the block's diagonal).
//// Forward with vars: Stan's own body of stan/math/rev/fun/trace_gen_inv_quad_form_ldlt.hpp: BTAsolveB = B^T X, its
//// block of columns B^T X_blk, res = trace(D BTAsolveB) (the block's rows of D against the block's columns of
//// BTAsolveB), or trace(diag(D) BTAsolveB) (D_j times the column dot of B and X).
//// Reverse: stock's own partials of that file. Matrix D: A.adj -= adj X D^T X^T (block: (X times the block's rows of D
//// transposed) X_blk^T), B.adj += adj X (D + D^T) (block: X times the block's columns of D + D^T), D.adj += adj
//// BTAsolveB (block: B^T X_blk). Column D: A.adj -= adj X diag(D) X^T, B.adj += adj X 2 diag(D), D.adj += adj
//// diag(BTAsolveB). No partial of our own.
//// Store: a matrix D's first two partials read the whole of X in every block (X D^T and X (D + D^T)), so X is kept in
//// the store (stock keeps it on the arena as AsolveB); BTAsolveB (M x M) is not kept, its blocks are made again. A
//// column D's terms are column by column: X is not kept, each block is solved again in the reverse.
#include <NicoStan/auto_chunking_in_var/functions/trace_inv_quad_form_ldlt.hpp>
#include <NicoStan/auto_chunking_in_var/functions/trace_gen_inv_quad_form_ldlt_declared.hpp>

namespace nico {
namespace chunked_functions {

class node_of_trace_gen_inv_quad_form_ldlt_run_by_chunks final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks d_;
      matrix_operand_run_by_chunks a_;
      matrix_operand_run_by_chunks b_;
      held_factor_of_a_left_solve f_;
      const double* D_;
      const double* B_;
      double* X_;
      double* S_;
      double* A_adjoint_;
      double* work_;
      const bool D_is_a_column_;
      const long K_;
      const long M_;
      const long columns_;
      const long r_;

      node_of_trace_gen_inv_quad_form_ldlt_run_by_chunks(const double value,
                                                         const matrix_operand_run_by_chunks& d,
                                                         const matrix_operand_run_by_chunks& a,
                                                         const matrix_operand_run_by_chunks& b,
                                                         const held_factor_of_a_left_solve& f,
                                                         const double* D,
                                                         const double* B,
                                                         double* X,
                                                         double* S,
                                                         double* A_adjoint,
                                                         double* work,
                                                         const bool D_is_a_column,
                                                         const long K,
                                                         const long M,
                                                         const long columns,
                                                         const long r)
          : stan::math::vari(value),
            d_(d),
            a_(a),
            b_(b),
            f_(f),
            D_(D),
            B_(B),
            X_(X),
            S_(S),
            A_adjoint_(A_adjoint),
            work_(work),
            D_is_a_column_(D_is_a_column),
            K_(K),
            M_(M),
            columns_(columns),
            r_(r) {}

      void chain() final {

            namespace tb = trace_forms_by_blocks;
            const double C_adj = this->adj_;
            const tb::const_block_t B(B_, K_, M_);
            if (a_.has_vars) {
                  tb::zeros_by_chunks(A_adjoint_, K_ * K_, r_);
            }
            tb::block_t A_adjoint(a_.has_vars ? A_adjoint_ : work_, a_.has_vars ? K_ : 0, a_.has_vars ? K_ : 0);
            if (!D_is_a_column_) {
                  const tb::const_block_t D(D_, M_, M_);
                  const tb::const_block_t X(X_, K_, M_);
                  //// (stock: arena_A.adj() -= C_adj * AsolveB * arena_D.val_op().transpose() * AsolveB.transpose())
                  if (a_.has_vars) {
                        for (long c0 = 0; c0 < M_; c0 += columns_) {
                              const long m = std::min(M_ - c0, columns_);
                              tb::block_t W(work_, K_, m);
                              W.noalias() = C_adj * X * D.middleRows(c0, m).transpose();
                              A_adjoint.noalias() -= W * X.middleCols(c0, m).transpose();
                        }
                  }
                  //// (stock: arena_B.adj() += C_adj * AsolveB * (arena_D.val_op() + arena_D.val_op().transpose()))
                  if (b_.has_vars) {
                        tb::sum_with_its_transpose(D_, S_, M_, r_);
                        const tb::const_block_t S(S_, M_, M_);
                        for (long c0 = 0; c0 < M_; c0 += columns_) {
                              const long m = std::min(M_ - c0, columns_);
                              tb::block_t W(work_, K_, m);
                              W.noalias() = C_adj * X * S.middleCols(c0, m);
                              tb::add_into_the_adjoints(b_, c0 * K_, work_, 1.0, K_ * m, r_);
                        }
                  }
                  //// (stock: arena_D.adj() += C_adj * BTAsolveB)
                  if (d_.has_vars) {
                        for (long c0 = 0; c0 < M_; c0 += columns_) {
                              const long m = std::min(M_ - c0, columns_);
                              tb::block_t W(work_, M_, m);
                              W.noalias() = B.transpose() * X.middleCols(c0, m);
                              tb::add_into_the_adjoints(d_, c0 * M_, work_, C_adj, M_ * m, r_);
                        }
                  }
            } else {
                  const Eigen::Map<const Eigen::Matrix<double, -1, 1>> D(D_, M_);
                  for (long c0 = 0; c0 < M_; c0 += columns_) {
                        const long m = std::min(M_ - c0, columns_);
                        solve_the_columns_through_the_held_factor(f_, B_, X_, c0, m);
                        const tb::const_block_t X(X_, K_, m);
                        tb::block_t W(work_, K_, m);
                        //// (stock: arena_A.adj() -= C_adj * AsolveB * arena_D.val_op().asDiagonal() * AsolveB.transpose())
                        if (a_.has_vars) {
                              W.noalias() = C_adj * X * D.segment(c0, m).asDiagonal();
                              A_adjoint.noalias() -= W * X.transpose();
                        }
                        //// (stock: arena_B.adj() += C_adj * AsolveB * 2 * arena_D.val_op().asDiagonal())
                        if (b_.has_vars) {
                              W.noalias() = C_adj * X * 2 * D.segment(c0, m).asDiagonal();
                              tb::add_into_the_adjoints(b_, c0 * K_, work_, 1.0, K_ * m, r_);
                        }
                        //// (stock: arena_D.adj() += C_adj * BTAsolveB.diagonal(), (j, j) = B_j . X_j)
                        if (d_.has_vars) {
                              for (long j = 0; j < m; j++) {
                                    d_.add_to_the_adjoint(c0 + j, C_adj * B.col(c0 + j).dot(X.col(j)));
                              }
                        }
                  }
            }
            if (a_.has_vars) {
                  tb::add_into_the_adjoints(a_, 0, A_adjoint_, 1.0, K_ * K_, r_);
            }

      }

};

template <typename TD, typename TF, typename TB>
inline bool trace_gen_inv_quad_form_ldlt_runs_by_chunks(const TD& D,
                                                        TF& A,
                                                        const TB& B) {

      namespace tb = trace_forms_by_blocks;
      return runs_by_chunks(static_cast<long>(D.size() + A.matrix().size() + B.size())) && tb::is_read_in_place(D)
             && tb::is_read_in_place(B);

}

template <typename Result, typename TD, typename TF, typename TB>
inline Result trace_gen_inv_quad_form_ldlt_by_chunks(const TD& D,
                                                     TF& A,
                                                     const TB& B) {

      namespace ac = ::nico::auto_chunking;
      namespace tb = trace_forms_by_blocks;
      using TA = std::decay_t<decltype(A.matrix())>;
      using TDd = std::decay_t<TD>;
      constexpr bool D_is_a_column = stan::is_col_vector<TDd>::value
                                     || (stan::is_var_matrix<TDd>::value
                                         && stan::is_col_vector<stan::value_type_t<TDd>>::value);
      constexpr bool of_numbers = stan::is_constant_all<TD, TA, TB>::value;
      if constexpr (!D_is_a_column) {
            stan::math::check_square("trace_gen_inv_quad_form_ldlt", "D", D);
      }
      stan::math::check_multiplicable("trace_gen_inv_quad_form_ldlt", "A", A.matrix(), "B", B);
      stan::math::check_multiplicable("trace_gen_inv_quad_form_ldlt", "B", B, "D", D);
      if (D.size() == 0 || A.matrix().size() == 0) {
            return Result(0.0);
      }
      const long K = static_cast<long>(A.matrix().rows());
      const long M = static_cast<long>(B.cols());
      const long elements_of_D = D_is_a_column ? M : M * M;
      const long r = rows_of_a_chunk_by_the_calculator(
          elements_of_D + K * K + K * M, bytes_of_a_row_of<TD>() + bytes_of_a_row_of<TA>() + bytes_of_a_row_of<TB>());
      const long columns = tb::columns_of_a_block(r, std::max(K, M));
      const held_factor_of_a_left_solve f = held_ldlt_factor_of(A, r);
      matrix_operand_run_by_chunks d_o = matrix_operand_of(D);
      matrix_operand_run_by_chunks a_o = matrix_operand_of(A.matrix());
      matrix_operand_run_by_chunks b_o = matrix_operand_of(B);
      for (long s = 0; s < K * K; s += r) {
            fill_the_elements_of(a_o, A.matrix(), s, std::min(K * K - s, r));
      }
      const double* const D_values = tb::values_held_once(d_o, D, elements_of_D, r);
      const double* const B_values = tb::values_held_once(b_o, B, K * M, r);
      //// (X: the whole of it for a matrix D with vars, one block of columns otherwise)
      constexpr bool X_is_kept = !D_is_a_column && !of_numbers;
      double* const X_values = ac::numbers_of_the_evaluation(std::max(1L, X_is_kept ? K * M : K * columns));
      double* const work = ac::numbers_of_the_evaluation(std::max(1L, std::max(K, M) * columns));
      const tb::const_block_t B_v(B_values, K, M);
      double value = 0.0;
      for (long c0 = 0; c0 < M; c0 += columns) {
            const long m = std::min(M - c0, columns);
            double* const X_of_the_block = X_is_kept ? X_values + c0 * K : X_values;
            solve_the_columns_through_the_held_factor(f, B_values, X_of_the_block, c0, m);
            const tb::const_block_t X(X_of_the_block, K, m);
            if constexpr (!D_is_a_column) {
                  const tb::const_block_t D_v(D_values, M, M);
                  if constexpr (of_numbers) {
                        //// (prim: multiply(B, D.transpose()).cwiseProduct(mdivide_left_ldlt(A, B)).sum())
                        tb::block_t W(work, K, m);
                        W.noalias() = B_v * D_v.middleRows(c0, m).transpose();
                        value += W.cwiseProduct(X).sum();
                  } else {
                        //// (rev: BTAsolveB = B^T AsolveB; res = (D * BTAsolveB).trace())
                        tb::block_t BTX(work, M, m);
                        BTX.noalias() = B_v.transpose() * X;
                        value += D_v.middleRows(c0, m).transpose().cwiseProduct(BTX).sum();
                  }
            } else {
                  const Eigen::Map<const Eigen::Matrix<double, -1, 1>> D_v(D_values, M);
                  if constexpr (of_numbers) {
                        //// (prim: (B * D.asDiagonal()).cwiseProduct(mdivide_left_ldlt(A, B)).sum())
                        tb::block_t W(work, K, m);
                        W.noalias() = B_v.middleCols(c0, m) * D_v.segment(c0, m).asDiagonal();
                        value += W.cwiseProduct(X).sum();
                  } else {
                        //// (rev: res = (D.asDiagonal() * BTAsolveB).trace(), BTAsolveB's diagonal (j, j) = B_j . X_j)
                        for (long j = 0; j < m; j++) value += D_v.coeff(c0 + j) * B_v.col(c0 + j).dot(X.col(j));
                  }
            }
      }
      if constexpr (of_numbers) {
            return value;
      } else {
            double* const A_adjoint = a_o.has_vars ? ac::numbers_of_the_evaluation(std::max(1L, K * K)) : nullptr;
            double* const S = (!D_is_a_column && b_o.has_vars) ? ac::numbers_of_the_evaluation(M * M) : nullptr;
            return stan::math::var(new node_of_trace_gen_inv_quad_form_ldlt_run_by_chunks(
                value, d_o, a_o, b_o, f, D_values, B_values, X_values, S, A_adjoint, work, D_is_a_column, K, M,
                columns, r));
      }

}

}  // namespace chunked_functions
}  // namespace nico
