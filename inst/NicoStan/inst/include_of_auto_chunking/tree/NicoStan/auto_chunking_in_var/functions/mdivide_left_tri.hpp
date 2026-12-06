#pragma once
//// mdivide_left_tri<Eigen::Lower>(A, b) of a K x K matrix of vars A and a column of K vars b, chunk by chunk (agent 052,
//// 25 Nov). Stan's own body (stan/math/rev/fun/mdivide_left_tri.hpp, mdivide_left_tri_vv_vari): the value
//// x = A.triangularView<Lower>().solve(b.val()); the reverse adjB = A^T^{-1} adjX (an upper solve with A^T),
//// adjA -= adjB x^T on the lower triangle. Here the solve runs by blocks of the calculator's chunk length: each block
//// is Eigen's own triangularView<Lower>().solveInPlace on the block's diagonal piece, then Eigen's own product for
//// the rows below (block forward substitution); the reverse the same by blocks from the last (block backward
//// substitution). The values of A and b, x, x's adjoints and adjB sit in the store of the evaluation made once
//// (numbers_of_the_evaluation, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562); nothing else is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/mdivide_left_tri_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/solve_of_a_column_through_a_factor_held_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/rearrangement_run_by_chunks.hpp>
#include <algorithm>
#include <cstring>

namespace nico {
namespace chunked_functions {

class node_of_mdivide_left_tri_low_run_by_chunks final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks a_;
      matrix_operand_run_by_chunks b_;
      const double* a_values_;
      const double* x_values_;
      const double* x_adjoints_;
      double* adj_b_;
      const long K_;
      const long rows_of_a_chunk_;
      //// (cut MLT4: the columns of B, 1 for a column)
      const long columns_;
      double* g_panel_;
      const long g_panel_cols_;

      node_of_mdivide_left_tri_low_run_by_chunks(const matrix_operand_run_by_chunks& a,
                                                 const matrix_operand_run_by_chunks& b,
                                                 const double* a_values,
                                                 const double* x_values,
                                                 const double* x_adjoints,
                                                 double* adj_b,
                                                 const long K,
                                                 const long rows_of_a_chunk,
                                                 const long columns,
                                                 double* g_panel,
                                                 const long g_panel_cols)
          : stan::math::vari(0.0),
            a_(a),
            b_(b),
            a_values_(a_values),
            x_values_(x_values),
            x_adjoints_(x_adjoints),
            adj_b_(adj_b),
            K_(K),
            rows_of_a_chunk_(rows_of_a_chunk),
            columns_(columns),
            g_panel_(g_panel),
            g_panel_cols_(g_panel_cols) {}

      void chain() final {

            using map_t = Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>>;
            using col_t = Eigen::Map<Eigen::Matrix<double, -1, 1>>;
            using const_col_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;
            const long K = K_;
            //// (cut MLT6: BLAS3 TRSM + lower-triangle panel GEMM when columns_ > 1, replacing column-by-column
            ////  TRSV and the triple scalar loop. Original loops preserved below for columns_ == 1)
            if (columns_ > 1) {
                  const long elements_of_b = K * columns_;
                  if (adj_b_ != x_adjoints_ && elements_of_b > 0) {
                        std::memcpy(adj_b_, x_adjoints_, static_cast<std::size_t>(elements_of_b) * sizeof(double));
                  }
                  const Eigen::Map<const Eigen::Matrix<double, -1, -1>> A_map(a_values_, K, K);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> AdjB(adj_b_, K, columns_);
                  A_map.transpose().triangularView<Eigen::Upper>().solveInPlace(AdjB);
                  if (b_.has_vars) {
                        if (b_.nodes == nullptr) {
                              if (b_.adjoints != nullptr) {
                                    for (long s = 0; s < elements_of_b; s += rows_of_a_chunk_) {
                                          const long e = std::min(elements_of_b, s + rows_of_a_chunk_);
                                          if (e > s) {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(b_.adjoints + s, e - s)
                                                    += Eigen::Map<const Eigen::Array<double, -1, 1>>(adj_b_ + s, e - s);
                                          }
                                    }
                              }
                        } else {
                              for (long s = 0; s < elements_of_b; s += rows_of_a_chunk_) {
                                    const long e = std::min(elements_of_b, s + rows_of_a_chunk_);
                                    for (long i = s; i < e; i += 1L) b_.add_to_the_adjoint(i, adj_b_[i]);
                              }
                        }
                  }
                  if (a_.has_vars && g_panel_ != nullptr) {
                        const Eigen::Map<const Eigen::Matrix<double, -1, -1>> X_map(x_values_, K, columns_);
                        const bool a_direct_adj = (a_.nodes == nullptr && a_.adjoints != nullptr);
                        for (long j0 = 0; j0 < K; j0 += g_panel_cols_) {
                              const long m = std::min(K - j0, g_panel_cols_);
                              const long n_tail = K - j0;
                              Eigen::Map<Eigen::Matrix<double, -1, -1>> G_blk(g_panel_, n_tail, m);
                              G_blk.noalias() = AdjB.bottomRows(n_tail) * X_map.middleRows(j0, m).transpose();
                              if (a_direct_adj) {
                                    for (long jj = 0; jj < m; jj += 1L) {
                                          const long j = j0 + jj;
                                          if (K > j) {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(a_.adjoints + j + j * K, K - j)
                                                    -= Eigen::Map<const Eigen::Array<double, -1, 1>>(g_panel_ + jj * n_tail + (j - j0), K - j);
                                          }
                                    }
                              } else {
                                    for (long jj = 0; jj < m; jj += 1L) {
                                          const long j = j0 + jj;
                                          for (long i = j; i < K; i += 1L) a_.add_to_the_adjoint(i + j * K, -G_blk(i - j0, jj));
                                    }
                              }
                        }
                  }
                  return;
            }
            const long n_blocks = (K + rows_of_a_chunk_ - 1) / rows_of_a_chunk_;
            for (long c = 0; c < columns_; c += 1L) {
                  double* const adj_b_of_c = adj_b_ + c * K;
                  const double* const x_adjoints_of_c = x_adjoints_ + c * K;
                  for (long q = n_blocks - 1; q >= 0; q -= 1L) {
                        const long s = q * rows_of_a_chunk_;
                        const long m = std::min(K - s, rows_of_a_chunk_);
                        const long e = s + m;
                        col_t y(adj_b_of_c + s, m);
                        if (adj_b_of_c != x_adjoints_of_c && m > 0) {
                              std::memcpy(adj_b_of_c + s, x_adjoints_of_c + s, static_cast<std::size_t>(m) * sizeof(double));
                        }
                        if (e < K) {
                              map_t below(a_values_ + e + s * K, K - e, m, Eigen::OuterStride<>(K));
                              y.noalias() -= below.transpose() * const_col_t(adj_b_of_c + e, K - e);
                        }
                        map_t diag(a_values_ + s + s * K, m, m, Eigen::OuterStride<>(K));
                        diag.transpose().triangularView<Eigen::Upper>().solveInPlace(y);
                  }
            }
            const long elements_of_b = K * columns_;
            if (b_.has_vars) {
                  if (b_.nodes == nullptr) {
                        if (b_.adjoints != nullptr) {
                              for (long s = 0; s < elements_of_b; s += rows_of_a_chunk_) {
                                    const long e = std::min(elements_of_b, s + rows_of_a_chunk_);
                                    if (e > s) {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(b_.adjoints + s, e - s)
                                              += Eigen::Map<const Eigen::Array<double, -1, 1>>(adj_b_ + s, e - s);
                                    }
                              }
                        }
                  } else {
                        for (long s = 0; s < elements_of_b; s += rows_of_a_chunk_) {
                              const long e = std::min(elements_of_b, s + rows_of_a_chunk_);
                              for (long i = s; i < e; i += 1L) b_.add_to_the_adjoint(i, adj_b_[i]);
                        }
                  }
            }
            if (columns_ == 1 && a_.has_vars && a_.nodes == nullptr && a_.adjoints != nullptr) {
                  for (long j = 0; j < K; j += 1L) {
                        if (K > j) {
                              const double x_j = x_values_[j];
                              Eigen::Map<Eigen::Array<double, -1, 1>>(a_.adjoints + j + j * K, K - j)
                                  -= Eigen::Map<const Eigen::Array<double, -1, 1>>(adj_b_ + j, K - j) * x_j;
                        }
                  }
            } else if (a_.has_vars) {
                  for (long j = 0; j < K; j += 1L) {
                        for (long i = j; i < K; i += 1L) {
                              double product = 0.0;
                              for (long c = 0; c < columns_; c += 1L) product += adj_b_[i + c * K] * x_values_[j + c * K];
                              a_.add_to_the_adjoint(i + j * K, -product);
                        }
                  }
            }

      }

};

template <typename Result, typename TA, typename TB>
inline Result mdivide_left_tri_low_by_chunks(const TA& A,
                                             const TB& b) {

      namespace ac = ::nico::auto_chunking;
      using map_t = Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>>;
      using col_t = Eigen::Map<Eigen::Matrix<double, -1, 1>>;
      const long K = static_cast<long>(A.rows());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(K, bytes_of_a_row_of<TB>() + 16);
      matrix_operand_run_by_chunks a_o = matrix_operand_of(A);
      matrix_operand_run_by_chunks b_o = matrix_operand_of(b);
      //// (the values of A, column-major, and of x; x's adjoints; adjB of the reverse: the store of the evaluation)
      //// (cut MLT4: B's m columns, 1 for a column; x and its adjoints K m, column c at c K)
      const long columns = static_cast<long>(b.cols());
      double* const a_values = ac::numbers_of_the_evaluation(K * K);
      double* const x_values = ac::numbers_of_the_evaluation(K * columns);
      double* const x_adjoints = ac::numbers_of_the_evaluation(K * columns);
      //// (cut ML1: adjB is solved in place in x's adjoint store, which nothing reads after this node starts: the node is
      ////  made before the result is handed back)
      double* const adj_b = x_adjoints;
      const bool a_direct_vals = (a_o.nodes == nullptr && a_o.values != nullptr);
      for (long s = 0; s < K * K; s += rows_of_a_chunk) {
            const long n = std::min(K * K - s, rows_of_a_chunk);
            fill_the_elements_of(a_o, A, s, n);
            if (n > 0) {
                  if (a_direct_vals) {
                        std::memcpy(a_values + s, a_o.values + s, static_cast<std::size_t>(n) * sizeof(double));
                  } else {
                        for (long k = s; k < s + n; k += 1L) a_values[k] = a_o.value(k);
                  }
            }
      }
      const bool b_direct_vals = (b_o.nodes == nullptr && b_o.values != nullptr);
      for (long s = 0; s < K * columns; s += rows_of_a_chunk) {
            const long n = std::min(K * columns - s, rows_of_a_chunk);
            fill_the_elements_of(b_o, b, s, n);
            if (n > 0) {
                  std::memset(x_adjoints + s, 0, static_cast<std::size_t>(n) * sizeof(double));
                  if (b_direct_vals) {
                        std::memcpy(x_values + s, b_o.values + s, static_cast<std::size_t>(n) * sizeof(double));
                  } else {
                        for (long k = s; k < s + n; k += 1L) x_values[k] = b_o.value(k);
                  }
            }
      }
      //// (cut MLT6: BLAS3 TRSM when columns > 1; original column-by-column loop preserved in else)
      if (columns > 1) {
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> A_map(a_values, K, K);
            Eigen::Map<Eigen::Matrix<double, -1, -1>> X_map(x_values, K, columns);
            A_map.triangularView<Eigen::Lower>().solveInPlace(X_map);
      } else {
            //// (x = A^{-1} b, Lower: block [s, e): Eigen's own lower solve of the block, then x[e:K] -= A[e:K, s:e] x[s:e];
            ////  cut MLT4: each column of B on its own piece)
            for (long c = 0; c < columns; c++) {
                  double* const x_of_c = x_values + c * K;
                  for (long s = 0; s < K; s += rows_of_a_chunk) {
                        const long m = std::min(K - s, rows_of_a_chunk);
                        const long e = s + m;
                        col_t x_blk(x_of_c + s, m);
                        map_t diag(a_values + s + s * K, m, m, Eigen::OuterStride<>(K));
                        diag.triangularView<Eigen::Lower>().solveInPlace(x_blk);
                        if (e < K) {
                              map_t below(a_values + e + s * K, K - e, m, Eigen::OuterStride<>(K));
                              col_t(x_of_c + e, K - e).noalias() -= below * x_blk;
                        }
                  }
            }
      }
      const long g_panel_cols = std::min(K, std::max(1L, rows_of_a_chunk / std::max(1L, K)));
      double* const g_panel
          = (a_o.has_vars && columns > 1) ? ac::numbers_of_the_evaluation(K * g_panel_cols) : nullptr;
      (void)(new node_of_mdivide_left_tri_low_run_by_chunks(a_o, b_o, a_values, x_values, x_adjoints, adj_b, K,
                                                            rows_of_a_chunk, columns, g_panel, g_panel_cols));
      //// (the result holds no rows of its own: a handle onto the engine's operation over its values and adjoints, as
      ////  functions/elementwise_function_run_by_chunks.hpp returns its result; cut MLT4: a matrix held over the two
      ////  stores, as tcrossprod's result)
      //// (cut MLT5: a var_value result, made over x's two stores as var_matrix_over_two_stores_of_the_evaluation makes
      ////  one, functions/elementwise_function_run_by_chunks.hpp: a view, nothing copied)
      if constexpr (stan::is_var_matrix<Result>::value) {
            const Eigen::Map<typename Result::value_type> values_of_the_result(x_values, K, columns);
            const Eigen::Map<typename Result::value_type> adjoints_of_the_result(x_adjoints, K, columns);
            return Result(new stan::math::vari_value<typename Result::value_type>(values_of_the_result,
                                                                                 adjoints_of_the_result));
      } else if constexpr (Result::ColsAtCompileTime == 1) {
            Result result;
            ac::storage_of(result).nico_hold(ac::hold_an_arena_column_with_adjoints(x_values, x_adjoints, K, 1), K);
            return result;
      } else {
            return result_held_over_the_two_stores<Result>(x_values, x_adjoints, K, columns);
      }

}

//// ---- mdivide_left_tri<Eigen::Lower>(A, B) of a K x m column block B, A held once (agent 022, 25 Nov; #2's ruling):
//// A's values sit once per evaluation in the store as agent 089's held factor (held_factor_of_a_left_solve,
//// functions/solve_of_a_column_through_a_factor_held_once.hpp: the factor's numbers in a block of the store, K and the
//// calculator's chunk length), and every column block reads them there: no second copy of A. B is the block's m
//// columns of K new vars on the nested tape of the chunk (the engine's new_vars_of_a_chunk, operations_piece_09.hpp,
//// column j at [j K, (j + 1) K)); x is K m new vars of the same kind. Stan's own body of mdivide_left_tri_vv_vari
//// (stan/math/rev/fun/mdivide_left_tri.hpp): forward x = A.triangularView<Lower>().solve(B.val()), each column by
//// agent 089's block forward substitution (solve_with_the_lower_triangle); reverse adjB = A^T^{-1} adjX (each column by
//// solve_with_the_transposed_lower_triangle), A's adjoints -= (adjB x^T) on the lower triangle, B's adjoints += adjB.
//// A's adjoints go into the numbers given (the partials of A's operand in the store), or nowhere when A is data. The
//// working numbers, K m, are given by the caller, one block of the store reused by every column block.
class node_of_mdivide_left_tri_low_of_a_block final : public stan::math::vari {

public:
      held_factor_of_a_left_solve f_;
      double* a_adjoints_;
      const stan::math::var* b_vars_;
      const stan::math::var* x_vars_;
      const long m_;
      double* work_;

      node_of_mdivide_left_tri_low_of_a_block(const held_factor_of_a_left_solve& f,
                                              double* a_adjoints,
                                              const stan::math::var* b_vars,
                                              const stan::math::var* x_vars,
                                              const long m,
                                              double* work)
          : stan::math::vari(0.0),
            f_(f),
            a_adjoints_(a_adjoints),
            b_vars_(b_vars),
            x_vars_(x_vars),
            m_(m),
            work_(work) {}

      void chain() final {

            namespace lb = left_solve_by_blocks;
            const long K = f_.K;
            //// (adjB = A^T^{-1} adjX, column by column)
            for (long j = 0; j < m_; j++) {
                  double* adj_b_col = work_ + j * K;
                  for (long i = 0; i < K; i++) adj_b_col[i] = x_vars_[j * K + i].adj();
                  lb::solve_with_the_transposed_lower_triangle(f_.factor, K, adj_b_col, f_.rows_of_a_chunk);
            }
            //// (stock: arena_A.adj() -= (adjB * res.val().transpose()).triangularView<Lower>())
            if (a_adjoints_ != nullptr) {
                  //// (cut MLT2: x(q, j) read once through its node, not once for every i; the lower part of column q of
                  ////  A's adjoints updated as a contiguous run over i, as stock's one product; before, kept:)
                  // for (long q = 0; q < K; q++) {
                  //       for (long i = q; i < K; i++) {
                  //             double s = 0.0;
                  //             for (long j = 0; j < m_; j++) s += work_[j * K + i] * x_vars_[j * K + q].val();
                  //             a_adjoints_[i + q * K] -= s;
                  //       }
                  // }
                  for (long q = 0; q < K; q++) {
                        double* const a_col = a_adjoints_ + q * K;
                        for (long j = 0; j < m_; j++) {
                              const double x_qj = x_vars_[j * K + q].val();
                              const double* const adj_b_col = work_ + j * K;
                              for (long i = q; i < K; i++) a_col[i] -= adj_b_col[i] * x_qj;
                        }
                  }
            }
            //// (stock: arena_b.adj() += adjB)
            for (long k = 0; k < K * m_; k++) b_vars_[k].vi_->adj_ += work_[k];

      }

};

//// (the helper of before, kept: it made x as a chunk-length container on each chunk's nested tape)
//// inline ::nico::auto_chunking::new_vars_of_a_chunk mdivide_left_tri_low_of_a_block_held_once(
////     const held_factor_of_a_left_solve& f,
////     double* a_adjoints,
////     const ::nico::auto_chunking::new_vars_of_a_chunk& B,
////     const long m,
////     double* work) {
////       namespace lb = left_solve_by_blocks;
////       const long K = f.K;
////       for (long k = 0; k < K * m; k++) work[k] = B.coeff(k).val();
////       for (long j = 0; j < m; j++) lb::solve_with_the_lower_triangle(f.factor, K, work + j * K, f.rows_of_a_chunk);
////       ::nico::auto_chunking::new_vars_of_a_chunk X(K * m);
////       for (long k = 0; k < K * m; k++) new (&X.coeffRef(k)) stan::math::var(work[k]);
////       (void)(new node_of_mdivide_left_tri_low_of_a_block(f, a_adjoints, B.data(), X.data(), m, work));
////       return X;
//// }
//// (B: the block's K m vars, in a room of the store the caller took once before its chunk loop; x_room: the room the
////  K m new vars of x are made in, taken the same way, as categorical_logit_lpmf.hpp:134-135; x_room is returned. No
////  container is made here)
inline stan::math::var* mdivide_left_tri_low_of_a_block_held_once(const held_factor_of_a_left_solve& f,
                                                                 double* a_adjoints,
                                                                 const stan::math::var* B,
                                                                 const long m,
                                                                 double* work,
                                                                 stan::math::var* x_room) {

      namespace lb = left_solve_by_blocks;
      const long K = f.K;
      //// (x = A^{-1} B.val(), column by column, in the working numbers)
      for (long k = 0; k < K * m; k++) work[k] = B[k].val();
      for (long j = 0; j < m; j++) lb::solve_with_the_lower_triangle(f.factor, K, work + j * K, f.rows_of_a_chunk);
      for (long k = 0; k < K * m; k++) new (x_room + k) stan::math::var(work[k]);
      (void)(new node_of_mdivide_left_tri_low_of_a_block(f, a_adjoints, B, x_room, m, work));
      return x_room;

}

//// ---- The same block solve when B is numbers where the caller already holds them: B is taken as A is taken, its
//// values in place (element i of column j at b_values[j b_column_stride + i b_element_stride]) and, when B has vars,
//// the place its adjoints go (the same layout), never new vars of B. Stan's own body of mdivide_left_tri_vv_vari as
//// above, in stock's order: forward x = A.triangularView<Lower>().solve(B.val()); reverse adjB = A^T^{-1} adjX, A's
//// adjoints -= (adjB x^T) on the lower triangle, B's adjoints = adjB (B is read by this solve alone, so its adjoint is
//// adjB, written where the caller reads it). No container: work and x_room are the caller's rooms of the store, taken
//// once before its chunk loop.
class node_of_mdivide_left_tri_low_of_a_block_of_numbers final : public stan::math::vari {

public:
      held_factor_of_a_left_solve f_;
      double* a_adjoints_;
      double* b_adjoints_;
      const long b_element_stride_;
      const long b_column_stride_;
      const stan::math::var* x_vars_;
      const long m_;
      double* work_;

      node_of_mdivide_left_tri_low_of_a_block_of_numbers(const held_factor_of_a_left_solve& f,
                                                         double* a_adjoints,
                                                         double* b_adjoints,
                                                         const long b_element_stride,
                                                         const long b_column_stride,
                                                         const stan::math::var* x_vars,
                                                         const long m,
                                                         double* work)
          : stan::math::vari(0.0),
            f_(f),
            a_adjoints_(a_adjoints),
            b_adjoints_(b_adjoints),
            b_element_stride_(b_element_stride),
            b_column_stride_(b_column_stride),
            x_vars_(x_vars),
            m_(m),
            work_(work) {}

      void chain() final {

            namespace lb = left_solve_by_blocks;
            const long K = f_.K;
            //// (adjB = A^T^{-1} adjX, column by column)
            for (long j = 0; j < m_; j++) {
                  double* adj_b_col = work_ + j * K;
                  for (long i = 0; i < K; i++) adj_b_col[i] = x_vars_[j * K + i].adj();
                  lb::solve_with_the_transposed_lower_triangle(f_.factor, K, adj_b_col, f_.rows_of_a_chunk);
            }
            //// (stock: arena_A.adj() -= (adjB * res.val().transpose()).triangularView<Lower>())
            if (a_adjoints_ != nullptr) {
                  //// (cut MLT2: x(q, j) read once through its node, not once for every i; the lower part of column q of
                  ////  A's adjoints updated as a contiguous run over i, as stock's one product; before, kept:)
                  // for (long q = 0; q < K; q++) {
                  //       for (long i = q; i < K; i++) {
                  //             double s = 0.0;
                  //             for (long j = 0; j < m_; j++) s += work_[j * K + i] * x_vars_[j * K + q].val();
                  //             a_adjoints_[i + q * K] -= s;
                  //       }
                  // }
                  for (long q = 0; q < K; q++) {
                        double* const a_col = a_adjoints_ + q * K;
                        for (long j = 0; j < m_; j++) {
                              const double x_qj = x_vars_[j * K + q].val();
                              const double* const adj_b_col = work_ + j * K;
                              for (long i = q; i < K; i++) a_col[i] -= adj_b_col[i] * x_qj;
                        }
                  }
            }
            //// (stock: arena_b.adj() += adjB, B's adjoints starting at 0 as a new var's do)
            if (b_adjoints_ != nullptr) {
                  for (long j = 0; j < m_; j++) {
                        for (long i = 0; i < K; i++) {
                              b_adjoints_[j * b_column_stride_ + i * b_element_stride_] = work_[j * K + i];
                        }
                  }
            }

      }

};

inline stan::math::var* mdivide_left_tri_low_of_a_block_of_numbers_held_once(const held_factor_of_a_left_solve& f,
                                                                            double* a_adjoints,
                                                                            const double* b_values,
                                                                            double* b_adjoints,
                                                                            const long b_element_stride,
                                                                            const long b_column_stride,
                                                                            const long m,
                                                                            double* work,
                                                                            stan::math::var* x_room) {

      namespace lb = left_solve_by_blocks;
      const long K = f.K;
      //// (x = A^{-1} B.val(), column by column, in the working numbers)
      for (long j = 0; j < m; j++) {
            for (long i = 0; i < K; i++) work[j * K + i] = b_values[j * b_column_stride + i * b_element_stride];
      }
      for (long j = 0; j < m; j++) lb::solve_with_the_lower_triangle(f.factor, K, work + j * K, f.rows_of_a_chunk);
      for (long k = 0; k < K * m; k++) new (x_room + k) stan::math::var(work[k]);
      (void)(new node_of_mdivide_left_tri_low_of_a_block_of_numbers(f, a_adjoints, b_adjoints, b_element_stride,
                                                                    b_column_stride, x_room, m, work));
      return x_room;

}

}  // namespace chunked_functions
}  // namespace nico
