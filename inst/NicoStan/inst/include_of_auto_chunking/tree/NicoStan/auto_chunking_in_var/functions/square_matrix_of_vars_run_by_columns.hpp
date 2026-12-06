#pragma once
//// A square K x K matrix of vars run by columns (the one design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562), for the symmetric eigen functions and inverse (functions/eigenvalues_sym_by_columns.hpp,
//// eigenvectors_sym_by_columns.hpp, eigendecompose_sym_by_columns.hpp, inverse_by_columns.hpp). Every matrix of K x K
//// numbers (the matrix's values and its nodes, the factor, the results' values and adjoints, the reverse's pieces) sits
//// in the store of the evaluation made once (numbers_of_the_evaluation). The factor is made by Eigen's own steps, the
//// steps Stan's own body runs through Eigen (SelfAdjointEigenSolver::compute, SelfAdjointEigenSolver.h 420-468, with
//// tridiagonalization_inplace, Tridiagonalization.h 349-376 and 441-456; PartialPivLU::compute and _solve_impl,
//// PartialPivLU.h 225-241 and 505-530), run over views (Eigen::Map) of the store, not over matrices of their own. The
//// reverse runs column by column, the calculator's chunk of columns at a time (rows_of_a_chunk_by_the_calculator,
//// chunk_size_of), each chunk Stan's own reverse expression of that name for its columns. Eigen's own products and
//// solves keep their own cache-sized blocking buffers.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stochastic_column_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_of_var_value_matrices.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_1.hpp>
#include <stan/math/prim/err/check_symmetric.hpp>
#include <algorithm>
#include <type_traits>

namespace nico {
namespace chunked_functions {

using map_of_a_matrix_of_numbers = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
using map_of_a_column_of_numbers = Eigen::Map<Eigen::Matrix<double, -1, 1>>;

//// (a square matrix of vars as the reverse reads it: a var_value's block of adjoints, or the nodes of a plain matrix
////  of vars, kept in the store of the evaluation in the forward (as Stan's own body keeps them in its arena copy, so a
////  model that writes the matrix again before the reverse leaves them as they were); element (i, j) at i + j K)
struct square_matrix_operand {

      double* adjoints = nullptr;
      stan::math::vari** nodes = nullptr;
      long K = 0;

      inline void add_to_the_adjoint(const long k,
                                     const double x) const {

            if (nodes != nullptr) {
                  nodes[k]->adj_ += x;
            } else {
                  adjoints[k] += x;
            }

      }

};
template <typename T>
inline bool square_matrix_runs_by_chunks(const T& m) {

      namespace ac = ::nico::auto_chunking;
      using D = std::decay_t<T>;
      if constexpr (is_a_var_value_of_a_plain_matrix<D>::value) {
            if constexpr (std::is_same<typename D::value_type, Eigen::Matrix<double, -1, -1>>::value) {
                  return m.rows() == m.cols() && m.size() > 0 && runs_by_chunks(static_cast<long>(m.size()));
            } else {
                  return false;
            }
      } else if constexpr (std::is_same<D, ac::var_matrix>::value) {
            // return m.rows() == m.cols() && m.size() > 0 && runs_by_chunks(static_cast<long>(m.size()))
            //        && free_values_are_read_by_chunks(m);
            if (!(m.rows() == m.cols() && m.size() > 0 && runs_by_chunks(static_cast<long>(m.size())))) return false;
            if (free_values_are_read_by_chunks(m)) return true;
            //// (a matrix the engine holds in columns or rows runs by chunks when every line is one operand_of reads where
            ////  it is: the first loop of read_a_matrix_held_in_columns_or_rows, operands_of_a_function_run_by_chunks.hpp
            ////  1056-1062, which puts nothing on the tape and takes nothing from the store)
            const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(m);
            const bool in_columns = st.nico_in_columns();
            const bool in_rows = st.nico_in_rows();
            if (!in_columns && !in_rows) return false;
            if (ac::is_gp_tagged_storage(st)) return false;
            const long lines = in_columns ? static_cast<long>(m.cols()) : static_cast<long>(m.rows());
            const long length = in_columns ? static_cast<long>(m.rows()) : static_cast<long>(m.cols());
            for (long l = 0; l < lines; l++) {
                  const std::uintptr_t h = in_columns ? st.nico_operation_of_the_column(l) : st.nico_operation_of_the_row(l);
                  ac::operation_is_shared(h);
                  ac::var_vector line;
                  ac::storage_of(line).nico_hold(h, length);
                  if (!rows_are_read_by_chunks(line)) return false;
            }
            return true;
      } else {
            return false;
      }

}
//// (the matrix's values into a K x K store of the evaluation, and for a plain matrix of vars its nodes into another,
////  a chunk of columns at a time)
template <typename T>
inline double* values_of_a_square_matrix_in_the_store(const T& m,
                                                      square_matrix_operand& o,
                                                      const long columns_of_a_chunk) {

      namespace ac = ::nico::auto_chunking;
      const long K = static_cast<long>(m.rows());
      o.K = K;
      if constexpr (stan::is_var_matrix<std::decay_t<T>>::value) {
            double* const store = ac::numbers_of_the_evaluation(K * K);
            const double* const values = m.vi_->val_.data();
            o.adjoints = m.vi_->adj_.data();
            for (long c0 = 0; c0 < K; c0 += columns_of_a_chunk) {
                  const long c1 = std::min(K, c0 + columns_of_a_chunk);
                  for (long k = c0 * K; k < c1 * K; k++) store[k] = values[k];
            }
            return store;
      } else {
            //// (a matrix the engine holds in columns or rows: read a line at a time by matrix_operand_of; if
            ////  read_a_matrix_held_in_columns_or_rows allocated a fresh values store of its own (values_in_the_store),
            ////  reuse it in place instead of allocating and copying a second K x K store)
            if constexpr (std::is_same<std::decay_t<T>, ac::var_matrix>::value) {
                  const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(m);
                  if ((st.nico_in_columns() || st.nico_in_rows()) && !ac::is_gp_tagged_storage(st)) {
                        const matrix_operand_run_by_chunks held = matrix_operand_of(m);
                        if (held.held_in_columns_or_rows) {
                              o.adjoints = held.adjoints;
                              o.nodes = nullptr;
                              if (held.values_in_the_store) {
                                    return const_cast<double*>(held.values);
                              }
                              double* const store = ac::numbers_of_the_evaluation(K * K);
                              for (long c0 = 0; c0 < K; c0 += columns_of_a_chunk) {
                                    const long c1 = std::min(K, c0 + columns_of_a_chunk);
                                    for (long k = c0 * K; k < c1 * K; k++) store[k] = held.values[k];
                              }
                              return store;
                        }
                  }
            }
            double* const store = ac::numbers_of_the_evaluation(K * K);
            static_assert(sizeof(stan::math::vari*) == sizeof(double), "a node's pointer fits in one number");
            o.nodes = reinterpret_cast<stan::math::vari**>(ac::numbers_of_the_evaluation(K * K));
            const stan::math::var* const vars = m.data();
            for (long c0 = 0; c0 < K; c0 += columns_of_a_chunk) {
                  const long c1 = std::min(K, c0 + columns_of_a_chunk);
                  for (long k = c0 * K; k < c1 * K; k++) {
                        o.nodes[k] = vars[k].vi_;
                        store[k] = vars[k].vi_->val_;
                  }
            }
            return store;
      }

}
//// (a result of K x C numbers over two stores of the evaluation: a column (C = 1) or a matrix of vars the engine holds,
////  or a var_value, as the input is a plain matrix of vars or a var_value)
template <typename Result>
inline Result result_over_two_stores(double* values,
                                     double* adjoints,
                                     const long K,
                                     const long C) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (stan::is_var_matrix<Result>::value) {
            return var_value_over_two_stores<typename Result::value_type>(values, adjoints, K, C);
      } else if constexpr (std::is_same<Result, ac::var_vector>::value) {
            Result result;
            ac::storage_of(result).nico_hold(ac::hold_an_arena_column_with_adjoints(values, adjoints, K, 1), K);
            return result;
      } else {
            Result result;
            hold_a_matrix_over_two_stores_of_the_evaluation(result, values, adjoints, K, C);
            return result;
      }

}
inline double* zeros_in_the_store(const long n,
                                  const long chunk) {

      double* const store = ::nico::auto_chunking::numbers_of_the_evaluation(n);
      for (long s = 0; s < n; s += chunk) {
            const long e = std::min(n, s + chunk);
            for (long i = s; i < e; i++) store[i] = 0.0;
      }
      return store;

}
//// Eigen's own SelfAdjointEigenSolver::compute (ComputeEigenvectors, the option Stan's own body takes), in place over
//// the store: on entry A holds the matrix (its lower part read), on return A holds the eigenvectors and lambda the
//// eigenvalues, ascending, as Stan's body gets them
inline void symmetric_eigen_solver_in_the_store(double* A,
                                                double* lambda,
                                                const long K) {

      map_of_a_matrix_of_numbers mat(A, K, K);
      map_of_a_column_of_numbers diag(lambda, K);
      if (K == 1) {
            diag.coeffRef(0) = mat.coeff(0, 0);
            mat.coeffRef(0, 0) = 1.0;
            return;
      }
      //// (mat = matrix.triangularView<Lower>(), scaled to [-1, 1])
      mat.template triangularView<Eigen::StrictlyUpper>().setZero();
      double scale = mat.cwiseAbs().maxCoeff();
      if (scale == 0.0) scale = 1.0;
      mat.template triangularView<Eigen::Lower>() /= scale;
      map_of_a_column_of_numbers subdiag(::nico::auto_chunking::numbers_of_the_evaluation(K - 1), K - 1);
      map_of_a_column_of_numbers hcoeffs(::nico::auto_chunking::numbers_of_the_evaluation(K - 1), K - 1);
      map_of_a_column_of_numbers work(::nico::auto_chunking::numbers_of_the_evaluation(K), K);
      //// (tridiagonalization_inplace_selector::run of the dynamic size: the Householder reduction in place, the
      ////  diagonals read off, Q made in place from the reflectors, Eigen's evalTo with its workspace given)
      Eigen::internal::tridiagonalization_inplace(mat, hcoeffs);
      diag = mat.diagonal();
      subdiag = mat.template diagonal<-1>();
      Eigen::HouseholderSequence<map_of_a_matrix_of_numbers, map_of_a_column_of_numbers> q(mat, hcoeffs);
      q.setLength(K - 1);
      q.setShift(1);
      q.evalTo(mat, work);
      Eigen::internal::computeFromTridiagonal_impl(diag, subdiag, 30, true, mat);
      diag *= scale;

}
//// Eigen's own inverse of a dynamic matrix (compute_inverse: partialPivLu().inverse()), over the store: on entry LU
//// holds the matrix, on return its LU factor, and X the inverse (P times the identity, then the unit lower and upper
//// triangular solves in place, PartialPivLU::_solve_impl)
inline void inverse_in_the_store(double* LU,
                                 double* X,
                                 const long K) {

      int* const transpositions = reinterpret_cast<int*>(::nico::auto_chunking::numbers_of_the_evaluation(K / 2 + 1));
      int number_of_transpositions = 0;
      Eigen::internal::partial_lu_impl<double, Eigen::ColMajor, int>::blocked_lu(K, K, LU, K, transpositions,
                                                                                 number_of_transpositions);
      map_of_a_matrix_of_numbers x(X, K, K);
      x.setIdentity();
      for (long k = 0; k < K; k++) {
            if (transpositions[k] != k) x.row(k).swap(x.row(transpositions[k]));
      }
      map_of_a_matrix_of_numbers lu(LU, K, K);
      lu.template triangularView<Eigen::UnitLower>().solveInPlace(x);
      lu.template triangularView<Eigen::Upper>().solveInPlace(x);

}
//// The one node of a symmetric eigen function run by columns: its reverse is Stan's own,
//// m.adj += V (diag(lambda.adj) + F o (V^T V.adj)) V^T, F(i, j) = 1 / (lambda_j - lambda_i) off the diagonal
//// (eigenvalues_sym: the first term only; eigenvectors_sym: the second only; eigendecompose_sym: both), made a chunk of
//// columns of m at a time: the columns J of m.adj take V (B V(J, :)^T)
class node_of_a_symmetric_eigen_run_by_columns final : public stan::math::vari {

public:
      const square_matrix_operand m_;
      const double* V_;
      const double* lambda_;
      const double* adjoints_of_lambda_;
      const double* adjoints_of_V_;
      double* B_;
      double* T_;
      double* G_;
      const long K_;
      const long columns_of_a_chunk_;

      node_of_a_symmetric_eigen_run_by_columns(const square_matrix_operand& m,
                                               const double* V,
                                               const double* lambda,
                                               const double* adjoints_of_lambda,
                                               const double* adjoints_of_V,
                                               double* B,
                                               double* T,
                                               double* G,
                                               const long K,
                                               const long columns_of_a_chunk)
          : stan::math::vari(0.0),
            m_(m),
            V_(V),
            lambda_(lambda),
            adjoints_of_lambda_(adjoints_of_lambda),
            adjoints_of_V_(adjoints_of_V),
            B_(B),
            T_(T),
            G_(G),
            K_(K),
            columns_of_a_chunk_(columns_of_a_chunk) {}

      void chain() final {

            const long K = K_;
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> V(V_, K, K);
            //// (no adjoints of V, as eigenvalues_sym: B is diag(lambda.adj), so each chunk's T is V(J, :)^T scaled by
            ////  lambda.adj, as stock's reverse eigenvecs * eigenvals.adj().asDiagonal() * eigenvecs.transpose() applies
            ////  the diagonal as a scaling (rev/fun/eigenvalues_sym.hpp); then G = V T as below)
            if (adjoints_of_V_ == nullptr && adjoints_of_lambda_ != nullptr) {
                  const Eigen::Map<const Eigen::Matrix<double, -1, 1>> adjoints_of_lambda(adjoints_of_lambda_, K);
                  for (long c0 = 0; c0 < K; c0 += columns_of_a_chunk_) {
                        const long n = std::min(columns_of_a_chunk_, K - c0);
                        map_of_a_matrix_of_numbers T(T_, K, n);
                        map_of_a_matrix_of_numbers G(G_, K, n);
                        T.noalias() = adjoints_of_lambda.asDiagonal() * V.middleRows(c0, n).transpose();
                        G.noalias() = V * T;
                        for (long jj = 0; jj < n; jj++) {
                              for (long i = 0; i < K; i++) m_.add_to_the_adjoint(i + (c0 + jj) * K, G.coeff(i, jj));
                        }
                  }
                  return;
            }
            map_of_a_matrix_of_numbers B(B_, K, K);
            if (adjoints_of_V_ != nullptr) {
                  const Eigen::Map<const Eigen::Matrix<double, -1, -1>> adjoints_of_V(adjoints_of_V_, K, K);
                  B.noalias() = V.transpose() * adjoints_of_V;
                  for (long j = 0; j < K; j++) {
                        for (long i = 0; i < K; i++) {
                              B.coeffRef(i, j) = (i == j) ? 0.0 : B.coeff(i, j) * (1.0 / (lambda_[j] - lambda_[i]));
                        }
                  }
            } else {
                  B.setZero();
            }
            if (adjoints_of_lambda_ != nullptr) {
                  for (long i = 0; i < K; i++) B.coeffRef(i, i) += adjoints_of_lambda_[i];
            }
            for (long c0 = 0; c0 < K; c0 += columns_of_a_chunk_) {
                  const long n = std::min(columns_of_a_chunk_, K - c0);
                  map_of_a_matrix_of_numbers T(T_, K, n);
                  map_of_a_matrix_of_numbers G(G_, K, n);
                  T.noalias() = B * V.middleRows(c0, n).transpose();
                  G.noalias() = V * T;
                  for (long jj = 0; jj < n; jj++) {
                        for (long i = 0; i < K; i++) m_.add_to_the_adjoint(i + (c0 + jj) * K, G.coeff(i, jj));
                  }
            }

      }

};
//// The one node of inverse run by columns: its reverse is Stan's own, m.adj -= R^T R.adj R^T, made a chunk of columns
//// of m at a time: Y = R^T R.adj once, then the columns J of m.adj take -Y R(J, :)^T
class node_of_an_inverse_run_by_columns final : public stan::math::vari {

public:
      const square_matrix_operand m_;
      const double* R_;
      const double* adjoints_of_R_;
      double* Y_;
      double* T_;
      const long K_;
      const long columns_of_a_chunk_;

      node_of_an_inverse_run_by_columns(const square_matrix_operand& m,
                                        const double* R,
                                        const double* adjoints_of_R,
                                        double* Y,
                                        double* T,
                                        const long K,
                                        const long columns_of_a_chunk)
          : stan::math::vari(0.0),
            m_(m),
            R_(R),
            adjoints_of_R_(adjoints_of_R),
            Y_(Y),
            T_(T),
            K_(K),
            columns_of_a_chunk_(columns_of_a_chunk) {}

      void chain() final {

            const long K = K_;
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> R(R_, K, K);
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> adjoints_of_R(adjoints_of_R_, K, K);
            map_of_a_matrix_of_numbers Y(Y_, K, K);
            Y.noalias() = R.transpose() * adjoints_of_R;
            //// (the columns J of m.adj take -Y R(J, :)^T, a chunk of columns at a time, in T_, the K x K LU store of the
            ////  forward, which nothing reads after inverse_in_the_store (cut IV1's store), a K x n view of it a chunk)
            for (long c0 = 0; c0 < K; c0 += columns_of_a_chunk_) {
                  const long n = std::min(columns_of_a_chunk_, K - c0);
                  map_of_a_matrix_of_numbers T(T_, K, n);
                  T.noalias() = Y * R.middleRows(c0, n).transpose();
                  for (long jj = 0; jj < n; jj++) {
                        for (long i = 0; i < K; i++) m_.add_to_the_adjoint(i + (c0 + jj) * K, -T.coeff(i, jj));
                  }
            }

      }

};
//// (the symmetric eigen solve of m run by columns, its node made; the eigenvectors in V, the eigenvalues in lambda,
////  the adjoints' stores of the results asked for zeroed, given back for the results)
struct stores_of_a_symmetric_eigen {

      double* V = nullptr;
      double* lambda = nullptr;
      double* adjoints_of_V = nullptr;
      double* adjoints_of_lambda = nullptr;
      long K = 0;

};
template <typename T>
inline stores_of_a_symmetric_eigen symmetric_eigen_run_by_columns(const T& m,
                                                                  const bool with_values,
                                                                  const bool with_vectors) {

      namespace ac = ::nico::auto_chunking;
      const long K = static_cast<long>(m.rows());
      //// (cut CC1: a chunk of columns is the calculator's elements of one chunk over K elements a column, as
      ////  lkj_cov_lpdf.hpp :70-72; min(K, a chunk's elements) put every column in one chunk)
      const long columns_of_a_chunk = std::max(1L, rows_of_a_chunk_by_the_calculator(K * K, 16) / std::max(1L, K));
      square_matrix_operand o;
      stores_of_a_symmetric_eigen s;
      s.K = K;
      s.V = values_of_a_square_matrix_in_the_store(m, o, columns_of_a_chunk);
      //// (stock's own check_symmetric of m, eigenvalues_sym.hpp / eigenvectors_sym.hpp / eigendecompose_sym.hpp, on the K x K
      ////  values in the store before the solve overwrites them, never on the held m whole)
      stan::math::check_symmetric(with_vectors ? (with_values ? "eigendecompose_sym" : "eigenvectors_sym") : "eigenvalues_sym",
                                  "m",
                                  map_of_a_matrix_of_numbers(s.V, K, K));
      s.lambda = ac::numbers_of_the_evaluation(K);
      symmetric_eigen_solver_in_the_store(s.V, s.lambda, K);
      if (with_values) s.adjoints_of_lambda = zeros_in_the_store(K, columns_of_a_chunk);
      if (with_vectors) s.adjoints_of_V = zeros_in_the_store(K * K, columns_of_a_chunk * K);
      //// (cut EV2: B only when the vectors are given; without them the reverse returns before B is read)
      double* const B = with_vectors ? ac::numbers_of_the_evaluation(K * K) : nullptr;
      double* const T_of_the_chunk = ac::numbers_of_the_evaluation(K * columns_of_a_chunk);
      double* const G = ac::numbers_of_the_evaluation(K * columns_of_a_chunk);
      (void)(new node_of_a_symmetric_eigen_run_by_columns(o, s.V, s.lambda, s.adjoints_of_lambda, s.adjoints_of_V, B,
                                                          T_of_the_chunk, G, K, columns_of_a_chunk));
      return s;

}

}  // namespace chunked_functions
}  // namespace nico
