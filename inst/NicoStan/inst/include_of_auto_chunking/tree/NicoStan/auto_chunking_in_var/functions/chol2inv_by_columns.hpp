#pragma once
//// chol2inv of a K x K lower triangular matrix of vars run by columns (functions/square_matrix_of_vars_run_by_columns.hpp,
//// as functions/inverse_by_columns.hpp): Stan's own maths of stan/math/prim/fun/chol2inv.hpp, whose body for vars is
//// L_inv = mdivide_left_tri<Lower>(L) (prim/fun/mdivide_left_tri.hpp 54-64: the identity, then Eigen's
//// triangularView<Lower>().solveInPlace) and X(k, j) = X(j, k) = dot_product of the tails of the columns k and j of
//// L_inv (dot_self on the diagonal). L_inv is lower triangular, so each tail's dot product is the whole columns' one:
//// X = L_inv^T L_inv. The forward runs the same solve over the store (the identity, then the triangular solve in
//// place), and X = L_inv^T L_inv into the store. The reverse is the reverse of those calls, made a chunk of columns at a
//// time: X(k, j) and X(j, k) are one node in stock, so its adjoint is S = X.adj + X.adj^T (2 X.adj on the diagonal,
//// dot_self's); the dot products give L_inv.adj = Linv S on the entries the tails read (i >= the column), and the
//// triangular solve gives L.adj = -L_inv^T L_inv.adj L_inv^T on the lower triangle the solve reads (the upper triangle
//// of L is never read by triangularView<Lower>). Every K x K matrix of numbers (L's values and nodes, L_inv, X and its
//// adjoints, S, L_inv.adj and the product Y) sits in the store of the evaluation; the checks are stock's, in stock's
//// order (check_square, check_lower_triangular), on the values in the store.
#include <NicoStan/auto_chunking_in_var/functions/square_matrix_of_vars_run_by_columns.hpp>
#include <stan/math/prim/err/check_square.hpp>
#include <stan/math/prim/err/check_lower_triangular.hpp>
#include <algorithm>

namespace nico {
namespace chunked_functions {

//// The one node of chol2inv run by columns: its reverse is the reverse of stock's calls (see the top of the file)
class node_of_a_chol2inv_run_by_columns final : public stan::math::vari {

public:
      const square_matrix_operand L_;
      const double* L_inv_;
      const double* adjoints_of_X_;
      double* S_;
      double* adjoints_of_L_inv_;
      double* Y_;
      double* T_;
      const long K_;
      const long columns_of_a_chunk_;

      node_of_a_chol2inv_run_by_columns(const square_matrix_operand& L,
                                        const double* L_inv,
                                        const double* adjoints_of_X,
                                        double* S,
                                        double* adjoints_of_L_inv,
                                        double* Y,
                                        double* T,
                                        const long K,
                                        const long columns_of_a_chunk)
          : stan::math::vari(0.0),
            L_(L),
            L_inv_(L_inv),
            adjoints_of_X_(adjoints_of_X),
            S_(S),
            adjoints_of_L_inv_(adjoints_of_L_inv),
            Y_(Y),
            T_(T),
            K_(K),
            columns_of_a_chunk_(columns_of_a_chunk) {}

      void chain() final {

            const long K = K_;
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> L_inv(L_inv_, K, K);
            map_of_a_matrix_of_numbers S(S_, K, K);
            map_of_a_matrix_of_numbers adjoints_of_L_inv(adjoints_of_L_inv_, K, K);
            map_of_a_matrix_of_numbers Y(Y_, K, K);
            //// (S = X.adj + X.adj^T, a chunk of columns at a time, in place in X.adj (cut CI1): the pair i < j of
            ////  column j read once and written to both, the diagonal doubled)
            for (long c0 = 0; c0 < K; c0 += columns_of_a_chunk_) {
                  const long c1 = std::min(K, c0 + columns_of_a_chunk_);
                  for (long j = c0; j < c1; j++) {
                        for (long i = 0; i < j; i++) {
                              const double s = S.coeff(i, j) + S.coeff(j, i);
                              S.coeffRef(i, j) = s;
                              S.coeffRef(j, i) = s;
                        }
                        S.coeffRef(j, j) *= 2.0;
                  }
            }
            //// (the dot products' reverse: L_inv.adj(:, J) = L_inv S(:, J), kept on the rows the tails read, i >= j)
            for (long c0 = 0; c0 < K; c0 += columns_of_a_chunk_) {
                  const long n = std::min(columns_of_a_chunk_, K - c0);
                  adjoints_of_L_inv.middleCols(c0, n).noalias() = L_inv * S.middleCols(c0, n);
                  for (long jj = 0; jj < n; jj++) {
                        for (long i = 0; i < c0 + jj; i++) adjoints_of_L_inv.coeffRef(i, c0 + jj) = 0.0;
                  }
            }
            //// (the triangular solve's reverse: L.adj = -L_inv^T L_inv.adj L_inv^T on the lower triangle: Y = L_inv^T
            ////  L_inv.adj once, then the columns J of L.adj take -Y L_inv(J, :)^T)
            Y.noalias() = L_inv.transpose() * adjoints_of_L_inv;
            for (long c0 = 0; c0 < K; c0 += columns_of_a_chunk_) {
                  const long n = std::min(columns_of_a_chunk_, K - c0);
                  map_of_a_matrix_of_numbers T(T_, K, n);
                  T.noalias() = Y * L_inv.middleRows(c0, n).transpose();
                  for (long jj = 0; jj < n; jj++) {
                        for (long i = c0 + jj; i < K; i++) L_.add_to_the_adjoint(i + (c0 + jj) * K, -T.coeff(i, jj));
                  }
            }

      }

};

template <typename T>
inline stan::plain_type_t<T> chol2inv_by_chunks(const T& L) {

      namespace ac = ::nico::auto_chunking;
      using result_t = stan::plain_type_t<T>;
      const long K = static_cast<long>(L.rows());
      stan::math::check_square("chol2inv", "L", L);
      //// (cut CC1: a chunk of columns is the calculator's elements of one chunk over K elements a column, as
      ////  lkj_cov_lpdf.hpp :70-72; min(K, a chunk's elements) put every column in one chunk)
      const long columns_of_a_chunk = std::max(1L, rows_of_a_chunk_by_the_calculator(K * K, 16) / std::max(1L, K));
      square_matrix_operand o;
      double* const values_of_L = values_of_a_square_matrix_in_the_store(L, o, columns_of_a_chunk);
      const map_of_a_matrix_of_numbers L_values(values_of_L, K, K);
      stan::math::check_lower_triangular("chol2inv", "L", L_values);
      //// (stock's mdivide_left_tri<Lower>(L): b = Identity(n, n), then L.triangularView<Lower>().solveInPlace(b))
      double* const L_inv = ac::numbers_of_the_evaluation(K * K);
      map_of_a_matrix_of_numbers b(L_inv, K, K);
      for (long c0 = 0; c0 < K; c0 += columns_of_a_chunk) {
            const long c1 = std::min(K, c0 + columns_of_a_chunk);
            for (long j = c0; j < c1; j++) {
                  for (long i = 0; i < K; i++) b.coeffRef(i, j) = (i == j) ? 1.0 : 0.0;
            }
      }
      L_values.template triangularView<Eigen::Lower>().solveInPlace(b);
      //// (X = L_inv^T L_inv, the dot products of stock's loop)
      double* const X = ac::numbers_of_the_evaluation(K * K);
      map_of_a_matrix_of_numbers x(X, K, K);
      x.noalias() = b.transpose() * b;
      double* const adjoints_of_X = zeros_in_the_store(K * K, columns_of_a_chunk * K);
      //// (cut CI1: S is made in place in the result's adjoint store, which nothing reads after this node starts: the
      ////  node is made before the result is handed back)
      double* const S = adjoints_of_X;
      //// (cut CI3: L_inv.adj over L's values, read by nothing after the solve and assigned in full by the reverse;
      ////  cut CI2: Y over S, read by nothing after L_inv S)
      double* const adjoints_of_L_inv = values_of_L;
      double* const Y = S;
      double* const T_of_a_chunk = ac::numbers_of_the_evaluation(K * columns_of_a_chunk);
      (void)(new node_of_a_chol2inv_run_by_columns(o, L_inv, adjoints_of_X, S, adjoints_of_L_inv, Y, T_of_a_chunk, K,
                                                   columns_of_a_chunk));
      return result_over_two_stores<result_t>(X, adjoints_of_X, K, K);

}

}  // namespace chunked_functions
}  // namespace nico
