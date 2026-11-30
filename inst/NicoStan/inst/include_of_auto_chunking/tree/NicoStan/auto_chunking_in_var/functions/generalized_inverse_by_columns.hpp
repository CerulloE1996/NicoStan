#pragma once
//// generalized_inverse of an m x n (m != n) matrix of vars run by columns (the one design of
//// functions/square_matrix_of_vars_run_by_columns.hpp, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's
//// own maths of stan/math/rev/fun/generalized_inverse.hpp, its two non-square branches,
////   rows < cols: inv_G = (G G^T).ldlt().solve(G).transpose(),
////   rows > cols: inv_G = (G^T G).ldlt().solve(G^T),
//// the LDLT and its solve by agent 077's ldlt_in_place_of_a_block and solve_in_place_by_the_ldlt_of_a_block
//// (functions/inv_wishart_rng.hpp: Eigen's own ldlt_inplace<Lower>::unblocked and LDLT.h _solve_impl_transposed step for
//// step) over views (Eigen::Map) of the store of the evaluation made once (numbers_of_the_evaluation); and its reverse,
//// Stan's own internal::generalized_inverse_lambda (rev/fun/generalized_inverse.hpp 26-41),
////   G.adj += -(P^T P.adj P^T) + (I - G P) P.adj^T P P^T + P^T P P.adj^T (I - P G),   P = inv_G,
//// made a chunk of columns of G at a time (the calculator's chunk, rows_of_a_chunk_by_the_calculator, as
//// inverse_by_columns.hpp takes it): the columns J of each of stock's three terms, each grouped left to right as
//// stock's expression groups it, added in stock's order (see chain() below).
//// The square branch (Eigen's CompleteOrthogonalDecomposition rank test) is not taken here: it stops by name
//// (stop_if_stans_whole_body_would_run, in the wiring) before Stan's own body.
#include <NicoStan/auto_chunking_in_var/functions/square_matrix_of_vars_run_by_columns.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_wishart_rng.hpp>
#include <algorithm>
#include <type_traits>

namespace nico {
namespace chunked_functions {

//// (a non-square var_value matrix or plain matrix of vars of more than min(50, chunk_size) elements, read by chunks;
////  the test of square_matrix_runs_by_chunks with rows != cols)
template <typename T>
inline bool generalized_inverse_runs_by_chunks(const T& G) {

      namespace ac = ::nico::auto_chunking;
      using D = std::decay_t<T>;
      if constexpr (is_a_var_value_of_a_plain_matrix<D>::value) {
            if constexpr (std::is_same<typename D::value_type, Eigen::Matrix<double, -1, -1>>::value) {
                  return G.rows() != G.cols() && G.size() > 0 && runs_by_chunks(static_cast<long>(G.size()));
            } else {
                  return false;
            }
      } else if constexpr (std::is_same<D, ac::var_matrix>::value) {
            return G.rows() != G.cols() && G.size() > 0 && runs_by_chunks(static_cast<long>(G.size()))
                   && free_values_are_read_by_chunks(G);
      } else {
            return false;
      }

}
//// (the m x n matrix's values into an m x n store of the evaluation, and for a plain matrix of vars its nodes into
////  another, a chunk of columns at a time: values_of_a_square_matrix_in_the_store with rows and columns apart)
template <typename T>
inline double* values_of_a_matrix_of_vars_in_the_store(const T& G,
                                                       square_matrix_operand& o,
                                                       const long columns_of_a_chunk) {

      namespace ac = ::nico::auto_chunking;
      const long m = static_cast<long>(G.rows());
      const long n = static_cast<long>(G.cols());
      o.K = m;
      double* const store = ac::numbers_of_the_evaluation(m * n);
      if constexpr (stan::is_var_matrix<std::decay_t<T>>::value) {
            const double* const values = G.vi_->val_.data();
            o.adjoints = G.vi_->adj_.data();
            for (long c0 = 0; c0 < n; c0 += columns_of_a_chunk) {
                  const long c1 = std::min(n, c0 + columns_of_a_chunk);
                  for (long k = c0 * m; k < c1 * m; k++) store[k] = values[k];
            }
      } else {
            static_assert(sizeof(stan::math::vari*) == sizeof(double), "a node's pointer fits in one number");
            o.nodes = reinterpret_cast<stan::math::vari**>(ac::numbers_of_the_evaluation(m * n));
            const stan::math::var* const vars = G.data();
            for (long c0 = 0; c0 < n; c0 += columns_of_a_chunk) {
                  const long c1 = std::min(n, c0 + columns_of_a_chunk);
                  for (long k = c0 * m; k < c1 * m; k++) {
                        o.nodes[k] = vars[k].vi_;
                        store[k] = vars[k].vi_->val_;
                  }
            }
      }
      return store;

}
//// The one node of generalized_inverse run by columns: its reverse is Stan's own generalized_inverse_lambda, made a
//// chunk of columns of G at a time (see the top of this file)
class node_of_a_generalized_inverse_run_by_columns final : public stan::math::vari {

public:
      const square_matrix_operand G_;
      const double* values_of_G_;
      const double* P_;
      const double* adjoints_of_P_;
      double* S1_;
      double* S2_;
      double* S3_;
      double* W_;
      double* W3_;
      double* T_;
      double* Q_;
      const long m_;
      const long n_;
      const long columns_of_a_chunk_;

      node_of_a_generalized_inverse_run_by_columns(const square_matrix_operand& G,
                                                   const double* values_of_G,
                                                   const double* P,
                                                   const double* adjoints_of_P,
                                                   double* S1,
                                                   double* S2,
                                                   double* S3,
                                                   double* W,
                                                   double* W3,
                                                   double* T,
                                                   double* Q,
                                                   const long m,
                                                   const long n,
                                                   const long columns_of_a_chunk)
          : stan::math::vari(0.0),
            G_(G),
            values_of_G_(values_of_G),
            P_(P),
            adjoints_of_P_(adjoints_of_P),
            S1_(S1),
            S2_(S2),
            S3_(S3),
            W_(W),
            W3_(W3),
            T_(T),
            Q_(Q),
            m_(m),
            n_(n),
            columns_of_a_chunk_(columns_of_a_chunk) {}

      void chain() final {

            const long m = m_;
            const long n = n_;
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> G(values_of_G_, m, n);
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> P(P_, n, m);
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> adjoints_of_P(adjoints_of_P_, n, m);
            map_of_a_matrix_of_numbers S1(S1_, m, m);
            map_of_a_matrix_of_numbers S2(S2_, m, m);
            map_of_a_matrix_of_numbers S3(S3_, m, m);
            map_of_a_matrix_of_numbers W(W_, m, n);
            map_of_a_matrix_of_numbers W3(W3_, m, n);
            //// (stock's three terms, each grouped as stock's expression groups it, left to right; only their columns J
            ////  are made, a chunk at a time:
            ////   term 1 = -((P^T P.adj) P^T)(:, J)                    = -(S1 P(J, :)^T)
            ////   term 2 = ((((I - G P) P.adj^T) P) P^T)(:, J)         = S3 P(J, :)^T
            ////   term 3 = (((P^T P) P.adj^T) (I - P G))(:, J)          = W3 (I - P G)(:, J),
            ////  added in stock's order, term 1 + term 2, then + term 3)
            //// (S1 = P^T P.adj)
            S1.noalias() = P.transpose() * adjoints_of_P;
            //// (S2 = -G P + I, stock's Identity(G.rows(), inv_G.cols()))
            S2.noalias() = -(G * P);
            S2.diagonal().array() += 1.0;
            //// (W = (-G P + I) P.adj^T, then S3 = W P)
            W.noalias() = S2 * adjoints_of_P.transpose();
            S3.noalias() = W * P;
            //// (S2 = P^T P, then W3 = (P^T P) P.adj^T)
            S2.noalias() = P.transpose() * P;
            W3.noalias() = S2 * adjoints_of_P.transpose();
            for (long c0 = 0; c0 < n; c0 += columns_of_a_chunk_) {
                  const long nn = std::min(columns_of_a_chunk_, n - c0);
                  map_of_a_matrix_of_numbers T(T_, m, nn);
                  //// (Q = (-P G + I)(:, J), stock's Identity(inv_G.rows(), G.cols()), its columns J)
                  map_of_a_matrix_of_numbers Q(Q_, n, nn);
                  Q.noalias() = -(P * G.middleCols(c0, nn));
                  for (long jj = 0; jj < nn; jj++) Q.coeffRef(c0 + jj, jj) += 1.0;
                  T.noalias() = -(S1 * P.middleRows(c0, nn).transpose());
                  T.noalias() += S3 * P.middleRows(c0, nn).transpose();
                  T.noalias() += W3 * Q;
                  for (long jj = 0; jj < nn; jj++) {
                        for (long i = 0; i < m; i++) G_.add_to_the_adjoint(i + (c0 + jj) * m, T.coeff(i, jj));
                  }
            }

      }

};
//// Stan's own generalized_inverse of rev/fun/generalized_inverse.hpp for rows != cols, by chunks of columns
template <typename T>
inline stan::promote_var_matrix_t<T, T> generalized_inverse_by_chunks(const T& G) {

      namespace ac = ::nico::auto_chunking;
      using result_t = stan::promote_var_matrix_t<T, T>;
      const long m = static_cast<long>(G.rows());
      const long n = static_cast<long>(G.cols());
      //// (cut CC1: a chunk of columns is the calculator's elements of one chunk over m elements a column, as
      ////  lkj_cov_lpdf.hpp :70-72; min(n, a chunk's elements) put every column in one chunk)
      const long columns_of_a_chunk = std::max(1L, rows_of_a_chunk_by_the_calculator(m * n, 16) / std::max(1L, m));
      square_matrix_operand o;
      double* const values_of_G = values_of_a_matrix_of_vars_in_the_store(G, o, columns_of_a_chunk);
      const Eigen::Map<const Eigen::Matrix<double, -1, -1>> g(values_of_G, m, n);
      double* const P = ac::numbers_of_the_evaluation(n * m);
      map_of_a_matrix_of_numbers p(P, n, m);
      int* transpositions_of_the_gram = nullptr;
      bool gram_is_positive = false;
      if (m < n) {
            //// (G G^T, m x m; X = (G G^T)^-1 G, m x n; P = X^T)
            map_of_a_matrix_of_numbers gram(ac::numbers_of_the_evaluation(m * m), m, m);
            gram.noalias() = g * g.transpose();
            map_of_a_matrix_of_numbers x(ac::numbers_of_the_evaluation(m * n), m, n);
            for (long c0 = 0; c0 < n; c0 += columns_of_a_chunk) {
                  const long nn = std::min(columns_of_a_chunk, n - c0);
                  x.middleCols(c0, nn) = g.middleCols(c0, nn);
            }
            (void)ldlt_in_place_of_a_block(gram, transpositions_of_the_gram, gram_is_positive);
            solve_in_place_by_the_ldlt_of_a_block(gram, transpositions_of_the_gram, x);
            for (long c0 = 0; c0 < n; c0 += columns_of_a_chunk) {
                  const long nn = std::min(columns_of_a_chunk, n - c0);
                  p.middleRows(c0, nn) = x.middleCols(c0, nn).transpose();
            }
      } else {
            //// (G^T G, n x n; P = (G^T G)^-1 G^T, n x m)
            map_of_a_matrix_of_numbers gram(ac::numbers_of_the_evaluation(n * n), n, n);
            gram.noalias() = g.transpose() * g;
            for (long c0 = 0; c0 < n; c0 += columns_of_a_chunk) {
                  const long nn = std::min(columns_of_a_chunk, n - c0);
                  p.middleRows(c0, nn) = g.middleCols(c0, nn).transpose();
            }
            (void)ldlt_in_place_of_a_block(gram, transpositions_of_the_gram, gram_is_positive);
            solve_in_place_by_the_ldlt_of_a_block(gram, transpositions_of_the_gram, p);
      }
      double* const adjoints_of_P = zeros_in_the_store(n * m, columns_of_a_chunk * m);
      double* const S1 = ac::numbers_of_the_evaluation(m * m);
      double* const S2 = ac::numbers_of_the_evaluation(m * m);
      double* const S3 = ac::numbers_of_the_evaluation(m * m);
      double* const W = ac::numbers_of_the_evaluation(m * n);
      double* const W3 = ac::numbers_of_the_evaluation(m * n);
      double* const T_of_a_chunk = ac::numbers_of_the_evaluation(m * columns_of_a_chunk);
      double* const Q_of_a_chunk = ac::numbers_of_the_evaluation(n * columns_of_a_chunk);
      (void)(new node_of_a_generalized_inverse_run_by_columns(o, values_of_G, P, adjoints_of_P, S1, S2, S3, W, W3,
                                                              T_of_a_chunk, Q_of_a_chunk, m, n, columns_of_a_chunk));
      return result_over_two_stores<result_t>(P, adjoints_of_P, n, m);

}

}  // namespace chunked_functions
}  // namespace nico
