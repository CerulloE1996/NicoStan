#pragma once
//// cholesky_decompose of a K x K matrix of vars run by columns (functions/square_matrix_of_vars_run_by_columns.hpp,
//// as functions/inverse_by_columns.hpp): Stan's own maths of stan/math/rev/fun/cholesky_decompose.hpp. The factor is
//// carved once from the store of the evaluation (numbers_of_the_evaluation, the workspace of the chain made once
//// before sampling) and made in place there by Eigen's own in-place LLT core, the routine stock's
//// Eigen::LLT<Eigen::Ref<...>, Eigen::Lower> runs on its arena copy (Eigen::internal::llt_inplace<double,
//// Eigen::Lower>::blocked, Eigen/src/Cholesky/LLT.h 339, called by LLT::compute through inplace_decomposition, LLT.h
//// 407 and 456); check_square, check_symmetric and check_pos_definite's test and message as Stan's own, in stock's
//// order. The reverse is Stan's own, in stock's order: up to K = 35 Giles' unblocked loop (stock
//// internal::unblocked_cholesky_lambda), above it Murray's blocked loop (stock internal::cholesky_lambda) over blocks
//// of columns from the last to the first, its block size Stan's own (max(K / 8, 8), at most 128). Every K x K matrix
//// of numbers (the values and nodes of A, the factor, the adjoints of the factor, adjL, the block D and the product
//// of a block) sits in the store; the adjoints of A are added a chunk of columns at a time
//// (rows_of_a_chunk_by_the_calculator). Eigen's own products and triangular solves keep their own cache-sized
//// blocking buffers.
#include <NicoStan/auto_chunking_in_var/functions/square_matrix_of_vars_run_by_columns.hpp>
#include <stan/math/prim/err/check_square.hpp>
#include <stan/math/prim/err/check_symmetric.hpp>
#include <stan/math/prim/err/throw_domain_error.hpp>
#include <algorithm>
#include <cstring>

namespace nico {
namespace chunked_functions {

//// The one node of cholesky_decompose run by columns: its reverse is Stan's own (see the top of the file)
class node_of_a_cholesky_decompose_run_by_columns final : public stan::math::vari {

public:
      const square_matrix_operand A_;
      const double* L_;
      const double* adjoints_of_L_;
      double* adjL_;
      double* D_;
      double* product_of_a_block_;
      //// (cut CH2: the column-major copy of C_adj^T stock's solve makes, block_size x K in the store)
      double* transposed_C_adj_;
      const long K_;
      const long columns_of_a_chunk_;

      node_of_a_cholesky_decompose_run_by_columns(const square_matrix_operand& A,
                                                  const double* L,
                                                  const double* adjoints_of_L,
                                                  double* adjL,
                                                  double* D,
                                                  double* product_of_a_block,
                                                  double* transposed_C_adj,
                                                  const long K,
                                                  const long columns_of_a_chunk)
          : stan::math::vari(0.0),
            A_(A),
            L_(L),
            adjoints_of_L_(adjoints_of_L),
            adjL_(adjL),
            D_(D),
            product_of_a_block_(product_of_a_block),
            transposed_C_adj_(transposed_C_adj),
            K_(K),
            columns_of_a_chunk_(columns_of_a_chunk) {}

      //// (Giles' unblocked reverse of stock internal::unblocked_cholesky_lambda, its expressions as stock's; adjA(i, j)
      ////  is set once for each i >= j, so it is added to the adjoint of A(i, j) at once, as stock's A.adj() += adjA)
      inline void reverse_unblocked() const {

            const long N = K_;
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> L_A(L_, N, N);
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> adjoints_of_L(adjoints_of_L_, N, N);
            Eigen::Map<Eigen::Matrix<double, -1, -1, Eigen::RowMajor>> adjL(adjL_, N, N);
            for (long c0 = 0; c0 < N; c0 += columns_of_a_chunk_) {
                  const long c1 = std::min(N, c0 + columns_of_a_chunk_);
                  for (long j = c0; j < c1; j++) {
                        for (long i = j; i < N; i++) adjL.coeffRef(i, j) = adjoints_of_L.coeff(i, j);
                  }
            }
            for (long i = N - 1; i >= 0; --i) {
                  for (long j = i; j >= 0; --j) {
                        double adjA_ij = 0.0;
                        if (i == j) {
                              adjA_ij = 0.5 * adjL.coeff(i, j) / L_A.coeff(i, j);
                        } else {
                              adjA_ij = adjL.coeff(i, j) / L_A.coeff(j, j);
                              adjL.coeffRef(j, j) -= adjL.coeff(i, j) * L_A.coeff(i, j) / L_A.coeff(j, j);
                        }
                        for (long k = j - 1; k >= 0; --k) {
                              adjL.coeffRef(i, k) -= adjA_ij * L_A.coeff(j, k);
                              adjL.coeffRef(j, k) -= adjA_ij * L_A.coeff(i, k);
                        }
                        A_.add_to_the_adjoint(i + j * N, adjA_ij);
                  }
            }

      }

      //// (Murray's blocked reverse of stock internal::cholesky_lambda, block by block from the last columns to the
      ////  first; stock's two temporaries (D = ....eval() and (D * D_adj.lower).eval()) are pieces of the store, and
      ////  stock's solve of C_adj (a copy, then the solve in it) is made in place: C_adj^T = D_U^{-1} C_adj^T)
      inline void reverse_blocked() const {

            using Eigen::Lower;
            using Eigen::StrictlyUpper;
            using Eigen::Upper;
            const long M_ = K_;
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> L_A(L_, M_, M_);
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> adjoints_of_L(adjoints_of_L_, M_, M_);
            map_of_a_matrix_of_numbers L_adj(adjL_, M_, M_);
            const bool in_place_adj = (adjL_ == adjoints_of_L_);
            for (long c0 = 0; c0 < M_; c0 += columns_of_a_chunk_) {
                  const long c1 = std::min(M_, c0 + columns_of_a_chunk_);
                  for (long j = c0; j < c1; j += 1L) {
                        if (j > 0) {
                              std::memset(adjL_ + j * M_, 0, static_cast<std::size_t>(j) * sizeof(double));
                        }
                        if (in_place_adj == false && M_ > j) {
                              std::memcpy(adjL_ + j + j * M_, adjoints_of_L_ + j + j * M_,
                                          static_cast<std::size_t>(M_ - j) * sizeof(double));
                        }
                  }
            }
            const long block_size_ = std::min(std::max(M_ / 8, 8L), 128L);
            for (long k = M_; k > 0; k -= block_size_) {
                  const long j = std::max(0L, k - block_size_);
                  const long b = k - j;
                  auto R = L_A.block(j, 0, b, j);
                  map_of_a_matrix_of_numbers D(D_, b, b);
                  D = L_A.block(j, j, b, b);
                  auto B = L_A.block(k, 0, M_ - k, j);
                  auto C = L_A.block(k, j, M_ - k, b);
                  auto R_adj = L_adj.block(j, 0, b, j);
                  auto D_adj = L_adj.block(j, j, b, b);
                  auto B_adj = L_adj.block(k, 0, M_ - k, j);
                  auto C_adj = L_adj.block(k, j, M_ - k, b);
                  D.transposeInPlace();
                  if (C_adj.size() > 0) {
                        map_of_a_matrix_of_numbers C_adj_transposed(transposed_C_adj_, b, M_ - k);
                        C_adj_transposed = C_adj.transpose();
                        D.template triangularView<Upper>().solveInPlace(C_adj_transposed);
                        C_adj = C_adj_transposed.transpose();
                        B_adj.noalias() -= C_adj * R;
                        D_adj.noalias() -= C_adj.transpose() * C;
                  }
                  map_of_a_matrix_of_numbers product_of_the_block(product_of_a_block_, b, b);
                  product_of_the_block.noalias() = D * D_adj.template triangularView<Lower>();
                  D_adj = product_of_the_block;
                  D_adj.template triangularView<StrictlyUpper>() = D_adj.adjoint().template triangularView<StrictlyUpper>();
                  D.template triangularView<Upper>().solveInPlace(D_adj);
                  D.template triangularView<Upper>().solveInPlace(D_adj.transpose());
                  R_adj.noalias() -= C_adj.transpose() * B;
                  R_adj.noalias() -= D_adj.template selfadjointView<Lower>() * R;
                  D_adj.diagonal() *= 0.5;
            }
            if (A_.nodes == nullptr && A_.adjoints != nullptr) {
                  for (long c0 = 0; c0 < M_; c0 += columns_of_a_chunk_) {
                        const long c1 = std::min(M_, c0 + columns_of_a_chunk_);
                        for (long jj = c0; jj < c1; jj += 1L) {
                              if (M_ > jj) {
                                    Eigen::Map<Eigen::Array<double, -1, 1>>(A_.adjoints + jj + jj * M_, M_ - jj)
                                        += Eigen::Map<const Eigen::Array<double, -1, 1>>(adjL_ + jj + jj * M_, M_ - jj);
                              }
                        }
                  }
            } else {
                  for (long c0 = 0; c0 < M_; c0 += columns_of_a_chunk_) {
                        const long c1 = std::min(M_, c0 + columns_of_a_chunk_);
                        for (long jj = c0; jj < c1; jj += 1L) {
                              for (long i = jj; i < M_; i += 1L) A_.add_to_the_adjoint(i + jj * M_, L_adj.coeff(i, jj));
                        }
                  }
            }

      }

      void chain() final {

            //// (stock's dispatch: "if (L_A.rows() <= 35)" the unblocked reverse, else the blocked one)
            if (K_ <= 35) {
                  reverse_unblocked();
            } else {
                  reverse_blocked();
            }

      }

};

template <typename T>
inline stan::return_var_matrix_t<T> cholesky_decompose_by_chunks(const T& A) {

      namespace ac = ::nico::auto_chunking;
      using result_t = stan::return_var_matrix_t<T>;
      const long K = static_cast<long>(A.rows());
      //// (stock's checks in stock's order: check_square, then check_symmetric of the values, then the factor and
      ////  check_pos_definite's test of the LLT; the values read from the store, as stock reads its arena copy)
      stan::math::check_square("cholesky_decompose", "A", A);
      //// (cut CC1: a chunk of columns is the calculator's elements of one chunk over K elements a column, as
      ////  lkj_cov_lpdf.hpp :70-72; min(K, a chunk's elements) put every column in one chunk)
      const long columns_of_a_chunk = std::max(1L, rows_of_a_chunk_by_the_calculator(K * K, 16) / std::max(1L, K));
      square_matrix_operand o;
      double* const L = values_of_a_square_matrix_in_the_store(A, o, columns_of_a_chunk);
      map_of_a_matrix_of_numbers values_of_A(L, K, K);
      stan::math::check_symmetric("cholesky_decompose", "A", values_of_A);
      //// (Eigen's LLT::compute: ok = (llt_inplace<double, Lower>::blocked(m) == -1), info = ok ? Success :
      ////  NumericalIssue; then stock's check_pos_definite(function, "m", L_factor), prim/err/check_pos_definite.hpp 83-89:
      ////  info != Success or a diagonal of the factor not > 0 throws "Matrix m is not positive definite")
      const bool factor_ok = Eigen::internal::llt_inplace<double, Eigen::Lower>::blocked(values_of_A) == -1;
      if (!factor_ok || !(values_of_A.diagonal().array() > 0.0).all()) {
            stan::math::throw_domain_error("cholesky_decompose", "Matrix", " is not positive definite", "m");
      }
      //// (stock's L_A.triangularView<StrictlyUpper>().setZero(), a chunk of columns at a time)
      for (long c0 = 0; c0 < K; c0 += columns_of_a_chunk) {
            const long c1 = std::min(K, c0 + columns_of_a_chunk);
            for (long j = c0; j < c1; j += 1L) {
                  if (j > 0) {
                        std::memset(L + j * K, 0, static_cast<std::size_t>(j) * sizeof(double));
                  }
            }
      }
      double* const adjoints_of_L = zeros_in_the_store(K * K, columns_of_a_chunk * K);
      //// (cut CH1: past 35 rows the blocked reverse works in adjoints_of_L itself, which nothing reads after this node
      ////  starts; the unblocked reverse keeps its own row-major store)
      double* const adjL = K <= 35 ? ac::numbers_of_the_evaluation(K * K) : adjoints_of_L;
      double* D = nullptr;
      double* product_of_a_block = nullptr;
      double* transposed_C_adj = nullptr;
      if (K > 35) {
            const long block_size = std::min(std::max(K / 8, 8L), 128L);
            D = ac::numbers_of_the_evaluation(block_size * block_size);
            product_of_a_block = ac::numbers_of_the_evaluation(block_size * block_size);
            //// (cut CH2: stock's solve's column-major copy of C_adj^T, at most block_size x K)
            transposed_C_adj = ac::numbers_of_the_evaluation(block_size * K);
      }
      (void)(new node_of_a_cholesky_decompose_run_by_columns(o, L, adjoints_of_L, adjL, D, product_of_a_block,
                                                             transposed_C_adj, K, columns_of_a_chunk));
      return result_over_two_stores<result_t>(L, adjoints_of_L, K, K);

}

}  // namespace chunked_functions
}  // namespace nico
