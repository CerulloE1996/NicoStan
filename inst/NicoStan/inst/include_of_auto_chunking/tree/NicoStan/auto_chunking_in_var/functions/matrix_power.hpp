#pragma once
//// matrix_power of a K x K matrix of vars run by columns (agent 090, 25 Nov; his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/rev/fun/matrix_power.hpp. The forward: M's
//// values (and a plain matrix's nodes) into the store of the evaluation a chunk of columns at a time
//// (values_of_a_square_matrix_in_the_store, functions/square_matrix_of_vars_run_by_columns.hpp); Stan's
//// arena_powers[1] = M.val(), arena_powers[i] = arena_powers[1] * arena_powers[i - 1] for i = 2..n, each power a K x K
//// piece of the store, each product a chunk of columns at a time; the result is arena_powers[n] with its adjoints in
//// another K x K piece (result_over_two_stores). The reverse is Stan's own callback, run a chunk of columns at a time:
//// adj_C = res.adj(); adj_M = 0; for i = n..2 { adj_M += adj_C * powers[i - 1]^T; adj_C = M_val^T * adj_C; }
//// M.adj += adj_M + adj_C, with adj_C and its next value in two K x K pieces of the store taken in the forward.
//// Every K x K working matrix is carved once from the store; nothing about a model.
#include <NicoStan/auto_chunking_in_var/functions/square_matrix_of_vars_run_by_columns.hpp>
#include <NicoStan/auto_chunking_in_var/functions/matrix_power_declared.hpp>
#include <stan/math/prim/err/check_finite.hpp>
#include <stan/math/prim/err/check_nonnegative.hpp>
#include <stan/math/prim/err/check_square.hpp>
#include <algorithm>
#include <utility>

namespace nico {
namespace chunked_functions {

//// The one node of matrix_power run by columns: Stan's own reverse (rev/fun/matrix_power.hpp, the callback), a
//// chunk of columns at a time
class node_of_matrix_power_run_by_columns final : public stan::math::vari {

public:
      const square_matrix_operand m_;
      const double* powers_;
      const double* adjoints_of_the_result_;
      double* adj_C_;
      double* adj_C_next_;
      double* adj_M_;
      const int n_;
      const long K_;
      const long columns_of_a_chunk_;

      node_of_matrix_power_run_by_columns(const square_matrix_operand& m,
                                          const double* powers,
                                          const double* adjoints_of_the_result,
                                          double* adj_C,
                                          double* adj_C_next,
                                          double* adj_M,
                                          const int n,
                                          const long K,
                                          const long columns_of_a_chunk)
          : stan::math::vari(0.0),
            m_(m),
            powers_(powers),
            adjoints_of_the_result_(adjoints_of_the_result),
            adj_C_(adj_C),
            adj_C_next_(adj_C_next),
            adj_M_(adj_M),
            n_(n),
            K_(K),
            columns_of_a_chunk_(columns_of_a_chunk) {}

      //// (power i, i = 1..n, is the piece i - 1 of the powers' store)
      inline const double* power(const int i) const {

            return powers_ + static_cast<long>(i - 1) * K_ * K_;

      }

      void chain() final {

            using const_map = Eigen::Map<const Eigen::Matrix<double, -1, -1>>;
            const long K = K_;
            const const_map M_val(power(1), K, K);
            double* adj_C_numbers = adj_C_;
            double* adj_C_next_numbers = adj_C_next_;
            //// (Stan's adj_C = res.adj(): adj_C_ is the result's adjoint store itself (cut MP1); adj_M = Zero, a chunk
            ////  of columns at a time)
            for (long c0 = 0; c0 < K; c0 += columns_of_a_chunk_) {
                  const long e = std::min(K, c0 + columns_of_a_chunk_) * K;
                  for (long k = c0 * K; k < e; k++) adj_M_[k] = 0.0;
            }
            map_of_a_matrix_of_numbers adj_M(adj_M_, K, K);
            for (int i = n_; i > 1; --i) {
                  const const_map power_before(power(i - 1), K, K);
                  const const_map adj_C(adj_C_numbers, K, K);
                  map_of_a_matrix_of_numbers adj_C_next(adj_C_next_numbers, K, K);
                  for (long c0 = 0; c0 < K; c0 += columns_of_a_chunk_) {
                        const long len = std::min(columns_of_a_chunk_, K - c0);
                        //// (Stan's adj_M += adj_C * arena_powers[i - 1].transpose(), its columns c0..c0 + len)
                        adj_M.middleCols(c0, len).noalias() += adj_C * power_before.middleRows(c0, len).transpose();
                        //// (Stan's adj_C = M_val.transpose() * adj_C, its columns c0..c0 + len, into the next piece)
                        adj_C_next.middleCols(c0, len).noalias() = M_val.transpose() * adj_C.middleCols(c0, len);
                  }
                  std::swap(adj_C_numbers, adj_C_next_numbers);
            }
            //// (Stan's arena_M.adj() += adj_M + adj_C, a chunk of columns at a time)
            for (long c0 = 0; c0 < K; c0 += columns_of_a_chunk_) {
                  const long e = std::min(K, c0 + columns_of_a_chunk_) * K;
                  for (long k = c0 * K; k < e; k++) m_.add_to_the_adjoint(k, adj_M_[k] + adj_C_numbers[k]);
            }

      }

};

//// (M a square matrix of vars of more than min(50, chunk_size) elements, n >= 0; Stan's own checks first)
template <typename T>
inline stan::plain_type_t<T> matrix_power_by_chunks(const T& M,
                                                    const int n) {

      namespace ac = ::nico::auto_chunking;
      using result_t = stan::plain_type_t<T>;
      stan::math::check_square("matrix_power", "M", M);
      stan::math::check_nonnegative("matrix_power", "n", n);
      const long K = static_cast<long>(M.rows());
      const long KK = K * K;
      //// (cut CC1: a chunk of columns is the calculator's elements of one chunk over K elements a column, as
      ////  lkj_cov_lpdf.hpp :70-72; min(K, a chunk's elements) put every column in one chunk)
      const long columns_of_a_chunk = std::max(1L, rows_of_a_chunk_by_the_calculator(KK, 16) / std::max(1L, K));
      square_matrix_operand o;
      const int pieces = n > 1 ? n : 1;
      //// (the powers 1..n, each a K x K piece of one block of the store; power 1 is M's values)
      double* const powers = ac::numbers_of_the_evaluation(static_cast<long>(pieces) * KK);
      double* const values = values_of_a_square_matrix_in_the_store(M, o, columns_of_a_chunk);
      for (long c0 = 0; c0 < K; c0 += columns_of_a_chunk) {
            const long e = std::min(K, c0 + columns_of_a_chunk) * K;
            for (long k = c0 * K; k < e; k++) powers[k] = values[k];
      }
      const Eigen::Map<const Eigen::Matrix<double, -1, -1>> M_val(powers, K, K);
      stan::math::check_finite("matrix_power", "M", M_val);
      double* const adjoints_of_the_result = zeros_in_the_store(KK, columns_of_a_chunk * K);
      if (n == 0) {
            //// (Stan's Eigen::Matrix<double, -1, -1>::Identity(N, N): numbers, no node)
            map_of_a_matrix_of_numbers identity(powers, K, K);
            for (long c0 = 0; c0 < K; c0 += columns_of_a_chunk) {
                  const long len = std::min(columns_of_a_chunk, K - c0);
                  identity.middleCols(c0, len).setZero();
                  for (long jj = 0; jj < len; jj++) identity.coeffRef(c0 + jj, c0 + jj) = 1.0;
            }
            return result_over_two_stores<result_t>(powers, adjoints_of_the_result, K, K);
      }
      for (int i = 2; i <= n; ++i) {
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> before(powers + static_cast<long>(i - 2) * KK, K, K);
            map_of_a_matrix_of_numbers now(powers + static_cast<long>(i - 1) * KK, K, K);
            for (long c0 = 0; c0 < K; c0 += columns_of_a_chunk) {
                  const long len = std::min(columns_of_a_chunk, K - c0);
                  //// (Stan's arena_powers[i] = arena_powers[1] * arena_powers[i - 1], columns c0..c0 + len)
                  now.middleCols(c0, len).noalias() = M_val * before.middleCols(c0, len);
            }
      }
      //// (cut MP1: the reverse's adj_C starts as the result's adjoint store, which nothing reads after this node
      ////  starts: the node is made before the result is handed back)
      double* const adj_C = adjoints_of_the_result;
      double* const adj_C_next = ac::numbers_of_the_evaluation(KK);
      double* const adj_M = ac::numbers_of_the_evaluation(KK);
      (void)(new node_of_matrix_power_run_by_columns(o, powers, adjoints_of_the_result, adj_C, adj_C_next, adj_M, n, K,
                                                     columns_of_a_chunk));
      return result_over_two_stores<result_t>(powers + static_cast<long>(n - 1) * KK, adjoints_of_the_result, K, K);

}

}  // namespace chunked_functions
}  // namespace nico
