#pragma once
//// multiply_lower_tri_self_transpose(L) of a plain K x J matrix of vars, chunk by chunk over the K K elements of the
//// result (agent 102, 25 Nov; his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562). Stan's own body,
//// stan/math/rev/fun/multiply_lower_tri_self_transpose.hpp: arena_L_val = tril(L.val()), res = tril(L) tril(L)^T, and
//// its reverse arena_L.adj() += ((res.adj()^T + res.adj()) tril(L)) on the lower part. tril(L) sits once in a K x K
//// block of the store (L's element (a, k) for k <= a and k < J, else 0; the columns k >= K of a wide L never enter
//// tril(L) L^T); the product and its reverse are the two functions functions/cov_matrix_constrain.hpp already has,
//// lower_triangle_times_its_transpose_by_chunks and reverse_of_a_lower_triangle_times_its_transpose_by_chunks (stock's
//// element formulas, chunk by chunk over the K K elements), called here, never a second copy. The result holds no
//// element of its own: hold_a_matrix_over_two_stores_of_the_evaluation (functions/stochastic_column_constrain.hpp)
//// gives it handles onto its values and adjoints in the store; the one node adds L's adjoints, chunk by chunk.
//// A var_value L and a matrix of numbers are left to the named stop.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stochastic_column_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/cov_matrix_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multiply_lower_tri_self_transpose_declared.hpp>
#include <algorithm>
#include <cstring>
#include <type_traits>

namespace nico {
namespace chunked_functions {

class node_of_multiply_lower_tri_self_transpose_run_by_chunks final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks l_;
      const double* L_lower_;
      double* chunk_adj_;
      double* x_adjoints_;
      const long K_;
      const long J_;
      const long columns_of_a_chunk_;

      node_of_multiply_lower_tri_self_transpose_run_by_chunks(const matrix_operand_run_by_chunks& l,
                                                              const double* L_lower,
                                                              double* chunk_adj,
                                                              double* x_adjoints,
                                                              const long K,
                                                              const long J,
                                                              const long columns_of_a_chunk)
          : stan::math::vari(0.0),
            l_(l),
            L_lower_(L_lower),
            chunk_adj_(chunk_adj),
            x_adjoints_(x_adjoints),
            K_(K),
            J_(J),
            columns_of_a_chunk_(columns_of_a_chunk) {}

      void chain() final {

            Eigen::Map<Eigen::Matrix<double, -1, -1>> S(x_adjoints_, K_, K_);
            for (long j = 0; j < K_; j += 1L) {
                  S(j, j) += S(j, j);
                  for (long i = j + 1; i < K_; i += 1L) {
                        const double s = S(j, i) + S(i, j);
                        S(i, j) = s;
                        S(j, i) = s;
                  }
            }
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> L_of_the_store(L_lower_, K_, K_);
            const long active_cols = std::min(K_, J_);
            const bool l_direct_adj = (l_.has_vars && l_.nodes == nullptr && l_.adjoints != nullptr);
            for (long c = 0; c < active_cols; c += columns_of_a_chunk_) {
                  const long m = std::min(active_cols - c, columns_of_a_chunk_);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> chunk_map(chunk_adj_, K_, m);
                  chunk_map.noalias() = S.rightCols(K_ - c) * L_of_the_store.block(c, c, K_ - c, m);
                  if (l_direct_adj) {
                        for (long j = 0; j < m; j += 1L) {
                              const long k = c + j;
                              if (K_ > k) {
                                    Eigen::Map<Eigen::Array<double, -1, 1>>(l_.adjoints + k * K_ + k, K_ - k)
                                        += Eigen::Map<const Eigen::Array<double, -1, 1>>(chunk_adj_ + j * K_ + k, K_ - k);
                              }
                        }
                  } else {
                        for (long j = 0; j < m; j += 1L) {
                              const long k = c + j;
                              for (long a = k; a < K_; a += 1L) {
                                    l_.add_to_the_adjoint(k * K_ + a, chunk_map(a, j));
                              }
                        }
                  }
            }

      }

};

template <typename T>
inline bool multiply_lower_tri_self_transpose_runs_by_chunks(const T& L) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (std::is_same<std::decay_t<T>, ac::var_matrix>::value) {
            const long K = static_cast<long>(L.rows());
            const long elements = std::max(K * K, static_cast<long>(L.size()));
            if (!(L.size() > 0 && runs_by_chunks(elements))) return false;
            if (free_values_are_read_by_chunks(L)) return true;
            const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(L);
            const bool in_columns = st.nico_in_columns();
            const bool in_rows = st.nico_in_rows();
            if (!in_columns && !in_rows) return false;
            if (ac::is_gp_tagged_storage(st)) return false;
            const long lines = in_columns ? static_cast<long>(L.cols()) : static_cast<long>(L.rows());
            const long length = in_columns ? static_cast<long>(L.rows()) : static_cast<long>(L.cols());
            for (long l = 0; l < lines; l++) {
                  const std::uintptr_t h = in_columns ? st.nico_operation_of_the_column(l) : st.nico_operation_of_the_row(l);
                  ac::operation_is_shared(h);
                  ac::var_vector line;
                  ac::storage_of(line).nico_hold(h, length);
                  if (!rows_are_read_by_chunks(line)) return false;
            }
            return true;
      } else if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<Eigen::Matrix<double, -1, -1>>>::value) {
            const long K = static_cast<long>(L.rows());
            const long elements = std::max(K * K, static_cast<long>(L.size()));
            return L.size() > 0 && runs_by_chunks(elements);
      } else {
            return false;
      }

}

template <typename Result, typename T>
inline Result multiply_lower_tri_self_transpose_by_chunks(const T& L) {

      namespace ac = ::nico::auto_chunking;
      const long K = static_cast<long>(L.rows());
      const long J = static_cast<long>(L.cols());
      const long elements_of_x = K * K;
      const long elements_of_L = K * J;
      //// (the bytes of one element: L's node, 24, and the result's value and adjoint, 16, as diag_matrix.hpp)
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements_of_x, bytes_of_a_row_of<T>() + 16);
      const long columns_of_a_chunk = std::max(1L, elements_of_a_chunk / std::max(1L, K));
      matrix_operand_run_by_chunks l_o = matrix_operand_of(L);
      double* const L_lower = ac::numbers_of_the_evaluation(elements_of_x);
      double* const chunk_adj = ac::numbers_of_the_evaluation(K * columns_of_a_chunk);
      for (long s = 0; s < elements_of_L; s += elements_of_a_chunk) {
            fill_the_elements_of(l_o, L, s, std::min(elements_of_L, s + elements_of_a_chunk) - s);
      }
      if (l_o.nodes == nullptr && l_o.values != nullptr) {
            for (long c0 = 0; c0 < K; c0 += columns_of_a_chunk) {
                  const long c1 = std::min(K, c0 + columns_of_a_chunk);
                  for (long k = c0; k < c1; k += 1L) {
                        if (k < J) {
                              if (k > 0) {
                                    std::memset(L_lower + k * K, 0, static_cast<std::size_t>(k) * sizeof(double));
                              }
                              if (K > k) {
                                    std::memcpy(L_lower + k * K + k, l_o.values + k * K + k,
                                                static_cast<std::size_t>(K - k) * sizeof(double));
                              }
                        } else {
                              if (K > 0) {
                                    std::memset(L_lower + k * K, 0, static_cast<std::size_t>(K) * sizeof(double));
                              }
                        }
                  }
            }
      } else {
            long a_next = 0;
            long k_next = 0;
            for (long s = 0; s < elements_of_x; s += elements_of_a_chunk) {
                  const long e = std::min(elements_of_x, s + elements_of_a_chunk);
                  for (long q = s; q < e; q += 1L) {
                        const long a = a_next;
                        const long k = k_next;
                        a_next += 1L;
                        if (a_next == K) {
                              a_next = 0;
                              k_next += 1L;
                        }
                        L_lower[q] = (k <= a && k < J) ? l_o.value(k * K + a) : 0.0;
                  }
            }
      }
      if constexpr (stan::is_var_matrix<Result>::value) {
            double* x_values = nullptr;
            double* x_adjoints = nullptr;
            Result x = var_matrix_in_the_store_of_the_evaluation<typename Result::value_type>(K, K, x_values, x_adjoints);
            lower_triangle_times_its_transpose_by_chunks(L_lower, x_values, x_adjoints, K, elements_of_a_chunk);
            (void)(new node_of_multiply_lower_tri_self_transpose_run_by_chunks(l_o, L_lower, chunk_adj, x_adjoints, K, J,
                                                                               columns_of_a_chunk));
            return x;
      } else {
            double* const x_values = ac::numbers_of_the_evaluation(elements_of_x);
            double* const x_adjoints = ac::numbers_of_the_evaluation(elements_of_x);
            lower_triangle_times_its_transpose_by_chunks(L_lower, x_values, x_adjoints, K, elements_of_a_chunk);
            (void)(new node_of_multiply_lower_tri_self_transpose_run_by_chunks(l_o, L_lower, chunk_adj, x_adjoints, K, J,
                                                                               columns_of_a_chunk));
            Result x;
            hold_a_matrix_over_two_stores_of_the_evaluation(x, x_values, x_adjoints, K, K);
            return x;
      }

}

}  // namespace chunked_functions
}  // namespace nico
