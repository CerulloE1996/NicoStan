#pragma once
//// read_corr_L, read_corr_matrix, read_cov_L and read_cov_matrix of a column of K (K - 1) / 2 CPCs (and a column of K
//// sds), chunk by chunk (the one design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths
//// of stan/math/prim/fun/read_corr_L.hpp (L(0, 0) = 1, column 0 below the diagonal the CPCs, acc of each row
//// 1 - z z, then for each column c = 1 to K - 2 L(c, c) = sqrt(acc of row c), L(r, c) = z sqrt(acc of row r), acc of
//// row r *= 1 - z z, last L(K - 1, K - 1) = sqrt(acc of row K - 1); with log_prob, log_prob += 0.5 the sum over the
//// CPCs of the columns 0 to K - 3 of (K - c - 2) log1m(square(z))), read_cov_L.hpp (log_prob += (sum(log(sds)) +
//// log(2)) K; diag(sds) L), read_corr_matrix.hpp and read_cov_matrix.hpp (multiply_lower_tri_self_transpose of that).
//// Each CPC's forward and reverse are functions/corr_matrix_constrain.hpp's (read_corr_L_forward_of_a_CPC,
//// read_corr_L_reverse_of_a_CPC), the product's are functions/cov_matrix_constrain.hpp's
//// (lower_triangle_times_its_transpose_by_chunks and its reverse), used as they are; the CPCs run chunk by chunk in
//// Stan's order, the K K elements chunk by chunk. Every store is in the store of the evaluation made once; the result is
//// the caller's matrix, filled in by reference with handles onto its two stores. One node, made before the result is
//// filled in; its value is the log_prob increment (added into the caller's log_prob when Stan's overload takes one).
//// Nothing about a model.
#include <NicoStan/auto_chunking_in_var/functions/corr_matrix_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gather_of_a_container_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_0.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <algorithm>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (what one call reads and keeps: the CPCs, the sds when there are any, L, diag(sds) L when there are sds, the
////  product's adjoints when there is a product, the acc's)
struct stores_of_a_read_of_a_correlation {

      operand_run_by_chunks cpcs;
      operand_run_by_chunks sds;
      bool has_sds = false;
      bool has_the_product = false;
      bool takes_log_prob = false;
      long K = 0;
      long free_values = 0;
      long rows_of_a_chunk = 1;
      long elements_of_a_chunk = 1;
      double* L = nullptr;
      double* L_adjoints = nullptr;
      double* scaled = nullptr;
      double* scaled_adjoints = nullptr;
      double* x_adjoints = nullptr;
      double* acc_before = nullptr;
      double* adjoint_of_each_row = nullptr;

};

class node_of_a_read_of_a_correlation_run_by_chunks final : public stan::math::vari {

public:
      stores_of_a_read_of_a_correlation s_;

      node_of_a_read_of_a_correlation_run_by_chunks(const double value,
                                                   const stores_of_a_read_of_a_correlation& s)
          : stan::math::vari(value), s_(s) {}

      void chain() final {

            stores_of_a_read_of_a_correlation& s = s_;
            const long K = s.K;
            const long elements = K * K;
            const double lp_adj = s.takes_log_prob ? this->adj_ : 0.0;
            //// (the matrix the product reads: diag(sds) L with sds, else L)
            const double* M = s.has_sds ? s.scaled : s.L;
            double* M_adjoints = s.has_sds ? s.scaled_adjoints : s.L_adjoints;
            if (s.has_the_product) {
                  reverse_of_a_lower_triangle_times_its_transpose_by_chunks(M, s.x_adjoints, M_adjoints, K,
                                                                            s.elements_of_a_chunk);
            }
            if (s.has_sds) {
                  //// (diag(sds) L: element (r, c) = sds_r L(r, c), r >= c; sds_r's adjoint += its adjoint L(r, c), L's
                  ////  adjoint (r, c) = its adjoint sds_r; read_cov_L's log_prob term: sds_r's adjoint += lp_adj K / sds_r)
                  //// (cut DIV5: r = q % K and c = q / K stepped with q instead of two integer divisions an element;
                  ////  stepped before the continue)
                  long r_next = 0;
                  long c_next = 0;
                  for (long st = 0; st < elements; st += s.elements_of_a_chunk) {
                        const long e = std::min(elements, st + s.elements_of_a_chunk);
                        for (long q = st; q < e; q++) {
                              const long r = r_next;
                              const long c = c_next;
                              if (++r_next == K) {
                                    r_next = 0;
                                    c_next++;
                              }
                              if (r < c) continue;
                              const double sds_r = s.sds.value(r);
                              if (s.sds.has_vars) s.sds.add_to_the_adjoint(r, M_adjoints[q] * s.L[q]);
                              s.L_adjoints[q] = M_adjoints[q] * sds_r;
                        }
                  }
                  if (s.takes_log_prob && s.sds.has_vars) {
                        for (long r = 0; r < K; r++) {
                              s.sds.add_to_the_adjoint(r, lp_adj * static_cast<double>(K) / s.sds.value(r));
                        }
                  }
            }
            //// (read_corr_L's reverse, the last CPC first, chunk by chunk from the last chunk, as
            ////  functions/corr_matrix_constrain.hpp runs it, with its log_prob terms)
            if (!s.cpcs.has_vars || s.free_values <= 0) return;
            long r = K - 1;
            long c = K - 2;
            const long last_start = ((s.free_values - 1) / s.rows_of_a_chunk) * s.rows_of_a_chunk;
            for (long st = last_start; st >= 0; st -= s.rows_of_a_chunk) {
                  const long e = std::min(s.free_values, st + s.rows_of_a_chunk);
                  for (long p = e - 1; p >= st; p--) {
                        const double z = s.cpcs.value(p);
                        double z_adj = read_corr_L_reverse_of_a_CPC(z, r, c, p, K, s.L, s.L_adjoints, s.acc_before,
                                                                    s.adjoint_of_each_row);
                        if (s.takes_log_prob && c <= K - 3) {
                              const double log1m_adj = (lp_adj * 0.5) * static_cast<double>(K - c - 2);
                              z_adj += (log1m_adj / (z * z - 1.0)) * 2.0 * z;
                        }
                        s.cpcs.add_to_the_adjoint(p, z_adj);
                        if (r > c + 1) {
                              r--;
                        } else {
                              c--;
                              r = K - 1;
                        }
                  }
            }

      }

};

template <typename T_cpcs, typename T_sds>
inline bool read_of_a_correlation_runs_by_chunks(const T_cpcs& CPCs,
                                                 const T_sds* sds,
                                                 const long K) {

      if constexpr (read_of_a_correlation_has_a_chunked_route<T_cpcs, T_sds>::value) {
            if (K < 2 || static_cast<long>(CPCs.size()) != (K * (K - 1)) / 2) return false;
            if (sds != nullptr && static_cast<long>(sds->size()) != K) return false;
            return runs_by_chunks_at_or_above_min_of_50_and_chunk_size(K * K) && source_of_a_gather_is_read_by_chunks(CPCs)
                   && (sds == nullptr || source_of_a_gather_is_read_by_chunks(*sds));
      } else {
            return false;
      }

}

//// (the node made, and added into log_prob when Stan's overload takes one, outside the loops of the forward, as
////  make_the_node_of_a_corr_matrix_constrain does)
__attribute__((noinline)) inline void make_the_node_of_a_read_of_a_correlation(
    const double increment_of_log_prob,
    const stores_of_a_read_of_a_correlation& s,
    stan::math::var_value<double>* log_prob) {

      stan::math::var_value<double> term(new node_of_a_read_of_a_correlation_run_by_chunks(increment_of_log_prob, s));
      if (log_prob != nullptr) *log_prob += term;

}

template <typename R, typename T_cpcs, typename T_sds>
inline void read_of_a_correlation_by_chunks(R& result,
                                            const T_cpcs& CPCs,
                                            const T_sds* sds,
                                            const long K,
                                            const bool has_the_product,
                                            stan::math::var_value<double>* log_prob) {

      namespace ac = ::nico::auto_chunking;
      stores_of_a_read_of_a_correlation s;
      s.K = K;
      s.free_values = static_cast<long>(CPCs.size());
      s.has_sds = sds != nullptr;
      s.has_the_product = has_the_product;
      s.takes_log_prob = log_prob != nullptr;
      const long elements = K * K;
      s.rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(s.free_values, 24);
      s.elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements, 32);
      s.cpcs = source_of_a_gather(CPCs, s.free_values);
      fill_the_nodes_of_a_source(s.cpcs, CPCs, s.free_values);
      if (s.has_sds) {
            s.sds = source_of_a_gather(*sds, K);
            fill_the_nodes_of_a_source(s.sds, *sds, K);
      }
      double* var_mat_val = nullptr;
      double* var_mat_adj = nullptr;
      if constexpr (stan::is_var_matrix<R>::value) {
            var_mat_val = result.vi_->val_.data();
            var_mat_adj = result.vi_->adj_.data();
      }
      s.L = (stan::is_var_matrix<R>::value && !s.has_sds && !s.has_the_product)
                ? var_mat_val
                : ac::numbers_of_the_evaluation(elements);
      s.L_adjoints = (stan::is_var_matrix<R>::value && !s.has_sds && !s.has_the_product)
                         ? var_mat_adj
                         : ac::numbers_of_the_evaluation(elements);
      s.acc_before = ac::numbers_of_the_evaluation(s.free_values);
      s.adjoint_of_each_row = ac::numbers_of_the_evaluation(K);
      double* const acc_of_each_row = ac::numbers_of_the_evaluation(K);
      for (long st = 0; st < elements; st += s.elements_of_a_chunk) {
            const long e = std::min(elements, st + s.elements_of_a_chunk);
            for (long q = st; q < e; q++) {
                  s.L[q] = 0.0;
                  s.L_adjoints[q] = 0.0;
            }
      }
      for (long r = 0; r < K; r++) {
            acc_of_each_row[r] = 1.0;
            s.adjoint_of_each_row[r] = 0.0;
      }
      //// (read_corr_L's forward, Stan's order, column c by column, rows r = c + 1 to K - 1 in each; its log_prob term)
      double acc_of_log_prob = 0.0;
      long r = 1;
      long c = 0;
      for (long st = 0; st < s.free_values; st += s.rows_of_a_chunk) {
            const long e = std::min(s.free_values, st + s.rows_of_a_chunk);
            for (long p = st; p < e; p++) {
                  const double z = s.cpcs.value(p);
                  if (s.takes_log_prob && c <= K - 3) {
                        acc_of_log_prob += static_cast<double>(K - c - 2) * stan::math::log1m(z * z);
                  }
                  read_corr_L_forward_of_a_CPC(z, r, c, p, K, s.L, acc_of_each_row, s.acc_before);
                  if (r < K - 1) {
                        r++;
                  } else {
                        c++;
                        r = c + 1;
                  }
            }
      }
      s.L[0] = 1.0;
      s.L[(K - 1) * K + (K - 1)] = std::sqrt(acc_of_each_row[K - 1]);
      double increment_of_log_prob = s.takes_log_prob ? 0.5 * acc_of_log_prob : 0.0;
      //// (diag(sds) L, and read_cov_L's log_prob term)
      double* M = s.L;
      double* M_adjoints = s.L_adjoints;
      if (s.has_sds) {
            s.scaled = (stan::is_var_matrix<R>::value && !s.has_the_product)
                           ? var_mat_val
                           : ac::numbers_of_the_evaluation(elements);
            s.scaled_adjoints = (stan::is_var_matrix<R>::value && !s.has_the_product)
                                    ? var_mat_adj
                                    : ac::numbers_of_the_evaluation(elements);
            //// (cut DIV5: the row q % K stepped with q instead of an integer division an element)
            long r_next = 0;
            for (long st = 0; st < elements; st += s.elements_of_a_chunk) {
                  const long e = std::min(elements, st + s.elements_of_a_chunk);
                  for (long q = st; q < e; q++) {
                        s.scaled[q] = s.sds.value(r_next) * s.L[q];
                        s.scaled_adjoints[q] = 0.0;
                        if (++r_next == K) r_next = 0;
                  }
            }
            if (s.takes_log_prob) {
                  double sum_of_log_sds = 0.0;
                  for (long k = 0; k < K; k++) sum_of_log_sds += std::log(s.sds.value(k));
                  increment_of_log_prob += (sum_of_log_sds + stan::math::LOG_TWO) * static_cast<double>(K);
            }
            M = s.scaled;
            M_adjoints = s.scaled_adjoints;
      }
      //// (multiply_lower_tri_self_transpose of that: x's values and adjoints, a store of their own)
      if (s.has_the_product) {
            double* const x_values = stan::is_var_matrix<R>::value ? var_mat_val : ac::numbers_of_the_evaluation(elements);
            s.x_adjoints = stan::is_var_matrix<R>::value ? var_mat_adj : ac::numbers_of_the_evaluation(elements);
            lower_triangle_times_its_transpose_by_chunks(M, x_values, s.x_adjoints, K, s.elements_of_a_chunk);
            make_the_node_of_a_read_of_a_correlation(increment_of_log_prob, s, log_prob);
            if constexpr (!stan::is_var_matrix<R>::value) {
                  hold_the_result_over_two_stores(result, x_values, s.x_adjoints, K, K);
            }
            return;
      }
      make_the_node_of_a_read_of_a_correlation(increment_of_log_prob, s, log_prob);
      if constexpr (!stan::is_var_matrix<R>::value) {
            hold_the_result_over_two_stores(result, M, M_adjoints, K, K);
      }

}

template <typename Result, typename T_cpcs, typename T_sds>
inline Result read_of_a_correlation_as_var_matrix_by_chunks(const T_cpcs& CPCs,
                                                            const T_sds* sds,
                                                            const long K,
                                                            const bool has_the_product,
                                                            stan::math::var_value<double>* log_prob) {

      double* var_mat_val = nullptr;
      double* var_mat_adj = nullptr;
      Result result = var_matrix_in_the_store_of_the_evaluation<typename Result::value_type>(K, K, var_mat_val, var_mat_adj);
      read_of_a_correlation_by_chunks(result, CPCs, sds, K, has_the_product, log_prob);
      return result;

}

}  // namespace chunked_functions
}  // namespace nico
