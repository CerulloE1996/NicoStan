#pragma once
//// hmm_marginal, column chunk by column chunk (the one design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562;
//// agent 088, 25 Nov): Stan's own body of stan/math/prim/prob/hmm_marginal.hpp (hmm_check, the forward pass of
//// hmm_marginal_val, the backward pass of kappa, the three partials of partials_propagator) term for term, its
//// K x (N + 1) matrices (omegas, alphas), its K x N kappa, its log norms and its partials each one piece of the store of
//// the evaluation made once (numbers_of_the_evaluation) in place of the Eigen objects and std::vectors Stan makes; the
//// K-wide temporaries Eigen makes for a product (Gamma_val_transpose * alphas.col(n - 1), the cwiseProduct a product
//// reads) held in their own pieces of that store and filled by noalias, the same products Eigen evaluates. The columns
//// run chunk by chunk at the calculator's chunk length (its forward first to last, its backward last to first, as
//// stock's loops run). One node with stock's three operands (log_omegas, Gamma, rho) of their own sizes; its reverse
//// adds the adjoint times each partial operand by operand in stock's edge order (0, 1, 2), chunk by chunk.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/hmm_marginal_declared.hpp>
#include <stan/math/prim/err/hmm_check.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <algorithm>
#include <cmath>
#include <type_traits>

namespace nico {
namespace chunked_functions {

class node_of_hmm_marginal_run_by_chunks final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks log_omegas_;
      matrix_operand_run_by_chunks Gamma_;
      operand_run_by_chunks rho_;
      const double* partials_of_log_omegas_;
      const double* partials_of_Gamma_;
      const double* partials_of_rho_;
      const long elements_of_log_omegas_;
      const long elements_of_a_chunk_of_log_omegas_;
      const long elements_of_Gamma_;
      const long rows_of_rho_;

      node_of_hmm_marginal_run_by_chunks(const double value,
                                         const matrix_operand_run_by_chunks& log_omegas,
                                         const matrix_operand_run_by_chunks& Gamma,
                                         const operand_run_by_chunks& rho,
                                         const double* partials_of_log_omegas,
                                         const double* partials_of_Gamma,
                                         const double* partials_of_rho,
                                         const long elements_of_log_omegas,
                                         const long elements_of_a_chunk_of_log_omegas,
                                         const long elements_of_Gamma,
                                         const long rows_of_rho)
          : stan::math::vari(value),
            log_omegas_(log_omegas),
            Gamma_(Gamma),
            rho_(rho),
            partials_of_log_omegas_(partials_of_log_omegas),
            partials_of_Gamma_(partials_of_Gamma),
            partials_of_rho_(partials_of_rho),
            elements_of_log_omegas_(elements_of_log_omegas),
            elements_of_a_chunk_of_log_omegas_(elements_of_a_chunk_of_log_omegas),
            elements_of_Gamma_(elements_of_Gamma),
            rows_of_rho_(rows_of_rho) {}

      void chain() final {

            const double a = this->adj_;
            //// (stock's edge order: edge 0 (log_omegas) whole, edge 1 (Gamma), edge 2 (rho); x.adj() += a * partials)
            if (log_omegas_.has_vars) {
                  const long R = elements_of_log_omegas_;
                  //// (cut HM1: adjoints in one piece: each chunk one Map add, the same one add an element in the same
                  ////  order, as DPM1 / DPM2)
                  const bool in_one_piece = log_omegas_.nodes == nullptr && log_omegas_.adjoints != nullptr;
                  for (long s = 0; s < R; s += elements_of_a_chunk_of_log_omegas_) {
                        const long e = std::min(R, s + elements_of_a_chunk_of_log_omegas_);
                        if (in_one_piece) {
                              Eigen::Map<Eigen::Array<double, -1, 1>>(log_omegas_.adjoints + s, e - s)
                                  += a * Eigen::Map<const Eigen::Array<double, -1, 1>>(partials_of_log_omegas_ + s, e - s);
                        } else {
                              for (long k = s; k < e; k++) log_omegas_.add_to_the_adjoint(k, a * partials_of_log_omegas_[k]);
                        }
                  }
            }
            if (Gamma_.has_vars) {
                  for (long k = 0; k < elements_of_Gamma_; k++) Gamma_.add_to_the_adjoint(k, a * partials_of_Gamma_[k]);
            }
            if (rho_.has_vars) {
                  for (long i = 0; i < rows_of_rho_; i++) rho_.add_to_the_adjoint(i, a * partials_of_rho_[i]);
            }

      }

};

template <typename T_omega, typename T_Gamma, typename T_rho>
bool hmm_marginal_runs_by_chunks(const T_omega& log_omegas,
                                 const T_Gamma& Gamma,
                                 const T_rho& rho) {

      using D_rho = std::decay_t<T_rho>;
      if (!runs_by_chunks(static_cast<long>(log_omegas.size()))) return false;
      if constexpr (is_a_matrix_operand_read_by_chunks<T_omega>::value && is_a_matrix_operand_read_by_chunks<T_Gamma>::value
                    && (std::is_same<D_rho, Eigen::Matrix<stan::math::var, -1, 1>>::value
                        || std::is_same<D_rho, Eigen::Matrix<double, -1, 1>>::value)) {
            (void)Gamma;
            return rows_are_read_by_chunks(rho);
      } else {
            (void)Gamma;
            (void)rho;
            return false;
      }

}

template <typename T_omega, typename T_Gamma, typename T_rho>
stan::math::var hmm_marginal_by_chunks(const T_omega& log_omegas,
                                       const T_Gamma& Gamma,
                                       const T_rho& rho) {

      namespace ac = ::nico::auto_chunking;
      using map_matrix_t = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
      using map_vector_t = Eigen::Map<Eigen::Matrix<double, -1, 1>>;
      const int n_states = log_omegas.rows();
      const int n_transitions = log_omegas.cols() - 1;
      const long K = n_states;
      const long C = static_cast<long>(n_transitions) + 1;
      const long R = static_cast<long>(log_omegas.size());

      //// (the operands: their nodes or numbers in the store of the evaluation, or read in place)
      matrix_operand_run_by_chunks log_omegas_o = matrix_operand_of(log_omegas);
      matrix_operand_run_by_chunks Gamma_o = matrix_operand_of(Gamma);
      const long G_rows = static_cast<long>(Gamma.rows());
      const long G_cols = static_cast<long>(Gamma.cols());
      const long G_size = G_rows * G_cols;
      const long rho_rows = static_cast<long>(rho.size());
      operand_run_by_chunks rho_o = operand_of(rho, rho_rows);
      fill_the_elements_of(Gamma_o, Gamma, 0, G_size);
      fill_the_rows_of(rho_o, rho, 0, rho_rows);

      //// (Stan's own: Gamma_val = value_of(Gamma), rho_val = value_of(rho), then hmm_check)
      map_matrix_t Gamma_val(ac::numbers_of_the_evaluation(std::max(G_size, 1L)), G_rows, G_cols);
      for (long k = 0; k < G_size; k++) Gamma_val.data()[k] = Gamma_o.value(k);
      map_vector_t rho_val(ac::numbers_of_the_evaluation(std::max(rho_rows, 1L)), rho_rows);
      for (long i = 0; i < rho_rows; i++) rho_val(i) = rho_o.value(i);
      stan::math::hmm_check(log_omegas, Gamma_val, rho_val, "hmm_marginal");

      //// (the calculator's chunk length, in columns of K)
      //// (cut MW1: C columns of K numbers, so the calculator's bytes of one chunk over the bytes of one column, cap C)
      const long columns_of_a_chunk = rows_of_a_chunk_by_the_calculator(C, K * bytes_of_a_row_of<T_omega>());

      //// (Stan's own: omegas = value_of(log_omegas).array().exp(), column chunk by column chunk)
      map_matrix_t omegas(ac::numbers_of_the_evaluation(R), K, C);
      for (long c0 = 0; c0 < C; c0 += columns_of_a_chunk) {
            const long m = std::min(C - c0, columns_of_a_chunk);
            fill_the_elements_of(log_omegas_o, log_omegas, c0 * K, m * K);
            double* const o = omegas.data() + c0 * K;
            for (long k = 0; k < m * K; k++) o[k] = log_omegas_o.value(c0 * K + k);
            Eigen::Map<Eigen::Array<double, -1, 1>> chunk_of_omegas(o, m * K);
            chunk_of_omegas = chunk_of_omegas.exp();
      }

      //// (Stan's own hmm_marginal_val: the forward pass)
      map_matrix_t alphas(ac::numbers_of_the_evaluation(R), K, C);
      map_vector_t alpha_log_norms(ac::numbers_of_the_evaluation(C), C);
      map_vector_t product_of_a_column(ac::numbers_of_the_evaluation(K), K);
      alphas.col(0) = omegas.col(0).cwiseProduct(rho_val);
      const double norm = alphas.col(0).maxCoeff();
      alphas.col(0) /= norm;
      alpha_log_norms(0) = std::log(norm);
      map_matrix_t Gamma_val_transpose(ac::numbers_of_the_evaluation(std::max(G_size, 1L)), G_cols, G_rows);
      Gamma_val_transpose = Gamma_val.transpose();
      for (long c0 = 0; c0 < C; c0 += columns_of_a_chunk) {
            const long c1 = std::min(C, c0 + columns_of_a_chunk);
            for (long n = std::max(c0, 1L); n < c1; ++n) {
                  product_of_a_column.noalias() = Gamma_val_transpose * alphas.col(n - 1);
                  alphas.col(n) = omegas.col(n).cwiseProduct(product_of_a_column);
                  const double col_norm = alphas.col(n).maxCoeff();
                  alphas.col(n) /= col_norm;
                  alpha_log_norms(n) = std::log(col_norm) + alpha_log_norms(n - 1);
            }
      }
      const double norm_norm = alpha_log_norms(n_transitions);
      const double log_marginal_density = std::log(alphas.col(n_transitions).sum()) + norm_norm;

      //// (Stan's own: the variables of the three Jacobian-adjoint products)
      const double unnormed_marginal = alphas.col(n_transitions).sum();
      const long N = static_cast<long>(n_transitions);
      map_matrix_t kappa(ac::numbers_of_the_evaluation(std::max(K * N, 1L)), K, N);
      map_vector_t kappa_log_norms(ac::numbers_of_the_evaluation(std::max(N, 1L)), N);
      map_vector_t grad_corr(ac::numbers_of_the_evaluation(std::max(N, 1L)), N);
      grad_corr.setZero();
      map_vector_t column_a_product_reads(ac::numbers_of_the_evaluation(K), K);
      if (N > 0) {
            kappa.col(N - 1).setOnes();
            kappa_log_norms(N - 1) = 0;
            grad_corr(N - 1) = std::exp(alpha_log_norms(N - 1) - norm_norm);
      }
      //// (the backward pass, n = N - 2 down to 0, its column chunks last to first)
      if (N > 1) {
            const long last_first = ((N - 2) / columns_of_a_chunk) * columns_of_a_chunk;
            for (long c0 = last_first; c0 >= 0; c0 -= columns_of_a_chunk) {
                  const long c1 = std::min(N - 1, c0 + columns_of_a_chunk);
                  for (long n = c1 - 1; n >= c0; --n) {
                        column_a_product_reads = omegas.col(n + 2).cwiseProduct(kappa.col(n + 1));
                        kappa.col(n).noalias() = Gamma_val * column_a_product_reads;
                        const double kappa_norm = kappa.col(n).maxCoeff();
                        kappa.col(n) /= kappa_norm;
                        kappa_log_norms(n) = std::log(kappa_norm) + kappa_log_norms(n + 1);
                        grad_corr(n) = std::exp(alpha_log_norms(n) + kappa_log_norms(n) - norm_norm);
                  }
            }
      }

      //// (edge 1, Gamma: partials_ += grad_corr[n] * alphas.col(n) * (kappa[n] .* omegas.col(n + 1))^T / unnormed,
      ////  n = N - 1 down to 0; the outer product as Eigen makes it, lhs(i) evaluated first, then rhs(j) * lhs(i))
      double* const partials_of_Gamma = ac::numbers_of_the_evaluation(std::max(G_size, 1L));
      if (Gamma_o.has_vars) {
            map_matrix_t P_G(partials_of_Gamma, G_rows, G_cols);
            P_G.setZero();
            //// (cut HM2: chunked BLAS3 GEMM P_G += L_blk * R_blk^T replacing scalar O(N K^2) outer-product loop.
            ////  Original loop preserved below)
            if constexpr (true) {
                  if (N > 0) {
                        const long m_max = std::min(N, columns_of_a_chunk);
                        double* const lhs_blk_buf = ac::numbers_of_the_evaluation(std::max(1L, K * m_max));
                        double* const rhs_blk_buf = ac::numbers_of_the_evaluation(std::max(1L, K * m_max));
                        const double inv_unnormed = 1.0 / unnormed_marginal;
                        const long last_first = ((N - 1) / columns_of_a_chunk) * columns_of_a_chunk;
                        for (long c0 = last_first; c0 >= 0; c0 -= columns_of_a_chunk) {
                              const long c1 = std::min(N, c0 + columns_of_a_chunk);
                              const long m = c1 - c0;
                              map_matrix_t L_blk(lhs_blk_buf, K, m);
                              map_matrix_t R_blk(rhs_blk_buf, K, m);
                              for (long q = 0; q < m; q++) {
                                    const long n = c0 + q;
                                    L_blk.col(q) = (grad_corr(n) * inv_unnormed) * alphas.col(n);
                                    R_blk.col(q) = kappa.col(n).cwiseProduct(omegas.col(n + 1));
                              }
                              P_G.noalias() += L_blk * R_blk.transpose();
                        }
                  }
            } else {
                  map_vector_t lhs(ac::numbers_of_the_evaluation(K), K);
                  map_vector_t rhs(ac::numbers_of_the_evaluation(K), K);
                  for (long n = N - 1; n >= 0; --n) {
                        lhs = grad_corr(n) * alphas.col(n);
                        rhs = kappa.col(n).cwiseProduct(omegas.col(n + 1));
                        for (long j = 0; j < G_cols; j++) {
                              for (long i = 0; i < G_rows; i++) P_G(i, j) += (rhs(j) * lhs(i)) / unnormed_marginal;
                        }
                  }
            }
      }

      double* const partials_of_log_omegas = ac::numbers_of_the_evaluation(R);
      double* const partials_of_rho = rho_o.has_vars ? rho_o.partials : nullptr;
      if (log_omegas_o.has_vars || rho_o.has_vars) {
            map_matrix_t P_omega(partials_of_log_omegas, K, C);
            if (N == 0) {
                  //// (Stan's own boundary terms with no transition)
                  const double e = std::exp(log_marginal_density);
                  if (log_omegas_o.has_vars) P_omega = omegas.cwiseProduct(rho_val) / e;
                  if (rho_o.has_vars) map_vector_t(partials_of_rho, K) = omegas.col(0) / e;
            } else {
                  const double grad_corr_boundary = std::exp(kappa_log_norms(0) - norm_norm);
                  map_vector_t C_vec(ac::numbers_of_the_evaluation(K), K);
                  column_a_product_reads = omegas.col(1).cwiseProduct(kappa.col(0));
                  C_vec.noalias() = Gamma_val * column_a_product_reads;
                  if (log_omegas_o.has_vars) {
                        //// (log_omega_jacad.col(n + 1) = grad_corr[n] * kappa[n] .* (Gamma_val^T * alphas.col(n)), n = N - 1
                        ////  down to 0, its column chunks last to first; then the partial jacad .* (omegas / unnormed))
                        //// (cut HM2: chunked BLAS3 GEMM into P_omega.middleCols(c0 + 1, m) reusing Gamma_val_transpose,
                        ////  replacing per-column GEMV. Original loop preserved in else)
                        const long last_first = ((N - 1) / columns_of_a_chunk) * columns_of_a_chunk;
                        if constexpr (true) {
                              for (long c0 = last_first; c0 >= 0; c0 -= columns_of_a_chunk) {
                                    const long c1 = std::min(N, c0 + columns_of_a_chunk);
                                    const long m = c1 - c0;
                                    P_omega.middleCols(c0 + 1, m).noalias() = Gamma_val_transpose * alphas.middleCols(c0, m);
                                    for (long q = 0; q < m; q++) {
                                          const long n = c0 + q;
                                          P_omega.col(n + 1) = grad_corr(n) * kappa.col(n).cwiseProduct(P_omega.col(n + 1));
                                    }
                              }
                        } else {
                              for (long c0 = last_first; c0 >= 0; c0 -= columns_of_a_chunk) {
                                    const long c1 = std::min(N, c0 + columns_of_a_chunk);
                                    for (long n = c1 - 1; n >= c0; --n) {
                                          product_of_a_column.noalias() = Gamma_val.transpose() * alphas.col(n);
                                          P_omega.col(n + 1) = grad_corr(n) * kappa.col(n).cwiseProduct(product_of_a_column);
                                    }
                              }
                        }
                        P_omega.col(0) = grad_corr_boundary * C_vec.cwiseProduct(rho_val);
                        for (long c0 = 0; c0 < C; c0 += columns_of_a_chunk) {
                              const long m = std::min(C - c0, columns_of_a_chunk);
                              P_omega.middleCols(c0, m)
                                  = P_omega.middleCols(c0, m).cwiseProduct(omegas.middleCols(c0, m) / unnormed_marginal);
                        }
                  }
                  if (rho_o.has_vars) {
                        map_vector_t(partials_of_rho, K)
                            = grad_corr_boundary * C_vec.cwiseProduct(omegas.col(0)) / unnormed_marginal;
                  }
            }
      }

      return stan::math::var(new node_of_hmm_marginal_run_by_chunks(
          log_marginal_density, log_omegas_o, Gamma_o, rho_o, partials_of_log_omegas, partials_of_Gamma, partials_of_rho,
          R, columns_of_a_chunk * K, G_size, rho_rows));

}

}  // namespace chunked_functions
}  // namespace nico
