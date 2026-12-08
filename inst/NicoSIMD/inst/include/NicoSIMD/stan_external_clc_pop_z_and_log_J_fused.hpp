#pragma once

//// -------------------------------------------------------------------------------------
//// Fused tiled AVX-512 / AVX2 population-standardised cutpoint transform (z_pop_raw,
//// log_J_z_pop) for the 4-class CLC-MVOP model.
////
//// Stan declaration:
////   matrix nico_clc_pop_z_and_log_J(
////         vector C_t,
////         vector beta_ct,
////         data array[,] matrix X_std_all,
////         data int class_idx,
////         data int test_idx,
////         data int n_covs_ct,
////         vector log_weight_raw
////   );
////
//// Returns [n_thr, 2]:
////   col 1 = z_pop_raw[1..n_thr]
////   col 2 = log_J_z_pop[1..n_thr]
//// -------------------------------------------------------------------------------------

#include "/home/enzocerullo/R/R-4.3.3/lib/R/library/NicoSIMD/include/NicoSIMD/stan_external_functions.hpp"
#include "/home/enzocerullo/R/R-4.3.3/lib/R/library/NicoSIMD/include/NicoSIMD/math/nico_double_probability_reference.hpp"

#include <stan/math/prim.hpp>
#include <stan/math/rev.hpp>

#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace nico::math::clc_pop_z_fused {

static constexpr double CLC_FUSED_HALF_LOG_2PI = 0.918938533204672741780329736405617640;
static constexpr double CLC_FUSED_INV_SQRT_2PI = 0.398942280401432677939946059934381868;
static constexpr int CLC_FUSED_TILE = 256;

struct clc_pop_z_scratch_t {
      Eigen::Matrix<double, -1, 1> d_Xbeta;
      Eigen::Matrix<double, -1, 1> d_lw;
      Eigen::Matrix<double, -1, 1> d_beta;

      void ensure(
            const int n_std,
            const int n_covs
      ) {
            if (d_Xbeta.rows() < n_std) {
                  d_Xbeta.resize(n_std);
                  d_lw.resize(n_std);
            }
            if (d_beta.rows() < n_covs) {
                  d_beta.resize(n_covs);
            }
      }
};

inline clc_pop_z_scratch_t &clc_pop_z_thread_scratch() {
      static thread_local clc_pop_z_scratch_t scratch_obj;
      return scratch_obj;
}

inline double clc_pop_z_tiled_log_prob_tail(
      const double *log_wn_ptr,
      const double *Xbeta_ptr,
      const int n_std,
      const double C_k,
      const double sign_m
) {
      double buf_val[CLC_FUSED_TILE];
      double max_term = -std::numeric_limits<double>::infinity();
      for (int tile_start = 0; tile_start < n_std; tile_start += CLC_FUSED_TILE) {
            const int tile_len = (tile_start + CLC_FUSED_TILE <= n_std)
                                 ? CLC_FUSED_TILE
                                 : (n_std - tile_start);
            for (int local_idx = 0; local_idx < tile_len; local_idx++) {
                  buf_val[local_idx] = sign_m * (C_k - Xbeta_ptr[tile_start + local_idx]);
            }
            nico::math::k_log_Phi(
                  buf_val,
                  tile_len
            );
            for (int local_idx = 0; local_idx < tile_len; local_idx++) {
                  const double cur_term = log_wn_ptr[tile_start + local_idx] + buf_val[local_idx];
                  if (cur_term > max_term) {
                        max_term = cur_term;
                  }
            }
      }
      double sum_exp = 0.0;
      for (int tile_start = 0; tile_start < n_std; tile_start += CLC_FUSED_TILE) {
            const int tile_len = (tile_start + CLC_FUSED_TILE <= n_std)
                                 ? CLC_FUSED_TILE
                                 : (n_std - tile_start);
            for (int local_idx = 0; local_idx < tile_len; local_idx++) {
                  buf_val[local_idx] = sign_m * (C_k - Xbeta_ptr[tile_start + local_idx]);
            }
            nico::math::k_log_Phi(
                  buf_val,
                  tile_len
            );
            for (int local_idx = 0; local_idx < tile_len; local_idx++) {
                  buf_val[local_idx] = log_wn_ptr[tile_start + local_idx] + buf_val[local_idx] - max_term;
            }
            nico::math::k_exp(
                  buf_val,
                  tile_len
            );
            for (int local_idx = 0; local_idx < tile_len; local_idx++) {
                  sum_exp += buf_val[local_idx];
            }
      }
      return max_term + std::log(sum_exp);
}

} //// namespace nico::math::clc_pop_z_fused

//// -------------------------------------------------------------------------------------
//// Global-scope Stan external function
//// -------------------------------------------------------------------------------------
template <typename T_C_t, typename T_beta_ct, typename T_lw>
inline Eigen::Matrix<stan::return_type_t<T_C_t, T_beta_ct, T_lw>, -1, -1>
nico_clc_pop_z_and_log_J(
      const T_C_t &C_t_arg,
      const T_beta_ct &beta_ct_arg,
      const std::vector<std::vector<Eigen::Matrix<double, -1, -1>>> &X_std_all,
      const int class_idx,
      const int test_idx,
      const int n_covs_ct,
      const T_lw &log_weight_raw_arg,
      std::ostream *pstream__
) {
      (void)pstream__;
      static constexpr int TILE = nico::math::clc_pop_z_fused::CLC_FUSED_TILE;
      static constexpr double HALF_LOG_2PI = nico::math::clc_pop_z_fused::CLC_FUSED_HALF_LOG_2PI;
      static constexpr double INV_SQRT_2PI = nico::math::clc_pop_z_fused::CLC_FUSED_INV_SQRT_2PI;

      if (class_idx < 1 || class_idx > static_cast<int>(X_std_all.size())) {
            throw std::domain_error("nico_clc_pop_z_and_log_J: class_idx out of range.");
      }
      if (test_idx < 1 || test_idx > static_cast<int>(X_std_all[class_idx - 1].size())) {
            throw std::domain_error("nico_clc_pop_z_and_log_J: test_idx out of range.");
      }
      const Eigen::Matrix<double, -1, -1> &X_std_arg = X_std_all[class_idx - 1][test_idx - 1];

      const auto &C_t_ref = stan::math::to_ref(C_t_arg);
      const auto &beta_ct_ref = stan::math::to_ref(beta_ct_arg);
      const auto &lw_ref = stan::math::to_ref(log_weight_raw_arg);

      const int n_thr = static_cast<int>(C_t_ref.size());
      const int n_std = static_cast<int>(lw_ref.size());
      const int n_covs_beta = static_cast<int>(beta_ct_ref.size());

      if (n_covs_ct < 0 || n_covs_ct > n_covs_beta) {
            throw std::domain_error("nico_clc_pop_z_and_log_J: n_covs_ct out of range.");
      }
      if (static_cast<int>(X_std_arg.rows()) != n_std || static_cast<int>(X_std_arg.cols()) < n_covs_ct) {
            throw std::domain_error("nico_clc_pop_z_and_log_J: X_std_ct dimension mismatch.");
      }

      Eigen::Matrix<stan::return_type_t<T_C_t, T_beta_ct, T_lw>, -1, -1> out_mat(
            n_thr,
            2
      );
      if (n_thr == 0 || n_std == 0) {
            out_mat.setZero();
            return out_mat;
      }

      constexpr bool is_all_const = stan::is_constant_all<T_C_t, T_beta_ct, T_lw>::value;

      //// Extract pure-double inputs
      Eigen::Matrix<double, -1, 1> C_val_local;
      Eigen::Matrix<double, -1, 1> norm_w_local;
      Eigen::Matrix<double, -1, 1> log_wn_local;
      Eigen::Matrix<double, -1, 1> Xbeta_local;
      Eigen::Matrix<double, -1, 1> z_val_local;
      Eigen::Matrix<double, -1, 1> log_J_val_local;
      Eigen::Matrix<double, -1, 1> log_num_J_local;
      Eigen::Matrix<double, -1, 1> p_pop_local;
      Eigen::Matrix<double, -1, 1> q_pop_local;
      Eigen::Matrix<double, -1, 1> log_p_local;
      Eigen::Matrix<double, -1, 1> log_q_local;
      Eigen::Matrix<int, -1, 1> tail_mode_local;

      double *C_val_ptr = nullptr;
      double *norm_w_ptr = nullptr;
      double *log_wn_ptr = nullptr;
      double *Xbeta_ptr = nullptr;
      double *z_val_ptr = nullptr;
      double *log_J_val_ptr = nullptr;
      double *log_num_J_ptr = nullptr;
      double *p_pop_ptr = nullptr;
      double *q_pop_ptr = nullptr;
      double *log_p_ptr = nullptr;
      double *log_q_ptr = nullptr;
      int *tail_mode_ptr = nullptr;

      if constexpr (is_all_const) {
            C_val_local.resize(n_thr);
            norm_w_local.resize(n_std);
            log_wn_local.resize(n_std);
            Xbeta_local.resize(n_std);
            z_val_local.resize(n_thr);
            log_J_val_local.resize(n_thr);
            log_num_J_local.resize(n_thr);
            p_pop_local.resize(n_thr);
            q_pop_local.resize(n_thr);
            log_p_local.resize(n_thr);
            log_q_local.resize(n_thr);
            tail_mode_local.resize(n_thr);
            C_val_ptr = C_val_local.data();
            norm_w_ptr = norm_w_local.data();
            log_wn_ptr = log_wn_local.data();
            Xbeta_ptr = Xbeta_local.data();
            z_val_ptr = z_val_local.data();
            log_J_val_ptr = log_J_val_local.data();
            log_num_J_ptr = log_num_J_local.data();
            p_pop_ptr = p_pop_local.data();
            q_pop_ptr = q_pop_local.data();
            log_p_ptr = log_p_local.data();
            log_q_ptr = log_q_local.data();
            tail_mode_ptr = tail_mode_local.data();
      } else {
            auto &mem_alloc = stan::math::ChainableStack::instance_->memalloc_;
            C_val_ptr = mem_alloc.alloc_array<double>(n_thr);
            norm_w_ptr = mem_alloc.alloc_array<double>(n_std);
            log_wn_ptr = mem_alloc.alloc_array<double>(n_std);
            Xbeta_ptr = mem_alloc.alloc_array<double>(n_std);
            z_val_ptr = mem_alloc.alloc_array<double>(n_thr);
            log_J_val_ptr = mem_alloc.alloc_array<double>(n_thr);
            log_num_J_ptr = mem_alloc.alloc_array<double>(n_thr);
            p_pop_ptr = mem_alloc.alloc_array<double>(n_thr);
            q_pop_ptr = mem_alloc.alloc_array<double>(n_thr);
            log_p_ptr = mem_alloc.alloc_array<double>(n_thr);
            log_q_ptr = mem_alloc.alloc_array<double>(n_thr);
            tail_mode_ptr = mem_alloc.alloc_array<int>(n_thr);
      }

      for (int thr_index = 0; thr_index < n_thr; thr_index++) {
            C_val_ptr[thr_index] = stan::math::value_of(C_t_ref.coeff(thr_index));
      }

      //// Normalise log weights in pure double with tiled AVX-512 exp
      double max_lw = -std::numeric_limits<double>::infinity();
      for (int prof_index = 0; prof_index < n_std; prof_index++) {
            const double cur_lw = stan::math::value_of(lw_ref.coeff(prof_index));
            log_wn_ptr[prof_index] = cur_lw;
            if (cur_lw > max_lw) {
                  max_lw = cur_lw;
            }
      }
      double sum_w = 0.0;
      for (int tile_start = 0; tile_start < n_std; tile_start += TILE) {
            const int tile_len = (tile_start + TILE <= n_std)
                                 ? TILE
                                 : (n_std - tile_start);
            for (int local_idx = 0; local_idx < tile_len; local_idx++) {
                  norm_w_ptr[tile_start + local_idx] = log_wn_ptr[tile_start + local_idx] - max_lw;
            }
            nico::math::k_exp(
                  norm_w_ptr + tile_start,
                  tile_len
            );
            for (int local_idx = 0; local_idx < tile_len; local_idx++) {
                  sum_w += norm_w_ptr[tile_start + local_idx];
            }
      }
      const double log_total_w = max_lw + std::log(sum_w);
      const double inv_sum_w = 1.0 / sum_w;
      for (int prof_index = 0; prof_index < n_std; prof_index++) {
            norm_w_ptr[prof_index] *= inv_sum_w;
            log_wn_ptr[prof_index] -= log_total_w;
      }

      //// Compute Xbeta = X_std[, 1:n_covs_ct] * beta_ct in pure double Eigen GEMV
      Eigen::Map<Eigen::Matrix<double, -1, 1>> Xbeta_map(
            Xbeta_ptr,
            n_std
      );
      if (n_covs_ct > 0) {
            Eigen::Matrix<double, -1, 1> beta_val(n_covs_ct);
            for (int cov_index = 0; cov_index < n_covs_ct; cov_index++) {
                  beta_val(cov_index) = stan::math::value_of(beta_ct_ref.coeff(cov_index));
            }
            Xbeta_map.noalias() = X_std_arg.leftCols(n_covs_ct) * beta_val;
      } else {
            Xbeta_map.setZero();
      }

      //// Forward tiled pass across all cutpoints k = 0 .. n_thr - 1
      double buf_tail[TILE];
      double buf_exp[TILE];
      for (int thr_index = 0; thr_index < n_thr; thr_index++) {
            const double C_k = C_val_ptr[thr_index];
            double p_pop = 0.0;
            double q_pop = 0.0;
            double max_exp = -std::numeric_limits<double>::infinity();

            for (int tile_start = 0; tile_start < n_std; tile_start += TILE) {
                  const int tile_len = (tile_start + TILE <= n_std)
                                       ? TILE
                                       : (n_std - tile_start);
                  for (int local_idx = 0; local_idx < tile_len; local_idx++) {
                        const double m_val = C_k - Xbeta_ptr[tile_start + local_idx];
                        buf_tail[local_idx] = -std::abs(m_val);
                        const double exp_cur = log_wn_ptr[tile_start + local_idx] - 0.5 * m_val * m_val;
                        if (exp_cur > max_exp) {
                              max_exp = exp_cur;
                        }
                  }
                  nico::math::k_Phi(
                        buf_tail,
                        tile_len
                  );
                  for (int local_idx = 0; local_idx < tile_len; local_idx++) {
                        const int prof_index = tile_start + local_idx;
                        const double m_val = C_k - Xbeta_ptr[prof_index];
                        const double t_val = buf_tail[local_idx];
                        const double p_cur = (m_val <= 0.0) ? t_val : (1.0 - t_val);
                        const double q_cur = (m_val <= 0.0) ? (1.0 - t_val) : t_val;
                        const double w_cur = norm_w_ptr[prof_index];
                        p_pop += w_cur * p_cur;
                        q_pop += w_cur * q_cur;
                  }
            }

            double sum_scaled = 0.0;
            for (int tile_start = 0; tile_start < n_std; tile_start += TILE) {
                  const int tile_len = (tile_start + TILE <= n_std)
                                       ? TILE
                                       : (n_std - tile_start);
                  for (int local_idx = 0; local_idx < tile_len; local_idx++) {
                        const int prof_index = tile_start + local_idx;
                        const double m_val = C_k - Xbeta_ptr[prof_index];
                        buf_exp[local_idx] = log_wn_ptr[prof_index] - 0.5 * m_val * m_val - max_exp;
                  }
                  nico::math::k_exp(
                        buf_exp,
                        tile_len
                  );
                  for (int local_idx = 0; local_idx < tile_len; local_idx++) {
                        sum_scaled += buf_exp[local_idx];
                  }
            }

            double z_cur = 0.0;
            int tail_mode = 0;
            double log_p_cur = 0.0;
            double log_q_cur = 0.0;
            if (p_pop < 1e-12) {
                  tail_mode = -1;
                  log_p_cur = nico::math::clc_pop_z_fused::clc_pop_z_tiled_log_prob_tail(
                        log_wn_ptr,
                        Xbeta_ptr,
                        n_std,
                        C_k,
                        1.0
                  );
                  log_q_cur = std::log1p(-std::exp(log_p_cur));
                  z_cur = nico::math::reference::nico_inv_Phi_from_log_p(
                        log_p_cur,
                        log_q_cur
                  );
            } else if (q_pop < 1e-12) {
                  tail_mode = 1;
                  log_q_cur = nico::math::clc_pop_z_fused::clc_pop_z_tiled_log_prob_tail(
                        log_wn_ptr,
                        Xbeta_ptr,
                        n_std,
                        C_k,
                        -1.0
                  );
                  log_p_cur = std::log1p(-std::exp(log_q_cur));
                  z_cur = nico::math::reference::nico_inv_Phi_from_log_p(
                        log_p_cur,
                        log_q_cur
                  );
            } else if (p_pop <= 0.5) {
                  z_cur = stan::math::inv_Phi(p_pop);
            } else {
                  z_cur = -stan::math::inv_Phi(q_pop);
            }

            const double log_num_J_cur = max_exp + std::log(sum_scaled);
            const double log_J_cur = log_num_J_cur + 0.5 * z_cur * z_cur;

            z_val_ptr[thr_index] = z_cur;
            log_J_val_ptr[thr_index] = log_J_cur;
            log_num_J_ptr[thr_index] = log_num_J_cur;
            p_pop_ptr[thr_index] = p_pop;
            q_pop_ptr[thr_index] = q_pop;
            log_p_ptr[thr_index] = log_p_cur;
            log_q_ptr[thr_index] = log_q_cur;
            tail_mode_ptr[thr_index] = tail_mode;
      }

      if constexpr (is_all_const) {
            for (int thr_index = 0; thr_index < n_thr; thr_index++) {
                  out_mat(thr_index, 0) = z_val_ptr[thr_index];
                  out_mat(thr_index, 1) = log_J_val_ptr[thr_index];
            }
            return out_mat;
      } else {
            auto &mem_alloc = stan::math::ChainableStack::instance_->memalloc_;
            stan::math::vari **out_z_vis = mem_alloc.alloc_array<stan::math::vari *>(n_thr);
            stan::math::vari **out_lj_vis = mem_alloc.alloc_array<stan::math::vari *>(n_thr);
            for (int thr_index = 0; thr_index < n_thr; thr_index++) {
                  stan::math::var z_node(z_val_ptr[thr_index]);
                  stan::math::var lj_node(log_J_val_ptr[thr_index]);
                  out_mat(thr_index, 0) = z_node;
                  out_mat(thr_index, 1) = lj_node;
                  out_z_vis[thr_index] = z_node.vi_;
                  out_lj_vis[thr_index] = lj_node.vi_;
            }

            constexpr bool has_C_grad = !stan::is_constant_all<T_C_t>::value;
            constexpr bool has_beta_grad = !stan::is_constant_all<T_beta_ct>::value;
            constexpr bool has_lw_grad = !stan::is_constant_all<T_lw>::value;

            stan::math::vari **C_vis = nullptr;
            if constexpr (has_C_grad) {
                  C_vis = mem_alloc.alloc_array<stan::math::vari *>(n_thr);
                  for (int thr_index = 0; thr_index < n_thr; thr_index++) {
                        C_vis[thr_index] = C_t_ref.coeff(thr_index).vi_;
                  }
            }

            stan::math::vari **beta_vis = nullptr;
            const double *X_data_ptr = nullptr;
            int X_outer_stride = n_std;
            if constexpr (has_beta_grad) {
                  if (n_covs_ct > 0) {
                        beta_vis = mem_alloc.alloc_array<stan::math::vari *>(n_covs_ct);
                        for (int cov_index = 0; cov_index < n_covs_ct; cov_index++) {
                              beta_vis[cov_index] = beta_ct_ref.coeff(cov_index).vi_;
                        }
                        X_data_ptr = X_std_arg.data();
                        X_outer_stride = static_cast<int>(X_std_arg.rows());
                  }
            }

            stan::math::vari **lw_vis = nullptr;
            if constexpr (has_lw_grad) {
                  lw_vis = mem_alloc.alloc_array<stan::math::vari *>(n_std);
                  for (int prof_index = 0; prof_index < n_std; prof_index++) {
                        lw_vis[prof_index] = lw_ref.coeff(prof_index).vi_;
                  }
            }

            stan::math::reverse_pass_callback(
                  [n_thr,
                   n_std,
                   n_covs_ct,
                   C_val_ptr,
                   norm_w_ptr,
                   log_wn_ptr,
                   Xbeta_ptr,
                   z_val_ptr,
                   log_J_val_ptr,
                   log_num_J_ptr,
                   p_pop_ptr,
                   q_pop_ptr,
                   log_p_ptr,
                   log_q_ptr,
                   tail_mode_ptr,
                   out_z_vis,
                   out_lj_vis,
                   C_vis,
                   beta_vis,
                   X_data_ptr,
                   X_outer_stride,
                   lw_vis]() mutable {
                        nico::math::clc_pop_z_fused::clc_pop_z_scratch_t &ws =
                              nico::math::clc_pop_z_fused::clc_pop_z_thread_scratch();
                        ws.ensure(
                              n_std,
                              (n_covs_ct > 0) ? n_covs_ct : 1
                        );
                        double *d_Xbeta_ptr = ws.d_Xbeta.data();
                        double *d_lw_ptr = ws.d_lw.data();
                        for (int prof_index = 0; prof_index < n_std; prof_index++) {
                              d_Xbeta_ptr[prof_index] = 0.0;
                              d_lw_ptr[prof_index] = 0.0;
                        }

                        double rev_alpha[TILE];
                        double rev_aux[TILE];

                        for (int thr_index = 0; thr_index < n_thr; thr_index++) {
                              const double adj_z = out_z_vis[thr_index]->adj_;
                              const double adj_lj = out_lj_vis[thr_index]->adj_;
                              if (adj_z == 0.0 && adj_lj == 0.0) {
                                    continue;
                              }

                              const double C_k = C_val_ptr[thr_index];
                              const double z_cur = z_val_ptr[thr_index];
                              const double log_J_cur = log_J_val_ptr[thr_index];
                              const double log_num_J_cur = log_num_J_ptr[thr_index];
                              const double grad_z_total = adj_z + adj_lj * z_cur;
                              const double grad_z_exp_lj = grad_z_total * std::exp(log_J_cur);
                              const int tail_mode = tail_mode_ptr[thr_index];

                              double d_C_sum = 0.0;

                              if (tail_mode == 0) {
                                    const double p_pop = p_pop_ptr[thr_index];
                                    const double q_pop = q_pop_ptr[thr_index];
                                    const bool use_upper = (p_pop > 0.5);
                                    const double inv_phi_z = 1.0 / (INV_SQRT_2PI * std::exp(-0.5 * z_cur * z_cur));
                                    const double grad_z_over_phi_z = grad_z_total * inv_phi_z;

                                    for (int tile_start = 0; tile_start < n_std; tile_start += TILE) {
                                          const int tile_len = (tile_start + TILE <= n_std)
                                                               ? TILE
                                                               : (n_std - tile_start);
                                          for (int local_idx = 0; local_idx < tile_len; local_idx++) {
                                                const int prof_index = tile_start + local_idx;
                                                const double m_val = C_k - Xbeta_ptr[prof_index];
                                                rev_alpha[local_idx] = log_wn_ptr[prof_index]
                                                                       - 0.5 * m_val * m_val
                                                                       - log_num_J_cur;
                                                rev_aux[local_idx] = -std::abs(m_val);
                                          }
                                          nico::math::k_exp(
                                                rev_alpha,
                                                tile_len
                                          );
                                          if (lw_vis != nullptr) {
                                                nico::math::k_Phi(
                                                      rev_aux,
                                                      tile_len
                                                );
                                          }
                                          for (int local_idx = 0; local_idx < tile_len; local_idx++) {
                                                const int prof_index = tile_start + local_idx;
                                                const double m_val = C_k - Xbeta_ptr[prof_index];
                                                const double a_val = rev_alpha[local_idx];
                                                const double d_m = a_val * (grad_z_exp_lj - adj_lj * m_val);
                                                d_C_sum += d_m;
                                                d_Xbeta_ptr[prof_index] -= d_m;

                                                if (lw_vis != nullptr) {
                                                      const double w_val = norm_w_ptr[prof_index];
                                                      const double t_val = rev_aux[local_idx];
                                                      double diff_prob = 0.0;
                                                      if (!use_upper) {
                                                            const double p_cur = (m_val <= 0.0) ? t_val : (1.0 - t_val);
                                                            diff_prob = p_cur - p_pop;
                                                      } else {
                                                            const double q_cur = (m_val <= 0.0) ? (1.0 - t_val) : t_val;
                                                            diff_prob = q_pop - q_cur;
                                                      }
                                                      d_lw_ptr[prof_index] +=
                                                            grad_z_over_phi_z * w_val * diff_prob
                                                            + adj_lj * (a_val - w_val);
                                                }
                                          }
                                    }
                              } else if (tail_mode == -1) {
                                    const double log_p_cur = log_p_ptr[thr_index];
                                    const double log_inv_phi_z = 0.5 * z_cur * z_cur + HALF_LOG_2PI;

                                    for (int tile_start = 0; tile_start < n_std; tile_start += TILE) {
                                          const int tile_len = (tile_start + TILE <= n_std)
                                                               ? TILE
                                                               : (n_std - tile_start);
                                          for (int local_idx = 0; local_idx < tile_len; local_idx++) {
                                                const int prof_index = tile_start + local_idx;
                                                const double m_val = C_k - Xbeta_ptr[prof_index];
                                                rev_alpha[local_idx] = log_wn_ptr[prof_index]
                                                                       - 0.5 * m_val * m_val
                                                                       - log_num_J_cur;
                                                rev_aux[local_idx] = m_val;
                                          }
                                          nico::math::k_exp(
                                                rev_alpha,
                                                tile_len
                                          );
                                          if (lw_vis != nullptr) {
                                                nico::math::k_log_Phi(
                                                      rev_aux,
                                                      tile_len
                                                );
                                          }
                                          for (int local_idx = 0; local_idx < tile_len; local_idx++) {
                                                const int prof_index = tile_start + local_idx;
                                                const double m_val = C_k - Xbeta_ptr[prof_index];
                                                const double a_val = rev_alpha[local_idx];
                                                const double d_m = a_val * (grad_z_exp_lj - adj_lj * m_val);
                                                d_C_sum += d_m;
                                                d_Xbeta_ptr[prof_index] -= d_m;

                                                if (lw_vis != nullptr) {
                                                      const double w_val = norm_w_ptr[prof_index];
                                                      const double d_w = grad_z_total * (
                                                            std::exp(log_wn_ptr[prof_index] + rev_aux[local_idx] + log_inv_phi_z)
                                                            - std::exp(log_wn_ptr[prof_index] + log_p_cur + log_inv_phi_z)
                                                      );
                                                      d_lw_ptr[prof_index] += d_w + adj_lj * (a_val - w_val);
                                                }
                                          }
                                    }
                              } else {
                                    const double log_q_cur = log_q_ptr[thr_index];
                                    const double log_inv_phi_z = 0.5 * z_cur * z_cur + HALF_LOG_2PI;

                                    for (int tile_start = 0; tile_start < n_std; tile_start += TILE) {
                                          const int tile_len = (tile_start + TILE <= n_std)
                                                               ? TILE
                                                               : (n_std - tile_start);
                                          for (int local_idx = 0; local_idx < tile_len; local_idx++) {
                                                const int prof_index = tile_start + local_idx;
                                                const double m_val = C_k - Xbeta_ptr[prof_index];
                                                rev_alpha[local_idx] = log_wn_ptr[prof_index]
                                                                       - 0.5 * m_val * m_val
                                                                       - log_num_J_cur;
                                                rev_aux[local_idx] = -m_val;
                                          }
                                          nico::math::k_exp(
                                                rev_alpha,
                                                tile_len
                                          );
                                          if (lw_vis != nullptr) {
                                                nico::math::k_log_Phi(
                                                      rev_aux,
                                                      tile_len
                                                );
                                          }
                                          for (int local_idx = 0; local_idx < tile_len; local_idx++) {
                                                const int prof_index = tile_start + local_idx;
                                                const double m_val = C_k - Xbeta_ptr[prof_index];
                                                const double a_val = rev_alpha[local_idx];
                                                const double d_m = a_val * (grad_z_exp_lj - adj_lj * m_val);
                                                d_C_sum += d_m;
                                                d_Xbeta_ptr[prof_index] -= d_m;

                                                if (lw_vis != nullptr) {
                                                      const double w_val = norm_w_ptr[prof_index];
                                                      const double d_w = grad_z_total * (
                                                            std::exp(log_wn_ptr[prof_index] + log_q_cur + log_inv_phi_z)
                                                            - std::exp(log_wn_ptr[prof_index] + rev_aux[local_idx] + log_inv_phi_z)
                                                      );
                                                      d_lw_ptr[prof_index] += d_w + adj_lj * (a_val - w_val);
                                                }
                                          }
                                    }
                              }

                              if (C_vis != nullptr) {
                                    C_vis[thr_index]->adj_ += d_C_sum;
                              }
                        }

                        if (beta_vis != nullptr && n_covs_ct > 0 && X_data_ptr != nullptr) {
                              Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>> X_map(
                                    X_data_ptr,
                                    n_std,
                                    n_covs_ct,
                                    Eigen::OuterStride<>(X_outer_stride)
                              );
                              ws.d_beta.head(n_covs_ct).noalias() = X_map.transpose() * ws.d_Xbeta.head(n_std);
                              for (int cov_index = 0; cov_index < n_covs_ct; cov_index++) {
                                    beta_vis[cov_index]->adj_ += ws.d_beta(cov_index);
                              }
                        }

                        if (lw_vis != nullptr) {
                              for (int prof_index = 0; prof_index < n_std; prof_index++) {
                                    lw_vis[prof_index]->adj_ += d_lw_ptr[prof_index];
                              }
                        }
                  }
            );

            return out_mat;
      }
}
