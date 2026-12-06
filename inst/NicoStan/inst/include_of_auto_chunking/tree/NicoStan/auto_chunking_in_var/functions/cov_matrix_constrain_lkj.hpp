#pragma once
//// cov_matrix_constrain_lkj of (K (K - 1)) / 2 + K free values y into a K x K covariance matrix x, chunk by chunk (the
//// one design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of
//// stan/math/prim/constraint/cov_matrix_constrain_lkj.hpp (its body for a column of vars), in its order:
//// read_cov_matrix(corr_constrain(y.head(K choose 2)), positive_constrain(y.tail(K)), lp), that is z = tanh(y) of the
//// CPCs (no Jacobian term of corr_constrain here, as in Stan) and sds = exp(y) of the tail; with lp, read_cov_L's
//// lp += (sum(log(sds)) + log(2)) K and read_corr_L's lp += 0.5 (the sum over the CPCs of the columns 0 to K - 3 of
//// (K - c - 2) log1m(square(z))); L = diag(sds) Lc, Lc read_corr_L's Cholesky factor (functions/corr_matrix_constrain
//// .hpp's two functions); x = multiply_lower_tri_self_transpose(L) (functions/cov_matrix_constrain.hpp's two
//// functions). Run chunk by chunk over the free values in Stan's order (the CPCs column by column, then the sds), and
//// over the K K elements for diag(sds) Lc, the product and their reverses. Its reverse is the reverse of those same
//// operations as Stan's autodiff runs them on a column of vars: the product's, then diag(sds) Lc's
//// (sds.adj += L.adj Lc, Lc.adj = L.adj sds, the elements in reverse order), then read_corr_L's and its log_prob
//// terms', tanh's; for the sds read_cov_L's log terms' (sds.adj += (lp.adj K) / sds) and exp's. The one place Stan's
//// order is not kept is the product's sums (see functions/cov_matrix_constrain.hpp). Every store is in the store of the
//// evaluation made once (numbers_of_the_evaluation); x is the caller's matrix, filled in by reference with handles
//// onto x's two stores (hold_a_matrix_over_two_stores_of_the_evaluation, functions/stochastic_column_constrain.hpp,
//// agent 14's, used as it is). One node, made before x is filled in (so its reverse runs after every reader of x).
#include <NicoStan/auto_chunking_in_var/functions/corr_matrix_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/cov_matrix_constrain_lkj_declared.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <bool Jacobian>
class node_of_a_cov_matrix_constrain_lkj_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks y_;
      const double* Lc_;
      const double* L_;
      double* L_adjoints_;
      const double* x_adjoints_;
      const double* acc_before_;
      double* adjoint_of_each_row_;
      const double* sds_;
      double* sds_adjoints_;
      const long K_;
      const long free_values_;
      const long rows_of_a_chunk_;
      const long elements_of_a_chunk_;

      node_of_a_cov_matrix_constrain_lkj_run_by_chunks(const double value,
                                                       const operand_run_by_chunks& y,
                                                       const double* Lc,
                                                       const double* L,
                                                       double* L_adjoints,
                                                       const double* x_adjoints,
                                                       const double* acc_before,
                                                       double* adjoint_of_each_row,
                                                       const double* sds,
                                                       double* sds_adjoints,
                                                       const long K,
                                                       const long free_values,
                                                       const long rows_of_a_chunk,
                                                       const long elements_of_a_chunk,
                                                       const double* z)
          : stan::math::vari(value),
            y_(y),
            Lc_(Lc),
            L_(L),
            L_adjoints_(L_adjoints),
            x_adjoints_(x_adjoints),
            acc_before_(acc_before),
            adjoint_of_each_row_(adjoint_of_each_row),
            sds_(sds),
            sds_adjoints_(sds_adjoints),
            K_(K),
            free_values_(free_values),
            rows_of_a_chunk_(rows_of_a_chunk),
            elements_of_a_chunk_(elements_of_a_chunk),
            z_(z) {}
      //// (cut EX2, #3's FASTER WAY: tanh(y_p) of each CPC from the forward, kept in the store of the evaluation, as
      ////  stock's tanh vari keeps its value)
      const double* z_;

      void chain() final {

            const double lp_adj = this->adj_;
            //// (the product's reverse: L's adjoints)
            reverse_of_a_lower_triangle_times_its_transpose_by_chunks(L_, x_adjoints_, L_adjoints_, K_,
                                                                      elements_of_a_chunk_);
            //// (L = diag(sds) Lc's reverse, chunk by chunk over the K K elements from the last: sds.adj += L.adj Lc,
            ////  and Lc's adjoint L.adj sds written in place of L's)
            const long elements = K_ * K_;
            const long last_element_start = ((elements - 1) / elements_of_a_chunk_) * elements_of_a_chunk_;
            //// (cut DIV5: a = q % K_ and c = q / K_ stepped down with q from the last element, instead of two integer
            ////  divisions an element; stepped before the continue)
            long a_next = K_ - 1;
            long c_next = K_ - 1;
            for (long s = last_element_start; s >= 0; s -= elements_of_a_chunk_) {
                  const long e = std::min(elements, s + elements_of_a_chunk_);
                  for (long q = e - 1; q >= s; q--) {
                        const long a = a_next;
                        const long c = c_next;
                        if (--a_next < 0) {
                              a_next = K_ - 1;
                              c_next--;
                        }
                        if (a < c) continue;
                        const double L_adj = L_adjoints_[q];
                        sds_adjoints_[a] += L_adj * Lc_[q];
                        L_adjoints_[q] = L_adj * sds_[a];
                  }
            }
            //// (the last free value first, chunk by chunk from the last chunk: the sds, then the CPCs)
            const long n_CPCs = (K_ * (K_ - 1)) / 2;
            long r = K_ - 1;
            long c = K_ - 2;
            //// (cut CL1, UV1's form, 3010afb6's design: a stride-1 block read of vars takes its adds' place once, and in place
            ////  of the zeroing of the whole read at its first add, each chunk asks the engine whether its rows are first
            ////  written, so the one write of each free value p (by the sds arm or the CPC arm) assigns then, else adds;
            ////  every other kind keeps add_to_the_adjoint)
            double* y_adds = nullptr;
            bool the_chunks_decide = false;
            if (y_.is_a_column && y_.has_vars && y_.of_operand == nullptr && y_.replayed_operation < 0 && y_.reads_the_block
                && y_.stride == 1) {
                  y_adds = y_.block_gradient;
                  the_chunks_decide = y_.gradient_zeroed_where_first_written == false;
            }
            auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            const long last_start = ((free_values_ - 1) / rows_of_a_chunk_) * rows_of_a_chunk_;
            for (long s = last_start; s >= 0L; s -= rows_of_a_chunk_) {
                  const long e = std::min(free_values_, s + rows_of_a_chunk_);
                  const bool assigned = the_chunks_decide
                                        && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, y_adds + s, e - s);
                  const long sd_start = std::max(s, n_CPCs);
                  const long n_sd = (e > sd_start) ? (e - sd_start) : 0L;
                  if (n_sd > 0L) {
                        if (y_adds != nullptr) {
                              const long k0 = sd_start - n_CPCs;
                              Eigen::Map<Eigen::Array<double, -1, 1>> g_sd(y_adds + sd_start, n_sd);
                              const Eigen::Map<const Eigen::Array<double, -1, 1>> sds_arr(sds_ + k0, n_sd);
                              const Eigen::Map<const Eigen::Array<double, -1, 1>> sds_adj_arr(sds_adjoints_ + k0, n_sd);
                              if constexpr (Jacobian) {
                                    const double jac_add = lp_adj * static_cast<double>(K_);
                                    if (assigned) {
                                          g_sd = sds_adj_arr * sds_arr + jac_add;
                                    } else {
                                          g_sd += sds_adj_arr * sds_arr + jac_add;
                                    }
                              } else {
                                    if (assigned) {
                                          g_sd = sds_adj_arr * sds_arr;
                                    } else {
                                          g_sd += sds_adj_arr * sds_arr;
                                    }
                              }
                        } else {
                              for (long p = e - 1L; p >= sd_start; p -= 1L) {
                                    const long k = p - n_CPCs;
                                    double y_adj = sds_adjoints_[k] * sds_[k];
                                    if constexpr (Jacobian) {
                                          y_adj += lp_adj * static_cast<double>(K_);
                                    }
                                    y_.add_to_the_adjoint(p, y_adj);
                              }
                        }
                  }
                  const long cpc_end = std::min(e, n_CPCs);
                  const long n_cpc = (cpc_end > s) ? (cpc_end - s) : 0L;
                  if (n_cpc > 0L) {
                        if (y_adds != nullptr && assigned && y_.block_values != nullptr) {
                              for (long p = cpc_end - 1L; p >= s; p -= 1L) {
                                    const double z = z_[p];
                                    double z_adj = read_corr_L_reverse_of_a_CPC(z, r, c, p, K_, Lc_, L_adjoints_, acc_before_,
                                                                                adjoint_of_each_row_);
                                    if constexpr (Jacobian) {
                                          if (c <= K_ - 3L) {
                                                const double log1m_adj = (lp_adj * 0.5) * static_cast<double>(K_ - c - 2L);
                                                z_adj += (log1m_adj / (z * z - 1.0)) * 2.0 * z;
                                          }
                                    }
                                    y_adds[p] = z_adj;
                                    if (r > c + 1L) {
                                          r -= 1L;
                                    } else {
                                          c -= 1L;
                                          r = K_ - 1L;
                                    }
                              }
                              Eigen::Map<Eigen::Array<double, -1, 1>> g_cpc(y_adds + s, n_cpc);
                              const Eigen::Map<const Eigen::Array<double, -1, 1>> v_cpc(y_.block_values + s, n_cpc);
                              g_cpc /= v_cpc.cosh().square();
                        } else {
                              for (long p = cpc_end - 1L; p >= s; p -= 1L) {
                                    const double v = y_.value(p);
                                    const double z = z_[p];
                                    double z_adj = read_corr_L_reverse_of_a_CPC(z, r, c, p, K_, Lc_, L_adjoints_, acc_before_,
                                                                                adjoint_of_each_row_);
                                    if constexpr (Jacobian) {
                                          if (c <= K_ - 3L) {
                                                const double log1m_adj = (lp_adj * 0.5) * static_cast<double>(K_ - c - 2L);
                                                z_adj += (log1m_adj / (z * z - 1.0)) * 2.0 * z;
                                          }
                                    }
                                    const double a_cosh = std::cosh(v);
                                    if (y_adds != nullptr) {
                                          if (assigned) y_adds[p] = z_adj / (a_cosh * a_cosh); else y_adds[p] += z_adj / (a_cosh * a_cosh);
                                    } else {
                                          y_.add_to_the_adjoint(p, z_adj / (a_cosh * a_cosh));
                                    }
                                    if (r > c + 1L) {
                                          r -= 1L;
                                    } else {
                                          c -= 1L;
                                          r = K_ - 1L;
                                    }
                              }
                        }
                  }
            }
            //// (cut CL1: every chunk's rows now zeroed where first written or assigned, so the flag is set once here)
            if (the_chunks_decide) y_.gradient_zeroed_where_first_written = true;

      }

};

//// (the node made, and added into lp when Jacobian, outside the loops of the forward: GCC -O3 otherwise hoists the
////  stack's thread_local address over those loops, which ld cannot relax in an executable, as
////  make_the_node_of_a_unit_vector_constrain in functions/unit_vector_constrain.hpp)
template <bool Jacobian>
__attribute__((noinline)) void make_the_node_of_a_cov_matrix_constrain_lkj(const double jacobian,
                                                                            const operand_run_by_chunks& y_o,
                                                                            const double* Lc,
                                                                            const double* L,
                                                                            double* L_adjoints,
                                                                            const double* x_adjoints,
                                                                            const double* acc_before,
                                                                            double* adjoint_of_each_row,
                                                                            const double* sds,
                                                                            double* sds_adjoints,
                                                                            const long K,
                                                                            const long free_values,
                                                                            const long rows_of_a_chunk,
                                                                            const long elements_of_a_chunk,
                                                                            stan::math::var* lp,
                                                                            const double* z) {

      stan::math::var term(new node_of_a_cov_matrix_constrain_lkj_run_by_chunks<Jacobian>(
          jacobian, y_o, Lc, L, L_adjoints, x_adjoints, acc_before, adjoint_of_each_row, sds, sds_adjoints, K,
          free_values, rows_of_a_chunk, elements_of_a_chunk, z));
      if constexpr (Jacobian) {
            *lp += term;
      }

}

template <typename T>
bool cov_matrix_lkj_runs_by_chunks(const T& y,
                                   const long K) {

      const long elements_of_x = K * K;
      return K >= 2 && static_cast<long>(y.size()) == (K * (K - 1)) / 2 + K && runs_by_chunks(elements_of_x)
             && ::nico::auto_chunking::rows_are_cut(elements_of_x) && rows_are_read_by_chunks(y);

}

template <bool Jacobian, typename T, typename X>
void cov_matrix_constrain_lkj_by_chunks(const T& y,
                                        const long K,
                                        stan::math::var* lp,
                                        X& x) {

      namespace ac = ::nico::auto_chunking;
      const long free_values = static_cast<long>(y.size());
      const long n_CPCs = (K * (K - 1)) / 2;
      const long elements_of_x = K * K;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(free_values, bytes_of_a_row_of<T>() + 8);
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements_of_x, 40);
      operand_run_by_chunks y_o = operand_of(y, free_values, 1);
      double* const Lc = ac::numbers_of_the_evaluation(elements_of_x);
      double* const L = ac::numbers_of_the_evaluation(elements_of_x);
      double* const L_adjoints = ac::numbers_of_the_evaluation(elements_of_x);
      double* const x_values = ac::numbers_of_the_evaluation(elements_of_x);
      double* const x_adjoints = ac::numbers_of_the_evaluation(elements_of_x);
      double* const acc_before = ac::numbers_of_the_evaluation(n_CPCs);
      double* const acc_of_each_row = ac::numbers_of_the_evaluation(K);
      double* const adjoint_of_each_row = ac::numbers_of_the_evaluation(K);
      double* const sds = ac::numbers_of_the_evaluation(K);
      double* const sds_adjoints = ac::numbers_of_the_evaluation(K);
      //// (cut EX2: every CPC's z = tanh(y_p) kept for the reverse, as stock's tanh vari keeps its value)
      double* const z_of_the_forward = ac::numbers_of_the_evaluation(n_CPCs);
      //// (Stan's forward, chunk by chunk over the free values: the CPCs column c by column, rows r = c + 1 to K - 1 in
      ////  each, then the sds; read_corr_L's Jacobian terms and the sum of log(sds), each summed into one number)
      double jacobian_of_read_corr_L = 0.0;
      double sum_of_log_sds = 0.0;
      long r = 1;
      long c = 0;
      for (long s = 0L; s < free_values; s += rows_of_a_chunk) {
            const long e = std::min(free_values, s + rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, e - s);
            const long cpc_end = std::min(e, n_CPCs);
            const long n_cpc = (cpc_end > s) ? (cpc_end - s) : 0L;
            if (n_cpc > 0L) {
                  if constexpr (stan::is_stan_scalar<std::decay_t<T>>::value == false) {
                        const auto y_cpc_arr = values_of_the_chunk(y_o, y, s, n_cpc);
                        Eigen::Map<Eigen::Array<double, -1, 1>> z_arr(z_of_the_forward + s, n_cpc);
                        z_arr = y_cpc_arr.tanh();
                        if constexpr (Jacobian) {
                              Eigen::Map<Eigen::Array<double, -1, 1>>(acc_before + s, n_cpc) = (-z_arr.square()).log1p();
                        }
                        for (long p = s; p < cpc_end; p += 1L) {
                              const double z = z_of_the_forward[p];
                              if constexpr (Jacobian) {
                                    const double log1m_z2 = acc_before[p];
                                    if (c <= K - 3L) {
                                          jacobian_of_read_corr_L += static_cast<double>(K - c - 2L) * log1m_z2;
                                    }
                              }
                              read_corr_L_forward_of_a_CPC(z, r, c, p, K, Lc, acc_of_each_row, acc_before);
                              if (r < K - 1L) {
                                    r += 1L;
                              } else {
                                    c += 1L;
                                    r = c + 1L;
                              }
                        }
                  } else {
                        for (long p = s; p < cpc_end; p += 1L) {
                              const double z = std::tanh(y_o.value(p));
                              z_of_the_forward[p] = z;
                              if constexpr (Jacobian) {
                                    if (c <= K - 3L) {
                                          jacobian_of_read_corr_L += static_cast<double>(K - c - 2L) * stan::math::log1m(z * z);
                                    }
                              }
                              read_corr_L_forward_of_a_CPC(z, r, c, p, K, Lc, acc_of_each_row, acc_before);
                              if (r < K - 1L) {
                                    r += 1L;
                              } else {
                                    c += 1L;
                                    r = c + 1L;
                              }
                        }
                  }
            }
            const long sd_start = std::max(s, n_CPCs);
            const long n_sd = (e > sd_start) ? (e - sd_start) : 0L;
            if (n_sd > 0L) {
                  if constexpr (stan::is_stan_scalar<std::decay_t<T>>::value == false) {
                        const long k0 = sd_start - n_CPCs;
                        const auto y_sd_arr = values_of_the_chunk(y_o, y, sd_start, n_sd);
                        Eigen::Map<Eigen::Array<double, -1, 1>>(sds + k0, n_sd) = y_sd_arr.exp();
                        Eigen::Map<Eigen::Array<double, -1, 1>>(sds_adjoints + k0, n_sd).setZero();
                        if constexpr (Jacobian) {
                              sum_of_log_sds += y_sd_arr.sum();
                        }
                  } else {
                        for (long p = sd_start; p < e; p += 1L) {
                              const long k = p - n_CPCs;
                              sds[k] = std::exp(y_o.value(p));
                              sds_adjoints[k] = 0.0;
                              if constexpr (Jacobian) {
                                    sum_of_log_sds += std::log(sds[k]);
                              }
                        }
                  }
            }
      }
      Lc[0] = 1.0;
      Lc[(K - 1) * K + (K - 1)] = std::sqrt(acc_of_each_row[K - 1]);
      //// (L = diag(sds) Lc, chunk by chunk over the K K elements; its elements above the diagonal are never read)
      //// (cut DIV5: a = q % K and q / K stepped with q instead of two integer divisions an element; stepped before the
      ////  continue)
      long a_next = 0;
      long c_next = 0;
      for (long s = 0; s < elements_of_x; s += elements_of_a_chunk) {
            const long e = std::min(elements_of_x, s + elements_of_a_chunk);
            for (long q = s; q < e; q++) {
                  const long a = a_next;
                  const long c = c_next;
                  if (++a_next == K) {
                        a_next = 0;
                        c_next++;
                  }
                  if (a < c) continue;
                  L[q] = sds[a] * Lc[q];
            }
      }
      //// (x = multiply_lower_tri_self_transpose(L), chunk by chunk over x's K K elements)
      lower_triangle_times_its_transpose_by_chunks(L, x_values, x_adjoints, K, elements_of_a_chunk);
      const double jacobian = Jacobian ? (sum_of_log_sds + stan::math::LOG_TWO) * static_cast<double>(K)
                                             + 0.5 * jacobian_of_read_corr_L
                                       : 0.0;
      make_the_node_of_a_cov_matrix_constrain_lkj<Jacobian>(jacobian, y_o, Lc, L, L_adjoints, x_adjoints, acc_before,
                                                            adjoint_of_each_row, sds, sds_adjoints, K, free_values,
                                                            rows_of_a_chunk, elements_of_a_chunk, lp, z_of_the_forward);
      //// (x holds no element of its own: handles onto the engine's operations over x_values and x_adjoints)
      hold_a_matrix_over_two_stores_of_the_evaluation(x, x_values, x_adjoints, K, K);

}

template <bool Jacobian, typename T>
auto cov_matrix_constrain_lkj_returned_by_chunks(const T& y,
                                                 const long K,
                                                 stan::math::var* lp) {

      ::nico::auto_chunking::var_matrix x;
      cov_matrix_constrain_lkj_by_chunks<Jacobian>(y, K, lp, x);
      return x;

}

}  // namespace chunked_functions
}  // namespace nico
