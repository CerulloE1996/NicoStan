#pragma once
//// stochastic_row_constrain of N x (K - 1) free values y into an N x K matrix x whose rows are simplexes, chunk by
//// chunk (the one design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of
//// stan/math/rev/constraint/stochastic_row_constrain.hpp (its stock body, the centred stick-breaking of each row, a
//// column at a time, j = 0 to K - 2), run chunk by chunk over all N x (K - 1) elements in y's column-major order,
//// which is Stan's order. Row i's stick is x's last column, x(i, K - 1), carried from column to column in place.
//// x's values and x's adjoints, z, and the reverse's two sticks sit in the store of the evaluation made once
//// (numbers_of_the_evaluation); x is the caller's matrix, filled in by reference with handles onto x's two stores
//// (hold_a_matrix_over_two_stores_of_the_evaluation, functions/stochastic_column_constrain.hpp), so a function run by
//// chunks reads x's values and adds into x's adjoints with no var for each element. One node, made before x is filled
//// in (so its reverse runs after every reader of x): its value the Jacobian term (Stan's lp increments, summed); its
//// reverse is Stan's reverse loop, chunk by chunk from the last element, adding into y.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stochastic_column_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stochastic_row_constrain_declared.hpp>
#include <stan/math/prim/fun/inv_logit.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <bool Jacobian>
class node_of_a_stochastic_row_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks y_;
      const double* x_values_;
      const double* x_adjoints_;
      const double* z_;
      double* stick_len_val_;
      double* stick_len_adj_;
      const long N_;
      const long M_;
      const long rows_of_a_chunk_;

      node_of_a_stochastic_row_run_by_chunks(const double value,
                                             const operand_run_by_chunks& y,
                                             const double* x_values,
                                             const double* x_adjoints,
                                             const double* z,
                                             double* stick_len_val,
                                             double* stick_len_adj,
                                             const long N,
                                             const long M,
                                             const long rows_of_a_chunk)
          : stan::math::vari(value),
            y_(y),
            x_values_(x_values),
            x_adjoints_(x_adjoints),
            z_(z),
            stick_len_val_(stick_len_val),
            stick_len_adj_(stick_len_adj),
            N_(N),
            M_(M),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      //// (Stan's reverse loop, k = M - 1 down to 0, each column's N elements, run chunk by chunk from the last element;
      ////  row i's sticks start from x(i, M), its value and its adjoint, in the last column's pass; lp.adj() is this
      ////  node's adjoint, the lp it was added into)
      void chain() final {

            const double lp_adj = this->adj_;
            const long total = N_ * M_;
            const double* const last_values = x_values_ + M_ * N_;
            const double* const last_adjoints = x_adjoints_ + M_ * N_;
            //// (cut BC5, UV1's form: a stride-1 block read of vars takes its adds' place once, and in place of the zeroing
            ////  of the whole read at its first add, each chunk asks the engine whether its rows are first written, so the
            ////  one write of each free value f assigns then, else adds; every other kind keeps add_to_the_adjoint)
            double* y_adds = nullptr;
            bool the_chunks_decide = false;
            if (y_.is_a_column && y_.has_vars && y_.of_operand == nullptr && y_.replayed_operation < 0 && y_.reads_the_block
                && y_.stride == 1) {
                  y_adds = y_.block_gradient;
                  the_chunks_decide = y_.gradient_zeroed_where_first_written == false;
            }
            auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            const long last_start = ((total - 1) / rows_of_a_chunk_) * rows_of_a_chunk_;
            for (long s = last_start; s >= 0L; s -= rows_of_a_chunk_) {
                  const long e = std::min(total, s + rows_of_a_chunk_);
                  const bool assigned = the_chunks_decide
                                        && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, y_adds + s, e - s);
                  long k = (e - 1L) / N_;
                  long i = (e - 1L) - k * N_;
                  if (y_adds != nullptr) {
                        if (assigned) {
                              for (long f = e - 1L; f >= s; f -= 1L) {
                                    if (k == M_ - 1L) {
                                          stick_len_val_[i] = last_values[i];
                                          stick_len_adj_[i] = last_adjoints[i];
                                    }
                                    const double x_adj_k = x_adjoints_[f] - stick_len_adj_[i];
                                    stick_len_val_[i] += x_values_[f];
                                    const double z_f = z_[f];
                                    double y_adj_k = 0.0;
                                    if constexpr (Jacobian) {
                                          stick_len_adj_[i] += lp_adj / stick_len_val_[i] + x_adj_k * z_f;
                                          y_adj_k = lp_adj * (1.0 - 2.0 * z_f);
                                    } else {
                                          stick_len_adj_[i] += x_adj_k * z_f;
                                    }
                                    y_adj_k += x_adj_k * stick_len_val_[i] * z_f * (1.0 - z_f);
                                    y_adds[f] = y_adj_k;
                                    if (i == 0L) {
                                          i = N_ - 1L;
                                          k -= 1L;
                                    } else {
                                          i -= 1L;
                                    }
                              }
                        } else {
                              for (long f = e - 1L; f >= s; f -= 1L) {
                                    if (k == M_ - 1L) {
                                          stick_len_val_[i] = last_values[i];
                                          stick_len_adj_[i] = last_adjoints[i];
                                    }
                                    const double x_adj_k = x_adjoints_[f] - stick_len_adj_[i];
                                    stick_len_val_[i] += x_values_[f];
                                    const double z_f = z_[f];
                                    double y_adj_k = 0.0;
                                    if constexpr (Jacobian) {
                                          stick_len_adj_[i] += lp_adj / stick_len_val_[i] + x_adj_k * z_f;
                                          y_adj_k = lp_adj * (1.0 - 2.0 * z_f);
                                    } else {
                                          stick_len_adj_[i] += x_adj_k * z_f;
                                    }
                                    y_adj_k += x_adj_k * stick_len_val_[i] * z_f * (1.0 - z_f);
                                    y_adds[f] += y_adj_k;
                                    if (i == 0L) {
                                          i = N_ - 1L;
                                          k -= 1L;
                                    } else {
                                          i -= 1L;
                                    }
                              }
                        }
                  } else {
                        for (long f = e - 1L; f >= s; f -= 1L) {
                              if (k == M_ - 1L) {
                                    stick_len_val_[i] = last_values[i];
                                    stick_len_adj_[i] = last_adjoints[i];
                              }
                              const double x_adj_k = x_adjoints_[f] - stick_len_adj_[i];
                              stick_len_val_[i] += x_values_[f];
                              const double z_f = z_[f];
                              double y_adj_k = 0.0;
                              if constexpr (Jacobian) {
                                    stick_len_adj_[i] += lp_adj / stick_len_val_[i] + x_adj_k * z_f;
                                    y_adj_k = lp_adj * (1.0 - 2.0 * z_f);
                              } else {
                                    stick_len_adj_[i] += x_adj_k * z_f;
                              }
                              y_adj_k += x_adj_k * stick_len_val_[i] * z_f * (1.0 - z_f);
                              y_.add_to_the_adjoint(f, y_adj_k);
                              if (i == 0L) {
                                    i = N_ - 1L;
                                    k -= 1L;
                              } else {
                                    i -= 1L;
                              }
                        }
                  }
            }
            //// (cut BC5: every chunk's rows now zeroed where first written or assigned, so the flag is set once here)
            if (the_chunks_decide) y_.gradient_zeroed_where_first_written = true;

      }

};

template <typename T>
bool stochastic_row_runs_by_chunks(const T& y,
                                   const long rows_of_y,
                                   const long cols_of_y) {

      const long elements_of_x = rows_of_y * (cols_of_y + 1);
      return rows_of_y >= 1 && cols_of_y >= 1 && static_cast<long>(y.size()) == rows_of_y * cols_of_y
             && runs_by_chunks(elements_of_x) && ::nico::auto_chunking::rows_are_cut(elements_of_x)
             && free_values_are_read_by_chunks(y);

}

template <bool Jacobian, typename T, typename X>
void stochastic_row_constrain_by_chunks(const T& y,
                                        const long rows_of_y,
                                        const long cols_of_y,
                                        stan::math::var* lp,
                                        X& x) {

      namespace ac = ::nico::auto_chunking;
      using stan::math::inv_logit;
      using stan::math::log1p_exp;
      const long N = rows_of_y;
      const long M = cols_of_y;
      const long total = N * M;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(total, bytes_of_a_row_of<T>() + 32);
      operand_run_by_chunks y_o = operand_of(y, total, 1);
      double* const x_values = ac::numbers_of_the_evaluation(N * (M + 1));
      double* const x_adjoints = ac::numbers_of_the_evaluation(N * (M + 1));
      double* const z = ac::numbers_of_the_evaluation(total);
      double* const stick_len_val = ac::numbers_of_the_evaluation(N);
      double* const stick_len_adj = ac::numbers_of_the_evaluation(N);
      double* const stick_len = x_values + M * N;
      //// (Stan's forward loop, j = 0 to M - 1, each column's N elements, chunk by chunk over y's column-major order;
      ////  row i's stick, x(i, M), is 1 before column 0; the Jacobian's lp increments summed into one number)
      double jacobian = 0.0;
      for (long s = 0L; s < total; s += rows_of_a_chunk) {
            const long e = std::min(total, s + rows_of_a_chunk);
            const long len = e - s;
            fill_the_rows_of(y_o, y, s, len);
            long j = s / N;
            long i = s - j * N;
            if constexpr (stan::is_stan_scalar<std::decay_t<T>>::value == false) {
                  const auto y_arr = values_of_the_chunk(y_o, y, s, len);
                  Eigen::Map<Eigen::Array<double, -1, 1>> z_arr(z + s, len);
                  Eigen::Map<Eigen::Array<double, -1, 1>> a_arr(x_adjoints + s, len);
                  long j_fill = j;
                  long i_fill = i;
                  for (long f = s; f < e; f += 1L) {
                        x_adjoints[f] = static_cast<double>(M - j_fill);
                        if (i_fill == N - 1L) {
                              i_fill = 0L;
                              j_fill += 1L;
                        } else {
                              i_fill += 1L;
                        }
                  }
                  a_arr = y_arr - a_arr.log();
                  z_arr = (-a_arr.abs()).exp();
                  if constexpr (Jacobian) {
                        jacobian -= (a_arr.abs() + 2.0 * z_arr.log1p()).sum();
                  }
                  z_arr = ((a_arr >= 0.0).select(1.0, z_arr)) / (1.0 + z_arr);
                  for (long f = s; f < e; f += 1L) {
                        if (j == 0L) {
                              stick_len[i] = 1.0;
                        }
                        if constexpr (Jacobian) {
                              x_adjoints[f] = stick_len[i];
                        }
                        x_values[f] = stick_len[i] * z[f];
                        stick_len[i] -= x_values[f];
                        if (i == N - 1L) {
                              i = 0L;
                              j += 1L;
                        } else {
                              i += 1L;
                        }
                  }
                  if constexpr (Jacobian) {
                        jacobian += a_arr.log().sum();
                  }
            } else {
                  for (long f = s; f < e; f += 1L) {
                        if (j == 0L) {
                              stick_len[i] = 1.0;
                        }
                        const double log_N_minus_k = std::log(static_cast<double>(M - j));
                        const double adj_y_k = y_o.value(f) - log_N_minus_k;
                        z[f] = inv_logit(adj_y_k);
                        x_values[f] = stick_len[i] * z[f];
                        if constexpr (Jacobian) {
                              jacobian += std::log(stick_len[i]);
                              jacobian -= log1p_exp(-adj_y_k);
                              jacobian -= log1p_exp(adj_y_k);
                        }
                        stick_len[i] -= x_values[f];
                        if (i == N - 1L) {
                              i = 0L;
                              j += 1L;
                        } else {
                              i += 1L;
                        }
                  }
            }
      }
      const long elements_of_x = N * (M + 1L);
      for (long s = 0L; s < elements_of_x; s += rows_of_a_chunk) {
            const long len = std::min(elements_of_x - s, rows_of_a_chunk);
            Eigen::Map<Eigen::Array<double, -1, 1>>(x_adjoints + s, len).setZero();
      }
      stan::math::var term(new node_of_a_stochastic_row_run_by_chunks<Jacobian>(
          jacobian, y_o, x_values, x_adjoints, z, stick_len_val, stick_len_adj, N, M, rows_of_a_chunk));
      if constexpr (Jacobian) {
            *lp += term;
      }
      //// (x holds no element of its own: handles onto the engine's operations over x_values and x_adjoints)
      hold_a_matrix_over_two_stores_of_the_evaluation(x, x_values, x_adjoints, N, M + 1);

}

}  // namespace chunked_functions
}  // namespace nico
