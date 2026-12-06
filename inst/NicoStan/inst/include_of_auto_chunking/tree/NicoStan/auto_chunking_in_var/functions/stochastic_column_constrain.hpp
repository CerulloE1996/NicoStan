#pragma once
//// stochastic_column_constrain of (K - 1) x M free values y into a K x M matrix x whose columns are simplexes, chunk
//// by chunk (the one design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of
//// stan/math/rev/constraint/stochastic_column_constrain.hpp (its stock body, the centred stick-breaking of each
//// column), run chunk by chunk over all (K - 1) x M elements in y's column-major order, the stick of a column carried
//// from chunk to chunk. x's values and x's adjoints, and z, sit in the store of the evaluation made once
//// (numbers_of_the_evaluation); x is the caller's matrix, filled in by reference with handles onto those two stores
//// (hold_an_arena_column_with_adjoints, one for each column or for each row), so a function run by chunks reads x's
//// values and adds into x's adjoints with no var for each element. One node, made before x is filled in (so its
//// reverse runs after every reader of x): its value the Jacobian term (Stan's lp increments, summed); its reverse is
//// Stan's reverse loop, chunk by chunk from the last element, adding into y (the nuisance block's gradient for a read
//// of the block).
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stochastic_column_constrain_declared.hpp>
#include <stan/math/prim/fun/inv_logit.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (the caller's R x C matrix of vars x, filled in with handles onto the two stores of the evaluation, x's element
////  (r, c) at r + c R: one handle for each column when its R rows are cut (and its C columns are not, or R >= C, the
////  engine's own choice, operations_piece_11.hpp 3750-3770), one for each row (stride R) when its C columns are cut,
////  else one for each column, each in one piece)
template <typename X>
inline void hold_a_matrix_over_two_stores_of_the_evaluation(X& x,
                                                            const double* values,
                                                            double* adjoints,
                                                            const long R,
                                                            const long C) {

      namespace ac = ::nico::auto_chunking;
      static_assert(std::is_same<std::decay_t<X>, ac::var_matrix>::value, "a plain matrix of stan::math::var");
      auto& st = reinterpret_cast<ac::var_matrix_storage&>(x);
      const bool in_columns = (ac::rows_are_cut(R) && (!ac::rows_are_cut(C) || R >= C)) || !ac::rows_are_cut(C);
      if (in_columns) {
            st.nico_wait(R, C);
            for (long c = 0; c < C; c++) {
                  st.nico_hold_the_column(
                      c, ac::hold_an_arena_column_with_adjoints(values + c * R, adjoints + c * R, R, 1));
            }
      } else {
            st.nico_wait_in_rows(R, C);
            for (long r = 0; r < R; r++) {
                  st.nico_hold_the_row(r, ac::hold_an_arena_column_with_adjoints(values + r, adjoints + r, C, R));
            }
      }

}
//// (y is read by chunks: a column of vars as rows_are_read_by_chunks says; a plain matrix of vars that holds its own
////  vars (not held in columns or rows by the engine), read in place)
template <typename T>
inline bool free_values_are_read_by_chunks(const T& y) {

      namespace ac = ::nico::auto_chunking;
      using D = std::decay_t<T>;
      if constexpr (std::is_same<D, ac::var_vector>::value) {
            return rows_are_read_by_chunks(y);
      } else if constexpr (std::is_same<D, ac::var_matrix>::value) {
            const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(y);
            return !st.nico_in_columns() && !st.nico_in_rows() && !ac::is_gp_tagged_storage(st);
      } else {
            return false;
      }

}

template <bool Jacobian>
class node_of_a_stochastic_column_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks y_;
      const double* x_values_;
      const double* x_adjoints_;
      const double* z_;
      const long N_;
      const long M_;
      const long rows_of_a_chunk_;

      node_of_a_stochastic_column_run_by_chunks(const double value,
                                                const operand_run_by_chunks& y,
                                                const double* x_values,
                                                const double* x_adjoints,
                                                const double* z,
                                                const long N,
                                                const long M,
                                                const long rows_of_a_chunk)
          : stan::math::vari(value),
            y_(y),
            x_values_(x_values),
            x_adjoints_(x_adjoints),
            z_(z),
            N_(N),
            M_(M),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      //// (Stan's reverse loop, k = N - 1 down to 0 in each column, run chunk by chunk from the last element of the last
      ////  column; each column's stick starts at its last row x(N, j); lp.adj() is this node's adjoint, the lp it was
      ////  added into)
      void chain() final {

            const double lp_adj = this->adj_;
            const long K = N_ + 1;
            const long total = N_ * M_;
            double stick_len_val = 0.0;
            double stick_len_adj = 0.0;
            //// (cut BC4, UV1's form: a stride-1 block read of vars takes its adds' place once, and in place of the zeroing
            ////  of the whole read at its first add, each chunk asks the engine whether its rows are first written, so the
            ////  one write of each free value i assigns then, else adds; every other kind keeps add_to_the_adjoint)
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
                  long j = (e - 1L) / N_;
                  long k = (e - 1L) - j * N_;
                  if (y_adds != nullptr) {
                        if (assigned) {
                              for (long i = e - 1L; i >= s; i -= 1L) {
                                    if (k == N_ - 1L) {
                                          stick_len_val = x_values_[j * K + N_];
                                          stick_len_adj = x_adjoints_[j * K + N_];
                                    }
                                    const long x_index = j * K + k;
                                    const double x_adj_k = x_adjoints_[x_index] - stick_len_adj;
                                    stick_len_val += x_values_[x_index];
                                    const double z_i = z_[i];
                                    double y_adj_k = 0.0;
                                    if constexpr (Jacobian) {
                                          stick_len_adj += lp_adj / stick_len_val + x_adj_k * z_i;
                                          y_adj_k = lp_adj * (1.0 - 2.0 * z_i);
                                    } else {
                                          stick_len_adj += x_adj_k * z_i;
                                    }
                                    const double z_adj = x_adj_k * stick_len_val;
                                    y_adj_k += z_adj * z_i * (1.0 - z_i);
                                    y_adds[i] = y_adj_k;
                                    if (k == 0L) {
                                          k = N_ - 1L;
                                          j -= 1L;
                                    } else {
                                          k -= 1L;
                                    }
                              }
                        } else {
                              for (long i = e - 1L; i >= s; i -= 1L) {
                                    if (k == N_ - 1L) {
                                          stick_len_val = x_values_[j * K + N_];
                                          stick_len_adj = x_adjoints_[j * K + N_];
                                    }
                                    const long x_index = j * K + k;
                                    const double x_adj_k = x_adjoints_[x_index] - stick_len_adj;
                                    stick_len_val += x_values_[x_index];
                                    const double z_i = z_[i];
                                    double y_adj_k = 0.0;
                                    if constexpr (Jacobian) {
                                          stick_len_adj += lp_adj / stick_len_val + x_adj_k * z_i;
                                          y_adj_k = lp_adj * (1.0 - 2.0 * z_i);
                                    } else {
                                          stick_len_adj += x_adj_k * z_i;
                                    }
                                    const double z_adj = x_adj_k * stick_len_val;
                                    y_adj_k += z_adj * z_i * (1.0 - z_i);
                                    y_adds[i] += y_adj_k;
                                    if (k == 0L) {
                                          k = N_ - 1L;
                                          j -= 1L;
                                    } else {
                                          k -= 1L;
                                    }
                              }
                        }
                  } else {
                        for (long i = e - 1L; i >= s; i -= 1L) {
                              if (k == N_ - 1L) {
                                    stick_len_val = x_values_[j * K + N_];
                                    stick_len_adj = x_adjoints_[j * K + N_];
                              }
                              const long x_index = j * K + k;
                              const double x_adj_k = x_adjoints_[x_index] - stick_len_adj;
                              stick_len_val += x_values_[x_index];
                              const double z_i = z_[i];
                              double y_adj_k = 0.0;
                              if constexpr (Jacobian) {
                                    stick_len_adj += lp_adj / stick_len_val + x_adj_k * z_i;
                                    y_adj_k = lp_adj * (1.0 - 2.0 * z_i);
                              } else {
                                    stick_len_adj += x_adj_k * z_i;
                              }
                              const double z_adj = x_adj_k * stick_len_val;
                              y_adj_k += z_adj * z_i * (1.0 - z_i);
                              y_.add_to_the_adjoint(i, y_adj_k);
                              if (k == 0L) {
                                    k = N_ - 1L;
                                    j -= 1L;
                              } else {
                                    k -= 1L;
                              }
                        }
                  }
            }
            //// (cut BC4: every chunk's rows now zeroed where first written or assigned, so the flag is set once here)
            if (the_chunks_decide) y_.gradient_zeroed_where_first_written = true;

      }

};

template <typename T>
bool stochastic_column_runs_by_chunks(const T& y,
                                      const long rows_of_y,
                                      const long cols_of_y) {

      const long elements_of_x = (rows_of_y + 1) * cols_of_y;
      return rows_of_y >= 1 && cols_of_y >= 1 && static_cast<long>(y.size()) == rows_of_y * cols_of_y
             && runs_by_chunks(elements_of_x) && ::nico::auto_chunking::rows_are_cut(elements_of_x)
             && free_values_are_read_by_chunks(y);

}

template <bool Jacobian, typename T, typename X>
void stochastic_column_constrain_by_chunks(const T& y,
                                           const long rows_of_y,
                                           const long cols_of_y,
                                           stan::math::var* lp,
                                           X& x) {

      namespace ac = ::nico::auto_chunking;
      using stan::math::inv_logit;
      using stan::math::log1p_exp;
      const long N = rows_of_y;
      const long M = cols_of_y;
      const long K = N + 1;
      const long total = N * M;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(total, bytes_of_a_row_of<T>() + 32);
      operand_run_by_chunks y_o = operand_of(y, total, 1);
      double* const x_values = ac::numbers_of_the_evaluation(K * M);
      double* const x_adjoints = ac::numbers_of_the_evaluation(K * M);
      double* const z = ac::numbers_of_the_evaluation(total);
      //// (Stan's forward loop, k = 0 to N - 1 in each column, chunk by chunk over y's column-major order; a column's
      ////  stick starts at 1 at its row 0 and is carried from chunk to chunk; the Jacobian's lp increments summed into
      ////  one number)
      double stick_len = 1.0;
      double jacobian = 0.0;
      for (long s = 0L; s < total; s += rows_of_a_chunk) {
            const long e = std::min(total, s + rows_of_a_chunk);
            const long len = e - s;
            fill_the_rows_of(y_o, y, s, len);
            long j = s / N;
            long k = s - j * N;
            if constexpr (stan::is_stan_scalar<std::decay_t<T>>::value == false) {
                  const auto y_arr = values_of_the_chunk(y_o, y, s, len);
                  Eigen::Map<Eigen::Array<double, -1, 1>> z_arr(z + s, len);
                  Eigen::Map<Eigen::Array<double, -1, 1>> a_arr(x_adjoints + s, len);
                  long k_fill = k;
                  for (long i = s; i < e; i += 1L) {
                        x_adjoints[i] = static_cast<double>(N - k_fill);
                        if (k_fill == N - 1L) {
                              k_fill = 0L;
                        } else {
                              k_fill += 1L;
                        }
                  }
                  a_arr = y_arr - a_arr.log();
                  z_arr = (-a_arr.abs()).exp();
                  if constexpr (Jacobian) {
                        jacobian -= (a_arr.abs() + 2.0 * z_arr.log1p()).sum();
                  }
                  z_arr = ((a_arr >= 0.0).select(1.0, z_arr)) / (1.0 + z_arr);
                  for (long i = s; i < e; i += 1L) {
                        if (k == 0L) stick_len = 1.0;
                        if constexpr (Jacobian) {
                              x_adjoints[i] = stick_len;
                        }
                        const long x_index = j * K + k;
                        x_values[x_index] = stick_len * z[i];
                        stick_len -= x_values[x_index];
                        if (k == N - 1L) {
                              x_values[j * K + N] = stick_len;
                              k = 0L;
                              j += 1L;
                        } else {
                              k += 1L;
                        }
                  }
                  if constexpr (Jacobian) {
                        jacobian += a_arr.log().sum();
                  }
            } else {
                  for (long i = s; i < e; i += 1L) {
                        if (k == 0L) stick_len = 1.0;
                        const double log_N_minus_k = std::log(static_cast<double>(N - k));
                        const double adj_y_k = y_o.value(i) - log_N_minus_k;
                        const long x_index = j * K + k;
                        z[i] = inv_logit(adj_y_k);
                        x_values[x_index] = stick_len * z[i];
                        if constexpr (Jacobian) {
                              jacobian += std::log(stick_len);
                              jacobian -= log1p_exp(-adj_y_k);
                              jacobian -= log1p_exp(adj_y_k);
                        }
                        stick_len -= x_values[x_index];
                        if (k == N - 1L) {
                              x_values[j * K + N] = stick_len;
                              k = 0L;
                              j += 1L;
                        } else {
                              k += 1L;
                        }
                  }
            }
      }
      const long elements_of_x = K * M;
      for (long s = 0L; s < elements_of_x; s += rows_of_a_chunk) {
            const long len = std::min(elements_of_x - s, rows_of_a_chunk);
            Eigen::Map<Eigen::Array<double, -1, 1>>(x_adjoints + s, len).setZero();
      }
      stan::math::var term(new node_of_a_stochastic_column_run_by_chunks<Jacobian>(
          jacobian, y_o, x_values, x_adjoints, z, N, M, rows_of_a_chunk));
      if constexpr (Jacobian) {
            *lp += term;
      }
      //// (x holds no element of its own: handles onto the engine's operations over x_values and x_adjoints)
      hold_a_matrix_over_two_stores_of_the_evaluation(x, x_values, x_adjoints, K, M);

}

}  // namespace chunked_functions
}  // namespace nico
