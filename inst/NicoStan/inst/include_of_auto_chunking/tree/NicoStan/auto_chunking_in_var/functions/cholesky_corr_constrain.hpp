#pragma once
//// cholesky_corr_constrain of (K (K - 1)) / 2 free values y into the K x K Cholesky factor x of a correlation matrix,
//// chunk by chunk (the one design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of
//// stan/math/prim/constraint/cholesky_corr_constrain.hpp (its body for a column of vars), in its order: z =
//// corr_constrain(y, lp), tanh with lp += sum(log1m(square(z))); x(0, 0) = 1; each row i = 1 to K - 1 takes
//// x(i, 0) = z, sum_sqs = square(x(i, 0)), then for j = 1 to i - 1 lp += 0.5 log1m(sum_sqs),
//// x(i, j) = z sqrt(1 - sum_sqs), sum_sqs += square(x(i, j)), and last x(i, i) = sqrt(1 - sum_sqs). Run chunk by chunk
//// over the free values in Stan's order (row by row), the row, the column and sum_sqs carried from chunk to chunk.
//// Its reverse is the reverse of those same operations as Stan's autodiff runs them on a column of vars (sqrt:
//// a.adj += adj / (2 val); square: a.adj += adj 2 a; log1m: a.adj += adj / (a - 1); tanh: a.adj += adj / cosh^2),
//// the last free value first, each row's sum_sqs adjoint carried back from chunk to chunk; the sum_sqs of each free
//// value is kept from the forward (one number a free value), as Stan's autodiff keeps it in its node. x's values and
//// adjoints, and those sums, sit in the store of the evaluation made once (numbers_of_the_evaluation); x is the
//// caller's matrix, filled in by reference with handles onto x's two stores
//// (hold_a_matrix_over_two_stores_of_the_evaluation, functions/stochastic_column_constrain.hpp, agent 14's, used as it
//// is). One node, made before x is filled in (so its reverse runs after every reader of x): its value the Jacobian
//// terms, summed.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stochastic_column_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/cholesky_corr_constrain_declared.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <bool Jacobian>
class node_of_a_cholesky_corr_constrain_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks y_;
      const double* x_values_;
      const double* x_adjoints_;
      const double* sum_sqs_before_;
      const long K_;
      const long free_values_;
      const long rows_of_a_chunk_;

      node_of_a_cholesky_corr_constrain_run_by_chunks(const double value,
                                                      const operand_run_by_chunks& y,
                                                      const double* x_values,
                                                      const double* x_adjoints,
                                                      const double* sum_sqs_before,
                                                      const long K,
                                                      const long free_values,
                                                      const long rows_of_a_chunk,
                                                      const double* z)
          : stan::math::vari(value),
            y_(y),
            x_values_(x_values),
            x_adjoints_(x_adjoints),
            sum_sqs_before_(sum_sqs_before),
            K_(K),
            free_values_(free_values),
            rows_of_a_chunk_(rows_of_a_chunk),
            z_(z) {}
      //// (cut EX3, #3's FASTER WAY: tanh(y_p) of the forward, kept in the store of the evaluation, as stock's z, a var
      ////  from corr_constrain, keeps its value; the sqrt of the reverse stays, as stock's reverse retakes it)
      const double* z_;

      //// (the reverse, the last free value first, chunk by chunk from the last chunk; sum_sqs_adj is the adjoint of the
      ////  row's sum_sqs after the free value; this node's adjoint is lp's)
      void chain() final {

            const double lp_adj = this->adj_;
            long i = K_ - 1;
            long j = K_ - 2;
            double sum_sqs_adj = 0.0;
            //// (cut BC7, UV1's form: a stride-1 block read of vars takes its adds' place once, and in place of the zeroing
            ////  of the whole read at its first add, each chunk asks the engine whether its rows are first written, so the
            ////  one write of each free value p assigns then, else adds; every other kind keeps add_to_the_adjoint)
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
                  const long len = e - s;
                  const bool assigned = the_chunks_decide
                                        && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, y_adds + s, len);
                  if (y_adds != nullptr && assigned && y_.block_values != nullptr) {
                        for (long p = e - 1L; p >= s; p -= 1L) {
                              const double z = z_[p];
                              if (j == i - 1L) {
                                    const double x_ii = x_values_[i * K_ + i];
                                    sum_sqs_adj = 0.0 - x_adjoints_[i * K_ + i] / (2.0 * x_ii);
                              }
                              double z_adj = 0.0;
                              if (j >= 1L) {
                                    const double sum_sqs = sum_sqs_before_[p];
                                    const double r = std::sqrt(1.0 - sum_sqs);
                                    const long at = j * K_ + i;
                                    const double x_ij = x_values_[at];
                                    double sum_sqs_adj_before = sum_sqs_adj;
                                    const double x_adj = x_adjoints_[at] + sum_sqs_adj * 2.0 * x_ij;
                                    z_adj += x_adj * r;
                                    const double r_adj = x_adj * z;
                                    const double w_adj = r_adj / (2.0 * r);
                                    sum_sqs_adj_before -= w_adj;
                                    if constexpr (Jacobian) {
                                          sum_sqs_adj_before += (lp_adj * 0.5) / (sum_sqs - 1.0);
                                    }
                                    sum_sqs_adj = sum_sqs_adj_before;
                              } else {
                                    z_adj = x_adjoints_[i] + sum_sqs_adj * 2.0 * z;
                              }
                              y_adds[p] = z_adj;
                              if (j > 0L) {
                                    j -= 1L;
                              } else {
                                    i -= 1L;
                                    j = i - 1L;
                              }
                        }
                        Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(y_adds + s, len);
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> v_arr(y_.block_values + s, len);
                        if constexpr (Jacobian) {
                              const Eigen::Map<const Eigen::Array<double, -1, 1>> z_arr(z_ + s, len);
                              g_arr = g_arr / v_arr.cosh().square() - (2.0 * lp_adj) * z_arr;
                        } else {
                              g_arr /= v_arr.cosh().square();
                        }
                  } else {
                        for (long p = e - 1L; p >= s; p -= 1L) {
                              const double v = y_.value(p);
                              const double z = z_[p];
                              if (j == i - 1L) {
                                    const double x_ii = x_values_[i * K_ + i];
                                    sum_sqs_adj = 0.0 - x_adjoints_[i * K_ + i] / (2.0 * x_ii);
                              }
                              double z_adj = 0.0;
                              if (j >= 1L) {
                                    const double sum_sqs = sum_sqs_before_[p];
                                    const double r = std::sqrt(1.0 - sum_sqs);
                                    const long at = j * K_ + i;
                                    const double x_ij = x_values_[at];
                                    double sum_sqs_adj_before = sum_sqs_adj;
                                    const double x_adj = x_adjoints_[at] + sum_sqs_adj * 2.0 * x_ij;
                                    z_adj += x_adj * r;
                                    const double r_adj = x_adj * z;
                                    const double w_adj = r_adj / (2.0 * r);
                                    sum_sqs_adj_before -= w_adj;
                                    if constexpr (Jacobian) {
                                          sum_sqs_adj_before += (lp_adj * 0.5) / (sum_sqs - 1.0);
                                    }
                                    sum_sqs_adj = sum_sqs_adj_before;
                              } else {
                                    z_adj = x_adjoints_[i] + sum_sqs_adj * 2.0 * z;
                              }
                              if constexpr (Jacobian) {
                                    z_adj += (lp_adj / (z * z - 1.0)) * 2.0 * z;
                              }
                              const double a_cosh = std::cosh(v);
                              if (y_adds != nullptr) {
                                    if (assigned) y_adds[p] = z_adj / (a_cosh * a_cosh); else y_adds[p] += z_adj / (a_cosh * a_cosh);
                              } else {
                                    y_.add_to_the_adjoint(p, z_adj / (a_cosh * a_cosh));
                              }
                              if (j > 0L) {
                                    j -= 1L;
                              } else {
                                    i -= 1L;
                                    j = i - 1L;
                              }
                        }
                  }
            }
            //// (cut BC7: every chunk's rows now zeroed where first written or assigned, so the flag is set once here)
            if (the_chunks_decide) y_.gradient_zeroed_where_first_written = true;

      }

};

//// (the node made, and added into lp when Jacobian, outside the loops of the forward: GCC -O3 otherwise hoists the
////  stack's thread_local address over those loops, which ld cannot relax in an executable, as
////  make_the_node_of_a_unit_vector_constrain in functions/unit_vector_constrain.hpp)
template <bool Jacobian>
__attribute__((noinline)) void make_the_node_of_a_cholesky_corr_constrain(const double jacobian,
                                                                           const operand_run_by_chunks& y_o,
                                                                           const double* x_values,
                                                                           const double* x_adjoints,
                                                                           const double* sum_sqs_before,
                                                                           const long K,
                                                                           const long free_values,
                                                                           const long rows_of_a_chunk,
                                                                           stan::math::var* lp,
                                                                           const double* z) {

      stan::math::var term(new node_of_a_cholesky_corr_constrain_run_by_chunks<Jacobian>(
          jacobian, y_o, x_values, x_adjoints, sum_sqs_before, K, free_values, rows_of_a_chunk, z));
      if constexpr (Jacobian) {
            *lp += term;
      }

}

template <typename T>
bool cholesky_corr_runs_by_chunks(const T& y,
                                  const long K) {

      const long elements_of_x = K * K;
      return K >= 2 && static_cast<long>(y.size()) == (K * (K - 1)) / 2 && runs_by_chunks(elements_of_x)
             && ::nico::auto_chunking::rows_are_cut(elements_of_x) && rows_are_read_by_chunks(y);

}

template <bool Jacobian, typename T, typename X>
void cholesky_corr_constrain_by_chunks(const T& y,
                                       const long K,
                                       stan::math::var* lp,
                                       X& x) {

      namespace ac = ::nico::auto_chunking;
      const long free_values = static_cast<long>(y.size());
      const long elements_of_x = K * K;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(free_values, bytes_of_a_row_of<T>() + 8);
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements_of_x, 16);
      operand_run_by_chunks y_o = operand_of(y, free_values, 1);
      double* const x_values = ac::numbers_of_the_evaluation(elements_of_x);
      double* const x_adjoints = ac::numbers_of_the_evaluation(elements_of_x);
      double* const sum_sqs_before = ac::numbers_of_the_evaluation(free_values);
      //// (cut EX3: every z = tanh(y_p) kept for the reverse, as stock's z keeps its value)
      double* const z_of_the_forward = ac::numbers_of_the_evaluation(free_values);
      //// (x's zeros above the diagonal, and every adjoint zero, chunk by chunk over x's K K elements; x(0, 0) = 1)
      for (long s = 0L; s < elements_of_x; s += elements_of_a_chunk) {
            const long len = std::min(elements_of_x - s, elements_of_a_chunk);
            Eigen::Map<Eigen::Array<double, -1, 1>>(x_values + s, len).setZero();
            Eigen::Map<Eigen::Array<double, -1, 1>>(x_adjoints + s, len).setZero();
      }
      x_values[0] = 1.0;
      double jacobian_of_corr_constrain = 0.0;
      double jacobian_of_the_loop = 0.0;
      long i = 1L;
      long j = 0L;
      double sum_sqs = 0.0;
      for (long s = 0L; s < free_values; s += rows_of_a_chunk) {
            const long e = std::min(free_values, s + rows_of_a_chunk);
            const long len = e - s;
            fill_the_rows_of(y_o, y, s, len);
            if constexpr (stan::is_stan_scalar<std::decay_t<T>>::value == false) {
                  const auto y_arr = values_of_the_chunk(y_o, y, s, len);
                  Eigen::Map<Eigen::Array<double, -1, 1>> z_arr(z_of_the_forward + s, len);
                  z_arr = y_arr.tanh();
                  if constexpr (Jacobian) {
                        jacobian_of_corr_constrain += (-z_arr.square()).log1p().sum();
                  }
                  for (long p = s; p < e; p += 1L) {
                        const double z = z_of_the_forward[p];
                        if (j == 0L) {
                              x_values[i] = z;
                              sum_sqs = z * z;
                              sum_sqs_before[p] = 0.0;
                        } else {
                              if constexpr (Jacobian) {
                                    jacobian_of_the_loop += 0.5 * stan::math::log1m(sum_sqs);
                              }
                              sum_sqs_before[p] = sum_sqs;
                              const double x_ij = z * std::sqrt(1.0 - sum_sqs);
                              x_values[j * K + i] = x_ij;
                              sum_sqs += x_ij * x_ij;
                        }
                        if (j == i - 1L) {
                              x_values[i * K + i] = std::sqrt(1.0 - sum_sqs);
                              i += 1L;
                              j = 0L;
                        } else {
                              j += 1L;
                        }
                  }
            } else {
                  for (long p = s; p < e; p += 1L) {
                        const double z = std::tanh(y_o.value(p));
                        z_of_the_forward[p] = z;
                        if constexpr (Jacobian) {
                              jacobian_of_corr_constrain += stan::math::log1m(z * z);
                        }
                        if (j == 0L) {
                              x_values[i] = z;
                              sum_sqs = z * z;
                              sum_sqs_before[p] = 0.0;
                        } else {
                              if constexpr (Jacobian) {
                                    jacobian_of_the_loop += 0.5 * stan::math::log1m(sum_sqs);
                              }
                              sum_sqs_before[p] = sum_sqs;
                              const double x_ij = z * std::sqrt(1.0 - sum_sqs);
                              x_values[j * K + i] = x_ij;
                              sum_sqs += x_ij * x_ij;
                        }
                        if (j == i - 1L) {
                              x_values[i * K + i] = std::sqrt(1.0 - sum_sqs);
                              i += 1L;
                              j = 0L;
                        } else {
                              j += 1L;
                        }
                  }
            }
      }
      make_the_node_of_a_cholesky_corr_constrain<Jacobian>(jacobian_of_corr_constrain + jacobian_of_the_loop, y_o,
                                                           x_values, x_adjoints, sum_sqs_before, K, free_values,
                                                           rows_of_a_chunk, lp, z_of_the_forward);
      //// (x holds no element of its own: handles onto the engine's operations over x_values and x_adjoints)
      hold_a_matrix_over_two_stores_of_the_evaluation(x, x_values, x_adjoints, K, K);

}

template <bool Jacobian, typename T>
auto cholesky_corr_constrain_returned_by_chunks(const T& y,
                                                const long K,
                                                stan::math::var* lp) {

      ::nico::auto_chunking::var_matrix x;
      cholesky_corr_constrain_by_chunks<Jacobian>(y, K, lp, x);
      return x;

}

}  // namespace chunked_functions
}  // namespace nico
