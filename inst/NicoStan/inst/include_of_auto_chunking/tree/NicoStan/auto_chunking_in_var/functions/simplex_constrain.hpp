#pragma once
//// simplex_constrain of K - 1 free values y into a simplex x of K rows, chunk by chunk (the one design, his BayesMVP
//// pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/rev/constraint/simplex_constrain.hpp
//// (its stock body, the centred stick-breaking), in its order. x's values and x's adjoints, and z, sit in the store
//// of the evaluation made once (numbers_of_the_evaluation); x is returned as a vector the engine holds over those two
//// stores (hold_an_arena_column_with_adjoints), so a function run by chunks reads x's values and adds into x's
//// adjoints row by row with no var per row. One node, made before x is returned (so its reverse runs after every
//// reader of x): its value the Jacobian term (Stan's lp increments, summed); its reverse is Stan's reverse loop, chunk
//// by chunk from the last row, adding into y (the nuisance block's gradient for a read of the block).
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/simplex_constrain_declared.hpp>
#include <stan/math/prim/fun/inv_logit.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <bool Jacobian>
class node_of_a_simplex_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks y_;
      const double* x_values_;
      const double* x_adjoints_;
      const double* z_;
      const long N_;
      const long rows_of_a_chunk_;

      node_of_a_simplex_run_by_chunks(const double value,
                                      const operand_run_by_chunks& y,
                                      const double* x_values,
                                      const double* x_adjoints,
                                      const double* z,
                                      const long N,
                                      const long rows_of_a_chunk)
          : stan::math::vari(value),
            y_(y),
            x_values_(x_values),
            x_adjoints_(x_adjoints),
            z_(z),
            N_(N),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      //// (Stan's reverse loop, k = N - 1 down to 0, run chunk by chunk from the last chunk; lp.adj() is this node's
      ////  adjoint, the lp it was added into)
      void chain() final {

            const double lp_adj = this->adj_;
            double stick_len_val = x_values_[N_];
            double stick_len_adj = x_adjoints_[N_];
            //// (cut BC2, BC4's form: a stride-1 block read of vars takes its adds' place once, and in place of the zeroing
            ////  of the whole read at its first add, each chunk asks the engine whether its rows are first written, so the
            ////  one write of each row k assigns then, else adds; every other kind keeps add_to_the_adjoint)
            double* y_adds = nullptr;
            bool the_chunks_decide = false;
            if (y_.is_a_column && y_.has_vars && y_.of_operand == nullptr && y_.replayed_operation < 0 && y_.reads_the_block
                && y_.stride == 1) {
                  y_adds = y_.block_gradient;
                  the_chunks_decide = y_.gradient_zeroed_where_first_written == false;
            }
            auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            const long last_start = ((N_ - 1) / rows_of_a_chunk_) * rows_of_a_chunk_;
            for (long s = last_start; s >= 0; s -= rows_of_a_chunk_) {
                  const long e = std::min(N_, s + rows_of_a_chunk_);
                  const bool assigned = the_chunks_decide
                                        && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, y_adds + s, e - s);
                  for (long k = e - 1; k >= s; k--) {
                        const double x_adj_k = x_adjoints_[k] - stick_len_adj;
                        stick_len_val += x_values_[k];
                        double y_adj_k = 0.0;
                        if constexpr (Jacobian) {
                              //// (cut SX1: z_[k] is already inv_logit(adj_y_k) from forward, so inv_logit(-a) - inv_logit(a)
                              ////  = 1.0 - 2.0 * z_[k]; eliminates 3 transcendentals per element in reverse; old code kept in else)
                              constexpr bool sx1_reuse_z = true;
                              if constexpr (sx1_reuse_z) {
                                    y_adj_k += lp_adj * (1.0 - 2.0 * z_[k]);
                                    stick_len_adj += lp_adj / stick_len_val;
                              } else {
                                    const double log_N_minus_k = std::log(static_cast<double>(N_ - k));
                                    const double adj_y_k = y_.value(k) - log_N_minus_k;
                                    y_adj_k -= lp_adj * stan::math::inv_logit(adj_y_k);
                                    y_adj_k += lp_adj * stan::math::inv_logit(-adj_y_k);
                                    stick_len_adj += lp_adj / stick_len_val;
                              }
                        }
                        stick_len_adj += x_adj_k * z_[k];
                        const double z_adj = x_adj_k * stick_len_val;
                        y_adj_k += z_adj * z_[k] * (1.0 - z_[k]);
                        if (y_adds != nullptr) {
                              if (assigned) y_adds[k] = y_adj_k; else y_adds[k] += y_adj_k;
                        } else {
                              y_.add_to_the_adjoint(k, y_adj_k);
                        }
                  }
            }
            //// (cut BC2: every chunk's rows now zeroed where first written or assigned, so the flag is set once here)
            if (the_chunks_decide) y_.gradient_zeroed_where_first_written = true;

      }

};

template <typename T>
bool simplex_runs_by_chunks(const T& y) {

      const long K = static_cast<long>(y.size()) + 1;
      return y.size() > 0 && runs_by_chunks(K) && ::nico::auto_chunking::rows_are_cut(K)
             && rows_are_read_by_chunks(y);

}

template <bool Jacobian, typename T>
stan::plain_type_t<T> simplex_constrain_by_chunks(const T& y,
                                                  stan::math::var* lp) {

      namespace ac = ::nico::auto_chunking;
      using stan::math::inv_logit;
      using stan::math::log1p_exp;
      const long N = static_cast<long>(y.size());
      const long K = N + 1;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(K, bytes_of_a_row_of<T>() + 24);
      operand_run_by_chunks y_o = operand_of(y, N, 1);
      double* const x_values = ac::numbers_of_the_evaluation(K);
      double* const x_adjoints = ac::numbers_of_the_evaluation(K);
      double* const z = ac::numbers_of_the_evaluation(N);
      //// (Stan's forward loop, k = 0 to N - 1, chunk by chunk; the stick carried from chunk to chunk; the Jacobian's
      ////  lp increments summed into one number)
      double stick_len = 1.0;
      double jacobian = 0.0;
      for (long s = 0L; s < N; s += rows_of_a_chunk) {
            const long e = std::min(N, s + rows_of_a_chunk);
            const long n = e - s;
            fill_the_rows_of(y_o, y, s, n);
            if constexpr (stan::is_stan_scalar<std::decay_t<T>>::value == false) {
                  const auto y_of_the_chunk = values_of_the_chunk(y_o, y, s, n);
                  const Eigen::Map<const Eigen::Array<double, -1, 1>> y_arr(y_of_the_chunk.data(), n);
                  Eigen::Map<Eigen::Array<double, -1, 1>> z_arr(z + s, n);
                  Eigen::Map<Eigen::Array<double, -1, 1>> a_arr(x_adjoints + s, n);
                  for (long j = 0L; j < n; j += 1L) {
                        x_adjoints[s + j] = static_cast<double>(N - (s + j));
                  }
                  a_arr = y_arr - a_arr.log();
                  z_arr = (-a_arr.abs()).exp();
                  if constexpr (Jacobian) {
                        jacobian -= (a_arr.abs() + 2.0 * z_arr.log1p()).sum();
                  }
                  z_arr = ((a_arr >= 0.0).select(1.0, z_arr)) / (1.0 + z_arr);
                  for (long k = s; k < e; k += 1L) {
                        if constexpr (Jacobian) {
                              x_adjoints[k] = stick_len;
                        }
                        x_values[k] = stick_len * z[k];
                        stick_len -= x_values[k];
                  }
                  if constexpr (Jacobian) {
                        jacobian += a_arr.log().sum();
                  }
                  a_arr.setZero();
            } else {
                  for (long k = s; k < e; k += 1L) {
                        const double log_N_minus_k = std::log(static_cast<double>(N - k));
                        const double adj_y_k = y_o.value(k) - log_N_minus_k;
                        const double e_neg_abs = std::exp(-std::fabs(adj_y_k));
                        const double inv_1pe = 1.0 / (1.0 + e_neg_abs);
                        z[k] = (adj_y_k >= 0.0) ? inv_1pe : (e_neg_abs * inv_1pe);
                        x_values[k] = stick_len * z[k];
                        x_adjoints[k] = 0.0;
                        if constexpr (Jacobian) {
                              const double l1p = std::log1p(e_neg_abs);
                              jacobian += std::log(stick_len);
                              jacobian -= std::fabs(adj_y_k) + 2.0 * l1p;
                        }
                        stick_len -= x_values[k];
                  }
            }
      }
      x_values[N] = stick_len;
      x_adjoints[N] = 0.0;
      stan::math::var term(new node_of_a_simplex_run_by_chunks<Jacobian>(
          jacobian, y_o, x_values, x_adjoints, z, N, rows_of_a_chunk));
      if constexpr (Jacobian) {
            *lp += term;
      }
      //// (x holds no rows of its own: a handle onto the engine's operation over x_values and x_adjoints)
      stan::plain_type_t<T> x;
      ac::storage_of(x).nico_hold(ac::hold_an_arena_column_with_adjoints(x_values, x_adjoints, K, 1), K);
      return x;

}

}  // namespace chunked_functions
}  // namespace nico
