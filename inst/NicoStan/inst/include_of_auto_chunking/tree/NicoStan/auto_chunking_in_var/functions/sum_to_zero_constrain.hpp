#pragma once
//// sum_to_zero_constrain of K - 1 free values y into a zero-sum z of K rows, chunk by chunk (the one design, his BayesMVP
//// pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/constraint/sum_to_zero_constrain.hpp
//// (the forward, i = N down to 1: w = y[i - 1] * inv_sqrt(i (i + 1)); sum_w += w; z[i - 1] += sum_w; z[i] -= w i) and of
//// stan/math/rev/constraint/sum_to_zero_constrain.hpp (its reverse, i = 0 up to N - 1), in their order, the running sums
//// carried from chunk to chunk. Each z[i] gets stock's two terms in stock's order: 0 + sum_w (of step i + 1), then
//// - w_i i (of step i). z's values and z's adjoints sit in the store of the evaluation made once
//// (numbers_of_the_evaluation); z is returned as a vector the engine holds over those two stores, so a function run by
//// chunks reads z's values and adds into z's adjoints row by row with no var per row. One node, made before z is
//// returned (so its reverse runs after every reader of z); a linear transform, no Jacobian.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/sum_to_zero_constrain_declared.hpp>
#include <stan/math/prim/fun/inv_sqrt.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

class node_of_a_sum_to_zero_constrain_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks y_;
      const double* z_adjoints_;
      const long N_;
      const long rows_of_a_chunk_;

      node_of_a_sum_to_zero_constrain_run_by_chunks(const operand_run_by_chunks& y,
                                                    const double* z_adjoints,
                                                    const long N,
                                                    const long rows_of_a_chunk)
          : stan::math::vari(0.0),
            y_(y),
            z_adjoints_(z_adjoints),
            N_(N),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      //// (Stan's reverse loop, i = 0 up to N - 1, chunk by chunk from the first chunk, sum_u_adj carried)
      void chain() final {

            double sum_u_adj = 0.0;
            //// (cut BC3, BC4's form: a stride-1 block read of vars takes its adds' place once, and in place of the zeroing
            ////  of the whole read at its first add, each chunk asks the engine whether its rows are first written, so the
            ////  one write of each row i assigns then, else adds; every other kind keeps add_to_the_adjoint)
            double* y_adds = nullptr;
            bool the_chunks_decide = false;
            if (y_.is_a_column && y_.has_vars && y_.of_operand == nullptr && y_.replayed_operation < 0 && y_.reads_the_block
                && y_.stride == 1) {
                  y_adds = y_.block_gradient;
                  the_chunks_decide = y_.gradient_zeroed_where_first_written == false;
            }
            auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            for (long s = 0L; s < N_; s += rows_of_a_chunk_) {
                  const long e = std::min(N_, s + rows_of_a_chunk_);
                  const bool assigned = the_chunks_decide
                                        && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, y_adds + s, e - s);
                  if (y_adds != nullptr) {
                        if (assigned) {
                              for (long i = s; i < e; i += 1L) {
                                    sum_u_adj += z_adjoints_[i];
                                    y_adds[i] = sum_u_adj - z_adjoints_[i + 1L] * static_cast<double>(i + 1L);
                              }
                              for (long i = s; i < e; i += 1L) {
                                    const double n = static_cast<double>(i + 1L);
                                    y_adds[i] /= std::sqrt(n * (n + 1.0));
                              }
                        } else {
                              for (long i = s; i < e; i += 1L) {
                                    const double n = static_cast<double>(i + 1L);
                                    sum_u_adj += z_adjoints_[i];
                                    const double w_adj = sum_u_adj - z_adjoints_[i + 1L] * n;
                                    y_adds[i] += w_adj / std::sqrt(n * (n + 1.0));
                              }
                        }
                  } else {
                        for (long i = s; i < e; i += 1L) {
                              const double n = static_cast<double>(i + 1L);
                              sum_u_adj += z_adjoints_[i];
                              const double w_adj = sum_u_adj - z_adjoints_[i + 1L] * n;
                              y_.add_to_the_adjoint(i, w_adj / std::sqrt(n * (n + 1.0)));
                        }
                  }
            }
            //// (cut BC3: every chunk's rows now zeroed where first written or assigned, so the flag is set once here)
            if (the_chunks_decide) y_.gradient_zeroed_where_first_written = true;

      }

};

template <typename T>
bool sum_to_zero_runs_by_chunks(const T& y) {

      const long K = static_cast<long>(y.size()) + 1;
      return y.size() > 0 && runs_by_chunks(K) && ::nico::auto_chunking::rows_are_cut(K)
             && rows_are_read_by_chunks(y);

}

template <typename T>
stan::plain_type_t<T> sum_to_zero_constrain_by_chunks(const T& y) {

      namespace ac = ::nico::auto_chunking;
      const long N = static_cast<long>(y.size());
      const long K = N + 1;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(K, bytes_of_a_row_of<T>() + 16);
      operand_run_by_chunks y_o = operand_of(y, N, 1);
      double* const z_values = ac::numbers_of_the_evaluation(K);
      double* const z_adjoints = ac::numbers_of_the_evaluation(K);
      //// (Stan's forward loop, i = N down to 1, chunk by chunk from the last chunk of y's rows; sum_w carried; before
      ////  step i, sum_w is stock's sum of steps N to i + 1, the term stock's step i + 1 added into z[i])
      double sum_w = 0.0;
      const long last_start = ((N - 1L) / rows_of_a_chunk) * rows_of_a_chunk;
      for (long s = last_start; s >= 0L; s -= rows_of_a_chunk) {
            const long e = std::min(N, s + rows_of_a_chunk);
            const long c = e - s;
            fill_the_rows_of(y_o, y, s, c);
            if constexpr (stan::is_stan_scalar<std::decay_t<T>>::value == false) {
                  const auto y_arr = values_of_the_chunk(y_o, y, s, c);
                  Eigen::Map<Eigen::Array<double, -1, 1>> w_arr(z_adjoints + s + 1L, c);
                  for (long j = 0L; j < c; j += 1L) {
                        const long i = s + j + 1L;
                        z_adjoints[i] = static_cast<double>(i) * static_cast<double>(i + 1L);
                  }
                  w_arr = y_arr / w_arr.sqrt();
                  for (long k = e - 1L; k >= s; k -= 1L) {
                        const long i = k + 1L;
                        const double w = z_adjoints[i];
                        z_values[i] = (0.0 + sum_w) - w * static_cast<double>(i);
                        sum_w += w;
                  }
                  w_arr.setZero();
            } else {
                  for (long k = e - 1L; k >= s; k -= 1L) {
                        const long i = k + 1L;
                        const double n = static_cast<double>(i);
                        const double w = y_o.value(k) * stan::math::inv_sqrt(n * (n + 1.0));
                        z_values[i] = (0.0 + sum_w) - w * n;
                        z_adjoints[i] = 0.0;
                        sum_w += w;
                  }
            }
      }
      z_values[0] = 0.0 + sum_w;
      z_adjoints[0] = 0.0;
      new node_of_a_sum_to_zero_constrain_run_by_chunks(y_o, z_adjoints, N, rows_of_a_chunk);
      //// (z holds no rows of its own: a handle onto the engine's operation over z_values and z_adjoints)
      stan::plain_type_t<T> z;
      ac::storage_of(z).nico_hold(ac::hold_an_arena_column_with_adjoints(z_values, z_adjoints, K, 1), K);
      return z;

}

}  // namespace chunked_functions
}  // namespace nico
