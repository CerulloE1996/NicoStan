#pragma once
//// positive_ordered_constrain of N free values y into a positive increasing x of N rows, chunk by chunk (the one design,
//// his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of
//// stan/math/rev/constraint/positive_ordered_constrain.hpp (x[0] = exp(y[0]), x[n] = x[n - 1] + exp(y[n])), in its
//// order, the running x carried from chunk to chunk. x's values and x's adjoints sit in the store of the evaluation
//// made once (numbers_of_the_evaluation); x is returned as a vector the engine holds over those two stores, so a
//// function run by chunks reads x's values and adds into x's adjoints row by row with no var per row. One node, made
//// before x is returned (so its reverse runs after every reader of x): its value the Jacobian term (stock's
//// prim/constraint lp += sum(y)); its reverse is Stan's reverse loop (the rolling adjoint sum), chunk by chunk from the
//// last row, exp(y[n]) taken again from y's value in the reverse (no store of N exp's), adding into y.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/positive_ordered_constrain_declared.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <bool Jacobian>
class node_of_a_positive_ordered_constrain_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks y_;
      const double* x_adjoints_;
      const long N_;
      const long rows_of_a_chunk_;
      //// (cut EX1, #3's FASTER WAY: exp(y_n) of the forward, kept in the store of the evaluation, as stock keeps exp_x)
      const double* exp_y_;

      node_of_a_positive_ordered_constrain_run_by_chunks(const double value,
                                                         const operand_run_by_chunks& y,
                                                         const double* x_adjoints,
                                                         const long N,
                                                         const long rows_of_a_chunk,
                                                         const double* exp_y)
          : stan::math::vari(value),
            y_(y),
            x_adjoints_(x_adjoints),
            N_(N),
            rows_of_a_chunk_(rows_of_a_chunk),
            exp_y_(exp_y) {}

      //// (Stan's reverse loop, n = N - 1 down to 0, chunk by chunk from the last chunk; this node's adjoint is lp's,
      ////  each of y's rows adding it once, as stock's sum(y) does)
      void chain() final {

            const double lp_adj = this->adj_;
            double rolling_adjoint_sum = 0.0;
            //// (cut BC1, BC4's form: a stride-1 block read of vars takes its adds' place once, and in place of the zeroing
            ////  of the whole read at its first add, each chunk asks the engine whether its rows are first written, so the
            ////  one write of each row n assigns then, else adds; every other kind keeps add_to_the_adjoint)
            double* y_adds = nullptr;
            bool the_chunks_decide = false;
            if (y_.is_a_column && y_.has_vars && y_.of_operand == nullptr && y_.replayed_operation < 0 && y_.reads_the_block
                && y_.stride == 1) {
                  y_adds = y_.block_gradient;
                  the_chunks_decide = y_.gradient_zeroed_where_first_written == false;
            }
            auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            const long last_start = ((N_ - 1) / rows_of_a_chunk_) * rows_of_a_chunk_;
            for (long s = last_start; s >= 0L; s -= rows_of_a_chunk_) {
                  const long e = std::min(N_, s + rows_of_a_chunk_);
                  const bool assigned = the_chunks_decide
                                        && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, y_adds + s, e - s);
                  if (y_adds != nullptr) {
                        if (assigned) {
                              for (long n = e - 1L; n >= s; n -= 1L) {
                                    rolling_adjoint_sum += x_adjoints_[n];
                                    double y_adj_n = exp_y_[n] * rolling_adjoint_sum;
                                    if constexpr (Jacobian) {
                                          y_adj_n += lp_adj;
                                    }
                                    y_adds[n] = y_adj_n;
                              }
                        } else {
                              for (long n = e - 1L; n >= s; n -= 1L) {
                                    rolling_adjoint_sum += x_adjoints_[n];
                                    double y_adj_n = exp_y_[n] * rolling_adjoint_sum;
                                    if constexpr (Jacobian) {
                                          y_adj_n += lp_adj;
                                    }
                                    y_adds[n] += y_adj_n;
                              }
                        }
                  } else {
                        for (long n = e - 1L; n >= s; n -= 1L) {
                              rolling_adjoint_sum += x_adjoints_[n];
                              double y_adj_n = exp_y_[n] * rolling_adjoint_sum;
                              if constexpr (Jacobian) {
                                    y_adj_n += lp_adj;
                              }
                              y_.add_to_the_adjoint(n, y_adj_n);
                        }
                  }
            }
            //// (cut BC1: every chunk's rows now zeroed where first written or assigned, so the flag is set once here)
            if (the_chunks_decide) y_.gradient_zeroed_where_first_written = true;

      }

};

template <typename T>
bool positive_ordered_runs_by_chunks(const T& y) {

      const long N = static_cast<long>(y.size());
      return N > 0 && runs_by_chunks(N) && ::nico::auto_chunking::rows_are_cut(N) && rows_are_read_by_chunks(y);

}

template <bool Jacobian, typename T>
stan::plain_type_t<T> positive_ordered_constrain_by_chunks(const T& y,
                                                           stan::math::var* lp) {

      namespace ac = ::nico::auto_chunking;
      const long N = static_cast<long>(y.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(N, bytes_of_a_row_of<T>() + 16);
      operand_run_by_chunks y_o = operand_of(y, N, 1);
      double* const x_values = ac::numbers_of_the_evaluation(N);
      double* const x_adjoints = ac::numbers_of_the_evaluation(N);
      //// (cut EX1: exp(y_n) kept for the reverse, as stock keeps exp_x in its arena)
      double* const exp_y = ac::numbers_of_the_evaluation(N);
      //// (Stan's forward loop, n = 0 to N - 1, chunk by chunk; the running x carried from chunk to chunk; the Jacobian,
      ////  the sum of y, summed into one number)
      double jacobian = 0.0;
      double running_x = 0.0;
      for (long s = 0L; s < N; s += rows_of_a_chunk) {
            const long e = std::min(N, s + rows_of_a_chunk);
            const long c = e - s;
            fill_the_rows_of(y_o, y, s, c);
            if constexpr (stan::is_stan_scalar<std::decay_t<T>>::value == false) {
                  const auto y_arr = values_of_the_chunk(y_o, y, s, c);
                  Eigen::Map<Eigen::Array<double, -1, 1>>(exp_y + s, c) = y_arr.exp();
                  Eigen::Map<Eigen::Array<double, -1, 1>>(x_adjoints + s, c).setZero();
                  if constexpr (Jacobian) {
                        jacobian += y_arr.sum();
                  }
                  for (long n = s; n < e; n += 1L) {
                        running_x = (n == 0L) ? exp_y[0] : (running_x + exp_y[n]);
                        x_values[n] = running_x;
                  }
            } else {
                  for (long n = s; n < e; n += 1L) {
                        const double exp_y_n = std::exp(y_o.value(n));
                        exp_y[n] = exp_y_n;
                        running_x = (n == 0L) ? exp_y_n : running_x + exp_y_n;
                        x_values[n] = running_x;
                        x_adjoints[n] = 0.0;
                        if constexpr (Jacobian) {
                              jacobian += y_o.value(n);
                        }
                  }
            }
      }
      stan::math::var term(new node_of_a_positive_ordered_constrain_run_by_chunks<Jacobian>(
          jacobian, y_o, x_adjoints, N, rows_of_a_chunk, exp_y));
      if constexpr (Jacobian) {
            *lp += term;
      }
      //// (x holds no rows of its own: a handle onto the engine's operation over x_values and x_adjoints)
      stan::plain_type_t<T> x;
      ac::storage_of(x).nico_hold(ac::hold_an_arena_column_with_adjoints(x_values, x_adjoints, N, 1), N);
      return x;

}

}  // namespace chunked_functions
}  // namespace nico
