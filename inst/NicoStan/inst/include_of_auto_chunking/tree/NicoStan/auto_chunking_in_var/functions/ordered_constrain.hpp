#pragma once
//// ordered_constrain of N free values y into an increasing x of N rows, chunk by chunk (the one design, his BayesMVP
//// pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/rev/constraint/ordered_constrain.hpp
//// (x[0] = y[0], x[n] = x[n - 1] + exp(y[n])), in its order, the running x carried from chunk to chunk. x's values and
//// x's adjoints sit in the store of the evaluation made once (numbers_of_the_evaluation); x is returned as a vector the
//// engine holds over those two stores, so a function run by chunks reads x's values and adds into x's adjoints row by
//// row with no var per row. One node, made before x is returned (so its reverse runs after every reader of x): its
//// value the Jacobian term (stock's lp += sum(y.tail(N - 1))); its reverse is Stan's reverse loop (the rolling
//// adjoint sum), chunk by chunk from the last row, exp(y[n]) taken again from y's value in the reverse (no store of
//// N exp's), adding into y.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/ordered_constrain_declared.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <bool Jacobian>
class node_of_an_ordered_constrain_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks y_;
      const double* x_adjoints_;
      const long N_;
      const long rows_of_a_chunk_;
      //// (cut EX1, #3's FASTER WAY: exp(y_n) of the forward, kept in the store of the evaluation, as stock keeps exp_x)
      const double* exp_y_;

      node_of_an_ordered_constrain_run_by_chunks(const double value,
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

      //// (Stan's reverse loop, n = N - 1 down to 1, then row 0, chunk by chunk from the last chunk; this node's adjoint
      ////  is lp's, each of y's rows 1 to N - 1 adding it once, as stock's sum(y.tail(N - 1)) does)
      void chain() final {

            const double lp_adj = this->adj_;
            //// (cut CO1, PR1's and QF1's pattern: y's values and the place of its adds taken once, in value()'s and
            ////  add_to_the_adjoint's own order (a function of an operand: none; a replay: replay_values, replay_adjoints;
            ////  a block read at stride 1: block_values, block_gradient zeroed where first written once, with its flag; a
            ////  column of numbers: numbers); nullptr keeps value() and add_to_the_adjoint, their tests, an element)
            double* y_adds = nullptr;
            bool the_chunks_decide = false;
            if (y_.is_a_column && y_.of_operand == nullptr && y_.has_vars) {
                  if (y_.replayed_operation >= 0) {
                        y_adds = y_.replay_adjoints;
                  } else if (y_.reads_the_block && y_.stride == 1) {
                        y_adds = y_.block_gradient;
                        the_chunks_decide = y_.gradient_zeroed_where_first_written == false;
                  }
            }
            auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            double rolling_adjoint_sum = 0.0;
            const long last_start = ((N_ - 1L) / rows_of_a_chunk_) * rows_of_a_chunk_;
            for (long s = last_start; s >= 0L; s -= rows_of_a_chunk_) {
                  const long e = std::min(N_, s + rows_of_a_chunk_);
                  const long n_stop = (s == 0L) ? 1L : s;
                  const bool assigned = the_chunks_decide
                                        && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, y_adds + s, e - s);
                  if (y_adds != nullptr) {
                        if (assigned) {
                              for (long n = e - 1L; n >= n_stop; n -= 1L) {
                                    rolling_adjoint_sum += x_adjoints_[n];
                                    double y_adj_n = exp_y_[n] * rolling_adjoint_sum;
                                    if constexpr (Jacobian) {
                                          y_adj_n += lp_adj;
                                    }
                                    y_adds[n] = y_adj_n;
                              }
                              if (s == 0L) {
                                    y_adds[0] = rolling_adjoint_sum + x_adjoints_[0];
                              }
                        } else {
                              for (long n = e - 1L; n >= n_stop; n -= 1L) {
                                    rolling_adjoint_sum += x_adjoints_[n];
                                    double y_adj_n = exp_y_[n] * rolling_adjoint_sum;
                                    if constexpr (Jacobian) {
                                          y_adj_n += lp_adj;
                                    }
                                    y_adds[n] += y_adj_n;
                              }
                              if (s == 0L) {
                                    y_adds[0] += rolling_adjoint_sum + x_adjoints_[0];
                              }
                        }
                  } else {
                        for (long n = e - 1L; n >= n_stop; n -= 1L) {
                              rolling_adjoint_sum += x_adjoints_[n];
                              double y_adj_n = exp_y_[n] * rolling_adjoint_sum;
                              if constexpr (Jacobian) {
                                    y_adj_n += lp_adj;
                              }
                              y_.add_to_the_adjoint(n, y_adj_n);
                        }
                        if (s == 0L) {
                              y_.add_to_the_adjoint(0, rolling_adjoint_sum + x_adjoints_[0]);
                        }
                  }
            }
            if (the_chunks_decide) y_.gradient_zeroed_where_first_written = true;

      }

};

template <typename T>
bool ordered_runs_by_chunks(const T& y) {

      const long N = static_cast<long>(y.size());
      return N > 0 && runs_by_chunks(N) && ::nico::auto_chunking::rows_are_cut(N) && rows_are_read_by_chunks(y);

}

template <bool Jacobian, typename T>
stan::plain_type_t<T> ordered_constrain_by_chunks(const T& y,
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
      ////  y's rows 1 to N - 1, summed into one number)
      double jacobian = 0.0;
      for (long s = 0L; s < N; s += rows_of_a_chunk) {
            const long e = std::min(N, s + rows_of_a_chunk);
            const long c = e - s;
            fill_the_rows_of(y_o, y, s, c);
            if constexpr (stan::is_stan_scalar<std::decay_t<T>>::value == false) {
                  const auto y_arr = values_of_the_chunk(y_o, y, s, c);
                  if (s == 0L) {
                        x_values[0] = y_arr[0];
                        if (c > 1L) {
                              Eigen::Map<Eigen::Array<double, -1, 1>>(exp_y + 1L, c - 1L) = y_arr.tail(c - 1L).exp();
                              if constexpr (Jacobian) {
                                    jacobian += y_arr.tail(c - 1L).sum();
                              }
                              double running_x = x_values[0];
                              for (long n = 1L; n < e; n += 1L) {
                                    running_x += exp_y[n];
                                    x_values[n] = running_x;
                              }
                        }
                  } else {
                        Eigen::Map<Eigen::Array<double, -1, 1>>(exp_y + s, c) = y_arr.exp();
                        if constexpr (Jacobian) {
                              jacobian += y_arr.sum();
                        }
                        double running_x = x_values[s - 1L];
                        for (long n = s; n < e; n += 1L) {
                              running_x += exp_y[n];
                              x_values[n] = running_x;
                        }
                  }
                  Eigen::Map<Eigen::Array<double, -1, 1>>(x_adjoints + s, c).setZero();
            } else {
                  for (long n = s; n < e; n += 1L) {
                        if (n == 0L) {
                              x_values[0] = y_o.value(0);
                        } else {
                              exp_y[n] = std::exp(y_o.value(n));
                              x_values[n] = x_values[n - 1L] + exp_y[n];
                              if constexpr (Jacobian) {
                                    jacobian += y_o.value(n);
                              }
                        }
                        x_adjoints[n] = 0.0;
                  }
            }
      }
      stan::math::var term(new node_of_an_ordered_constrain_run_by_chunks<Jacobian>(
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
