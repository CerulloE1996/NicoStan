#pragma once
//// log_sum_exp of a column (or a std::vector) of vars, chunk by chunk (the one design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/rev/fun/log_sum_exp.hpp and the prim body it
//// calls for the value (the max first; when it is not finite the value is the max; else the value is
//// max + log(sum of exp(v_i - max)); the partial of row i is exp(v_i - value), the softmax), here one node.
//// Pass 1, chunk by chunk: the max. Pass 2, chunk by chunk: the sum of exp(v_i - max), stock prim's value pass, with
//// nothing kept. When the max is not finite the value is the max and there is no pass 2. The one node's reverse is
//// stock's own, the adjoint times exp(v_i - value) added into v chunk by chunk (cut LS1). Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <cmath>
#include <limits>

namespace nico {
namespace chunked_functions {

//// (cut LS1: the one node, its reverse stock's own, v.adj() += res.adj() * exp(v.val() - res.val())
////  (rev/fun/log_sum_exp.hpp), chunk by chunk over v's rows, with the value its own val_; no store of partials)
class node_of_log_sum_exp_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks& v_;
      const long R_;
      const long rows_of_a_chunk_;

      node_of_log_sum_exp_run_by_chunks(const double value,
                                        const operand_run_by_chunks& v,
                                        const long R,
                                        const long rows_of_a_chunk)
          : stan::math::vari(value),
            v_(a_record_in_the_store_of_the_evaluation(v)),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            const double a = this->adj_;
            const double value = this->val_;
            //// (cut LS3: a block read at stride 1 (the parameters, or a constrain's x_values / x_adjoints) takes stock's
            ////  own line on each chunk, arena_v.adj() += res.adj() * (v_val - res.val()).exp() (rev/fun/log_sum_exp.hpp
            ////  :76, :91), Eigen's array exp over contiguous values; its zeroing where first written is add_to_the_adjoint's
            ////  own first-add step (operands AA1))
            if (v_.is_a_column && v_.has_vars && v_.of_operand == nullptr && v_.replayed_operation < 0 && v_.reads_the_block
                && v_.stride == 1) {
                  //// (cut LS4, EF1's form: the read is no longer zeroed whole (LS3 zeroed rows 0 to rows_of_the_read
                  ////  where first written, once, under the read's flag); each chunk asks the engine whether its rows are
                  ////  first written, and assigns stock's line then, else adds it)
                  const bool the_chunks_decide = v_.gradient_zeroed_where_first_written == false;
                  for (long s = 0; s < R_; s += rows_of_a_chunk_) {
                        const long n = std::min(R_ - s, rows_of_a_chunk_);
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> x(v_.block_values + s, n);
                        Eigen::Map<Eigen::Array<double, -1, 1>> g(v_.block_gradient + s, n);
                        const bool assigned = the_chunks_decide && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(stan::math::internal::nicostan_nuisance_block_of_this_chain(), v_.block_gradient + s, n);
                        //// (cut LE3: stock's AoS overload (:70-80) takes Eigen's scalar exp functor, std::exp, as arena_v.adj()
                        ////  has no packet access; the packet exp before, kept)
                        // if (assigned) {
                        //       g = a * (x - value).exp();
                        // } else {
                        //       g += a * (x - value).exp();
                        // }
                        if (assigned) {
                              g = a * (x - value).unaryExpr([](const double t) { return std::exp(t); });
                        } else {
                              g += a * (x - value).unaryExpr([](const double t) { return std::exp(t); });
                        }
                  }
                  if (the_chunks_decide) v_.gradient_zeroed_where_first_written = true;
                  return;
            }
            //// (cut LS3b: a replayed column, whose values and adjoints are contiguous (operands :217-220, :240-242, no
            ////  zeroing), takes the same stock line on each chunk)
            if (v_.is_a_column && v_.has_vars && v_.of_operand == nullptr && v_.replayed_operation >= 0) {
                  for (long s = 0; s < R_; s += rows_of_a_chunk_) {
                        const long n = std::min(R_ - s, rows_of_a_chunk_);
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> x(v_.replay_values + s, n);
                        Eigen::Map<Eigen::Array<double, -1, 1>> g(v_.replay_adjoints + s, n);
                        //// (cut LE3: std::exp, as LS3 above; before, g += a * (x - value).exp(), kept)
                        g += a * (x - value).unaryExpr([](const double t) { return std::exp(t); });
                  }
                  return;
            }
            //// (cut LS2, UN2's: a plain column of nodes, value()'s and add_to_the_adjoint()'s own last case (operands
            ////  :155-205), read and added through its node pointers, chosen once before the chunks)
            stan::math::vari* const* nodes = nullptr;
            if (v_.is_a_column && v_.has_vars && v_.of_operand == nullptr && v_.replayed_operation < 0 && !v_.reads_the_block
                && v_.vars == nullptr && v_.plain_values == nullptr && v_.plain_adds == nullptr && v_.nodes != nullptr) {
                  nodes = v_.nodes;
            }
            for (long s = 0; s < R_; s += rows_of_a_chunk_) {
                  const long e = std::min(R_, s + rows_of_a_chunk_);
                  if (nodes != nullptr) {
                        for (long i = s; i < e; i++) nodes[i]->adj_ += a * std::exp(nodes[i]->val_ - value);
                  } else {
                        for (long i = s; i < e; i++) v_.add_to_the_adjoint(i, a * std::exp(v_.value(i) - value));
                  }
            }

      }

};

//// (cut SD18: streaming vari node for log_sum_exp(v_held) over a pure-numbers held column DAG, Task 20b: 3 scalar
////  fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_log_sum_exp final : public stan::math::vari {

public:
      const long v_place_;
      const long R_;
      const long rows_of_a_chunk_;

      node_of_streamed_log_sum_exp(const double value,
                                   const long v_place,
                                   const long R,
                                   const long rows_of_a_chunk)
          : stan::math::vari(value),
            v_place_(v_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            const double res_val = val_;
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            stream_pure_numbers_held_reverse(v_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         adjs[k] = seed * std::exp(vals[k] - res_val);
                                                   }
                                             });

      }

};

template <typename T_v>
stan::math::var log_sum_exp_by_chunks(const T_v& v) {

      const long R = static_cast<long>(stan::math::size(v));
      //// (cut SD18: Task 20b O(chunk_size) 2-pass streaming path for log_sum_exp(v_held) with explicit NaN propagation)
      if constexpr (!stan::is_constant_all<T_v>::value && !stan::is_stan_scalar<std::decay_t<T_v>>::value) {
            long held_place = -1;
            if (R > 0 && can_stream_pure_numbers_held_operand(v, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  double max_val = -std::numeric_limits<double>::infinity();
                  bool has_nan = false;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long, const long m, const double* const vals) {
                                                             if (has_nan) return;
                                                             for (long k = 0; k < m; k++) {
                                                                   if (std::isnan(vals[k])) {
                                                                         has_nan = true;
                                                                         max_val = vals[k];
                                                                         return;
                                                                   }
                                                                   if (vals[k] > max_val) {
                                                                         max_val = vals[k];
                                                                   }
                                                             }
                                                       })) {
                        if (!std::isfinite(max_val)) {
                              return stan::math::var(new node_of_streamed_log_sum_exp(max_val, held_place, R, stream_chunk));
                        }
                        double sum_exp = 0.0;
                        if (stream_pure_numbers_held_forward(held_place,
                                                             R,
                                                             stream_chunk,
                                                             [&](const long, const long m, const double* const vals) {
                                                                   for (long k = 0; k < m; k++) {
                                                                         sum_exp += std::exp(vals[k] - max_val);
                                                                   }
                                                             })) {
                              const double value = max_val + std::log(sum_exp);
                              return stan::math::var(new node_of_streamed_log_sum_exp(value, held_place, R, stream_chunk));
                        }
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_v>());
      //// (operand 0: v, a column of vars; cut LS1: kind 1, no store of partials, its node pointers in the store)
      operand_run_by_chunks v_o = operand_of(v, R, 1);
      //// (pass 1: the max)
      double max = -std::numeric_limits<double>::infinity();
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(v_o, v, s, c);
            //// (Stan's own v.maxCoeff() on the chunk)
            const auto x = values_of_the_chunk(v_o, v, s, c);
            max = std::max(max, x.maxCoeff());
      }
      if (!std::isfinite(max)) {
            //// (stock's value, the max; the reverse takes stock's exp(v_i - value) with this value)
            return stan::math::var(new node_of_log_sum_exp_run_by_chunks(max, v_o, R, rows_of_a_chunk));
      }
      //// (pass 2: Stan's own (v - max).exp().sum() on the chunk, stock prim's value pass; nothing kept)
      double sum = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            const auto x = values_of_the_chunk(v_o, v, s, c);
            sum += (x - max).exp().sum();
      }
      const double value = max + std::log(sum);
      return stan::math::var(new node_of_log_sum_exp_run_by_chunks(value, v_o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
