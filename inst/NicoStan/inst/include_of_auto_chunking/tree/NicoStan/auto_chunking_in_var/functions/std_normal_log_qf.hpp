#pragma once
//// std_normal_log_qf of a column of vars, chunk by chunk (the one design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562; agent 088, 25 Nov): the route of functions/elementwise_function_run_by_chunks.hpp
//// (the result's values and adjoints in the store of the evaluation made once, the result a vector the engine holds over
//// them, one node made before the result is returned), with Stan's own maths of the name: the value is Stan's own
//// std_normal_log_qf(double) of stan/math/prim/prob/std_normal_log_qf.hpp (its checks included) on each element, and the
//// reverse is stock's own callback of stan/math/rev/prob/std_normal_log_qf.hpp term for term, which takes the result's
//// adjoint inside its log (vi_sign = sign(adj); deriv = log_p + log(adj * vi_sign) - NEG_LOG_SQRT_TWO_PI
//// + 0.5 * square(val); log_p.adj += vi_sign * exp(deriv)), so it is not the engine's adjoint times a partial: its own
//// node below, the elementwise node's loop with stock's term in it.
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/std_normal_log_qf_declared.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/sign.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/prob/std_normal_log_qf.hpp>
#include <algorithm>
#include <cmath>

namespace nico {
namespace chunked_functions {

class node_of_std_normal_log_qf_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks x_;
      const double* result_values_;
      const double* result_adjoints_;
      const long rows_;
      const long rows_of_a_chunk_;

      node_of_std_normal_log_qf_run_by_chunks(const operand_run_by_chunks& x,
                                              const double* result_values,
                                              const double* result_adjoints,
                                              const long rows,
                                              const long rows_of_a_chunk)
          : stan::math::vari(0.0),
            x_(x),
            result_values_(result_values),
            result_adjoints_(result_adjoints),
            rows_(rows),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            //// (cut SQ1, UV1's form: a stride-1 block read of vars takes its adds' place once, and in place of the zeroing
            ////  of the whole read at its first add, each chunk asks the engine whether its rows are first written, so the
            ////  one write of each row i assigns then, else adds; every other kind keeps add_to_the_adjoint)
            double* x_adds = nullptr;
            bool the_chunks_decide = false;
            if (x_.is_a_column && x_.has_vars && x_.of_operand == nullptr && x_.replayed_operation < 0 && x_.reads_the_block
                && x_.stride == 1) {
                  x_adds = x_.block_gradient;
                  the_chunks_decide = x_.gradient_zeroed_where_first_written == false;
            }
            auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            for (long s = 0; s < rows_; s += rows_of_a_chunk_) {
                  const long e = std::min(rows_, s + rows_of_a_chunk_);
                  const bool assigned = the_chunks_decide
                                        && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, x_adds + s, e - s);
                  for (long i = s; i < e; i++) {
                        //// (stock's callback, rev/prob/std_normal_log_qf.hpp, for one element)
                        const double adj = result_adjoints_[i];
                        const auto vi_sign = stan::math::sign(adj);
                        const double deriv = x_.value(i) + std::log(adj * vi_sign) - stan::math::NEG_LOG_SQRT_TWO_PI
                                             + 0.5 * stan::math::square(result_values_[i]);
                        if (x_adds != nullptr) {
                              if (assigned) x_adds[i] = vi_sign * std::exp(deriv); else x_adds[i] += vi_sign * std::exp(deriv);
                        } else {
                              x_.add_to_the_adjoint(i, vi_sign * std::exp(deriv));
                        }
                  }
            }
            //// (cut SQ1: every chunk's rows now zeroed where first written or assigned, so the flag is set once here)
            if (the_chunks_decide) x_.gradient_zeroed_where_first_written = true;

      }

};

template <typename T>
bool std_normal_log_qf_runs_by_chunks(const T& x) {

      return elementwise_runs_by_chunks(x);

}

template <typename T>
stan::plain_type_t<T> std_normal_log_qf_by_chunks(const T& x) {

      namespace ac = ::nico::auto_chunking;
      const long R = static_cast<long>(x.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T>() + 16);
      //// (x's store: its nodes, or a read of the nuisance block or of the parameters where it is)
      operand_run_by_chunks x_o = operand_of(x, R, 1);
      double* const result_values = ac::numbers_of_the_evaluation(R);
      double* const result_adjoints = ac::numbers_of_the_evaluation(R);
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            fill_the_rows_of(x_o, x, s, e - s);
            for (long i = s; i < e; i++) {
                  //// (Stan's own value of each element, with its own checks, in stock's order)
                  result_values[i] = stan::math::std_normal_log_qf(x_o.value(i));
                  result_adjoints[i] = 0.0;
            }
      }
      (void)(new node_of_std_normal_log_qf_run_by_chunks(x_o, result_values, result_adjoints, R, rows_of_a_chunk));
      //// (the result holds no rows of its own: a handle onto the engine's operation over its values and adjoints)
      stan::plain_type_t<T> result;
      ac::storage_of(result).nico_hold(ac::hold_an_arena_column_with_adjoints(result_values, result_adjoints, R, 1), R);
      return result;

}

}  // namespace chunked_functions
}  // namespace nico
