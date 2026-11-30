#pragma once
//// positive_ordered_free of a column of vars y (positive, ordered) into its free vector x, chunk by chunk (the one
//// design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562; agent 013, 25 Nov): Stan's own maths of
//// stan/math/prim/constraint/positive_ordered_free.hpp, x(0) = log(y(0)), x(k) = log(y(k) - y(k - 1)), in its order,
//// as Stan's autodiff runs it on a column of vars: each x(k) one subtraction then one log
//// (stan/math/rev/fun/log.hpp: a.adj() += vi.adj() / a.val()), so the reverse, last made first, is for k = R - 1 down
//// to 1: d = x(k).adj / (y(k) - y(k - 1)); y(k).adj += d; y(k - 1).adj -= d; then y(0).adj += x(0).adj / y(0).
//// x's values and x's adjoints sit in the store of the evaluation made once (numbers_of_the_evaluation); x is
//// returned as a vector the engine holds over those two stores (hold_an_arena_column_with_adjoints), as
//// functions/simplex_constrain.hpp returns its x. One node, made before x is returned (so its reverse runs after
//// every reader of x). Stock's check_positive_ordered is made on each chunk; on a failure stock's own check runs on
//// the whole y, for stock's own message. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/positive_ordered_free_declared.hpp>
#include <stan/math/prim/err/check_positive_ordered.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

class node_of_a_positive_ordered_free_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks y_;
      const double* x_adjoints_;
      const long R_;
      const long rows_of_a_chunk_;

      node_of_a_positive_ordered_free_run_by_chunks(const operand_run_by_chunks& y,
                                                    const double* x_adjoints,
                                                    const long R,
                                                    const long rows_of_a_chunk)
          : stan::math::vari(0.0),
            y_(y),
            x_adjoints_(x_adjoints),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      //// (Stan's reverse, k = R - 1 down to 1, then x(0)'s log, chunk by chunk from the last chunk)
      void chain() final {

            const long last_start = ((R_ - 1) / rows_of_a_chunk_) * rows_of_a_chunk_;
            for (long s = last_start; s >= 0; s -= rows_of_a_chunk_) {
                  const long e = std::min(R_, s + rows_of_a_chunk_);
                  for (long k = e - 1; k >= s; k--) {
                        if (k == 0) {
                              y_.add_to_the_adjoint(0, x_adjoints_[0] / y_.value(0));
                        } else {
                              const double d = x_adjoints_[k] / (y_.value(k) - y_.value(k - 1));
                              y_.add_to_the_adjoint(k, d);
                              y_.add_to_the_adjoint(k - 1, -d);
                        }
                  }
            }

      }

};

template <typename T>
stan::plain_type_t<T> positive_ordered_free_by_chunks(const T& y) {

      namespace ac = ::nico::auto_chunking;
      const long R = static_cast<long>(y.size());
      //// (bytes of a row: y's own, plus x's value and x's adjoint, two doubles = 16, the two stores below)
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T>() + 16);
      operand_run_by_chunks y_o = operand_of(y, R, 1);
      double* const x_values = ac::numbers_of_the_evaluation(R);
      double* const x_adjoints = ac::numbers_of_the_evaluation(R);
      //// (stock's check_positive_ordered, chunk by chunk: y(0) not negative, every y(k) > y(k - 1))
      bool checks_failed = false;
      double previous = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, e - s);
            for (long k = s; k < e; k++) {
                  const double v = y_o.value(k);
                  if (k == 0) {
                        if (v < 0) checks_failed = true;
                        x_values[0] = std::log(v);
                  } else {
                        if (!(v > previous)) checks_failed = true;
                        x_values[k] = std::log(v - previous);
                  }
                  x_adjoints[k] = 0.0;
                  previous = v;
            }
      }
      if (checks_failed) {
            stan::math::check_positive_ordered("stan::math::positive_ordered_free", "Positive ordered variable", y);
      }
      new node_of_a_positive_ordered_free_run_by_chunks(y_o, x_adjoints, R, rows_of_a_chunk);
      //// (x holds no rows of its own: a handle onto the engine's operation over x_values and x_adjoints)
      stan::plain_type_t<T> x;
      ac::storage_of(x).nico_hold(ac::hold_an_arena_column_with_adjoints(x_values, x_adjoints, R, 1), R);
      return x;

}

}  // namespace chunked_functions
}  // namespace nico
