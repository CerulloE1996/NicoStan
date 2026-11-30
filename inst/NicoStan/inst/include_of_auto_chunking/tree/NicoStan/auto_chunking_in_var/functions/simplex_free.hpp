#pragma once
//// simplex_free of a simplex x of K rows (a column of vars) into its K - 1 free values y, chunk by chunk (the one
//// design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562; agent 013, 25 Nov): Stan's own maths of
//// stan/math/prim/constraint/simplex_free.hpp in its order: stick_len = x(K - 1); for k = K - 2 down to 0:
//// stick_len += x(k); z_k = x(k) / stick_len; y(k) = logit(z_k) + log(K - 1 - k). Its reverse is Stan's autodiff of
//// that loop, last made first, so k = 0 up to K - 2: logit's partial 1 / (z - z z) (stan/math/rev/fun/logit.hpp),
//// the division's (stan/math/rev/core/operator_division.hpp: x(k) takes adj / stick_len, stick_len takes
//// -adj z / stick_len), then the sum's (x(k) and the stick before it each take the stick's adjoint); the stick's
//// adjoint is carried from k to k + 1 and ends in x(K - 1). The sticks sit in the store of the evaluation made once;
//// y's values and adjoints too, and y is returned as a vector the engine holds over those two stores, as
//// functions/simplex_constrain.hpp returns its x. One node, made before y is returned. Stock's check_simplex is
//// made on the chunks (every x(k) >= 0, |1 - sum| <= CONSTRAINT_TOLERANCE); on a failure stock's own check runs on
//// the whole x, for stock's own message. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/simplex_free_declared.hpp>
#include <stan/math/prim/err/check_simplex.hpp>
#include <stan/math/prim/err/constraint_tolerance.hpp>
#include <stan/math/prim/fun/logit.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

class node_of_a_simplex_free_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks x_;
      const double* y_adjoints_;
      const double* sticks_;
      const long Km1_;
      const long rows_of_a_chunk_;

      node_of_a_simplex_free_run_by_chunks(const operand_run_by_chunks& x,
                                           const double* y_adjoints,
                                           const double* sticks,
                                           const long Km1,
                                           const long rows_of_a_chunk)
          : stan::math::vari(0.0),
            x_(x),
            y_adjoints_(y_adjoints),
            sticks_(sticks),
            Km1_(Km1),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      //// (Stan's reverse, k = 0 up to K - 2, chunk by chunk from the first chunk; the stick's adjoint carried)
      void chain() final {

            double stick_len_adj = 0.0;
            //// (cut SF1, UV1's two-write form, 3010afb6's design: a stride-1 block read of vars takes its adds' place once,
            ////  and in place of the zeroing of the whole read at its first add, each chunk asks the engine whether its rows
            ////  are first written; row k's first write assigns then, else adds, and its second adds; every other kind keeps
            ////  add_to_the_adjoint)
            double* x_adds = nullptr;
            bool the_chunks_decide = false;
            if (x_.is_a_column && x_.has_vars && x_.of_operand == nullptr && x_.replayed_operation < 0 && x_.reads_the_block
                && x_.stride == 1) {
                  x_adds = x_.block_gradient;
                  the_chunks_decide = x_.gradient_zeroed_where_first_written == false;
            }
            auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            for (long s = 0; s < Km1_; s += rows_of_a_chunk_) {
                  const long e = std::min(Km1_, s + rows_of_a_chunk_);
                  const bool assigned = the_chunks_decide
                                        && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, x_adds + s, e - s);
                  for (long k = s; k < e; k++) {
                        const double x_k = x_.value(k);
                        const double stick_len = sticks_[k];
                        const double z_k = x_k / stick_len;
                        const double z_adj = y_adjoints_[k] / (z_k - z_k * z_k);
                        if (x_adds != nullptr) {
                              if (assigned) x_adds[k] = z_adj / stick_len; else x_adds[k] += z_adj / stick_len;
                        } else {
                              x_.add_to_the_adjoint(k, z_adj / stick_len);
                        }
                        //// (cut SF2, cdb946f3's last-bit fix: stock operator/'s divisor line, adj * dividend / (divisor
                        ////  * divisor), rev/core/operator_division.hpp)
                        stick_len_adj -= z_adj * x_k / (stick_len * stick_len);
                        if (x_adds != nullptr) {
                              x_adds[k] += stick_len_adj;
                        } else {
                              x_.add_to_the_adjoint(k, stick_len_adj);
                        }
                  }
            }
            //// (cut SF1, 3010afb6's FIX: the last row through add_to_the_adjoint before the flag, so its first-add zeroing
            ////  covers row Km1_, the one row no chunk recorded; then the flag)
            x_.add_to_the_adjoint(Km1_, stick_len_adj);
            if (the_chunks_decide) x_.gradient_zeroed_where_first_written = true;

      }

};

template <typename T>
stan::plain_type_t<T> simplex_free_by_chunks(const T& x) {

      namespace ac = ::nico::auto_chunking;
      using stan::math::logit;
      const long K = static_cast<long>(x.size());
      const long Km1 = K - 1;
      //// (bytes of a row: x's own, plus y's value, y's adjoint and the stick, three doubles = 24, the stores below)
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(K, bytes_of_a_row_of<T>() + 24);
      operand_run_by_chunks x_o = operand_of(x, K, 1);
      double* const y_values = ac::numbers_of_the_evaluation(Km1);
      double* const y_adjoints = ac::numbers_of_the_evaluation(Km1);
      double* const sticks = ac::numbers_of_the_evaluation(Km1);
      //// (Stan's forward loop, k = K - 2 down to 0, chunk by chunk from the last chunk, which holds x(K - 1))
      bool checks_failed = false;
      double sum = 0.0;
      double stick_len = 0.0;
      const long last_start = ((K - 1) / rows_of_a_chunk) * rows_of_a_chunk;
      for (long s = last_start; s >= 0; s -= rows_of_a_chunk) {
            const long e = std::min(K, s + rows_of_a_chunk);
            fill_the_rows_of(x_o, x, s, e - s);
            for (long k = e - 1; k >= s; k--) {
                  const double x_k = x_o.value(k);
                  if (!(x_k >= 0)) checks_failed = true;
                  sum += x_k;
                  if (k == Km1) {
                        stick_len = x_k;
                        continue;
                  }
                  stick_len += x_k;
                  sticks[k] = stick_len;
                  const double z_k = x_k / stick_len;
                  y_values[k] = logit(z_k) + std::log(static_cast<double>(Km1 - k));
                  y_adjoints[k] = 0.0;
            }
      }
      if (checks_failed || !(std::fabs(1.0 - sum) <= stan::math::CONSTRAINT_TOLERANCE)) {
            stan::math::check_simplex("stan::math::simplex_free", "Simplex variable", x);
      }
      new node_of_a_simplex_free_run_by_chunks(x_o, y_adjoints, sticks, Km1, rows_of_a_chunk);
      //// (y holds no rows of its own: a handle onto the engine's operation over y_values and y_adjoints)
      stan::plain_type_t<T> y;
      ac::storage_of(y).nico_hold(ac::hold_an_arena_column_with_adjoints(y_values, y_adjoints, Km1, 1), Km1);
      return y;

}

}  // namespace chunked_functions
}  // namespace nico
