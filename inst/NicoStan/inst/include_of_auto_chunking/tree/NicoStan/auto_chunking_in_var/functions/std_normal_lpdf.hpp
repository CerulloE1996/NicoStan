#pragma once
//// std_normal_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/std_normal_lpdf.hpp, its own lines and order for each row (the sum of y
//// squared, each row's partial -y), -1/2 of the sum and NEG_LOG_SQRT_TWO_PI N, written into the store of the
//// evaluation made once instead of Stan's partials. The forward runs chunk by chunk, the chunk the calculator's
//// (chunk_size_of); the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y>
stan::return_type_t<T_y> std_normal_lpdf_by_chunks(const T_y& y) {

      static constexpr const char* function = "std_normal_lpdf";
      const long R = static_cast<long>(stan::math::size(y));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>());
      //// (kind 3 for a column of vars when its partials room of N would exceed a chunk: the reverse works the chunk's
      ////  partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46, one operand)
      //// (cut SN1: stock's partial of a column y, -y_val, is the factor -1 times the value, kind 2, as dot_self.hpp
      ////  keeps 2 v: nothing stored, nothing worked out again; the node's reverse adds -adj y_i, operands :1121-1123.
      ////  A scalar y keeps its one stored partial)
      constexpr bool y_is_a_column = !stan::is_stan_scalar<std::decay_t<T_y>>::value;
      //// (cut SN1-FW: a column y is kind 3, so FWP1's gate (operands :135-142, kind 3) can open; its kind-3 lines below
      ////  (-y, Stan's :56) run whenever the gate is shut. SN1's kind 2, kept:)
      // const int kind_of_the_partials = y_is_a_column ? 2 : 0;
      const int kind_of_the_partials = y_is_a_column ? 3 : 0;
      //// (operand 0: y)
      operand_run_by_chunks o[1] = {operand_of(y, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      //// (SN1's factor -1 of kind 2, kept; kind 3 does not read it)
      // if constexpr (y_is_a_column) {
      //       y_o.factor_of_the_partials = -1.0;
      // }
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk)
      const bool y_takes_it_here = !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      //// (cut SN1-FW, normal_lpdf.hpp's FWP1-FW form: a column y that can take its partials in the forward (the
      ////  operand's own test) has them put into the block's gradient chunk by chunk, assigned where first written, else
      ////  added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      if constexpr (y_is_a_column && !stan::is_constant_all<T_y>::value) {
            if (y_o.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &y_o;
                  y_o.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      double logp(0.0);
      bool every_row_checks = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            if constexpr (y_is_a_column) {
                  //// (cut SN1: stock's own loop, logp += y_val * y_val, with Stan's not-nan test; the partial is kind 3,
                  ////  nothing stored)
                  for (long n = s; n < s + m; n++) {
                        const double y_val = y_o.value(n);
                        every_row_checks = every_row_checks && !std::isnan(y_val);
                        logp += y_val * y_val;
                  }
                  //// (cut SN1-FW: the chunk's own partials, Stan's -y_val (:56), into the block's gradient)
                  if (column_added_in_the_forward != nullptr) {
                        y_o.add_the_partials_of_the_rows(s, m, -values_of_the_chunk(y_o, y, s, m));
                  }
            } else {
                  for (long n = s; n < s + m; n++) {
                        const double y_val = y_o.value(n);
                        //// (Stan's check: y not nan; Stan's own check throws after the chunks)
                        every_row_checks = every_row_checks && !std::isnan(y_val);
                        logp += y_val * y_val;
                        if (y_takes_it_here) y_o.take_the_partial(n, -y_val);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own check on the whole operand throws Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
      }
      logp *= -0.5;
      if constexpr (stan::math::include_summand<propto>::value) {
            logp += stan::math::NEG_LOG_SQRT_TWO_PI * static_cast<double>(R);
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partial of std_normal_lpdf, as the element loop above takes it: -y (prim/prob/std_normal_lpdf.hpp
            ////  :56); the operand's values read from its own record in the store, nothing captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  double* const y_room = rooms[0];
                  for (long n = s; n < s + m; n++) {
                        if (y_room != nullptr) y_room[n - s] = -y_r.value(n);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<1, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
