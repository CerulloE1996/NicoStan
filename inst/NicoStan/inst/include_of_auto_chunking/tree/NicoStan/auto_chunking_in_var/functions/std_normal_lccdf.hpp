#pragma once
//// std_normal_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/std_normal_lccdf.hpp, its own lines and order for each row
//// (one_m_erf by its four ranges of y, LOG_HALF + log(one_m_erf), the row's rep_deriv), written into the store of the
//// evaluation made once instead of Stan's partials. The forward runs chunk by chunk, the chunk the calculator's
//// (chunk_size_of); the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/erf.hpp>
#include <stan/math/prim/fun/erfc.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (cut EX20: Task 20b streaming node of std_normal_lccdf over a pure-numbers held y, the WB1 form (weibull_lccdf.hpp):
////  3 scalar fields on Stan's arena, nothing of R. Y's partial, stock's partials<0>[n] -= rep_deriv, rep_deriv = y_dbl >
////  8.25 ? INFTY : SQRT_TWO_OVER_SQRT_PI * exp(-scaled_y * scaled_y) / one_m_erf (prim/prob/std_normal_lccdf.hpp),
////  worked out again in the reverse row by row)
class node_of_streamed_std_normal_lccdf final : public stan::math::vari {

public:
      const long y_place_;
      const long R_;
      const long rows_of_a_chunk_;

      node_of_streamed_std_normal_lccdf(const double value,
                                        const long y_place,
                                        const long R,
                                        const long rows_of_a_chunk)
          : stan::math::vari(value),
            y_place_(y_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            stream_pure_numbers_held_reverse(y_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   (void)b;
                                                   for (long k = 0; k < m; k++) {
                                                         const double y_dbl = vals[k];
                                                         const double scaled_y = y_dbl * stan::math::INV_SQRT_TWO;
                                                         double one_m_erf;
                                                         if (y_dbl < -37.5) {
                                                               one_m_erf = 2.0;
                                                         } else if (y_dbl < -5.0) {
                                                               one_m_erf = 2.0 - stan::math::erfc(-scaled_y);
                                                         } else if (y_dbl > 8.25) {
                                                               one_m_erf = 0.0;
                                                         } else {
                                                               one_m_erf = 1.0 - stan::math::erf(scaled_y);
                                                         }
                                                         const double rep_deriv
                                                             = y_dbl > 8.25 ? stan::math::INFTY : stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-scaled_y * scaled_y) / one_m_erf;
                                                         adjs[k] = seed * (-rep_deriv);
                                                   }
                                             });

      }

};

template <typename T_y>
stan::return_type_t<T_y> std_normal_lccdf_by_chunks(const T_y& y) {

      using stan::math::erf;
      using stan::math::erfc;
      static constexpr const char* function = "std_normal_lccdf";
      const long R = static_cast<long>(stan::math::size(y));
      //// (cut EX20: Task 20b streaming when y is a pure-numbers held DAG; any other y, or a stream the helper does not
      ////  take, takes the path below)
      if constexpr (std::is_same<std::decay_t<T_y>, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
            long held_place = -1;
            if (R > 0 && can_stream_pure_numbers_held_operand(y, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  double lccdf = 0.0;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             (void)b;
                                                             //// (guard 3: Stan's check on the chunk; a chunk out of bounds is not computed)
                                                             if (!has_bad_y) {
                                                                   for (long k = 0; k < c; k++) {
                                                                         if (std::isnan(vals[k])) {
                                                                               has_bad_y = true;
                                                                               first_bad_y = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             if (has_bad_y) return;
                                                             //// (stock's loop, row after row in its order)
                                                             for (long k = 0; k < c; k++) {
                                                                   const double y_dbl = vals[k];
                                                                   const double scaled_y = y_dbl * stan::math::INV_SQRT_TWO;
                                                                   double one_m_erf;
                                                                   if (y_dbl < -37.5) {
                                                                         one_m_erf = 2.0;
                                                                   } else if (y_dbl < -5.0) {
                                                                         one_m_erf = 2.0 - stan::math::erfc(-scaled_y);
                                                                   } else if (y_dbl > 8.25) {
                                                                         one_m_erf = 0.0;
                                                                   } else {
                                                                         one_m_erf = 1.0 - stan::math::erf(scaled_y);
                                                                   }
                                                                   lccdf += stan::math::LOG_HALF + std::log(one_m_erf);
                                                             }
                                                       })) {
                        //// (guard 3: Stan's check: y not NaN)
                        if (has_bad_y) stan::math::check_not_nan(function, "Random variable", first_bad_y);
                        return stan::math::var(new node_of_streamed_std_normal_lccdf(lccdf, held_place, R, stream_chunk));
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>());
      //// (kind 3 for a column of vars when the partials room of N would exceed a chunk: the reverse works the chunk's
      ////  partials out again from the values and nothing N-sized is written; as std_normal_lpdf.hpp :22-29)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value);
      const int kind_of_the_partials = 0;
      //// (operand 0: y)
      operand_run_by_chunks o[1] = {operand_of(y, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      double lccdf(0.0);
      bool every_row_checks = true;
      //// (cut FWP1-FW, normal_lccdf.hpp's element form: y the one column of vars, when it can take its partials in the
      ////  forward (the operand's own test): each row's partial goes into the block's gradient in the forward, the
      ////  chunk's rows assigned where first written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      if constexpr (y_has_vars) {
            if (y_o.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &y_o;
                  y_o.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      double* const gradient_of_the_column = column_added_in_the_forward != nullptr ? column_added_in_the_forward->block_gradient : nullptr;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            //// (cut FWP1-FW: the rows assigned where first written in the gradient, else zeroed by the same call and added)
            const bool the_rows_are_assigned = gradient_of_the_column != nullptr && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(stan::math::internal::nicostan_nuisance_block_of_this_chain(), gradient_of_the_column + s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_dbl = y_o.value(i);
                  //// (Stan's check: y not nan; a row that fails it is not run, and Stan's own check throws after the
                  ////  chunks)
                  if (std::isnan(y_dbl)) {
                        every_row_checks = false;
                        //// (cut FWP1-FW: a row skipped in an assigned chunk is written 0, as the zeroing would have left it)
                        if (the_rows_are_assigned) gradient_of_the_column[i] = 0.0;
                        continue;
                  }
                  const double scaled_y = y_dbl * stan::math::INV_SQRT_TWO;

                  double one_m_erf;
                  if (y_dbl < -37.5) {
                        one_m_erf = 2.0;
                  } else if (y_dbl < -5.0) {
                        one_m_erf = 2.0 - erfc(-scaled_y);
                  } else if (y_dbl > 8.25) {
                        one_m_erf = 0.0;
                  } else {
                        one_m_erf = 1.0 - erf(scaled_y);
                  }

                  lccdf += stan::math::LOG_HALF + std::log(one_m_erf);

                  //// (Stan's partial, only when y takes its partial here: a column of kind 3 takes it in the reverse,
                  ////  from the lines below)
                  if (y_takes_it_here || gradient_of_the_column != nullptr) {
                        const double rep_deriv
                            = y_dbl > 8.25 ? stan::math::INFTY
                                           : stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-scaled_y * scaled_y) / one_m_erf;
                        if (y_takes_it_here) y_o.take_the_partial(i, -rep_deriv);
                        //// (cut FWP1-FW: y's own partial of the row into the block's gradient, Stan's line above)
                        if (gradient_of_the_column != nullptr) {
                              if (the_rows_are_assigned) gradient_of_the_column[i] = -rep_deriv; else gradient_of_the_column[i] -= rep_deriv;
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own check on the whole operand throws Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partial of std_normal_lccdf, as the element loop above takes it (prim/prob/std_normal_lccdf.hpp
            ////  :45-66): scaled_y = y / sqrt 2, one_m_erf by its four ranges, -rep_deriv with rep_deriv = sqrt(2 / pi)
            ////  exp(-scaled_y^2) / one_m_erf (infinity past 8.25); y's values from its own record, nothing captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  double* const y_room = rooms[0];
                  if (y_room == nullptr) return;
                  for (long i = s; i < s + m; i++) {
                        const double y_dbl = y_r.value(i);
                        const double scaled_y = y_dbl * stan::math::INV_SQRT_TWO;
                        double one_m_erf;
                        if (y_dbl < -37.5) {
                              one_m_erf = 2.0;
                        } else if (y_dbl < -5.0) {
                              one_m_erf = 2.0 - stan::math::erfc(-scaled_y);
                        } else if (y_dbl > 8.25) {
                              one_m_erf = 0.0;
                        } else {
                              one_m_erf = 1.0 - stan::math::erf(scaled_y);
                        }
                        const double rep_deriv
                            = y_dbl > 8.25 ? stan::math::INFTY
                                           : stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-scaled_y * scaled_y) / one_m_erf;
                        y_room[i - s] = -rep_deriv;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<1, partial_lines_of_every_column_at_once<decltype(lines)>>(lccdf, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(lccdf, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
