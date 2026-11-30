#pragma once
//// logistic_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/logistic_lcdf.hpp, term for term and in its order, written into the store of
//// the evaluation made once instead of the containers Stan makes. The forward runs the value (a sum over the rows) and
//// each row's partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk.
//// Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/logistic_lcdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> logistic_lcdf_by_chunks(const T_y& y,
                                                                 const T_loc& mu,
                                                                 const T_scale& sigma) {

      using stan::math::inv_logit;
      using std::exp;
      using std::log;
      static constexpr const char* function = "logistic_lcdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale parameter",
                                         sigma);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>()
          + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_loc>()
                                         + number_column_copied_under_kind_3<T_scale>();
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2: y, mu, sigma)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(mu, R, kind_of_the_partials), operand_of(sigma, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& sigma_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      const bool sigma_takes_it_here = sigma_has_vars && !(sigma_o.is_a_column && sigma_o.kind_of_the_partial == 3);
      double P = 0.0;
      bool every_row_checks = true;
      bool a_y_is_negative_infinity = false;
      //// (cut FWP1-FW, normal_lcdf.hpp's element form: one column of vars that can take its partials in the forward
      ////  (the operand's own test): each row's partial goes into the block's gradient in the forward, the chunk's rows
      ////  assigned where first written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(mu_has_vars) + static_cast<int>(sigma_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (mu_has_vars ? mu_o : sigma_o);
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      double* const gradient_of_the_column = column_added_in_the_forward != nullptr ? column_added_in_the_forward->block_gradient : nullptr;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            //// (cut FWP1-FW: the rows assigned where first written in the gradient, else zeroed by the same call and added)
            const bool the_rows_are_assigned = gradient_of_the_column != nullptr && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(stan::math::internal::nicostan_nuisance_block_of_this_chain(), gradient_of_the_column + s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_dbl = y_o.value(i);
                  const double mu_dbl = mu_o.value(i);
                  const double sigma_dbl = sigma_o.value(i);
                  //// (Stan's checks: y not NaN; mu finite; sigma positive finite; then any y of NEGATIVE_INFTY
                  ////  returns NEGATIVE_INFTY)
                  const bool row_checks = !std::isnan(y_dbl) && std::isfinite(mu_dbl) && std::isfinite(sigma_dbl)
                      && sigma_dbl > 0;
                  every_row_checks = every_row_checks && row_checks;
                  a_y_is_negative_infinity = a_y_is_negative_infinity || y_dbl == stan::math::NEGATIVE_INFTY;
                  //// (Stan: a y of INFTY is skipped, its partials 0; a row that fails, or a y of NEGATIVE_INFTY, ends
                  ////  the call below)
                  if (!row_checks || y_dbl == stan::math::NEGATIVE_INFTY || y_dbl == stan::math::INFTY) {
                        if (y_takes_it_here) y_o.take_the_partial(i, 0.0);
                        if (mu_takes_it_here) mu_o.take_the_partial(i, 0.0);
                        if (sigma_takes_it_here) sigma_o.take_the_partial(i, 0.0);
                        //// (cut FWP1-FW: a row skipped in an assigned chunk is written 0, as the zeroing would have left it)
                        if (the_rows_are_assigned) gradient_of_the_column[i] = 0.0;
                        continue;
                  }
                  const double sigma_inv_vec = 1.0 / sigma_dbl;
                  const double Pn = inv_logit((y_dbl - mu_dbl) * sigma_inv_vec);
                  P += log(Pn);
                  //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in
                  ////  the reverse, from the lines below; and for the one column the forward adds)
                  if (y_takes_it_here || mu_takes_it_here || sigma_takes_it_here || gradient_of_the_column != nullptr) {
                        //// (Stan's exp(logistic_lpdf(y_dbl, mu_dbl, sigma_dbl)), the same value each time Stan
                        ////  writes it)
                        const double density = exp(stan::math::logistic_lpdf(y_dbl, mu_dbl, sigma_dbl));
                        if (y_takes_it_here) y_o.take_the_partial(i, density / Pn);
                        if (mu_takes_it_here) mu_o.take_the_partial(i, -density / Pn);
                        if (sigma_takes_it_here) {
                              sigma_o.take_the_partial(i, -(y_dbl - mu_dbl) * sigma_inv_vec * density / Pn);
                        }
                        //// (cut FWP1-FW: the one column's own partial of the row into the block's gradient, Stan's lines above)
                        if (gradient_of_the_column != nullptr) {
                              const double partial_of_the_row = column_added_in_the_forward == &y_o ? density / Pn
                                                                : column_added_in_the_forward == &mu_o ? -density / Pn
                                                                : -(y_dbl - mu_dbl) * sigma_inv_vec * density / Pn;
                              if (the_rows_are_assigned) gradient_of_the_column[i] = partial_of_the_row; else gradient_of_the_column[i] += partial_of_the_row;
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      if (a_y_is_negative_infinity) {
            //// (cut FWP1-FW: the NEGATIVE_INFTY return makes no node, so the one column's partials the forward put into
            ////  the block's gradient are taken back, chunk by chunk, as lognormal_lpdf.hpp's take-back: each row the
            ////  forward did not skip worked out again as the forward did and subtracted; an assigned row goes back to 0,
            ////  a row another writer had added into may differ in its last bit, harmless as a NEGATIVE_INFTY proposal is
            ////  rejected)
            if (gradient_of_the_column != nullptr) {
                  for (long s = 0; s < R; s += rows_of_a_chunk) {
                        const long n = std::min(R - s, rows_of_a_chunk);
                        fill_the_rows_of(y_o, y, s, n);
                        fill_the_rows_of(mu_o, mu, s, n);
                        fill_the_rows_of(sigma_o, sigma, s, n);
                        for (long i = s; i < s + n; i++) {
                              const double y_dbl = y_o.value(i);
                              const double mu_dbl = mu_o.value(i);
                              const double sigma_dbl = sigma_o.value(i);
                              const bool row_checks = !std::isnan(y_dbl) && std::isfinite(mu_dbl) && std::isfinite(sigma_dbl)
                                  && sigma_dbl > 0;
                              if (!row_checks || y_dbl == stan::math::NEGATIVE_INFTY || y_dbl == stan::math::INFTY) continue;
                              const double sigma_inv_vec = 1.0 / sigma_dbl;
                              const double Pn = inv_logit((y_dbl - mu_dbl) * sigma_inv_vec);
                              const double density = exp(stan::math::logistic_lpdf(y_dbl, mu_dbl, sigma_dbl));
                              const double partial_of_the_row = column_added_in_the_forward == &y_o ? density / Pn
                                                                : column_added_in_the_forward == &mu_o ? -density / Pn
                                                                : -(y_dbl - mu_dbl) * sigma_inv_vec * density / Pn;
                              gradient_of_the_column[i] -= partial_of_the_row;
                        }
                  }
            }
            return stan::math::var(stan::math::NEGATIVE_INFTY);
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of logistic_lcdf (prim/prob/logistic_lcdf.hpp :73-90), as the element loop above takes
            ////  them: 0 for a y of INFTY; else Pn = inv_logit((y - mu) / sigma), density = exp(logistic_lpdf(y, mu,
            ////  sigma)): density / Pn for y, -density / Pn for mu, -(y - mu) / sigma density / Pn for sigma; the operands'
            ////  values from their own records, nothing captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& sigma_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const mu_room = rooms[1];
                  double* const sigma_room = rooms[2];
                  for (long i = s; i < s + m; i++) {
                        const double y_dbl = y_r.value(i);
                        if (y_dbl == stan::math::INFTY) {
                              if (y_room != nullptr) y_room[i - s] = 0.0;
                              if (mu_room != nullptr) mu_room[i - s] = 0.0;
                              if (sigma_room != nullptr) sigma_room[i - s] = 0.0;
                              continue;
                        }
                        const double mu_dbl = mu_r.value(i);
                        const double sigma_dbl = sigma_r.value(i);
                        const double sigma_inv_vec = 1.0 / sigma_dbl;
                        const double Pn = stan::math::inv_logit((y_dbl - mu_dbl) * sigma_inv_vec);
                        const double density = std::exp(stan::math::logistic_lpdf(y_dbl, mu_dbl, sigma_dbl));
                        if (y_room != nullptr) y_room[i - s] = density / Pn;
                        if (mu_room != nullptr) mu_room[i - s] = -density / Pn;
                        if (sigma_room != nullptr) sigma_room[i - s] = -(y_dbl - mu_dbl) * sigma_inv_vec * density / Pn;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(P, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
