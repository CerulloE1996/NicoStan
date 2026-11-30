#pragma once
//// logistic_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/logistic_lccdf.hpp, term for term and in its order, written into the store
//// of the evaluation made once instead of the containers Stan makes. The forward runs the value (a sum over the rows)
//// and each row's partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk.
//// Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/logistic_lccdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> logistic_lccdf_by_chunks(const T_y& y,
                                                                  const T_loc& mu,
                                                                  const T_scale& sigma) {

      using stan::math::inv_logit;
      using std::exp;
      using std::log;
      static constexpr const char* function = "logistic_lccdf";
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
      //// (Stan returns negative infinity at the first y of INFTY, with the partials of the rows before it: the rows
      ////  from it on take partials 0)
      bool stopped_at_an_infinite_y = false;
      //// (the row of that first y of INFTY, one number: the reverse of a kind-3 column gives 0 from it on, as stock)
      long first_row_of_an_infinite_y = R;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_dbl = y_o.value(i);
                  const double mu_dbl = mu_o.value(i);
                  const double sigma_dbl = sigma_o.value(i);
                  //// (Stan's checks: y not NaN; mu finite; sigma positive finite; then any y of NEGATIVE_INFTY
                  ////  returns 0)
                  const bool row_checks = !std::isnan(y_dbl) && std::isfinite(mu_dbl) && std::isfinite(sigma_dbl)
                      && sigma_dbl > 0;
                  every_row_checks = every_row_checks && row_checks;
                  a_y_is_negative_infinity = a_y_is_negative_infinity || y_dbl == stan::math::NEGATIVE_INFTY;
                  if (row_checks && y_dbl == stan::math::INFTY && !stopped_at_an_infinite_y) {
                        stopped_at_an_infinite_y = true;
                        first_row_of_an_infinite_y = i;
                  }
                  if (!row_checks || y_dbl == stan::math::NEGATIVE_INFTY || stopped_at_an_infinite_y) {
                        if (y_takes_it_here) y_o.take_the_partial(i, 0.0);
                        if (mu_takes_it_here) mu_o.take_the_partial(i, 0.0);
                        if (sigma_takes_it_here) sigma_o.take_the_partial(i, 0.0);
                        continue;
                  }
                  const double sigma_inv_vec = 1.0 / sigma_dbl;
                  const double Pn = 1.0 - inv_logit((y_dbl - mu_dbl) * sigma_inv_vec);
                  P += log(Pn);
                  //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in
                  ////  the reverse, from the lines below)
                  if (y_takes_it_here || mu_takes_it_here || sigma_takes_it_here) {
                        //// (Stan's exp(logistic_lpdf(y_dbl, mu_dbl, sigma_dbl)), the same value each time Stan
                        ////  writes it; Stan's partials -= ...)
                        const double density = exp(stan::math::logistic_lpdf(y_dbl, mu_dbl, sigma_dbl));
                        if (y_takes_it_here) y_o.take_the_partial(i, -(density / Pn));
                        if (mu_takes_it_here) mu_o.take_the_partial(i, -(-density / Pn));
                        if (sigma_takes_it_here) {
                              sigma_o.take_the_partial(i, -(-(y_dbl - mu_dbl) * sigma_inv_vec * density / Pn));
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
            return stan::math::var(0.0);
      }
      //// (Stan's value: negative infinity at the first y of INFTY, with the partials of the rows before it)
      const double value_of_the_call = stopped_at_an_infinite_y ? stan::math::negative_infinity() : P;
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of logistic_lccdf (prim/prob/logistic_lccdf.hpp :58-94), as the element loop above takes
            ////  them: 0 from the first y of INFTY on (its row held, one number); else Pn = 1 - inv_logit((y - mu) / sigma),
            ////  density = exp(logistic_lpdf(y, mu, sigma)): -density / Pn for y, density / Pn for mu, (y - mu) / sigma
            ////  density / Pn for sigma; the operands' values from their own records)
            const auto lines = [first_row_of_an_infinite_y](const operand_run_by_chunks* operands,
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
                        if (i >= first_row_of_an_infinite_y) {
                              if (y_room != nullptr) y_room[i - s] = 0.0;
                              if (mu_room != nullptr) mu_room[i - s] = 0.0;
                              if (sigma_room != nullptr) sigma_room[i - s] = 0.0;
                              continue;
                        }
                        const double y_dbl = y_r.value(i);
                        const double mu_dbl = mu_r.value(i);
                        const double sigma_dbl = sigma_r.value(i);
                        const double sigma_inv_vec = 1.0 / sigma_dbl;
                        const double Pn = 1.0 - stan::math::inv_logit((y_dbl - mu_dbl) * sigma_inv_vec);
                        const double density = std::exp(stan::math::logistic_lpdf(y_dbl, mu_dbl, sigma_dbl));
                        if (y_room != nullptr) y_room[i - s] = -(density / Pn);
                        if (mu_room != nullptr) mu_room[i - s] = -(-density / Pn);
                        if (sigma_room != nullptr) sigma_room[i - s] = -(-(y_dbl - mu_dbl) * sigma_inv_vec * density / Pn);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(value_of_the_call, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(value_of_the_call, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
