#pragma once
//// neg_binomial_2_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/neg_binomial_2_lpmf.hpp, term for term and in its order (log_phi,
//// mu + phi and its log, n + phi; binomial_coefficient_log(n + phi - 1, n), multiply_log(n, mu), -phi log1p(mu / phi)
//// - n log(mu + phi); the partials of mu and phi), written into the store of the evaluation made once instead of the
//// VectorBuilders Stan makes. The counts n are read in place as data. The forward runs the value and each row's
//// partials chunk by chunk (the calculator's chunk length); the one node's reverse adds the adjoint times the partials
//// chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_n, typename T_location, typename T_precision>
stan::return_type_t<T_location, T_precision> neg_binomial_2_lpmf_by_chunks(const T_n& n,
                                                                           const T_location& mu,
                                                                           const T_precision& phi) {

      using stan::math::include_summand;
      static constexpr const char* function = "neg_binomial_2_lpmf";
      stan::math::check_consistent_sizes(function, "Failures variable", n, "Location parameter", mu,
                                         "Precision parameter", phi);
      const long R = static_cast<long>(stan::math::max_size(n, mu, phi));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_location>() + bytes_of_a_row_of<T_precision>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as poisson_log_lpmf.hpp :26-36)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_location>() + bytes_of_a_row_of<T_precision>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_location>>::value && !stan::is_constant_all<T_location>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_precision>>::value && !stan::is_constant_all<T_precision>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_location>() + number_column_copied_under_kind_3<T_precision>();
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (the counts, read in place; operands 0, 1: mu, phi)
      stan::scalar_seq_view<T_n> n_vec(n);
      operand_run_by_chunks o[2] = {operand_of(mu, R, kind_of_the_partials), operand_of(phi, R, kind_of_the_partials)};
      operand_run_by_chunks& mu_o = o[0];
      operand_run_by_chunks& phi_o = o[1];
      constexpr bool mu_has_vars = !stan::is_constant_all<T_location>::value;
      constexpr bool phi_has_vars = !stan::is_constant_all<T_precision>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      const bool phi_takes_it_here = phi_has_vars && !(phi_o.is_a_column && phi_o.kind_of_the_partial == 3);
      //// (Stan's VectorBuilders log_phi, mu_plus_phi, log_mu_plus_phi and n_plus_phi are as long as their
      ////  operands: the terms of scalar operands are worked out once, here, before the chunks, as stock does; a
      ////  column's stay in their row)
      constexpr bool n_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_n>>::value;
      constexpr bool mu_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_location>>::value;
      constexpr bool phi_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_precision>>::value;
      constexpr bool mu_phi_are_scalars = mu_is_a_scalar && phi_is_a_scalar;
      constexpr bool n_phi_are_scalars = n_is_a_scalar && phi_is_a_scalar;
      const double log_phi_of_a_scalar = phi_is_a_scalar ? std::log(phi_o.number) : 0.0;
      const double mu_plus_phi_of_two_scalars = mu_phi_are_scalars ? mu_o.number + phi_o.number : 0.0;
      const double log_mu_plus_phi_of_two_scalars
          = mu_phi_are_scalars ? std::log(mu_plus_phi_of_two_scalars) : 0.0;
      const double n_plus_phi_of_two_scalars = n_phi_are_scalars ? n_vec[0] + phi_o.number : 0.0;
      double logp = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1-FW, normal_lccdf.hpp's element form: one column of vars that can take its partials in the forward
      ////  (the operand's own test): each row's partial goes into the block's gradient in the forward, the chunk's rows
      ////  assigned where first written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(mu_has_vars) + static_cast<int>(phi_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& the_column = mu_has_vars ? mu_o : phi_o;
            if (the_column.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &the_column;
                  the_column.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      double* const gradient_of_the_column = column_added_in_the_forward != nullptr ? column_added_in_the_forward->block_gradient : nullptr;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(mu_o, mu, s, c);
            fill_the_rows_of(phi_o, phi, s, c);
            //// (cut FWP1-FW: the rows assigned where first written in the gradient, else zeroed by the same call and added)
            const bool the_rows_are_assigned = gradient_of_the_column != nullptr && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(stan::math::internal::nicostan_nuisance_block_of_this_chain(), gradient_of_the_column + s, c);
            for (long i = s; i < s + c; i++) {
                  const int n_i = n_vec[i];
                  const double mu_val = mu_o.value(i);
                  const double phi_val = phi_o.value(i);
                  //// (Stan's checks: n nonnegative, mu and phi positive finite)
                  every_row_checks = every_row_checks && n_i >= 0 && std::isfinite(mu_val) && mu_val > 0
                      && std::isfinite(phi_val) && phi_val > 0;
                  //// (cut LP1 d: a row that fails Stan's checks takes no maths, so binomial_coefficient_log's and log1p's
                  ////  own checks never throw before Stan's checks below throw Stan's message)
                  if (!every_row_checks) continue;
                  // const double log_phi = std::log(phi_val);
                  // const double mu_plus_phi = mu_val + phi_val;
                  // const double log_mu_plus_phi = std::log(mu_plus_phi);
                  // const double n_plus_phi = n_i + phi_val;
                  const double log_phi = phi_is_a_scalar ? log_phi_of_a_scalar : std::log(phi_val);
                  const double mu_plus_phi = mu_phi_are_scalars ? mu_plus_phi_of_two_scalars : mu_val + phi_val;
                  const double log_mu_plus_phi
                      = mu_phi_are_scalars ? log_mu_plus_phi_of_two_scalars : std::log(mu_plus_phi);
                  const double n_plus_phi = n_phi_are_scalars ? n_plus_phi_of_two_scalars : n_i + phi_val;
                  if constexpr (include_summand<propto, T_precision>::value) {
                        logp += stan::math::binomial_coefficient_log(n_plus_phi - 1, n_i);
                  }
                  if constexpr (include_summand<propto, T_location>::value) {
                        logp += stan::math::multiply_log(n_i, mu_val);
                  }
                  logp += -phi_val * (stan::math::log1p(mu_val / phi_val)) - n_i * log_mu_plus_phi;
                  //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in
                  ////  the reverse, from the lines below)
                  if (mu_takes_it_here) {
                        mu_o.take_the_partial(i, n_i / mu_val - (n_i + phi_val) / mu_plus_phi);
                  }
                  if (phi_takes_it_here) {
                        double log_term;
                        if (mu_val < phi_val) {
                              log_term = stan::math::log1p(-mu_val / mu_plus_phi);
                        } else {
                              log_term = log_phi - log_mu_plus_phi;
                        }
                        phi_o.take_the_partial(i, (mu_val - n_i) / mu_plus_phi + log_term
                                                      - stan::math::digamma(phi_val)
                                                      + stan::math::digamma(n_plus_phi));
                  }
                  //// (cut FWP1-FW: the one column's own partial of the row into the block's gradient, Stan's lines above)
                  if (gradient_of_the_column != nullptr) {
                        double partial_of_the_row;
                        if (column_added_in_the_forward == &mu_o) {
                              partial_of_the_row = n_i / mu_val - (n_i + phi_val) / mu_plus_phi;
                        } else {
                              double log_term;
                              if (mu_val < phi_val) {
                                    log_term = stan::math::log1p(-mu_val / mu_plus_phi);
                              } else {
                                    log_term = log_phi - log_mu_plus_phi;
                              }
                              partial_of_the_row = (mu_val - n_i) / mu_plus_phi + log_term - stan::math::digamma(phi_val)
                                                   + stan::math::digamma(n_plus_phi);
                        }
                        if (the_rows_are_assigned) gradient_of_the_column[i] = partial_of_the_row; else gradient_of_the_column[i] += partial_of_the_row;
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Failures variable", n);
            stan::math::check_positive_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Precision parameter", stan::math::value_of(phi));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of neg_binomial_2_lpmf, as the element loop above takes them
            ////  (prim/prob/neg_binomial_2_lpmf.hpp :101-113): n / mu - (n + phi) / (mu + phi) for mu, (mu - n) / (mu + phi) +
            ////  log_term - digamma(phi) + digamma(n + phi) for phi, log_term log1p(-mu / (mu + phi)) below phi, else log(phi) -
            ////  log(mu + phi); the counts read where they are, one pointer and one number held, as poisson_log_lpmf.hpp
            ////  :166-200; the operands' values from their own records)
            constexpr bool n_is_a_column = !stan::is_stan_scalar<std::decay_t<T_n>>::value;
            const int* const n_data = [&]() -> const int* {
                  if constexpr (n_is_a_column) {
                        return n.data();
                  } else {
                        return nullptr;
                  }
            }();
            const int n_one = [&]() -> int {
                  if constexpr (n_is_a_column) {
                        return 0;
                  } else {
                        return static_cast<int>(n);
                  }
            }();
            const auto lines = [n_data, n_one](const operand_run_by_chunks* operands,
                                               const long s,
                                               const long m,
                                               double* const* rooms) {

                  const operand_run_by_chunks& mu_r = operands[0];
                  const operand_run_by_chunks& phi_r = operands[1];
                  double* const mu_room = rooms[0];
                  double* const phi_room = rooms[1];
                  //// (cut EX4e: a scalar phi's log, and log(mu + phi) when both are one value, once, as stock's log_phi
                  ////  sized to phi and log_mu_plus_phi sized to max(mu, phi), prim/prob/neg_binomial_2_lpmf.hpp :69-81;
                  ////  digamma(phi_val) stays per row, as stock :112 takes it per element)
                  const bool mu_plus_phi_is_one_value = !mu_r.is_a_column && !phi_r.is_a_column;
                  const double log_phi_of_a_scalar
                      = (phi_room != nullptr && !phi_r.is_a_column) ? std::log(phi_r.value(s)) : 0.0;
                  const double log_mu_plus_phi_of_scalars
                      = (phi_room != nullptr && mu_plus_phi_is_one_value) ? std::log(mu_r.value(s) + phi_r.value(s)) : 0.0;
                  for (long i = s; i < s + m; i++) {
                        const double n_i = static_cast<double>(n_data != nullptr ? n_data[i] : n_one);
                        const double mu_val = mu_r.value(i);
                        const double phi_val = phi_r.value(i);
                        const double mu_plus_phi = mu_val + phi_val;
                        if (mu_room != nullptr) mu_room[i - s] = n_i / mu_val - (n_i + phi_val) / mu_plus_phi;
                        if (phi_room != nullptr) {
                              // const double log_term = mu_val < phi_val ? stan::math::log1p(-mu_val / mu_plus_phi)
                              //                                          : std::log(phi_val) - std::log(mu_plus_phi);
                              const double log_term
                                  = mu_val < phi_val
                                        ? stan::math::log1p(-mu_val / mu_plus_phi)
                                        : (phi_r.is_a_column ? std::log(phi_val) : log_phi_of_a_scalar)
                                              - (mu_plus_phi_is_one_value ? log_mu_plus_phi_of_scalars : std::log(mu_plus_phi));
                              phi_room[i - s] = (mu_val - n_i) / mu_plus_phi + log_term - stan::math::digamma(phi_val)
                                                + stan::math::digamma(n_i + phi_val);
                        }
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<2, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
