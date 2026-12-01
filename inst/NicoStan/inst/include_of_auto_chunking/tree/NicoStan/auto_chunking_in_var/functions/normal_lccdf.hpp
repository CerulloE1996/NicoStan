#pragma once
//// normal_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/normal_lccdf.hpp, term for term and in its order (scaled_diff, one_m_erf
//// by its four ranges, the sum ccdf_log, the row's rep_deriv_div_sigma and its partials), written into the store of
//// the evaluation made once instead of the containers Stan makes. The forward runs the value and each row's partials
//// chunk by chunk (the calculator's chunk length); the one node's reverse adds the adjoint times the partials chunk by
//// chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> normal_lccdf_by_chunks(const T_y& y,
                                                                const T_loc& mu,
                                                                const T_scale& sigma) {

      using stan::math::INFTY;
      using stan::math::INV_SQRT_TWO;
      using stan::math::LOG_HALF;
      using stan::math::SQRT_TWO;
      using stan::math::SQRT_TWO_OVER_SQRT_PI;
      static constexpr const char* function = "normal_lccdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu,
                                         "Scale parameter", sigma);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_loc>()
                                         + number_column_copied_under_kind_3<T_scale>();
      //// (kind 0 when columns_of_vars is 1: forward already has scaled_diff and one_m_erf in registers, so writing
      ////  8*R partials avoids re-reading y, mu, sigma and recomputing erf/erfc and exp in reverse; keep kind 3 when
      ////  two or more columns of vars would need 16*R or 24*R partial storage)
      const int kind_of_the_partials
          = columns_of_vars > 1 && columns_of_vars > columns_of_numbers
            && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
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
      const bool a_partial_is_taken_here = y_takes_it_here || mu_takes_it_here || sigma_takes_it_here;
      double ccdf_log = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1, normal_lpdf.hpp's form: one column of vars that can take its partials in the forward (the operand's
      ////  own test): they go into the block's gradient in the forward, chunk by chunk, its rows zeroed where first
      ////  written as every writer's are, then added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads
      ////  nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(mu_has_vars) + static_cast<int>(sigma_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (mu_has_vars ? mu_o : sigma_o);
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            const double* const y_chunk_ptr = [&]() -> const double* {
                  if constexpr (stan::is_stan_scalar<std::decay_t<T_y>>::value) {
                        return nullptr;
                  } else {
                        return y_o.is_a_column ? values_of_the_chunk(y_o, y, s, n).data() : nullptr;
                  }
            }();
            const double* const mu_chunk_ptr = [&]() -> const double* {
                  if constexpr (stan::is_stan_scalar<std::decay_t<T_loc>>::value) {
                        return nullptr;
                  } else {
                        return mu_o.is_a_column ? values_of_the_chunk(mu_o, mu, s, n).data() : nullptr;
                  }
            }();
            const double* const sigma_chunk_ptr = [&]() -> const double* {
                  if constexpr (stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
                        return nullptr;
                  } else {
                        return sigma_o.is_a_column ? values_of_the_chunk(sigma_o, sigma, s, n).data() : nullptr;
                  }
            }();
            //// (cut FWP1: the one column's place in the block's gradient, its rows of the chunk zeroed where first written)
            double* const gradient_of_the_column = column_added_in_the_forward != nullptr ? column_added_in_the_forward->block_gradient : nullptr;
            //// (cut FWP1-FW: the rows assigned where first written in the gradient, else zeroed by the same call and added)
            const bool the_rows_are_assigned = gradient_of_the_column != nullptr && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(stan::math::internal::nicostan_nuisance_block_of_this_chain(), gradient_of_the_column + s, n);
            for (long i = s; i < s + n; i++) {
                  const long j = i - s;
                  const double y_dbl = y_chunk_ptr != nullptr ? y_chunk_ptr[j] : y_o.number;
                  const double mu_dbl = mu_chunk_ptr != nullptr ? mu_chunk_ptr[j] : mu_o.number;
                  const double sigma_dbl = sigma_chunk_ptr != nullptr ? sigma_chunk_ptr[j] : sigma_o.number;
                  //// (Stan's checks: y not NaN, mu finite, sigma positive)
                  every_row_checks = every_row_checks && !std::isnan(y_dbl) && std::isfinite(mu_dbl) && sigma_dbl > 0;
                  const double scaled_diff = (y_dbl - mu_dbl) / (sigma_dbl * SQRT_TWO);
                  double one_m_erf;
                  if (scaled_diff < -37.5 * INV_SQRT_TWO) {
                        one_m_erf = 2.0;
                  } else if (scaled_diff < -5.0 * INV_SQRT_TWO) {
                        one_m_erf = 2.0 - stan::math::erfc(-scaled_diff);
                  } else if (scaled_diff > 8.25 * INV_SQRT_TWO) {
                        one_m_erf = 0.0;
                  } else {
                        one_m_erf = 1.0 - stan::math::erf(scaled_diff);
                  }
                  ccdf_log += LOG_HALF + std::log(one_m_erf);
                  //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in
                  ////  the reverse, from the lines below)
                  if (a_partial_is_taken_here) {
                        const double rep_deriv_div_sigma
                            = scaled_diff > 8.25 * INV_SQRT_TWO
                                  ? INFTY
                                  : SQRT_TWO_OVER_SQRT_PI * std::exp(-scaled_diff * scaled_diff) / one_m_erf / sigma_dbl;
                        if constexpr (y_has_vars) {
                              if (y_takes_it_here) y_o.take_the_partial(i, -rep_deriv_div_sigma);
                        }
                        if constexpr (mu_has_vars) {
                              if (mu_takes_it_here) mu_o.take_the_partial(i, rep_deriv_div_sigma);
                        }
                        if constexpr (sigma_has_vars) {
                              if (sigma_takes_it_here) sigma_o.take_the_partial(i, rep_deriv_div_sigma * scaled_diff * SQRT_TWO);
                        }
                  }
                  //// (cut FWP1: the one column's own partial of the element into the block's gradient, Stan's line above)
                  if (gradient_of_the_column != nullptr) {
                        const double rep_deriv_div_sigma = scaled_diff > 8.25 * INV_SQRT_TWO ? INFTY : SQRT_TWO_OVER_SQRT_PI * std::exp(-scaled_diff * scaled_diff) / one_m_erf / sigma_dbl;
                        if (column_added_in_the_forward == &mu_o) {
                              if (the_rows_are_assigned) gradient_of_the_column[i] = rep_deriv_div_sigma; else gradient_of_the_column[i] += rep_deriv_div_sigma;
                        } else if (column_added_in_the_forward == &y_o) {
                              if (the_rows_are_assigned) gradient_of_the_column[i] = -rep_deriv_div_sigma; else gradient_of_the_column[i] -= rep_deriv_div_sigma;
                        } else {
                              if (the_rows_are_assigned) gradient_of_the_column[i] = rep_deriv_div_sigma * scaled_diff * SQRT_TWO;
                              else gradient_of_the_column[i] += rep_deriv_div_sigma * scaled_diff * SQRT_TWO;
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive(function, "Scale parameter", stan::math::value_of(sigma));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of normal_lccdf, as the element loop above takes them (prim/prob/normal_lccdf.hpp
            ////  :62-91): scaled_diff = (y - mu) / (sigma sqrt 2), one_m_erf by its four ranges, rep_deriv_div_sigma =
            ////  sqrt(2 / pi) exp(-scaled_diff^2) / one_m_erf / sigma (infinity past 8.25 / sqrt 2): -rep_deriv_div_sigma
            ////  for y, rep_deriv_div_sigma for mu, rep_deriv_div_sigma scaled_diff sqrt 2 for sigma; the operands' values
            ////  from their own records, nothing captured)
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
                        const double sigma_dbl = sigma_r.value(i);
                        const double scaled_diff = (y_r.value(i) - mu_r.value(i)) / (sigma_dbl * stan::math::SQRT_TWO);
                        double one_m_erf;
                        if (scaled_diff < -37.5 * stan::math::INV_SQRT_TWO) {
                              one_m_erf = 2.0;
                        } else if (scaled_diff < -5.0 * stan::math::INV_SQRT_TWO) {
                              one_m_erf = 2.0 - stan::math::erfc(-scaled_diff);
                        } else if (scaled_diff > 8.25 * stan::math::INV_SQRT_TWO) {
                              one_m_erf = 0.0;
                        } else {
                              one_m_erf = 1.0 - stan::math::erf(scaled_diff);
                        }
                        const double rep_deriv_div_sigma
                            = scaled_diff > 8.25 * stan::math::INV_SQRT_TWO
                                  ? stan::math::INFTY
                                  : stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-scaled_diff * scaled_diff) / one_m_erf / sigma_dbl;
                        if (y_room != nullptr) y_room[i - s] = -rep_deriv_div_sigma;
                        if (mu_room != nullptr) mu_room[i - s] = rep_deriv_div_sigma;
                        if (sigma_room != nullptr) sigma_room[i - s] = rep_deriv_div_sigma * scaled_diff * stan::math::SQRT_TWO;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(ccdf_log, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(ccdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
