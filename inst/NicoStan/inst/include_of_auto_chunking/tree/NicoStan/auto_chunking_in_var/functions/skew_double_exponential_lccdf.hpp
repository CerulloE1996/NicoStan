#pragma once
//// skew_double_exponential_lccdf, chunk by chunk (the one density design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/prob/skew_double_exponential_lccdf.hpp,
//// line for line and in its order (expo, inv_exp_2_expo_tau, tau_m1_tau, rep_deriv, sig_deriv, skew_deriv, and the
//// log ccdf of each row), written into the store of the evaluation made once instead of the containers Stan makes.
//// The forward runs the value and each row's partials chunk by chunk; the one node's reverse adds the adjoint times
//// the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_loc, typename T_scale, typename T_skewness>
stan::return_type_t<T_y, T_loc, T_scale, T_skewness> skew_double_exponential_lccdf_by_chunks(
    const T_y& y, const T_loc& mu, const T_scale& sigma, const T_skewness& tau) {

      static constexpr const char* function = "skew_double_exponential_lccdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu,
                                         "Shape parameter", sigma, "Skewness parameter", tau);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma, tau));
      //// (cut MW3: the calculator's bytes of a row; before, chunk_size_of(R), kept)
      // const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(R);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>() + bytes_of_a_row_of<T_skewness>());
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>()
          + bytes_of_a_row_of<T_skewness>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_skewness>>::value && !stan::is_constant_all<T_skewness>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_skewness>>::value && stan::is_constant_all<T_skewness>::value);
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2, 3: y, mu, sigma, tau)
      operand_run_by_chunks o[4] = {operand_of(y, R, kind_of_the_partials), operand_of(mu, R, kind_of_the_partials), operand_of(sigma, R, kind_of_the_partials), operand_of(tau, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& sigma_o = o[2];
      operand_run_by_chunks& tau_o = o[3];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      constexpr bool tau_has_vars = !stan::is_constant_all<T_skewness>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      const bool sigma_takes_it_here = sigma_has_vars && !(sigma_o.is_a_column && sigma_o.kind_of_the_partial == 3);
      const bool tau_takes_it_here = tau_has_vars && !(tau_o.is_a_column && tau_o.kind_of_the_partial == 3);
      const bool a_partial_is_taken_here = y_takes_it_here || mu_takes_it_here || sigma_takes_it_here || tau_takes_it_here;
      double cdf_log = 0.0;
      bool every_row_checks = true;
      //// (stock's body is a loop of one element at a time (scalar_seq_view, its branches on y < mu): the element loop
      ////  is kept, as stock runs it; the terms of a scalar operand alone are worked out once, before the chunks: Stan's
      ////  inv_sigma_val = inv(sigma_val), made once before its loop, and of a scalar tau, tau_m1_tau, log1m(tau) and
      ////  1 / (tau - 1), the same numbers every row)
      constexpr bool sigma_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      constexpr bool tau_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_skewness>>::value;
      const double inv_sigma_of_a_scalar = sigma_is_a_scalar ? 1.0 / sigma_o.number : 0.0;
      const double tau_m1_tau_of_a_scalar = tau_is_a_scalar ? (tau_o.number - 1.0) * tau_o.number : 0.0;
      const double log1m_tau_of_a_scalar = tau_is_a_scalar ? std::log1p(-tau_o.number) : 0.0;
      const double inv_tau_m1_of_a_scalar = tau_is_a_scalar ? 1.0 / (tau_o.number - 1.0) : 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            fill_the_rows_of(tau_o, tau, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_dbl = y_o.value(i);
                  const double mu_dbl = mu_o.value(i);
                  const double sigma_dbl = sigma_o.value(i);
                  const double tau_dbl = tau_o.value(i);
                  //// (Stan's checks: y not NaN; mu finite; sigma positive finite; tau in [0, 1])
                  every_row_checks = every_row_checks && !std::isnan(y_dbl) && std::isfinite(mu_dbl)
                      && std::isfinite(sigma_dbl) && sigma_dbl > 0 && tau_dbl >= 0 && tau_dbl <= 1;
                  // const double inv_sigma = 1.0 / sigma_dbl;
                  const double inv_sigma = sigma_is_a_scalar ? inv_sigma_of_a_scalar : 1.0 / sigma_dbl;
                  const double y_m_mu = y_dbl - mu_dbl;
                  //// (Stan's sign and step: sign 0, -1 or 1; step(x) 0 below 0, else 1)
                  const double diff_sign = (y_m_mu == 0) ? 0.0 : (y_m_mu < 0 ? -1.0 : 1.0);
                  const double diff_sign_smaller_0 = (-diff_sign < 0.0) ? 0.0 : 1.0;
                  const double abs_diff_y_mu_over_sigma = std::fabs(y_m_mu) * inv_sigma;
                  const double expo = (diff_sign_smaller_0 + diff_sign * tau_dbl) * abs_diff_y_mu_over_sigma;
                  //// (Stan's log1m(x), its value log1p(-x), not throwing before Stan's checks do)
                  if (y_dbl <= mu_dbl) {
                        cdf_log += std::log1p(-(tau_dbl * std::exp(-2.0 * expo)));
                  } else {
                        // cdf_log += std::log1p(-tau_dbl) - 2.0 * expo;
                        cdf_log += (tau_is_a_scalar ? log1m_tau_of_a_scalar : std::log1p(-tau_dbl)) - 2.0 * expo;
                  }
                  //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in
                  ////  the reverse, from the lines below)
                  if (a_partial_is_taken_here) {
                        const double inv_exp_2_expo_tau = 1.0 / (std::exp(2.0 * (tau_dbl - 1.0) * y_m_mu * inv_sigma) - tau_dbl);
                        // const double tau_m1_tau = (tau_dbl - 1.0) * tau_dbl;
                        const double tau_m1_tau = tau_is_a_scalar ? tau_m1_tau_of_a_scalar : (tau_dbl - 1.0) * tau_dbl;
                        const double rep_deriv = y_dbl < mu_dbl ? 2.0 * tau_m1_tau * inv_sigma * inv_exp_2_expo_tau
                                                                : -2.0 * inv_sigma * tau_dbl;
                        const double sig_deriv = y_dbl < mu_dbl ? -2.0 * tau_m1_tau * y_m_mu * inv_sigma * inv_sigma * inv_exp_2_expo_tau
                                                                : 2.0 * inv_sigma * expo;
                        const double skew_deriv = y_dbl < mu_dbl ? -(sigma_dbl + 2.0 * tau_dbl * y_m_mu * diff_sign) * inv_sigma * inv_exp_2_expo_tau
                                                                 : (tau_is_a_scalar ? inv_tau_m1_of_a_scalar : 1.0 / (tau_dbl - 1.0)) - 2.0 * inv_sigma * y_m_mu;
                        if constexpr (y_has_vars) {
                              if (y_takes_it_here) y_o.take_the_partial(i, rep_deriv);
                        }
                        if constexpr (mu_has_vars) {
                              if (mu_takes_it_here) mu_o.take_the_partial(i, -rep_deriv);
                        }
                        if constexpr (sigma_has_vars) {
                              if (sigma_takes_it_here) sigma_o.take_the_partial(i, sig_deriv);
                        }
                        if constexpr (tau_has_vars) {
                              if (tau_takes_it_here) tau_o.take_the_partial(i, skew_deriv);
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
            stan::math::check_bounded(function, "Skewness parameter", stan::math::value_of(tau), 0.0, 1.0);
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of skew_double_exponential_lccdf, as the element loop above takes them
            ////  (prim/prob/skew_double_exponential_lccdf.hpp :85-125): rep_deriv for y, -rep_deriv for mu, sig_deriv for
            ////  sigma, skew_deriv for tau, each on Stan's branch y < mu; the operands' values from their own records,
            ////  nothing captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& sigma_r = operands[2];
                  const operand_run_by_chunks& tau_r = operands[3];
                  double* const y_room = rooms[0];
                  double* const mu_room = rooms[1];
                  double* const sigma_room = rooms[2];
                  double* const tau_room = rooms[3];
                  for (long i = s; i < s + m; i++) {
                        const double y_dbl = y_r.value(i);
                        const double mu_dbl = mu_r.value(i);
                        const double sigma_dbl = sigma_r.value(i);
                        const double tau_dbl = tau_r.value(i);
                        const double inv_sigma = 1.0 / sigma_dbl;
                        const double y_m_mu = y_dbl - mu_dbl;
                        const double diff_sign = (y_m_mu == 0) ? 0.0 : (y_m_mu < 0 ? -1.0 : 1.0);
                        const double diff_sign_smaller_0 = (-diff_sign < 0.0) ? 0.0 : 1.0;
                        const double expo = (diff_sign_smaller_0 + diff_sign * tau_dbl) * std::fabs(y_m_mu) * inv_sigma;
                        const double inv_exp_2_expo_tau = 1.0 / (std::exp(2.0 * (tau_dbl - 1.0) * y_m_mu * inv_sigma) - tau_dbl);
                        const double tau_m1_tau = (tau_dbl - 1.0) * tau_dbl;
                        const double rep_deriv = y_dbl < mu_dbl ? 2.0 * tau_m1_tau * inv_sigma * inv_exp_2_expo_tau : -2.0 * inv_sigma * tau_dbl;
                        if (y_room != nullptr) y_room[i - s] = rep_deriv;
                        if (mu_room != nullptr) mu_room[i - s] = -rep_deriv;
                        if (sigma_room != nullptr) sigma_room[i - s] = y_dbl < mu_dbl ? -2.0 * tau_m1_tau * y_m_mu * inv_sigma * inv_sigma * inv_exp_2_expo_tau : 2.0 * inv_sigma * expo;
                        if (tau_room != nullptr) tau_room[i - s] = y_dbl < mu_dbl ? -(sigma_dbl + 2.0 * tau_dbl * y_m_mu * diff_sign) * inv_sigma * inv_exp_2_expo_tau : 1.0 / (tau_dbl - 1.0) - 2.0 * inv_sigma * y_m_mu;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<4, partial_lines_of_every_column_at_once<decltype(lines)>>(cdf_log, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(cdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
