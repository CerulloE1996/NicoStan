#pragma once
//// skew_double_exponential_lpdf, chunk by chunk (the one density design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/prob/skew_double_exponential_lpdf.hpp, term
//// for term and in its order (diff_sign = sign(y - mu), diff_sign_smaller_0 = step(-diff_sign), expo =
//// (diff_sign_smaller_0 + diff_sign tau) |y - mu| / sigma; -2 sum(expo), N log 2, -log sigma, log tau + log1m tau; its
//// partials through deriv), written into the store of the evaluation made once instead of the containers Stan makes.
//// The forward runs the value and each row's partials chunk by chunk; the one node's reverse adds the adjoint times
//// the partials chunk by chunk. A scalar operand's logs are taken once, as Stan's broadcast takes them once. Nothing
//// bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/log1m.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_loc, typename T_scale, typename T_skewness>
stan::return_type_t<T_y, T_loc, T_scale, T_skewness> skew_double_exponential_lpdf_by_chunks(
    const T_y& y, const T_loc& mu, const T_scale& sigma, const T_skewness& tau) {

      using stan::math::include_summand;
      static constexpr const char* function = "skew_double_exponential_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu,
                                         "Shape parameter", sigma, "Skewness parameter", tau);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma, tau));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>() + bytes_of_a_row_of<T_skewness>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>()
                                      + bytes_of_a_row_of<T_skewness>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_skewness>>::value && !stan::is_constant_all<T_skewness>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_loc>()
                                         + number_column_copied_under_kind_3<T_scale>() + number_column_copied_under_kind_3<T_skewness>();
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
      constexpr bool constant_summand = include_summand<propto>::value;
      constexpr bool sigma_summand = include_summand<propto, T_scale>::value;
      constexpr bool tau_summand = include_summand<propto, T_skewness>::value;
      //// (the logs of a scalar operand, taken once: Stan takes them once and broadcasts them to every row)
      const double log_sigma_of_a_scalar = sigma_o.is_a_column ? 0.0 : std::log(sigma_o.number);
      const double log_tau_terms_of_a_scalar
          = tau_o.is_a_column ? 0.0 : std::log(tau_o.number) + std::log1p(-tau_o.number);
      double sum_of_expo = 0.0;
      double sum_of_log_sigma = 0.0;
      double sum_of_log_tau_terms = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1-FW, normal_lpdf.hpp's form: one column of vars that can take its partials in the forward (the
      ////  operand's own test): they go into the block's gradient in the forward, chunk by chunk, assigned where first
      ////  written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(mu_has_vars) + static_cast<int>(sigma_has_vars)
                                       + static_cast<int>(tau_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (mu_has_vars ? mu_o : (sigma_has_vars ? sigma_o : tau_o));
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      //// (Stan's own Eigen body of skew_double_exponential_lpdf on each chunk, term for term: inv_sigma = inv(sigma),
      ////  y_m_mu = y - mu, diff_sign = sign(y_m_mu), diff_sign_smaller_0 = step(-diff_sign), abs_diff_y_mu_over_sigma =
      ////  fabs(y_m_mu) inv_sigma, expo, the sums of expo, log(sigma) and log(tau) + log1m(tau) (a scalar's log once,
      ////  times N after the chunks, as Stan's sum(...) N / size), deriv and the partials; its to_ref intermediates held
      ////  in the one workspace of the chunks, taken once and reused for every chunk. Stan's sign, step and log1m are its
      ////  scalar functions on each element (Eigen's sign is the same (0 < x) - (x < 0)); Stan's fabs of an array is
      ////  Eigen's abs. A chunk that fails Stan's checks takes no maths, as Stan's checks throw first)
      const auto sign_of = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return static_cast<double>((0.0 < e) - (e < 0.0));
            } else {
                  return e.sign();
            }
      };
      const auto step_of = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return e < 0.0 ? 0.0 : 1.0;
            } else {
                  return 1.0 - (e < 0.0).template cast<double>();
            }
      };
      const auto abs_of = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return std::fabs(static_cast<double>(e));
            } else {
                  return e.abs();
            }
      };
      const auto log1m_of = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return stan::math::log1m(static_cast<double>(e));
            } else {
                  return e.unaryExpr([](const double x) { return stan::math::log1m(x); });
            }
      };
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_inv_sigma, w_y_m_mu, w_diff_sign, w_diff_sign_smaller_0, w_abs_diff_y_mu_over_sigma, w_expo,
          w_deriv;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            fill_the_rows_of(tau_o, tau, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, n);
            const auto tau_val = values_of_the_chunk(tau_o, tau, s, n);
            //// (Stan's checks: y not NaN; mu finite; sigma positive finite; tau in [0, 1])
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity))
                               && every_one_of((tau_val >= 0.0) && (tau_val <= 1.0));
            if (!every_row_checks) continue;
            const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, n);
            const auto y_m_mu = w_y_m_mu.hold(y_val - mu_val, n);
            const auto diff_sign = w_diff_sign.hold(sign_of(y_m_mu), n);
            const auto diff_sign_smaller_0 = w_diff_sign_smaller_0.hold(step_of(-diff_sign), n);
            const auto abs_diff_y_mu_over_sigma = w_abs_diff_y_mu_over_sigma.hold(abs_of(y_m_mu) * inv_sigma, n);
            const auto expo
                = w_expo.hold((diff_sign_smaller_0 + diff_sign * tau_val) * abs_diff_y_mu_over_sigma, n);
            sum_of_expo += sum_of_the_chunk(expo, n);
            if constexpr (sigma_summand) {
                  if (sigma_o.is_a_column) sum_of_log_sigma += sum_of_the_chunk(log_of(sigma_val), n);
            }
            if constexpr (tau_summand) {
                  if (tau_o.is_a_column) {
                        //// (cut SQ1: stock's sum(log(tau) + log1m(tau)) has no packets, one sequential redux through
                        ////  every chunk; before, sum_of_the_chunk, kept)
                        // sum_of_log_tau_terms += sum_of_the_chunk(log_of(tau_val) + log1m_of(tau_val), n);
                        add_the_sum_of_the_chunk(sum_of_log_tau_terms, log_of(tau_val) + log1m_of(tau_val), n);
                  }
            }
            //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in the
            ////  reverse, from the lines below)
            if (y_takes_it_here || mu_takes_it_here) {
                  const auto deriv
                      = w_deriv.hold(2.0 * (diff_sign_smaller_0 + diff_sign * tau_val) * diff_sign * inv_sigma, n);
                  if (y_takes_it_here) {
                        take_the_partials_of_the_chunk(y_o, s, n, -deriv);
                  }
                  if (mu_takes_it_here) {
                        take_the_partials_of_the_chunk(mu_o, s, n, deriv);
                  }
            }
            if (sigma_takes_it_here) {
                  take_the_partials_of_the_chunk(sigma_o, s, n, -inv_sigma + 2.0 * expo * inv_sigma);
            }
            if (tau_takes_it_here) {
                  take_the_partials_of_the_chunk(tau_o, s, n,
                                                 1.0 / tau_val - 1.0 / (1.0 - tau_val)
                                                     + (-1.0 * diff_sign) * 2.0 * abs_diff_y_mu_over_sigma);
            }
            //// (cut FWP1-FW: the one column's own partials of the chunk into the block's gradient, Stan's -deriv for y,
            ////  deriv for mu, -inv_sigma + 2 expo inv_sigma for sigma, and tau's line above)
            if (column_added_in_the_forward == &y_o || column_added_in_the_forward == &mu_o) {
                  const auto deriv = w_deriv.hold(2.0 * (diff_sign_smaller_0 + diff_sign * tau_val) * diff_sign * inv_sigma, n);
                  if (column_added_in_the_forward == &y_o) {
                        y_o.add_the_partials_of_the_rows(s, n, -deriv);
                  } else {
                        mu_o.add_the_partials_of_the_rows(s, n, deriv);
                  }
            } else if (column_added_in_the_forward == &sigma_o) {
                  sigma_o.add_the_partials_of_the_rows(s, n, -inv_sigma + 2.0 * expo * inv_sigma);
            } else if (column_added_in_the_forward == &tau_o) {
                  tau_o.add_the_partials_of_the_rows(s, n, 1.0 / tau_val - 1.0 / (1.0 - tau_val)
                                                               + (-1.0 * diff_sign) * 2.0 * abs_diff_y_mu_over_sigma);
            }
      }
      //// (a scalar sigma's or tau's logs, taken once before the chunks, times N, as Stan's sum(...) N / size)
      if constexpr (sigma_summand) {
            if (!sigma_o.is_a_column) sum_of_log_sigma = log_sigma_of_a_scalar * static_cast<double>(R);
      }
      if constexpr (tau_summand) {
            if (!tau_o.is_a_column) sum_of_log_tau_terms = log_tau_terms_of_a_scalar * static_cast<double>(R);
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            fill_the_rows_of(tau_o, tau, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double mu_i = mu_o.value(i);
                  const double sigma_i = sigma_o.value(i);
                  const double tau_i = tau_o.value(i);
                  //// (Stan's checks: y not NaN; mu finite; sigma positive finite; tau in [0, 1])
                  every_row_checks = every_row_checks && !std::isnan(y_i) && std::isfinite(mu_i)
                      && std::isfinite(sigma_i) && sigma_i > 0 && tau_i >= 0 && tau_i <= 1;
                  const double inv_sigma = 1.0 / sigma_i;
                  const double y_m_mu = y_i - mu_i;
                  //// (Stan's sign and step: sign 0, -1 or 1; step(x) 0 below 0, else 1)
                  const double diff_sign = (y_m_mu == 0) ? 0.0 : (y_m_mu < 0 ? -1.0 : 1.0);
                  const double diff_sign_smaller_0 = (-diff_sign < 0.0) ? 0.0 : 1.0;
                  const double abs_diff_y_mu_over_sigma = std::fabs(y_m_mu) * inv_sigma;
                  const double expo = (diff_sign_smaller_0 + diff_sign * tau_i) * abs_diff_y_mu_over_sigma;
                  sum_of_expo += expo;
                  if constexpr (sigma_summand) {
                        sum_of_log_sigma += sigma_o.is_a_column ? std::log(sigma_i) : log_sigma_of_a_scalar;
                  }
                  if constexpr (tau_summand) {
                        sum_of_log_tau_terms
                            += tau_o.is_a_column ? std::log(tau_i) + std::log1p(-tau_i) : log_tau_terms_of_a_scalar;
                  }
                  //// (Stan's partials)
                  if constexpr (y_has_vars || mu_has_vars) {
                        const double deriv
                            = 2.0 * (diff_sign_smaller_0 + diff_sign * tau_i) * diff_sign * inv_sigma;
                        if constexpr (y_has_vars) {
                              y_o.take_the_partial(i, -deriv);
                        }
                        if constexpr (mu_has_vars) {
                              mu_o.take_the_partial(i, deriv);
                        }
                  }
                  if constexpr (sigma_has_vars) {
                        sigma_o.take_the_partial(i, -inv_sigma + 2.0 * expo * inv_sigma);
                  }
                  if constexpr (tau_has_vars) {
                        tau_o.take_the_partial(i, 1.0 / tau_i - 1.0 / (1.0 - tau_i)
                                                      + (-1.0 * diff_sign) * 2.0 * abs_diff_y_mu_over_sigma);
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
      //// (Stan's own log density, its terms in its order)
      double logp = -2.0 * sum_of_expo;
      if constexpr (constant_summand) {
            logp += static_cast<double>(R) * stan::math::LOG_TWO;
      }
      //// (cut SN1sde, cdb946f3's 20:0x: stock's sum(term) * N / size, left to right (:99-104); a column arm's carried
      ////  sum takes its * N / size here, a one-number arm is already stock's one term * N / 1)
      if constexpr (sigma_summand) {
            // logp -= sum_of_log_sigma;
            logp -= sigma_o.is_a_column
                        ? sum_of_log_sigma * static_cast<double>(R) / static_cast<double>(stan::math::size(sigma))
                        : sum_of_log_sigma;
      }
      if constexpr (tau_summand) {
            // logp += sum_of_log_tau_terms;
            logp += tau_o.is_a_column
                        ? sum_of_log_tau_terms * static_cast<double>(R) / static_cast<double>(stan::math::size(tau))
                        : sum_of_log_tau_terms;
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of skew_double_exponential_lpdf, as the chunk loop above takes them
            ////  (prim/prob/skew_double_exponential_lpdf.hpp :86-125): inv_sigma, y_m_mu = y - mu, diff_sign = sign(y_m_mu),
            ////  diff_sign_smaller_0 = step(-diff_sign), abs_diff_y_mu_over_sigma = |y_m_mu| inv_sigma, expo =
            ////  (diff_sign_smaller_0 + diff_sign tau) abs_diff_y_mu_over_sigma, deriv = 2 (diff_sign_smaller_0 + diff_sign
            ////  tau) diff_sign inv_sigma: -deriv for y, deriv for mu, -inv_sigma + 2 expo inv_sigma for sigma, 1 / tau - 1
            ////  / (1 - tau) - diff_sign 2 abs_diff_y_mu_over_sigma for tau; the operands' values from their own records,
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
                  for (long n = s; n < s + m; n++) {
                        const double tau_val = tau_r.value(n);
                        const double inv_sigma = 1.0 / sigma_r.value(n);
                        const double y_m_mu = y_r.value(n) - mu_r.value(n);
                        const double diff_sign = (y_m_mu == 0) ? 0.0 : (y_m_mu < 0 ? -1.0 : 1.0);
                        const double diff_sign_smaller_0 = (-diff_sign < 0.0) ? 0.0 : 1.0;
                        const double abs_diff_y_mu_over_sigma = std::fabs(y_m_mu) * inv_sigma;
                        const double expo = (diff_sign_smaller_0 + diff_sign * tau_val) * abs_diff_y_mu_over_sigma;
                        const double deriv = 2.0 * (diff_sign_smaller_0 + diff_sign * tau_val) * diff_sign * inv_sigma;
                        if (y_room != nullptr) y_room[n - s] = -deriv;
                        if (mu_room != nullptr) mu_room[n - s] = deriv;
                        if (sigma_room != nullptr) sigma_room[n - s] = -inv_sigma + 2.0 * expo * inv_sigma;
                        if (tau_room != nullptr) {
                              tau_room[n - s] = 1.0 / tau_val - 1.0 / (1.0 - tau_val) + (-1.0 * diff_sign) * 2.0 * abs_diff_y_mu_over_sigma;
                        }
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<4, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
