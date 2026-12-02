#pragma once
//// wiener_lpdf (the four-parameter first-passage density), chunk by chunk (the one density design, his BayesMVP
//// pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/prob/wiener_lpdf.hpp, term for term
//// and in its order, row by row (one_minus_beta = 1 - beta, alpha2 = alpha^2, x = (y - tau) / alpha2, sqrt_x, log_x,
//// kl and ks, the small-t sum over k from -floor((K - 1) / 2) to ceil((K - 1) / 2) or the large-t sum over k from 1 to
//// K, tmp, then lp += delta alpha one_minus_beta - delta^2 x alpha2 / 2 - log(alpha2) + tmp). Stan's autodiff of that
//// body gives each row's partials of y, alpha, tau, beta, delta; K = ceil(ks) or ceil(kl) has zero derivative, so the
//// partials are the derivatives of tmp in x and one_minus_beta and of the other terms, written into the store of the
//// evaluation made once. The forward runs the value and each row's partials chunk by chunk (the calculator's chunk
//// length); the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <stan/math/prim/prob/wiener_lpdf.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <cmath>
#include <sstream>
#include <string>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_alpha, typename T_tau, typename T_beta, typename T_delta>
stan::return_type_t<T_y, T_alpha, T_tau, T_beta, T_delta> wiener_lpdf_by_chunks(const T_y& y,
                                                                                const T_alpha& alpha,
                                                                                const T_tau& tau,
                                                                                const T_beta& beta,
                                                                                const T_delta& delta) {

      using stan::math::include_summand;
      using stan::math::LOG_PI;
      using stan::math::LOG_TEN;
      using stan::math::SQRT_TWO_PI;
      using stan::math::LOG_TWO;
      using stan::math::LOG_SQRT_PI;
      using stan::math::SQRT_PI;
      using stan::math::pi;
      static constexpr const char* function = "wiener_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Boundary separation", alpha,
                                         "A-priori bias", beta, "Nondecision time", tau, "Drift rate", delta);
      if (stan::math::size_zero(y, alpha, beta, tau, delta)) {
            return 0;
      }
      const long R = static_cast<long>(stan::math::max_size(y, alpha, beta, tau, delta));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_alpha>()
                                      + bytes_of_a_row_of<T_tau>() + bytes_of_a_row_of<T_beta>()
                                      + bytes_of_a_row_of<T_delta>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operands 0, 1, 2, 3, 4: y, alpha, tau, beta, delta)
      operand_run_by_chunks o[5] = {operand_of(y, R), operand_of(alpha, R), operand_of(tau, R), operand_of(beta, R),
                                    operand_of(delta, R)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      operand_run_by_chunks& tau_o = o[2];
      operand_run_by_chunks& beta_o = o[3];
      operand_run_by_chunks& delta_o = o[4];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_alpha>::value;
      constexpr bool tau_has_vars = !stan::is_constant_all<T_tau>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_beta>::value;
      constexpr bool delta_has_vars = !stan::is_constant_all<T_delta>::value;
      //// (Stan's constants, as stock)
      static constexpr double WIENER_ERR = 0.000001;
      static constexpr double PI_TIMES_WIENER_ERR = pi() * WIENER_ERR;
      static constexpr double LOG_PI_LOG_WIENER_ERR = LOG_PI - 6 * LOG_TEN;
      static constexpr double TWO_TIMES_SQRT_TWO_PI_TIMES_WIENER_ERR = 2.0 * SQRT_TWO_PI * WIENER_ERR;
      static constexpr double LOG_TWO_OVER_TWO_PLUS_LOG_SQRT_PI = LOG_TWO / 2 + LOG_SQRT_PI;
      static constexpr double SQUARE_PI_OVER_TWO = (pi() * pi()) / 2;
      static constexpr double TWO_TIMES_LOG_SQRT_PI = 2.0 * LOG_SQRT_PI;
      double lp = 0.0;
      bool every_row_checks = true;
      long first_row_of_y_not_above_tau = -1;
      //// (cut WI1, as PR1/OF1/QFD4/GP3/VM1: Stan's exact rev/core + rev/fun chain callbacks on numbers, zero nested nodes)
      constexpr bool wi1_number_callbacks = true;
      stan::math::var* const y_vars_of_a_chunk
          = (!wi1_number_callbacks && y_has_vars)
                ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk))
                : nullptr;
      stan::math::var* const alpha_vars_of_a_chunk
          = (!wi1_number_callbacks && alpha_has_vars)
                ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk))
                : nullptr;
      stan::math::var* const tau_vars_of_a_chunk
          = (!wi1_number_callbacks && tau_has_vars)
                ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk))
                : nullptr;
      stan::math::var* const beta_vars_of_a_chunk
          = (!wi1_number_callbacks && beta_has_vars)
                ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk))
                : nullptr;
      stan::math::var* const delta_vars_of_a_chunk
          = (!wi1_number_callbacks && delta_has_vars)
                ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk))
                : nullptr;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(alpha_o, alpha, s, m);
            fill_the_rows_of(tau_o, tau, s, m);
            fill_the_rows_of(beta_o, beta, s, m);
            fill_the_rows_of(delta_o, delta, s, m);
            if constexpr (wi1_number_callbacks) {
                  for (long i = s; i < s + m; i++) {
                        const double y_i = y_o.value(i);
                        const double alpha_i = alpha_o.value(i);
                        const double tau_i = tau_o.value(i);
                        const double beta_i = beta_o.value(i);
                        const double delta_i = delta_o.value(i);
                        every_row_checks = every_row_checks && y_i > 0 && std::isfinite(alpha_i) && alpha_i > 0
                                           && std::isfinite(tau_i) && tau_i > 0 && beta_i >= 0 && beta_i <= 1
                                           && std::isfinite(delta_i);
                        if (!(y_i > tau_i) && first_row_of_y_not_above_tau < 0) {
                              first_row_of_y_not_above_tau = i;
                        }
                        if (!every_row_checks || first_row_of_y_not_above_tau >= 0) {
                              continue;
                        }
                        const double one_minus_beta = 1.0 - beta_i;
                        const double alpha2 = alpha_i * alpha_i;
                        const double diff_yt = y_i - tau_i;
                        const double x = diff_yt / alpha2;
                        const double sqrt_x = std::sqrt(x);
                        const double log_x = std::log(x);
                        const double one_over_pi_times_sqrt_x = (1.0 / pi()) * sqrt_x;
                        double kl = 0.0;
                        if (PI_TIMES_WIENER_ERR * x < 1.0) {
                              kl = std::sqrt(-2.0 * SQRT_PI * (LOG_PI_LOG_WIENER_ERR + log_x)) / sqrt_x;
                              kl = (kl > one_over_pi_times_sqrt_x) ? kl : one_over_pi_times_sqrt_x;
                        } else {
                              kl = one_over_pi_times_sqrt_x;
                        }
                        double ks = 2.0;
                        const double tmp_expr0 = TWO_TIMES_SQRT_TWO_PI_TIMES_WIENER_ERR * sqrt_x;
                        if (tmp_expr0 < 1.0) {
                              ks = 2.0 + sqrt_x * std::sqrt(-2.0 * std::log(tmp_expr0));
                              const double sqrt_x_plus_one = sqrt_x + 1.0;
                              ks = (ks > sqrt_x_plus_one) ? ks : sqrt_x_plus_one;
                        }
                        double tmp_out = 0.0;
                        double x_a = 0.0;
                        double omb_a = 0.0;
                        if (ks < kl) {
                              const double K = std::ceil(ks);
                              const double tmp_expr1 = (K - 1.0) / 2.0;
                              const double tmp_expr2 = std::ceil(tmp_expr1);
                              double tmp = 0.0;
                              double x_a_sum = 0.0;
                              double omb_a_sum = 0.0;
                              for (double k = -std::floor(tmp_expr1); k <= tmp_expr2; k++) {
                                    const double w = one_minus_beta + 2.0 * k;
                                    const double w2 = w * w;
                                    const double neg_w2_half = -w2 * 0.5;
                                    const double arg = neg_w2_half / x;
                                    const double e = std::exp(arg);
                                    tmp += w * e;
                                    const double arg_a = w * e;
                                    const double neg_w2_half_a = arg_a / x;
                                    x_a_sum -= arg_a * neg_w2_half / (x * x);
                                    const double w2_a = -neg_w2_half_a * 0.5;
                                    omb_a_sum += e + w2_a * 2.0 * w;
                              }
                              const double tmp_a = 1.0 / tmp;
                              tmp_out = std::log(tmp) - LOG_TWO_OVER_TWO_PLUS_LOG_SQRT_PI - 1.5 * log_x;
                              x_a = tmp_a * x_a_sum - 1.5 / x;
                              omb_a = tmp_a * omb_a_sum;
                        } else {
                              const double K = std::ceil(kl);
                              double tmp = 0.0;
                              double x_a_sum = 0.0;
                              double omb_a_sum = 0.0;
                              for (double k = 1.0; k <= K; k++) {
                                    const double k2 = k * k;
                                    const double arg_e = -k2 * (SQUARE_PI_OVER_TWO * x);
                                    const double e = std::exp(arg_e);
                                    const double k_e = k * e;
                                    const double k_pi = k * pi();
                                    const double arg_s = k_pi * one_minus_beta;
                                    const double s_val = std::sin(arg_s);
                                    tmp += k_e * s_val;
                                    omb_a_sum += (k_e * std::cos(arg_s)) * k_pi;
                                    const double arg_e_a = (s_val * k) * e;
                                    x_a_sum += arg_e_a * (-k2) * SQUARE_PI_OVER_TWO;
                              }
                              const double tmp_a = 1.0 / tmp;
                              tmp_out = std::log(tmp) + TWO_TIMES_LOG_SQRT_PI;
                              x_a = tmp_a * x_a_sum;
                              omb_a = tmp_a * omb_a_sum;
                        }
                        const double d_a = delta_i * alpha_i;
                        const double term1 = d_a * one_minus_beta;
                        const double d2 = delta_i * delta_i;
                        const double d2_x = d2 * x;
                        const double d2_x_a2 = d2_x * alpha2;
                        const double term2 = d2_x_a2 / 2.0;
                        const double term3 = std::log(alpha2);
                        lp += term1 - term2 - term3 + tmp_out;
                        double delta_a = one_minus_beta * alpha_i;
                        double alpha_a = one_minus_beta * delta_i;
                        omb_a += d_a;
                        const double d2_x_a = -0.5 * alpha2;
                        double alpha2_a = -0.5 * d2_x - 1.0 / alpha2;
                        delta_a += (d2_x_a * x) * 2.0 * delta_i;
                        x_a += d2_x_a * d2;
                        const double diff_yt_a = x_a / alpha2;
                        alpha2_a -= x_a * diff_yt / (alpha2 * alpha2);
                        alpha_a += alpha2_a * 2.0 * alpha_i;
                        if constexpr (y_has_vars) y_o.take_the_partial(i, diff_yt_a);
                        if constexpr (alpha_has_vars) alpha_o.take_the_partial(i, alpha_a);
                        if constexpr (tau_has_vars) tau_o.take_the_partial(i, -diff_yt_a);
                        if constexpr (beta_has_vars) beta_o.take_the_partial(i, -omb_a);
                        if constexpr (delta_has_vars) delta_o.take_the_partial(i, delta_a);
                  }
                  continue;
            }
            //// (ONE nested scope a chunk, not one an element, after the chunk's fills as before: each element's five vars
            ////  kept in the chunk's pieces of the store, its value added in order, the chunk's values summed and ONE
            ////  grad() a chunk, below the element loop; each element's vars feed only its own call, so each adjoint is
            ////  its own partial)
            //// (inside the chunk: the engine's guard, operations_piece_00.hpp:2271-2288, #2 22:0x)
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            stan::math::var sum_of_the_chunk = 0.0;
            for (long i = s; i < s + m; i++) {
                  const double y_i = y_o.value(i);
                  const double alpha_i = alpha_o.value(i);
                  const double tau_i = tau_o.value(i);
                  const double beta_i = beta_o.value(i);
                  const double delta_i = delta_o.value(i);
                  //// (Stan's checks: y positive, alpha and tau positive finite, beta in [0, 1], delta finite; then
                  ////  y greater than tau)
                  every_row_checks = every_row_checks && y_i > 0 && std::isfinite(alpha_i) && alpha_i > 0
                                     && std::isfinite(tau_i) && tau_i > 0 && beta_i >= 0 && beta_i <= 1
                                     && std::isfinite(delta_i);
                  if (!(y_i > tau_i) && first_row_of_y_not_above_tau < 0) {
                        first_row_of_y_not_above_tau = i;
                  }
                  if (!every_row_checks || first_row_of_y_not_above_tau >= 0) {
                        continue;
                  }
                  //// (Stan's own body, row i, by Stan's own autodiff (#2's A1 ruling, 21:4x: stock's file has no partials
                  ////  of its own): stock's wiener_lpdf on the row's five numbers, those with vars as the row's own vars,
                  ////  in one nested autodiff as the engine runs Stan's own body (operations_piece_09.hpp:2040-2052);
                  ////  each row's partial is the adjoint of its own var, written into the store of the evaluation)
                  {
                        //// (the element's own vars, on the chunk's one nested tape above, kept in the chunk's pieces)
                        std::conditional_t<y_has_vars, stan::math::var, double> y_v = y_i;
                        std::conditional_t<alpha_has_vars, stan::math::var, double> alpha_v = alpha_i;
                        std::conditional_t<tau_has_vars, stan::math::var, double> tau_v = tau_i;
                        std::conditional_t<beta_has_vars, stan::math::var, double> beta_v = beta_i;
                        std::conditional_t<delta_has_vars, stan::math::var, double> delta_v = delta_i;
                        if constexpr (y_has_vars) new (&y_vars_of_a_chunk[i - s]) stan::math::var(y_v);
                        if constexpr (alpha_has_vars) new (&alpha_vars_of_a_chunk[i - s]) stan::math::var(alpha_v);
                        if constexpr (tau_has_vars) new (&tau_vars_of_a_chunk[i - s]) stan::math::var(tau_v);
                        if constexpr (beta_has_vars) new (&beta_vars_of_a_chunk[i - s]) stan::math::var(beta_v);
                        if constexpr (delta_has_vars) new (&delta_vars_of_a_chunk[i - s]) stan::math::var(delta_v);
                        stan::math::var lp_i = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                              return stan::math::wiener_lpdf<propto>(y_v, alpha_v, tau_v, beta_v, delta_v);
                        });
                        lp += lp_i.val();
                        sum_of_the_chunk += lp_i;
                  }
                  /* (the derived partials this replaces, kept)
                  const double one_minus_beta = 1.0 - beta_i;
                  const double alpha2 = alpha_i * alpha_i;
                  const double x = (y_i - tau_i) / alpha2;
                  double kl, ks, tmp = 0;
                  const double sqrt_x = std::sqrt(x);
                  const double log_x = std::log(x);
                  const double one_over_pi_times_sqrt_x = 1.0 / pi() * sqrt_x;
                  if (PI_TIMES_WIENER_ERR * x < 1) {
                        kl = std::sqrt(-2.0 * SQRT_PI * (LOG_PI_LOG_WIENER_ERR + log_x)) / sqrt_x;
                        kl = (kl > one_over_pi_times_sqrt_x) ? kl : one_over_pi_times_sqrt_x;
                  } else {
                        kl = one_over_pi_times_sqrt_x;
                  }
                  const double tmp_expr0 = TWO_TIMES_SQRT_TWO_PI_TIMES_WIENER_ERR * sqrt_x;
                  if (tmp_expr0 < 1) {
                        ks = 2.0 + sqrt_x * std::sqrt(-2 * std::log(tmp_expr0));
                        const double sqrt_x_plus_one = sqrt_x + 1.0;
                        ks = (ks > sqrt_x_plus_one) ? ks : sqrt_x_plus_one;
                  } else {
                        ks = 2.0;
                  }
                  //// (d tmp / d x and d tmp / d one_minus_beta, the autodiff of Stan's sums)
                  double dtmp_dx = 0.0;
                  double dtmp_domb = 0.0;
                  if (ks < kl) {
                        const double K = std::ceil(ks);
                        const double tmp_expr1 = (K - 1.0) / 2.0;
                        const double tmp_expr2 = std::ceil(tmp_expr1);
                        double ds_dx = 0.0;
                        double ds_domb = 0.0;
                        for (double k = -std::floor(tmp_expr1); k <= tmp_expr2; k++) {
                              const double w = one_minus_beta + 2.0 * k;
                              const double e = std::exp(-(w * w) * 0.5 / x);
                              tmp += w * e;
                              ds_dx += w * e * (w * w) * 0.5 / (x * x);
                              ds_domb += e * (1.0 - (w * w) / x);
                        }
                        dtmp_dx = ds_dx / tmp - 1.5 / x;
                        dtmp_domb = ds_domb / tmp;
                        tmp = std::log(tmp) - LOG_TWO_OVER_TWO_PLUS_LOG_SQRT_PI - 1.5 * log_x;
                  } else {
                        const double K = std::ceil(kl);
                        double ds_dx = 0.0;
                        double ds_domb = 0.0;
                        for (double k = 1; k <= K; ++k) {
                              const double e = std::exp(-(k * k) * (SQUARE_PI_OVER_TWO * x));
                              const double t = k * e * std::sin(k * pi() * one_minus_beta);
                              tmp += t;
                              ds_dx -= (k * k) * SQUARE_PI_OVER_TWO * t;
                              ds_domb += k * e * std::cos(k * pi() * one_minus_beta) * k * pi();
                        }
                        dtmp_dx = ds_dx / tmp;
                        dtmp_domb = ds_domb / tmp;
                        tmp = std::log(tmp) + TWO_TIMES_LOG_SQRT_PI;
                  }
                  lp += delta_i * alpha_i * one_minus_beta - (delta_i * delta_i) * x * alpha2 / 2.0 - std::log(alpha2)
                        + tmp;
                  //// (the partials of row i: x alpha2 = y - tau, so the drift term reads y - tau directly)
                  const double half_delta2 = 0.5 * delta_i * delta_i;
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, -half_delta2 + dtmp_dx / alpha2);
                  }
                  if constexpr (alpha_has_vars) {
                        alpha_o.take_the_partial(i, delta_i * one_minus_beta - 2.0 / alpha_i * (1.0 + dtmp_dx * x));
                  }
                  if constexpr (tau_has_vars) {
                        tau_o.take_the_partial(i, half_delta2 - dtmp_dx / alpha2);
                  }
                  if constexpr (beta_has_vars) {
                        beta_o.take_the_partial(i, -delta_i * alpha_i - dtmp_domb);
                  }
                  if constexpr (delta_has_vars) {
                        delta_o.take_the_partial(i, alpha_i * one_minus_beta - delta_i * (y_i - tau_i));
                  }
                  */
            }
            //// (ONE grad() a chunk, each element's adjoints into the operands' stores in element order; only when every
            ////  element of the chunk ran: one that failed its check ran nothing, and stock's check throws below)
            if (every_row_checks && first_row_of_y_not_above_tau < 0) {
                  sum_of_the_chunk.grad();
                  for (long i = s; i < s + m; i++) {
                        if constexpr (y_has_vars) y_o.take_the_partial(i, y_vars_of_a_chunk[i - s].adj());
                        if constexpr (alpha_has_vars) alpha_o.take_the_partial(i, alpha_vars_of_a_chunk[i - s].adj());
                        if constexpr (tau_has_vars) tau_o.take_the_partial(i, tau_vars_of_a_chunk[i - s].adj());
                        if constexpr (beta_has_vars) beta_o.take_the_partial(i, beta_vars_of_a_chunk[i - s].adj());
                        if constexpr (delta_has_vars) delta_o.take_the_partial(i, delta_vars_of_a_chunk[i - s].adj());
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Boundary separation", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Nondecision time", stan::math::value_of(tau));
            stan::math::check_bounded(function, "A-priori bias", stan::math::value_of(beta), 0, 1);
            stan::math::check_finite(function, "Drift rate", stan::math::value_of(delta));
      }
      if (first_row_of_y_not_above_tau >= 0) {
            //// (Stan's own message for the first row whose y is not above tau; the literal is stock's, in two parts)
            const long i = first_row_of_y_not_above_tau;
            std::stringstream msg;
            msg << ", but must be greater than nondecision "
                   "time = "
                << tau_o.value(i);
            std::string msg_str(msg.str());
            stan::math::throw_domain_error(function, "Random variable", y_o.value(i), " = ", msg_str.c_str());
      }
      if constexpr (!include_summand<propto, T_y, T_alpha, T_tau, T_beta, T_delta>::value) {
            return 0;
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<5>(lp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
