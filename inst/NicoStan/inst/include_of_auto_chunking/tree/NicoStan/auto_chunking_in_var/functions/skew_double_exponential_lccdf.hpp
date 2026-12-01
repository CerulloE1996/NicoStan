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

//// (cut EX9: Task 20b streaming node of skew_double_exponential_lccdf over a pure-numbers held mu, sigma and tau
////  numbers, the WB1 form (weibull_lccdf.hpp): 7 scalar and pointer fields on Stan's arena, nothing of R. Mu's
////  partial, stock's partials<1>[i] -= rep_deriv (prim/prob/skew_double_exponential_lccdf.hpp), worked out again in
////  the reverse row by row as stock's loop)
class node_of_streamed_skew_double_exponential_lccdf final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double inv_sigma_;
      const double tau_;

      node_of_streamed_skew_double_exponential_lccdf(const double value,
                                                     const long mu_place,
                                                     const long R,
                                                     const long rows_of_a_chunk,
                                                     const double* const y_ptr,
                                                     const double y_scalar,
                                                     const double inv_sigma,
                                                     const double tau)
          : stan::math::vari(value),
            mu_place_(mu_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            inv_sigma_(inv_sigma),
            tau_(tau) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double inv_sigma = inv_sigma_;
            const double tau_dbl = tau_;
            const double tau_m1_tau = (tau_dbl - 1.0) * tau_dbl;
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double y_dbl = y_ptr_ != nullptr ? y_ptr_[b + k] : y_scalar_;
                                                         const double mu_dbl = vals[k];
                                                         const double y_m_mu = y_dbl - mu_dbl;
                                                         const double inv_exp_2_expo_tau
                                                             = stan::math::inv(std::exp(2.0 * (tau_dbl - 1.0) * y_m_mu * inv_sigma) - tau_dbl);
                                                         const double rep_deriv
                                                             = y_dbl < mu_dbl ? 2.0 * tau_m1_tau * inv_sigma * inv_exp_2_expo_tau : -2.0 * inv_sigma * tau_dbl;
                                                         adjs[k] = seed * (-rep_deriv);
                                                   }
                                             });

      }

};

template <typename T_y, typename T_loc, typename T_scale, typename T_skewness>
stan::return_type_t<T_y, T_loc, T_scale, T_skewness> skew_double_exponential_lccdf_by_chunks(
    const T_y& y, const T_loc& mu, const T_scale& sigma, const T_skewness& tau) {

      static constexpr const char* function = "skew_double_exponential_lccdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu,
                                         "Shape parameter", sigma, "Skewness parameter", tau);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma, tau));
      //// (cut EX9: Task 20b streaming when mu is a pure-numbers held DAG, sigma and tau numbers in bounds and y numbers
      ////  that persist (guard 1); any other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_loc>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_arithmetic<std::decay_t<T_scale>>::value && std::is_arithmetic<std::decay_t<T_skewness>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex9_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const double sigma_dbl = static_cast<double>(sigma);
            const double tau_dbl = static_cast<double>(tau);
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex9_y_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && y_persists && std::isfinite(sigma_dbl) && sigma_dbl > 0.0 && tau_dbl >= 0.0 && tau_dbl <= 1.0
                && can_stream_pure_numbers_held_operand(mu, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex9_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex9_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  //// (stock's inv_sigma = inv(sigma_val))
                  const double inv_sigma = stan::math::inv(sigma_dbl);
                  double cdf_log = 0.0;
                  bool a_y_of_nan = false;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                             if (!has_bad_mu) {
                                                                   for (long k = 0; k < c; k++) {
                                                                         if (!std::isfinite(vals[k])) {
                                                                               has_bad_mu = true;
                                                                               first_bad_mu = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             if (y_ptr != nullptr) {
                                                                   for (long k = 0; k < c; k++) {
                                                                         if (std::isnan(y_ptr[b + k])) a_y_of_nan = true;
                                                                   }
                                                             } else if (std::isnan(y_sc)) {
                                                                   a_y_of_nan = true;
                                                             }
                                                             if (a_y_of_nan || has_bad_mu) return;
                                                             //// (stock's loop, row after row in its order)
                                                             for (long k = 0; k < c; k++) {
                                                                   const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                   const double mu_dbl = vals[k];
                                                                   const double y_m_mu = y_dbl - mu_dbl;
                                                                   //// (stock's sign(y_m_mu) and step(-diff_sign), as the path below writes them at :240-241)
                                                                   const double diff_sign = (y_m_mu == 0) ? 0.0 : (y_m_mu < 0 ? -1.0 : 1.0);
                                                                   const double diff_sign_smaller_0 = (-diff_sign < 0.0) ? 0.0 : 1.0;
                                                                   const double abs_diff_y_mu = std::fabs(y_m_mu);
                                                                   const double abs_diff_y_mu_over_sigma = abs_diff_y_mu * inv_sigma;
                                                                   const double expo = (diff_sign_smaller_0 + diff_sign * tau_dbl) * abs_diff_y_mu_over_sigma;
                                                                   if (y_dbl <= mu_dbl) {
                                                                         cdf_log += stan::math::log1m(tau_dbl * std::exp(-2.0 * expo));
                                                                   } else {
                                                                         cdf_log += stan::math::log1m(tau_dbl) - 2.0 * expo;
                                                                   }
                                                             }
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: y, then mu, then sigma and tau (already in bounds here))
                        if (a_y_of_nan) stan::math::check_not_nan(function, "Random variable", y);
                        if (has_bad_mu) stan::math::check_finite(function, "Location parameter", first_bad_mu);
                        return stan::math::var(new node_of_streamed_skew_double_exponential_lccdf(cdf_log, held_place, R, stream_chunk, y_ptr, y_sc,
                                                                                                 inv_sigma, tau_dbl));
                  }
            }
      }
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
