#pragma once
//// skew_double_exponential_cdf, chunk by chunk (the one density design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/prob/skew_double_exponential_cdf.hpp, line
//// for line and in its order (expo, inv_exp_2_expo_tau, rep_deriv, sig_deriv, skew_deriv, cdfn; cdf the product of
//// the rows' cdfn; every partial multiplied by cdf after the rows, as Stan does), written into the store of the
//// evaluation made once instead of the containers Stan makes. Stan's own body is a loop over the rows (scalar_seq_view),
//// so the loop over each chunk's rows is kept; it reads the chunk's view of the operands (values_of_the_chunk) instead
//// of testing each operand's kind on every row, and Stan's inv_sigma_val = inv(sigma_val), which Stan makes once before
//// its loop, is made once a chunk on the chunk's sigma (one number for a scalar sigma), held in the one workspace of the
//// chunks, never once a row. The product is made up across the chunks and the factor cdf is applied in the reverse as
//// it reads the partials (no second pass over the store). The one node's reverse adds the adjoint times the partials
//// chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/inv.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX35: Task 20b streaming node of skew_double_exponential_cdf over a pure-numbers held mu, sigma and tau
////  numbers, the EX34 form (skew_double_exponential_lcdf.hpp): 8 scalar and pointer fields on Stan's arena, nothing of
////  R. Mu's partial, stock's partials<1>[i] -= rep_deriv, then partials<1>[n] *= cdf after the rows
////  (prim/prob/skew_double_exponential_cdf.hpp), cdf kept from the forward, rep_deriv worked out again in the reverse
////  row by row as stock's loop)
class node_of_streamed_skew_double_exponential_cdf final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double inv_sigma_;
      const double tau_;
      const double cdf_;

      node_of_streamed_skew_double_exponential_cdf(const double value,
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
            tau_(tau),
            cdf_(value) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double inv_sigma = inv_sigma_;
            const double tau_dbl = tau_;
            const double cdf = cdf_;
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double y_dbl = y_ptr_ != nullptr ? y_ptr_[b + k] : y_scalar_;
                                                         const double mu_dbl = vals[k];
                                                         const double y_m_mu = y_dbl - mu_dbl;
                                                         //// (stock's sign(y_m_mu) and step(-diff_sign), as the path below writes them)
                                                         const double diff_sign = (y_m_mu == 0) ? 0.0 : (y_m_mu < 0 ? -1.0 : 1.0);
                                                         const double diff_sign_smaller_0 = (-diff_sign < 0.0) ? 0.0 : 1.0;
                                                         const double abs_diff_y_mu_over_sigma = std::fabs(y_m_mu) * inv_sigma;
                                                         const double expo = (diff_sign_smaller_0 + diff_sign * tau_dbl) * abs_diff_y_mu_over_sigma;
                                                         const double inv_exp_2_expo_tau = stan::math::inv(std::exp(2.0 * expo) + tau_dbl - 1.0);
                                                         const double rep_deriv
                                                             = y_dbl < mu_dbl ? 2.0 * inv_sigma * (1.0 - tau_dbl) : -2.0 * (tau_dbl - 1.0) * tau_dbl * inv_sigma * inv_exp_2_expo_tau;
                                                         adjs[k] = seed * ((-rep_deriv) * cdf);
                                                   }
                                             });

      }

};

template <typename T_y, typename T_loc, typename T_scale, typename T_skewness>
stan::return_type_t<T_y, T_loc, T_scale, T_skewness> skew_double_exponential_cdf_by_chunks(
    const T_y& y, const T_loc& mu, const T_scale& sigma, const T_skewness& tau) {

      //// (Stan's own name in its checks, as stan/math/prim/prob/skew_double_exponential_cdf.hpp gives it)
      static constexpr const char* function = "skew_double_exponential_lcdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu,
                                         "Shape parameter", sigma, "Skewness parameter", tau);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma, tau));
      //// (cut EX35: Task 20b streaming when mu is a pure-numbers held DAG, sigma and tau numbers in bounds and y numbers
      ////  that persist (guard 1); any other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_loc>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_arithmetic<std::decay_t<T_scale>>::value && std::is_arithmetic<std::decay_t<T_skewness>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex35_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const double sigma_dbl = static_cast<double>(sigma);
            const double tau_dbl = static_cast<double>(tau);
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex35_y_is_a_number) {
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
                        if constexpr (ex35_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex35_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  //// (stock's inv_sigma = inv(sigma_val))
                  const double inv_sigma = stan::math::inv(sigma_dbl);
                  double cdf = 1.0;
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
                                                             //// (stock's loop, row after row in its order: cdf *= cdfn)
                                                             for (long k = 0; k < c; k++) {
                                                                   const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                   const double mu_dbl = vals[k];
                                                                   const double y_m_mu = y_dbl - mu_dbl;
                                                                   //// (stock's sign(y_m_mu) and step(-diff_sign), as the path below writes them)
                                                                   const double diff_sign = (y_m_mu == 0) ? 0.0 : (y_m_mu < 0 ? -1.0 : 1.0);
                                                                   const double diff_sign_smaller_0 = (-diff_sign < 0.0) ? 0.0 : 1.0;
                                                                   const double abs_diff_y_mu = std::fabs(y_m_mu);
                                                                   const double abs_diff_y_mu_over_sigma = abs_diff_y_mu * inv_sigma;
                                                                   const double expo = (diff_sign_smaller_0 + diff_sign * tau_dbl) * abs_diff_y_mu_over_sigma;
                                                                   double cdfn = 1.0;
                                                                   if (y_dbl <= mu_dbl) {
                                                                         cdfn *= tau_dbl * std::exp(-2.0 * expo);
                                                                   } else {
                                                                         cdfn *= 1.0 - (1.0 - tau_dbl) * std::exp(-2.0 * expo);
                                                                   }
                                                                   cdf *= cdfn;
                                                             }
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: y, then mu, then sigma and tau (already in bounds here))
                        if (a_y_of_nan) stan::math::check_not_nan(function, "Random variable", y);
                        if (has_bad_mu) stan::math::check_finite(function, "Location parameter", first_bad_mu);
                        return stan::math::var(new node_of_streamed_skew_double_exponential_cdf(cdf, held_place, R, stream_chunk, y_ptr, y_sc,
                                                                                               inv_sigma, tau_dbl));
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>() + bytes_of_a_row_of<T_skewness>());
      //// (operands 0, 1, 2, 3: y, mu, sigma, tau)
      operand_run_by_chunks o[4] = {operand_of(y, R), operand_of(mu, R), operand_of(sigma, R), operand_of(tau, R)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& sigma_o = o[2];
      operand_run_by_chunks& tau_o = o[3];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      constexpr bool tau_has_vars = !stan::is_constant_all<T_skewness>::value;
      //// (row j of a chunk's view: a scalar operand's number on every row, a column's j-th value)
      const auto at = [](const auto& v, const long j) -> double {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(v)>>::value) {
                  (void)j;
                  return static_cast<double>(v);
            } else {
                  return v[j];
            }
      };
      double cdf = 1.0;
      bool every_row_checks = true;
      workspace_of_a_chunk w_inv_sigma;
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
            //// (Stan's inv_sigma_val = inv(sigma_val), once for the chunk)
            const auto inv_sigma_val = w_inv_sigma.hold(1.0 / sigma_val, n);
            for (long j = 0; j < n; j++) {
                  const long i = s + j;
                  const double y_dbl = at(y_val, j);
                  const double mu_dbl = at(mu_val, j);
                  const double sigma_dbl = at(sigma_val, j);
                  const double tau_dbl = at(tau_val, j);
                  const double inv_sigma = at(inv_sigma_val, j);
                  //// (Stan's checks: y not NaN; mu finite; sigma positive finite; tau in [0, 1])
                  every_row_checks = every_row_checks && !std::isnan(y_dbl) && std::isfinite(mu_dbl)
                      && std::isfinite(sigma_dbl) && sigma_dbl > 0 && tau_dbl >= 0 && tau_dbl <= 1;
                  const double y_m_mu = y_dbl - mu_dbl;
                  //// (Stan's sign and step: sign 0, -1 or 1; step(x) 0 below 0, else 1)
                  const double diff_sign = (y_m_mu == 0) ? 0.0 : (y_m_mu < 0 ? -1.0 : 1.0);
                  const double diff_sign_smaller_0 = (-diff_sign < 0.0) ? 0.0 : 1.0;
                  const double abs_diff_y_mu_over_sigma = std::fabs(y_m_mu) * inv_sigma;
                  const double expo = (diff_sign_smaller_0 + diff_sign * tau_dbl) * abs_diff_y_mu_over_sigma;
                  const double inv_exp_2_expo_tau = 1.0 / (std::exp(2.0 * expo) + tau_dbl - 1.0);
                  const double rep_deriv = y_dbl < mu_dbl
                                               ? 2.0 * inv_sigma * (1.0 - tau_dbl)
                                               : -2.0 * (tau_dbl - 1.0) * tau_dbl * inv_sigma * inv_exp_2_expo_tau;
                  const double sig_deriv = y_dbl < mu_dbl ? 2.0 * inv_sigma * expo : -rep_deriv * expo / tau_dbl;
                  const double skew_deriv
                      = y_dbl < mu_dbl
                            ? 1.0 / tau_dbl + 2.0 * inv_sigma * y_m_mu * diff_sign
                            : (sigma_dbl - 2.0 * (tau_dbl - 1.0) * y_m_mu) * inv_sigma * inv_exp_2_expo_tau;
                  double cdfn = 1.0;
                  if (y_dbl <= mu_dbl) {
                        cdfn *= tau_dbl * std::exp(-2.0 * expo);
                  } else {
                        cdfn *= 1.0 - (1.0 - tau_dbl) * std::exp(-2.0 * expo);
                  }
                  cdf *= cdfn;
                  //// (Stan's partials, before its multiplication by cdf)
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, rep_deriv);
                  }
                  if constexpr (mu_has_vars) {
                        mu_o.take_the_partial(i, -rep_deriv);
                  }
                  if constexpr (sigma_has_vars) {
                        sigma_o.take_the_partial(i, sig_deriv);
                  }
                  if constexpr (tau_has_vars) {
                        tau_o.take_the_partial(i, skew_deriv);
                  }
            }
      }
      //// (the loop that read each operand's kind on every row and took 1 / sigma on every row, kept)
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long n = std::min(R - s, rows_of_a_chunk);
      //       fill_the_rows_of(y_o, y, s, n);
      //       fill_the_rows_of(mu_o, mu, s, n);
      //       fill_the_rows_of(sigma_o, sigma, s, n);
      //       fill_the_rows_of(tau_o, tau, s, n);
      //       for (long i = s; i < s + n; i++) {
      //             const double y_dbl = y_o.value(i);
      //             const double mu_dbl = mu_o.value(i);
      //             const double sigma_dbl = sigma_o.value(i);
      //             const double tau_dbl = tau_o.value(i);
      //             //// (Stan's checks: y not NaN; mu finite; sigma positive finite; tau in [0, 1])
      //             every_row_checks = every_row_checks && !std::isnan(y_dbl) && std::isfinite(mu_dbl)
      //                 && std::isfinite(sigma_dbl) && sigma_dbl > 0 && tau_dbl >= 0 && tau_dbl <= 1;
      //             const double inv_sigma = 1.0 / sigma_dbl;
      //             const double y_m_mu = y_dbl - mu_dbl;
      //             //// (Stan's sign and step: sign 0, -1 or 1; step(x) 0 below 0, else 1)
      //             const double diff_sign = (y_m_mu == 0) ? 0.0 : (y_m_mu < 0 ? -1.0 : 1.0);
      //             const double diff_sign_smaller_0 = (-diff_sign < 0.0) ? 0.0 : 1.0;
      //             const double abs_diff_y_mu_over_sigma = std::fabs(y_m_mu) * inv_sigma;
      //             const double expo = (diff_sign_smaller_0 + diff_sign * tau_dbl) * abs_diff_y_mu_over_sigma;
      //             const double inv_exp_2_expo_tau = 1.0 / (std::exp(2.0 * expo) + tau_dbl - 1.0);
      //             const double rep_deriv = y_dbl < mu_dbl
      //                                          ? 2.0 * inv_sigma * (1.0 - tau_dbl)
      //                                          : -2.0 * (tau_dbl - 1.0) * tau_dbl * inv_sigma * inv_exp_2_expo_tau;
      //             const double sig_deriv = y_dbl < mu_dbl ? 2.0 * inv_sigma * expo : -rep_deriv * expo / tau_dbl;
      //             const double skew_deriv
      //                 = y_dbl < mu_dbl
      //                       ? 1.0 / tau_dbl + 2.0 * inv_sigma * y_m_mu * diff_sign
      //                       : (sigma_dbl - 2.0 * (tau_dbl - 1.0) * y_m_mu) * inv_sigma * inv_exp_2_expo_tau;
      //             double cdfn = 1.0;
      //             if (y_dbl <= mu_dbl) {
      //                   cdfn *= tau_dbl * std::exp(-2.0 * expo);
      //             } else {
      //                   cdfn *= 1.0 - (1.0 - tau_dbl) * std::exp(-2.0 * expo);
      //             }
      //             cdf *= cdfn;
      //             //// (Stan's partials, before its multiplication by cdf)
      //             if constexpr (y_has_vars) {
      //                   y_o.take_the_partial(i, rep_deriv);
      //             }
      //             if constexpr (mu_has_vars) {
      //                   mu_o.take_the_partial(i, -rep_deriv);
      //             }
      //             if constexpr (sigma_has_vars) {
      //                   sigma_o.take_the_partial(i, sig_deriv);
      //             }
      //             if constexpr (tau_has_vars) {
      //                   tau_o.take_the_partial(i, skew_deriv);
      //             }
      //       }
      // }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
            stan::math::check_bounded(function, "Skewness parameter", stan::math::value_of(tau), 0.0, 1.0);
      }
      //// (Stan's multiplication of every partial by cdf: a column's factor applied in the reverse as it reads the
      ////  partials, a scalar's sum multiplied once)
      times_every_partial(o, cdf);
      // for (int k = 0; k < 4; k++) {
      //       operand_run_by_chunks& ok = o[k];
      //       if (!ok.has_vars) continue;
      //       if (ok.is_a_column) {
      //             ok.factor_of_the_partials *= cdf;
      //       } else {
      //             ok.partial_of_the_scalar *= cdf;
      //       }
      // }
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(cdf, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
