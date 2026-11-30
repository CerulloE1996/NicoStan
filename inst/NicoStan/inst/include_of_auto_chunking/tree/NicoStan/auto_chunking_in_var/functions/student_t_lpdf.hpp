#pragma once
//// student_t_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/student_t_lpdf.hpp, term for term and in its order (half_nu, the squared
//// scaled y over nu, log1p of it, the summands of the log density and its partials), written into the store of the
//// evaluation made once instead of the containers Stan makes. Each chunk runs Stan's own Eigen expressions on the
//// chunk's view of the operands (values_of_the_chunk), lgamma and digamma Stan's scalar functions on each element as
//// apply_scalar_unary runs them, its to_ref intermediates held in the one workspace of the chunks, taken once and reused
//// for every chunk; a summand of scalars only is Stan's one value times N, as Stan's sum(...) * N / size(...), and the
//// digamma terms of a scalar nu are made once before the chunks. The forward runs chunk by chunk, the chunk the
//// calculator's (chunk_size_of); the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing
//// bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_dof, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_dof, T_loc, T_scale> student_t_lpdf_by_chunks(const T_y& y,
                                                                          const T_dof& nu,
                                                                          const T_loc& mu,
                                                                          const T_scale& sigma) {

      using stan::math::digamma;
      using stan::math::include_summand;
      using stan::math::lgamma;
      using stan::math::log1p;
      static constexpr const char* function = "student_t_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Degrees of freedom parameter", nu,
                                         "Location parameter", mu, "Scale parameter", sigma);
      const long R = static_cast<long>(stan::math::max_size(y, nu, mu, sigma));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_dof>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_dof>() + bytes_of_a_row_of<T_loc>()
          + bytes_of_a_row_of<T_scale>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_dof>>::value && !stan::is_constant_all<T_dof>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_dof>()
                                         + number_column_copied_under_kind_3<T_loc>() + number_column_copied_under_kind_3<T_scale>();
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2, 3: y, nu, mu, sigma)
      operand_run_by_chunks o[4] = {operand_of(y, R, kind_of_the_partials), operand_of(nu, R, kind_of_the_partials), operand_of(mu, R, kind_of_the_partials), operand_of(sigma, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& nu_o = o[1];
      operand_run_by_chunks& mu_o = o[2];
      operand_run_by_chunks& sigma_o = o[3];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool nu_has_vars = !stan::is_constant_all<T_dof>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool nu_takes_it_here = nu_has_vars && !(nu_o.is_a_column && nu_o.kind_of_the_partial == 3);
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      const bool sigma_takes_it_here = sigma_has_vars && !(sigma_o.is_a_column && sigma_o.kind_of_the_partial == 3);
      constexpr bool nu_summand = include_summand<propto, T_dof>::value;
      constexpr bool sigma_summand = include_summand<propto, T_scale>::value;
      constexpr bool nu_is_a_column = !stan::is_stan_scalar<std::decay_t<T_dof>>::value;
      constexpr bool sigma_is_a_column = !stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      //// (nu's digamma terms of its partial, once for a scalar nu: Stan's one value)
      double digamma_difference_of_a_scalar_nu = 0.0;
      if constexpr (nu_has_vars) {
            if (!nu_o.is_a_column) {
                  const double half_nu = 0.5 * nu_o.number;
                  digamma_difference_of_a_scalar_nu = digamma(half_nu + 0.5) - digamma(half_nu);
            }
      }
      //// (Stan's square, lgamma and digamma of a number or of a chunk's array: square Eigen's own, as Stan's prim
      ////  square of an array; lgamma and digamma Stan's scalar functions on each element)
      const auto square_of = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return static_cast<double>(e) * static_cast<double>(e);
            } else {
                  return e.square();
            }
      };
      const auto lgamma_of = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return stan::math::lgamma(static_cast<double>(e));
            } else {
                  return e.unaryExpr([](const double x) { return stan::math::lgamma(x); });
            }
      };
      const auto digamma_of = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return stan::math::digamma(static_cast<double>(e));
            } else {
                  return e.unaryExpr([](const double x) { return stan::math::digamma(x); });
            }
      };
      double sum_half_nu_log1p = 0.0;
      double sum_nu_summand = 0.0;
      //// (Stan's three sums of the nu summand of a column nu: sum(lgamma(half_nu + 0.5)), sum(lgamma(half_nu)),
      ////  sum(log(nu)))
      double sum_lgamma_half_nu_plus_half = 0.0;
      double sum_lgamma_half_nu = 0.0;
      double sum_log_nu = 0.0;
      double sum_log_sigma = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1, normal_lpdf.hpp's form: one column of vars that can take its partials in the forward (the operand's
      ////  own test): they go into the block's gradient in the forward, chunk by chunk, its rows zeroed where first
      ////  written as every writer's are, then added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads
      ////  nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(nu_has_vars) + static_cast<int>(mu_has_vars) + static_cast<int>(sigma_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (nu_has_vars ? nu_o : (mu_has_vars ? mu_o : sigma_o));
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_half_nu, w_square_y_scaled_over_nu, w_log1p_val, w_deriv_y_mu, w_rep_deriv;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(nu_o, nu, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto nu_val = values_of_the_chunk(nu_o, nu, s, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, n);
            //// (Stan's checks: y not nan, nu positive finite, mu finite, sigma positive finite (between the bounds, so
            ////  not nan); Stan's own checks throw after the chunks)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((nu_val > 0.0) && (nu_val < infinity))
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity));
            const auto half_nu = w_half_nu.hold(0.5 * nu_val, n);
            const auto square_y_scaled_over_nu
                = w_square_y_scaled_over_nu.hold(square_of((y_val - mu_val) / sigma_val) / nu_val, n);
            //// (cut SQ1m, SQ1j b's form: stock holds log1p_val only when nu has vars (:103-104); else it is log1p's lazy
            ////  lambda, no packets, so -sum((half_nu + 0.5) log1p_val) (:107) is sequential through every chunk. Before,
            ////  the hold always and its packet sum, kept)
            // const auto log1p_val = w_log1p_val.hold(log1p_of(square_y_scaled_over_nu), n);
            // sum_half_nu_log1p += sum_of_the_chunk((half_nu + 0.5) * log1p_val, n);
            const auto log1p_val = [&]() {
                  if constexpr (nu_has_vars) {
                        return w_log1p_val.hold(log1p_of(square_y_scaled_over_nu), n);
                  } else {
                        return log1p_of(square_y_scaled_over_nu);
                  }
            }();
            if constexpr (nu_has_vars) {
                  sum_half_nu_log1p += sum_of_the_chunk((half_nu + 0.5) * log1p_val, n);
            } else {
                  add_the_sum_of_the_chunk(sum_half_nu_log1p, (half_nu + 0.5) * log1p_val, n);
            }
            if constexpr (nu_summand && nu_is_a_column) {
                  //// (cut SQ1: stock's sum(lgamma(half_nu + 0.5)) and sum(lgamma(half_nu)) have no packets, each one
                  ////  sequential redux through every chunk; before, sum_of_the_chunk, kept)
                  // sum_lgamma_half_nu_plus_half += sum_of_the_chunk(lgamma_of(half_nu + 0.5), n);
                  // sum_lgamma_half_nu += sum_of_the_chunk(lgamma_of(half_nu), n);
                  add_the_sum_of_the_chunk(sum_lgamma_half_nu_plus_half, lgamma_of(half_nu + 0.5), n);
                  add_the_sum_of_the_chunk(sum_lgamma_half_nu, lgamma_of(half_nu), n);
                  sum_log_nu += sum_of_the_chunk(log_of(nu_val), n);
            }
            if constexpr (sigma_summand && sigma_is_a_column) {
                  sum_log_sigma += sum_of_the_chunk(log_of(sigma_val), n);
            }
            //// (Stan's partials: d/dy = -(nu + 1)(y - mu) / ((1 + s / nu) sigma^2 nu), d/dmu its negative;
            ////  rep_deriv = (nu + 1)(s / nu) / (1 + s / nu) - 1, d/dnu = (digamma(nu / 2 + 1 / 2)
            ////  - digamma(nu / 2) - log1p(s / nu) + rep_deriv / nu) / 2, d/dsigma = rep_deriv / sigma)
            //// (cut IL1l: stock's to_ref_if conditions (:120-131) and its int 1s: deriv_y_mu held only when y and mu have
            ////  vars, rep_deriv only when nu and sigma have vars, else the lazy int expressions, which have no packets, so a
            ////  one-number operand's sum is sequential. Before, both held always with 1.0, kept)
            if (y_takes_it_here || mu_takes_it_here) {
                  // const auto deriv_y_mu
                  //     = w_deriv_y_mu.hold((nu_val + 1.0) * (y_val - mu_val)
                  //                             / ((1.0 + square_y_scaled_over_nu) * square_of(sigma_val) * nu_val),
                  //                         n);
                  const auto deriv_y_mu = [&]() {
                        if constexpr (y_has_vars && mu_has_vars) {
                              return w_deriv_y_mu.hold((nu_val + 1) * (y_val - mu_val) / ((1 + square_y_scaled_over_nu) * square_of(sigma_val) * nu_val), n);
                        } else {
                              return (nu_val + 1) * (y_val - mu_val) / ((1 + square_y_scaled_over_nu) * square_of(sigma_val) * nu_val);
                        }
                  }();
                  if (y_takes_it_here) {
                        take_the_partials_of_the_chunk(y_o, s, n, -deriv_y_mu);
                  }
                  if (mu_takes_it_here) {
                        take_the_partials_of_the_chunk(mu_o, s, n, deriv_y_mu);
                  }
            }
            if (nu_takes_it_here || sigma_takes_it_here) {
                  // const auto rep_deriv = w_rep_deriv.hold(
                  //     (nu_val + 1.0) * square_y_scaled_over_nu / (1.0 + square_y_scaled_over_nu) - 1.0, n);
                  const auto rep_deriv = [&]() {
                        if constexpr (nu_has_vars && sigma_has_vars) {
                              return w_rep_deriv.hold((nu_val + 1) * square_y_scaled_over_nu / (1 + square_y_scaled_over_nu) - 1, n);
                        } else {
                              return (nu_val + 1) * square_y_scaled_over_nu / (1 + square_y_scaled_over_nu) - 1;
                        }
                  }();
                  if (nu_takes_it_here) {
                        if constexpr (nu_is_a_column) {
                              take_the_partials_of_the_chunk(
                                  nu_o, s, n,
                                  0.5 * (digamma_of(half_nu + 0.5) - digamma_of(half_nu) - log1p_val + rep_deriv / nu_val));
                        } else {
                              take_the_partials_of_the_chunk(
                                  nu_o, s, n,
                                  0.5 * (digamma_difference_of_a_scalar_nu - log1p_val + rep_deriv / nu_val));
                        }
                  }
                  if (sigma_takes_it_here) {
                        take_the_partials_of_the_chunk(sigma_o, s, n, rep_deriv / sigma_val);
                  }
            }
            //// (cut FWP1: the one column's own partials of the chunk into the block's gradient, Stan's, from the arrays held
            ////  above: deriv_y_mu for y (negated) and mu; rep_deriv / sigma for sigma; 0.5 (digamma(half_nu + 0.5) -
            ////  digamma(half_nu) - log1p_val + rep_deriv / nu) for a column nu)
            if (column_added_in_the_forward != nullptr) {
                  operand_run_by_chunks& c = *column_added_in_the_forward;
                  //// (cut FWP1-FW: the rows assigned where first written in the gradient, else added)
                  if (&c == &y_o || &c == &mu_o) {
                        const auto deriv_y_mu = w_deriv_y_mu.hold((nu_val + 1.0) * (y_val - mu_val) / ((1.0 + square_y_scaled_over_nu) * square_of(sigma_val) * nu_val),
                                                                  n);
                        if (&c == &y_o) {
                              c.add_the_partials_of_the_rows(s, n, -deriv_y_mu);
                        } else {
                              c.add_the_partials_of_the_rows(s, n, deriv_y_mu);
                        }
                  } else {
                        const auto rep_deriv = w_rep_deriv.hold((nu_val + 1.0) * square_y_scaled_over_nu / (1.0 + square_y_scaled_over_nu) - 1.0, n);
                        if (&c == &sigma_o) {
                              c.add_the_partials_of_the_rows(s, n, rep_deriv / sigma_val);
                        } else {
                              c.add_the_partials_of_the_rows(s, n, 0.5 * (digamma_of(half_nu + 0.5) - digamma_of(half_nu) - log1p_val + rep_deriv / nu_val));
                        }
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long n = std::min(R - s, rows_of_a_chunk);
      //       fill_the_rows_of(y_o, y, s, n);
      //       fill_the_rows_of(nu_o, nu, s, n);
      //       fill_the_rows_of(mu_o, mu, s, n);
      //       fill_the_rows_of(sigma_o, sigma, s, n);
      //       for (long i = s; i < s + n; i++) {
      //             const double y_val = y_o.value(i);
      //             const double nu_val = nu_o.value(i);
      //             const double mu_val = mu_o.value(i);
      //             const double sigma_val = sigma_o.value(i);
      //             if (std::isnan(y_val) || !(nu_val > 0) || !std::isfinite(nu_val) || !std::isfinite(mu_val)
      //                 || !(sigma_val > 0) || !std::isfinite(sigma_val)) {
      //                   every_row_checks = false;
      //                   continue;
      //             }
      //             const double half_nu = 0.5 * nu_val;
      //             const double y_scaled = (y_val - mu_val) / sigma_val;
      //             const double square_y_scaled = y_scaled * y_scaled;
      //             const double square_y_scaled_over_nu = square_y_scaled / nu_val;
      //             const double log1p_val = log1p(square_y_scaled_over_nu);
      //             sum_half_nu_log1p += (half_nu + 0.5) * log1p_val;
      //             if constexpr (nu_summand) {
      //                   if (nu_o.is_a_column) {
      //                         sum_nu_summand += lgamma(half_nu + 0.5) - lgamma(half_nu) - 0.5 * std::log(nu_val);
      //                   }
      //             }
      //             if constexpr (sigma_summand) {
      //                   if (sigma_o.is_a_column) sum_log_sigma += std::log(sigma_val);
      //             }
      //             if constexpr (y_has_vars || mu_has_vars) {
      //                   const double square_sigma = sigma_val * sigma_val;
      //                   const double deriv_y_mu = (nu_val + 1) * (y_val - mu_val)
      //                                             / ((1 + square_y_scaled_over_nu) * square_sigma * nu_val);
      //                   if constexpr (y_has_vars) {
      //                         y_o.take_the_partial(i, -deriv_y_mu);
      //                   }
      //                   if constexpr (mu_has_vars) {
      //                         mu_o.take_the_partial(i, deriv_y_mu);
      //                   }
      //             }
      //             if constexpr (nu_has_vars || sigma_has_vars) {
      //                   const double rep_deriv
      //                       = (nu_val + 1) * square_y_scaled_over_nu / (1 + square_y_scaled_over_nu) - 1;
      //                   if constexpr (nu_has_vars) {
      //                         const double digamma_difference = nu_o.is_a_column
      //                                                               ? digamma(half_nu + 0.5) - digamma(half_nu)
      //                                                               : digamma_difference_of_a_scalar_nu;
      //                         nu_o.take_the_partial(i, 0.5 * (digamma_difference - log1p_val + rep_deriv / nu_val));
      //                   }
      //                   if constexpr (sigma_has_vars) {
      //                         sigma_o.take_the_partial(i, rep_deriv / sigma_val);
      //                   }
      //             }
      //       }
      // }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Degrees of freedom parameter", stan::math::value_of(nu));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      const double N = static_cast<double>(R);
      if constexpr (nu_summand) {
            if (!nu_o.is_a_column) {
                  const double half_nu = 0.5 * nu_o.number;
                  sum_nu_summand = (lgamma(half_nu + 0.5) - lgamma(half_nu) - 0.5 * std::log(nu_o.number)) * N;
            } else {
                  //// (Stan's (sum(lgamma(half_nu + 0.5)) - sum(lgamma(half_nu)) - 0.5 * sum(log(nu))) * N / size(nu))
                  sum_nu_summand = (sum_lgamma_half_nu_plus_half - sum_lgamma_half_nu - 0.5 * sum_log_nu) * N / N;
            }
      }
      if constexpr (sigma_summand) {
            if (!sigma_o.is_a_column) sum_log_sigma = std::log(sigma_o.number) * N;
      }
      double logp = -sum_half_nu_log1p;
      if constexpr (include_summand<propto>::value) {
            logp -= stan::math::LOG_SQRT_PI * N;
      }
      if constexpr (nu_summand) {
            logp += sum_nu_summand;
      }
      if constexpr (sigma_summand) {
            //// (cut SN1st, cdb946f3's 20:2x: stock's sum(log(sigma)) N / size(sigma) for a column (:116-117), left to right;
            ////  a one-number sigma's is already its log times N. The line before, kept)
            // logp -= sum_log_sigma;
            logp -= sigma_o.is_a_column ? sum_log_sigma * N / static_cast<double>(stan::math::size(sigma)) : sum_log_sigma;
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of student_t_lpdf, as the chunk loop above takes them, with s = ((y - mu) / sigma)^2 / nu:
            ////  deriv_y_mu = (nu + 1)(y - mu) / ((1 + s) sigma^2 nu), -deriv_y_mu for y and deriv_y_mu for mu;
            ////  rep_deriv = (nu + 1) s / (1 + s) - 1, (digamma(nu/2 + 1/2) - digamma(nu/2) - log1p(s) + rep_deriv / nu) / 2
            ////  for nu with a scalar nu's digamma difference once a chunk, rep_deriv / sigma for sigma
            ////  (prim/prob/student_t_lpdf.hpp :99-147); the operands' values read from their own records in the store,
            ////  nothing captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& nu_r = operands[1];
                  const operand_run_by_chunks& mu_r = operands[2];
                  const operand_run_by_chunks& sigma_r = operands[3];
                  double* const y_room = rooms[0];
                  double* const nu_room = rooms[1];
                  double* const mu_room = rooms[2];
                  double* const sigma_room = rooms[3];
                  const double digamma_difference_of_a_scalar_nu
                      = (nu_room != nullptr && !nu_r.is_a_column)
                            ? stan::math::digamma(0.5 * nu_r.value(s) + 0.5) - stan::math::digamma(0.5 * nu_r.value(s))
                            : 0.0;
                  for (long n = s; n < s + m; n++) {
                        const double y_dbl = y_r.value(n);
                        const double nu_dbl = nu_r.value(n);
                        const double mu_dbl = mu_r.value(n);
                        const double sigma_dbl = sigma_r.value(n);
                        const double y_minus_mu = y_dbl - mu_dbl;
                        const double square_y_scaled_over_nu = (y_minus_mu / sigma_dbl) * (y_minus_mu / sigma_dbl) / nu_dbl;
                        if (y_room != nullptr || mu_room != nullptr) {
                              const double deriv_y_mu = (nu_dbl + 1.0) * y_minus_mu
                                                        / ((1.0 + square_y_scaled_over_nu) * sigma_dbl * sigma_dbl * nu_dbl);
                              if (y_room != nullptr) y_room[n - s] = -deriv_y_mu;
                              if (mu_room != nullptr) mu_room[n - s] = deriv_y_mu;
                        }
                        if (nu_room != nullptr || sigma_room != nullptr) {
                              const double rep_deriv
                                  = (nu_dbl + 1.0) * square_y_scaled_over_nu / (1.0 + square_y_scaled_over_nu) - 1.0;
                              if (nu_room != nullptr) {
                                    const double half_nu = 0.5 * nu_dbl;
                                    const double digamma_difference
                                        = nu_r.is_a_column ? stan::math::digamma(half_nu + 0.5) - stan::math::digamma(half_nu)
                                                           : digamma_difference_of_a_scalar_nu;
                                    nu_room[n - s] = 0.5 * (digamma_difference - std::log1p(square_y_scaled_over_nu) + rep_deriv / nu_dbl);
                              }
                              if (sigma_room != nullptr) sigma_room[n - s] = rep_deriv / sigma_dbl;
                        }
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<4, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
