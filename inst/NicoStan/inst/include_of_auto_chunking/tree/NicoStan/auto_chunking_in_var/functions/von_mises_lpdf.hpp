#pragma once
//// von_mises_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/von_mises_lpdf.hpp, term for term (cos(mu - y), the sum of kappa times it,
//// -LOG_TWO_PI N, the sum of log_modified_bessel_first_kind(0, kappa), and the partials -kappa sin(y - mu) of y,
//// kappa sin(y - mu) of mu, cos(mu - y) - exp(lmbfk(1, kappa) - lmbfk(0, kappa)) of kappa), one row at a time,
//// written into the store of the evaluation made once instead of the containers Stan makes; a Bessel term of a scalar
//// kappa taken once, as Stan's sum(...) * N / size(kappa). The forward runs chunk by chunk, the chunk the calculator's
//// (chunk_size_of); the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/log_modified_bessel_first_kind.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> von_mises_lpdf_by_chunks(const T_y& y,
                                                                  const T_loc& mu,
                                                                  const T_scale& kappa) {

      using stan::math::include_summand;
      using stan::math::log_modified_bessel_first_kind;
      static constexpr const char* function = "von_mises_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale parameter",
                                         kappa);
      const long R = static_cast<long>(stan::math::max_size(y, mu, kappa));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>());
      //// (cut KD3 b: kind 3 for y and mu, the densities' own rule (inv_gamma_lpdf.hpp :34-46) with KD1's count; a kappa
      ////  of vars keeps its stored partial, kind 0, as it needs two Bessel functions an element; a kappa of numbers
      ////  takes y's kind, so the lines read its numbers where they are kept)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value);
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_loc>()
                                         + number_column_copied_under_kind_3<T_scale>();
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      const int kind_of_kappa = stan::is_constant_all<T_scale>::value ? kind_of_the_partials : 0;
      //// (operands 0, 1, 2: y, mu, kappa)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(mu, R, kind_of_the_partials), operand_of(kappa, R, kind_of_kappa)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& kappa_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool kappa_has_vars = !stan::is_constant_all<T_scale>::value;
      constexpr bool kappa_summand = include_summand<propto, T_scale>::value;
      //// (the Bessel terms of a scalar kappa, once: Stan's one value)
      double log_bessel_0_of_a_scalar = 0.0;
      double bessel_ratio_of_a_scalar = 0.0;
      if (!kappa_o.is_a_column && std::isfinite(kappa_o.number) && kappa_o.number >= 0) {
            log_bessel_0_of_a_scalar = log_modified_bessel_first_kind(0, kappa_o.number);
            if constexpr (kappa_has_vars) {
                  bessel_ratio_of_a_scalar
                      = std::exp(log_modified_bessel_first_kind(1, kappa_o.number) - log_bessel_0_of_a_scalar);
            }
      }
      double sum_kappa_cos = 0.0;
      double sum_log_bessel_0 = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1, normal_lpdf.hpp's form: one column of vars that can take its partials in the forward (the operand's
      ////  own test): they go into the block's gradient in the forward, chunk by chunk, its rows zeroed where first
      ////  written as every writer's are, then added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads
      ////  nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(mu_has_vars) + static_cast<int>(kappa_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (mu_has_vars ? mu_o : kappa_o);
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      //// (Stan's cos and sin of a chunk: v.array().cos() and v.array().sin() (stan/math/prim/fun/cos.hpp, sin.hpp),
      ////  Eigen's own; a number takes std::cos and std::sin)
      auto cos_of_the_chunk = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return std::cos(static_cast<double>(e));
            } else {
                  return e.cos();
            }
      };
      auto sin_of_the_chunk = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return std::sin(static_cast<double>(e));
            } else {
                  return e.sin();
            }
      };
      //// (Stan's own Eigen body of von_mises_lpdf on each chunk, term for term: cos_mu_minus_y = cos(mu_val - y_val)
      ////  held in the one workspace of the chunks (Stan's to_ref), sum(kappa_val cos_mu_minus_y), of a column kappa
      ////  sum(log_modified_bessel_first_kind(0, kappa_val)) (Stan's scalar function on each element, as
      ////  apply_scalar_binary runs it, held for the partial), the partials -kappa_sin, kappa_sin (kappa_sin = kappa_val
      ////  sin(y_val - mu_val)) and cos_mu_minus_y - exp(lmbfk(1, kappa_val) - lmbfk(0, kappa_val)); a scalar kappa's
      ////  Bessel terms worked out once, above)
      constexpr bool kappa_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_cos_mu_minus_y, w_log_bessel_0, w_kappa_sin;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(kappa_o, kappa, s, m);
            const auto y_val = values_of_the_chunk(y_o, y, s, m);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, m);
            const auto kappa_val = values_of_the_chunk(kappa_o, kappa, s, m);
            //// (Stan's checks: y finite, mu finite, kappa nonnegative and finite)
            const bool this_chunk_checks = every_one_of((y_val > -infinity) && (y_val < infinity))
                                           && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                                           && every_one_of((kappa_val >= 0.0) && (kappa_val < infinity));
            every_row_checks = every_row_checks && this_chunk_checks;
            //// (a chunk with a row out of bounds is not computed, as before: Stan's checks throw Stan's message after
            ////  the chunks, never the Bessel function's)
            if (!this_chunk_checks) continue;
            const auto cos_mu_minus_y = w_cos_mu_minus_y.hold(cos_of_the_chunk(mu_val - y_val), m);
            sum_kappa_cos += sum_of_the_chunk(kappa_val * cos_mu_minus_y, m);
            if constexpr (!kappa_is_a_scalar) {
                  const auto log_bessel_0 = w_log_bessel_0.hold(
                      kappa_val.unaryExpr([](const double k) { return log_modified_bessel_first_kind(0, k); }), m);
                  if constexpr (kappa_summand) {
                        sum_log_bessel_0 += log_bessel_0.sum();
                  }
                  if constexpr (kappa_has_vars) {
                        take_the_partials_of_the_chunk(
                            kappa_o, s, m,
                            cos_mu_minus_y
                                - (kappa_val.unaryExpr([](const double k) {
                                     return log_modified_bessel_first_kind(1, k);
                                   }) - log_bessel_0).exp());
                  }
            } else {
                  if constexpr (kappa_has_vars) {
                        take_the_partials_of_the_chunk(kappa_o, s, m, cos_mu_minus_y - bessel_ratio_of_a_scalar);
                  }
            }
            //// (cut KD3 b2: under kind 3 the reverse works y's and mu's partials out, so kappa_sin is not held here;
            ////  cut KD3 b3: a scalar y or mu of vars still sums its partial here, as no room is ever its)
            if constexpr (y_has_vars || mu_has_vars) {
                  if (kind_of_the_partials != 3 || (y_has_vars && !y_o.is_a_column) || (mu_has_vars && !mu_o.is_a_column)) {
                        const auto kappa_sin = w_kappa_sin.hold(kappa_val * sin_of_the_chunk(y_val - mu_val), m);
                        if constexpr (y_has_vars) {
                              take_the_partials_of_the_chunk(y_o, s, m, -kappa_sin);
                        }
                        if constexpr (mu_has_vars) {
                              take_the_partials_of_the_chunk(mu_o, s, m, kappa_sin);
                        }
                  }
            }
            //// (cut FWP1: y or mu the one column, its partials of the chunk into the block's gradient, Stan's -kappa_sin for y
            ////  and kappa_sin for mu, kappa_sin = kappa sin(y - mu))
            if (column_added_in_the_forward == &y_o || column_added_in_the_forward == &mu_o) {
                  operand_run_by_chunks& c = *column_added_in_the_forward;
                  //// (cut FWP1-FW: the rows assigned where first written in the gradient, else added)
                  const auto kappa_sin = w_kappa_sin.hold(kappa_val * sin_of_the_chunk(y_val - mu_val), m);
                  if (&c == &y_o) {
                        c.add_the_partials_of_the_rows(s, m, -kappa_sin);
                  } else {
                        c.add_the_partials_of_the_rows(s, m, kappa_sin);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(kappa_o, kappa, s, m);
            for (long n = s; n < s + m; n++) {
                  const double y_val = y_o.value(n);
                  const double mu_val = mu_o.value(n);
                  const double kappa_val = kappa_o.value(n);
                  //// (Stan's checks: y finite, mu finite, kappa nonnegative and finite; a row that fails one is not
                  ////  run, and Stan's own checks throw after the chunks)
                  if (!std::isfinite(y_val) || !std::isfinite(mu_val) || !(kappa_val >= 0) || !std::isfinite(kappa_val)) {
                        every_row_checks = false;
                        continue;
                  }
                  const double cos_mu_minus_y = std::cos(mu_val - y_val);
                  sum_kappa_cos += kappa_val * cos_mu_minus_y;
                  double log_bessel_0 = log_bessel_0_of_a_scalar;
                  if (kappa_o.is_a_column) {
                        log_bessel_0 = log_modified_bessel_first_kind(0, kappa_val);
                        if constexpr (kappa_summand) {
                              sum_log_bessel_0 += log_bessel_0;
                        }
                  }
                  //// (Stan's partials)
                  if constexpr (y_has_vars || mu_has_vars) {
                        const double kappa_sin = kappa_val * std::sin(y_val - mu_val);
                        if constexpr (y_has_vars) {
                              y_o.take_the_partial(n, -kappa_sin);
                        }
                        if constexpr (mu_has_vars) {
                              mu_o.take_the_partial(n, kappa_sin);
                        }
                  }
                  if constexpr (kappa_has_vars) {
                        const double bessel_ratio
                            = kappa_o.is_a_column
                                  ? std::exp(log_modified_bessel_first_kind(1, kappa_val) - log_bessel_0)
                                  : bessel_ratio_of_a_scalar;
                        kappa_o.take_the_partial(n, cos_mu_minus_y - bessel_ratio);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_finite(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_nonnegative(function, "Scale parameter", stan::math::value_of(kappa));
            stan::math::check_finite(function, "Scale parameter", stan::math::value_of(kappa));
      }
      const double N = static_cast<double>(R);
      if constexpr (kappa_summand) {
            if (!kappa_o.is_a_column) sum_log_bessel_0 = log_bessel_0_of_a_scalar * N;
      }
      double logp = sum_kappa_cos;
      if constexpr (include_summand<propto>::value) {
            logp -= stan::math::LOG_TWO_PI * N;
      }
      if constexpr (kappa_summand) {
            //// (cut SN1vm, cdb946f3's 19:5x: stock's sum(log_modified_bessel_first_kind(0, kappa)) N / size(kappa) for a
            ////  column (:60-66), left to right; a one-number kappa's is already its value times N. The line before, kept)
            // logp -= sum_log_bessel_0;
            logp -= kappa_o.is_a_column ? sum_log_bessel_0 * N / static_cast<double>(stan::math::size(kappa)) : sum_log_bessel_0;
      }
      if (kind_of_the_partials == 3) {
            //// (cut KD3 b: Stan's partials of y and mu as the forward takes them, -kappa sin(y - mu) and kappa sin(y - mu),
            ////  worked out again chunk by chunk, both at once; kappa's room is none, its partial stored)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long n,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& kappa_r = operands[2];
                  for (long i = s; i < s + n; i++) {
                        const double kappa_sin_i = kappa_r.value(i) * std::sin(y_r.value(i) - mu_r.value(i));
                        if (rooms[0] != nullptr) rooms[0][i - s] = -kappa_sin_i;
                        if (rooms[1] != nullptr) rooms[1][i - s] = kappa_sin_i;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
