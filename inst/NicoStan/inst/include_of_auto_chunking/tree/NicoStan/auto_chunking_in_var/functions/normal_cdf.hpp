#pragma once
//// normal_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/normal_cdf.hpp, term for term and in its order (scaled_diff, cdf_n by its
//// four ranges, the product cdf, the row's rep_deriv and its partials, then every partial times cdf), written into
//// the store of the evaluation made once instead of the containers Stan makes. The forward runs the value and each
//// row's partials chunk by chunk (the calculator's chunk length); the one node's reverse adds the adjoint times the
//// partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX68: the streaming node of normal_cdf over two pure-numbers held columns, mu and sigma, through TH2, the EX45
////  product form (beta_cdf.hpp): 7 scalar and pointer fields on Stan's arena, nothing of R. Stock's partials<1>[n] -=
////  rep_deriv and partials<2>[n] -= rep_deriv * scaled_diff * SQRT_TWO, then each *= cdf after the rows
////  (prim/prob/normal_cdf.hpp); cdf kept from the forward, the rest worked out again in the reverse row by row)
class node_of_streamed_normal_cdf final : public stan::math::vari {

public:
      const long mu_place_;
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double cdf_;

      node_of_streamed_normal_cdf(const double value,
                                  const long mu_place,
                                  const long sigma_place,
                                  const long R,
                                  const long rows_of_a_chunk,
                                  const double* const y_ptr,
                                  const double y_scalar)
          : stan::math::vari(value),
            mu_place_(mu_place),
            sigma_place_(sigma_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            cdf_(value) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double cdf = cdf_;
            stream_pure_numbers_two_held_reverse(mu_place_,
                                                 sigma_place_,
                                                 R_,
                                                 rows_of_a_chunk_,
                                                 [&](const long b, const long m, const double* const mu_vals, double* const mu_adjs,
                                                     const double* const sigma_vals, double* const sigma_adjs) {
                                                       for (long k = 0; k < m; k++) {
                                                             const double y_dbl = y_ptr_ != nullptr ? y_ptr_[b + k] : y_scalar_;
                                                             const double sigma_dbl = sigma_vals[k];
                                                             const double scaled_diff = (y_dbl - mu_vals[k]) / (sigma_dbl * stan::math::SQRT_TWO);
                                                             //// (stock's cdf_n, its four branches in its order)
                                                             double cdf_n;
                                                             if (scaled_diff < -37.5 * stan::math::INV_SQRT_TWO) {
                                                                   cdf_n = 0.0;
                                                             } else if (scaled_diff < -5.0 * stan::math::INV_SQRT_TWO) {
                                                                   cdf_n = 0.5 * stan::math::erfc(-scaled_diff);
                                                             } else if (scaled_diff > 8.25 * stan::math::INV_SQRT_TWO) {
                                                                   cdf_n = 1;
                                                             } else {
                                                                   cdf_n = 0.5 * (1.0 + stan::math::erf(scaled_diff));
                                                             }
                                                             const bool under_the_lowest_branch = scaled_diff < -37.5 * stan::math::INV_SQRT_TWO;
                                                             const double rep_deriv = under_the_lowest_branch ? 0.0 : stan::math::INV_SQRT_TWO_PI * std::exp(-scaled_diff * scaled_diff) / (cdf_n * sigma_dbl);
                                                             mu_adjs[k] = seed * ((-rep_deriv) * cdf);
                                                             sigma_adjs[k] = seed * ((-(rep_deriv * scaled_diff * stan::math::SQRT_TWO)) * cdf);
                                                       }
                                                 });

      }

};

template <typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> normal_cdf_by_chunks(const T_y& y,
                                                              const T_loc& mu,
                                                              const T_scale& sigma) {

      using stan::math::INV_SQRT_TWO;
      using stan::math::INV_SQRT_TWO_PI;
      using stan::math::SQRT_TWO;
      static constexpr const char* function = "normal_cdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu,
                                         "Scale parameter", sigma);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma));
      //// (cut EX68: TH2 streaming when mu and sigma are both pure-numbers held DAGs (two places) and y numbers that
      ////  persist (guard 1); any other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_loc>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_same<std::decay_t<T_scale>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex68_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex68_y_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long mu_place = -1;
            long sigma_place = -1;
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(mu, R, mu_place)
                && can_stream_pure_numbers_held_operand(sigma, R, sigma_place) && mu_place != sigma_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex68_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex68_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  double cdf = 1.0;
                  bool a_y_is_nan = false;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  bool has_bad_sigma = false;
                  double first_bad_sigma = 0.0;
                  if (stream_pure_numbers_two_held_forward(mu_place,
                                                           sigma_place,
                                                           R,
                                                           stream_chunk,
                                                           [&](const long b, const long c, const double* const mu_vals, const double* const sigma_vals) {
                                                                 //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       if (std::isnan(y_dbl)) a_y_is_nan = true;
                                                                       if (!std::isfinite(mu_vals[k]) && !has_bad_mu) {
                                                                             has_bad_mu = true;
                                                                             first_bad_mu = mu_vals[k];
                                                                       }
                                                                       if (!(sigma_vals[k] > 0.0) && !has_bad_sigma) {
                                                                             has_bad_sigma = true;
                                                                             first_bad_sigma = sigma_vals[k];
                                                                       }
                                                                 }
                                                                 if (a_y_is_nan || has_bad_mu || has_bad_sigma) return;
                                                                 //// (stock's loop, row after row in its order: cdf *= cdf_n)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       const double scaled_diff = (y_dbl - mu_vals[k]) / (sigma_vals[k] * SQRT_TWO);
                                                                       //// (stock's cdf_n, its four branches in its order)
                                                                       double cdf_n;
                                                                       if (scaled_diff < -37.5 * INV_SQRT_TWO) {
                                                                             cdf_n = 0.0;
                                                                       } else if (scaled_diff < -5.0 * INV_SQRT_TWO) {
                                                                             cdf_n = 0.5 * stan::math::erfc(-scaled_diff);
                                                                       } else if (scaled_diff > 8.25 * INV_SQRT_TWO) {
                                                                             cdf_n = 1;
                                                                       } else {
                                                                             cdf_n = 0.5 * (1.0 + stan::math::erf(scaled_diff));
                                                                       }
                                                                       cdf *= cdf_n;
                                                                 }
                                                           })) {
                        //// (guard 3: Stan's checks in stock's order: y not NaN, mu finite, then sigma positive)
                        if (a_y_is_nan) stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
                        if (has_bad_mu) stan::math::check_finite(function, "Location parameter", first_bad_mu);
                        if (has_bad_sigma) stan::math::check_positive(function, "Scale parameter", first_bad_sigma);
                        return stan::math::var(new node_of_streamed_normal_cdf(cdf, mu_place, sigma_place, R, stream_chunk, y_ptr, y_sc));
                  }
            }
      }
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
      const bool a_partial_is_taken_here = y_takes_it_here || mu_takes_it_here || sigma_takes_it_here;
      double cdf = 1.0;
      bool every_row_checks = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_dbl = y_o.value(i);
                  const double mu_dbl = mu_o.value(i);
                  const double sigma_dbl = sigma_o.value(i);
                  //// (Stan's checks: y not NaN, mu finite, sigma positive)
                  every_row_checks = every_row_checks && !std::isnan(y_dbl) && std::isfinite(mu_dbl) && sigma_dbl > 0;
                  const double scaled_diff = (y_dbl - mu_dbl) / (sigma_dbl * SQRT_TWO);
                  double cdf_n;
                  if (scaled_diff < -37.5 * INV_SQRT_TWO) {
                        cdf_n = 0.0;
                  } else if (scaled_diff < -5.0 * INV_SQRT_TWO) {
                        cdf_n = 0.5 * stan::math::erfc(-scaled_diff);
                  } else if (scaled_diff > 8.25 * INV_SQRT_TWO) {
                        cdf_n = 1;
                  } else {
                        cdf_n = 0.5 * (1.0 + stan::math::erf(scaled_diff));
                  }
                  cdf *= cdf_n;
                  //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in
                  ////  the reverse, from the lines below)
                  if (a_partial_is_taken_here) {
                        const double rep_deriv
                            = (scaled_diff < -37.5 * INV_SQRT_TWO)
                                  ? 0.0
                                  : INV_SQRT_TWO_PI * std::exp(-scaled_diff * scaled_diff) / (cdf_n * sigma_dbl);
                        if constexpr (y_has_vars) {
                              if (y_takes_it_here) y_o.take_the_partial(i, rep_deriv);
                        }
                        if constexpr (mu_has_vars) {
                              if (mu_takes_it_here) mu_o.take_the_partial(i, -rep_deriv);
                        }
                        if constexpr (sigma_has_vars) {
                              if (sigma_takes_it_here) sigma_o.take_the_partial(i, -rep_deriv * scaled_diff * SQRT_TWO);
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
      //// (Stan's last step: every partial of every operand times the product cdf, chunk by chunk)
      for (int k = 0; k < 3; k++) {
            operand_run_by_chunks& o_k = o[k];
            if (!o_k.has_vars) continue;
            if (!o_k.is_a_column) {
                  o_k.partial_of_the_scalar *= cdf;
                  continue;
            }
            //// (now the factor of its partials, applied in the reverse; no second pass over the store)
            o_k.factor_of_the_partials *= cdf;
            // for (long s = 0; s < R; s += rows_of_a_chunk) {
            //       const long e = std::min(R, s + rows_of_a_chunk);
            //       for (long i = s; i < e; i++) o_k.partials[i] *= cdf;
            // }
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of normal_cdf before the product (prim/prob/normal_cdf.hpp :72-100), as the element loop
            ////  above takes them: scaled_diff = (y - mu) / (sigma sqrt 2), cdf_n by its four ranges, rep_deriv =
            ////  exp(-scaled_diff^2) / (sqrt(2 pi) cdf_n sigma) (0 below -37.5 / sqrt 2): rep_deriv for y, -rep_deriv for
            ////  mu, -rep_deriv scaled_diff sqrt 2 for sigma; the product cdf is each column's factor_of_the_partials
            ////  (:89 above), applied by the reverse; the operands' values from their own records, nothing captured)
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
                        double cdf_n;
                        if (scaled_diff < -37.5 * stan::math::INV_SQRT_TWO) {
                              cdf_n = 0.0;
                        } else if (scaled_diff < -5.0 * stan::math::INV_SQRT_TWO) {
                              cdf_n = 0.5 * stan::math::erfc(-scaled_diff);
                        } else if (scaled_diff > 8.25 * stan::math::INV_SQRT_TWO) {
                              cdf_n = 1;
                        } else {
                              cdf_n = 0.5 * (1.0 + stan::math::erf(scaled_diff));
                        }
                        const double rep_deriv
                            = (scaled_diff < -37.5 * stan::math::INV_SQRT_TWO)
                                  ? 0.0
                                  : stan::math::INV_SQRT_TWO_PI * std::exp(-scaled_diff * scaled_diff) / (cdf_n * sigma_dbl);
                        if (y_room != nullptr) y_room[i - s] = rep_deriv;
                        if (mu_room != nullptr) mu_room[i - s] = -rep_deriv;
                        if (sigma_room != nullptr) sigma_room[i - s] = -rep_deriv * scaled_diff * stan::math::SQRT_TWO;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(cdf, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(cdf, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
