#pragma once
//// cauchy_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/cauchy_lccdf.hpp (its stock body), in its order, written into the store of
//// the evaluation made once. The forward runs the value and each row's partials chunk by chunk; the one node's reverse
//// adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/cauchy_lccdf_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX2 c: Task 20b streaming node of cauchy_lccdf over a pure-numbers held mu, the WB1 form
////  (weibull_lccdf.hpp): 8 scalar and pointer fields on Stan's arena, nothing of R. Sigma's partial, stock's
////  partials<2> += rep_deriv * z, summed in the forward; mu's, stock's partials<1> += rep_deriv, worked out again in
////  the reverse row by row as stock's loop (prim/prob/cauchy_lccdf.hpp))
class node_of_streamed_cauchy_lccdf final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      stan::math::vari* const sigma_vi_;
      const double sigma_value_;
      const double d_sigma_;

      node_of_streamed_cauchy_lccdf(const double value,
                                    const long mu_place,
                                    const long R,
                                    const long rows_of_a_chunk,
                                    const double* const y_ptr,
                                    const double y_scalar,
                                    stan::math::vari* const sigma_vi,
                                    const double sigma_value,
                                    const double d_sigma)
          : stan::math::vari(value),
            mu_place_(mu_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            sigma_vi_(sigma_vi),
            sigma_value_(sigma_value),
            d_sigma_(d_sigma) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            //// (guard 2: sigma's add before the seeded pass returns, so that pass sees it)
            if (sigma_vi_ != nullptr) sigma_vi_->adj_ += adj_ * d_sigma_;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double sigma_dbl = sigma_value_;
            const double sigma_inv_dbl = 1.0 / sigma_value_;
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double y_dbl = y_ptr_ != nullptr ? y_ptr_[b + k] : y_scalar_;
                                                         const double z = (y_dbl - vals[k]) * sigma_inv_dbl;
                                                         const double Pn = 0.5 - stan::math::atan(z) / stan::math::pi();
                                                         const double rep_deriv = 1.0 / (Pn * stan::math::pi() * (z * z * sigma_dbl + sigma_dbl));
                                                         adjs[k] = seed * rep_deriv;
                                                   }
                                             });

      }

};

template <typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> cauchy_lccdf_by_chunks(const T_y& y,
                                                                const T_loc& mu,
                                                                const T_scale& sigma) {

      using stan::math::atan;
      using stan::math::log;
      using stan::math::pi;
      static constexpr const char* function = "cauchy_lccdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale Parameter",
                                         sigma);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma));
      //// (cut EX2 c: Task 20b streaming when mu is a pure-numbers held DAG, y numbers that persist (guard 1), sigma a
      ////  scalar with an adjoint or a number; any other operands, a sigma out of bounds, or a stream the helper does
      ////  not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_loc>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_scale>>::value || stan::is_var<std::decay_t<T_scale>>::value)
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex2_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            constexpr bool ex2_sigma_has_vars = stan::is_var<std::decay_t<T_scale>>::value;
            const double sigma_dbl = stan::math::value_of(sigma);
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex2_y_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && y_persists && std::isfinite(sigma_dbl) && sigma_dbl > 0.0
                && can_stream_pure_numbers_held_operand(mu, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex2_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex2_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  //// (guard 2: sigma's node noted when a chunk is open)
                  if constexpr (ex2_sigma_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), sigma.vi_);
                        }
                  }
                  const double sigma_inv_dbl = 1.0 / sigma_dbl;
                  double ccdf_log = 0.0;
                  double d_sigma = 0.0;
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
                                                                   const double z = (y_dbl - vals[k]) * sigma_inv_dbl;
                                                                   const double Pn = 0.5 - stan::math::atan(z) / stan::math::pi();
                                                                   ccdf_log += std::log(Pn);
                                                                   if constexpr (ex2_sigma_has_vars) {
                                                                         const double rep_deriv = 1.0 / (Pn * stan::math::pi() * (z * z * sigma_dbl + sigma_dbl));
                                                                         d_sigma += rep_deriv * z;
                                                                   }
                                                             }
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: y, then mu, then sigma (already in bounds here))
                        if (a_y_of_nan) stan::math::check_not_nan(function, "Random variable", y);
                        if (has_bad_mu) stan::math::check_finite(function, "Location parameter", first_bad_mu);
                        stan::math::vari* const sigma_vi = [&]() -> stan::math::vari* {
                              if constexpr (ex2_sigma_has_vars) {
                                    return sigma.vi_;
                              } else {
                                    return nullptr;
                              }
                        }();
                        return stan::math::var(new node_of_streamed_cauchy_lccdf(ccdf_log, held_place, R, stream_chunk, y_ptr, y_sc,
                                                                                sigma_vi, sigma_dbl, d_sigma));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>()
          + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (the partials of a column kept in the store of the evaluation (kind 0) while one operand's R of them fit in one
      ////  chunk's bytes; past it, worked out again by the reverse chunk by chunk from Stan's own partial lines below
      ////  (kind 3), as inv_gamma_lpdf.hpp:29-44; kind 3 only when its columns of vars outnumber its columns of numbers,
      ////  which operand_of copies into the store for the reverse)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && stan::is_constant_all<T_scale>::value);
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
      double ccdf_log = 0.0;
      bool every_row_checks = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(sigma_o, sigma, s, m);
            for (long n = s; n < s + m; n++) {
                  const double y_dbl = y_o.value(n);
                  const double mu_dbl = mu_o.value(n);
                  const double sigma_dbl = sigma_o.value(n);
                  //// (Stan's checks: y not NaN; mu finite; sigma positive finite)
                  every_row_checks = every_row_checks && !std::isnan(y_dbl) && std::isfinite(mu_dbl)
                      && std::isfinite(sigma_dbl) && sigma_dbl > 0;
                  const double sigma_inv_dbl = 1.0 / sigma_dbl;
                  const double z = (y_dbl - mu_dbl) * sigma_inv_dbl;
                  const double Pn = 0.5 - atan(z) / pi();
                  ccdf_log += log(Pn);
                  if (y_takes_it_here || mu_takes_it_here || sigma_takes_it_here) {
                        const double rep_deriv = 1.0 / (Pn * pi() * (z * z * sigma_dbl + sigma_dbl));
                        if (y_takes_it_here) y_o.take_the_partial(n, -rep_deriv);
                        if (mu_takes_it_here) mu_o.take_the_partial(n, rep_deriv);
                        if (sigma_takes_it_here) sigma_o.take_the_partial(n, rep_deriv * z);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of cauchy_lccdf, as the element loop above takes them, worked out once an element for
            ////  every column asked for: -rep_deriv for y, rep_deriv for mu, rep_deriv * z for sigma, with z, Pn and
            ////  rep_deriv = 1 / (Pn pi (z z sigma + sigma)) shared; the operands' values read from their own records in
            ////  the store, nothing captured)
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
                  for (long n = s; n < s + m; n++) {
                        const double y_dbl = y_r.value(n);
                        const double mu_dbl = mu_r.value(n);
                        const double sigma_dbl = sigma_r.value(n);
                        const double sigma_inv_dbl = 1.0 / sigma_dbl;
                        const double z = (y_dbl - mu_dbl) * sigma_inv_dbl;
                        const double Pn = 0.5 - stan::math::atan(z) / stan::math::pi();
                        const double rep_deriv = 1.0 / (Pn * stan::math::pi() * (z * z * sigma_dbl + sigma_dbl));
                        if (y_room != nullptr) y_room[n - s] = -rep_deriv;
                        if (mu_room != nullptr) mu_room[n - s] = rep_deriv;
                        if (sigma_room != nullptr) sigma_room[n - s] = rep_deriv * z;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(ccdf_log,
                                                                                                                                    o,
                                                                                                                                    R,
                                                                                                                                    rows_of_a_chunk,
                                                                                                                                    partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(ccdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
