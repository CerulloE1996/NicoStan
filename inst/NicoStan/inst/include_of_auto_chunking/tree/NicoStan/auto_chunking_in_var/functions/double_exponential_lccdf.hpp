#pragma once
//// double_exponential_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/double_exponential_lccdf.hpp (its stock body), in its order,
//// written into the store of the evaluation made once, with Stan's inv_sigma of a row worked out in that row instead of
//// Stan's VectorBuilder. The forward runs the value and each row's partials chunk by chunk; the one node's reverse adds
//// the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/double_exponential_lccdf_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX4 d: Task 20b streaming node of double_exponential_lccdf over a pure-numbers held mu, the WB1 form
////  (weibull_lccdf.hpp): 8 scalar and pointer fields on Stan's arena, nothing of R. Sigma's partial, stock's
////  partials<2> += rep_deriv * scaled_diff, summed in the forward; mu's, stock's partials<1> += rep_deriv, worked out
////  again in the reverse row by row as stock's loop (prim/prob/double_exponential_lccdf.hpp))
class node_of_streamed_double_exponential_lccdf final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      stan::math::vari* const sigma_vi_;
      const double sigma_value_;
      const double d_sigma_;

      node_of_streamed_double_exponential_lccdf(const double value,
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
            const double inv_sigma = stan::math::inv(sigma_value_);
            const double pos_seed_inv = seed * inv_sigma;
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_v(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> out(adjs, m);
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr_ + b, m);
                                                         const auto is_neg_inf = (y_v == stan::math::NEGATIVE_INFTY);
                                                         const auto z_safe = is_neg_inf.select(0.0, (y_v - mu_v) * inv_sigma);
                                                         out = (-z_safe.abs()).exp();
                                                         out = is_neg_inf.select(0.0, pos_seed_inv * (z_safe < 0.0).select(out / (2.0 - out), 1.0));
                                                   } else {
                                                         if (y_scalar_ == stan::math::NEGATIVE_INFTY) {
                                                               out.setZero();
                                                               return;
                                                         }
                                                         const auto z = (y_scalar_ - mu_v) * inv_sigma;
                                                         out = (-z.abs()).exp();
                                                         out = pos_seed_inv * (z < 0.0).select(out / (2.0 - out), 1.0);
                                                   }
                                             });

      }

};

template <typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> double_exponential_lccdf_by_chunks(const T_y& y,
                                                                            const T_loc& mu,
                                                                            const T_scale& sigma) {

      using stan::math::inv;
      using stan::math::LOG_HALF;
      using stan::math::log1m;
      using std::exp;
      static constexpr const char* function = "double_exponential_lccdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale Parameter",
                                         sigma);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma));
      //// (cut EX4 d: Task 20b streaming when mu is a pure-numbers held DAG, y numbers that persist (guard 1), sigma a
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
            constexpr bool ex4_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            constexpr bool ex4_sigma_has_vars = stan::is_var<std::decay_t<T_scale>>::value;
            const double sigma_dbl = stan::math::value_of(sigma);
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex4_y_is_a_number) {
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
                        if constexpr (ex4_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex4_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  //// (guard 2: sigma's node noted when a chunk is open)
                  if constexpr (ex4_sigma_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), sigma.vi_);
                        }
                  }
                  const double inv_sigma = stan::math::inv(sigma_dbl);
                  const long chunk_cap = std::min(R, stream_chunk);
                  double* const e_buf = ::nico::auto_chunking::numbers_of_the_evaluation(chunk_cap);
                  double ccdf_log = 0.0;
                  double d_sigma = 0.0;
                  bool a_y_of_nan = false;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             if (has_bad_mu == false) {
                                                                   for (long k = 0L; k < c; k += 1L) {
                                                                         if (std::isfinite(vals[k]) == false) {
                                                                               has_bad_mu = true;
                                                                               first_bad_mu = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             if (y_ptr != nullptr) {
                                                                   for (long k = 0L; k < c; k += 1L) {
                                                                         if (std::isnan(y_ptr[b + k])) a_y_of_nan = true;
                                                                   }
                                                             } else if (std::isnan(y_sc)) {
                                                                   a_y_of_nan = true;
                                                             }
                                                             if (a_y_of_nan || has_bad_mu) return;
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_v(vals, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> e_arr(e_buf, c);
                                                             if (y_ptr != nullptr) {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, c);
                                                                   const auto is_neg_inf = (y_v == stan::math::NEGATIVE_INFTY);
                                                                   const auto z_safe = is_neg_inf.select(0.0, (y_v - mu_v) * inv_sigma);
                                                                   e_arr = (-z_safe.abs()).exp();
                                                                   ccdf_log += is_neg_inf.select(0.0, (z_safe < 0.0).select((-0.5 * e_arr).log1p(), stan::math::LOG_HALF - z_safe)).sum();
                                                                   if constexpr (ex4_sigma_has_vars) {
                                                                         const auto rep_deriv = is_neg_inf.select(0.0, inv_sigma * (z_safe < 0.0).select(e_arr / (2.0 - e_arr), 1.0));
                                                                         d_sigma += (rep_deriv * z_safe).sum();
                                                                   }
                                                             } else {
                                                                   if (y_sc == stan::math::NEGATIVE_INFTY) return;
                                                                   const auto z = (y_sc - mu_v) * inv_sigma;
                                                                   e_arr = (-z.abs()).exp();
                                                                   ccdf_log += (z < 0.0).select((-0.5 * e_arr).log1p(), stan::math::LOG_HALF - z).sum();
                                                                   if constexpr (ex4_sigma_has_vars) {
                                                                         const auto rep_deriv = inv_sigma * (z < 0.0).select(e_arr / (2.0 - e_arr), 1.0);
                                                                         d_sigma += (rep_deriv * z).sum();
                                                                   }
                                                             }
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: y, then mu, then sigma (already in bounds here))
                        if (a_y_of_nan) stan::math::check_not_nan(function, "Random variable", y);
                        if (has_bad_mu) stan::math::check_finite(function, "Location parameter", first_bad_mu);
                        stan::math::vari* const sigma_vi = [&]() -> stan::math::vari* {
                              if constexpr (ex4_sigma_has_vars) {
                                    return sigma.vi_;
                              } else {
                                    return nullptr;
                              }
                        }();
                        return stan::math::var(new node_of_streamed_double_exponential_lccdf(ccdf_log, held_place, R, stream_chunk, y_ptr, y_sc,
                                                                                            sigma_vi, sigma_dbl, d_sigma));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>()
          + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operands 0, 1, 2: y, mu, sigma)
      operand_run_by_chunks o[3] = {operand_of(y, R), operand_of(mu, R), operand_of(sigma, R)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& sigma_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (Stan's VectorBuilder inv_sigma is as long as sigma: a scalar sigma's inv(sigma) is worked out once, here,
      ////  before the chunks, as stock does; a column's stays one a row)
      constexpr bool sigma_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      const double inv_sigma_of_a_scalar = sigma_is_a_scalar ? inv(sigma_o.number) : 0.0;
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
                  // const double inv_sigma = inv(sigma_dbl);
                  const double inv_sigma = sigma_is_a_scalar ? inv_sigma_of_a_scalar : inv(sigma_dbl);
                  const double scaled_diff = (y_dbl - mu_dbl) * inv_sigma;
                  const double rep_deriv = y_dbl < mu_dbl ? inv_sigma * inv(2 * exp(-scaled_diff) - 1) : inv_sigma;
                  if (y_dbl < mu_dbl) {
                        ccdf_log += log1m(0.5 * exp(scaled_diff));
                  } else {
                        ccdf_log += LOG_HALF - scaled_diff;
                  }
                  if constexpr (y_has_vars) y_o.take_the_partial(n, -rep_deriv);
                  if constexpr (mu_has_vars) mu_o.take_the_partial(n, rep_deriv);
                  if constexpr (sigma_has_vars) sigma_o.take_the_partial(n, rep_deriv * scaled_diff);
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(ccdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
