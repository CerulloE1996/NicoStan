#pragma once
//// lognormal_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/lognormal_cdf.hpp, term for term and in its order, written into the store of
//// the evaluation made once instead of the containers Stan makes. A cdf is a product over the rows and Stan's partials
//// read it (rep_deriv = -cdf * ...), so the forward runs two passes of the chunks (as dirichlet_lpdf): pass 1 Stan's
//// checks and cdf = prod(cdf_n); pass 2 each row's terms again and its partials, Stan's formulas. The one node's
//// reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/lognormal_cdf_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX60: the streaming node of lognormal_cdf over a pure-numbers held mu, sigma a scalar with an adjoint or a
////  number, the EX1b form (weibull_lcdf.hpp): 9 scalar and pointer fields on Stan's arena, nothing of R. Sigma's
////  partial, stock's sum of rep_deriv * scaled_diff * SQRT_TWO, summed in the forward; mu's, stock's partials<1> =
////  rep_deriv = -cdf * INV_SQRT_TWO_PI * exp_m_sq_diff / (sigma * cdf_n) (prim/prob/lognormal_cdf.hpp), worked out
////  again in the reverse row by row; cdf kept from the forward)
class node_of_streamed_lognormal_cdf_held_mu final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      stan::math::vari* const sigma_vi_;
      const double sigma_value_;
      const double d_sigma_;
      const double cdf_;

      node_of_streamed_lognormal_cdf_held_mu(const double value,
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
            d_sigma_(d_sigma),
            cdf_(value) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            //// (guard 2: sigma's add before the seeded pass returns, so that pass sees it)
            if (sigma_vi_ != nullptr) sigma_vi_->adj_ += adj_ * d_sigma_;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double cdf = cdf_;
            const double sigma_dbl = sigma_value_;
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double y_dbl = y_ptr_ != nullptr ? y_ptr_[b + k] : y_scalar_;
                                                         const double scaled_diff = (std::log(y_dbl) - vals[k]) / (sigma_dbl * stan::math::SQRT_TWO);
                                                         const double cdf_n = 0.5 * stan::math::erfc(-scaled_diff);
                                                         const double exp_m_sq_diff = std::exp(-scaled_diff * scaled_diff);
                                                         adjs[k] = seed * (-cdf * stan::math::INV_SQRT_TWO_PI * exp_m_sq_diff / (sigma_dbl * cdf_n));
                                                   }
                                             });

      }

};

template <typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> lognormal_cdf_by_chunks(const T_y& y,
                                                                 const T_loc& mu,
                                                                 const T_scale& sigma) {

      using stan::math::erfc;
      using stan::math::exp;
      using stan::math::log;
      using stan::math::INV_SQRT_TWO_PI;
      using stan::math::SQRT_TWO;
      static constexpr const char* function = "lognormal_cdf";
      //// (Stan's lognormal_cdf reads the operands as columns of one size; the sizes checked here so no row is read
      ////  past an operand's end)
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale parameter",
                                         sigma);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma));
      //// (cut EX60: streaming when mu is a pure-numbers held DAG, y numbers that persist (guard 1), sigma a scalar with
      ////  an adjoint or a number; any other operands, a sigma out of bounds, or a stream the helper does not take, take
      ////  the path below)
      if constexpr (std::is_same<std::decay_t<T_loc>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_scale>>::value || stan::is_var<std::decay_t<T_scale>>::value)
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex60_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            constexpr bool ex60_sigma_has_vars = stan::is_var<std::decay_t<T_scale>>::value;
            const double sigma_dbl = stan::math::value_of(sigma);
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex60_y_is_a_number) {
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
                        if constexpr (ex60_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex60_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  //// (guard 2: sigma's node noted when a chunk is open)
                  if constexpr (ex60_sigma_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), sigma.vi_);
                        }
                  }
                  double cdf = 1.0;
                  double sum_for_sigma = 0.0;
                  bool a_y_negative = false;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  bool a_y_is_zero = false;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             //// (guard 3: Stan's checks and stock's early return on the chunk; a chunk that meets one is not computed)
                                                             for (long k = 0; k < c; k++) {
                                                                   const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                   if (!(y_dbl >= 0.0)) a_y_negative = true;
                                                                   if (!std::isfinite(vals[k]) && !has_bad_mu) {
                                                                         has_bad_mu = true;
                                                                         first_bad_mu = vals[k];
                                                                   }
                                                                   if (y_dbl == 0) a_y_is_zero = true;
                                                             }
                                                             if (a_y_negative || has_bad_mu || a_y_is_zero) return;
                                                             //// (stock's cdf = prod(cdf_n), row by row; sigma's factor of each row's rep_deriv * scaled_diff
                                                             ////  * SQRT_TWO, the -cdf taken out, summed for the one sigma)
                                                             for (long k = 0; k < c; k++) {
                                                                   const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                   const double scaled_diff = (std::log(y_dbl) - vals[k]) / (sigma_dbl * SQRT_TWO);
                                                                   const double cdf_n = 0.5 * stan::math::erfc(-scaled_diff);
                                                                   cdf *= cdf_n;
                                                                   if constexpr (ex60_sigma_has_vars) {
                                                                         const double exp_m_sq_diff = std::exp(-scaled_diff * scaled_diff);
                                                                         sum_for_sigma += INV_SQRT_TWO_PI * exp_m_sq_diff / (sigma_dbl * cdf_n) * scaled_diff * SQRT_TWO;
                                                                   }
                                                             }
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: y non-negative, then mu finite (sigma already in bounds here))
                        if (a_y_negative) stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
                        if (has_bad_mu) stan::math::check_finite(function, "Location parameter", first_bad_mu);
                        //// (stock's early return, every partial 0: any y of 0 -> 0)
                        if (a_y_is_zero) return stan::math::var(0.0);
                        stan::math::vari* const sigma_vi = [&]() -> stan::math::vari* {
                              if constexpr (ex60_sigma_has_vars) {
                                    return sigma.vi_;
                              } else {
                                    return nullptr;
                              }
                        }();
                        return stan::math::var(new node_of_streamed_lognormal_cdf_held_mu(cdf, held_place, R, stream_chunk, y_ptr, y_sc, sigma_vi,
                                                                                         sigma_dbl, -cdf * sum_for_sigma));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>()
          + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && stan::is_constant_all<T_scale>::value);
      //// (cut CF1l, as CF1w: every column of vars is of kind 3, its stock line, cdf inside, worked out in the reverse once
      ////  cdf is known; the kind chosen before, kept)
      // const int kind_of_the_partials
      //     = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
      //           ? 3 : 0;
      (void)columns_of_numbers;
      const int kind_of_the_partials = columns_of_vars > 0 ? 3 : 0;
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
      //// (pass 1, chunk by chunk: Stan's checks and cdf = prod(cdf_n), cdf_n = 0.5 * erfc(-scaled_diff))
      double cdf = 1.0;
      bool every_row_checks = true;
      bool a_y_is_zero = false;
      //// (Stan's own Eigen body of lognormal_cdf on each chunk, term for term, in one pass: log_y = log(y),
      ////  scaled_diff = (log_y - mu) / (sigma SQRT_TWO), cdf_n = 0.5 erfc(-scaled_diff) (Stan's scalar erfc on each
      ////  element, as apply_scalar_unary runs it), cdf = prod(cdf_n), exp_m_sq_diff = exp(-scaled_diff scaled_diff),
      ////  rep_deriv without its factor cdf (-INV_SQRT_TWO_PI exp_m_sq_diff / (sigma cdf_n)) and the partials; the
      ////  factor cdf of every partial put on in the reverse; its to_ref intermediates held in the one workspace of the
      ////  chunks, taken once and reused for every chunk)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_scaled_diff, w_cdf_n, w_rep_deriv;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, n);
            //// (Stan's checks: y nonnegative; mu finite; sigma positive finite; then any y == 0 returns 0)
            every_row_checks = every_row_checks && every_one_of(y_val >= 0.0)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity));
            a_y_is_zero = a_y_is_zero || any_one_of(y_val == 0.0);
            if (!every_row_checks || a_y_is_zero) continue;
            const auto scaled_diff = w_scaled_diff.hold((log_of(y_val) - mu_val) / (sigma_val * SQRT_TWO), n);
            const auto cdf_n = [&]() {
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(scaled_diff)>>::value) {
                        return w_cdf_n.hold(0.5 * stan::math::erfc(-static_cast<double>(scaled_diff)), n);
                  } else {
                        return w_cdf_n.hold(0.5 * (-scaled_diff).unaryExpr([](const double x) { return stan::math::erfc(x); }), n);
                  }
            }();
            if constexpr (std::is_arithmetic<std::decay_t<decltype(cdf_n)>>::value) {
                  cdf *= cdf_n;
            } else {
                  cdf *= cdf_n.prod();
            }
            //// (cut CF1l: no partial here, as cdf is not known yet; the one-number operands after the chunks, every column
            ////  in the reverse. The block before, kept, never compiled)
            (void)y_takes_it_here;
            (void)mu_takes_it_here;
            (void)sigma_takes_it_here;
#if 0
            if (y_takes_it_here || mu_takes_it_here || sigma_takes_it_here) {
                  const auto rep_deriv = w_rep_deriv.hold(
                      -INV_SQRT_TWO_PI * exp_of(-scaled_diff * scaled_diff) / (sigma_val * cdf_n), n);
                  if constexpr (y_has_vars) take_the_partials_of_the_chunk(y_o, s, n, -rep_deriv / y_val);
                  if constexpr (mu_has_vars) take_the_partials_of_the_chunk(mu_o, s, n, rep_deriv);
                  if constexpr (sigma_has_vars) {
                        take_the_partials_of_the_chunk(sigma_o, s, n, rep_deriv * scaled_diff * SQRT_TWO);
                  }
            }
#endif  //// (end of the forward's partials before cut CF1l)
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      if (a_y_is_zero) {
            return stan::math::var(0.0);
      }
      //// (the factor cdf of every partial, Stan's rep_deriv = -cdf ..., applied in the reverse: no second pass)
      //// (cut CF1l, as CF1w: no factor on any partial. A one-number operand with vars takes stock's line with cdf
      ////  inside, rep_deriv = -cdf INV_SQRT_TWO_PI exp(-scaled_diff^2) / (sigma cdf_n), summed as stock's broadcast
      ////  does, in a second pass of the chunks on the forward's own pieces; every column of vars is of kind 3, its line
      ////  in the reverse below. The factor put on before, kept)
      // times_every_partial(o, cdf);
      const bool y_is_one_number = y_has_vars && !y_o.is_a_column;
      const bool mu_is_one_number = mu_has_vars && !mu_o.is_a_column;
      const bool sigma_is_one_number = sigma_has_vars && !sigma_o.is_a_column;
      if (y_is_one_number || mu_is_one_number || sigma_is_one_number) {
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  fill_the_rows_of(y_o, y, s, m);
                  fill_the_rows_of(mu_o, mu, s, m);
                  fill_the_rows_of(sigma_o, sigma, s, m);
                  const auto y_val = values_of_the_chunk(y_o, y, s, m);
                  const auto mu_val = values_of_the_chunk(mu_o, mu, s, m);
                  const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, m);
                  const auto scaled_diff = w_scaled_diff.hold((log_of(y_val) - mu_val) / (sigma_val * SQRT_TWO), m);
                  const auto cdf_n = [&]() {
                        if constexpr (std::is_arithmetic<std::decay_t<decltype(scaled_diff)>>::value) {
                              return w_cdf_n.hold(0.5 * stan::math::erfc(-static_cast<double>(scaled_diff)), m);
                        } else {
                              return w_cdf_n.hold(0.5 * (-scaled_diff).unaryExpr([](const double x) { return stan::math::erfc(x); }), m);
                        }
                  }();
                  const auto rep_deriv = w_rep_deriv.hold(-cdf * INV_SQRT_TWO_PI * exp_of(-scaled_diff * scaled_diff) / (sigma_val * cdf_n), m);
                  if (y_is_one_number) y_o.partial_of_the_scalar += sum_of_the_chunk(-rep_deriv / y_val, m);
                  if (mu_is_one_number) mu_o.partial_of_the_scalar += sum_of_the_chunk(rep_deriv, m);
                  if (sigma_is_one_number) sigma_o.partial_of_the_scalar += sum_of_the_chunk(rep_deriv * scaled_diff * SQRT_TWO, m);
            }
      }
      //// (the two passes of one element at a time this body replaces, kept; neither runs)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_val = y_o.value(i);
                  const double mu_val = mu_o.value(i);
                  const double sigma_val = sigma_o.value(i);
                  //// (Stan's checks: y nonnegative; mu finite; sigma positive finite; then any y == 0 returns 0)
                  const bool row_checks = y_val >= 0 && std::isfinite(mu_val) && std::isfinite(sigma_val)
                      && sigma_val > 0;
                  every_row_checks = every_row_checks && row_checks;
                  a_y_is_zero = a_y_is_zero || y_val == 0;
                  if (!row_checks || y_val == 0) continue;
                  const double log_y = log(y_val);
                  const double scaled_diff = (log_y - mu_val) / (sigma_val * SQRT_TWO);
                  const double cdf_n = 0.5 * erfc(-scaled_diff);
                  cdf *= cdf_n;
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      if (a_y_is_zero) {
            return stan::math::var(0.0);
      }
      //// (pass 2, chunk by chunk: each row's terms again and Stan's partials, rep_deriv = -cdf * INV_SQRT_TWO_PI
      ////  * exp(-scaled_diff^2) / (sigma * cdf_n))
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            for (long i = s; i < e; i++) {
                  const double y_val = y_o.value(i);
                  const double mu_val = mu_o.value(i);
                  const double sigma_val = sigma_o.value(i);
                  const double log_y = log(y_val);
                  const double scaled_diff = (log_y - mu_val) / (sigma_val * SQRT_TWO);
                  const double cdf_n = 0.5 * erfc(-scaled_diff);
                  const double exp_m_sq_diff = exp(-scaled_diff * scaled_diff);
                  const double rep_deriv = -cdf * INV_SQRT_TWO_PI * exp_m_sq_diff / (sigma_val * cdf_n);
                  if constexpr (y_has_vars) y_o.take_the_partial(i, -rep_deriv / y_val);
                  if constexpr (mu_has_vars) mu_o.take_the_partial(i, rep_deriv);
                  if constexpr (sigma_has_vars) sigma_o.take_the_partial(i, rep_deriv * scaled_diff * SQRT_TWO);
            }
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of lognormal_cdf without their factor cdf, which times_every_partial above puts on, as
            ////  the chunk loop above takes them: -rep_deriv / y for y, rep_deriv for mu, rep_deriv scaled_diff SQRT_TWO
            ////  for sigma, with scaled_diff = (log(y) - mu) / (sigma SQRT_TWO), cdf_n = 0.5 erfc(-scaled_diff) and
            ////  rep_deriv = -INV_SQRT_TWO_PI exp(-scaled_diff scaled_diff) / (sigma cdf_n) (prim/prob/lognormal_cdf.hpp
            ////  :59-82); the operands' values from their own records, nothing captured)
            //// (cut CF1l: the lines keep cdf, one number, and take stock's rep_deriv = -cdf INV_SQRT_TWO_PI exp_m_sq_diff /
            ////  (sigma cdf_n), cdf first (:73-75); the line without cdf, kept as a comment below)
            const auto lines = [cdf, room_of_scaled_diff = w_scaled_diff.place, room_of_cdf_n = w_cdf_n.place](const operand_run_by_chunks* operands,
                                                                                                             const long s,
                                                                                                             const long m,
                                                                                                             double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& sigma_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const mu_room = rooms[1];
                  double* const sigma_room = rooms[2];
                  //// (cut KL1ln: stock's to_ref sequence (prim/prob/lognormal_cdf.hpp :55-83), each one assignment of its own:
                  ////  scaled_diff = (log(y) - mu) / (sigma SQRT_TWO) into the forward's own piece, cdf_n = 0.5 erfc(-scaled_diff)
                  ////  into its own, rep_deriv = -cdf INV_SQRT_TWO_PI exp(-scaled_diff scaled_diff) / (sigma cdf_n) into mu's
                  ////  partial room (else sigma's, else cdf_n's piece), then y's and sigma's lines. A column with no plain values
                  ////  has its chunk's values copied first into a room read before it is written. A one-number operand is its
                  ////  double, stock's scalar log. The row loop of std::log / std::exp before, gone)
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (mu_r.is_a_column && m > 0) (void)mu_r.value(s);
                  if (sigma_r.is_a_column && m > 0) (void)sigma_r.value(s);
                  const bool y_is_held_here = y_r.is_a_column && y_r.plain_values == nullptr;
                  const bool mu_is_held_here = mu_r.is_a_column && mu_r.plain_values == nullptr;
                  const bool sigma_is_held_here = sigma_r.is_a_column && sigma_r.plain_values == nullptr;
                  double* const room_of_rep_deriv = (mu_room != nullptr) ? mu_room : ((sigma_room != nullptr) ? sigma_room : room_of_cdf_n);
                  double* const room_of_a_held_y = (y_room != nullptr) ? y_room : room_of_scaled_diff;
                  double* const room_of_a_held_mu = room_of_cdf_n;
                  double* const room_of_a_held_sigma = (sigma_room != nullptr) ? sigma_room : mu_room;
                  const bool the_rooms_are_there = room_of_scaled_diff != nullptr && room_of_cdf_n != nullptr
                                                   && (!sigma_is_held_here || room_of_a_held_sigma != nullptr);
                  if (m > 0 && the_rooms_are_there) {
                        if (y_is_held_here) {
                              for (long i = 0; i < m; i++) room_of_a_held_y[i] = y_r.value(s + i);
                        }
                        if (mu_is_held_here) {
                              for (long i = 0; i < m; i++) room_of_a_held_mu[i] = mu_r.value(s + i);
                        }
                        if (sigma_is_held_here) {
                              for (long i = 0; i < m; i++) room_of_a_held_sigma[i] = sigma_r.value(s + i);
                        }
                        const double* const values_of_y = y_is_held_here ? room_of_a_held_y : y_r.plain_values + (y_r.is_a_column ? s : 0);
                        const double* const values_of_mu = mu_is_held_here ? room_of_a_held_mu : mu_r.plain_values + (mu_r.is_a_column ? s : 0);
                        const double* const values_of_sigma
                            = sigma_is_held_here ? room_of_a_held_sigma : sigma_r.plain_values + (sigma_r.is_a_column ? s : 0);
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& mu_val, const auto& sigma_val) {
                              const auto log_y = [&]() {
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(y_val)>>::value) {
                                          return std::log(static_cast<double>(y_val));
                                    } else {
                                          return y_val.log();
                                    }
                              }();
                              if constexpr (std::is_arithmetic<std::decay_t<decltype((log_y - mu_val) / (sigma_val * SQRT_TWO))>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("lognormal_cdf's lines with every operand a number", m);
                              } else {
                                    Eigen::Map<Eigen::Array<double, -1, 1>> scaled_diff(room_of_scaled_diff, m);
                                    scaled_diff = (log_y - mu_val) / (sigma_val * SQRT_TWO);
                                    Eigen::Map<Eigen::Array<double, -1, 1>> cdf_n(room_of_cdf_n, m);
                                    cdf_n = 0.5 * (-scaled_diff).unaryExpr([](const double x) { return stan::math::erfc(x); });
                                    if (y_room != nullptr || mu_room != nullptr || sigma_room != nullptr) {
                                          Eigen::Map<Eigen::Array<double, -1, 1>> rep_deriv(room_of_rep_deriv, m);
                                          rep_deriv = -cdf * INV_SQRT_TWO_PI * (-scaled_diff * scaled_diff).exp() / (sigma_val * cdf_n);
                                          if (y_room != nullptr) {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = -rep_deriv / y_val;
                                          }
                                          if (sigma_room != nullptr) {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m) = rep_deriv * scaled_diff * SQRT_TWO;
                                          }
                                    }
                              }
                        };
                        const auto with_sigma = [&](const auto& y_val, const auto& mu_val) {
                              if (sigma_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, mu_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_sigma, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, mu_val, sigma_r.value(s));
                              }
                        };
                        const auto with_mu = [&](const auto& y_val) {
                              if (mu_r.is_a_column) {
                                    with_sigma(y_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_mu, m));
                              } else {
                                    with_sigma(y_val, mu_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_mu(Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_y, m));
                        } else {
                              with_mu(y_r.value(s));
                        }
                        return;
                  }
                  //// (a chunk the lines above cannot take, a held column with no room for its values, stops by name)
                  if (m > 0) {
                        ::nico::auto_chunking::never_run_unchunked("lognormal_cdf's lines with a held column and no room for its values", m);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(cdf, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(cdf, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
