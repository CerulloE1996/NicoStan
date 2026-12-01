#pragma once
//// lognormal_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/lognormal_lccdf.hpp, term for term and in its order, written into the store
//// of the evaluation made once instead of the containers Stan makes. Each chunk runs Stan's own Eigen expressions
//// (log_y, scaled_diff, erfc_calc, log(erfc_calc), exp_m_sq_diff, rep_deriv and the partials) on the chunk's view of
//// the operands (values_of_the_chunk), its to_ref intermediates held in the one workspace of the chunks, taken once and
//// reused for every chunk. The forward runs the value (N * LOG_HALF plus a sum over the rows) and each row's partials
//// chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/lognormal_lccdf_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX2 a: Task 20b streaming node of lognormal_lccdf over a pure-numbers held mu, the WB1 form
////  (weibull_lccdf.hpp): 8 scalar and pointer fields on Stan's arena, nothing of R. Sigma's partial, stock's
////  partials<2> = rep_deriv * scaled_diff * SQRT_TWO, summed in the forward; mu's, stock's partials<1> = rep_deriv,
////  rep_deriv = SQRT_TWO_OVER_SQRT_PI * exp(-scaled_diff * scaled_diff) / (sigma_val * erfc_calc)
////  (prim/prob/lognormal_lccdf.hpp), worked out again in the reverse chunk by chunk, scaled_diff in the chain's
////  scratch of the forward (tag 2811281653L, the same size, so the same block), erfc_calc in the helper's adjs room)
class node_of_streamed_lognormal_lccdf final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      stan::math::vari* const sigma_vi_;
      const double sigma_value_;
      const double d_sigma_;

      node_of_streamed_lognormal_lccdf(const double value,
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
            const double sigma_sqrt_two = sigma_dbl * stan::math::SQRT_TWO;
            const long chunk_cap = std::min(R_, rows_of_a_chunk_);
            double* const ex2_buf
                = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281653L>>(2 * chunk_cap).data();
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_val(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> scaled_diff(ex2_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> erfc_then_adjs(adjs, m);
                                                   //// (stock's scaled_diff = (log_y - mu_val) / (sigma_val * SQRT_TWO))
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_val(y_ptr_ + b, m);
                                                         scaled_diff = (y_val.log() - mu_val) / sigma_sqrt_two;
                                                   } else {
                                                         scaled_diff = (std::log(y_scalar_) - mu_val) / sigma_sqrt_two;
                                                   }
                                                   erfc_then_adjs = scaled_diff.unaryExpr([](const double x) { return stan::math::erfc(x); });
                                                   erfc_then_adjs = seed * (stan::math::SQRT_TWO_OVER_SQRT_PI * (-scaled_diff * scaled_diff).exp() / (sigma_dbl * erfc_then_adjs));
                                             });

      }

};

template <typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> lognormal_lccdf_by_chunks(const T_y& y,
                                                                   const T_loc& mu,
                                                                   const T_scale& sigma) {

      using stan::math::erfc;
      using stan::math::exp;
      using stan::math::log;
      using stan::math::LOG_HALF;
      using stan::math::SQRT_TWO;
      using stan::math::SQRT_TWO_OVER_SQRT_PI;
      static constexpr const char* function = "lognormal_lccdf";
      //// (Stan's lognormal_lccdf reads the operands as columns of one size; the sizes checked here so no row is read
      ////  past an operand's end)
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale parameter",
                                         sigma);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma));
      //// (cut EX2 a: Task 20b streaming when mu is a pure-numbers held DAG, y numbers that persist (guard 1), sigma a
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
                  const long chunk_cap = std::min(R, stream_chunk);
                  const double sigma_sqrt_two = sigma_dbl * stan::math::SQRT_TWO;
                  //// (two chunks of doubles: scaled_diff, erfc_calc, each held apart as stock's to_ref)
                  double* const ex2_buf
                      = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281653L>>(2 * chunk_cap).data();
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
                  double sum_of_log_erfc = 0.0;
                  double d_sigma = 0.0;
                  bool a_y_below_0 = false;
                  bool a_y_of_0 = false;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_val(vals, c);
                                                             //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                             if (!has_bad_mu && !mu_val.isFinite().all()) {
                                                                   for (long k = 0; k < c; k++) {
                                                                         if (!std::isfinite(vals[k])) {
                                                                               has_bad_mu = true;
                                                                               first_bad_mu = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> scaled_diff(ex2_buf, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> erfc_calc(ex2_buf + chunk_cap, c);
                                                             if (y_ptr != nullptr) {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_val(y_ptr + b, c);
                                                                   if (!(y_val >= 0.0).all()) a_y_below_0 = true;
                                                                   //// (stock: any y of 0 gives 0, after the checks)
                                                                   if ((y_val == 0.0).any()) a_y_of_0 = true;
                                                                   if (a_y_below_0 || has_bad_mu || a_y_of_0) return;
                                                                   scaled_diff = (y_val.log() - mu_val) / sigma_sqrt_two;
                                                             } else {
                                                                   if (!(y_sc >= 0.0)) a_y_below_0 = true;
                                                                   if (y_sc == 0.0) a_y_of_0 = true;
                                                                   if (a_y_below_0 || has_bad_mu || a_y_of_0) return;
                                                                   scaled_diff = (std::log(y_sc) - mu_val) / sigma_sqrt_two;
                                                             }
                                                             //// (stock's erfc_calc = erfc(scaled_diff) on each element, then sum(log(erfc_calc)))
                                                             erfc_calc = scaled_diff.unaryExpr([](const double x) { return stan::math::erfc(x); });
                                                             add_the_sum_of_the_chunk(sum_of_log_erfc, erfc_calc.log(), c);
                                                             if constexpr (ex2_sigma_has_vars) {
                                                                   //// (stock's rep_deriv * scaled_diff * SQRT_TWO, summed for the one sigma)
                                                                   add_the_sum_of_the_chunk(d_sigma, (stan::math::SQRT_TWO_OVER_SQRT_PI * (-scaled_diff * scaled_diff).exp() / (sigma_dbl * erfc_calc)) * scaled_diff * stan::math::SQRT_TWO, c);
                                                             }
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: y, then mu, then sigma (already in bounds here))
                        if (a_y_below_0) stan::math::check_nonnegative(function, "Random variable", y);
                        if (has_bad_mu) stan::math::check_finite(function, "Location parameter", first_bad_mu);
                        //// (stock: any y of 0 returns ops_partials.build(0.0), every partial 0)
                        if (a_y_of_0) return stan::math::var(0.0);
                        stan::math::vari* const sigma_vi = [&]() -> stan::math::vari* {
                              if constexpr (ex2_sigma_has_vars) {
                                    return sigma.vi_;
                              } else {
                                    return nullptr;
                              }
                        }();
                        //// (stock's N * LOG_HALF + sum(log(erfc_calc)))
                        const double ccdf_log = static_cast<double>(R) * stan::math::LOG_HALF + sum_of_log_erfc;
                        return stan::math::var(new node_of_streamed_lognormal_lccdf(ccdf_log, held_place, R, stream_chunk, y_ptr, y_sc, sigma_vi,
                                                                                   sigma_dbl, d_sigma));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>()
          + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_loc>()
                                         + number_column_copied_under_kind_3<T_scale>();
      const int kind_of_the_partials
          = columns_of_vars > 2 && columns_of_vars > columns_of_numbers
                    && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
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
      //// (Stan's erfc of a number or of a chunk's array: Stan's scalar erfc, std::erfc, on each element, as
      ////  apply_scalar_unary runs it)
      double sum_log_erfc_calc = 0.0;
      bool every_row_checks = true;
      bool a_y_is_zero = false;
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_scaled_diff, w_erfc_calc, w_rep_deriv;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, n);
            //// (Stan's checks: y nonnegative; mu finite; sigma positive finite; then any y == 0 returns 0, Stan's
            ////  result before its maths, so the maths of such a chunk is not read)
            every_row_checks = every_row_checks && every_one_of(y_val >= 0.0)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity));
            a_y_is_zero = a_y_is_zero || any_one_of(y_val == 0.0);
            const auto scaled_diff = w_scaled_diff.hold((log_of(y_val) - mu_val) / (sigma_val * SQRT_TWO), n);
            const auto erfc_calc = w_erfc_calc.hold([&]() {
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(scaled_diff)>>::value) {
                        return std::erfc(static_cast<double>(scaled_diff));
                  } else {
                        return scaled_diff.unaryExpr([](const double x) { return std::erfc(x); });
                  }
            }(), n);
            sum_log_erfc_calc += sum_of_the_chunk(log_of(erfc_calc), n);
            //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in the
            ////  reverse, from the lines below)
            if (y_takes_it_here || mu_takes_it_here || sigma_takes_it_here) {
                  const auto rep_deriv = w_rep_deriv.hold(
                      SQRT_TWO_OVER_SQRT_PI * exp_of(-scaled_diff * scaled_diff) / (sigma_val * erfc_calc), n);
                  if (y_takes_it_here) take_the_partials_of_the_chunk(y_o, s, n, -rep_deriv / y_val);
                  if (mu_takes_it_here) take_the_partials_of_the_chunk(mu_o, s, n, rep_deriv);
                  if (sigma_takes_it_here) {
                        take_the_partials_of_the_chunk(sigma_o, s, n, rep_deriv * scaled_diff * SQRT_TWO);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long n = std::min(R - s, rows_of_a_chunk);
      //       fill_the_rows_of(y_o, y, s, n);
      //       fill_the_rows_of(mu_o, mu, s, n);
      //       fill_the_rows_of(sigma_o, sigma, s, n);
      //       for (long i = s; i < s + n; i++) {
      //             const double y_val = y_o.value(i);
      //             const double mu_val = mu_o.value(i);
      //             const double sigma_val = sigma_o.value(i);
      //             //// (Stan's checks: y nonnegative; mu finite; sigma positive finite; then any y == 0 returns 0)
      //             const bool row_checks = y_val >= 0 && std::isfinite(mu_val) && std::isfinite(sigma_val)
      //                 && sigma_val > 0;
      //             every_row_checks = every_row_checks && row_checks;
      //             a_y_is_zero = a_y_is_zero || y_val == 0;
      //             if (!row_checks || y_val == 0) {
      //                   if constexpr (y_has_vars) y_o.take_the_partial(i, 0.0);
      //                   if constexpr (mu_has_vars) mu_o.take_the_partial(i, 0.0);
      //                   if constexpr (sigma_has_vars) sigma_o.take_the_partial(i, 0.0);
      //                   continue;
      //             }
      //             const double log_y = log(y_val);
      //             const double scaled_diff = (log_y - mu_val) / (sigma_val * SQRT_TWO);
      //             const double erfc_calc = erfc(scaled_diff);
      //             sum_log_erfc_calc += log(erfc_calc);
      //             if constexpr (y_has_vars || mu_has_vars || sigma_has_vars) {
      //                   const double exp_m_sq_diff = exp(-scaled_diff * scaled_diff);
      //                   const double rep_deriv = SQRT_TWO_OVER_SQRT_PI * exp_m_sq_diff / (sigma_val * erfc_calc);
      //                   if constexpr (y_has_vars) y_o.take_the_partial(i, -rep_deriv / y_val);
      //                   if constexpr (mu_has_vars) mu_o.take_the_partial(i, rep_deriv);
      //                   if constexpr (sigma_has_vars) sigma_o.take_the_partial(i, rep_deriv * scaled_diff * SQRT_TWO);
      //             }
      //       }
      // }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      if (a_y_is_zero) {
            return stan::math::var(0.0);
      }
      //// (Stan: ccdf_log = N * LOG_HALF + sum(log(erfc_calc)))
      const double ccdf_log = static_cast<double>(R) * LOG_HALF + sum_log_erfc_calc;
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of lognormal_lccdf, as the chunk loop above takes them
            ////  (prim/prob/lognormal_lccdf.hpp :64-84): scaled_diff = (log y - mu) / (sigma sqrt 2), erfc_calc =
            ////  erfc(scaled_diff), rep_deriv = sqrt(2 / pi) exp(-scaled_diff^2) / (sigma erfc_calc): -rep_deriv / y for y,
            ////  rep_deriv for mu, rep_deriv scaled_diff sqrt 2 for sigma; the operands' values from their own records,
            ////  nothing captured)
            //// (cut KL1lnc: the lines run stock's to_ref sequence into the forward's own pieces, as KL1glc: scaled_diff
            ////  (Eigen's log of y inside it) and erfc_calc (std::erfc on each element); rep_deriv, Eigen's exp, into
            ////  erfc_calc's piece (its last read); then y, mu and sigma, each into its own room, every operand read before
            ////  any room is written but y in its own line at its own index. The row loop of std::log and std::exp before,
            ////  kept below, no longer reached)
            const auto lines = [piece_of_scaled_diff = w_scaled_diff, piece_of_erfc_calc = w_erfc_calc](const operand_run_by_chunks* operands,
                                                                                                             const long s,
                                                                                                             const long m,
                                                                                                             double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& sigma_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const mu_room = rooms[1];
                  double* const sigma_room = rooms[2];
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (mu_r.is_a_column && m > 0) (void)mu_r.value(s);
                  if (sigma_r.is_a_column && m > 0) (void)sigma_r.value(s);
                  const bool y_is_held_here = y_r.is_a_column && y_r.plain_values == nullptr;
                  const bool mu_is_held_here = mu_r.is_a_column && mu_r.plain_values == nullptr;
                  const bool sigma_is_held_here = sigma_r.is_a_column && sigma_r.plain_values == nullptr;
                  const bool the_rooms_are_there = (!y_is_held_here || y_room != nullptr) && (!mu_is_held_here || mu_room != nullptr)
                                                   && (!sigma_is_held_here || sigma_room != nullptr);
                  const bool a_room_is_asked = y_room != nullptr || mu_room != nullptr || sigma_room != nullptr;
                  if (m > 0 && !the_rooms_are_there && a_room_is_asked) {
                        ::nico::auto_chunking::never_run_unchunked("lognormal_lccdf's lines with a held column and no room for its values", m);
                  }
                  if (m > 0 && a_room_is_asked) {
                        if (y_is_held_here) {
                              for (long i = 0; i < m; i++) y_room[i] = y_r.value(s + i);
                        }
                        if (mu_is_held_here) {
                              for (long i = 0; i < m; i++) mu_room[i] = mu_r.value(s + i);
                        }
                        if (sigma_is_held_here) {
                              for (long i = 0; i < m; i++) sigma_room[i] = sigma_r.value(s + i);
                        }
                        const double* const values_of_y = y_is_held_here ? y_room : y_r.plain_values + (y_r.is_a_column ? s : 0);
                        const double* const values_of_mu = mu_is_held_here ? mu_room : mu_r.plain_values + (mu_r.is_a_column ? s : 0);
                        const double* const values_of_sigma = sigma_is_held_here ? sigma_room : sigma_r.plain_values + (sigma_r.is_a_column ? s : 0);
                        //// (stock's to_ref into the forward's piece of the same intermediate, as workspace_of_a_chunk::hold, with
                        ////  the piece made in the forward: a number stays a number; an array with no piece stops by name)
                        const auto into_its_piece = [m](const workspace_of_a_chunk& piece, const auto& e) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                                    return static_cast<double>(e);
                              } else {
                                    if (piece.place == nullptr || piece.room < m) {
                                          ::nico::auto_chunking::never_run_unchunked("lognormal_lccdf's lines with no piece of the forward for an intermediate", m);
                                    }
                                    partials_of_a_chunk held(piece.place, m);
                                    held = e;
                                    return array_of_a_chunk(piece.place, m);
                              }
                        };
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& mu_val, const auto& sigma_val) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype((y_val - mu_val) / sigma_val)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("lognormal_lccdf's lines with every operand a number", m);
                              } else {
                                    const auto scaled_diff = into_its_piece(piece_of_scaled_diff, (log_of(y_val) - mu_val) / (sigma_val * stan::math::SQRT_TWO));
                                    const auto erfc_calc = into_its_piece(piece_of_erfc_calc, [&]() {
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(scaled_diff)>>::value) {
                                                return std::erfc(static_cast<double>(scaled_diff));
                                          } else {
                                                return scaled_diff.unaryExpr([](const double x) { return std::erfc(x); });
                                          }
                                    }());
                                    const auto rep_deriv = into_its_piece(piece_of_erfc_calc, stan::math::SQRT_TWO_OVER_SQRT_PI * exp_of(-scaled_diff * scaled_diff) / (sigma_val * erfc_calc));
                                    if (y_room != nullptr) partials_of_a_chunk(y_room, m) = -rep_deriv / y_val;
                                    if (mu_room != nullptr) partials_of_a_chunk(mu_room, m) = rep_deriv;
                                    if (sigma_room != nullptr) partials_of_a_chunk(sigma_room, m) = rep_deriv * scaled_diff * stan::math::SQRT_TWO;
                              }
                        };
                        const auto with_sigma = [&](const auto& y_val, const auto& mu_val) {
                              if (sigma_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, mu_val, array_of_a_chunk(values_of_sigma, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, mu_val, sigma_r.value(s));
                              }
                        };
                        const auto with_mu = [&](const auto& y_val) {
                              if (mu_r.is_a_column) {
                                    with_sigma(y_val, array_of_a_chunk(values_of_mu, m));
                              } else {
                                    with_sigma(y_val, mu_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_mu(array_of_a_chunk(values_of_y, m));
                        } else {
                              with_mu(y_r.value(s));
                        }
                        return;
                  }
                  //// (cut EX4f: a scalar y's log once, as stock's log_y = log(y_val) sized to y,
                  ////  prim/prob/lognormal_lccdf.hpp :59)
                  const double log_y_of_a_scalar = !y_r.is_a_column ? std::log(y_r.value(s)) : 0.0;
                  for (long n = s; n < s + 0; n++) {
                        const double y_val = y_r.value(n);
                        const double sigma_val = sigma_r.value(n);
                        // const double scaled_diff = (std::log(y_val) - mu_r.value(n)) / (sigma_val * stan::math::SQRT_TWO);
                        const double scaled_diff = ((y_r.is_a_column ? std::log(y_val) : log_y_of_a_scalar) - mu_r.value(n))
                                                   / (sigma_val * stan::math::SQRT_TWO);
                        const double erfc_calc = std::erfc(scaled_diff);
                        const double rep_deriv = stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-scaled_diff * scaled_diff) / (sigma_val * erfc_calc);
                        if (y_room != nullptr) y_room[n - s] = -rep_deriv / y_val;
                        if (mu_room != nullptr) mu_room[n - s] = rep_deriv;
                        if (sigma_room != nullptr) sigma_room[n - s] = rep_deriv * scaled_diff * stan::math::SQRT_TWO;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(ccdf_log, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(ccdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
