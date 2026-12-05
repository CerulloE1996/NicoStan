#pragma once
//// logistic_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/logistic_lcdf.hpp, term for term and in its order, written into the store of
//// the evaluation made once instead of the containers Stan makes. The forward runs the value (a sum over the rows) and
//// each row's partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk.
//// Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/logistic_lcdf_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX6 a: Task 20b streaming node of logistic_lcdf over a pure-numbers held mu, the WB1 form
////  (weibull_lccdf.hpp): 8 scalar and pointer fields on Stan's arena, nothing of R. Sigma's partial, stock's
////  partials<2>[n] += -(y_dbl - mu_dbl) * sigma_inv_vec * exp(logistic_lpdf(y_dbl, mu_dbl, sigma_dbl)) / Pn, summed in
////  the forward; mu's, stock's partials<1>[n] += -exp(logistic_lpdf(y_dbl, mu_dbl, sigma_dbl)) / Pn
////  (prim/prob/logistic_lcdf.hpp), worked out again in the reverse row by row as stock's loop)
class node_of_streamed_logistic_lcdf final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      stan::math::vari* const sigma_vi_;
      const double sigma_value_;
      const double d_sigma_;

      node_of_streamed_logistic_lcdf(const double value,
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
            const double sigma_inv_vec = 1.0 / sigma_value_;
            const double neg_seed_inv = -seed * sigma_inv_vec;
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_v(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> out(adjs, m);
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr_ + b, m);
                                                         const auto is_inf = (y_v == stan::math::INFTY);
                                                         const auto z_safe = is_inf.select(0.0, (y_v - mu_v) * sigma_inv_vec);
                                                         out = (-z_safe.abs()).exp();
                                                         out = is_inf.select(0.0, neg_seed_inv * ((z_safe > 0.0).select(out, 1.0) / (1.0 + out)));
                                                   } else {
                                                         if (y_scalar_ == stan::math::INFTY) {
                                                               out.setZero();
                                                               return;
                                                         }
                                                         const auto z = (y_scalar_ - mu_v) * sigma_inv_vec;
                                                         out = (-z.abs()).exp();
                                                         out = neg_seed_inv * ((z > 0.0).select(out, 1.0) / (1.0 + out));
                                                   }
                                             });

      }

};

template <typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> logistic_lcdf_by_chunks(const T_y& y,
                                                                 const T_loc& mu,
                                                                 const T_scale& sigma) {

      using stan::math::inv_logit;
      using std::exp;
      using std::log;
      static constexpr const char* function = "logistic_lcdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale parameter",
                                         sigma);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma));
      //// (cut EX6 a: Task 20b streaming when mu is a pure-numbers held DAG, y numbers that persist (guard 1), sigma a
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
            constexpr bool ex6_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            constexpr bool ex6_sigma_has_vars = stan::is_var<std::decay_t<T_scale>>::value;
            const double sigma_dbl = stan::math::value_of(sigma);
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex6_y_is_a_number) {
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
                        if constexpr (ex6_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex6_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  //// (guard 2: sigma's node noted when a chunk is open)
                  if constexpr (ex6_sigma_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), sigma.vi_);
                        }
                  }
                  const double sigma_inv_vec = 1.0 / sigma_dbl;
                  const long chunk_cap = std::min(R, stream_chunk);
                  double* const e_buf = ::nico::auto_chunking::numbers_of_the_evaluation(chunk_cap);
                  double P = 0.0;
                  double d_sigma = 0.0;
                  bool a_y_of_nan = false;
                  bool a_y_of_minus_infinity = false;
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
                                                             for (long k = 0L; k < c; k += 1L) {
                                                                   const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                   if (std::isnan(y_dbl)) a_y_of_nan = true;
                                                                   if (y_dbl == stan::math::NEGATIVE_INFTY) a_y_of_minus_infinity = true;
                                                             }
                                                             if (a_y_of_nan || has_bad_mu || a_y_of_minus_infinity) return;
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_v(vals, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> e_arr(e_buf, c);
                                                             if (y_ptr != nullptr) {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, c);
                                                                   const auto is_inf = (y_v == stan::math::INFTY);
                                                                   const auto z_safe = is_inf.select(0.0, (y_v - mu_v) * sigma_inv_vec);
                                                                   e_arr = (-z_safe.abs()).exp();
                                                                   P += is_inf.select(0.0, (z_safe >= 0.0).select(-e_arr.log1p(), z_safe - e_arr.log1p())).sum();
                                                                   if constexpr (ex6_sigma_has_vars) {
                                                                         const auto one_m_pn = is_inf.select(0.0, (z_safe > 0.0).select(e_arr, 1.0) / (1.0 + e_arr));
                                                                         d_sigma += (-z_safe * sigma_inv_vec * one_m_pn).sum();
                                                                   }
                                                             } else {
                                                                   if (y_sc == stan::math::INFTY) return;
                                                                   const auto z = (y_sc - mu_v) * sigma_inv_vec;
                                                                   e_arr = (-z.abs()).exp();
                                                                   P += (z >= 0.0).select(-e_arr.log1p(), z - e_arr.log1p()).sum();
                                                                   if constexpr (ex6_sigma_has_vars) {
                                                                         const auto one_m_pn = (z > 0.0).select(e_arr, 1.0) / (1.0 + e_arr);
                                                                         d_sigma += (-z * sigma_inv_vec * one_m_pn).sum();
                                                                   }
                                                             }
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: y, then mu, then sigma (already in bounds here))
                        if (a_y_of_nan) stan::math::check_not_nan(function, "Random variable", y);
                        if (has_bad_mu) stan::math::check_finite(function, "Location parameter", first_bad_mu);
                        //// (stock: any y of NEGATIVE_INFTY returns ops_partials.build(NEGATIVE_INFTY), every partial 0)
                        if (a_y_of_minus_infinity) return stan::math::var(stan::math::NEGATIVE_INFTY);
                        stan::math::vari* const sigma_vi = [&]() -> stan::math::vari* {
                              if constexpr (ex6_sigma_has_vars) {
                                    return sigma.vi_;
                              } else {
                                    return nullptr;
                              }
                        }();
                        return stan::math::var(new node_of_streamed_logistic_lcdf(P, held_place, R, stream_chunk, y_ptr, y_sc, sigma_vi,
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
      double P = 0.0;
      bool every_row_checks = true;
      bool a_y_is_negative_infinity = false;
      //// (cut FWP1-FW, normal_lcdf.hpp's element form: one column of vars that can take its partials in the forward
      ////  (the operand's own test): each row's partial goes into the block's gradient in the forward, the chunk's rows
      ////  assigned where first written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(mu_has_vars) + static_cast<int>(sigma_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (mu_has_vars ? mu_o : sigma_o);
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      double* const gradient_of_the_column = column_added_in_the_forward != nullptr ? column_added_in_the_forward->block_gradient : nullptr;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            //// (cut FWP1-FW: the rows assigned where first written in the gradient, else zeroed by the same call and added)
            const bool the_rows_are_assigned = gradient_of_the_column != nullptr && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(stan::math::internal::nicostan_nuisance_block_of_this_chain(), gradient_of_the_column + s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_dbl = y_o.value(i);
                  const double mu_dbl = mu_o.value(i);
                  const double sigma_dbl = sigma_o.value(i);
                  //// (Stan's checks: y not NaN; mu finite; sigma positive finite; then any y of NEGATIVE_INFTY
                  ////  returns NEGATIVE_INFTY)
                  const bool row_checks = !std::isnan(y_dbl) && std::isfinite(mu_dbl) && std::isfinite(sigma_dbl)
                      && sigma_dbl > 0;
                  every_row_checks = every_row_checks && row_checks;
                  a_y_is_negative_infinity = a_y_is_negative_infinity || y_dbl == stan::math::NEGATIVE_INFTY;
                  //// (Stan: a y of INFTY is skipped, its partials 0; a row that fails, or a y of NEGATIVE_INFTY, ends
                  ////  the call below)
                  if (!row_checks || y_dbl == stan::math::NEGATIVE_INFTY || y_dbl == stan::math::INFTY) {
                        if (y_takes_it_here) y_o.take_the_partial(i, 0.0);
                        if (mu_takes_it_here) mu_o.take_the_partial(i, 0.0);
                        if (sigma_takes_it_here) sigma_o.take_the_partial(i, 0.0);
                        //// (cut FWP1-FW: a row skipped in an assigned chunk is written 0, as the zeroing would have left it)
                        if (the_rows_are_assigned) gradient_of_the_column[i] = 0.0;
                        continue;
                  }
                  const double sigma_inv_vec = 1.0 / sigma_dbl;
                  const double z = (y_dbl - mu_dbl) * sigma_inv_vec;
                  const double e = std::exp(-std::abs(z));
                  P += (z >= 0.0) ? -std::log1p(e) : (z - std::log1p(e));
                  if (y_takes_it_here || mu_takes_it_here || sigma_takes_it_here || gradient_of_the_column != nullptr) {
                        const double ratio = sigma_inv_vec * (((z > 0.0) ? e : 1.0) / (1.0 + e));
                        if (y_takes_it_here) y_o.take_the_partial(i, ratio);
                        if (mu_takes_it_here) mu_o.take_the_partial(i, -ratio);
                        if (sigma_takes_it_here) {
                              sigma_o.take_the_partial(i, -z * ratio);
                        }
                        if (gradient_of_the_column != nullptr) {
                              const double partial_of_the_row = column_added_in_the_forward == &y_o ? ratio
                                                                : column_added_in_the_forward == &mu_o ? -ratio
                                                                : -z * ratio;
                              if (the_rows_are_assigned) gradient_of_the_column[i] = partial_of_the_row; else gradient_of_the_column[i] += partial_of_the_row;
                        }
                  }
            }
      }
      if (every_row_checks == false) {
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      if (a_y_is_negative_infinity) {
            if (gradient_of_the_column != nullptr) {
                  for (long s = 0L; s < R; s += rows_of_a_chunk) {
                        const long n = std::min(R - s, rows_of_a_chunk);
                        fill_the_rows_of(y_o, y, s, n);
                        fill_the_rows_of(mu_o, mu, s, n);
                        fill_the_rows_of(sigma_o, sigma, s, n);
                        for (long i = s; i < s + n; i += 1L) {
                              const double y_dbl = y_o.value(i);
                              const double mu_dbl = mu_o.value(i);
                              const double sigma_dbl = sigma_o.value(i);
                              const bool row_checks = (std::isnan(y_dbl) == false) && std::isfinite(mu_dbl) && std::isfinite(sigma_dbl)
                                  && sigma_dbl > 0.0;
                              if ((row_checks == false) || y_dbl == stan::math::NEGATIVE_INFTY || y_dbl == stan::math::INFTY) continue;
                              const double sigma_inv_vec = 1.0 / sigma_dbl;
                              const double z = (y_dbl - mu_dbl) * sigma_inv_vec;
                              const double e = std::exp(-std::abs(z));
                              const double ratio = sigma_inv_vec * (((z > 0.0) ? e : 1.0) / (1.0 + e));
                              const double partial_of_the_row = column_added_in_the_forward == &y_o ? ratio
                                                                : column_added_in_the_forward == &mu_o ? -ratio
                                                                : -z * ratio;
                              gradient_of_the_column[i] -= partial_of_the_row;
                        }
                  }
            }
            return stan::math::var(stan::math::NEGATIVE_INFTY);
      }
      if (kind_of_the_partials == 3) {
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
                  for (long i = s; i < s + m; i += 1L) {
                        const double y_dbl = y_r.value(i);
                        if (y_dbl == stan::math::INFTY) {
                              if (y_room != nullptr) y_room[i - s] = 0.0;
                              if (mu_room != nullptr) mu_room[i - s] = 0.0;
                              if (sigma_room != nullptr) sigma_room[i - s] = 0.0;
                              continue;
                        }
                        const double mu_dbl = mu_r.value(i);
                        const double sigma_dbl = sigma_r.value(i);
                        const double sigma_inv_vec = 1.0 / sigma_dbl;
                        const double z = (y_dbl - mu_dbl) * sigma_inv_vec;
                        const double e = std::exp(-std::abs(z));
                        const double ratio = sigma_inv_vec * (((z > 0.0) ? e : 1.0) / (1.0 + e));
                        if (y_room != nullptr) y_room[i - s] = ratio;
                        if (mu_room != nullptr) mu_room[i - s] = -ratio;
                        if (sigma_room != nullptr) sigma_room[i - s] = -z * ratio;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(P, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
