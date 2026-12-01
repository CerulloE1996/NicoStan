#pragma once
//// logistic_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/logistic_cdf.hpp, term for term and in its order, written into the store of
//// the evaluation made once instead of the containers Stan makes. A cdf is a product over the rows, so the forward runs
//// two passes of the chunks (as dirichlet_lpdf): pass 1 Stan's checks, P = prod Pn and each row's dPn / Pn; pass 2 each
//// row's partial times P, as Stan's own last loops. The one node's reverse adds the adjoint times the partials chunk by
//// chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/logistic_cdf_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX5 b: Task 20b streaming node of logistic_cdf over a pure-numbers held mu, sigma a number, the WB1 form
////  (weibull_lccdf.hpp): 7 scalar and pointer fields on Stan's arena, nothing of R. Mu's partial, stock's
////  partials<1>[n] += -exp(logistic_lpdf(y_dbl, mu_dbl, sigma_dbl)) / Pn, then *= P (prim/prob/logistic_cdf.hpp), the
////  product P kept from the forward, worked out again in the reverse row by row as stock's loop)
class node_of_streamed_logistic_cdf final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double sigma_value_;
      const double P_;

      node_of_streamed_logistic_cdf(const double value,
                                    const long mu_place,
                                    const long R,
                                    const long rows_of_a_chunk,
                                    const double* const y_ptr,
                                    const double y_scalar,
                                    const double sigma_value)
          : stan::math::vari(value),
            mu_place_(mu_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            sigma_value_(sigma_value),
            P_(value) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double P = P_;
            const double sigma_dbl = sigma_value_;
            const double sigma_inv_vec = 1.0 / sigma_value_;
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double y_dbl = y_ptr_ != nullptr ? y_ptr_[b + k] : y_scalar_;
                                                         if (y_dbl == stan::math::INFTY) {
                                                               adjs[k] = 0.0;
                                                               continue;
                                                         }
                                                         const double mu_dbl = vals[k];
                                                         const double Pn = stan::math::inv_logit((y_dbl - mu_dbl) * sigma_inv_vec);
                                                         adjs[k] = seed * ((-std::exp(stan::math::logistic_lpdf(y_dbl, mu_dbl, sigma_dbl)) / Pn) * P);
                                                   }
                                             });

      }

};

template <typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> logistic_cdf_by_chunks(const T_y& y,
                                                                const T_loc& mu,
                                                                const T_scale& sigma) {

      using stan::math::inv_logit;
      using std::exp;
      static constexpr const char* function = "logistic_cdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale parameter",
                                         sigma);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma));
      //// (cut EX5 b: Task 20b streaming when mu is a pure-numbers held DAG, sigma a number and y numbers that persist
      ////  (guard 1): a sigma with an adjoint needs P before its sum, so it takes the path below, as do any other
      ////  operands, a sigma out of bounds, or a stream the helper does not take)
      if constexpr (std::is_same<std::decay_t<T_loc>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_arithmetic<std::decay_t<T_scale>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex5_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const double sigma_dbl = static_cast<double>(sigma);
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex5_y_is_a_number) {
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
                        if constexpr (ex5_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex5_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  const double sigma_inv_vec = 1.0 / sigma_dbl;
                  double P = 1.0;
                  bool a_y_of_nan = false;
                  bool a_y_of_minus_infinity = false;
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
                                                             for (long k = 0; k < c; k++) {
                                                                   const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                   if (std::isnan(y_dbl)) a_y_of_nan = true;
                                                                   if (y_dbl == stan::math::NEGATIVE_INFTY) a_y_of_minus_infinity = true;
                                                             }
                                                             if (a_y_of_nan || has_bad_mu || a_y_of_minus_infinity) return;
                                                             //// (stock's loop, row after row in its order)
                                                             for (long k = 0; k < c; k++) {
                                                                   const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                   if (y_dbl == stan::math::INFTY) continue;
                                                                   const double Pn = stan::math::inv_logit((y_dbl - vals[k]) * sigma_inv_vec);
                                                                   P *= Pn;
                                                             }
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: y, then mu, then sigma (already in bounds here))
                        if (a_y_of_nan) stan::math::check_not_nan(function, "Random variable", y);
                        if (has_bad_mu) stan::math::check_finite(function, "Location parameter", first_bad_mu);
                        //// (stock: any y of NEGATIVE_INFTY returns ops_partials.build(0.0), every partial 0)
                        if (a_y_of_minus_infinity) return stan::math::var(0.0);
                        return stan::math::var(new node_of_streamed_logistic_cdf(P, held_place, R, stream_chunk, y_ptr, y_sc, sigma_dbl));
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
      //// (pass 1, chunk by chunk: Stan's checks, P *= Pn in Stan's row order, and each row's dPn / Pn)
      double P = 1.0;
      bool every_row_checks = true;
      bool a_y_is_negative_infinity = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_dbl = y_o.value(i);
                  const double mu_dbl = mu_o.value(i);
                  const double sigma_dbl = sigma_o.value(i);
                  //// (Stan's checks: y not NaN; mu finite; sigma positive finite; then any y of NEGATIVE_INFTY
                  ////  returns 0)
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
                        continue;
                  }
                  const double sigma_inv_vec = 1.0 / sigma_dbl;
                  const double Pn = inv_logit((y_dbl - mu_dbl) * sigma_inv_vec);
                  P *= Pn;
                  //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in
                  ////  the reverse, from the lines below)
                  if (y_takes_it_here || mu_takes_it_here || sigma_takes_it_here) {
                        //// (Stan's exp(logistic_lpdf(y_dbl, mu_dbl, sigma_dbl)), the same value each time Stan
                        ////  writes it)
                        const double density = exp(stan::math::logistic_lpdf(y_dbl, mu_dbl, sigma_dbl));
                        if (y_takes_it_here) y_o.take_the_partial(i, density / Pn);
                        if (mu_takes_it_here) mu_o.take_the_partial(i, -density / Pn);
                        if (sigma_takes_it_here) {
                              sigma_o.take_the_partial(i, -(y_dbl - mu_dbl) * sigma_inv_vec * density / Pn);
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      if (a_y_is_negative_infinity) {
            return stan::math::var(0.0);
      }
      //// (pass 2, chunk by chunk: Stan's partials<k>[n] *= P; a scalar's sum once)
      //// (now the factor of the partials, applied in the reverse: no second pass over the store)
      times_every_partial(o, P);
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long e = std::min(R, s + rows_of_a_chunk);
      //       for (int k = 0; k < 3; k++) {
      //             operand_run_by_chunks& ok = o[k];
      //             if (!ok.has_vars || !ok.is_a_column) continue;
      //             for (long i = s; i < e; i++) ok.partials[i] *= P;
      //       }
      // }
      // for (int k = 0; k < 3; k++) {
      //       if (o[k].has_vars && !o[k].is_a_column) o[k].partial_of_the_scalar *= P;
      // }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of logistic_cdf before the product (prim/prob/logistic_cdf.hpp), as the element loop above
            ////  takes them: 0 for a y of INFTY; else Pn = inv_logit((y - mu) / sigma), density = exp(logistic_lpdf(y, mu,
            ////  sigma)): density / Pn for y, -density / Pn for mu, -(y - mu) / sigma density / Pn for sigma; the product P
            ////  is each column's factor_of_the_partials (above), applied by the reverse; the operands' values from their
            ////  own records, nothing captured)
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
                        const double Pn = stan::math::inv_logit((y_dbl - mu_dbl) * sigma_inv_vec);
                        const double density = std::exp(stan::math::logistic_lpdf(y_dbl, mu_dbl, sigma_dbl));
                        if (y_room != nullptr) y_room[i - s] = density / Pn;
                        if (mu_room != nullptr) mu_room[i - s] = -density / Pn;
                        if (sigma_room != nullptr) sigma_room[i - s] = -(y_dbl - mu_dbl) * sigma_inv_vec * density / Pn;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(P, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
