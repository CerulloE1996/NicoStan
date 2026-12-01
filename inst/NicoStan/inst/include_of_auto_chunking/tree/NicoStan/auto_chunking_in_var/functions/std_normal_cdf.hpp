#pragma once
//// std_normal_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/std_normal_cdf.hpp, its own lines and order for each row (cdf_n by its four
//// ranges of y, the product cdf, the row's rep_deriv), written into the store of the evaluation made once instead of
//// Stan's partials; Stan's last pass (every partial times the product) over that store. The forward runs chunk by
//// chunk, the chunk the calculator's (chunk_size_of); the one node's reverse adds the adjoint times the partials
//// chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/erf.hpp>
#include <stan/math/prim/fun/erfc.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (cut EX7: Task 20b streaming node of std_normal_cdf over a pure-numbers held y, the WB1 form (weibull_lccdf.hpp):
////  4 scalar fields on Stan's arena, nothing of R. Y's partial, stock's partials<0>[n] += rep_deriv, then *= cdf,
////  rep_deriv = y_dbl < -37.5 ? 0.0 : INV_SQRT_TWO_PI * exp(-scaled_y * scaled_y) / cdf_n
////  (prim/prob/std_normal_cdf.hpp), the product cdf kept from the forward, worked out again in the reverse row by row)
class node_of_streamed_std_normal_cdf final : public stan::math::vari {

public:
      const long y_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double cdf_;

      node_of_streamed_std_normal_cdf(const double value,
                                      const long y_place,
                                      const long R,
                                      const long rows_of_a_chunk)
          : stan::math::vari(value),
            y_place_(y_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            cdf_(value) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double cdf = cdf_;
            stream_pure_numbers_held_reverse(y_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   (void)b;
                                                   for (long k = 0; k < m; k++) {
                                                         const double y_dbl = vals[k];
                                                         const double scaled_y = y_dbl * stan::math::INV_SQRT_TWO;
                                                         double cdf_n;
                                                         if (y_dbl < -37.5) {
                                                               cdf_n = 0.0;
                                                         } else if (y_dbl < -5.0) {
                                                               cdf_n = 0.5 * stan::math::erfc(-scaled_y);
                                                         } else if (y_dbl > 8.25) {
                                                               cdf_n = 1;
                                                         } else {
                                                               cdf_n = 0.5 * (1.0 + stan::math::erf(scaled_y));
                                                         }
                                                         const double rep_deriv
                                                             = (y_dbl < -37.5) ? 0.0 : stan::math::INV_SQRT_TWO_PI * std::exp(-scaled_y * scaled_y) / cdf_n;
                                                         adjs[k] = seed * (rep_deriv * cdf);
                                                   }
                                             });

      }

};

template <typename T_y>
stan::return_type_t<T_y> std_normal_cdf_by_chunks(const T_y& y) {

      using stan::math::erf;
      using stan::math::erfc;
      static constexpr const char* function = "std_normal_cdf";
      const long R = static_cast<long>(stan::math::size(y));
      //// (cut EX7: Task 20b streaming when y is a pure-numbers held DAG; any other y, or a stream the helper does not
      ////  take, takes the path below)
      if constexpr (std::is_same<std::decay_t<T_y>, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
            long held_place = -1;
            if (R > 0 && can_stream_pure_numbers_held_operand(y, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  double cdf = 1.0;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             (void)b;
                                                             //// (guard 3: Stan's check on the chunk; a chunk out of bounds is not computed)
                                                             if (!has_bad_y) {
                                                                   for (long k = 0; k < c; k++) {
                                                                         if (std::isnan(vals[k])) {
                                                                               has_bad_y = true;
                                                                               first_bad_y = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             if (has_bad_y) return;
                                                             //// (stock's loop, row after row in its order)
                                                             for (long k = 0; k < c; k++) {
                                                                   const double y_dbl = vals[k];
                                                                   const double scaled_y = y_dbl * stan::math::INV_SQRT_TWO;
                                                                   double cdf_n;
                                                                   if (y_dbl < -37.5) {
                                                                         cdf_n = 0.0;
                                                                   } else if (y_dbl < -5.0) {
                                                                         cdf_n = 0.5 * stan::math::erfc(-scaled_y);
                                                                   } else if (y_dbl > 8.25) {
                                                                         cdf_n = 1;
                                                                   } else {
                                                                         cdf_n = 0.5 * (1.0 + stan::math::erf(scaled_y));
                                                                   }
                                                                   cdf *= cdf_n;
                                                             }
                                                       })) {
                        //// (guard 3: Stan's check: y not NaN)
                        if (has_bad_y) stan::math::check_not_nan(function, "Random variable", first_bad_y);
                        return stan::math::var(new node_of_streamed_std_normal_cdf(cdf, held_place, R, stream_chunk));
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>());
      //// (kind 3 for a column of vars when the partials room of N would exceed a chunk: the reverse works the chunk's
      ////  partials out again from the values and nothing N-sized is written; as std_normal_lpdf.hpp :22-29)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value);
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operand 0: y)
      operand_run_by_chunks o[1] = {operand_of(y, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      double cdf(1.0);
      bool every_row_checks = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_dbl = y_o.value(i);
                  //// (Stan's check: y not nan; a row that fails it is not run, and Stan's own check throws after the
                  ////  chunks)
                  if (std::isnan(y_dbl)) {
                        every_row_checks = false;
                        continue;
                  }
                  const double scaled_y = y_dbl * stan::math::INV_SQRT_TWO;
                  double cdf_n;
                  if (y_dbl < -37.5) {
                        cdf_n = 0.0;
                  } else if (y_dbl < -5.0) {
                        cdf_n = 0.5 * erfc(-scaled_y);
                  } else if (y_dbl > 8.25) {
                        cdf_n = 1;
                  } else {
                        cdf_n = 0.5 * (1.0 + erf(scaled_y));
                  }

                  cdf *= cdf_n;

                  //// (Stan's partial, only when y takes its partial here: a column of kind 3 takes it in the reverse,
                  ////  from the lines below)
                  if (y_takes_it_here) {
                        const double rep_deriv
                            = (y_dbl < -37.5) ? 0.0
                                              : stan::math::INV_SQRT_TWO_PI * std::exp(-scaled_y * scaled_y) / cdf_n;
                        y_o.take_the_partial(i, rep_deriv);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own check on the whole operand throws Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
      }
      //// (Stan's last pass: every partial times the product)
      if (y_o.is_a_column) {
            //// (now the factor of its partials, applied in the reverse; no second pass over the store)
            y_o.factor_of_the_partials *= cdf;
            // for (long i = 0; i < R; i++) {
            //       y_o.partials[i] *= cdf;
            // }
      } else {
            y_o.partial_of_the_scalar *= cdf;
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partial of std_normal_cdf before the product (prim/prob/std_normal_cdf.hpp :52-73), as the element
            ////  loop above takes it: scaled_y = y / sqrt 2, cdf_n by its four ranges, rep_deriv = exp(-scaled_y^2) /
            ////  (sqrt(2 pi) cdf_n) (0 below -37.5); the product cdf is the column's factor_of_the_partials (above),
            ////  applied by the reverse; y's values from its own record, nothing captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  double* const y_room = rooms[0];
                  if (y_room == nullptr) return;
                  for (long i = s; i < s + m; i++) {
                        const double y_dbl = y_r.value(i);
                        const double scaled_y = y_dbl * stan::math::INV_SQRT_TWO;
                        double cdf_n;
                        if (y_dbl < -37.5) {
                              cdf_n = 0.0;
                        } else if (y_dbl < -5.0) {
                              cdf_n = 0.5 * stan::math::erfc(-scaled_y);
                        } else if (y_dbl > 8.25) {
                              cdf_n = 1;
                        } else {
                              cdf_n = 0.5 * (1.0 + stan::math::erf(scaled_y));
                        }
                        y_room[i - s] = (y_dbl < -37.5) ? 0.0
                                                        : stan::math::INV_SQRT_TWO_PI * std::exp(-scaled_y * scaled_y) / cdf_n;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<1, partial_lines_of_every_column_at_once<decltype(lines)>>(cdf, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(cdf, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
