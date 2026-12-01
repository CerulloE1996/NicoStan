#pragma once
//// pareto_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/pareto_cdf.hpp, term for term and in its order (0 when any y is below its
//// y_min, a row at infinity left out, log_dbl, Pn, the product P, the row's partials, then every partial times P),
//// written into the store of the evaluation made once instead of the containers Stan makes. The first pass, chunk by
//// chunk, fills the rows and makes Stan's checks and its test for a y below y_min (Stan makes them before any row's
//// maths); the second runs the value and each row's partials chunk by chunk (the calculator's chunk length); the one
//// node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX53: the streaming node of pareto_cdf over two pure-numbers held columns, y_min and alpha, through TH2, the
////  EX45 product form (beta_cdf.hpp): 7 scalar and pointer fields on Stan's arena, nothing of R. Stock's
////  partials<1>[n] += -alpha * y_min_inv * exp(alpha * log_dbl) / Pn and partials<2>[n] += -exp(alpha * log_dbl) *
////  log_dbl / Pn, then each *= P after the rows (prim/prob/pareto_cdf.hpp); a row with y == INFTY is skipped by stock
////  (continue), its partials 0; P kept from the forward, the rest worked out again in the reverse row by row)
class node_of_streamed_pareto_cdf final : public stan::math::vari {

public:
      const long y_min_place_;
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double P_;

      node_of_streamed_pareto_cdf(const double value,
                                  const long y_min_place,
                                  const long alpha_place,
                                  const long R,
                                  const long rows_of_a_chunk,
                                  const double* const y_ptr,
                                  const double y_scalar)
          : stan::math::vari(value),
            y_min_place_(y_min_place),
            alpha_place_(alpha_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            P_(value) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double P = P_;
            stream_pure_numbers_two_held_reverse(y_min_place_,
                                                 alpha_place_,
                                                 R_,
                                                 rows_of_a_chunk_,
                                                 [&](const long b, const long m, const double* const y_min_vals, double* const y_min_adjs,
                                                     const double* const alpha_vals, double* const alpha_adjs) {
                                                       for (long k = 0; k < m; k++) {
                                                             const double y_dbl = y_ptr_ != nullptr ? y_ptr_[b + k] : y_scalar_;
                                                             if (y_dbl == stan::math::INFTY) {
                                                                   y_min_adjs[k] = 0.0;
                                                                   alpha_adjs[k] = 0.0;
                                                                   continue;
                                                             }
                                                             const double log_dbl = std::log(y_min_vals[k] / y_dbl);
                                                             const double y_min_inv_dbl = 1.0 / y_min_vals[k];
                                                             const double alpha_dbl = alpha_vals[k];
                                                             const double Pn = 1.0 - std::exp(alpha_dbl * log_dbl);
                                                             y_min_adjs[k] = seed * ((-alpha_dbl * y_min_inv_dbl * std::exp(alpha_dbl * log_dbl) / Pn) * P);
                                                             alpha_adjs[k] = seed * ((-std::exp(alpha_dbl * log_dbl) * log_dbl / Pn) * P);
                                                       }
                                                 });

      }

};

template <typename T_y, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_scale, T_shape> pareto_cdf_by_chunks(const T_y& y,
                                                                const T_scale& y_min,
                                                                const T_shape& alpha) {

      using stan::math::INFTY;
      using std::exp;
      using std::log;
      static constexpr const char* function = "pareto_cdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Scale parameter", y_min,
                                         "Shape parameter", alpha);
      const long R = static_cast<long>(stan::math::max_size(y, y_min, alpha));
      //// (cut EX53: TH2 streaming when y_min and alpha are both pure-numbers held DAGs (two places) and y numbers that
      ////  persist (guard 1); any other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_scale>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_same<std::decay_t<T_shape>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex53_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex53_y_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long y_min_place = -1;
            long alpha_place = -1;
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(y_min, R, y_min_place)
                && can_stream_pure_numbers_held_operand(alpha, R, alpha_place) && y_min_place != alpha_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex53_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex53_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  double P = 1.0;
                  bool a_y_negative = false;
                  bool has_bad_y_min = false;
                  double first_bad_y_min = 0.0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  bool a_y_below_y_min = false;
                  if (stream_pure_numbers_two_held_forward(y_min_place,
                                                           alpha_place,
                                                           R,
                                                           stream_chunk,
                                                           [&](const long b, const long c, const double* const y_min_vals, const double* const alpha_vals) {
                                                                 //// (guard 3: Stan's checks and stock's early return on the chunk; a chunk that meets one is not computed)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       if (!(y_dbl >= 0.0)) a_y_negative = true;
                                                                       if (!(y_min_vals[k] > 0.0 && std::isfinite(y_min_vals[k])) && !has_bad_y_min) {
                                                                             has_bad_y_min = true;
                                                                             first_bad_y_min = y_min_vals[k];
                                                                       }
                                                                       if (!(alpha_vals[k] > 0.0 && std::isfinite(alpha_vals[k])) && !has_bad_alpha) {
                                                                             has_bad_alpha = true;
                                                                             first_bad_alpha = alpha_vals[k];
                                                                       }
                                                                       if (y_dbl < y_min_vals[k]) a_y_below_y_min = true;
                                                                 }
                                                                 if (a_y_negative || has_bad_y_min || has_bad_alpha || a_y_below_y_min) return;
                                                                 //// (stock's loop, row after row in its order: a y of INFTY skipped, else P *= Pn)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       if (y_dbl == INFTY) continue;
                                                                       P *= 1.0 - std::exp(alpha_vals[k] * std::log(y_min_vals[k] / y_dbl));
                                                                 }
                                                           })) {
                        //// (guard 3: Stan's checks in stock's order: y non-negative, y_min, then alpha positive finite)
                        if (a_y_negative) stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
                        if (has_bad_y_min) stan::math::check_positive_finite(function, "Scale parameter", first_bad_y_min);
                        if (has_bad_alpha) stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                        //// (stock's early return, every partial 0: any y below y_min -> 0)
                        if (a_y_below_y_min) return stan::math::var(0.0);
                        return stan::math::var(new node_of_streamed_pareto_cdf(P, y_min_place, alpha_place, R, stream_chunk, y_ptr, y_sc));
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale>() + bytes_of_a_row_of<T_shape>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale>() + bytes_of_a_row_of<T_shape>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_scale>()
                                         + number_column_copied_under_kind_3<T_shape>();
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2: y, y_min, alpha)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(y_min, R, kind_of_the_partials), operand_of(alpha, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& y_min_o = o[1];
      operand_run_by_chunks& alpha_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool y_min_has_vars = !stan::is_constant_all<T_scale>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_shape>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool y_min_takes_it_here = y_min_has_vars && !(y_min_o.is_a_column && y_min_o.kind_of_the_partial == 3);
      const bool alpha_takes_it_here = alpha_has_vars && !(alpha_o.is_a_column && alpha_o.kind_of_the_partial == 3);
      const bool a_partial_is_taken_here = y_takes_it_here || y_min_takes_it_here || alpha_takes_it_here;
      //// (the first pass: the rows filled, Stan's checks (y nonnegative, y_min and alpha positive finite) and Stan's
      ////  test over the rows of y for a y below its y_min)
      bool every_row_checks = true;
      bool a_y_is_below_its_y_min = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(y_min_o, y_min, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double y_min_i = y_min_o.value(i);
                  const double alpha_i = alpha_o.value(i);
                  every_row_checks = every_row_checks && y_i >= 0 && std::isfinite(y_min_i) && y_min_i > 0
                      && std::isfinite(alpha_i) && alpha_i > 0;
                  if (y_o.is_a_column || i == 0) {
                        a_y_is_below_its_y_min = a_y_is_below_its_y_min || (y_i < y_min_i);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(y_min));
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
      }
      if (a_y_is_below_its_y_min) {
            //// (Stan's explicit return for extreme values: 0, every partial zero; no row is read in the reverse)
            return stan::math::var(new node_of_a_function_run_by_chunks<3>(0.0, o, 0, rows_of_a_chunk));
      }
      //// (the second pass: Stan's rows, their product and their partials)
      double P = 1.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            for (long i = s; i < e; i++) {
                  const double y_i = y_o.value(i);
                  if (y_i == INFTY) {
                        if (y_takes_it_here) y_o.take_the_partial(i, 0.0);
                        if (y_min_takes_it_here) y_min_o.take_the_partial(i, 0.0);
                        if (alpha_takes_it_here) alpha_o.take_the_partial(i, 0.0);
                        continue;
                  }
                  const double log_dbl = log(y_min_o.value(i) / y_i);
                  const double alpha_dbl = alpha_o.value(i);
                  const double Pn = 1.0 - exp(alpha_dbl * log_dbl);
                  P *= Pn;
                  //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in
                  ////  the reverse, from the lines below)
                  if (a_partial_is_taken_here) {
                        const double y_min_inv_dbl = 1.0 / y_min_o.value(i);
                        if (y_takes_it_here) {
                              y_o.take_the_partial(i, alpha_dbl * y_min_inv_dbl * exp((alpha_dbl + 1) * log_dbl) / Pn);
                        }
                        if (y_min_takes_it_here) {
                              y_min_o.take_the_partial(i, -alpha_dbl * y_min_inv_dbl * exp(alpha_dbl * log_dbl) / Pn);
                        }
                        if (alpha_takes_it_here) {
                              alpha_o.take_the_partial(i, -exp(alpha_dbl * log_dbl) * log_dbl / Pn);
                        }
                  }
            }
      }
      //// (Stan's last step: every partial of every operand times the product P, chunk by chunk)
      for (int k = 0; k < 3; k++) {
            operand_run_by_chunks& o_k = o[k];
            if (!o_k.has_vars) continue;
            if (!o_k.is_a_column) {
                  o_k.partial_of_the_scalar *= P;
                  continue;
            }
            //// (now the factor of its partials, applied in the reverse; no second pass over the store)
            o_k.factor_of_the_partials *= P;
            // for (long s = 0; s < R; s += rows_of_a_chunk) {
            //       const long e = std::min(R, s + rows_of_a_chunk);
            //       for (long i = s; i < e; i++) o_k.partials[i] *= P;
            // }
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of pareto_cdf before the product (prim/prob/pareto_cdf.hpp :66-89), as the second pass
            ////  above takes them: an infinite y gives zeros; else log_dbl = log(y_min / y), y_min_inv = 1 / y_min, Pn =
            ////  1 - exp(alpha log_dbl): alpha y_min_inv exp((alpha + 1) log_dbl) / Pn for y, -alpha y_min_inv exp(alpha
            ////  log_dbl) / Pn for y_min, -exp(alpha log_dbl) log_dbl / Pn for alpha; the product P is each column's
            ////  factor_of_the_partials (above), applied by the reverse; the operands' values from their own records,
            ////  nothing captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& y_min_r = operands[1];
                  const operand_run_by_chunks& alpha_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const y_min_room = rooms[1];
                  double* const alpha_room = rooms[2];
                  for (long i = s; i < s + m; i++) {
                        const double y_i = y_r.value(i);
                        if (y_i == stan::math::INFTY) {
                              if (y_room != nullptr) y_room[i - s] = 0.0;
                              if (y_min_room != nullptr) y_min_room[i - s] = 0.0;
                              if (alpha_room != nullptr) alpha_room[i - s] = 0.0;
                              continue;
                        }
                        const double y_min_i = y_min_r.value(i);
                        const double log_dbl = std::log(y_min_i / y_i);
                        const double y_min_inv_dbl = 1.0 / y_min_i;
                        const double alpha_dbl = alpha_r.value(i);
                        const double Pn = 1.0 - std::exp(alpha_dbl * log_dbl);
                        if (y_room != nullptr) y_room[i - s] = alpha_dbl * y_min_inv_dbl * std::exp((alpha_dbl + 1) * log_dbl) / Pn;
                        if (y_min_room != nullptr) y_min_room[i - s] = -alpha_dbl * y_min_inv_dbl * std::exp(alpha_dbl * log_dbl) / Pn;
                        if (alpha_room != nullptr) alpha_room[i - s] = -std::exp(alpha_dbl * log_dbl) * log_dbl / Pn;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(P, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
