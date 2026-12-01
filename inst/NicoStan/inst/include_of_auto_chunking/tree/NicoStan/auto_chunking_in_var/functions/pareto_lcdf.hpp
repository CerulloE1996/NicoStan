#pragma once
//// pareto_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/pareto_lcdf.hpp, term for term and in its order (log_quot = log(y_min / y),
//// exp_prod = exp(alpha log_quot), the log cdf sum(log1m(exp_prod)), its partials through common_deriv and
//// common_deriv2), written into the store of the evaluation made once instead of the containers Stan makes. The
//// forward runs the value and each row's partials chunk by chunk; the one node's reverse adds the adjoint times the
//// partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX51: the streaming node of pareto_lcdf over two pure-numbers held columns, y_min and alpha, through TH2, the
////  EX43 form (beta_lcdf.hpp): 6 scalar and pointer fields on Stan's arena, nothing of R. Stock's
////  partials<1> = -alpha * inv(y_min) * common_deriv and partials<2> = -common_deriv * log_quot, common_deriv =
////  exp_prod / (1 - exp_prod) (prim/prob/pareto_lcdf.hpp), worked out again in the reverse row by row)
class node_of_streamed_pareto_lcdf final : public stan::math::vari {

public:
      const long y_min_place_;
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_pareto_lcdf(const double value,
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
            y_scalar_(y_scalar) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            stream_pure_numbers_two_held_reverse(y_min_place_,
                                                 alpha_place_,
                                                 R_,
                                                 rows_of_a_chunk_,
                                                 [&](const long b, const long m, const double* const y_min_vals, double* const y_min_adjs,
                                                     const double* const alpha_vals, double* const alpha_adjs) {
                                                       for (long k = 0; k < m; k++) {
                                                             const double y_dbl = y_ptr_ != nullptr ? y_ptr_[b + k] : y_scalar_;
                                                             const double y_min_dbl = y_min_vals[k];
                                                             const double alpha_dbl = alpha_vals[k];
                                                             const double log_quot = std::log(y_min_dbl / y_dbl);
                                                             const double exp_prod = std::exp(alpha_dbl * log_quot);
                                                             const double common_deriv = exp_prod / (1 - exp_prod);
                                                             y_min_adjs[k] = seed * (-alpha_dbl * stan::math::inv(y_min_dbl) * common_deriv);
                                                             alpha_adjs[k] = seed * (-common_deriv * log_quot);
                                                       }
                                                 });

      }

};

template <typename T_y, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_scale, T_shape> pareto_lcdf_by_chunks(const T_y& y,
                                                                 const T_scale& y_min,
                                                                 const T_shape& alpha) {

      static constexpr const char* function = "pareto_lcdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Scale parameter", y_min,
                                         "Shape parameter", alpha);
      const long R = static_cast<long>(stan::math::max_size(y, y_min, alpha));
      //// (cut EX51: TH2 streaming when y_min and alpha are both pure-numbers held DAGs (two places) and y numbers that
      ////  persist (guard 1); any other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_scale>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_same<std::decay_t<T_shape>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex51_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex51_y_is_a_number) {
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
                        if constexpr (ex51_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex51_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  double P = 0.0;
                  bool a_y_negative = false;
                  bool has_bad_y_min = false;
                  double first_bad_y_min = 0.0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  bool a_y_below_y_min = false;
                  bool a_y_is_inf = false;
                  if (stream_pure_numbers_two_held_forward(y_min_place,
                                                           alpha_place,
                                                           R,
                                                           stream_chunk,
                                                           [&](const long b, const long c, const double* const y_min_vals, const double* const alpha_vals) {
                                                                 //// (guard 3: Stan's checks and stock's two early returns on the chunk; a chunk that meets one is not computed)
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
                                                                       if (std::isinf(y_dbl)) a_y_is_inf = true;
                                                                 }
                                                                 if (a_y_negative || has_bad_y_min || has_bad_alpha || a_y_below_y_min || a_y_is_inf) return;
                                                                 //// (stock's P = sum(log1m(exp_prod)), row by row)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       P += stan::math::log1m(std::exp(alpha_vals[k] * std::log(y_min_vals[k] / y_dbl)));
                                                                 }
                                                           })) {
                        //// (guard 3: Stan's checks in stock's order: y non-negative, y_min, then alpha positive finite)
                        if (a_y_negative) stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
                        if (has_bad_y_min) stan::math::check_positive_finite(function, "Scale parameter", first_bad_y_min);
                        if (has_bad_alpha) stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                        //// (stock's early returns, every partial 0: any y below y_min -> negative infinity, then any y infinite -> 0)
                        if (a_y_below_y_min) return stan::math::var(stan::math::negative_infinity());
                        if (a_y_is_inf) return stan::math::var(0.0);
                        return stan::math::var(new node_of_streamed_pareto_lcdf(P, y_min_place, alpha_place, R, stream_chunk, y_ptr, y_sc));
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
      double P = 0.0;
      bool every_row_checks = true;
      //// (Stan's two early returns: a y below its y_min gives negative infinity, else an infinite y gives 0, both
      ////  with no gradient; such a row's maths is not made, as Stan returns before it)
      bool a_y_below_its_y_min = false;
      bool an_infinite_y = false;
      //// (Stan's own Eigen body of pareto_lcdf on each chunk, term for term: log_quot = log(y_min / y), exp_prod =
      ////  exp(alpha log_quot), P the sum of log1m(exp_prod) (its value log1p(-exp_prod), not throwing before Stan's
      ////  checks do), common_deriv = exp_prod / (1 - exp_prod), common_deriv2 = -alpha / y_min common_deriv, the
      ////  partials -common_deriv2 exp(log_quot), common_deriv2, -common_deriv log_quot; its to_ref intermediates held
      ////  in the one workspace of the chunks, taken once and reused for every chunk)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_log_quot, w_exp_prod, w_common_deriv, w_common_deriv2;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(y_min_o, y_min, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto y_min_val = values_of_the_chunk(y_min_o, y_min, s, n);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, n);
            //// (Stan's checks: y nonnegative; y_min, alpha positive finite (above 0 and below infinity))
            every_row_checks = every_row_checks && every_one_of(y_val >= 0.0)
                               && every_one_of((y_min_val > 0.0) && (y_min_val < infinity))
                               && every_one_of((alpha_val > 0.0) && (alpha_val < infinity));
            a_y_below_its_y_min = a_y_below_its_y_min || any_one_of(y_val < y_min_val);
            an_infinite_y = an_infinite_y || any_one_of(y_val == infinity);
            const auto log_quot = w_log_quot.hold(log_of(y_min_val / y_val), n);
            const auto exp_prod = w_exp_prod.hold(exp_of(alpha_val * log_quot), n);
            //// (cut SQ1: stock's sum(log1m(exp_prod)) has no packets, one sequential redux through every chunk; before,
            ////  sum_of_the_chunk, kept)
            // P += sum_of_the_chunk(log1p_of(-exp_prod), n);
            add_the_sum_of_the_chunk(P, log1p_of(-exp_prod), n);
            //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in the
            ////  reverse, from the lines below)
            //// (cut IL1d: stock's to_ref_if conditions (:66-73) and its int 1: common_deriv held only when (y or y_min) and
            ////  alpha have vars, common_deriv2 only when y and y_min have vars, else their lazy expressions; a lazy
            ////  common_deriv makes an expression with no packets, so exp(log_quot) in y's line is std::exp each element and a
            ////  one-number operand's sum is sequential. Before, both held always with 1.0, kept)
            if (y_takes_it_here || y_min_takes_it_here || alpha_takes_it_here) {
                  // const auto common_deriv = w_common_deriv.hold(exp_prod / (1.0 - exp_prod), n);
                  const auto common_deriv = [&]() {
                        if constexpr ((y_has_vars || y_min_has_vars) && alpha_has_vars) {
                              return w_common_deriv.hold(exp_prod / (1 - exp_prod), n);
                        } else {
                              return exp_prod / (1 - exp_prod);
                        }
                  }();
                  if (y_takes_it_here || y_min_takes_it_here) {
                        // const auto common_deriv2 = w_common_deriv2.hold(-alpha_val * (1.0 / y_min_val) * common_deriv, n);
                        const auto common_deriv2 = [&]() {
                              if constexpr (y_has_vars && y_min_has_vars) {
                                    return w_common_deriv2.hold(-alpha_val * (1.0 / y_min_val) * common_deriv, n);
                              } else {
                                    return -alpha_val * (1.0 / y_min_val) * common_deriv;
                              }
                        }();
                        if (y_takes_it_here) {
                              take_the_partials_of_the_chunk(y_o, s, n, -common_deriv2 * exp_of(log_quot));
                        }
                        if (y_min_takes_it_here) {
                              take_the_partials_of_the_chunk(y_min_o, s, n, common_deriv2);
                        }
                  }
                  if (alpha_takes_it_here) {
                        take_the_partials_of_the_chunk(alpha_o, s, n, -common_deriv * log_quot);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double y_min_i = y_min_o.value(i);
                  const double alpha_i = alpha_o.value(i);
                  //// (Stan's checks: y nonnegative; y_min, alpha positive finite)
                  every_row_checks = every_row_checks && y_i >= 0 && std::isfinite(y_min_i) && y_min_i > 0
                      && std::isfinite(alpha_i) && alpha_i > 0;
                  if (y_i < y_min_i) {
                        a_y_below_its_y_min = true;
                        continue;
                  }
                  if (std::isinf(y_i)) {
                        an_infinite_y = true;
                        continue;
                  }
                  const double log_quot = std::log(y_min_i / y_i);
                  const double exp_prod = std::exp(alpha_i * log_quot);
                  //// (Stan's log1m(exp_prod), its value log1p(-exp_prod), not throwing before Stan's checks do)
                  P += std::log1p(-exp_prod);
                  //// (Stan's partials)
                  const double common_deriv = exp_prod / (1 - exp_prod);
                  if constexpr (y_has_vars || y_min_has_vars) {
                        const double y_min_inv = 1.0 / y_min_i;
                        const double common_deriv2 = -alpha_i * y_min_inv * common_deriv;
                        if constexpr (y_has_vars) {
                              y_o.take_the_partial(i, -common_deriv2 * std::exp(log_quot));
                        }
                        if constexpr (y_min_has_vars) {
                              y_min_o.take_the_partial(i, common_deriv2);
                        }
                  }
                  if constexpr (alpha_has_vars) {
                        alpha_o.take_the_partial(i, -common_deriv * log_quot);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(y_min));
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
      }
      if (a_y_below_its_y_min) {
            return stan::math::var(stan::math::negative_infinity());
      }
      if (an_infinite_y) {
            return stan::math::var(0.0);
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of pareto_lcdf, as the chunk loop above takes them (prim/prob/pareto_lcdf.hpp :76-92):
            ////  log_quot = log(y_min / y), exp_prod = exp(alpha log_quot), common_deriv = exp_prod / (1 - exp_prod),
            ////  common_deriv2 = -alpha / y_min common_deriv: -common_deriv2 exp(log_quot) for y, common_deriv2 for
            ////  y_min, -common_deriv log_quot for alpha; the operands' values from their own records, nothing captured)
            //// (cut KL1plc, cdb946f3's KL1: the lines keep the places of the forward's own pieces w_log_quot and
            ////  w_exp_prod, chunk-long rooms of the evaluation's store the forward is done with)
            // const auto lines = [](const operand_run_by_chunks* operands,
            const auto lines = [room_of_log_quot = w_log_quot.place,
                                room_of_exp_prod = w_exp_prod.place](const operand_run_by_chunks* operands,
                                                                     const long s,
                                                                     const long m,
                                                                     double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& y_min_r = operands[1];
                  const operand_run_by_chunks& alpha_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const y_min_room = rooms[1];
                  double* const alpha_room = rooms[2];
                  //// (cut KL1plc: stock's body on the chunk (prim/prob/pareto_lcdf :66-97): log_quot = log(y_min / y) and
                  ////  exp_prod = exp(alpha log_quot) held as stock's to_ref (Eigen's log and exp); common_deriv =
                  ////  exp_prod / (1 - exp_prod); common_deriv2 = -alpha inv(y_min) common_deriv into the first room asked
                  ////  for of y_min, y; y's -common_deriv2 exp(log_quot) (Eigen's exp), that room its own last; alpha's
                  ////  -common_deriv log_quot. A one-number operand is its double, stock's scalar log)
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (y_min_r.is_a_column && m > 0) (void)y_min_r.value(s);
                  if (alpha_r.is_a_column && m > 0) (void)alpha_r.value(s);
                  const bool every_value_is_plain = (!y_r.is_a_column || y_r.plain_values != nullptr)
                                                    && (!y_min_r.is_a_column || y_min_r.plain_values != nullptr)
                                                    && (!alpha_r.is_a_column || alpha_r.plain_values != nullptr);
                  const bool log_quot_is_a_column = y_r.is_a_column || y_min_r.is_a_column;
                  const bool every_piece_is_there = (log_quot_is_a_column == false || room_of_log_quot != nullptr)
                                                    && room_of_exp_prod != nullptr;
                  double* const room_of_common_deriv2 = y_min_room != nullptr ? y_min_room : y_room;
                  if (m > 0 && every_value_is_plain && every_piece_is_there) {
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& y_min_val, const auto& alpha_val) {
                              const auto log_quot = [&]() {
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(y_min_val / y_val)>>::value) {
                                          return std::log(static_cast<double>(y_min_val / y_val));
                                    } else {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(room_of_log_quot, m) = (y_min_val / y_val).log();
                                          return Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_log_quot, m);
                                    }
                              }();
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(alpha_val * log_quot)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("pareto_lcdf's lines with every operand a number", m);
                              } else {
                                    Eigen::Map<Eigen::Array<double, -1, 1>> exp_prod(room_of_exp_prod, m);
                                    exp_prod = (alpha_val * log_quot).exp();
                                    //// (cut IL1d: stock's int 1; y's exp(log_quot) is std::exp each element when stock's
                                    ////  common_deriv and common_deriv2 are both lazy, here neither y_min nor alpha of vars, else
                                    ////  Eigen's packet exp)
                                    // const auto common_deriv = exp_prod / (1.0 - exp_prod);
                                    const auto common_deriv = exp_prod / (1 - exp_prod);
                                    const bool the_exp_is_one_by_one = !y_min_r.has_vars && !alpha_r.has_vars;
                                    if (room_of_common_deriv2 != nullptr) {
                                          Eigen::Map<Eigen::Array<double, -1, 1>> common_deriv2(room_of_common_deriv2, m);
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(y_min_val)>>::value) {
                                                common_deriv2 = -alpha_val * (1.0 / static_cast<double>(y_min_val)) * common_deriv;
                                          } else {
                                                common_deriv2 = -alpha_val * y_min_val.inverse() * common_deriv;
                                          }
                                          if (y_room != nullptr && y_room != room_of_common_deriv2) {
                                                if constexpr (std::is_arithmetic<std::decay_t<decltype(log_quot)>>::value) {
                                                      Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m)
                                                          = -common_deriv2 * std::exp(static_cast<double>(log_quot));
                                                } else if (the_exp_is_one_by_one) {
                                                      Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m)
                                                          = -common_deriv2 * log_quot.unaryExpr([](const double v) { return std::exp(v); });
                                                } else {
                                                      Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = -common_deriv2 * log_quot.exp();
                                                }
                                          }
                                          if (room_of_common_deriv2 == y_room) {
                                                if constexpr (std::is_arithmetic<std::decay_t<decltype(log_quot)>>::value) {
                                                      common_deriv2 = -common_deriv2 * std::exp(static_cast<double>(log_quot));
                                                } else if (the_exp_is_one_by_one) {
                                                      common_deriv2 = -common_deriv2 * log_quot.unaryExpr([](const double v) { return std::exp(v); });
                                                } else {
                                                      common_deriv2 = -common_deriv2 * log_quot.exp();
                                                }
                                          }
                                    }
                                    if (alpha_room != nullptr) {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m) = -common_deriv * log_quot;
                                    }
                              }
                        };
                        const auto with_alpha = [&](const auto& y_val, const auto& y_min_val) {
                              if (alpha_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, y_min_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(alpha_r.plain_values + s, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, y_min_val, alpha_r.value(s));
                              }
                        };
                        const auto with_y_min = [&](const auto& y_val) {
                              if (y_min_r.is_a_column) {
                                    with_alpha(y_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(y_min_r.plain_values + s, m));
                              } else {
                                    with_alpha(y_val, y_min_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_y_min(Eigen::Map<const Eigen::Array<double, -1, 1>>(y_r.plain_values + s, m));
                        } else {
                              with_y_min(y_r.value(s));
                        }
                        return;
                  }
                  //// (cut KL1plc b, KL1lpt b's form: a column with no plain values. Each row's y_min / y (when log_quot is a
                  ////  column) and alpha go into the forward's pieces; then log_quot = log(.) and exp_prod = exp(alpha
                  ////  log_quot) over the chunk with Eigen, as stock's to_ref; then the arithmetic lines row by row; then y's
                  ////  -common_deriv2 exp(log_quot) over the chunk with Eigen. A one-number log_quot is stock's scalar log)
                  const bool by_the_pieces = m > 0 && room_of_exp_prod != nullptr
                                             && (log_quot_is_a_column == false || room_of_log_quot != nullptr);
                  if (by_the_pieces) {
                        for (long n = s; n < s + m; n++) {
                              if (log_quot_is_a_column) room_of_log_quot[n - s] = y_min_r.value(n) / y_r.value(n);
                              room_of_exp_prod[n - s] = alpha_r.value(n);
                        }
                        const double log_quot_of_one_number = log_quot_is_a_column ? 0.0 : std::log(y_min_r.value(s) / y_r.value(s));
                        Eigen::Map<Eigen::Array<double, -1, 1>> exp_prod(room_of_exp_prod, m);
                        if (log_quot_is_a_column) {
                              Eigen::Map<Eigen::Array<double, -1, 1>> log_quot(room_of_log_quot, m);
                              log_quot = log_quot.log();
                              exp_prod = (exp_prod * log_quot).exp();
                        } else {
                              exp_prod = (exp_prod * log_quot_of_one_number).exp();
                        }
                        for (long n = s; n < s + m; n++) {
                              const double common_deriv = exp_prod[n - s] / (1.0 - exp_prod[n - s]);
                              const double log_quot_n = log_quot_is_a_column ? room_of_log_quot[n - s] : log_quot_of_one_number;
                              if (y_room != nullptr || y_min_room != nullptr) {
                                    const double common_deriv2 = -alpha_r.value(n) * (1.0 / y_min_r.value(n)) * common_deriv;
                                    if (y_min_room != nullptr) y_min_room[n - s] = common_deriv2;
                                    if (y_room != nullptr) y_room[n - s] = common_deriv2;
                              }
                              if (alpha_room != nullptr) alpha_room[n - s] = -common_deriv * log_quot_n;
                        }
                        if (y_room != nullptr) {
                              Eigen::Map<Eigen::Array<double, -1, 1>> y_line(y_room, m);
                              if (log_quot_is_a_column) {
                                    y_line = -y_line * Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_log_quot, m).exp();
                              } else {
                                    y_line = -y_line * std::exp(log_quot_of_one_number);
                              }
                        }
                        return;
                  }
                  for (long n = s; n < s + m; n++) {
                        const double y_min_dbl = y_min_r.value(n);
                        const double alpha_dbl = alpha_r.value(n);
                        const double log_quot = std::log(y_min_dbl / y_r.value(n));
                        const double exp_prod = std::exp(alpha_dbl * log_quot);
                        const double common_deriv = exp_prod / (1.0 - exp_prod);
                        const double common_deriv2 = -alpha_dbl * (1.0 / y_min_dbl) * common_deriv;
                        if (y_room != nullptr) y_room[n - s] = -common_deriv2 * std::exp(log_quot);
                        if (y_min_room != nullptr) y_min_room[n - s] = common_deriv2;
                        if (alpha_room != nullptr) alpha_room[n - s] = -common_deriv * log_quot;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(P, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
