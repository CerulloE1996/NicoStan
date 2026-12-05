#pragma once
//// pareto_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/pareto_lccdf.hpp, term for term (0 when any y is below its y_min, minus
//// infinity when any y is infinite; log_quot = log(y_min / y), the value the sum of alpha * log_quot, the partials
//// -alpha / y_min * exp(log_quot), alpha / y_min and log_quot), written into the store of the evaluation made once
//// instead of the containers Stan makes. One pass, chunk by chunk, runs Stan's own Eigen expressions on the chunk's
//// view of the operands (values_of_the_chunk), its to_ref intermediates held in the one workspace of the chunks, taken
//// once and reused for every chunk: Stan's checks, its two tests, the value and each row's partials. Stan makes its
//// checks and tests before its maths; here they are read after the chunks, in Stan's order, and an early return makes
//// a node of no rows, so the maths of those chunks is never read. The one node's reverse adds the adjoint times the
//// partials chunk by chunk. A scalar operand's partial is Stan's broadcast one, added up over the rows. Nothing bigger
//// than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX52: the streaming node of pareto_lccdf over two pure-numbers held columns, y_min and alpha, through TH2,
////  EX51's form (pareto_lcdf.hpp): 6 scalar and pointer fields on Stan's arena, nothing of R. Stock's
////  edge<1> = alpha_div_y_min * N / max_size(y_min, alpha) and edge<2> = log_quot (prim/prob/pareto_lccdf.hpp), with
////  both held of size R so N = max_size(y_min, alpha) = R, worked out again in the reverse row by row)
class node_of_streamed_pareto_lccdf final : public stan::math::vari {

public:
      const long y_min_place_;
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_pareto_lccdf(const double value,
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
                                                       const Eigen::Map<const Eigen::Array<double, -1, 1>> ym(y_min_vals, m);
                                                       const Eigen::Map<const Eigen::Array<double, -1, 1>> al(alpha_vals, m);
                                                       Eigen::Map<Eigen::Array<double, -1, 1>> ym_adj(y_min_adjs, m);
                                                       Eigen::Map<Eigen::Array<double, -1, 1>> al_adj(alpha_adjs, m);
                                                       ym_adj = seed * (al / ym);
                                                       if (y_ptr_ != nullptr) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> yv(y_ptr_ + b, m);
                                                             al_adj = seed * (ym / yv).log();
                                                       } else {
                                                             al_adj = seed * (ym / y_scalar_).log();
                                                       }
                                                 });

      }

};

template <typename T_y, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_scale, T_shape> pareto_lccdf_by_chunks(const T_y& y,
                                                                  const T_scale& y_min,
                                                                  const T_shape& alpha) {

      static constexpr const char* function = "pareto_lccdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Scale parameter", y_min,
                                         "Shape parameter", alpha);
      const long R = static_cast<long>(stan::math::max_size(y, y_min, alpha));
      //// (cut EX52: TH2 streaming when y_min and alpha are both pure-numbers held DAGs (two places) and y numbers that
      ////  persist (guard 1); any other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_scale>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_same<std::decay_t<T_shape>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex52_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex52_y_is_a_number) {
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
                        if constexpr (ex52_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex52_y_is_a_number) {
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
                                                                 //// (stock's P = sum(alpha * log_quot), row by row)
                                                                 const Eigen::Map<const Eigen::Array<double, -1, 1>> ym(y_min_vals, c);
                                                                 const Eigen::Map<const Eigen::Array<double, -1, 1>> al(alpha_vals, c);
                                                                 if (y_ptr != nullptr) {
                                                                       const Eigen::Map<const Eigen::Array<double, -1, 1>> yv(y_ptr + b, c);
                                                                       P += (al * (ym / yv).log()).sum();
                                                                 } else {
                                                                       P += (al * (ym / y_sc).log()).sum();
                                                                 }
                                                           })) {
                        //// (guard 3: Stan's checks in stock's order: y non-negative, y_min, then alpha positive finite)
                        if (a_y_negative) stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
                        if (has_bad_y_min) stan::math::check_positive_finite(function, "Scale parameter", first_bad_y_min);
                        if (has_bad_alpha) stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                        //// (stock's early returns, every partial 0: any y below y_min -> 0, then any y infinite -> negative infinity)
                        if (a_y_below_y_min) return stan::math::var(0.0);
                        if (a_y_is_inf) return stan::math::var(stan::math::negative_infinity());
                        return stan::math::var(new node_of_streamed_pareto_lccdf(P, y_min_place, alpha_place, R, stream_chunk, y_ptr, y_sc));
                  }
            }
      }
      //// (cut MW3: the calculator's bytes of a row; before, chunk_size_of(R), kept)
      // const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(R);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale>() + bytes_of_a_row_of<T_shape>());
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale>() + bytes_of_a_row_of<T_shape>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && stan::is_constant_all<T_shape>::value);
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
      //// (Stan's checks (y nonnegative, y_min and alpha positive finite), and Stan's two tests: a y below its y_min
      ////  (every row), a y infinite (the rows of y))
      bool every_row_checks = true;
      bool a_y_is_below_its_y_min = false;
      bool a_y_is_infinite = false;
      double P = 0.0;
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_log_quot, w_alpha_div_y_min;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(y_min_o, y_min, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto y_min_val = values_of_the_chunk(y_min_o, y_min, s, n);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, n);
            every_row_checks = every_row_checks && every_one_of(y_val >= 0.0)
                               && every_one_of((y_min_val > 0.0) && (y_min_val < infinity))
                               && every_one_of((alpha_val > 0.0) && (alpha_val < infinity));
            a_y_is_below_its_y_min = a_y_is_below_its_y_min || any_one_of(y_val < y_min_val);
            a_y_is_infinite = a_y_is_infinite || any_one_of((y_val == infinity) || (y_val == -infinity));
            //// (Stan's log_quot, the sum of alpha * log_quot, and each row's partials)
            const auto log_quot = w_log_quot.hold(log_of(y_min_val / y_val), n);
            P += sum_of_the_chunk(alpha_val * log_quot, n);
            if (y_takes_it_here || y_min_takes_it_here) {
                  const auto alpha_div_y_min = w_alpha_div_y_min.hold(alpha_val / y_min_val, n);
                  if constexpr (y_has_vars) {
                        take_the_partials_of_the_chunk(y_o, s, n, -alpha_div_y_min * exp_of(log_quot));
                  }
                  if constexpr (y_min_has_vars) {
                        take_the_partials_of_the_chunk(y_min_o, s, n, alpha_div_y_min);
                  }
            }
            if constexpr (alpha_has_vars) {
                  take_the_partials_of_the_chunk(alpha_o, s, n, log_quot);
            }
      }
      //// (the two passes of one element at a time this body replaces, kept)
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long n = std::min(R - s, rows_of_a_chunk);
      //       fill_the_rows_of(y_o, y, s, n);
      //       fill_the_rows_of(y_min_o, y_min, s, n);
      //       fill_the_rows_of(alpha_o, alpha, s, n);
      //       for (long i = s; i < s + n; i++) {
      //             const double y_i = y_o.value(i);
      //             const double y_min_i = y_min_o.value(i);
      //             const double alpha_i = alpha_o.value(i);
      //             every_row_checks = every_row_checks && y_i >= 0 && std::isfinite(y_min_i) && y_min_i > 0
      //                 && std::isfinite(alpha_i) && alpha_i > 0;
      //             a_y_is_below_its_y_min = a_y_is_below_its_y_min || (y_i < y_min_i);
      //             if (y_o.is_a_column || i == 0) {
      //                   a_y_is_infinite = a_y_is_infinite || std::isinf(y_i);
      //             }
      //       }
      // }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(y_min));
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
      }
      if (a_y_is_below_its_y_min) {
            //// (Stan's return of 0, every partial zero; no row is read in the reverse)
            return stan::math::var(new node_of_a_function_run_by_chunks<3>(0.0, o, 0, rows_of_a_chunk));
      }
      if (a_y_is_infinite) {
            //// (Stan's return of minus infinity, every partial zero)
            return stan::math::var(
                new node_of_a_function_run_by_chunks<3>(stan::math::negative_infinity(), o, 0, rows_of_a_chunk));
      }
      // double P = 0.0;
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long e = std::min(R, s + rows_of_a_chunk);
      //       for (long i = s; i < e; i++) {
      //             const double y_min_i = y_min_o.value(i);
      //             const double alpha_i = alpha_o.value(i);
      //             const double log_quot = std::log(y_min_i / y_o.value(i));
      //             P += alpha_i * log_quot;
      //             const double alpha_div_y_min = alpha_i / y_min_i;
      //             if constexpr (y_has_vars) {
      //                   y_o.take_the_partial(i, -alpha_div_y_min * std::exp(log_quot));
      //             }
      //             if constexpr (y_min_has_vars) {
      //                   y_min_o.take_the_partial(i, alpha_div_y_min);
      //             }
      //             if constexpr (alpha_has_vars) {
      //                   alpha_o.take_the_partial(i, log_quot);
      //             }
      //       }
      // }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of pareto_lccdf, as the chunk loop above takes them: -alpha / y_min exp(log_quot) for y,
            ////  alpha / y_min for y_min, log_quot for alpha, with log_quot = log(y_min / y) (prim/prob/pareto_lccdf.hpp);
            ////  the operands' values from their own records, nothing captured)
            const auto lines = [room_of_log_quot = w_log_quot.place](const operand_run_by_chunks* operands,
                                                                    const long s,
                                                                    const long m,
                                                                    double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& y_min_r = operands[1];
                  const operand_run_by_chunks& alpha_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const y_min_room = rooms[1];
                  double* const alpha_room = rooms[2];
                  //// (cut KL1pl: stock's to_ref sequence (prim/prob/pareto_lccdf.hpp :63-96), each one assignment of its own:
                  ////  log_quot = log(y_min_val / y_val) into the forward's own piece, alpha_div_y_min = alpha_val / y_min_val
                  ////  into y_min's partial room (or y's when y_min has none), y's -alpha_div_y_min * exp(log_quot), alpha's
                  ////  log_quot last. A column with no plain values has its chunk's values copied first into the room its
                  ////  path reads first. A one-number operand is its double, stock's scalar log)
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (y_min_r.is_a_column && m > 0) (void)y_min_r.value(s);
                  if (alpha_r.is_a_column && m > 0) (void)alpha_r.value(s);
                  const bool y_is_held_here = y_r.is_a_column && y_r.plain_values == nullptr;
                  const bool y_min_is_held_here = y_min_r.is_a_column && y_min_r.plain_values == nullptr;
                  const bool alpha_is_held_here = alpha_r.is_a_column && alpha_r.plain_values == nullptr;
                  const bool log_quot_is_a_column = y_r.is_a_column || y_min_r.is_a_column;
                  double* const room_of_alpha_div_y_min = (y_min_room != nullptr) ? y_min_room : y_room;
                  double* const room_of_a_held_y_min = (room_of_alpha_div_y_min != nullptr) ? room_of_alpha_div_y_min : alpha_room;
                  double* const room_of_a_held_alpha
                      = y_min_is_held_here ? ((y_min_room != nullptr) ? y_room : nullptr) : room_of_alpha_div_y_min;
                  const bool the_rooms_are_there = (!log_quot_is_a_column || room_of_log_quot != nullptr)
                                                   && (!y_min_is_held_here || room_of_a_held_y_min != nullptr)
                                                   && (!alpha_is_held_here || room_of_alpha_div_y_min == nullptr
                                                       || room_of_a_held_alpha != nullptr);
                  if (m > 0 && the_rooms_are_there) {
                        if (y_is_held_here) {
                              for (long i = 0; i < m; i++) room_of_log_quot[i] = y_r.value(s + i);
                        }
                        if (y_min_is_held_here) {
                              for (long i = 0; i < m; i++) room_of_a_held_y_min[i] = y_min_r.value(s + i);
                        }
                        if (alpha_is_held_here && room_of_a_held_alpha != nullptr) {
                              for (long i = 0; i < m; i++) room_of_a_held_alpha[i] = alpha_r.value(s + i);
                        }
                        const double* const values_of_y = y_is_held_here ? room_of_log_quot : y_r.plain_values + (y_r.is_a_column ? s : 0);
                        const double* const values_of_y_min
                            = y_min_is_held_here ? room_of_a_held_y_min : y_min_r.plain_values + (y_min_r.is_a_column ? s : 0);
                        const double* const values_of_alpha
                            = alpha_is_held_here ? room_of_a_held_alpha : alpha_r.plain_values + (alpha_r.is_a_column ? s : 0);
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& y_min_val, const auto& alpha_val) {
                              const auto log_quot = [&]() {
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(y_min_val / y_val)>>::value) {
                                          return std::log(static_cast<double>(y_min_val / y_val));
                                    } else {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(room_of_log_quot, m) = (y_min_val / y_val).log();
                                          return Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_log_quot, m);
                                    }
                              }();
                              if (y_room != nullptr || y_min_room != nullptr) {
                                    const auto alpha_div_y_min = [&]() {
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(alpha_val / y_min_val)>>::value) {
                                                return static_cast<double>(alpha_val / y_min_val);
                                          } else {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(room_of_alpha_div_y_min, m) = alpha_val / y_min_val;
                                                return Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_alpha_div_y_min, m);
                                          }
                                    }();
                                    if (y_room != nullptr) {
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(log_quot)>>::value) {
                                                ::nico::auto_chunking::never_run_unchunked("pareto_lccdf's lines with a column y and one-number log_quot", m);
                                          } else {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = -alpha_div_y_min * log_quot.exp();
                                          }
                                    }
                              }
                              if (alpha_room != nullptr) {
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(log_quot)>>::value) {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m).setConstant(log_quot);
                                    } else {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m) = log_quot;
                                    }
                              }
                        };
                        const auto with_alpha = [&](const auto& y_val, const auto& y_min_val) {
                              if (alpha_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, y_min_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_alpha, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, y_min_val, alpha_r.value(s));
                              }
                        };
                        const auto with_y_min = [&](const auto& y_val) {
                              if (y_min_r.is_a_column) {
                                    with_alpha(y_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_y_min, m));
                              } else {
                                    with_alpha(y_val, y_min_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_y_min(Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_y, m));
                        } else {
                              with_y_min(y_r.value(s));
                        }
                        return;
                  }
                  //// (a chunk the lines above cannot take, a held column with no room for its values, stops by name; the
                  ////  row loop of std::log / std::exp is gone, so one numeric path is left)
                  if (m > 0) {
                        ::nico::auto_chunking::never_run_unchunked("pareto_lccdf's lines with a held column and no room for its values", m);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(P, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
