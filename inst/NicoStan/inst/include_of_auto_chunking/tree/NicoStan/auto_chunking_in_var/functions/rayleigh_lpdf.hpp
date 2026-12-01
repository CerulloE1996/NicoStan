#pragma once
//// rayleigh_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/rayleigh_lpdf.hpp, term for term and in its order (y_over_sigma = y / sigma;
//// -0.5 sum(y_over_sigma^2), -2 log sigma, log y; its partials through scaled_diff = y_over_sigma / sigma), written
//// into the store of the evaluation made once instead of the containers Stan makes. The forward runs the value and
//// each row's partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. A
//// scalar operand's log is taken once, as Stan's broadcast takes it once. Nothing bigger than min(50, chunk_size) is
//// made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD8: streaming vari node for rayleigh_lpdf(y_const, sigma_held) over a pure-numbers held sigma DAG, Task 20b:
////  5 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_rayleigh_lpdf_sigma final : public stan::math::vari {

public:
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_rayleigh_lpdf_sigma(const double value,
                                           const long sigma_place,
                                           const long R,
                                           const long rows_of_a_chunk,
                                           const double* const y_ptr,
                                           const double y_scalar)
          : stan::math::vari(value),
            sigma_place_(sigma_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar) {}

      void chain() final {

            if (adj_ == 0.0) return;
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double y_sc = y_scalar_;
            stream_pure_numbers_held_reverse(sigma_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> sigma_v(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> out(adjs, m);
                                                   out = sigma_v.inverse();
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr_ + b, m);
                                                         out = seed * ((y_v * out) * (out * (y_v * out)) - 2.0 * out);
                                                   } else {
                                                         out = seed * ((y_sc * out) * (out * (y_sc * out)) - 2.0 * out);
                                                   }
                                             });

      }

};

template <bool propto, typename T_y, typename T_scale>
stan::return_type_t<T_y, T_scale> rayleigh_lpdf_by_chunks(const T_y& y,
                                                          const T_scale& sigma) {

      using stan::math::include_summand;
      static constexpr const char* function = "rayleigh_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Scale parameter", sigma);
      const long R = static_cast<long>(stan::math::max_size(y, sigma));
      //// (cut SD8: Task 20b O(chunk_size) streaming path for rayleigh_lpdf(y_const, sigma_held))
      constexpr bool sd8_y_is_scalar = stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value;
      constexpr bool sd8_y_is_contig_double
          = std::is_same<std::decay_t<T_y>, std::vector<double>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, 1, -1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      if constexpr ((sd8_y_is_scalar || sd8_y_is_contig_double)
                    && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd8_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(sigma, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd8_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd8_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd8_sigma_summand = include_summand<propto, T_scale>::value;
                  constexpr bool sd8_y_summand = include_summand<propto, T_y>::value;
                  double sum_y_over_sigma_sq = 0.0;
                  double sum_log_sigma = 0.0;
                  double sum_log_y = 0.0;
                  bool every_row_checks = true;
                  bool has_bad_sigma = false;
                  double first_bad_sigma = 0.0;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> sigma_v(vals, m);
                                                             const bool sigma_ok = (sigma_v > 0.0).all();
                                                             if (!sigma_ok && !has_bad_sigma) {
                                                                   for (long k = 0; k < m; k++) {
                                                                         if (!(vals[k] > 0.0)) {
                                                                               has_bad_sigma = true;
                                                                               first_bad_sigma = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             bool y_ok = true;
                                                             if constexpr (sd8_y_is_scalar) {
                                                                   y_ok = (y_sc > 0.0);
                                                                   if (!y_ok && !has_bad_y) {
                                                                         has_bad_y = true;
                                                                         first_bad_y = y_sc;
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   y_ok = (y_v > 0.0).all();
                                                                   if (!y_ok && !has_bad_y) {
                                                                         for (long k = 0; k < m; k++) {
                                                                               if (!(y_ptr[b + k] > 0.0)) {
                                                                                     has_bad_y = true;
                                                                                     first_bad_y = y_ptr[b + k];
                                                                                     break;
                                                                               }
                                                                         }
                                                                   }
                                                             }
                                                             if (!sigma_ok || !y_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             if constexpr (sd8_y_is_scalar) {
                                                                   sum_y_over_sigma_sq += (y_sc * sigma_v.inverse()).square().sum();
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   sum_y_over_sigma_sq += (y_v * sigma_v.inverse()).square().sum();
                                                                   if constexpr (sd8_y_summand) {
                                                                         sum_log_y += y_v.log().sum();
                                                                   }
                                                             }
                                                             if constexpr (sd8_sigma_summand) {
                                                                   sum_log_sigma += sigma_v.log().sum();
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_sigma) {
                                    stan::math::check_positive(function, "Scale parameter", first_bad_sigma);
                              }
                              if (has_bad_y) {
                                    stan::math::check_positive(function, "Random variable", first_bad_y);
                              }
                        }
                        double logp = -0.5 * sum_y_over_sigma_sq;
                        if constexpr (sd8_sigma_summand) {
                              logp -= 2.0 * sum_log_sigma;
                        }
                        if constexpr (sd8_y_summand) {
                              logp += sd8_y_is_scalar ? (std::log(y_sc) * static_cast<double>(R)) : sum_log_y;
                        }
                        return stan::math::var(new node_of_streamed_rayleigh_lpdf_sigma(logp,
                                                                                        held_place,
                                                                                        R,
                                                                                        stream_chunk,
                                                                                        y_ptr,
                                                                                        y_sc));
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_scale>();
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1: y, sigma)
      operand_run_by_chunks o[2] = {operand_of(y, R, kind_of_the_partials), operand_of(sigma, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& sigma_o = o[1];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool sigma_takes_it_here = sigma_has_vars && !(sigma_o.is_a_column && sigma_o.kind_of_the_partial == 3);
      constexpr bool sigma_summand = include_summand<propto, T_scale>::value;
      constexpr bool y_summand = include_summand<propto, T_y>::value;
      //// (the log of a scalar operand, taken once: Stan takes it once and broadcasts it to every row)
      const double log_sigma_of_a_scalar = sigma_o.is_a_column ? 0.0 : std::log(sigma_o.number);
      const double log_y_of_a_scalar = y_o.is_a_column ? 0.0 : std::log(y_o.number);
      double sum_of_y_over_sigma_square = 0.0;
      double sum_of_log_sigma = 0.0;
      double sum_of_log_y = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1-FW, normal_lpdf.hpp's form: one column of vars that can take its partials in the forward (the
      ////  operand's own test): they go into the block's gradient in the forward, chunk by chunk, assigned where first
      ////  written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(sigma_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : sigma_o;
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      //// (Stan's own Eigen body of rayleigh_lpdf on each chunk, term for term: inv_sigma = inv(sigma), y_over_sigma =
      ////  y inv_sigma, the sums of square(y_over_sigma), log(sigma) and log(y), scaled_diff = inv_sigma y_over_sigma,
      ////  the partials inv(y) - scaled_diff and y_over_sigma scaled_diff - 2 inv_sigma; its to_ref intermediates held
      ////  in the one workspace of the chunks, taken once and reused for every chunk)
      (void)log_sigma_of_a_scalar;
      (void)log_y_of_a_scalar;
      workspace_of_a_chunk w_inv_sigma, w_y_over_sigma, w_scaled_diff;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, n);
            //// (Stan's checks: sigma positive; y positive)
            every_row_checks = every_row_checks && every_one_of(sigma_val > 0.0) && every_one_of(y_val > 0.0);
            const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, n);
            const auto y_over_sigma = w_y_over_sigma.hold(y_val * inv_sigma, n);
            sum_of_y_over_sigma_square += sum_of_the_chunk(y_over_sigma * y_over_sigma, n);
            if constexpr (sigma_summand) {
                  sum_of_log_sigma += sum_of_the_chunk(log_of(sigma_val), n);
            }
            if constexpr (y_summand) {
                  sum_of_log_y += sum_of_the_chunk(log_of(y_val), n);
            }
            if (y_takes_it_here || sigma_takes_it_here) {
                  const auto scaled_diff = w_scaled_diff.hold(inv_sigma * y_over_sigma, n);
                  if (y_takes_it_here) {
                        take_the_partials_of_the_chunk(y_o, s, n, 1.0 / y_val - scaled_diff);
                  }
                  if (sigma_takes_it_here) {
                        take_the_partials_of_the_chunk(sigma_o, s, n, y_over_sigma * scaled_diff - 2.0 * inv_sigma);
                  }
            }
            //// (cut FWP1-FW: the one column's own partials of the chunk into the block's gradient, Stan's inv(y) -
            ////  scaled_diff for y and y_over_sigma scaled_diff - 2 inv_sigma for sigma)
            if (column_added_in_the_forward != nullptr) {
                  operand_run_by_chunks& c = *column_added_in_the_forward;
                  const auto scaled_diff = w_scaled_diff.hold(inv_sigma * y_over_sigma, n);
                  if (&c == &y_o) {
                        c.add_the_partials_of_the_rows(s, n, 1.0 / y_val - scaled_diff);
                  } else {
                        c.add_the_partials_of_the_rows(s, n, y_over_sigma * scaled_diff - 2.0 * inv_sigma);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double sigma_i = sigma_o.value(i);
                  //// (Stan's checks: sigma positive; y positive)
                  every_row_checks = every_row_checks && sigma_i > 0 && y_i > 0;
                  const double inv_sigma = 1.0 / sigma_i;
                  const double y_over_sigma = y_i * inv_sigma;
                  sum_of_y_over_sigma_square += y_over_sigma * y_over_sigma;
                  if constexpr (sigma_summand) {
                        sum_of_log_sigma += sigma_o.is_a_column ? std::log(sigma_i) : log_sigma_of_a_scalar;
                  }
                  if constexpr (y_summand) {
                        sum_of_log_y += y_o.is_a_column ? std::log(y_i) : log_y_of_a_scalar;
                  }
                  //// (Stan's partials)
                  const double scaled_diff = inv_sigma * y_over_sigma;
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, 1.0 / y_i - scaled_diff);
                  }
                  if constexpr (sigma_has_vars) {
                        sigma_o.take_the_partial(i, y_over_sigma * scaled_diff - 2.0 * inv_sigma);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive(function, "Scale parameter", stan::math::value_of(sigma));
            stan::math::check_positive(function, "Random variable", stan::math::value_of(y));
      }
      //// (Stan's own log density, its terms in its order)
      double logp = -0.5 * sum_of_y_over_sigma_square;
      //// (cut SN1r, cdb946f3's 18:2x: stock's terms left to right (:57-62), 2.0 * sum(log(sigma)) * N / size(sigma) and
      ////  sum(log(y)) * N / size(y), N = max_size(y, sigma); a one-number operand's sum is its one log, size 1. The
      ////  terms before, kept)
      const double N_of_the_rows = static_cast<double>(R);
      if constexpr (sigma_summand) {
            // logp -= 2.0 * sum_of_log_sigma;
            const double S_sigma = sigma_o.is_a_column ? sum_of_log_sigma : std::log(sigma_o.number);
            logp -= 2.0 * S_sigma * N_of_the_rows / static_cast<double>(stan::math::size(sigma));
      }
      if constexpr (y_summand) {
            // logp += sum_of_log_y;
            const double S_y = y_o.is_a_column ? sum_of_log_y : std::log(y_o.number);
            logp += S_y * N_of_the_rows / static_cast<double>(stan::math::size(y));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of rayleigh_lpdf, as the chunk loop above takes them: 1 / y - scaled_diff for y,
            ////  y_over_sigma scaled_diff - 2 inv_sigma for sigma, with scaled_diff = inv_sigma y_over_sigma shared
            ////  (prim/prob/rayleigh_lpdf.hpp :66-73); the operands' values read from their own records in the store,
            ////  nothing captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& sigma_r = operands[1];
                  double* const y_room = rooms[0];
                  double* const sigma_room = rooms[1];
                  //// (cut EX5f, LG1's form: each operand once a chunk, its number or a Map of its plain values + s, then
                  ////  stock's own expressions (prim/prob/rayleigh_lpdf.hpp :61-82) into the rooms, all doubles. A column
                  ////  with no plain values keeps the loop below)
                  bool the_chunk_is_done = false;
                  const auto view_of = [s, m](const operand_run_by_chunks& r, const auto& f) {
                        if (!r.is_a_column) {
                              f(r.value(s));
                              return;
                        }
                        (void)r.value(s);
                        if (r.plain_values != nullptr) f(Eigen::Map<const Eigen::Array<double, -1, 1>>(r.plain_values + s, m));
                  };
                  if (m > 0) {
                        view_of(y_r, [&](const auto& y_v) {
                              view_of(sigma_r, [&](const auto& sigma_v) {
                                    if constexpr (!(std::is_arithmetic<std::decay_t<decltype(y_v)>>::value
                                                    && std::is_arithmetic<std::decay_t<decltype(sigma_v)>>::value)) {
                                          const auto inv_sigma = [&]() {
                                                if constexpr (std::is_arithmetic<std::decay_t<decltype(sigma_v)>>::value) {
                                                      return 1.0 / static_cast<double>(sigma_v);
                                                } else {
                                                      return sigma_v.inverse();
                                                }
                                          }();
                                          const auto y_over_sigma = y_v * inv_sigma;
                                          const auto scaled_diff = inv_sigma * y_over_sigma;
                                          if (y_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = [&]() {
                                                if constexpr (std::is_arithmetic<std::decay_t<decltype(y_v)>>::value) {
                                                      return 1.0 / static_cast<double>(y_v);
                                                } else {
                                                      return y_v.inverse();
                                                }
                                          }() - scaled_diff;
                                          if (sigma_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m) = y_over_sigma * scaled_diff - 2.0 * inv_sigma;
                                          the_chunk_is_done = true;
                                    }
                              });
                        });
                  }
                  if (the_chunk_is_done) return;
                  for (long n = s; n < s + m; n++) {
                        const double y_dbl = y_r.value(n);
                        const double inv_sigma = 1.0 / sigma_r.value(n);
                        const double y_over_sigma = y_dbl * inv_sigma;
                        const double scaled_diff = inv_sigma * y_over_sigma;
                        if (y_room != nullptr) y_room[n - s] = 1.0 / y_dbl - scaled_diff;
                        if (sigma_room != nullptr) sigma_room[n - s] = y_over_sigma * scaled_diff - 2.0 * inv_sigma;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<2, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
