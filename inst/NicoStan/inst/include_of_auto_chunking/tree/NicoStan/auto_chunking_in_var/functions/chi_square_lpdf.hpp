#pragma once
//// chi_square_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/chi_square_lpdf.hpp, term for term and in its order, written into the store
//// of the evaluation made once instead of the containers Stan makes. The forward runs the value and each row's
//// partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger
//// than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD8: streaming vari node for chi_square_lpdf(y_const, nu_held) over a pure-numbers held nu DAG, Task 20b:
////  5 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_chi_square_lpdf_nu final : public stan::math::vari {

public:
      const long nu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_chi_square_lpdf_nu(const double value,
                                          const long nu_place,
                                          const long R,
                                          const long rows_of_a_chunk,
                                          const double* const y_ptr,
                                          const double y_scalar)
          : stan::math::vari(value),
            nu_place_(nu_place),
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
            const double log_y_sc = y_ptr_ == nullptr ? std::log(y_scalar_) : 0.0;
            stream_pure_numbers_held_reverse(nu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> nu_v(vals, m);
                                                   const auto digamma_half_nu
                                                       = (0.5 * nu_v).unaryExpr([](const double x) { return stan::math::digamma(x); });
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr_ + b, m);
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                             = seed * ((y_v.log() - digamma_half_nu) * 0.5 - stan::math::HALF_LOG_TWO);
                                                   } else {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                             = seed * ((log_y_sc - digamma_half_nu) * 0.5 - stan::math::HALF_LOG_TWO);
                                                   }
                                             });

      }

};

template <bool propto, typename T_y, typename T_dof>
stan::return_type_t<T_y, T_dof> chi_square_lpdf_by_chunks(const T_y& y,
                                                          const T_dof& nu) {

      using stan::math::digamma;
      using stan::math::HALF_LOG_TWO;
      using stan::math::include_summand;
      using stan::math::lgamma;
      static constexpr const char* function = "chi_square_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Degrees of freedom parameter", nu);
      const long R = static_cast<long>(stan::math::max_size(y, nu));
      //// (cut SD8: Task 20b O(chunk_size) streaming path for chi_square_lpdf(y_const, nu_held))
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
                    && !stan::is_constant_all<T_dof>::value && !stan::is_stan_scalar<std::decay_t<T_dof>>::value) {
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
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(nu, R, held_place)) {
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
                  const double log_y_scalar = (sd8_y_is_scalar && y_sc >= 0.0) ? std::log(y_sc) : 0.0;
                  constexpr bool sd8_nu_summand = include_summand<propto, T_dof>::value;
                  constexpr bool sd8_y_summand = include_summand<propto, T_y>::value;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_nu_lgamma_half_nu = 0.0;
                  double sum_half_nu_log_y = 0.0;
                  double sum_y = 0.0;
                  bool every_row_checks = true;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_nu = false;
                  double first_bad_nu = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> nu_v(vals, m);
                                                             const bool nu_ok = ((nu_v > 0.0) && (nu_v < inf)).all();
                                                             if (!nu_ok && !has_bad_nu) {
                                                                   for (long k = 0; k < m; k++) {
                                                                         if (!(vals[k] > 0.0 && vals[k] < inf)) {
                                                                               has_bad_nu = true;
                                                                               first_bad_nu = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             bool y_ok = true;
                                                             if constexpr (sd8_y_is_scalar) {
                                                                   y_ok = (y_sc >= 0.0);
                                                                   if (!y_ok && !has_bad_y) {
                                                                         has_bad_y = true;
                                                                         first_bad_y = y_sc;
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   y_ok = (y_v >= 0.0).all();
                                                                   if (!y_ok && !has_bad_y) {
                                                                         for (long k = 0; k < m; k++) {
                                                                               if (!(y_ptr[b + k] >= 0.0)) {
                                                                                     has_bad_y = true;
                                                                                     first_bad_y = y_ptr[b + k];
                                                                                     break;
                                                                               }
                                                                         }
                                                                   }
                                                             }
                                                             if (!y_ok || !nu_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             if constexpr (sd8_nu_summand) {
                                                                   add_the_sum_of_the_chunk(sum_nu_lgamma_half_nu,
                                                                                            nu_v * HALF_LOG_TWO
                                                                                                + (0.5 * nu_v).unaryExpr([](const double x) { return stan::math::lgamma(x); }),
                                                                                            m);
                                                             }
                                                             if constexpr (sd8_y_is_scalar) {
                                                                   sum_half_nu_log_y += ((0.5 * nu_v - 1.0) * log_y_scalar).sum();
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   sum_half_nu_log_y += ((0.5 * nu_v - 1.0) * y_v.log()).sum();
                                                                   if constexpr (sd8_y_summand) {
                                                                         sum_y += y_v.sum();
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_nonnegative(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_nu) {
                                    stan::math::check_positive_finite(function, "Degrees of freedom parameter", first_bad_nu);
                              }
                        }
                        double logp = 0.0;
                        if constexpr (sd8_nu_summand) {
                              logp -= sum_nu_lgamma_half_nu;
                        }
                        logp += sum_half_nu_log_y;
                        if constexpr (sd8_y_summand) {
                              logp -= sd8_y_is_scalar ? (0.5 * y_sc * static_cast<double>(R)) : (0.5 * sum_y);
                        }
                        return stan::math::var(new node_of_streamed_chi_square_lpdf_nu(logp,
                                                                                       held_place,
                                                                                       R,
                                                                                       stream_chunk,
                                                                                       y_ptr,
                                                                                       y_sc));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_dof>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_dof>>::value && !stan::is_constant_all<T_dof>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_dof>>::value && stan::is_constant_all<T_dof>::value);
      const int kind_of_the_partials = 0;
      //// (operands 0, 1: y, nu)
      operand_run_by_chunks o[2] = {operand_of(y, R, kind_of_the_partials), operand_of(nu, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& nu_o = o[1];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool nu_has_vars = !stan::is_constant_all<T_dof>::value;
      //// (Stan's summands, each kept apart and added in Stan's order at the end; a summand of scalars only is Stan's
      ////  one value times N, as Stan's sum(...) * N / size(...))
      constexpr bool nu_summand = include_summand<propto, T_dof>::value;
      constexpr bool y_summand = include_summand<propto, T_y>::value;
      //// (a scalar nu: digamma(nu / 2) once, as Stan's digamma(half_nu) of a scalar)
      const double digamma_half_nu_of_a_scalar = (nu_has_vars && !nu_o.is_a_column) ? digamma(0.5 * nu_o.number) : 0.0;
      double sum_nu_lgamma_half_nu = 0.0;
      double sum_half_nu_log_y = 0.0;
      double sum_y = 0.0;
      //// (cut CS2: a one-number nu's partial is stock's sum(log_y - digamma(half_nu)) * 0.5 - HALF_LOG_TWO * N
      ////  (prim/prob/chi_square_lpdf.hpp :214-215), its sum added chunk by chunk here and the rest once after them)
      double sum_log_y_minus_digamma_half_nu = 0.0;
      bool every_row_checks = true;
      //// (Stan's own Eigen body of chi_square_lpdf on each chunk, term for term: log_y = log(y_val) and half_nu =
      ////  0.5 nu_val held in the one workspace of the chunks (Stan's to_ref), sum(nu_val HALF_LOG_TWO + lgamma(half_nu))
      ////  of a column nu, sum((half_nu - 1) log_y), sum(y_val) of a column y, the partials (half_nu - 1) / y_val - 0.5
      ////  and (log_y - digamma(half_nu)) 0.5 - HALF_LOG_TWO; lgamma and digamma Stan's scalar functions on each element,
      ////  as apply_scalar_unary runs them; a scalar operand's terms are numbers, and of a scalar nu digamma once, above)
      constexpr bool y_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_y>>::value;
      constexpr bool nu_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_dof>>::value;
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_log_y, w_half_nu;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(nu_o, nu, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto nu_val = values_of_the_chunk(nu_o, nu, s, n);
            //// (Stan's checks: y nonnegative; nu positive finite (above 0 and below infinity, so not NaN))
            every_row_checks = every_row_checks && every_one_of(y_val >= 0.0)
                               && every_one_of((nu_val > 0.0) && (nu_val < infinity));
            const auto log_y = w_log_y.hold(log_of(y_val), n);
            const auto half_nu = w_half_nu.hold(0.5 * nu_val, n);
            if constexpr (nu_summand && !nu_is_a_scalar) {
                  //// (cut SQ1: stock's sum(nu HALF_LOG_TWO + lgamma(half_nu)) has no packets, one sequential redux through
                  ////  every chunk; before, the chunk's .sum() added, kept)
                  // sum_nu_lgamma_half_nu += (nu_val * HALF_LOG_TWO
                  //                           + half_nu.unaryExpr([](const double x) { return stan::math::lgamma(x); }))
                  //                              .sum();
                  add_the_sum_of_the_chunk(sum_nu_lgamma_half_nu, nu_val * HALF_LOG_TWO + half_nu.unaryExpr([](const double x) { return stan::math::lgamma(x); }), n);
            }
            if constexpr (!(y_is_a_scalar && nu_is_a_scalar)) {
                  sum_half_nu_log_y += sum_of_the_chunk((half_nu - 1.0) * log_y, n);
            }
            if constexpr (y_summand && !y_is_a_scalar) {
                  sum_y += sum_of_the_chunk(y_val, n);
            }
            if constexpr (y_has_vars) {
                  take_the_partials_of_the_chunk(y_o, s, n, (half_nu - 1.0) / y_val - 0.5);
            }
            if constexpr (nu_has_vars) {
                  if constexpr (nu_is_a_scalar) {
                        //// (cut CS2: the sum of stock's one-number partial; before, each row's (log_y - digamma) 0.5 -
                        ////  HALF_LOG_TWO, kept)
                        // take_the_partials_of_the_chunk(nu_o, s, n,
                        //                                (log_y - digamma_half_nu_of_a_scalar) * 0.5 - HALF_LOG_TWO);
                        sum_log_y_minus_digamma_half_nu += sum_of_the_chunk(log_y - digamma_half_nu_of_a_scalar, n);
                  } else {
                        take_the_partials_of_the_chunk(
                            nu_o, s, n,
                            (log_y - half_nu.unaryExpr([](const double x) { return stan::math::digamma(x); })) * 0.5
                                - HALF_LOG_TWO);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(nu_o, nu, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double nu_i = nu_o.value(i);
                  //// (Stan's checks: y nonnegative; nu positive finite)
                  every_row_checks = every_row_checks && y_i >= 0 && std::isfinite(nu_i) && nu_i > 0;
                  const double log_y_i = std::log(y_i);
                  const double half_nu_i = 0.5 * nu_i;
                  if constexpr (nu_summand) {
                        if (nu_o.is_a_column) sum_nu_lgamma_half_nu += nu_i * HALF_LOG_TWO + lgamma(half_nu_i);
                  }
                  if (y_o.is_a_column || nu_o.is_a_column) sum_half_nu_log_y += (half_nu_i - 1.0) * log_y_i;
                  if constexpr (y_summand) {
                        if (y_o.is_a_column) sum_y += y_i;
                  }
                  //// (Stan's partials: d/dy = (nu / 2 - 1) / y - 0.5; d/dnu = (log(y) - digamma(nu / 2)) * 0.5
                  ////  - HALF_LOG_TWO, a scalar nu the sum of its rows')
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, (half_nu_i - 1.0) / y_i - 0.5);
                  }
                  if constexpr (nu_has_vars) {
                        const double digamma_half_nu_i
                            = nu_o.is_a_column ? digamma(half_nu_i) : digamma_half_nu_of_a_scalar;
                        nu_o.take_the_partial(i, (log_y_i - digamma_half_nu_i) * 0.5 - HALF_LOG_TWO);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Degrees of freedom parameter", stan::math::value_of(nu));
      }
      const double N = static_cast<double>(R);
      //// (cut CS2: a one-number nu's one partial, stock :214-215, once)
      if constexpr (nu_has_vars && nu_is_a_scalar) {
            nu_o.partial_of_the_scalar = sum_log_y_minus_digamma_half_nu * 0.5 - HALF_LOG_TWO * N;
      }
      if constexpr (nu_summand) {
            if (!nu_o.is_a_column) sum_nu_lgamma_half_nu = (nu_o.number * HALF_LOG_TWO + lgamma(0.5 * nu_o.number)) * N;
      }
      if (!y_o.is_a_column && !nu_o.is_a_column) sum_half_nu_log_y = (0.5 * nu_o.number - 1.0) * std::log(y_o.number);
      if constexpr (y_summand) {
            if (!y_o.is_a_column) sum_y = y_o.number * N;
      }
      double logp = 0.0;
      //// (cut SN1chi, cdb946f3's 19:5x: stock's (sum(nu HALF_LOG_TWO + lgamma(half_nu)) N) / size(nu) and ((0.5 sum(y))
      ////  N) / size(y) for a column (:76-82), left to right; a one-number operand's term is already stock's. The lines
      ////  before, kept)
      // if constexpr (nu_summand) logp -= sum_nu_lgamma_half_nu;
      // logp += sum_half_nu_log_y;
      // if constexpr (y_summand) logp -= 0.5 * sum_y;
      if constexpr (nu_summand) {
            logp -= nu_o.is_a_column ? sum_nu_lgamma_half_nu * N / static_cast<double>(stan::math::size(nu)) : sum_nu_lgamma_half_nu;
      }
      logp += sum_half_nu_log_y;
      if constexpr (y_summand) {
            logp -= y_o.is_a_column ? 0.5 * sum_y * N / static_cast<double>(stan::math::size(y)) : 0.5 * sum_y;
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of chi_square_lpdf, as the chunk loop above takes them: (half_nu - 1) / y - 0.5 for y,
            ////  (log_y - digamma(half_nu)) 0.5 - HALF_LOG_TWO for nu (prim/prob/chi_square_lpdf.hpp :87-95), a scalar nu's
            ////  digamma once a chunk; the operands' values from their own records, nothing captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& nu_r = operands[1];
                  double* const y_room = rooms[0];
                  double* const nu_room = rooms[1];
                  const double digamma_half_nu_of_a_scalar
                      = (nu_room != nullptr && !nu_r.is_a_column) ? stan::math::digamma(0.5 * nu_r.value(s)) : 0.0;
                  //// (cut KL1chi: stock's log_y = log(y_val) of a column y (:192), Eigen's packet log over the chunk, into
                  ////  nu's room first, from y's plain values or a held y copied there; a one-number y std::log, as stock)
                  const bool log_y_is_in_the_room = nu_room != nullptr && y_r.is_a_column && m > 0;
                  if (log_y_is_in_the_room) {
                        (void)y_r.value(s);
                        Eigen::Map<Eigen::Array<double, -1, 1>> log_y(nu_room, m);
                        if (y_r.plain_values != nullptr) {
                              log_y = Eigen::Map<const Eigen::Array<double, -1, 1>>(y_r.plain_values + s, m).log();
                        } else {
                              for (long i = 0; i < m; i++) nu_room[i] = y_r.value(s + i);
                              log_y = log_y.log();
                        }
                  }
                  for (long i = s; i < s + m; i++) {
                        const double y_i = y_r.value(i);
                        const double half_nu_i = 0.5 * nu_r.value(i);
                        if (y_room != nullptr) y_room[i - s] = (half_nu_i - 1.0) / y_i - 0.5;
                        if (nu_room != nullptr) {
                              const double digamma_half_nu_i
                                  = nu_r.is_a_column ? stan::math::digamma(half_nu_i) : digamma_half_nu_of_a_scalar;
                              // nu_room[i - s] = (std::log(y_i) - digamma_half_nu_i) * 0.5 - HALF_LOG_TWO;
                              const double log_y_i = log_y_is_in_the_room ? nu_room[i - s] : std::log(y_i);
                              nu_room[i - s] = (log_y_i - digamma_half_nu_i) * 0.5 - HALF_LOG_TWO;
                        }
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<2, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
