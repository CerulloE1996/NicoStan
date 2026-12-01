#pragma once
//// exponential_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/exponential_lcdf.hpp, term for term and in its order, written into the store
//// of the evaluation made once instead of the containers Stan makes. The forward runs the value and each row's
//// partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger
//// than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/exponential_lcdf_declared.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/log1m.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX1 b: Task 20b streaming node of exponential_lcdf over a pure-numbers held beta, the WB1 form
////  (weibull_lccdf.hpp): 5 scalar and pointer fields on Stan's arena, nothing of R. Beta's partial, stock's
////  partials<1> = -rep_deriv * y_val, rep_deriv = -exp_val / (1.0 - exp_val), exp_val = exp(-beta_val * y_val)
////  (prim/prob/exponential_lcdf.hpp), worked out again in the reverse chunk by chunk in the helper's adjs room)
class node_of_streamed_exponential_lcdf final : public stan::math::vari {

public:
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_exponential_lcdf(const double value,
                                        const long beta_place,
                                        const long R,
                                        const long rows_of_a_chunk,
                                        const double* const y_ptr,
                                        const double y_scalar)
          : stan::math::vari(value),
            beta_place_(beta_place),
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
            stream_pure_numbers_held_reverse(beta_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> beta_val(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> exp_val_then_adjs(adjs, m);
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_val(y_ptr_ + b, m);
                                                         exp_val_then_adjs = (-beta_val * y_val).exp();
                                                         exp_val_then_adjs = seed * (-(-exp_val_then_adjs / (1.0 - exp_val_then_adjs)) * y_val);
                                                   } else {
                                                         exp_val_then_adjs = (-beta_val * y_scalar_).exp();
                                                         exp_val_then_adjs = seed * (-(-exp_val_then_adjs / (1.0 - exp_val_then_adjs)) * y_scalar_);
                                                   }
                                             });

      }

};

template <typename T_y, typename T_inv_scale>
stan::return_type_t<T_y, T_inv_scale> exponential_lcdf_by_chunks(const T_y& y,
                                                                  const T_inv_scale& beta) {

      static constexpr const char* function = "exponential_lcdf";
      //// (Stan reads the rows of both operands as one array; consistent sizes, so no row is read past an operand's
      ////  end)
      stan::math::check_consistent_sizes(function, "Random variable", y, "Inverse scale parameter", beta);
      const long R = static_cast<long>(stan::math::max_size(y, beta));
      //// (cut EX1 b: Task 20b streaming when beta is a pure-numbers held DAG and y numbers that persist (guard 1); any
      ////  other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_inv_scale>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex1_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex1_y_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(beta, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const long chunk_cap = std::min(R, stream_chunk);
                  double* const exp_buf
                      = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281651L>>(chunk_cap).data();
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex1_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex1_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  double cdf_log = 0.0;
                  bool a_y_below_0 = false;
                  bool has_bad_beta = false;
                  double first_bad_beta = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> beta_val(vals, c);
                                                             //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                             const bool beta_ok = (beta_val > 0.0).all() && beta_val.isFinite().all();
                                                             if (!beta_ok && !has_bad_beta) {
                                                                   for (long k = 0; k < c; k++) {
                                                                         if (!(vals[k] > 0.0 && std::isfinite(vals[k]))) {
                                                                               has_bad_beta = true;
                                                                               first_bad_beta = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             //// (stock's exp_val = exp(-beta_val * y_val), held apart so its exp stays Eigen's, then
                                                             ////  sum(log1m(exp_val)), stan::math::log1m on each element as stock's vectorised call)
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> exp_val(exp_buf, c);
                                                             if (y_ptr != nullptr) {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_val(y_ptr + b, c);
                                                                   if (!(y_val >= 0.0).all()) a_y_below_0 = true;
                                                                   if (a_y_below_0 || has_bad_beta) return;
                                                                   exp_val = (-beta_val * y_val).exp();
                                                             } else {
                                                                   if (!(y_sc >= 0.0)) a_y_below_0 = true;
                                                                   if (a_y_below_0 || has_bad_beta) return;
                                                                   exp_val = (-beta_val * y_sc).exp();
                                                             }
                                                             add_the_sum_of_the_chunk(cdf_log, exp_val.unaryExpr([](const double x) { return stan::math::log1m(x); }), c);
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: y, then beta)
                        if (a_y_below_0) stan::math::check_nonnegative(function, "Random variable", y);
                        if (has_bad_beta) stan::math::check_positive_finite(function, "Inverse scale parameter", first_bad_beta);
                        return stan::math::var(new node_of_streamed_exponential_lcdf(cdf_log, held_place, R, stream_chunk, y_ptr, y_sc));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_inv_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as rayleigh_lpdf.hpp :25-34)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value && !stan::is_constant_all<T_inv_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_inv_scale>();
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1: y, beta)
      operand_run_by_chunks o[2] = {operand_of(y, R, kind_of_the_partials), operand_of(beta, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& beta_o = o[1];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_inv_scale>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool beta_takes_it_here = beta_has_vars && !(beta_o.is_a_column && beta_o.kind_of_the_partial == 3);
      //// (Stan's value, sum(log1m(exp(-beta y))), and partials, rep_deriv = -exp_val / (1 - exp_val), d/dy =
      ////  -rep_deriv beta, d/dbeta = -rep_deriv y)
      double cdf_log = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1-FW, normal_lpdf.hpp's form: one column of vars that can take its partials in the forward (the
      ////  operand's own test): they go into the block's gradient in the forward, chunk by chunk, assigned where first
      ////  written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(beta_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : beta_o;
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      //// (Stan's own Eigen body of exponential_lcdf on each chunk, term for term: exp_val = exp(-beta y), the sum of
      ////  log1m(exp_val) (Stan's scalar log1m on each element, as apply_scalar_unary runs it), rep_deriv = -exp_val /
      ////  (1 - exp_val) and the partials; its to_ref intermediates held in the one workspace of the chunks, taken once
      ////  and reused for every chunk. A chunk that fails Stan's checks takes no maths, as Stan's checks throw first)
      const auto log1m_of = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return stan::math::log1m(static_cast<double>(e));
            } else {
                  return e.unaryExpr([](const double x) { return stan::math::log1m(x); });
            }
      };
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_exp_val, w_rep_deriv;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto beta_val = values_of_the_chunk(beta_o, beta, s, n);
            //// (Stan's checks: y nonnegative; beta positive finite)
            every_row_checks = every_row_checks && every_one_of(y_val >= 0.0)
                               && every_one_of((beta_val > 0.0) && (beta_val < infinity));
            if (!every_row_checks) break;
            const auto exp_val = w_exp_val.hold(exp_of(-beta_val * y_val), n);
            //// (cut SQ1: stock's sum(log1m(exp_val)) has no packets, one sequential redux through every chunk; before,
            ////  sum_of_the_chunk, kept)
            // cdf_log += sum_of_the_chunk(log1m_of(exp_val), n);
            add_the_sum_of_the_chunk(cdf_log, log1m_of(exp_val), n);
            //// (cut KL1elc: under kind 3 stock's rep_deriv is held, so the lines have its room)
            if (kind_of_the_partials == 3) {
                  (void)w_rep_deriv.hold(-exp_val / (1.0 - exp_val), n);
            }
            //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in the
            ////  reverse, from the lines below)
            if (y_takes_it_here || beta_takes_it_here) {
                  const auto rep_deriv = w_rep_deriv.hold(-exp_val / (1.0 - exp_val), n);
                  if (y_takes_it_here) {
                        take_the_partials_of_the_chunk(y_o, s, n, -rep_deriv * beta_val);
                  }
                  if (beta_takes_it_here) {
                        take_the_partials_of_the_chunk(beta_o, s, n, -rep_deriv * y_val);
                  }
            }
            //// (cut FWP1-FW: the one column's own partials of the chunk into the block's gradient, Stan's -rep_deriv
            ////  beta for y and -rep_deriv y for beta, rep_deriv = -exp_val / (1 - exp_val))
            if (column_added_in_the_forward != nullptr) {
                  const auto rep_deriv = w_rep_deriv.hold(-exp_val / (1.0 - exp_val), n);
                  if (column_added_in_the_forward == &y_o) {
                        y_o.add_the_partials_of_the_rows(s, n, -rep_deriv * beta_val);
                  } else {
                        beta_o.add_the_partials_of_the_rows(s, n, -rep_deriv * y_val);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double beta_i = beta_o.value(i);
                  //// (Stan's checks: y nonnegative; beta positive finite)
                  every_row_checks = every_row_checks && y_i >= 0 && std::isfinite(beta_i) && beta_i > 0;
                  const double exp_val = stan::math::exp(-beta_i * y_i);
                  cdf_log += stan::math::log1m(exp_val);
                  const double rep_deriv = -exp_val / (1.0 - exp_val);
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, -rep_deriv * beta_i);
                  }
                  if constexpr (beta_has_vars) {
                        beta_o.take_the_partial(i, -rep_deriv * y_i);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Inverse scale parameter", stan::math::value_of(beta));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of exponential_lcdf, as the chunk loop above takes them (prim/prob/exponential_lcdf.hpp
            ////  :44-57): exp_val = exp(-beta y), rep_deriv = -exp_val / (1 - exp_val): -rep_deriv beta for y, -rep_deriv y
            ////  for beta; the operands' values from their own records, nothing captured)
            //// (cut KL1elc: the lines run stock's to_ref sequence into the forward's own pieces, as CF1e: exp_val (Eigen's
            ////  exp), rep_deriv; with both rooms asked, y's line into exp_val's piece (free by then), beta's into its room,
            ////  then y's copied into its room, a held y and a held beta each read before its room is written. The row
            ////  loop of std::exp before, kept below, no longer reached)
            const auto lines = [piece_of_exp_val = w_exp_val, piece_of_rep_deriv = w_rep_deriv](const operand_run_by_chunks* operands,
                                                                                                             const long s,
                                                                                                             const long m,
                                                                                                             double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& beta_r = operands[1];
                  double* const y_room = rooms[0];
                  double* const beta_room = rooms[1];
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (beta_r.is_a_column && m > 0) (void)beta_r.value(s);
                  const bool y_is_held_here = y_r.is_a_column && y_r.plain_values == nullptr;
                  const bool beta_is_held_here = beta_r.is_a_column && beta_r.plain_values == nullptr;
                  const bool the_rooms_are_there = (!y_is_held_here || y_room != nullptr) && (!beta_is_held_here || beta_room != nullptr);
                  const bool a_room_is_asked = y_room != nullptr || beta_room != nullptr;
                  if (m > 0 && !the_rooms_are_there && a_room_is_asked) {
                        ::nico::auto_chunking::never_run_unchunked("exponential_lcdf's lines with a held column and no room for its values", m);
                  }
                  if (m > 0 && a_room_is_asked) {
                        if (y_is_held_here) {
                              for (long i = 0; i < m; i++) y_room[i] = y_r.value(s + i);
                        }
                        if (beta_is_held_here) {
                              for (long i = 0; i < m; i++) beta_room[i] = beta_r.value(s + i);
                        }
                        const double* const values_of_y = y_is_held_here ? y_room : y_r.plain_values + (y_r.is_a_column ? s : 0);
                        const double* const values_of_beta = beta_is_held_here ? beta_room : beta_r.plain_values + (beta_r.is_a_column ? s : 0);
                        //// (stock's to_ref into the forward's piece of the same intermediate, as workspace_of_a_chunk::hold, with
                        ////  the piece made in the forward: a number stays a number; an array with no piece stops by name)
                        const auto into_its_piece = [m](const workspace_of_a_chunk& piece, const auto& e) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                                    return static_cast<double>(e);
                              } else {
                                    if (piece.place == nullptr || piece.room < m) {
                                          ::nico::auto_chunking::never_run_unchunked("exponential_lcdf's lines with no piece of the forward for an intermediate", m);
                                    }
                                    partials_of_a_chunk held(piece.place, m);
                                    held = e;
                                    return array_of_a_chunk(piece.place, m);
                              }
                        };
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& beta_val) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(-beta_val * y_val)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("exponential_lcdf's lines with every operand a number", m);
                              } else {
                                    const auto exp_val = into_its_piece(piece_of_exp_val, exp_of(-beta_val * y_val));
                                    const auto rep_deriv = into_its_piece(piece_of_rep_deriv, -exp_val / (1.0 - exp_val));
                                    if (y_room != nullptr && beta_room != nullptr) {
                                          partials_of_a_chunk(piece_of_exp_val.place, m) = -rep_deriv * beta_val;
                                          partials_of_a_chunk(beta_room, m) = -rep_deriv * y_val;
                                          partials_of_a_chunk(y_room, m) = array_of_a_chunk(piece_of_exp_val.place, m);
                                    } else if (y_room != nullptr) {
                                          partials_of_a_chunk(y_room, m) = -rep_deriv * beta_val;
                                    } else {
                                          partials_of_a_chunk(beta_room, m) = -rep_deriv * y_val;
                                    }
                              }
                        };
                        const auto with_beta = [&](const auto& y_val) {
                              if (beta_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, array_of_a_chunk(values_of_beta, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, beta_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_beta(array_of_a_chunk(values_of_y, m));
                        } else {
                              with_beta(y_r.value(s));
                        }
                        return;
                  }
                  for (long n = s; n < s + 0; n++) {
                        const double y_i = y_r.value(n);
                        const double beta_i = beta_r.value(n);
                        const double exp_val = std::exp(-beta_i * y_i);
                        const double rep_deriv = -exp_val / (1.0 - exp_val);
                        if (y_room != nullptr) y_room[n - s] = -rep_deriv * beta_i;
                        if (beta_room != nullptr) beta_room[n - s] = -rep_deriv * y_i;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<2, partial_lines_of_every_column_at_once<decltype(lines)>>(cdf_log, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(cdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
