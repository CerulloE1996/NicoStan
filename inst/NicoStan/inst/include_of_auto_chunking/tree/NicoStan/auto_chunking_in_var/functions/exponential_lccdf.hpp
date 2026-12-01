#pragma once
//// exponential_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/exponential_lccdf.hpp, term for term and in its order, written into
//// the store of the evaluation made once instead of the containers Stan makes. The forward runs the value and each
//// row's partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing
//// bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/exponential_lccdf_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX1 a: Task 20b streaming node of exponential_lccdf over a pure-numbers held beta, the WB1 form
////  (weibull_lccdf.hpp): 5 scalar and pointer fields on Stan's arena, nothing of R. Beta's partial, stock's
////  partials<1> = -y_val (prim/prob/exponential_lccdf.hpp), worked out in the reverse chunk by chunk)
class node_of_streamed_exponential_lccdf final : public stan::math::vari {

public:
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_exponential_lccdf(const double value,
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
                                                   (void)vals;
                                                   if (y_ptr_ != nullptr) {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                             = seed * (-Eigen::Map<const Eigen::Array<double, -1, 1>>(y_ptr_ + b, m));
                                                   } else {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m).setConstant(seed * (-y_scalar_));
                                                   }
                                             });

      }

};

template <typename T_y, typename T_inv_scale>
stan::return_type_t<T_y, T_inv_scale> exponential_lccdf_by_chunks(const T_y& y,
                                                                   const T_inv_scale& beta) {

      static constexpr const char* function = "exponential_lccdf";
      //// (Stan reads the rows of both operands as one array; consistent sizes, so no row is read past an operand's
      ////  end)
      stan::math::check_consistent_sizes(function, "Random variable", y, "Inverse scale parameter", beta);
      const long R = static_cast<long>(stan::math::max_size(y, beta));
      //// (cut EX1 a: Task 20b streaming when beta is a pure-numbers held DAG and y numbers that persist (guard 1); any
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
                  double sum_beta_y = 0.0;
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
                                                             if (y_ptr != nullptr) {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_val(y_ptr + b, c);
                                                                   if (!(y_val >= 0.0).all()) a_y_below_0 = true;
                                                                   if (a_y_below_0 || has_bad_beta) return;
                                                                   //// (stock's -sum(beta_val * y_val), its sum chunk by chunk)
                                                                   add_the_sum_of_the_chunk(sum_beta_y, beta_val * y_val, c);
                                                             } else {
                                                                   if (!(y_sc >= 0.0)) a_y_below_0 = true;
                                                                   if (a_y_below_0 || has_bad_beta) return;
                                                                   add_the_sum_of_the_chunk(sum_beta_y, beta_val * y_sc, c);
                                                             }
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: y, then beta)
                        if (a_y_below_0) stan::math::check_nonnegative(function, "Random variable", y);
                        if (has_bad_beta) stan::math::check_positive_finite(function, "Inverse scale parameter", first_bad_beta);
                        return stan::math::var(new node_of_streamed_exponential_lccdf(-sum_beta_y, held_place, R, stream_chunk, y_ptr, y_sc));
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
      //// (Stan's value, -sum(beta y), and partials, d/dy = -beta, d/dbeta = -y; a scalar's partial is the sum over its
      ////  rows, as Stan's broadcast)
      double sum_beta_y = 0.0;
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
      //// (Stan's own Eigen body of exponential_lccdf on each chunk, term for term: the checks, sum(beta_val y_val), the
      ////  partials -beta_val and -y_val (a number for a scalar, taken for every row, as Stan's Constant))
      constexpr double infinity = std::numeric_limits<double>::infinity();
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto beta_val = values_of_the_chunk(beta_o, beta, s, n);
            //// (Stan's checks: y nonnegative; beta positive finite)
            every_row_checks = every_row_checks && every_one_of(y_val >= 0.0)
                               && every_one_of((beta_val > 0.0) && (beta_val < infinity));
            sum_beta_y += sum_of_the_chunk(beta_val * y_val, n);
            //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in the
            ////  reverse, from the lines below)
            if (y_takes_it_here) {
                  take_the_partials_of_the_chunk(y_o, s, n, -beta_val);
            }
            if (beta_takes_it_here) {
                  take_the_partials_of_the_chunk(beta_o, s, n, -y_val);
            }
            //// (cut FWP1-FW: the one column's own partials of the chunk into the block's gradient, Stan's -beta for y and
            ////  -y for beta)
            if (column_added_in_the_forward == &y_o) {
                  y_o.add_the_partials_of_the_rows(s, n, -beta_val);
            } else if (column_added_in_the_forward == &beta_o) {
                  beta_o.add_the_partials_of_the_rows(s, n, -y_val);
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double beta_i = beta_o.value(i);
                  //// (Stan's checks: y nonnegative; beta positive finite)
                  every_row_checks = every_row_checks && y_i >= 0 && std::isfinite(beta_i) && beta_i > 0;
                  sum_beta_y += beta_i * y_i;
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, -beta_i);
                  }
                  if constexpr (beta_has_vars) {
                        beta_o.take_the_partial(i, -y_i);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Inverse scale parameter", stan::math::value_of(beta));
      }
      const double ccdf_log = -sum_beta_y;
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of exponential_lccdf, as the chunk loop above takes them (prim/prob/exponential_lccdf.hpp
            ////  :48-65): -beta for y, -y for beta; the operands' values from their own records, nothing captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& beta_r = operands[1];
                  double* const y_room = rooms[0];
                  double* const beta_room = rooms[1];
                  //// (cut EX5e, LG1's form: each operand once a chunk, its number or a Map of its plain values + s, then
                  ////  stock's -beta_val and -y_val (prim/prob/exponential_lccdf.hpp :60-80) into the rooms. A column with no
                  ////  plain values keeps the loop below)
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
                              view_of(beta_r, [&](const auto& beta_v) {
                                    if (y_room != nullptr) {
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(beta_v)>>::value) {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m).setConstant(-beta_v);
                                          } else {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = -beta_v;
                                          }
                                    }
                                    if (beta_room != nullptr) {
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(y_v)>>::value) {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(beta_room, m).setConstant(-y_v);
                                          } else {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(beta_room, m) = -y_v;
                                          }
                                    }
                                    the_chunk_is_done = true;
                              });
                        });
                  }
                  if (the_chunk_is_done) return;
                  for (long n = s; n < s + m; n++) {
                        if (y_room != nullptr) y_room[n - s] = -beta_r.value(n);
                        if (beta_room != nullptr) beta_room[n - s] = -y_r.value(n);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<2, partial_lines_of_every_column_at_once<decltype(lines)>>(ccdf_log, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(ccdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
