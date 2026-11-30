#pragma once
//// rayleigh_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/rayleigh_lccdf.hpp, term for term and in its order (y_div_sigma_square =
//// y / sigma^2, the log ccdf -0.5 sum(y y_div_sigma_square), its partials -y_div_sigma_square and
//// y^2 / sigma^2 / sigma), written into the store of the evaluation made once instead of the containers Stan makes. The
//// forward runs the value and each row's partials chunk by chunk; the one node's reverse adds the adjoint times the
//// partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_scale>
stan::return_type_t<T_y, T_scale> rayleigh_lccdf_by_chunks(const T_y& y,
                                                           const T_scale& sigma) {

      static constexpr const char* function = "rayleigh_lccdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Scale parameter", sigma);
      const long R = static_cast<long>(stan::math::max_size(y, sigma));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as rayleigh_lpdf.hpp :25-34)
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
      double sum_of_y_square_div_sigma_square = 0.0;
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
      //// (Stan's own Eigen body of rayleigh_lccdf on each chunk, term for term: inv_sigma = inv(sigma_val),
      ////  y_div_sigma_square = y_val inv_sigma inv_sigma and y_square_div_sigma_square = y_val y_div_sigma_square held
      ////  in the one workspace of the chunks (Stan's to_ref), their sum, the partials -y_div_sigma_square and
      ////  y_square_div_sigma_square inv_sigma; a scalar sigma's inv_sigma is a number)
      workspace_of_a_chunk w_inv_sigma, w_y_div_sigma_square, w_y_square_div_sigma_square;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, n);
            //// (Stan's checks: y nonnegative; sigma positive)
            every_row_checks = every_row_checks && every_one_of(y_val >= 0.0) && every_one_of(sigma_val > 0.0);
            const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, n);
            const auto y_div_sigma_square = w_y_div_sigma_square.hold(y_val * inv_sigma * inv_sigma, n);
            const auto y_square_div_sigma_square = w_y_square_div_sigma_square.hold(y_val * y_div_sigma_square, n);
            sum_of_y_square_div_sigma_square += sum_of_the_chunk(y_square_div_sigma_square, n);
            //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in the
            ////  reverse, from the lines below)
            if (y_takes_it_here) {
                  take_the_partials_of_the_chunk(y_o, s, n, -y_div_sigma_square);
            }
            if (sigma_takes_it_here) {
                  take_the_partials_of_the_chunk(sigma_o, s, n, y_square_div_sigma_square * inv_sigma);
            }
            //// (cut FWP1-FW: the one column's own partials of the chunk into the block's gradient, Stan's
            ////  -y_div_sigma_square for y and y_square_div_sigma_square inv_sigma for sigma)
            if (column_added_in_the_forward == &y_o) {
                  y_o.add_the_partials_of_the_rows(s, n, -y_div_sigma_square);
            } else if (column_added_in_the_forward == &sigma_o) {
                  sigma_o.add_the_partials_of_the_rows(s, n, y_square_div_sigma_square * inv_sigma);
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double sigma_i = sigma_o.value(i);
                  //// (Stan's checks: y nonnegative; sigma positive)
                  every_row_checks = every_row_checks && y_i >= 0 && sigma_i > 0;
                  const double inv_sigma = 1.0 / sigma_i;
                  const double y_div_sigma_square = y_i * inv_sigma * inv_sigma;
                  const double y_square_div_sigma_square = y_i * y_div_sigma_square;
                  sum_of_y_square_div_sigma_square += y_square_div_sigma_square;
                  //// (Stan's partials)
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, -y_div_sigma_square);
                  }
                  if constexpr (sigma_has_vars) {
                        sigma_o.take_the_partial(i, y_square_div_sigma_square * inv_sigma);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive(function, "Scale parameter", stan::math::value_of(sigma));
      }
      const double ccdf_log = -0.5 * sum_of_y_square_div_sigma_square;
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of rayleigh_lccdf, as the chunk loop above takes them (prim/prob/rayleigh_lccdf.hpp
            ////  :47-58): inv_sigma = 1 / sigma, y_div_sigma_square = y inv_sigma inv_sigma: -y_div_sigma_square for y,
            ////  y y_div_sigma_square inv_sigma for sigma; the operands' values from their own records, nothing captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& sigma_r = operands[1];
                  double* const y_room = rooms[0];
                  double* const sigma_room = rooms[1];
                  //// (cut EX5g, LG1's form: each operand once a chunk, its number or a Map of its plain values + s, then
                  ////  stock's own expressions (prim/prob/rayleigh_lccdf.hpp :54-66) into the rooms, all doubles. A column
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
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(sigma_v)>>::value) {
                                                const double inv_sigma = 1.0 / static_cast<double>(sigma_v);
                                                if (y_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = -(y_v * inv_sigma * inv_sigma);
                                          } else {
                                                const auto inv_sigma = sigma_v.inverse();
                                                const auto y_div_sigma_square = y_v * inv_sigma * inv_sigma;
                                                if (y_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = -y_div_sigma_square;
                                                if (sigma_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m) = y_v * y_div_sigma_square * inv_sigma;
                                          }
                                          the_chunk_is_done = true;
                                    }
                              });
                        });
                  }
                  if (the_chunk_is_done) return;
                  for (long i = s; i < s + m; i++) {
                        const double y_i = y_r.value(i);
                        const double inv_sigma = 1.0 / sigma_r.value(i);
                        const double y_div_sigma_square = y_i * inv_sigma * inv_sigma;
                        if (y_room != nullptr) y_room[i - s] = -y_div_sigma_square;
                        if (sigma_room != nullptr) sigma_room[i - s] = y_i * y_div_sigma_square * inv_sigma;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<2, partial_lines_of_every_column_at_once<decltype(lines)>>(ccdf_log, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(ccdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
