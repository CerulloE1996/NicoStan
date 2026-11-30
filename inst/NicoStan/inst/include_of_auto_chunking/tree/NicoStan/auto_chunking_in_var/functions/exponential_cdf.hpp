#pragma once
//// exponential_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/exponential_cdf.hpp, in its order, written into the store of the evaluation
//// made once instead of the containers Stan makes. A cdf is a product over the rows, so the forward runs two passes of
//// the chunks, as dirichlet_lpdf: pass 1 Stan's checks, the product cdf and each row's exp_val / one_m_exp times beta
//// (d/dy) or y (d/dbeta); pass 2 each row's partial times cdf, as Stan's rep_deriv = exp_val / one_m_exp * cdf. The
//// one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is
//// made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/exponential_cdf_declared.hpp>
#include <stan/math/prim/fun/exp.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_inv_scale>
stan::return_type_t<T_y, T_inv_scale> exponential_cdf_by_chunks(const T_y& y,
                                                                 const T_inv_scale& beta) {

      static constexpr const char* function = "exponential_cdf";
      //// (Stan reads the rows of both operands as one array; consistent sizes, so no row is read past an operand's
      ////  end)
      stan::math::check_consistent_sizes(function, "Random variable", y, "Inverse scale parameter", beta);
      const long R = static_cast<long>(stan::math::max_size(y, beta));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_inv_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as rayleigh_lpdf.hpp :25-34)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value && !stan::is_constant_all<T_inv_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_inv_scale>();
      //// (cut CF1e, as CF1w: every column of vars is of kind 3, its stock line, cdf inside, worked out in the reverse once
      ////  cdf is known; the test before was columns_of_vars > columns_of_numbers && R sizeof(double) > rows_of_a_chunk
      ////  bytes_of_a_row ? 3 : 0)
      (void)columns_of_numbers;
      const int kind_of_the_partials = columns_of_vars > 0 ? 3 : 0;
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
      //// (pass 1, chunk by chunk: Stan's checks, y nonnegative, beta positive finite; cdf = prod(1 - exp(-beta y));
      ////  each row's exp_val / one_m_exp times beta (d/dy) and times y (d/dbeta))
      double cdf = 1.0;
      bool every_row_checks = true;
      //// (Stan's own Eigen body of exponential_cdf on each chunk, term for term: exp_val = exp(-beta_val y_val) and
      ////  one_m_exp = 1 - exp_val held in the one workspace of the chunks (Stan's to_ref), cdf the product of one_m_exp,
      ////  the partials beta_val exp_val / one_m_exp and y_val exp_val / one_m_exp, their factor cdf put on in the
      ////  reverse; a scalar operand's terms are numbers)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_exp_val, w_one_m_exp, w_exp_val_over_one_m_exp;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto beta_val = values_of_the_chunk(beta_o, beta, s, n);
            //// (Stan's checks: y nonnegative; beta positive finite (above 0 and below infinity, so not NaN))
            every_row_checks = every_row_checks && every_one_of(y_val >= 0.0)
                               && every_one_of((beta_val > 0.0) && (beta_val < infinity));
            const auto exp_val = w_exp_val.hold(exp_of(-beta_val * y_val), n);
            const auto one_m_exp = w_one_m_exp.hold(1.0 - exp_val, n);
            if constexpr (std::is_arithmetic<std::decay_t<decltype(one_m_exp)>>::value) {
                  cdf *= std::pow(one_m_exp, static_cast<double>(n));
            } else {
                  cdf *= one_m_exp.prod();
            }
            //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in the
            ////  reverse, from the lines below)
            //// (cut CF1e: no partial here, as cdf is not known yet; the one-number operands after the chunks, every column
            ////  in the reverse. The block before, kept, never compiled)
            (void)y_takes_it_here;
            (void)beta_takes_it_here;
#if 0
            if (y_takes_it_here || beta_takes_it_here) {
                  const auto exp_val_over_one_m_exp = w_exp_val_over_one_m_exp.hold(exp_val / one_m_exp, n);
                  if (y_takes_it_here) {
                        take_the_partials_of_the_chunk(y_o, s, n, beta_val * exp_val_over_one_m_exp);
                  }
                  if (beta_takes_it_here) {
                        take_the_partials_of_the_chunk(beta_o, s, n, y_val * exp_val_over_one_m_exp);
                  }
            }
#endif  //// (end of the forward's partials before cut CF1e)
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double beta_i = beta_o.value(i);
                  every_row_checks = every_row_checks && y_i >= 0 && std::isfinite(beta_i) && beta_i > 0;
                  const double exp_val = stan::math::exp(-beta_i * y_i);
                  const double one_m_exp = 1 - exp_val;
                  cdf *= one_m_exp;
                  const double exp_val_over_one_m_exp = exp_val / one_m_exp;
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, beta_i * exp_val_over_one_m_exp);
                  }
                  if constexpr (beta_has_vars) {
                        beta_o.take_the_partial(i, y_i * exp_val_over_one_m_exp);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Inverse scale parameter", stan::math::value_of(beta));
      }
      //// (pass 2, chunk by chunk: each row's partial times cdf; a scalar var's sum times cdf)
      //// (cut CF1e, as CF1w: no factor on any partial. A one-number operand with vars takes stock's line with cdf
      ////  inside, rep_deriv = exp_val / one_m_exp cdf, summed as stock's broadcast does, in a second pass of the chunks
      ////  on the forward's own pieces; every column of vars is of kind 3, its line in the reverse below. The factor put
      ////  on before, kept)
      // times_every_partial(o, cdf);
      const bool y_is_one_number = y_has_vars && !y_o.is_a_column;
      const bool beta_is_one_number = beta_has_vars && !beta_o.is_a_column;
      if (y_is_one_number || beta_is_one_number) {
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long n = std::min(R - s, rows_of_a_chunk);
                  fill_the_rows_of(y_o, y, s, n);
                  fill_the_rows_of(beta_o, beta, s, n);
                  const auto y_val = values_of_the_chunk(y_o, y, s, n);
                  const auto beta_val = values_of_the_chunk(beta_o, beta, s, n);
                  const auto exp_val = w_exp_val.hold(exp_of(-beta_val * y_val), n);
                  const auto one_m_exp = w_one_m_exp.hold(1.0 - exp_val, n);
                  const auto rep_deriv = w_exp_val_over_one_m_exp.hold(exp_val / one_m_exp * cdf, n);
                  if (y_is_one_number) y_o.partial_of_the_scalar += sum_of_the_chunk(beta_val * rep_deriv, n);
                  if (beta_is_one_number) beta_o.partial_of_the_scalar += sum_of_the_chunk(y_val * rep_deriv, n);
            }
      }
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long e = std::min(R, s + rows_of_a_chunk);
      //       for (int k = 0; k < 2; k++) {
      //             operand_run_by_chunks& o_k = o[k];
      //             if (!o_k.has_vars || !o_k.is_a_column) continue;
      //             for (long i = s; i < e; i++) o_k.partials[i] *= cdf;
      //       }
      // }
      // for (int k = 0; k < 2; k++) {
      //       if (o[k].has_vars && !o[k].is_a_column) o[k].partial_of_the_scalar *= cdf;
      // }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of exponential_cdf before the product (prim/prob/exponential_cdf.hpp :58-76), as the chunk
            ////  loop above takes them: exp_val = exp(-beta y), one_m_exp = 1 - exp_val: beta exp_val / one_m_exp for y, y
            ////  exp_val / one_m_exp for beta; the product cdf is each column's factor_of_the_partials (above), applied by
            ////  the reverse; the operands' values from their own records, nothing captured)
            //// (cut CF1e, KL1e: the lines keep cdf, one number, and run stock's to_ref sequence (:58-77), each one assignment
            ////  of its own: exp_val = exp(-beta y) (Eigen's packet exp) and one_m_exp = 1 - exp_val into the forward's own
            ////  pieces, rep_deriv = exp_val / one_m_exp cdf into one_m_exp's piece; y's beta rep_deriv first into exp_val's
            ////  piece (free by then), beta's y rep_deriv into its room, then y's copied into its room, so a held y in y's
            ////  room and a held beta in beta's room are both read before they are written. The row loop of std::exp
            ////  before, gone)
            const auto lines = [cdf, room_of_exp_val = w_exp_val.place, room_of_one_m_exp = w_one_m_exp.place](const operand_run_by_chunks* operands,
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
                  const bool the_rooms_are_there = room_of_exp_val != nullptr && room_of_one_m_exp != nullptr
                                                   && (!y_is_held_here || y_room != nullptr)
                                                   && (!beta_is_held_here || beta_room != nullptr);
                  if (m > 0 && the_rooms_are_there && (y_room != nullptr || beta_room != nullptr)) {
                        if (y_is_held_here) {
                              for (long i = 0; i < m; i++) y_room[i] = y_r.value(s + i);
                        }
                        if (beta_is_held_here) {
                              for (long i = 0; i < m; i++) beta_room[i] = beta_r.value(s + i);
                        }
                        const double* const values_of_y = y_is_held_here ? y_room : y_r.plain_values + (y_r.is_a_column ? s : 0);
                        const double* const values_of_beta = beta_is_held_here ? beta_room : beta_r.plain_values + (beta_r.is_a_column ? s : 0);
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& beta_val) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(-beta_val * y_val)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("exponential_cdf's lines with every operand a number", m);
                              } else {
                                    Eigen::Map<Eigen::Array<double, -1, 1>> exp_val(room_of_exp_val, m);
                                    exp_val = (-beta_val * y_val).exp();
                                    Eigen::Map<Eigen::Array<double, -1, 1>> rep_deriv(room_of_one_m_exp, m);
                                    rep_deriv = 1.0 - exp_val;
                                    rep_deriv = exp_val / rep_deriv * cdf;
                                    if (y_room != nullptr) exp_val = beta_val * rep_deriv;
                                    if (beta_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(beta_room, m) = y_val * rep_deriv;
                                    if (y_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = exp_val;
                              }
                        };
                        const auto with_beta = [&](const auto& y_val) {
                              if (beta_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_beta, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, beta_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_beta(Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_y, m));
                        } else {
                              with_beta(y_r.value(s));
                        }
                        return;
                  }
                  //// (a chunk the lines above cannot take, a held column with no room for its values, stops by name)
                  if (m > 0 && (y_room != nullptr || beta_room != nullptr)) {
                        ::nico::auto_chunking::never_run_unchunked("exponential_cdf's lines with a held column and no room for its values", m);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<2, partial_lines_of_every_column_at_once<decltype(lines)>>(cdf, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(cdf, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
