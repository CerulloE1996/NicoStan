#pragma once
//// frechet_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/frechet_cdf.hpp, term for term and in its order, written into the store of
//// the evaluation made once instead of the containers Stan makes. A cdf is a product over the rows, so the forward
//// runs two passes of the chunks, as dirichlet_lpdf and as Stan's own two loops: pass 1 Stan's checks, the product cdf
//// and each row's partial before the product; pass 2 each row's partial times cdf. The one node's reverse adds the
//// adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/frechet_cdf_declared.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/log.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_shape, typename T_scale>
stan::return_type_t<T_y, T_shape, T_scale> frechet_cdf_by_chunks(const T_y& y,
                                                                 const T_shape& alpha,
                                                                 const T_scale& sigma) {

      static constexpr const char* function = "frechet_cdf";
      //// (Stan reads row n of every operand; consistent sizes, so no row is read past an operand's end)
      stan::math::check_consistent_sizes(function, "Random variable", y, "Shape parameter", alpha, "Scale parameter",
                                         sigma);
      const long R = static_cast<long>(stan::math::max_size(y, sigma, alpha));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_shape>()
          + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_shape>()
                                         + number_column_copied_under_kind_3<T_scale>();
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2: y, alpha, sigma)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(alpha, R, kind_of_the_partials), operand_of(sigma, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      operand_run_by_chunks& sigma_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_shape>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool alpha_takes_it_here = alpha_has_vars && !(alpha_o.is_a_column && alpha_o.kind_of_the_partial == 3);
      const bool sigma_takes_it_here = sigma_has_vars && !(sigma_o.is_a_column && sigma_o.kind_of_the_partial == 3);
      //// (pass 1, chunk by chunk: Stan's checks, y positive, alpha and sigma positive finite; cdf = prod(exp(-pow_n)),
      ////  pow_n = (sigma / y)^alpha; each row's partial before the product: d/dy = pow_n alpha / y, d/dalpha = pow_n
      ////  log(y / sigma), d/dsigma = -pow_n alpha / sigma)
      double cdf = 1.0;
      bool every_row_checks = true;
      //// (stock's body is a loop of one element at a time (scalar_seq_view, std::pow on each row): the element loop is
      ////  kept, as stock runs it; every term reads the row's y, so no term of scalar operands alone is taken out)
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_dbl = y_o.value(i);
                  const double sigma_dbl = sigma_o.value(i);
                  const double alpha_dbl = alpha_o.value(i);
                  every_row_checks = every_row_checks && y_dbl > 0 && std::isfinite(alpha_dbl) && alpha_dbl > 0
                      && std::isfinite(sigma_dbl) && sigma_dbl > 0;
                  const double pow_n = std::pow(sigma_dbl / y_dbl, alpha_dbl);
                  const double cdf_n = stan::math::exp(-pow_n);
                  cdf *= cdf_n;
                  //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in
                  ////  the reverse, from the lines below)
                  if (y_takes_it_here) {
                        y_o.take_the_partial(i, pow_n * alpha_dbl / y_dbl);
                  }
                  if (alpha_takes_it_here) {
                        alpha_o.take_the_partial(i, pow_n * stan::math::log(y_dbl / sigma_dbl));
                  }
                  if (sigma_takes_it_here) {
                        sigma_o.take_the_partial(i, -(pow_n * alpha_dbl / sigma_dbl));
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      //// (pass 2, chunk by chunk: each row's partial times cdf; a scalar var's sum times cdf, as Stan's *= cdf)
      //// (now the factor of the partials, applied in the reverse: no second pass over the store)
      times_every_partial(o, cdf);
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long e = std::min(R, s + rows_of_a_chunk);
      //       for (int k = 0; k < 3; k++) {
      //             operand_run_by_chunks& o_k = o[k];
      //             if (!o_k.has_vars || !o_k.is_a_column) continue;
      //             for (long i = s; i < e; i++) o_k.partials[i] *= cdf;
      //       }
      // }
      // for (int k = 0; k < 3; k++) {
      //       if (o[k].has_vars && !o[k].is_a_column) o[k].partial_of_the_scalar *= cdf;
      // }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of frechet_cdf before the product (prim/prob/frechet_cdf.hpp :61-73), as the element loop
            ////  above takes them: pow_n = (sigma / y)^alpha: pow_n alpha / y for y, pow_n log(y / sigma) for alpha,
            ////  -pow_n alpha / sigma for sigma; the product cdf is each column's factor_of_the_partials (above), applied
            ////  by the reverse; the operands' values from their own records, nothing captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& alpha_r = operands[1];
                  const operand_run_by_chunks& sigma_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const alpha_room = rooms[1];
                  double* const sigma_room = rooms[2];
                  for (long i = s; i < s + m; i++) {
                        const double y_dbl = y_r.value(i);
                        const double sigma_dbl = sigma_r.value(i);
                        const double alpha_dbl = alpha_r.value(i);
                        const double pow_n = std::pow(sigma_dbl / y_dbl, alpha_dbl);
                        if (y_room != nullptr) y_room[i - s] = pow_n * alpha_dbl / y_dbl;
                        if (alpha_room != nullptr) alpha_room[i - s] = pow_n * stan::math::log(y_dbl / sigma_dbl);
                        if (sigma_room != nullptr) sigma_room[i - s] = -(pow_n * alpha_dbl / sigma_dbl);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(cdf, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(cdf, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
