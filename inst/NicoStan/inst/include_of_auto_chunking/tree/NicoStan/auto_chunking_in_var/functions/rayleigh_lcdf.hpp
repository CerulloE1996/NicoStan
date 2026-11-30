#pragma once
//// rayleigh_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/rayleigh_lcdf.hpp, term for term and in its order (y_div_sigma_square =
//// y / sigma^2, exp_val = exp(-0.5 y y_div_sigma_square), the log cdf sum(log1m(exp_val)), its partials through
//// common_deriv = y_div_sigma_square exp_val / (1 - exp_val)), written into the store of the evaluation made once
//// instead of the containers Stan makes. The forward runs the value and each row's partials chunk by chunk; the one
//// node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_scale>
stan::return_type_t<T_y, T_scale> rayleigh_lcdf_by_chunks(const T_y& y,
                                                          const T_scale& sigma) {

      static constexpr const char* function = "rayleigh_lcdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Scale parameter", sigma);
      const long R = static_cast<long>(stan::math::max_size(y, sigma));
      //// (cut MW3: the calculator's bytes of a row; before, chunk_size_of(R), kept)
      // const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(R);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale>());
      //// (the partials of a column kept in the store of the evaluation (kind 0) while one operand's R of them fit in one
      ////  chunk's bytes; past it, worked out again by the reverse chunk by chunk from Stan's own partial lines below
      ////  (kind 3), as inv_gamma_lpdf.hpp:29-44; kind 3 only when its columns of vars outnumber its columns of numbers,
      ////  which operand_of copies into the store for the reverse; the bytes of a row read only for this rule)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && stan::is_constant_all<T_scale>::value);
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
      double cdf_log = 0.0;
      bool every_row_checks = true;
      //// (Stan's own Eigen body of rayleigh_lcdf on each chunk, term for term: inv_sigma = inv(sigma_val),
      ////  y_div_sigma_square = y_val inv_sigma inv_sigma, exp_val = exp(-0.5 y_val y_div_sigma_square), the sum of
      ////  log1m(exp_val) (its value log1p(-exp_val), not throwing before Stan's checks do), common_deriv =
      ////  y_div_sigma_square exp_val / (1 - exp_val), the partials -y_val inv_sigma common_deriv and common_deriv; its
      ////  to_ref intermediates held in the one workspace of the chunks, taken once and reused for every chunk)
      workspace_of_a_chunk w_inv_sigma, w_y_div_sigma_square, w_exp_val, w_common_deriv;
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
            const auto exp_val = w_exp_val.hold(exp_of(-0.5 * y_val * y_div_sigma_square), n);
            //// (cut SQ1: stock's sum(log1m(exp_val)) has no packets, one sequential redux through every chunk; before,
            ////  sum_of_the_chunk, kept)
            // cdf_log += sum_of_the_chunk(log1p_of(-exp_val), n);
            add_the_sum_of_the_chunk(cdf_log, log1p_of(-exp_val), n);
            if constexpr (y_has_vars || sigma_has_vars) {
                  if (y_takes_it_here || sigma_takes_it_here) {
                        //// (cut IL1c: stock's common_deriv (:62) is an auto, never held, with an int 1, so no packets: a one-number
                        ////  operand's sum of it is sequential. Before, a hold of the 1.0 form, kept)
                        // const auto common_deriv = w_common_deriv.hold(y_div_sigma_square * exp_val / (1.0 - exp_val), n);
                        const auto common_deriv = y_div_sigma_square * exp_val / (1 - exp_val);
                        if constexpr (sigma_has_vars) {
                              take_the_partials_of_the_chunk(sigma_o, s, n, -y_val * inv_sigma * common_deriv);
                        }
                        if constexpr (y_has_vars) {
                              take_the_partials_of_the_chunk(y_o, s, n, common_deriv);
                        }
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double sigma_i = sigma_o.value(i);
                  //// (Stan's checks: y nonnegative; sigma positive)
                  every_row_checks = every_row_checks && y_i >= 0 && sigma_i > 0;
                  const double inv_sigma = 1.0 / sigma_i;
                  const double y_div_sigma_square = y_i * inv_sigma * inv_sigma;
                  const double exp_val = std::exp(-0.5 * y_i * y_div_sigma_square);
                  //// (Stan's log1m(exp_val), its value log1p(-exp_val), not throwing before Stan's checks do)
                  cdf_log += std::log1p(-exp_val);
                  //// (Stan's partials)
                  const double common_deriv = y_div_sigma_square * exp_val / (1 - exp_val);
                  if constexpr (sigma_has_vars) {
                        sigma_o.take_the_partial(i, -y_i * inv_sigma * common_deriv);
                  }
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, common_deriv);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive(function, "Scale parameter", stan::math::value_of(sigma));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of rayleigh_lcdf, as the chunk body above takes them: common_deriv = y_div_sigma_square
            ////  exp_val / (1 - exp_val) for y, -y inv_sigma common_deriv for sigma; exp_val = exp(-0.5 y
            ////  y_div_sigma_square) by Eigen's own exp, run in place on the room of the chunk; the operands' values read
            ////  from their own records in the store, nothing captured)
            const auto partials_of_a_chunk = [](const operand_run_by_chunks* operands,
                                                const int k,
                                                const long s,
                                                const long n,
                                                double* partials) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& sigma_r = operands[1];
                  for (long i = s; i < s + n; i++) {
                        const double y_i = y_r.value(i);
                        const double inv_sigma = 1.0 / sigma_r.value(i);
                        const double y_div_sigma_square = y_i * inv_sigma * inv_sigma;
                        partials[i - s] = -0.5 * y_i * y_div_sigma_square;
                  }
                  Eigen::Map<Eigen::Array<double, -1, 1>> q(partials, n);
                  q = exp_of(q);
                  for (long i = s; i < s + n; i++) {
                        const double y_i = y_r.value(i);
                        const double inv_sigma = 1.0 / sigma_r.value(i);
                        const double y_div_sigma_square = y_i * inv_sigma * inv_sigma;
                        const double exp_val = partials[i - s];
                        const double common_deriv = y_div_sigma_square * exp_val / (1.0 - exp_val);
                        partials[i - s] = k == 0 ? common_deriv : -y_i * inv_sigma * common_deriv;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<2, decltype(partials_of_a_chunk)>(cdf_log,
                                                                                                            o,
                                                                                                            R,
                                                                                                            rows_of_a_chunk,
                                                                                                            partials_of_a_chunk));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(cdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
