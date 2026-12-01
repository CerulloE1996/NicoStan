#pragma once
//// frechet_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/frechet_lcdf.hpp, term for term and in its order, written into the store of
//// the evaluation made once instead of the containers Stan makes. The forward runs the value and each row's partials
//// chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/frechet_lcdf_declared.hpp>
#include <stan/math/prim/fun/log.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX48: the streaming node of frechet_lcdf over two pure-numbers held columns, alpha and sigma, through TH2,
////  the EX43 form (beta_lcdf.hpp): 6 scalar and pointer fields on Stan's arena, nothing of R. Stock's
////  partials<1>[n] += pow_n * log(y / sigma) and partials<2>[n] -= pow_n * alpha / sigma
////  (prim/prob/frechet_lcdf.hpp), worked out again in the reverse row by row)
class node_of_streamed_frechet_lcdf final : public stan::math::vari {

public:
      const long alpha_place_;
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_frechet_lcdf(const double value,
                                    const long alpha_place,
                                    const long sigma_place,
                                    const long R,
                                    const long rows_of_a_chunk,
                                    const double* const y_ptr,
                                    const double y_scalar)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            sigma_place_(sigma_place),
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
            stream_pure_numbers_two_held_reverse(alpha_place_,
                                                 sigma_place_,
                                                 R_,
                                                 rows_of_a_chunk_,
                                                 [&](const long b, const long m, const double* const alpha_vals, double* const alpha_adjs,
                                                     const double* const sigma_vals, double* const sigma_adjs) {
                                                       for (long k = 0; k < m; k++) {
                                                             const double y_dbl = y_ptr_ != nullptr ? y_ptr_[b + k] : y_scalar_;
                                                             const double alpha_dbl = alpha_vals[k];
                                                             const double sigma_dbl = sigma_vals[k];
                                                             const double pow_n = std::pow(sigma_dbl / y_dbl, alpha_dbl);
                                                             alpha_adjs[k] = seed * (pow_n * std::log(y_dbl / sigma_dbl));
                                                             sigma_adjs[k] = seed * (-(pow_n * alpha_dbl / sigma_dbl));
                                                       }
                                                 });

      }

};

template <typename T_y, typename T_shape, typename T_scale>
stan::return_type_t<T_y, T_shape, T_scale> frechet_lcdf_by_chunks(const T_y& y,
                                                                  const T_shape& alpha,
                                                                  const T_scale& sigma) {

      static constexpr const char* function = "frechet_lcdf";
      //// (Stan reads row n of every operand; consistent sizes, so no row is read past an operand's end)
      stan::math::check_consistent_sizes(function, "Random variable", y, "Shape parameter", alpha, "Scale parameter",
                                         sigma);
      const long R = static_cast<long>(stan::math::max_size(y, sigma, alpha));
      //// (cut EX48: TH2 streaming when alpha and sigma are both pure-numbers held DAGs (two places) and y numbers that
      ////  persist (guard 1); any other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_shape>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_same<std::decay_t<T_scale>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex48_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex48_y_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long alpha_place = -1;
            long sigma_place = -1;
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(alpha, R, alpha_place)
                && can_stream_pure_numbers_held_operand(sigma, R, sigma_place) && alpha_place != sigma_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex48_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex48_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  double cdf_log = 0.0;
                  bool a_y_not_positive = false;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  bool has_bad_sigma = false;
                  double first_bad_sigma = 0.0;
                  if (stream_pure_numbers_two_held_forward(alpha_place,
                                                           sigma_place,
                                                           R,
                                                           stream_chunk,
                                                           [&](const long b, const long c, const double* const alpha_vals, const double* const sigma_vals) {
                                                                 //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       if (!(y_dbl > 0.0)) a_y_not_positive = true;
                                                                       if (!(alpha_vals[k] > 0.0 && std::isfinite(alpha_vals[k])) && !has_bad_alpha) {
                                                                             has_bad_alpha = true;
                                                                             first_bad_alpha = alpha_vals[k];
                                                                       }
                                                                       if (!(sigma_vals[k] > 0.0 && std::isfinite(sigma_vals[k])) && !has_bad_sigma) {
                                                                             has_bad_sigma = true;
                                                                             first_bad_sigma = sigma_vals[k];
                                                                       }
                                                                 }
                                                                 if (a_y_not_positive || has_bad_alpha || has_bad_sigma) return;
                                                                 //// (stock's loop, row after row in its order: cdf_log -= pow_n)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       cdf_log -= std::pow(sigma_vals[k] / y_dbl, alpha_vals[k]);
                                                                 }
                                                           })) {
                        //// (guard 3: Stan's checks in stock's order: y positive, alpha, then sigma positive finite)
                        if (a_y_not_positive) stan::math::check_positive(function, "Random variable", stan::math::value_of(y));
                        if (has_bad_alpha) stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                        if (has_bad_sigma) stan::math::check_positive_finite(function, "Scale parameter", first_bad_sigma);
                        return stan::math::var(new node_of_streamed_frechet_lcdf(cdf_log, alpha_place, sigma_place, R, stream_chunk, y_ptr, y_sc));
                  }
            }
      }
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
          = columns_of_vars > 2 && columns_of_vars > columns_of_numbers
                    && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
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
      //// (Stan's value, the sum of -pow_n, pow_n = (sigma / y)^alpha, and partials, d/dy = pow_n alpha / y, d/dalpha =
      ////  pow_n log(y / sigma), d/dsigma = -pow_n alpha / sigma)
      double cdf_log = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1-FW, normal_lccdf.hpp's element form: one column of vars that can take its partials in the forward
      ////  (the operand's own test): each row's partial goes into the block's gradient in the forward, the chunk's rows
      ////  assigned where first written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(alpha_has_vars) + static_cast<int>(sigma_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (alpha_has_vars ? alpha_o : sigma_o);
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      double* const gradient_of_the_column = column_added_in_the_forward != nullptr ? column_added_in_the_forward->block_gradient : nullptr;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            //// (cut FWP1-FW: the rows assigned where first written in the gradient, else zeroed by the same call and added)
            const bool the_rows_are_assigned = gradient_of_the_column != nullptr && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(stan::math::internal::nicostan_nuisance_block_of_this_chain(), gradient_of_the_column + s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_dbl = y_o.value(i);
                  const double sigma_dbl = sigma_o.value(i);
                  const double alpha_dbl = alpha_o.value(i);
                  //// (Stan's checks: y positive; alpha, sigma positive finite)
                  every_row_checks = every_row_checks && y_dbl > 0 && std::isfinite(alpha_dbl) && alpha_dbl > 0
                      && std::isfinite(sigma_dbl) && sigma_dbl > 0;
                  const double pow_n = std::pow(sigma_dbl / y_dbl, alpha_dbl);
                  cdf_log -= pow_n;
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
                  //// (cut FWP1-FW: the one column's own partial of the row into the block's gradient, Stan's lines above)
                  if (gradient_of_the_column != nullptr) {
                        double partial_of_the_row;
                        if (column_added_in_the_forward == &y_o) {
                              partial_of_the_row = pow_n * alpha_dbl / y_dbl;
                        } else if (column_added_in_the_forward == &alpha_o) {
                              partial_of_the_row = pow_n * stan::math::log(y_dbl / sigma_dbl);
                        } else {
                              partial_of_the_row = -(pow_n * alpha_dbl / sigma_dbl);
                        }
                        if (the_rows_are_assigned) gradient_of_the_column[i] = partial_of_the_row; else gradient_of_the_column[i] += partial_of_the_row;
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of frechet_lcdf, as the element loop above takes them (prim/prob/frechet_lcdf.hpp :59-70):
            ////  pow_n = (sigma / y)^alpha: pow_n alpha / y for y, pow_n log(y / sigma) for alpha, -pow_n alpha / sigma for
            ////  sigma; the operands' values from their own records, nothing captured)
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
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(cdf_log, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(cdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
