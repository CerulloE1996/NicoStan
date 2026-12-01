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

//// (cut EX3 c: Task 20b streaming node of rayleigh_lcdf over a pure-numbers held sigma, the WB1 form
////  (weibull_lccdf.hpp): 5 scalar and pointer fields on Stan's arena, nothing of R. Sigma's partial, stock's
////  partials<1> = -y_val * inv_sigma * common_deriv, common_deriv = y_div_sigma_square * exp_val / (1 - exp_val)
////  (prim/prob/rayleigh_lcdf.hpp), worked out again in the reverse chunk by chunk, inv_sigma and y_div_sigma_square in
////  the chain's scratch of the forward (tag 2811281657L, the same size, so the same block), exp_val in the helper's
////  adjs room)
class node_of_streamed_rayleigh_lcdf final : public stan::math::vari {

public:
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_rayleigh_lcdf(const double value,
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

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const long chunk_cap = std::min(R_, rows_of_a_chunk_);
            double* const ex3_buf
                = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281657L>>(3 * chunk_cap).data();
            stream_pure_numbers_held_reverse(sigma_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> sigma_val(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> inv_sigma(ex3_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> y_div_sigma_square(ex3_buf + chunk_cap, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> exp_then_adjs(adjs, m);
                                                   //// (stock's inv_sigma = inv(sigma_val), y_div_sigma_square = y_val * inv_sigma * inv_sigma,
                                                   ////  exp_val = exp(-0.5 * y_val * y_div_sigma_square))
                                                   inv_sigma = sigma_val.inverse();
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_val(y_ptr_ + b, m);
                                                         y_div_sigma_square = y_val * inv_sigma * inv_sigma;
                                                         exp_then_adjs = (-0.5 * y_val * y_div_sigma_square).exp();
                                                         exp_then_adjs = seed * (-y_val * inv_sigma * (y_div_sigma_square * exp_then_adjs / (1 - exp_then_adjs)));
                                                   } else {
                                                         y_div_sigma_square = y_scalar_ * inv_sigma * inv_sigma;
                                                         exp_then_adjs = (-0.5 * y_scalar_ * y_div_sigma_square).exp();
                                                         exp_then_adjs = seed * (-y_scalar_ * inv_sigma * (y_div_sigma_square * exp_then_adjs / (1 - exp_then_adjs)));
                                                   }
                                             });

      }

};

template <typename T_y, typename T_scale>
stan::return_type_t<T_y, T_scale> rayleigh_lcdf_by_chunks(const T_y& y,
                                                          const T_scale& sigma) {

      static constexpr const char* function = "rayleigh_lcdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Scale parameter", sigma);
      const long R = static_cast<long>(stan::math::max_size(y, sigma));
      //// (cut EX3 c: Task 20b streaming when sigma is a pure-numbers held DAG and y numbers that persist (guard 1); any
      ////  other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_scale>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex3_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex3_y_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(sigma, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const long chunk_cap = std::min(R, stream_chunk);
                  //// (three chunks of doubles: inv_sigma, y_div_sigma_square, exp_val, each held apart as stock's to_ref)
                  double* const ex3_buf
                      = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281657L>>(3 * chunk_cap).data();
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex3_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex3_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  double cdf_log = 0.0;
                  bool a_y_below_0 = false;
                  bool has_bad_sigma = false;
                  double first_bad_sigma = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> sigma_val(vals, c);
                                                             //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                             if (!has_bad_sigma && !(sigma_val > 0.0).all()) {
                                                                   for (long k = 0; k < c; k++) {
                                                                         if (!(vals[k] > 0.0)) {
                                                                               has_bad_sigma = true;
                                                                               first_bad_sigma = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> inv_sigma(ex3_buf, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> y_div_sigma_square(ex3_buf + chunk_cap, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> exp_val(ex3_buf + 2 * chunk_cap, c);
                                                             if (y_ptr != nullptr) {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_val(y_ptr + b, c);
                                                                   if (!(y_val >= 0.0).all()) a_y_below_0 = true;
                                                                   if (a_y_below_0 || has_bad_sigma) return;
                                                                   inv_sigma = sigma_val.inverse();
                                                                   y_div_sigma_square = y_val * inv_sigma * inv_sigma;
                                                                   exp_val = (-0.5 * y_val * y_div_sigma_square).exp();
                                                             } else {
                                                                   if (!(y_sc >= 0.0)) a_y_below_0 = true;
                                                                   if (a_y_below_0 || has_bad_sigma) return;
                                                                   inv_sigma = sigma_val.inverse();
                                                                   y_div_sigma_square = y_sc * inv_sigma * inv_sigma;
                                                                   exp_val = (-0.5 * y_sc * y_div_sigma_square).exp();
                                                             }
                                                             //// (stock's sum(log1m(exp_val)), stan::math::log1m on each element as stock's vectorised call)
                                                             add_the_sum_of_the_chunk(cdf_log, exp_val.unaryExpr([](const double x) { return stan::math::log1m(x); }), c);
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: y, then sigma)
                        if (a_y_below_0) stan::math::check_nonnegative(function, "Random variable", y);
                        if (has_bad_sigma) stan::math::check_positive(function, "Scale parameter", first_bad_sigma);
                        return stan::math::var(new node_of_streamed_rayleigh_lcdf(cdf_log, held_place, R, stream_chunk, y_ptr, y_sc));
                  }
            }
      }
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
