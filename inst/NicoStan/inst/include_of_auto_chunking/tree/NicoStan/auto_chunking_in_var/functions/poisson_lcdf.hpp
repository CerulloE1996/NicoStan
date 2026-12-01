#pragma once
//// poisson_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/poisson_lcdf.hpp, term for term and in its order (log_Pi =
//// log(gamma_q(n + 1, lambda)), P = sum(log_Pi), the partials -exp(n log(lambda) - lambda - lgamma(n + 1) - log_Pi)),
//// written into the store of the evaluation made once instead of the containers Stan makes. Each chunk runs Stan's own
//// Eigen expressions on the chunk's view of lambda (values_of_the_chunk) and of the counts, gamma_q and lgamma Stan's
//// scalar functions on each element as apply_scalar_binary and apply_scalar_unary run them; log_Pi is held in the one
//// workspace of the chunks, taken once and reused for every chunk. The counts are read in place (a number or a
//// std::vector<int>); lambda is the one operand of the helper. A chunk with a row out of Stan's bounds, or once a count
//// below 0 is seen, is not computed (Stan's gamma_q would throw its own message there; Stan checks and returns before
//// its maths); Stan's own check throws Stan's message after the rows. A count below 0 gives Stan's constant -infinity.
//// The one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size)
//// is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX13 a: Task 20b streaming node of poisson_lcdf over a pure-numbers held lambda, the WB1 form
////  (weibull_lccdf.hpp): 5 scalar and pointer fields on Stan's arena, nothing of R. Lambda's partial, stock's
////  partials<0> = -exp(n_val * log(lambda_val) - lambda_val - lgamma(n_val + 1.0) - log_Pi), log_Pi = log(gamma_q(n_val
////  + 1.0, lambda_val)) (prim/prob/poisson_lcdf.hpp), worked out again in the reverse row by row)
class node_of_streamed_poisson_lcdf final : public stan::math::vari {

public:
      const long lambda_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;

      node_of_streamed_poisson_lcdf(const double value,
                                    const long lambda_place,
                                    const long R,
                                    const long rows_of_a_chunk,
                                    const int* const n_ptr,
                                    const int n_scalar)
          : stan::math::vari(value),
            lambda_place_(lambda_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            stream_pure_numbers_held_reverse(lambda_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double n_dbl = static_cast<double>(n_ptr_ != nullptr ? n_ptr_[b + k] : n_scalar_);
                                                         const double lambda_dbl = vals[k];
                                                         const double log_Pi = std::log(stan::math::gamma_q(n_dbl + 1.0, lambda_dbl));
                                                         adjs[k] = seed * (-std::exp(n_dbl * std::log(lambda_dbl) - lambda_dbl - stan::math::lgamma(n_dbl + 1.0) - log_Pi));
                                                   }
                                             });

      }

};

template <typename T_n, typename T_rate>
stan::return_type_t<T_rate> poisson_lcdf_by_chunks(const T_n& n,
                                                   const T_rate& lambda) {

      static constexpr const char* function = "poisson_lcdf";
      NICO_AGENT_2_ENTERED(function);
      stan::math::check_consistent_sizes(function, "Random variable", n, "Rate parameter", lambda);
      const long R = static_cast<long>(stan::math::max_size(n, lambda));
      //// (cut EX13 a: Task 20b streaming when lambda is a pure-numbers held DAG and n ints that persist (guard 1); any
      ////  other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_rate>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_integral<std::decay_t<T_n>>::value || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
            constexpr bool ex13_n_is_a_number = std::is_integral<std::decay_t<T_n>>::value;
            const bool n_persists = [&]() -> bool {
                  if constexpr (ex13_n_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R && !::nico::auto_chunking::is_on_the_stack(&n)
                               && !::nico::auto_chunking::is_on_the_stack(n.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && n_persists && can_stream_pure_numbers_held_operand(lambda, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const int* const n_ptr = [&]() -> const int* {
                        if constexpr (ex13_n_is_a_number) {
                              return nullptr;
                        } else {
                              return n.data();
                        }
                  }();
                  const int n_sc = [&]() -> int {
                        if constexpr (ex13_n_is_a_number) {
                              return static_cast<int>(n);
                        } else {
                              return 0;
                        }
                  }();
                  double P = 0.0;
                  bool an_n_below_0 = false;
                  bool has_bad_lambda = false;
                  double first_bad_lambda = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             //// (guard 3: Stan's check_nonnegative on the chunk; a chunk out of bounds is not computed)
                                                             if (!has_bad_lambda) {
                                                                   for (long k = 0; k < c; k++) {
                                                                         if (!(vals[k] >= 0.0)) {
                                                                               has_bad_lambda = true;
                                                                               first_bad_lambda = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             for (long k = 0; k < c; k++) {
                                                                   if ((n_ptr != nullptr ? n_ptr[b + k] : n_sc) < 0) an_n_below_0 = true;
                                                             }
                                                             if (has_bad_lambda || an_n_below_0) return;
                                                             //// (stock's log_Pi = log(gamma_q(n_val + 1.0, lambda_val)), P = sum(log_Pi), row after row)
                                                             for (long k = 0; k < c; k++) {
                                                                   const double n_dbl = static_cast<double>(n_ptr != nullptr ? n_ptr[b + k] : n_sc);
                                                                   P += std::log(stan::math::gamma_q(n_dbl + 1.0, vals[k]));
                                                             }
                                                       })) {
                        //// (guard 3: Stan's check: lambda nonnegative)
                        if (has_bad_lambda) stan::math::check_nonnegative(function, "Rate parameter", first_bad_lambda);
                        //// (stock: any n below 0 returns ops_partials.build(negative_infinity()), every partial 0)
                        if (an_n_below_0) return stan::math::var(stan::math::NEGATIVE_INFTY);
                        return stan::math::var(new node_of_streamed_poisson_lcdf(P, held_place, R, stream_chunk, n_ptr, n_sc));
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_rate>());
      //// (the counts, read in place; operand 0: lambda)
      // stan::scalar_seq_view<T_n> n_vec(n);
      operand_run_by_chunks o[1] = {operand_of(lambda, R)};
      operand_run_by_chunks& lambda_o = o[0];
      constexpr bool lambda_has_vars = !stan::is_constant_all<T_rate>::value;
      constexpr bool n_is_a_scalar = std::is_integral<std::decay_t<T_n>>::value;
      //// (Stan's gamma_q and lgamma of numbers or of a chunk's arrays, written in place below: Stan's scalar gamma_q
      ////  and lgamma on each element, as apply_scalar_binary and apply_scalar_unary run them)
      double P = 0.0;
      bool every_row_checks = true;
      bool a_count_below_0 = false;
      workspace_of_a_chunk w_log_Pi;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(lambda_o, lambda, s, c);
            //// (the counts of the chunk, as Stan's as_value_column_array_or_scalar(n) reads them, and as numbers, Stan's
            ////  n_val + 1.0 and n_val * log(lambda))
            const auto n_c = [&]() {
                  if constexpr (n_is_a_scalar) {
                        return static_cast<int>(n);
                  } else {
                        return Eigen::Map<const Eigen::Array<int, -1, 1>>(n.data() + s, c);
                  }
            }();
            const auto n_val = [&]() {
                  if constexpr (n_is_a_scalar) {
                        return static_cast<double>(n_c);
                  } else {
                        return n_c.template cast<double>();
                  }
            }();
            const auto lambda_val = values_of_the_chunk(lambda_o, lambda, s, c);
            //// (Stan's check: lambda nonnegative (not nan); then a count below 0 returns -infinity)
            every_row_checks = every_row_checks && every_one_of(lambda_val >= 0.0);
            a_count_below_0 = a_count_below_0 || any_one_of(n_c < 0);
            if (!every_row_checks || a_count_below_0) continue;
            //// (Stan's own values, the chunk's rows)
            const auto log_Pi = w_log_Pi.hold(log_of([&]() {
                  const auto n_val_plus_1 = n_val + 1.0;
                  constexpr bool a_is_a_number = std::is_arithmetic<std::decay_t<decltype(n_val_plus_1)>>::value;
                  constexpr bool b_is_a_number = std::is_arithmetic<std::decay_t<decltype(lambda_val)>>::value;
                  if constexpr (a_is_a_number && b_is_a_number) {
                        return stan::math::gamma_q(static_cast<double>(n_val_plus_1), static_cast<double>(lambda_val));
                  } else if constexpr (a_is_a_number) {
                        const double a_number = static_cast<double>(n_val_plus_1);
                        return lambda_val.unaryExpr([a_number](const double x) { return stan::math::gamma_q(a_number, x); });
                  } else if constexpr (b_is_a_number) {
                        const double b_number = static_cast<double>(lambda_val);
                        return n_val_plus_1.unaryExpr([b_number](const double x) { return stan::math::gamma_q(x, b_number); });
                  } else {
                        return n_val_plus_1.binaryExpr(lambda_val, [](const double x, const double z) { return stan::math::gamma_q(x, z); });
                  }
            }()), c);
            P += sum_of_the_chunk(log_Pi, c);
            //// (Stan's partials, the chunk's rows)
            if constexpr (lambda_has_vars) {
                  take_the_partials_of_the_chunk(
                      lambda_o, s, c,
                      -exp_of(n_val * log_of(lambda_val) - lambda_val - [&]() {
                            const auto n_val_plus_1 = n_val + 1.0;
                            if constexpr (std::is_arithmetic<std::decay_t<decltype(n_val_plus_1)>>::value) {
                                  return stan::math::lgamma(static_cast<double>(n_val_plus_1));
                            } else {
                                  return n_val_plus_1.unaryExpr([](const double x) { return stan::math::lgamma(x); });
                            }
                      }() - log_Pi));
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long c = std::min(R - s, rows_of_a_chunk);
      //       fill_the_rows_of(lambda_o, lambda, s, c);
      //       for (long i = s; i < s + c; i++) {
      //             const int n_i = n_vec[i];
      //             const double lambda_i = lambda_o.value(i);
      //             //// (Stan's check: lambda nonnegative)
      //             const bool row_checks = !std::isnan(lambda_i) && lambda_i >= 0;
      //             every_row_checks = every_row_checks && row_checks;
      //             if (!row_checks) continue;
      //             if (n_i < 0) {
      //                   a_count_below_0 = true;
      //                   continue;
      //             }
      //             const double n_dbl = static_cast<double>(n_i);
      //             const double log_Pi = std::log(stan::math::gamma_q(n_dbl + 1.0, lambda_i));
      //             P += log_Pi;
      //             if constexpr (lambda_has_vars) {
      //                   lambda_o.take_the_partial(i, -std::exp(n_dbl * std::log(lambda_i) - lambda_i
      //                                                          - stan::math::lgamma(n_dbl + 1.0) - log_Pi));
      //             }
      //       }
      // }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own check on the whole operand throws Stan's message)
            stan::math::check_nonnegative(function, "Rate parameter", stan::math::value_of(lambda));
      }
      if (a_count_below_0) {
            return stan::math::var(stan::math::negative_infinity());
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
