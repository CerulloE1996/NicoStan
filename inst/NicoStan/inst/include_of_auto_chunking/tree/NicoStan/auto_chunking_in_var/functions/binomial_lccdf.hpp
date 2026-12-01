#pragma once
//// binomial_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/binomial_lccdf.hpp (its stock body), in its order, written into the store
//// of the evaluation made once. The forward runs the value and each row's partials chunk by chunk; the one node's
//// reverse adds the adjoint times the partials chunk by chunk. Stan's return at the first row with n >= N (-infinity,
//// with the partials of the rows before it) is kept: the rows from it on take partial 0 and no maths. The integer
//// data n and N are read in place, never stored and never in the reverse. Nothing bigger than min(50, chunk_size) is
//// made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/binomial_lccdf_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX17: Task 20b streaming node of binomial_lccdf over a pure-numbers held theta, the WB1 form
////  (weibull_lccdf.hpp): 7 scalar and pointer fields on Stan's arena, nothing of R. Theta's partial, stock's
////  partials<0>[i] += pow(theta_dbl, n_dbl) * pow(1 - theta_dbl, N_dbl - n_dbl - 1) / denom, denom = beta(N_dbl - n_dbl,
////  n_dbl + 1) * Pi, Pi = 1.0 - inc_beta(N_dbl - n_dbl, n_dbl + 1, 1 - theta_dbl) (prim/prob/binomial_lccdf.hpp),
////  worked out again in the reverse row by row)
class node_of_streamed_binomial_lccdf final : public stan::math::vari {

public:
      const long theta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const int* const N_ptr_;
      const int N_scalar_;
      //// (stock returns build(NEGATIVE_INFTY) at the first row with n >= N, the partials of the rows before it kept: those
      ////  rows take their partial, the rest 0; R when no row has n >= N)
      const long stop_row_;

      node_of_streamed_binomial_lccdf(const double value,
                                      const long theta_place,
                                      const long R,
                                      const long rows_of_a_chunk,
                                      const int* const n_ptr,
                                      const int n_scalar,
                                      const int* const N_ptr,
                                      const int N_scalar,
                                      const long stop_row)
          : stan::math::vari(value),
            theta_place_(theta_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar),
            N_ptr_(N_ptr),
            N_scalar_(N_scalar),
            stop_row_(stop_row) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            stream_pure_numbers_held_reverse(theta_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         if (b + k >= stop_row_) {
                                                               adjs[k] = 0.0;
                                                               continue;
                                                         }
                                                         const double n_dbl = static_cast<double>(n_ptr_ != nullptr ? n_ptr_[b + k] : n_scalar_);
                                                         const double N_dbl = static_cast<double>(N_ptr_ != nullptr ? N_ptr_[b + k] : N_scalar_);
                                                         const double theta_dbl = vals[k];
                                                         const double Pi = 1.0 - stan::math::inc_beta(N_dbl - n_dbl, n_dbl + 1, 1 - theta_dbl);
                                                         const double denom = stan::math::beta(N_dbl - n_dbl, n_dbl + 1) * Pi;
                                                         adjs[k] = seed * (std::pow(theta_dbl, n_dbl) * std::pow(1 - theta_dbl, N_dbl - n_dbl - 1) / denom);
                                                   }
                                             });

      }

};

template <typename T_n, typename T_N, typename T_prob>
stan::return_type_t<T_prob> binomial_lccdf_by_chunks(const T_n& n,
                                                     const T_N& N,
                                                     const T_prob& theta) {

      using stan::math::beta;
      using stan::math::inc_beta;
      using std::log;
      using std::pow;
      static constexpr const char* function = "binomial_lccdf";
      stan::math::check_consistent_sizes(function, "Successes variable", n, "Population size parameter", N,
                                         "Probability parameter", theta);
      const long R = static_cast<long>(stan::math::max_size(n, N, theta));
      //// (cut EX17: Task 20b streaming when theta is a pure-numbers held DAG and n, N ints that persist (guard 1); any
      ////  other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_prob>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_integral<std::decay_t<T_n>>::value || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)
                    && (std::is_integral<std::decay_t<T_N>>::value || std::is_same<std::decay_t<T_N>, std::vector<int>>::value)) {
            constexpr bool ex17_n_is_a_number = std::is_integral<std::decay_t<T_n>>::value;
            constexpr bool ex17_N_is_a_number = std::is_integral<std::decay_t<T_N>>::value;
            const bool ints_persist = [&]() -> bool {
                  bool ok = true;
                  if constexpr (!ex17_n_is_a_number) {
                        ok = ok && static_cast<long>(n.size()) == R && !::nico::auto_chunking::is_on_the_stack(&n)
                             && !::nico::auto_chunking::is_on_the_stack(n.data());
                  }
                  if constexpr (!ex17_N_is_a_number) {
                        ok = ok && static_cast<long>(N.size()) == R && !::nico::auto_chunking::is_on_the_stack(&N)
                             && !::nico::auto_chunking::is_on_the_stack(N.data());
                  }
                  return ok;
            }();
            long held_place = -1;
            if (R > 0 && ints_persist && can_stream_pure_numbers_held_operand(theta, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const int* const n_ptr = [&]() -> const int* {
                        if constexpr (ex17_n_is_a_number) {
                              return nullptr;
                        } else {
                              return n.data();
                        }
                  }();
                  const int n_sc = [&]() -> int {
                        if constexpr (ex17_n_is_a_number) {
                              return static_cast<int>(n);
                        } else {
                              return 0;
                        }
                  }();
                  const int* const N_ptr = [&]() -> const int* {
                        if constexpr (ex17_N_is_a_number) {
                              return nullptr;
                        } else {
                              return N.data();
                        }
                  }();
                  const int N_sc = [&]() -> int {
                        if constexpr (ex17_N_is_a_number) {
                              return static_cast<int>(N);
                        } else {
                              return 0;
                        }
                  }();
                  double P = 0.0;
                  bool an_n_below_0 = false;
                  bool an_n_at_or_above_N = false;
                  long first_ge_N = R;
                  bool has_bad_N = false;
                  int first_bad_N = 0;
                  bool has_bad_theta = false;
                  double first_bad_theta = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                             for (long k = 0; k < c; k++) {
                                                                   const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                                                                   const int N_k = N_ptr != nullptr ? N_ptr[b + k] : N_sc;
                                                                   if (N_k < 0 && !has_bad_N) {
                                                                         has_bad_N = true;
                                                                         first_bad_N = N_k;
                                                                   }
                                                                   if (!(vals[k] >= 0.0 && vals[k] <= 1.0) && !has_bad_theta) {
                                                                         has_bad_theta = true;
                                                                         first_bad_theta = vals[k];
                                                                   }
                                                                   if (n_k < 0) an_n_below_0 = true;
                                                                   if (n_k >= N_k && !an_n_at_or_above_N) {
                                                                         an_n_at_or_above_N = true;
                                                                         first_ge_N = b + k;
                                                                   }
                                                             }
                                                             if (has_bad_N || has_bad_theta || an_n_below_0 || an_n_at_or_above_N) return;
                                                             //// (stock's loop, row after row in its order: P += log(Pi))
                                                             for (long k = 0; k < c; k++) {
                                                                   const double n_dbl = static_cast<double>(n_ptr != nullptr ? n_ptr[b + k] : n_sc);
                                                                   const double N_dbl = static_cast<double>(N_ptr != nullptr ? N_ptr[b + k] : N_sc);
                                                                   P += std::log(1.0 - stan::math::inc_beta(N_dbl - n_dbl, n_dbl + 1, 1 - vals[k]));
                                                             }
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: N nonnegative, then theta in [0, 1])
                        if (has_bad_N) stan::math::check_nonnegative(function, "Population size parameter", first_bad_N);
                        if (has_bad_theta) stan::math::check_bounded(function, "Probability parameter", first_bad_theta, 0.0, 1.0);
                        //// (stock: any n below 0 returns ops_partials.build(0.0), every partial 0; else the first row with n >= N
                        ////  returns ops_partials.build(NEGATIVE_INFTY) with the partials of the rows before it kept)
                        if (an_n_below_0) return stan::math::var(0.0);
                        if (an_n_at_or_above_N) {
                              return stan::math::var(new node_of_streamed_binomial_lccdf(stan::math::NEGATIVE_INFTY, held_place, R, stream_chunk, n_ptr, n_sc, N_ptr, N_sc,
                                                                                        first_ge_N));
                        }
                        return stan::math::var(new node_of_streamed_binomial_lccdf(P, held_place, R, stream_chunk, n_ptr, n_sc, N_ptr, N_sc, R));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_N>()
          + bytes_of_a_row_of<T_prob>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operand 0: theta; n and N are integer data, read in place)
      operand_run_by_chunks o[1] = {operand_of(theta, R)};
      operand_run_by_chunks& theta_o = o[0];
      constexpr bool theta_has_vars = !stan::is_constant_all<T_prob>::value;
      auto n_at = [&](const long i) -> int {
            if constexpr (std::is_integral<std::decay_t<T_n>>::value) {
                  return n;
            } else {
                  return n.data()[i];
            }
      };
      auto N_at = [&](const long i) -> int {
            if constexpr (std::is_integral<std::decay_t<T_N>>::value) {
                  return N;
            } else {
                  return N.data()[i];
            }
      };
      double P = 0.0;
      bool every_row_checks = true;
      bool an_n_is_negative = false;
      bool stopped_at_n_at_least_N = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(theta_o, theta, s, m);
            for (long i = s; i < s + m; i++) {
                  const int n_i = n_at(i);
                  const int N_i = N_at(i);
                  const double theta_dbl = theta_o.value(i);
                  //// (Stan's checks: N nonnegative; theta in [0, 1]. Stan's first loop: a negative n returns 0)
                  every_row_checks = every_row_checks && N_i >= 0 && theta_dbl >= 0.0 && theta_dbl <= 1.0;
                  an_n_is_negative = an_n_is_negative || n_i < 0;
                  double partial_i = 0.0;
                  if (every_row_checks && !an_n_is_negative && !stopped_at_n_at_least_N) {
                        const double n_dbl = n_i;
                        const double N_dbl = N_i;
                        if (n_dbl >= N_dbl) {
                              //// (Stan's return of -infinity here, with the partials of the rows before)
                              stopped_at_n_at_least_N = true;
                        } else {
                              const double Pi = 1.0 - inc_beta(N_dbl - n_dbl, n_dbl + 1, 1 - theta_dbl);
                              P += log(Pi);
                              if constexpr (theta_has_vars) {
                                    const double denom = beta(N_dbl - n_dbl, n_dbl + 1) * Pi;
                                    partial_i = pow(theta_dbl, n_dbl) * pow(1 - theta_dbl, N_dbl - n_dbl - 1) / denom;
                              }
                        }
                  }
                  if constexpr (theta_has_vars) theta_o.take_the_partial(i, partial_i);
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Population size parameter", N);
            stan::math::check_bounded(function, "Probability parameter", stan::math::value_of(theta), 0.0, 1.0);
      }
      if (an_n_is_negative) {
            //// (Stan's explicit return for a negative n: 0, its gradient 0)
            return stan::math::var(0.0);
      }
      const double value = stopped_at_n_at_least_N ? stan::math::NEGATIVE_INFTY : P;
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(value, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
