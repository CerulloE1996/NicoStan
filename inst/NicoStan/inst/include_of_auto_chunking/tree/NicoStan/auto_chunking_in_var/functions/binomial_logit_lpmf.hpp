#pragma once
//// binomial_logit_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/binomial_logit_lpmf.hpp, term for term and in its order, written
//// into the store of the evaluation made once instead of the containers Stan makes (its log_inv_logit_alpha and
//// log1m_inv_logit_alpha arrays become one row's numbers; of a scalar alpha, Stan's one number, made once here as
//// there). Stan's two summands are kept apart and added in Stan's order. The forward runs the value and each row's
//// partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. The integer data
//// n and N are read in place, never stored and never in the reverse. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD2: streaming vari node for binomial_logit_lpmf over a pure-numbers held alpha DAG, Task 20b:
////  7 scalar/pointer fields on Stan's arena, O(chunk_size) chain scratch 2811281630L, zero O(R) stores)
class node_of_streamed_binomial_logit_lpmf final : public stan::math::vari {

public:
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const int* const N_ptr_;
      const int N_scalar_;

      node_of_streamed_binomial_logit_lpmf(const double value,
                                           const long alpha_place,
                                           const long R,
                                           const long rows_of_a_chunk,
                                           const int* const n_ptr,
                                           const int n_scalar,
                                           const int* const N_ptr,
                                           const int N_scalar)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar),
            N_ptr_(N_ptr),
            N_scalar_(N_scalar) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            if (adj_ == 0.0) return;
            const double seed = adj_;
            const long chunk_cap = std::min(R_, rows_of_a_chunk_);
            double* const e_buf = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281630L>>(chunk_cap).data();
            stream_pure_numbers_held_reverse(alpha_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> alpha_val(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> e_arr(e_buf, m);
                                                   e_arr = (-alpha_val.abs()).exp();
                                                   const auto p_val = (alpha_val >= 0.0).select(1.0 / (1.0 + e_arr), e_arr / (1.0 + e_arr));
                                                   if (n_ptr_ != nullptr && N_ptr_ != nullptr) {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                             = seed * (Eigen::Map<const Eigen::Array<int, -1, 1>>(n_ptr_ + b, m).template cast<double>()
                                                                       - Eigen::Map<const Eigen::Array<int, -1, 1>>(N_ptr_ + b, m).template cast<double>() * p_val);
                                                   } else if (n_ptr_ != nullptr) {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                             = seed * (Eigen::Map<const Eigen::Array<int, -1, 1>>(n_ptr_ + b, m).template cast<double>()
                                                                       - static_cast<double>(N_scalar_) * p_val);
                                                   } else if (N_ptr_ != nullptr) {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                             = seed * (static_cast<double>(n_scalar_)
                                                                       - Eigen::Map<const Eigen::Array<int, -1, 1>>(N_ptr_ + b, m).template cast<double>() * p_val);
                                                   } else {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                             = seed * (static_cast<double>(n_scalar_) - static_cast<double>(N_scalar_) * p_val);
                                                   }
                                             });

      }

};

template <bool propto, typename T_n, typename T_N, typename T_prob>
stan::return_type_t<T_prob> binomial_logit_lpmf_by_chunks(const T_n& n,
                                                          const T_N& N,
                                                          const T_prob& alpha) {

      using stan::math::binomial_coefficient_log;
      using stan::math::exp;
      using stan::math::include_summand;
      using stan::math::log1m_inv_logit;
      using stan::math::log_inv_logit;
      static constexpr const char* function = "binomial_logit_lpmf";
      stan::math::check_consistent_sizes(function, "Successes variable", n, "Population size parameter", N,
                                         "Probability parameter", alpha);
      const long R = static_cast<long>(stan::math::max_size(n, N, alpha));
      //// (cut SD2: Task 20b O(chunk_size) streaming path when alpha is a pure-numbers held DAG and n, N persist)
      if constexpr (!stan::is_constant_all<T_prob>::value && !stan::is_stan_scalar<std::decay_t<T_prob>>::value
                    && (std::is_integral<std::decay_t<T_n>>::value || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)
                    && (std::is_integral<std::decay_t<T_N>>::value || std::is_same<std::decay_t<T_N>, std::vector<int>>::value)) {
            constexpr bool sd2_n_is_int = std::is_integral<std::decay_t<T_n>>::value;
            constexpr bool sd2_N_is_int = std::is_integral<std::decay_t<T_N>>::value;
            const bool n_persists = [&]() -> bool {
                  if constexpr (sd2_n_is_int) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R && !::nico::auto_chunking::is_on_the_stack(&n);
                  }
            }();
            const bool N_persists = [&]() -> bool {
                  if constexpr (sd2_N_is_int) {
                        return true;
                  } else {
                        return static_cast<long>(N.size()) == R && !::nico::auto_chunking::is_on_the_stack(&N);
                  }
            }();
            long held_place = -1;
            if (R > 0 && n_persists && N_persists && can_stream_pure_numbers_held_operand(alpha, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const long chunk_cap = std::min(R, stream_chunk);
                  double* const e_buf = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281630L>>(chunk_cap).data();
                  const int* const n_ptr = [&]() -> const int* {
                        if constexpr (sd2_n_is_int) {
                              return nullptr;
                        } else {
                              return n.data();
                        }
                  }();
                  const int n_sc = [&]() -> int {
                        if constexpr (sd2_n_is_int) {
                              return static_cast<int>(n);
                        } else {
                              return 0;
                        }
                  }();
                  const int* const N_ptr = [&]() -> const int* {
                        if constexpr (sd2_N_is_int) {
                              return nullptr;
                        } else {
                              return N.data();
                        }
                  }();
                  const int N_sc = [&]() -> int {
                        if constexpr (sd2_N_is_int) {
                              return static_cast<int>(N);
                        } else {
                              return 0;
                        }
                  }();
                  constexpr bool sd2_coeff_summand = include_summand<propto, T_n, T_N>::value;
                  double sum_of_the_alpha_terms = 0.0;
                  double sum_of_the_coefficients = 0.0;
                  bool every_row_checks = true;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> alpha_val(vals, m);
                                                             const auto n_val = [&]() {
                                                                   if constexpr (sd2_n_is_int) {
                                                                         return static_cast<double>(n_sc);
                                                                   } else {
                                                                         return Eigen::Map<const Eigen::Array<int, -1, 1>>(n_ptr + b, m).template cast<double>();
                                                                   }
                                                             }();
                                                             const auto N_val = [&]() {
                                                                   if constexpr (sd2_N_is_int) {
                                                                         return static_cast<double>(N_sc);
                                                                   } else {
                                                                         return Eigen::Map<const Eigen::Array<int, -1, 1>>(N_ptr + b, m).template cast<double>();
                                                                   }
                                                             }();
                                                             const bool alpha_ok = alpha_val.isFinite().all();
                                                             if ((alpha_ok == false) && (has_bad_alpha == false)) {
                                                                   for (long k = 0L; k < m; k = k + 1L) {
                                                                         if (std::isfinite(vals[k]) == false) {
                                                                               has_bad_alpha = true;
                                                                               first_bad_alpha = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             const bool this_chunk_checks = every_one_of(n_val >= 0.0)
                                                                                            && every_one_of(N_val - n_val >= 0.0)
                                                                                            && every_one_of(N_val >= 0.0)
                                                                                            && alpha_ok;
                                                             every_row_checks = every_row_checks && this_chunk_checks;
                                                             if (this_chunk_checks == false) return;
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> e_arr(e_buf, m);
                                                             e_arr = (-alpha_val.abs()).exp();
                                                             double chunk_alpha = 0.0;
                                                             for (long k = 0L; k < m; k = k + 1L) {
                                                                   const double a_k = vals[k];
                                                                   const double n_k = static_cast<double>(sd2_n_is_int ? n_sc : n_ptr[b + k]);
                                                                   const double N_k = static_cast<double>(sd2_N_is_int ? N_sc : N_ptr[b + k]);
                                                                   chunk_alpha += (a_k >= 0.0 ? (-(N_k - n_k) * a_k) : (n_k * a_k)) - N_k * std::log1p(e_buf[k]);
                                                             }
                                                             sum_of_the_alpha_terms += chunk_alpha;
                                                             if constexpr (sd2_coeff_summand && ((sd2_n_is_int && sd2_N_is_int) == false)) {
                                                                   for (long k = 0L; k < m; k = k + 1L) {
                                                                         const int n_i = sd2_n_is_int ? n_sc : n_ptr[b + k];
                                                                         const int N_i = sd2_N_is_int ? N_sc : N_ptr[b + k];
                                                                         sum_of_the_coefficients += binomial_coefficient_log(N_i, n_i);
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              stan::math::check_bounded(function, "Successes variable", n, 0, N);
                              stan::math::check_nonnegative(function, "Population size parameter", N);
                              if (has_bad_alpha) {
                                    stan::math::check_finite(function, "Probability parameter", first_bad_alpha);
                              }
                        }
                        if constexpr (!include_summand<propto, T_prob>::value) {
                              return 0.0;
                        }
                        double logp = sum_of_the_alpha_terms;
                        if constexpr (sd2_coeff_summand) {
                              if constexpr (sd2_n_is_int && sd2_N_is_int) {
                                    sum_of_the_coefficients = binomial_coefficient_log(N_sc, n_sc);
                              }
                              logp += sum_of_the_coefficients * static_cast<size_t>(R) / static_cast<size_t>(stan::math::max_size(n, N));
                        }
                        return stan::math::var(new node_of_streamed_binomial_logit_lpmf(logp, held_place, R, stream_chunk, n_ptr, n_sc, N_ptr, N_sc));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_N>()
          + bytes_of_a_row_of<T_prob>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (kind 0 for the one parameter column alpha: forward already computes log_inv_logit_alpha in L1 per chunk,
      ////  so computing n_val - N_val * exp_of(log_inv_logit_alpha) once into alpha_o.partials (8*R bytes in the store
      ////  of the evaluation made once) avoids recomputing log_inv_logit and exp in reverse and halves reverse reads
      ////  from 16*R (n, N, alpha) to 8*R (partials))
      const int kind_of_the_partials = 0;
      //// (operand 0: alpha; n and N are integer data, read in place)
      operand_run_by_chunks o[1] = {operand_of(alpha, R, kind_of_the_partials)};
      operand_run_by_chunks& alpha_o = o[0];
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_prob>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk)
      const bool alpha_takes_it_here = alpha_has_vars && !(alpha_o.is_a_column && alpha_o.kind_of_the_partial == 3);
      constexpr bool n_N_are_numbers = std::is_integral<std::decay_t<T_n>>::value
          && std::is_integral<std::decay_t<T_N>>::value;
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
      if constexpr (!include_summand<propto, T_prob>::value) {
            return 0.0;
      }
      constexpr bool coefficient_summand = include_summand<propto, T_n, T_N>::value;
      //// (Stan's arrays of a scalar alpha, or of scalar n and N: one number each, made once when it passes Stan's checks)
      const bool alpha_is_a_number = !alpha_o.is_a_column;
      const double alpha0 = alpha_o.number;
      const bool alpha0_checks = std::isfinite(alpha0);
      const double log_inv_logit_alpha_once = (alpha_is_a_number && alpha0_checks) ? log_inv_logit(alpha0) : 0.0;
      const double log1m_inv_logit_alpha_once = (alpha_is_a_number && alpha0_checks) ? log1m_inv_logit(alpha0) : 0.0;
      double coefficient_once = 0.0;
      if constexpr (coefficient_summand && n_N_are_numbers) {
            if (N_at(0) >= 0 && n_at(0) >= 0 && n_at(0) <= N_at(0)) coefficient_once = binomial_coefficient_log(N_at(0), n_at(0));
      }
      double sum_of_the_alpha_terms = 0.0;
      double sum_of_the_coefficients = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1-FW, normal_lpdf.hpp's form: alpha the one column of vars, when it can take its partials in the
      ////  forward (the operand's own test): they go into the block's gradient in the forward, chunk by chunk, assigned
      ////  where first written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      if constexpr (alpha_has_vars) {
            if (alpha_o.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &alpha_o;
                  alpha_o.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      //// (Stan's own Eigen body of binomial_logit_lpmf on each chunk, term for term: log_inv_logit(alpha_val) and
      ////  log1m_inv_logit(alpha_val) held in the one workspace of the chunks (Stan's to_ref; a scalar alpha's one
      ////  number made once, above), sum(n_val * log_inv_logit_alpha + (N_val - n_val) * log1m_inv_logit_alpha), and
      ////  the partials n_val - N_val * exp(log_inv_logit_alpha); n and N mapped where they are, as doubles. Stan's
      ////  binomial_coefficient_log(N_val, n_val) is Stan's scalar function on each element (apply_scalar_binary), so
      ////  it stays one element at a time, on the rows that pass Stan's checks)
      constexpr bool alpha_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_prob>>::value;
      constexpr bool n_is_an_int = std::is_integral<std::decay_t<T_n>>::value;
      constexpr bool N_is_an_int = std::is_integral<std::decay_t<T_N>>::value;
      const double inv_logit_alpha_once = std::exp(log_inv_logit_alpha_once);
      workspace_of_a_chunk w_log_inv_logit_alpha, w_log1m_inv_logit_alpha;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(alpha_o, alpha, s, m);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, m);
            const auto n_val = [&]() {
                  if constexpr (n_is_an_int) {
                        return static_cast<double>(n_at(0));
                  } else {
                        return Eigen::Map<const Eigen::Array<int, -1, 1>>(n.data() + s, m).template cast<double>();
                  }
            }();
            const auto N_val = [&]() {
                  if constexpr (N_is_an_int) {
                        return static_cast<double>(N_at(0));
                  } else {
                        return Eigen::Map<const Eigen::Array<int, -1, 1>>(N.data() + s, m).template cast<double>();
                  }
            }();
            //// (Stan's checks: n in [0, N]; N nonnegative; alpha finite)
            bool this_chunk_checks = every_one_of(n_val >= 0.0) && every_one_of(N_val - n_val >= 0.0)
                                     && every_one_of(N_val >= 0.0);
            if constexpr (alpha_is_a_scalar) {
                  this_chunk_checks = this_chunk_checks && alpha0_checks;
            } else {
                  this_chunk_checks = this_chunk_checks && alpha_val.isFinite().all();
            }
            every_row_checks = every_row_checks && this_chunk_checks;
            const auto log_inv_logit_alpha = [&]() {
                  if constexpr (alpha_is_a_scalar) {
                        return log_inv_logit_alpha_once;
                  } else {
                        return w_log_inv_logit_alpha.hold(
                            alpha_val.unaryExpr([](const double x) { return stan::math::log_inv_logit(x); }), m);
                  }
            }();
            const auto log1m_inv_logit_alpha = [&]() {
                  if constexpr (alpha_is_a_scalar) {
                        return log1m_inv_logit_alpha_once;
                  } else {
                        return w_log1m_inv_logit_alpha.hold(
                            alpha_val.unaryExpr([](const double x) { return stan::math::log1m_inv_logit(x); }), m);
                  }
            }();
            //// (cut SQ1d: stock's sum (:71-72) via add_the_sum_of_the_chunk, packetized where Eigen allows, exact
            ////  element order otherwise; manual loop kept commented)
            // const auto the_alpha_terms = n_val * log_inv_logit_alpha + (N_val - n_val) * log1m_inv_logit_alpha;
            // if constexpr (std::is_arithmetic<std::decay_t<decltype(the_alpha_terms)>>::value) {
            //       sum_of_the_alpha_terms += the_alpha_terms * static_cast<double>(m);
            // } else {
            //       for (long i = 0; i < m; i++) sum_of_the_alpha_terms += the_alpha_terms.coeff(i);
            // }
            add_the_sum_of_the_chunk(sum_of_the_alpha_terms,
                                     n_val * log_inv_logit_alpha + (N_val - n_val) * log1m_inv_logit_alpha,
                                     m);
            if constexpr (coefficient_summand) {
                  if (!n_N_are_numbers) {
                        for (long i = s; i < s + m; i++) {
                              const int n_i = n_at(i);
                              const int N_i = N_at(i);
                              if (n_i >= 0 && n_i <= N_i && N_i >= 0) {
                                    sum_of_the_coefficients += binomial_coefficient_log(N_i, n_i);
                              }
                        }
                  }
            }
            if constexpr (alpha_has_vars) {
                  if constexpr (alpha_is_a_scalar) {
                        take_the_partials_of_the_chunk(alpha_o, s, m, n_val - N_val * inv_logit_alpha_once);
                  } else if (alpha_takes_it_here) {
                        take_the_partials_of_the_chunk(alpha_o, s, m, n_val - N_val * exp_of(log_inv_logit_alpha));
                  }
                  //// (cut FWP1-FW: a column alpha's own partials of the chunk into the block's gradient, Stan's n - N
                  ////  exp(log_inv_logit(alpha)) of the line above)
                  if constexpr (!alpha_is_a_scalar) {
                        if (column_added_in_the_forward != nullptr) {
                              alpha_o.add_the_partials_of_the_rows(s, m, n_val - N_val * exp_of(log_inv_logit_alpha));
                        }
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(alpha_o, alpha, s, m);
            for (long i = s; i < s + m; i++) {
                  const int n_i = n_at(i);
                  const int N_i = N_at(i);
                  const double alpha_i = alpha_o.value(i);
                  //// (Stan's checks: n in [0, N]; N nonnegative; alpha finite; a row out of bounds takes no maths)
                  if (!(n_i >= 0 && n_i <= N_i && N_i >= 0 && std::isfinite(alpha_i))) {
                        every_row_checks = false;
                        continue;
                  }
                  const double log_inv_logit_alpha = alpha_is_a_number ? log_inv_logit_alpha_once : log_inv_logit(alpha_i);
                  const double log1m_inv_logit_alpha = alpha_is_a_number ? log1m_inv_logit_alpha_once
                                                                         : log1m_inv_logit(alpha_i);
                  sum_of_the_alpha_terms += n_i * log_inv_logit_alpha + (N_i - n_i) * log1m_inv_logit_alpha;
                  if constexpr (coefficient_summand) {
                        if (!n_N_are_numbers) sum_of_the_coefficients += binomial_coefficient_log(N_i, n_i);
                  }
                  if constexpr (alpha_has_vars) {
                        alpha_o.take_the_partial(i, n_i - N_i * exp(log_inv_logit_alpha));
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_bounded(function, "Successes variable", n, 0, N);
            stan::math::check_nonnegative(function, "Population size parameter", N);
            stan::math::check_finite(function, "Probability parameter", stan::math::value_of(alpha));
      }
      //// (Stan: logp = sum(alpha terms); logp += sum(binomial_coefficient_log(N, n)) * maximum_size / max_size(n, N))
      const size_t maximum_size = static_cast<size_t>(R);
      double logp = sum_of_the_alpha_terms;
      if constexpr (coefficient_summand) {
            if (n_N_are_numbers) sum_of_the_coefficients = coefficient_once;
            logp += sum_of_the_coefficients * maximum_size / static_cast<size_t>(stan::math::max_size(n, N));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partial of binomial_logit_lpmf (prim/prob/binomial_logit_lpmf.hpp), as the chunk loop above takes
            ////  it for a column alpha: n - N exp(log_inv_logit(alpha)); the integer data read where they are, one pointer
            ////  and one number held for each, as binomial_lpmf.hpp; alpha's values from its own record)
            const int* const n_data = [&]() -> const int* {
                  if constexpr (n_is_an_int) {
                        return nullptr;
                  } else {
                        return n.data();
                  }
            }();
            const int n_one = [&]() -> int {
                  if constexpr (n_is_an_int) {
                        return static_cast<int>(n);
                  } else {
                        return 0;
                  }
            }();
            const int* const N_data = [&]() -> const int* {
                  if constexpr (N_is_an_int) {
                        return nullptr;
                  } else {
                        return N.data();
                  }
            }();
            const int N_one = [&]() -> int {
                  if constexpr (N_is_an_int) {
                        return static_cast<int>(N);
                  } else {
                        return 0;
                  }
            }();
            const auto lines = [n_data, n_one, N_data, N_one](const operand_run_by_chunks* operands,
                                                              const long s,
                                                              const long m,
                                                              double* const* rooms) {

                  const operand_run_by_chunks& alpha_r = operands[0];
                  double* const alpha_room = rooms[0];
                  if (alpha_room == nullptr) return;
                  //// (cut EX4c: a scalar alpha's exp(log_inv_logit(alpha)) once, as stock's exp(log_inv_logit_alpha) of a
                  ////  scalar, prim/prob/binomial_logit_lpmf.hpp :67, :85)
                  const double exp_log_inv_logit_alpha_of_a_scalar
                      = !alpha_r.is_a_column ? std::exp(stan::math::log_inv_logit(alpha_r.value(s))) : 0.0;
                  for (long i = s; i < s + m; i++) {
                        const double n_i = static_cast<double>(n_data != nullptr ? n_data[i] : n_one);
                        const double N_i = static_cast<double>(N_data != nullptr ? N_data[i] : N_one);
                        // alpha_room[i - s] = n_i - N_i * std::exp(stan::math::log_inv_logit(alpha_r.value(i)));
                        alpha_room[i - s] = n_i - N_i * (alpha_r.is_a_column
                                                             ? std::exp(stan::math::log_inv_logit(alpha_r.value(i)))
                                                             : exp_log_inv_logit_alpha_of_a_scalar);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<1, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
