#pragma once
//// binomial_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/binomial_lpmf.hpp, term for term and in its order, written into the store
//// of the evaluation made once instead of the VectorBuilder Stan makes (log1m_theta: one row's number, or Stan's one
//// number for a theta of size 1). Stan's two loops in Stan's order: the binomial coefficients over the integer data
//// first, then each row's theta term onto the same logp, chunk by chunk. The forward runs the value and each row's partials chunk by chunk; the one node's
//// reverse adds the adjoint times the partials chunk by chunk. The integer data n and N are read in place, never
//// stored and never in the reverse. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD6: streaming vari node for binomial_lpmf(n, N, theta_held) over a pure-numbers held theta DAG,
////  Task 20b: 7 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_binomial_lpmf final : public stan::math::vari {

public:
      const long theta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const int* const N_ptr_;
      const int N_scalar_;

      node_of_streamed_binomial_lpmf(const double value,
                                     const long theta_place,
                                     const long R,
                                     const long rows_of_a_chunk,
                                     const int* const n_ptr,
                                     const int n_scalar,
                                     const int* const N_ptr,
                                     const int N_scalar)
          : stan::math::vari(value),
            theta_place_(theta_place),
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
            stream_pure_numbers_held_reverse(theta_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const int n_i = n_ptr_ != nullptr ? n_ptr_[b + k] : n_scalar_;
                                                         const int N_i = N_ptr_ != nullptr ? N_ptr_[b + k] : N_scalar_;
                                                         const double theta_dbl = vals[k];
                                                         double p = 0.0;
                                                         if (N_i == 0) {
                                                               p = 0.0;
                                                         } else if (n_i == 0) {
                                                               p = -(N_i / (1.0 - theta_dbl));
                                                         } else if (n_i == N_i) {
                                                               p = n_i / theta_dbl;
                                                         } else {
                                                               p = n_i / theta_dbl - (N_i - n_i) / (1.0 - theta_dbl);
                                                         }
                                                         adjs[k] = seed * p;
                                                   }
                                             });

      }

};

template <bool propto, typename T_n, typename T_N, typename T_prob>
stan::return_type_t<T_prob> binomial_lpmf_by_chunks(const T_n& n,
                                                    const T_N& N,
                                                    const T_prob& theta) {

      using stan::math::binomial_coefficient_log;
      using stan::math::include_summand;
      using stan::math::log;
      using stan::math::log1m;
      static constexpr const char* function = "binomial_lpmf";
      stan::math::check_consistent_sizes(function, "Successes variable", n, "Population size parameter", N,
                                         "Probability parameter", theta);
      const long R = static_cast<long>(stan::math::max_size(n, N, theta));
      //// (cut SD6: Task 20b O(chunk_size) streaming path for binomial_lpmf(n, N, theta_held))
      if constexpr (!stan::is_constant_all<T_prob>::value && !stan::is_stan_scalar<std::decay_t<T_prob>>::value
                    && (std::is_integral<std::decay_t<T_n>>::value || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)
                    && (std::is_integral<std::decay_t<T_N>>::value || std::is_same<std::decay_t<T_N>, std::vector<int>>::value)) {
            constexpr bool sd6_n_is_int = std::is_integral<std::decay_t<T_n>>::value;
            constexpr bool sd6_N_is_int = std::is_integral<std::decay_t<T_N>>::value;
            const bool n_persists = [&]() -> bool {
                  if constexpr (sd6_n_is_int) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R && !::nico::auto_chunking::is_on_the_stack(&n);
                  }
            }();
            const bool N_persists = [&]() -> bool {
                  if constexpr (sd6_N_is_int) {
                        return true;
                  } else {
                        return static_cast<long>(N.size()) == R && !::nico::auto_chunking::is_on_the_stack(&N);
                  }
            }();
            long held_place = -1;
            if (R > 0 && n_persists && N_persists && can_stream_pure_numbers_held_operand(theta, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const int* const n_ptr = [&]() -> const int* {
                        if constexpr (sd6_n_is_int) {
                              return nullptr;
                        } else {
                              return n.data();
                        }
                  }();
                  const int n_sc = [&]() -> int {
                        if constexpr (sd6_n_is_int) {
                              return static_cast<int>(n);
                        } else {
                              return 0;
                        }
                  }();
                  const int* const N_ptr = [&]() -> const int* {
                        if constexpr (sd6_N_is_int) {
                              return nullptr;
                        } else {
                              return N.data();
                        }
                  }();
                  const int N_sc = [&]() -> int {
                        if constexpr (sd6_N_is_int) {
                              return static_cast<int>(N);
                        } else {
                              return 0;
                        }
                  }();
                  double logp_coeff = 0.0;
                  double logp_theta = 0.0;
                  bool every_row_checks = true;
                  bool has_bad_theta = false;
                  double first_bad_theta = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             for (long k = 0; k < m; k++) {
                                                                   const int n_i = sd6_n_is_int ? n_sc : n_ptr[b + k];
                                                                   const int N_i = sd6_N_is_int ? N_sc : N_ptr[b + k];
                                                                   const double theta_dbl = vals[k];
                                                                   if constexpr (include_summand<propto>::value) {
                                                                         if (n_i >= 0 && n_i <= N_i && N_i >= 0) {
                                                                               logp_coeff += binomial_coefficient_log(N_i, n_i);
                                                                         }
                                                                   }
                                                                   if (!(theta_dbl >= 0.0 && theta_dbl <= 1.0) && !has_bad_theta) {
                                                                         has_bad_theta = true;
                                                                         first_bad_theta = theta_dbl;
                                                                   }
                                                                   if (!(n_i >= 0 && n_i <= N_i && N_i >= 0 && theta_dbl >= 0.0 && theta_dbl <= 1.0)) {
                                                                         every_row_checks = false;
                                                                         continue;
                                                                   }
                                                                   if (N_i != 0) {
                                                                         if (n_i == 0) {
                                                                               logp_theta += N_i * log1m(theta_dbl);
                                                                         } else if (n_i == N_i) {
                                                                               logp_theta += n_i * log(theta_dbl);
                                                                         } else {
                                                                               logp_theta += n_i * log(theta_dbl) + (N_i - n_i) * log1m(theta_dbl);
                                                                         }
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              stan::math::check_bounded(function, "Successes variable", n, 0, N);
                              stan::math::check_nonnegative(function, "Population size parameter", N);
                              if (has_bad_theta) {
                                    stan::math::check_bounded(function, "Probability parameter", first_bad_theta, 0.0, 1.0);
                              }
                        }
                        if constexpr (!include_summand<propto, T_prob>::value) {
                              return 0.0;
                        }
                        return stan::math::var(new node_of_streamed_binomial_lpmf(logp_coeff + logp_theta, held_place, R, stream_chunk, n_ptr, n_sc, N_ptr, N_sc));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_N>()
          + bytes_of_a_row_of<T_prob>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (kind 0 for the one parameter column theta: forward computes Stan's partials while n, N and theta are hot in
      ////  L1 into theta_o.partials (8*R bytes in the store of the evaluation made once), halving reverse reads from
      ////  16*R (n, N, theta) to 8*R (partials) with zero divisions in reverse)
      const int kind_of_the_partials = 0;
      //// (operand 0: theta; n and N are integer data, read in place)
      operand_run_by_chunks o[1] = {operand_of(theta, R, kind_of_the_partials)};
      operand_run_by_chunks& theta_o = o[0];
      constexpr bool theta_has_vars = !stan::is_constant_all<T_prob>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a theta
      ////  of size 1 keeps its sums here)
      const bool theta_takes_it_here = theta_has_vars && !(theta_o.is_a_column && theta_o.kind_of_the_partial == 3);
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
      //// (Stan's log1m_theta of a theta of size 1: one number, made once when theta passes Stan's check)
      const bool theta_is_a_number = !theta_o.is_a_column;
      const double theta0 = theta_o.number;
      const double log1m_theta_once = (theta_is_a_number && theta0 >= 0.0 && theta0 <= 1.0) ? log1m(theta0) : 0.0;
      //// (Stan's two summands kept separate in one chunked pass over n, N and theta: binomial_coefficient_log(N, n)
      ////  into logp_coeff and each row's theta term into logp_theta, added as logp_coeff + logp_theta at the end,
      ////  avoiding a second full-R read of n and N when propto is false)
      double logp_coeff = 0.0;
      double logp_theta = 0.0;
      double sum_n = 0;
      double sum_N = 0;
      bool every_row_checks = true;
      //// (cut FWP1-FW, normal_lccdf.hpp's element form: theta the one column of vars, when it can take its partials in
      ////  the forward (the operand's own test): each row's partial goes into the block's gradient in the forward, the
      ////  chunk's rows assigned where first written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      if constexpr (theta_has_vars) {
            if (theta_o.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &theta_o;
                  theta_o.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      double* const gradient_of_the_column = column_added_in_the_forward != nullptr ? column_added_in_the_forward->block_gradient : nullptr;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(theta_o, theta, s, m);
            const double* const theta_chunk_ptr = [&]() -> const double* {
                  if constexpr (stan::is_stan_scalar<std::decay_t<T_prob>>::value) {
                        return nullptr;
                  } else {
                        return theta_o.is_a_column ? values_of_the_chunk(theta_o, theta, s, m).data() : nullptr;
                  }
            }();
            //// (cut FWP1-FW: the rows assigned where first written in the gradient, else zeroed by the same call and added)
            const bool the_rows_are_assigned = gradient_of_the_column != nullptr && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(stan::math::internal::nicostan_nuisance_block_of_this_chain(), gradient_of_the_column + s, m);
            for (long i = s; i < s + m; i++) {
                  const int n_i = n_at(i);
                  const int N_i = N_at(i);
                  const double theta_dbl = theta_chunk_ptr != nullptr ? theta_chunk_ptr[i - s] : theta0;
                  if constexpr (include_summand<propto>::value) {
                        if (n_i >= 0 && n_i <= N_i && N_i >= 0) logp_coeff += binomial_coefficient_log(N_i, n_i);
                  }
                  //// (Stan's checks: n in [0, N]; N nonnegative; theta in [0, 1]; a row out of bounds takes no maths)
                  if (!(n_i >= 0 && n_i <= N_i && N_i >= 0 && theta_dbl >= 0.0 && theta_dbl <= 1.0)) {
                        every_row_checks = false;
                        //// (cut FWP1-FW: a row skipped in an assigned chunk is written 0, as the zeroing would have left it)
                        if (the_rows_are_assigned) gradient_of_the_column[i] = 0.0;
                        continue;
                  }
                  const double log1m_theta = theta_is_a_number ? log1m_theta_once : log1m(theta_dbl);
                  if (N_i != 0) {
                        if (n_i == 0) {
                              logp_theta += N_i * log1m_theta;
                        } else if (n_i == N_i) {
                              logp_theta += n_i * log(theta_dbl);
                        } else {
                              logp_theta += n_i * log(theta_dbl) + (N_i - n_i) * log1m_theta;
                        }
                  }
                  if constexpr (theta_has_vars) {
                        if (theta_is_a_number) {
                              //// (Stan's theta of size 1: n and N summed over the rows)
                              sum_n += n_i;
                              sum_N += N_i;
                        } else if (theta_takes_it_here) {
                              //// (cut BN1: a row with N_i == 0 takes stock's 0 (prim/prob/binomial_lpmf.hpp :121 adds
                              ////  nothing for it); the store is not cleared, so the row must be written)
                              if (N_i == 0) {
                                    theta_o.take_the_partial(i, 0.0);
                              } else if (n_i == 0) {
                                    theta_o.take_the_partial(i, -(N_i / (1.0 - theta_dbl)));
                              } else if (n_i == N_i) {
                                    theta_o.take_the_partial(i, n_i / theta_dbl);
                              } else {
                                    theta_o.take_the_partial(i, n_i / theta_dbl - (N_i - n_i) / (1.0 - theta_dbl));
                              }
                        }
                        //// (cut FWP1-FW: a column theta's own partial of the row into the block's gradient, Stan's four
                        ////  branches above)
                        if (gradient_of_the_column != nullptr) {
                              const double partial_of_the_row = N_i == 0 ? 0.0
                                                                : n_i == 0 ? -(N_i / (1.0 - theta_dbl))
                                                                : n_i == N_i ? n_i / theta_dbl
                                                                : n_i / theta_dbl - (N_i - n_i) / (1.0 - theta_dbl);
                              if (the_rows_are_assigned) gradient_of_the_column[i] = partial_of_the_row; else gradient_of_the_column[i] += partial_of_the_row;
                        }
                  }
            }
      }
      const double logp = logp_coeff + logp_theta;
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_bounded(function, "Successes variable", n, 0, N);
            stan::math::check_nonnegative(function, "Population size parameter", N);
            stan::math::check_bounded(function, "Probability parameter", stan::math::value_of(theta), 0.0, 1.0);
      }
      if constexpr (theta_has_vars) {
            if (theta_is_a_number && sum_N != 0) {
                  if (sum_n == 0) {
                        theta_o.take_the_partial(0, -(sum_N / (1.0 - theta0)));
                  } else if (sum_n == sum_N) {
                        theta_o.take_the_partial(0, sum_n / theta0);
                  } else {
                        theta_o.take_the_partial(0, sum_n / theta0 - (sum_N - sum_n) / (1.0 - theta0));
                  }
            }
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of binomial_lpmf (prim/prob/binomial_lpmf.hpp), as the chunk loop above takes them for a
            ////  column theta: -N / (1 - theta) for n = 0, n / theta for n = N, else n / theta - (N - n) / (1 - theta); 0
            ////  for N = 0; the integer data read where they are, one pointer and one number held for each, as
            ////  neg_binomial_2_lpmf.hpp :125-140; theta's values from its own record)
            constexpr bool n_is_a_column = !std::is_integral<std::decay_t<T_n>>::value;
            constexpr bool N_is_a_column = !std::is_integral<std::decay_t<T_N>>::value;
            const int* const n_data = [&]() -> const int* {
                  if constexpr (n_is_a_column) {
                        return n.data();
                  } else {
                        return nullptr;
                  }
            }();
            const int n_one = [&]() -> int {
                  if constexpr (n_is_a_column) {
                        return 0;
                  } else {
                        return static_cast<int>(n);
                  }
            }();
            const int* const N_data = [&]() -> const int* {
                  if constexpr (N_is_a_column) {
                        return N.data();
                  } else {
                        return nullptr;
                  }
            }();
            const int N_one = [&]() -> int {
                  if constexpr (N_is_a_column) {
                        return 0;
                  } else {
                        return static_cast<int>(N);
                  }
            }();
            const auto lines = [n_data, n_one, N_data, N_one](const operand_run_by_chunks* operands,
                                                              const long s,
                                                              const long m,
                                                              double* const* rooms) {

                  const operand_run_by_chunks& theta_r = operands[0];
                  double* const theta_room = rooms[0];
                  if (theta_room == nullptr) return;
                  for (long i = s; i < s + m; i++) {
                        const int n_i = n_data != nullptr ? n_data[i] : n_one;
                        const int N_i = N_data != nullptr ? N_data[i] : N_one;
                        const double theta_val = theta_r.value(i);
                        double partial = 0.0;
                        if (N_i != 0) {
                              if (n_i == 0) {
                                    partial = -(N_i / (1.0 - theta_val));
                              } else if (n_i == N_i) {
                                    partial = n_i / theta_val;
                              } else {
                                    partial = n_i / theta_val - (N_i - n_i) / (1.0 - theta_val);
                              }
                        }
                        theta_room[i - s] = partial;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<1, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
