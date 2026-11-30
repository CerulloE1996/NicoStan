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
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_N>()
          + bytes_of_a_row_of<T_prob>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (kind 3 for the column of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as neg_binomial_2_lpmf.hpp :30-41,
      ////  the integer data not counted)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_prob>>::value && !stan::is_constant_all<T_prob>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_prob>>::value && stan::is_constant_all<T_prob>::value);
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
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
      //// (Stan's first loop: logp += binomial_coefficient_log(N, n) over every row, the integer data only; its second
      ////  loop then adds each row's theta term onto the same logp)
      double logp = 0;
      if constexpr (include_summand<propto>::value) {
            for (long i = 0; i < R; i++) {
                  const int n_i = n_at(i);
                  const int N_i = N_at(i);
                  if (n_i >= 0 && n_i <= N_i && N_i >= 0) logp += binomial_coefficient_log(N_i, n_i);
            }
      }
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
            //// (cut FWP1-FW: the rows assigned where first written in the gradient, else zeroed by the same call and added)
            const bool the_rows_are_assigned = gradient_of_the_column != nullptr && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(stan::math::internal::nicostan_nuisance_block_of_this_chain(), gradient_of_the_column + s, m);
            for (long i = s; i < s + m; i++) {
                  const int n_i = n_at(i);
                  const int N_i = N_at(i);
                  const double theta_dbl = theta_o.value(i);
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
                              logp += N_i * log1m_theta;
                        } else if (n_i == N_i) {
                              logp += n_i * log(theta_dbl);
                        } else {
                              logp += n_i * log(theta_dbl) + (N_i - n_i) * log1m_theta;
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
