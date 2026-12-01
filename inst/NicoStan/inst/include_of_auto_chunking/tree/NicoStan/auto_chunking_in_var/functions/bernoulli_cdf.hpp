#pragma once
//// bernoulli_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/bernoulli_cdf.hpp (its stock body), in its order, written into the store of
//// the evaluation made once. A cdf is a product over the rows, which Stan forms on the log scale, P = sum of
//// log1m(theta) over the rows with n = 0, and each partial needs P: two passes of the chunks, the checks and P, then
//// each row's partial -exp(P - P1); the one node's reverse adds the adjoint times the partials chunk by chunk. Each
//// chunk runs Stan's own Eigen expressions (select, log1m, exp) on the chunk's view of the operands (values_of_the_chunk),
//// as stock runs them on the whole operands. The integer data n is read in place, never stored. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/bernoulli_cdf_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (the counts n of a chunk, as Stan's as_value_column_array_or_scalar(n) reads them: a scalar count its number, a
////  column of counts an Eigen array of the chunk's counts, mapped where they are)
template <typename T_n>
inline auto counts_of_the_chunk_of_bernoulli_cdf(const T_n& n,
                                                 const long s,
                                                 const long m) {

      if constexpr (std::is_integral<std::decay_t<T_n>>::value) {
            (void)s;
            (void)m;
            return static_cast<int>(n);
      } else {
            return Eigen::Map<const Eigen::Array<int, -1, 1>>(n.data() + s, m);
      }

}
//// (Stan's log1m_theta = select(theta == 1, 0, log1m(theta)); log1m(x) is log1p(-x) (stan/math/prim/fun/log1m.hpp), on
////  each element as apply_scalar_unary runs it; its own check that x is at most 1 is left to Stan's check of theta after
////  the chunks, so a theta out of bounds throws Stan's message of bernoulli_cdf)
template <typename E>
inline auto log1m_theta_of_bernoulli_cdf(const E& theta) {

      if constexpr (std::is_arithmetic<std::decay_t<E>>::value) {
            return (theta == 1.0) ? 0.0 : std::log1p(-static_cast<double>(theta));
      } else {
            return (theta == 1.0).select(0.0, theta.unaryExpr([](const double x) { return std::log1p(-x); }));
      }

}
//// (the number of rows of a chunk with n == 0: a scalar n all the m rows or none)
template <typename C>
inline long zeros_of_bernoulli_cdf(const C& n_c,
                                   const long m) {

      if constexpr (std::is_integral<std::decay_t<C>>::value) {
            return (n_c == 0) ? m : 0;
      } else {
            (void)m;
            return static_cast<long>((n_c == 0).count());
      }

}

//// (cut EX15: Task 20b streaming node of bernoulli_cdf over a pure-numbers held theta, the WB1 form
////  (weibull_lccdf.hpp): 6 scalar and pointer fields on Stan's arena, nothing of R. Theta's partial, stock's
////  partials<0> = select(n_arr == 0, -exp(P - P1), 0.0) (prim/prob/bernoulli_cdf.hpp), the sum P kept from the forward,
////  worked out again in the reverse chunk by chunk in the helper's adjs room)
class node_of_streamed_bernoulli_cdf final : public stan::math::vari {

public:
      const long theta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const double P_;

      node_of_streamed_bernoulli_cdf(const double value,
                                     const long theta_place,
                                     const long R,
                                     const long rows_of_a_chunk,
                                     const int* const n_ptr,
                                     const int n_scalar,
                                     const double P)
          : stan::math::vari(value),
            theta_place_(theta_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar),
            P_(P) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double P = P_;
            stream_pure_numbers_held_reverse(theta_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> theta_val(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> log1m_then_adjs(adjs, m);
                                                   log1m_then_adjs = log1m_theta_of_bernoulli_cdf(theta_val);
                                                   if (n_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<int, -1, 1>> n_val(n_ptr_ + b, m);
                                                         log1m_then_adjs = seed * (n_val == 0).select(-(P - log1m_then_adjs).exp(), 0.0);
                                                   } else if (n_scalar_ == 0) {
                                                         log1m_then_adjs = seed * (-(P - log1m_then_adjs).exp());
                                                   } else {
                                                         log1m_then_adjs.setZero();
                                                   }
                                             });

      }

};

template <typename T_n, typename T_prob>
stan::return_type_t<T_prob> bernoulli_cdf_by_chunks(const T_n& n,
                                                    const T_prob& theta) {

      using stan::math::exp;
      using stan::math::log1m;
      static constexpr const char* function = "bernoulli_cdf";
      stan::math::check_consistent_sizes(function, "Random variable", n, "Probability parameter", theta);
      const long R = static_cast<long>(stan::math::max_size(n, theta));
      //// (cut EX15: Task 20b streaming when theta is a pure-numbers held DAG and n ints that persist (guard 1); any other
      ////  operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_prob>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_integral<std::decay_t<T_n>>::value || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
            constexpr bool ex15_n_is_a_number = std::is_integral<std::decay_t<T_n>>::value;
            const bool n_persists = [&]() -> bool {
                  if constexpr (ex15_n_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R && !::nico::auto_chunking::is_on_the_stack(&n)
                               && !::nico::auto_chunking::is_on_the_stack(n.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && n_persists && can_stream_pure_numbers_held_operand(theta, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const int* const n_ptr = [&]() -> const int* {
                        if constexpr (ex15_n_is_a_number) {
                              return nullptr;
                        } else {
                              return n.data();
                        }
                  }();
                  const int n_sc = [&]() -> int {
                        if constexpr (ex15_n_is_a_number) {
                              return static_cast<int>(n);
                        } else {
                              return 0;
                        }
                  }();
                  double P = 0.0;
                  bool an_n_below_0 = false;
                  bool has_bad_theta = false;
                  double first_bad_theta = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> theta_val(vals, c);
                                                             //// (guard 3: Stan's check_bounded on the chunk; a chunk out of bounds is not computed)
                                                             if (!has_bad_theta && !((theta_val >= 0.0) && (theta_val <= 1.0)).all()) {
                                                                   for (long k = 0; k < c; k++) {
                                                                         if (!(vals[k] >= 0.0 && vals[k] <= 1.0)) {
                                                                               has_bad_theta = true;
                                                                               first_bad_theta = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             //// (stock: any n below 0 gives 0, after the check)
                                                             if (n_ptr != nullptr) {
                                                                   if ((Eigen::Map<const Eigen::Array<int, -1, 1>>(n_ptr + b, c) < 0).any()) an_n_below_0 = true;
                                                             } else if (n_sc < 0) {
                                                                   an_n_below_0 = true;
                                                             }
                                                             if (has_bad_theta || an_n_below_0) return;
                                                             //// (stock's P = sum(select(n_arr == 0, log1m_theta, 0.0)))
                                                             if (n_ptr != nullptr) {
                                                                   const Eigen::Map<const Eigen::Array<int, -1, 1>> n_val(n_ptr + b, c);
                                                                   add_the_sum_of_the_chunk(P, (n_val == 0).select(log1m_theta_of_bernoulli_cdf(theta_val), 0.0), c);
                                                             } else if (n_sc == 0) {
                                                                   add_the_sum_of_the_chunk(P, log1m_theta_of_bernoulli_cdf(theta_val), c);
                                                             }
                                                       })) {
                        //// (guard 3: Stan's check: theta in [0, 1])
                        if (has_bad_theta) stan::math::check_bounded(function, "Probability parameter", first_bad_theta, 0.0, 1.0);
                        //// (stock: any n below 0 returns ops_partials.build(0.0), every partial 0)
                        if (an_n_below_0) return stan::math::var(0.0);
                        return stan::math::var(new node_of_streamed_bernoulli_cdf(std::exp(P), held_place, R, stream_chunk, n_ptr, n_sc, P));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_prob>();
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
      //// (operand 0: theta; n is integer data, read in place)
      operand_run_by_chunks o[1] = {operand_of(theta, R, kind_of_the_partials)};
      operand_run_by_chunks& theta_o = o[0];
      constexpr bool theta_has_vars = !stan::is_constant_all<T_prob>::value;
      //// (a column of kind 3 keeps nothing in its place of the store in pass 1 and takes no partial in pass 2: the
      ////  reverse works it out again, chunk by chunk; a scalar theta keeps its one partial here)
      const bool theta_takes_it_here = theta_has_vars && !(theta_o.is_a_column && theta_o.kind_of_the_partial == 3);
      constexpr bool theta_is_a_column = !stan::is_stan_scalar<std::decay_t<T_prob>>::value;
      constexpr bool n_is_a_scalar = std::is_integral<std::decay_t<T_n>>::value;
      // auto n_at = [&](const long i) -> int {
      //       if constexpr (std::is_integral<std::decay_t<T_n>>::value) {
      //             return n;
      //       } else {
      //             return n.data()[i];
      //       }
      // };
      //// (pass 1, chunk by chunk: Stan's check, theta in [0, 1]; Stan's any(n < 0); and P = sum(P1), P1 = select(n == 0,
      ////  log1m_theta, 0); a column theta of vars keeps its P1 in its own place of the store of the evaluation for pass 2,
      ////  so pass 2 takes no log again; a scalar theta has one log1m_theta, its P1 summed as the count of the rows with
      ////  n == 0 times it)
      double P = 0.0;
      bool every_row_checks = true;
      bool an_n_below_0 = false;
      long rows_with_n_0 = 0;
      workspace_of_a_chunk w_log1m_theta;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(theta_o, theta, s, m);
            const auto n_c = counts_of_the_chunk_of_bernoulli_cdf(n, s, m);
            const auto theta_val = values_of_the_chunk(theta_o, theta, s, m);
            every_row_checks = every_row_checks && every_one_of((theta_val >= 0.0) && (theta_val <= 1.0));
            an_n_below_0 = an_n_below_0 || any_one_of(n_c < 0);
            const auto log1m_theta = w_log1m_theta.hold(log1m_theta_of_bernoulli_cdf(theta_val), m);
            if constexpr (theta_is_a_column) {
                  if (theta_takes_it_here) {
                        partials_of_a_chunk P1_in_the_store(theta_o.partials + s, m);
                        if constexpr (n_is_a_scalar) {
                              if (n_c == 0) {
                                    P1_in_the_store = log1m_theta;
                              } else {
                                    P1_in_the_store.setZero();
                              }
                        } else {
                              P1_in_the_store = (n_c == 0).select(log1m_theta, 0.0);
                        }
                        P += P1_in_the_store.sum();
                  } else {
                        if constexpr (n_is_a_scalar) {
                              if (n_c == 0) P += log1m_theta.sum();
                        } else {
                              //// (cut SQ1c: Stan's select for P1 is evaluated, a plain array (prim/fun/select.hpp), so P = sum(P1)
                              ////  is Eigen's packet sum: the select into log1m_theta's own piece, in place, then .sum())
                              // P += (n_c == 0).select(log1m_theta, 0.0).sum();
                              P += w_log1m_theta.hold((n_c == 0).select(log1m_theta, 0.0), m).sum();
                        }
                  }
            } else {
                  const long zeros = zeros_of_bernoulli_cdf(n_c, m);
                  P += static_cast<double>(zeros) * log1m_theta;
                  rows_with_n_0 += zeros;
            }
      }
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long m = std::min(R - s, rows_of_a_chunk);
      //       fill_the_rows_of(theta_o, theta, s, m);
      //       for (long i = s; i < s + m; i++) {
      //             const int n_int = n_at(i);
      //             const double theta_dbl = theta_o.value(i);
      //             if (!(theta_dbl >= 0.0 && theta_dbl <= 1.0)) {
      //                   every_row_checks = false;
      //                   continue;
      //             }
      //             if (n_int < 0) an_n_below_0 = true;
      //             if (n_int == 0) P += (theta_dbl == 1) ? 0.0 : log1m(theta_dbl);
      //       }
      // }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own check on the whole operand throws Stan's message)
            stan::math::check_bounded(function, "Probability parameter", stan::math::value_of(theta), 0.0, 1.0);
      }
      if (an_n_below_0) {
            //// (Stan's explicit return for extreme values: 0, its gradients treated as zero)
            return stan::math::var(0.0);
      }
      //// (pass 2, chunk by chunk: Stan's partials, select(n == 0, -exp(P - P1), 0), Stan's exp of the chunk's array; a
      ////  column's P1 read from its place in the store and its partial written over it; a scalar theta's partial the sum
      ////  of its rows' one value -exp(P - log1m_theta), as Stan's broadcast sums them)
      if constexpr (theta_has_vars) {
            if constexpr (theta_is_a_column) {
                  if (theta_takes_it_here) {
                        for (long s = 0; s < R; s += rows_of_a_chunk) {
                              const long m = std::min(R - s, rows_of_a_chunk);
                              const auto n_c = counts_of_the_chunk_of_bernoulli_cdf(n, s, m);
                              partials_of_a_chunk p(theta_o.partials + s, m);
                              if constexpr (n_is_a_scalar) {
                                    if (n_c == 0) {
                                          p = -exp_of(P - p);
                                    } else {
                                          p.setZero();
                                    }
                              } else {
                                    p = (n_c == 0).select(-exp_of(P - p), 0.0);
                              }
                        }
                  }
            } else {
                  const double log1m_theta_of_the_scalar = log1m_theta_of_bernoulli_cdf(theta_o.number);
                  take_the_partials_of_the_chunk(theta_o, 0, rows_with_n_0, -std::exp(P - log1m_theta_of_the_scalar));
            }
      }
      // if constexpr (theta_has_vars) {
      //       if (theta_o.is_a_column) {
      //             for (long s = 0; s < R; s += rows_of_a_chunk) {
      //                   const long e = std::min(R, s + rows_of_a_chunk);
      //                   for (long i = s; i < e; i++) {
      //                         double P1 = 0.0;
      //                         if (n_at(i) == 0) {
      //                               const double theta_dbl = theta_o.value(i);
      //                               P1 = (theta_dbl == 1) ? 0.0 : log1m(theta_dbl);
      //                         }
      //                         theta_o.partials[i] = P - P1;
      //                   }
      //                   Eigen::Map<Eigen::Array<double, -1, 1>> rows_of_the_chunk(theta_o.partials + s, e - s);
      //                   rows_of_the_chunk = -exp(rows_of_the_chunk);
      //                   for (long i = s; i < e; i++) {
      //                         if (n_at(i) != 0) theta_o.partials[i] = 0.0;
      //                   }
      //             }
      //       } else {
      //             for (long i = 0; i < R; i++) {
      //                   if (n_at(i) == 0) {
      //                         const double theta_dbl = theta_o.number;
      //                         const double P1 = (theta_dbl == 1) ? 0.0 : log1m(theta_dbl);
      //                         theta_o.take_the_partial(i, -exp(P - P1));
      //                   }
      //             }
      //       }
      // }
      if (kind_of_the_partials == 3) {
            //// (Stan's partial of bernoulli_cdf (prim/prob/bernoulli_cdf.hpp), as pass 2 above takes it for a column
            ////  theta: select(n == 0, -exp(P - P1), 0), P1 = log1m_theta = select(theta == 1, 0, log1m(theta)); P, the one
            ////  number of pass 1, taken by value; the integer data read where they are, one pointer and one number held,
            ////  as binomial_lpmf.hpp; theta's values from its own record)
            const int* const n_data = [&]() -> const int* {
                  if constexpr (n_is_a_scalar) {
                        return nullptr;
                  } else {
                        return n.data();
                  }
            }();
            const int n_one = [&]() -> int {
                  if constexpr (n_is_a_scalar) {
                        return static_cast<int>(n);
                  } else {
                        return 0;
                  }
            }();
            const auto lines = [P, n_data, n_one](const operand_run_by_chunks* operands,
                                                  const long s,
                                                  const long m,
                                                  double* const* rooms) {

                  const operand_run_by_chunks& theta_r = operands[0];
                  double* const theta_room = rooms[0];
                  if (theta_room == nullptr) return;
                  for (long i = s; i < s + m; i++) {
                        const int n_i = n_data != nullptr ? n_data[i] : n_one;
                        theta_room[i - s]
                            = (n_i == 0) ? -std::exp(P - log1m_theta_of_bernoulli_cdf(theta_r.value(i))) : 0.0;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<1, partial_lines_of_every_column_at_once<decltype(lines)>>(exp(P), o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(exp(P), o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
