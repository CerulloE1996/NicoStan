#pragma once
//// bernoulli_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/bernoulli_lcdf.hpp (its stock body), in its order, written into the store
//// of the evaluation made once. A sum over the rows: the forward runs the value and each row's partial chunk by chunk;
//// the one node's reverse adds the adjoint times the partials chunk by chunk. The integer data n is read in place,
//// never stored. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/bernoulli_lcdf_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX8 b: Task 20b streaming node of bernoulli_lcdf over a pure-numbers held theta, the WB1 form
////  (weibull_lccdf.hpp): 5 scalar and pointer fields on Stan's arena, nothing of R. Theta's partial, stock's
////  partials<0> = select(n_arr == 0, -exp(-log1m_theta), 0.0), log1m_theta = select(theta_arr == 1, 0.0,
////  log1m(theta_arr)) (prim/prob/bernoulli_lcdf.hpp), worked out again in the reverse chunk by chunk in the helper's
////  adjs room)
class node_of_streamed_bernoulli_lcdf final : public stan::math::vari {

public:
      const long theta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;

      node_of_streamed_bernoulli_lcdf(const double value,
                                      const long theta_place,
                                      const long R,
                                      const long rows_of_a_chunk,
                                      const int* const n_ptr,
                                      const int n_scalar)
          : stan::math::vari(value),
            theta_place_(theta_place),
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
            stream_pure_numbers_held_reverse(theta_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> theta_val(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> log1m_then_adjs(adjs, m);
                                                   log1m_then_adjs = theta_val.unaryExpr([](const double x) { return x == 1 ? 0.0 : stan::math::log1m(x); });
                                                   if (n_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<int, -1, 1>> n_val(n_ptr_ + b, m);
                                                         log1m_then_adjs = seed * (n_val == 0).select(-(-log1m_then_adjs).exp(), 0.0);
                                                   } else if (n_scalar_ == 0) {
                                                         log1m_then_adjs = seed * (-(-log1m_then_adjs).exp());
                                                   } else {
                                                         log1m_then_adjs.setZero();
                                                   }
                                             });

      }

};

template <typename T_n, typename T_prob>
stan::return_type_t<T_prob> bernoulli_lcdf_by_chunks(const T_n& n,
                                                     const T_prob& theta) {

      using stan::math::exp;
      using stan::math::log1m;
      static constexpr const char* function = "bernoulli_lcdf";
      stan::math::check_consistent_sizes(function, "Random variable", n, "Probability parameter", theta);
      const long R = static_cast<long>(stan::math::max_size(n, theta));
      //// (cut EX8 b: Task 20b streaming when theta is a pure-numbers held DAG and n ints that persist (guard 1); any
      ////  other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_prob>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_integral<std::decay_t<T_n>>::value || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
            constexpr bool ex8_n_is_a_number = std::is_integral<std::decay_t<T_n>>::value;
            const bool n_persists = [&]() -> bool {
                  if constexpr (ex8_n_is_a_number) {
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
                        if constexpr (ex8_n_is_a_number) {
                              return nullptr;
                        } else {
                              return n.data();
                        }
                  }();
                  const int n_sc = [&]() -> int {
                        if constexpr (ex8_n_is_a_number) {
                              return static_cast<int>(n);
                        } else {
                              return 0;
                        }
                  }();
                  double cdf_log = 0.0;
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
                                                             //// (stock: any n below 0 gives NEGATIVE_INFTY, after the check)
                                                             if (n_ptr != nullptr) {
                                                                   if ((Eigen::Map<const Eigen::Array<int, -1, 1>>(n_ptr + b, c) < 0).any()) an_n_below_0 = true;
                                                             } else if (n_sc < 0) {
                                                                   an_n_below_0 = true;
                                                             }
                                                             if (has_bad_theta || an_n_below_0) return;
                                                             //// (stock's sum(select(n_arr == 0, log1m_theta, 0.0)), log1m_theta = select(theta_arr == 1, 0.0,
                                                             ////  log1m(theta_arr)), stan::math::log1m on each element)
                                                             const auto log1m_theta = theta_val.unaryExpr([](const double x) { return x == 1 ? 0.0 : stan::math::log1m(x); });
                                                             if (n_ptr != nullptr) {
                                                                   const Eigen::Map<const Eigen::Array<int, -1, 1>> n_val(n_ptr + b, c);
                                                                   add_the_sum_of_the_chunk(cdf_log, (n_val == 0).select(log1m_theta, 0.0), c);
                                                             } else if (n_sc == 0) {
                                                                   add_the_sum_of_the_chunk(cdf_log, log1m_theta, c);
                                                             }
                                                       })) {
                        //// (guard 3: Stan's check: theta in [0, 1])
                        if (has_bad_theta) stan::math::check_bounded(function, "Probability parameter", first_bad_theta, 0.0, 1.0);
                        //// (stock: any n below 0 returns ops_partials.build(NEGATIVE_INFTY), every partial 0)
                        if (an_n_below_0) return stan::math::var(stan::math::NEGATIVE_INFTY);
                        return stan::math::var(new node_of_streamed_bernoulli_lcdf(cdf_log, held_place, R, stream_chunk, n_ptr, n_sc));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_prob>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (the partials of a column kept in the store of the evaluation (kind 0) while its R of them fit in one chunk's
      ////  bytes; past it, worked out again by the reverse chunk by chunk from Stan's own partial lines below (kind 3),
      ////  as inv_gamma_lpdf.hpp:29-44; kind 3 only when its columns of vars outnumber its columns of numbers)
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
      auto n_at = [&](const long i) -> int {
            if constexpr (std::is_integral<std::decay_t<T_n>>::value) {
                  return n;
            } else {
                  return n.data()[i];
            }
      };
      //// (chunk by chunk: Stan's check, theta in [0, 1]; Stan's any(n < 0); the value, the sum of
      ////  select(n == 0, log1m_theta, 0) with log1m_theta = select(theta == 1, 0, log1m(theta)); and the partials,
      ////  select(n == 0, -exp(-log1m_theta), 0))
      double value = 0.0;
      bool every_row_checks = true;
      bool an_n_below_0 = false;
      //// (Stan's own Eigen body of bernoulli_lcdf on each chunk, term for term: log1m_theta = select(theta == 1, 0,
      ////  log1m(theta)) (its value log1p(-theta), not throwing before Stan's check does), held in the one workspace of
      ////  the chunks, taken once and reused for every chunk; the partials select(n == 0, -exp(-log1m_theta), 0); the
      ////  value the sum of select(n == 0, log1m_theta, 0). The chunk's n is mapped where it is (integer data, nothing
      ////  stored); a theta of size 1 has its log1m_theta worked out once, before the chunks, as stock works it out
      ////  once, and its select(n == 0, x, 0) summed over a chunk is x times the count of the chunk's n of 0)
      constexpr bool theta_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_prob>>::value;
      constexpr bool n_is_an_int = std::is_integral<std::decay_t<T_n>>::value;
      const double log1m_theta_of_a_scalar
          = theta_is_a_scalar ? ((theta_o.number == 1.0) ? 0.0 : std::log1p(-theta_o.number)) : 0.0;
      workspace_of_a_chunk w_log1m_theta;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(theta_o, theta, s, m);
            const auto theta_val = values_of_the_chunk(theta_o, theta, s, m);
            //// (Stan's check: theta in [0, 1] (not NaN))
            every_row_checks = every_row_checks && every_one_of((theta_val >= 0.0) && (theta_val <= 1.0));
            if constexpr (n_is_an_int) {
                  //// (Stan's any(n < 0) of one count)
                  an_n_below_0 = an_n_below_0 || n < 0;
                  if constexpr (theta_is_a_scalar) {
                        const double rows_with_n_of_0 = (n == 0) ? static_cast<double>(m) : 0.0;
                        if constexpr (theta_has_vars) {
                              theta_o.take_the_partial(0, -std::exp(-log1m_theta_of_a_scalar) * rows_with_n_of_0);
                        }
                        value += log1m_theta_of_a_scalar * rows_with_n_of_0;
                  } else {
                        const auto log1m_theta
                            = w_log1m_theta.hold((theta_val == 1.0).select(0.0, log1p_of(-theta_val)), m);
                        if (n == 0) {
                              if constexpr (theta_has_vars) {
                                    take_the_partials_of_the_chunk(theta_o, s, m, -exp_of(-log1m_theta));
                              }
                              value += log1m_theta.sum();
                        } else {
                              if constexpr (theta_has_vars) {
                                    take_the_partials_of_the_chunk(theta_o, s, m, 0.0);
                              }
                        }
                  }
            } else {
                  //// (the chunk's n, mapped where it is; Stan's any(n < 0))
                  const Eigen::Map<const Eigen::Array<int, -1, 1>> n_arr(n.data() + s, m);
                  an_n_below_0 = an_n_below_0 || (n_arr < 0).any();
                  if constexpr (theta_is_a_scalar) {
                        const double rows_with_n_of_0 = static_cast<double>((n_arr == 0).count());
                        if constexpr (theta_has_vars) {
                              theta_o.take_the_partial(0, -std::exp(-log1m_theta_of_a_scalar) * rows_with_n_of_0);
                        }
                        value += log1m_theta_of_a_scalar * rows_with_n_of_0;
                  } else {
                        const auto log1m_theta
                            = w_log1m_theta.hold((theta_val == 1.0).select(0.0, log1p_of(-theta_val)), m);
                        if constexpr (theta_has_vars) {
                              take_the_partials_of_the_chunk(theta_o, s, m,
                                                             (n_arr == 0).select(-exp_of(-log1m_theta), 0.0));
                        }
                        //// (cut SQ1c: Stan's select(n_arr == 0, log1m_theta, 0.0) is evaluated, a plain array (prim/fun/select.hpp),
                        ////  so its sum is Eigen's packet sum: the select into log1m_theta's own piece, in place, then .sum())
                        // value += (n_arr == 0).select(log1m_theta, 0.0).sum();
                        value += w_log1m_theta.hold((n_arr == 0).select(log1m_theta, 0.0), m).sum();
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            for (long i = s; i < s + m; i++) {
                  const int n_int = n_at(i);
                  const double theta_dbl = theta_o.value(i);
                  if (!(theta_dbl >= 0.0 && theta_dbl <= 1.0)) {
                        every_row_checks = false;
                        continue;
                  }
                  if (n_int < 0) an_n_below_0 = true;
                  if (n_int == 0) {
                        const double log1m_theta = (theta_dbl == 1) ? 0.0 : log1m(theta_dbl);
                        value += log1m_theta;
                        if constexpr (theta_has_vars) theta_o.take_the_partial(i, -exp(-log1m_theta));
                  } else {
                        if constexpr (theta_has_vars) theta_o.take_the_partial(i, 0.0);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own check on the whole operand throws Stan's message)
            stan::math::check_bounded(function, "Probability parameter", stan::math::value_of(theta), 0.0, 1.0);
      }
      if (an_n_below_0) {
            //// (Stan's explicit return for extreme values: negative infinity, its gradients treated as zero)
            return stan::math::var(stan::math::NEGATIVE_INFTY);
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of bernoulli_lcdf, its own Eigen lines as the chunk body above runs them:
            ////  log1m_theta = select(theta == 1, 0, log1m(theta)), then select(n == 0, -exp(-log1m_theta), 0); theta's
            ////  values read into the room of the chunk and the two lines run there in place; n read where it is, one
            ////  pointer and one number captured, nothing else)
            const int* const n_data = [&]() -> const int* {
                  if constexpr (std::is_integral<std::decay_t<T_n>>::value) {
                        return nullptr;
                  } else {
                        return n.data();
                  }
            }();
            const int n_one = [&]() -> int {
                  if constexpr (std::is_integral<std::decay_t<T_n>>::value) {
                        return n;
                  } else {
                        return 0;
                  }
            }();
            const auto partials_of_a_chunk = [n_data, n_one](const operand_run_by_chunks* operands,
                                                              const int k,
                                                              const long s,
                                                              const long m,
                                                              double* partials) {

                  (void)k;
                  const operand_run_by_chunks& theta_r = operands[0];
                  for (long i = s; i < s + m; i++) partials[i - s] = theta_r.value(i);
                  Eigen::Map<Eigen::Array<double, -1, 1>> q(partials, m);
                  q = (q == 1.0).select(0.0, log1p_of(-q));
                  if (n_data != nullptr) {
                        const Eigen::Map<const Eigen::Array<int, -1, 1>> n_arr(n_data + s, m);
                        q = (n_arr == 0).select(-exp_of(-q), 0.0);
                  } else if (n_one == 0) {
                        q = -exp_of(-q);
                  } else {
                        q.setZero();
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<1, decltype(partials_of_a_chunk)>(value,
                                                                                                            o,
                                                                                                            R,
                                                                                                            rows_of_a_chunk,
                                                                                                            partials_of_a_chunk));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(value, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
