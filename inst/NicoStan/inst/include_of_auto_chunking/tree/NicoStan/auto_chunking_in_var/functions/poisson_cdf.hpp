#pragma once
//// poisson_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/poisson_cdf.hpp, term for term and in its order (Pi = gamma_q(n + 1,
//// lambda), P = prod(Pi), the partials -exp(-lambda) pow(lambda, n) / (tgamma(n + 1) Pi) P), written into the store of
//// the evaluation made once instead of the containers Stan makes. Every partial holds the factor P, the product over
//// all the rows: each row's partial is written without it, the product is made up across the chunks, and every partial
//// is multiplied by it once after the last chunk, as Stan multiplies by P. The counts are read in place (a number or a
//// std::vector<int>); lambda is the one operand of the helper. A row out of Stan's bounds is not computed; Stan's own
//// check throws Stan's message after the rows. A count below 0 gives Stan's constant 0. The one node's reverse adds the
//// adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/gamma_q.hpp>
#include <stan/math/prim/fun/tgamma.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (cut EX14: Task 20b streaming node of poisson_cdf over a pure-numbers held lambda, the WB1 form
////  (weibull_lccdf.hpp): 6 scalar and pointer fields on Stan's arena, nothing of R. Lambda's partial, stock's
////  partials<0> = -exp(-lambda_val) * pow(lambda_val, n_val) / (tgamma(n_val + 1.0) * Pi) * P, Pi = gamma_q(n_val + 1.0,
////  lambda_val) (prim/prob/poisson_cdf.hpp), the product P kept from the forward, worked out again in the reverse row by
////  row)
class node_of_streamed_poisson_cdf final : public stan::math::vari {

public:
      const long lambda_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const double P_;

      node_of_streamed_poisson_cdf(const double value,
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
            n_scalar_(n_scalar),
            P_(value) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double P = P_;
            stream_pure_numbers_held_reverse(lambda_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double n_dbl = static_cast<double>(n_ptr_ != nullptr ? n_ptr_[b + k] : n_scalar_);
                                                         const double lambda_dbl = vals[k];
                                                         const double Pi = stan::math::gamma_q(n_dbl + 1.0, lambda_dbl);
                                                         adjs[k] = seed * (-std::exp(-lambda_dbl) * std::pow(lambda_dbl, n_dbl) / (stan::math::tgamma(n_dbl + 1.0) * Pi) * P);
                                                   }
                                             });

      }

};

template <typename T_n, typename T_rate>
stan::return_type_t<T_rate> poisson_cdf_by_chunks(const T_n& n,
                                                  const T_rate& lambda) {

      static constexpr const char* function = "poisson_cdf";
      NICO_AGENT_2_ENTERED(function);
      stan::math::check_consistent_sizes(function, "Random variable", n, "Rate parameter", lambda);
      const long R = static_cast<long>(stan::math::max_size(n, lambda));
      //// (cut EX14: Task 20b streaming when lambda is a pure-numbers held DAG and n ints that persist (guard 1); any other
      ////  operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_rate>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_integral<std::decay_t<T_n>>::value || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
            constexpr bool ex14_n_is_a_number = std::is_integral<std::decay_t<T_n>>::value;
            const bool n_persists = [&]() -> bool {
                  if constexpr (ex14_n_is_a_number) {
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
                        if constexpr (ex14_n_is_a_number) {
                              return nullptr;
                        } else {
                              return n.data();
                        }
                  }();
                  const int n_sc = [&]() -> int {
                        if constexpr (ex14_n_is_a_number) {
                              return static_cast<int>(n);
                        } else {
                              return 0;
                        }
                  }();
                  double P = 1.0;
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
                                                             //// (stock's Pi = gamma_q(n_val + 1.0, lambda_val), P = prod(Pi), row after row)
                                                             for (long k = 0; k < c; k++) {
                                                                   const double n_dbl = static_cast<double>(n_ptr != nullptr ? n_ptr[b + k] : n_sc);
                                                                   P *= stan::math::gamma_q(n_dbl + 1.0, vals[k]);
                                                             }
                                                       })) {
                        //// (guard 3: Stan's check: lambda nonnegative)
                        if (has_bad_lambda) stan::math::check_nonnegative(function, "Rate parameter", first_bad_lambda);
                        //// (stock: any n below 0 returns ops_partials.build(0.0), every partial 0)
                        if (an_n_below_0) return stan::math::var(0.0);
                        return stan::math::var(new node_of_streamed_poisson_cdf(P, held_place, R, stream_chunk, n_ptr, n_sc));
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_rate>());
      //// (the counts, read in place; operand 0: lambda)
      stan::scalar_seq_view<T_n> n_vec(n);
      operand_run_by_chunks o[1] = {operand_of(lambda, R)};
      operand_run_by_chunks& lambda_o = o[0];
      constexpr bool lambda_has_vars = !stan::is_constant_all<T_rate>::value;
      double P = 1.0;
      bool every_row_checks = true;
      bool a_count_below_0 = false;
      //// (Stan's own Eigen body of poisson_cdf on each chunk, term for term: Pi = gamma_q(n_val + 1, lambda_val), the
      ////  chunk's prod(Pi) into P (Stan's Pi itself when both operands are scalars), the partials -exp(-lambda_val)
      ////  pow(lambda_val, n_val) / (tgamma(n_val + 1) Pi) without their factor P; Pi held in the one workspace of the
      ////  chunks, taken once and reused for every chunk. The chunk's counts are mapped where they are (integer data,
      ////  nothing stored), a single count is its number. Once a row fails Stan's check or a count is below 0, the
      ////  result is Stan's throw or Stan's 0, so the maths of that chunk and of the chunks after it is not made (gamma_q
      ////  would throw its own message there); the checks still read every chunk)
      workspace_of_a_chunk w_Pi;
      //// (cut CF1pc, cdb946f3's 11:4x: a one-number lambda takes stock's broadcast sum of -exp(-lambda) pow(lambda, n) /
      ////  (tgamma(n + 1) Pi) * P, with P inside each element, in a second pass once P is known; the rows' Pi kept in R
      ////  numbers of the evaluation for it, so gamma_q is not run again)
      const bool lambda_is_one_number = lambda_has_vars && lambda_o.is_a_column == false;
      double* const Pi_of_the_rows = lambda_is_one_number ? ::nico::auto_chunking::numbers_of_the_evaluation(R) : nullptr;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(lambda_o, lambda, s, c);
            const auto lambda_val = values_of_the_chunk(lambda_o, lambda, s, c);
            const auto n_val = [&]() {
                  if constexpr (std::is_integral<std::decay_t<T_n>>::value) {
                        return static_cast<double>(n);
                  } else {
                        return Eigen::Map<const Eigen::Array<int, -1, 1>>(n.data() + s, c).template cast<double>();
                  }
            }();
            //// (Stan's check: lambda nonnegative (not NaN); Stan's any(n < 0))
            every_row_checks = every_row_checks && every_one_of(lambda_val >= 0.0);
            a_count_below_0 = a_count_below_0 || any_one_of(n_val < 0.0);
            if (!every_row_checks || a_count_below_0) continue;
            const auto Pi = w_Pi.hold([&]() {
                  constexpr bool n_is_a_number = std::is_arithmetic<std::decay_t<decltype(n_val)>>::value;
                  constexpr bool lambda_is_a_number = std::is_arithmetic<std::decay_t<decltype(lambda_val)>>::value;
                  if constexpr (n_is_a_number && lambda_is_a_number) {
                        return stan::math::gamma_q(static_cast<double>(n_val) + 1.0, static_cast<double>(lambda_val));
                  } else if constexpr (lambda_is_a_number) {
                        const double lambda_number = static_cast<double>(lambda_val);
                        return (n_val + 1.0).unaryExpr([lambda_number](const double a) { return stan::math::gamma_q(a, lambda_number); });
                  } else if constexpr (n_is_a_number) {
                        const double a_number = static_cast<double>(n_val) + 1.0;
                        return lambda_val.unaryExpr([a_number](const double x) { return stan::math::gamma_q(a_number, x); });
                  } else {
                        return (n_val + 1.0).binaryExpr(lambda_val, [](const double a, const double x) { return stan::math::gamma_q(a, x); });
                  }
            }(), c);
            if constexpr (std::is_arithmetic<std::decay_t<decltype(Pi)>>::value) {
                  P *= Pi;
            } else {
                  P *= Pi.prod();
            }
            if constexpr (lambda_has_vars) {
                  //// (cut CF1pc: a column of lambda takes its partial here, its factor P put on in the reverse as stock's
                  ////  element q_i * P; a one-number lambda keeps the chunk's Pi for the second pass below)
                  if (lambda_is_one_number) {
                        if constexpr (std::is_arithmetic<std::decay_t<decltype(Pi)>>::value) {
                              for (long i = 0; i < c; i++) Pi_of_the_rows[s + i] = Pi;
                        } else {
                              Eigen::Map<Eigen::Array<double, -1, 1>>(Pi_of_the_rows + s, c) = Pi;
                        }
                  } else {
                        const auto pow_lambda_n = [&]() {
                              constexpr bool lambda_is_a_number = std::is_arithmetic<std::decay_t<decltype(lambda_val)>>::value;
                              constexpr bool n_is_a_number = std::is_arithmetic<std::decay_t<decltype(n_val)>>::value;
                              if constexpr (lambda_is_a_number && n_is_a_number) {
                                    return std::pow(static_cast<double>(lambda_val), static_cast<double>(n_val));
                              } else if constexpr (n_is_a_number) {
                                    const double p = static_cast<double>(n_val);
                                    return lambda_val.unaryExpr([p](const double x) { return std::pow(x, p); });
                              } else if constexpr (lambda_is_a_number) {
                                    const double base = static_cast<double>(lambda_val);
                                    return n_val.unaryExpr([base](const double x) { return std::pow(base, x); });
                              } else {
                                    return lambda_val.binaryExpr(n_val, [](const double x, const double p) { return std::pow(x, p); });
                              }
                        }();
                        const auto tgamma_n_plus_1 = [&]() {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(n_val)>>::value) {
                                    return stan::math::tgamma(static_cast<double>(n_val) + 1.0);
                              } else {
                                    return (n_val + 1.0).unaryExpr([](const double x) { return stan::math::tgamma(x); });
                              }
                        }();
                        take_the_partials_of_the_chunk(lambda_o, s, c,
                                                       -exp_of(-lambda_val) * pow_lambda_n / (tgamma_n_plus_1 * Pi));
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            for (long i = s; i < s + c; i++) {
                  const int n_i = n_vec[i];
                  const double lambda_i = lambda_o.value(i);
                  //// (Stan's check: lambda nonnegative)
                  const bool row_checks = !std::isnan(lambda_i) && lambda_i >= 0;
                  every_row_checks = every_row_checks && row_checks;
                  if (!row_checks) continue;
                  if (n_i < 0) {
                        a_count_below_0 = true;
                        continue;
                  }
                  const double n_dbl = static_cast<double>(n_i);
                  //// (Stan's own values, row n)
                  const double Pi = stan::math::gamma_q(n_dbl + 1.0, lambda_i);
                  P *= Pi;
                  //// (Stan's partial, row n, before its multiplication by P)
                  if constexpr (lambda_has_vars) {
                        lambda_o.take_the_partial(i, -std::exp(-lambda_i) * std::pow(lambda_i, n_dbl)
                                                         / (stan::math::tgamma(n_dbl + 1.0) * Pi));
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own check on the whole operand throws Stan's message)
            stan::math::check_nonnegative(function, "Rate parameter", stan::math::value_of(lambda));
      }
      if (a_count_below_0) {
            return stan::math::var(0.0);
      }
      //// (Stan's multiplication of every partial by P: a column's partials chunk by chunk in the store, a scalar's sum
      ////  once)
      if (lambda_o.has_vars) {
            if (lambda_o.is_a_column) {
                  //// (now the factor of its partials, applied in the reverse; no second pass over the store)
                  lambda_o.factor_of_the_partials *= P;
                  // for (long s = 0; s < R; s += rows_of_a_chunk) {
                  //       const long e = std::min(R, s + rows_of_a_chunk);
                  //       for (long i = s; i < e; i++) lambda_o.partials[i] *= P;
                  // }
            } else {
                  //// (cut CF1pc: stock's element with P inside, -exp(-lambda) pow(lambda, n) / (tgamma(n + 1) Pi) * P,
                  ////  summed as stock's broadcast, a chunk at a time on the store's Pi; the multiply of the sum before,
                  ////  kept)
                  // lambda_o.partial_of_the_scalar *= P;
                  if constexpr (lambda_has_vars) {
                        for (long s = 0; s < R; s += rows_of_a_chunk) {
                              const long c = std::min(R - s, rows_of_a_chunk);
                              fill_the_rows_of(lambda_o, lambda, s, c);
                              const auto lambda_val = values_of_the_chunk(lambda_o, lambda, s, c);
                              const auto n_val = [&]() {
                                    if constexpr (std::is_integral<std::decay_t<T_n>>::value) {
                                          return static_cast<double>(n);
                                    } else {
                                          return Eigen::Map<const Eigen::Array<int, -1, 1>>(n.data() + s, c).template cast<double>();
                                    }
                              }();
                              const Eigen::Map<const Eigen::Array<double, -1, 1>> Pi(Pi_of_the_rows + s, c);
                              const auto pow_lambda_n = [&]() {
                                    constexpr bool lambda_is_a_number = std::is_arithmetic<std::decay_t<decltype(lambda_val)>>::value;
                                    constexpr bool n_is_a_number = std::is_arithmetic<std::decay_t<decltype(n_val)>>::value;
                                    if constexpr (lambda_is_a_number && n_is_a_number) {
                                          return std::pow(static_cast<double>(lambda_val), static_cast<double>(n_val));
                                    } else if constexpr (n_is_a_number) {
                                          const double p = static_cast<double>(n_val);
                                          return lambda_val.unaryExpr([p](const double x) { return std::pow(x, p); });
                                    } else if constexpr (lambda_is_a_number) {
                                          const double base = static_cast<double>(lambda_val);
                                          return n_val.unaryExpr([base](const double x) { return std::pow(base, x); });
                                    } else {
                                          return lambda_val.binaryExpr(n_val, [](const double x, const double p) { return std::pow(x, p); });
                                    }
                              }();
                              const auto tgamma_n_plus_1 = [&]() {
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(n_val)>>::value) {
                                          return stan::math::tgamma(static_cast<double>(n_val) + 1.0);
                                    } else {
                                          return (n_val + 1.0).unaryExpr([](const double x) { return stan::math::tgamma(x); });
                                    }
                              }();
                              lambda_o.partial_of_the_scalar
                                  += sum_of_the_chunk(-exp_of(-lambda_val) * pow_lambda_n / (tgamma_n_plus_1 * Pi) * P, c);
                        }
                  }
            }
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
