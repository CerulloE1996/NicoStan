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

//// (a function of two numbers on a chunk, as Stan's apply_scalar_binary runs it: f on each pair of elements, a number
////  paired with every element; two numbers give f's number)
template <typename F, typename A, typename B>
inline auto pair_by_pair_of_poisson_cdf(const F& f,
                                        const A& a,
                                        const B& b) {

      constexpr bool a_is_a_number = std::is_arithmetic<std::decay_t<A>>::value;
      constexpr bool b_is_a_number = std::is_arithmetic<std::decay_t<B>>::value;
      if constexpr (a_is_a_number && b_is_a_number) {
            return f(static_cast<double>(a), static_cast<double>(b));
      } else if constexpr (b_is_a_number) {
            const double b_number = static_cast<double>(b);
            return a.unaryExpr([f, b_number](const double x) { return f(x, b_number); });
      } else if constexpr (a_is_a_number) {
            const double a_number = static_cast<double>(a);
            return b.unaryExpr([f, a_number](const double x) { return f(a_number, x); });
      } else {
            return a.binaryExpr(b, f);
      }

}
//// (a function of one number on a chunk, as Stan's apply_scalar_unary runs it: f on each element; a number gives f's
////  number)
template <typename F, typename E>
inline auto each_of_poisson_cdf(const F& f,
                                const E& e) {

      if constexpr (std::is_arithmetic<std::decay_t<E>>::value) {
            return f(static_cast<double>(e));
      } else {
            return e.unaryExpr(f);
      }

}

template <typename T_n, typename T_rate>
stan::return_type_t<T_rate> poisson_cdf_by_chunks(const T_n& n,
                                                  const T_rate& lambda) {

      static constexpr const char* function = "poisson_cdf";
      NICO_AGENT_2_ENTERED(function);
      stan::math::check_consistent_sizes(function, "Random variable", n, "Rate parameter", lambda);
      const long R = static_cast<long>(stan::math::max_size(n, lambda));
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
      const auto n_val_of_the_chunk = [&n](const long s, const long c) {
            if constexpr (std::is_integral<std::decay_t<T_n>>::value) {
                  (void)s;
                  (void)c;
                  return static_cast<double>(n);
            } else {
                  return Eigen::Map<const Eigen::Array<int, -1, 1>>(n.data() + s, c).template cast<double>();
            }
      };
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
            const auto n_val = n_val_of_the_chunk(s, c);
            //// (Stan's check: lambda nonnegative (not NaN); Stan's any(n < 0))
            every_row_checks = every_row_checks && every_one_of(lambda_val >= 0.0);
            a_count_below_0 = a_count_below_0 || any_one_of(n_val < 0.0);
            if (!every_row_checks || a_count_below_0) continue;
            const auto Pi = w_Pi.hold(
                pair_by_pair_of_poisson_cdf([](const double a, const double x) { return stan::math::gamma_q(a, x); },
                                            n_val + 1.0, lambda_val),
                c);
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
                        const auto pow_lambda_n
                            = pair_by_pair_of_poisson_cdf([](const double x, const double p) { return std::pow(x, p); },
                                                          lambda_val, n_val);
                        const auto tgamma_n_plus_1
                            = each_of_poisson_cdf([](const double x) { return stan::math::tgamma(x); }, n_val + 1.0);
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
                              const auto n_val = n_val_of_the_chunk(s, c);
                              const Eigen::Map<const Eigen::Array<double, -1, 1>> Pi(Pi_of_the_rows + s, c);
                              const auto pow_lambda_n
                                  = pair_by_pair_of_poisson_cdf([](const double x, const double p) { return std::pow(x, p); },
                                                                lambda_val, n_val);
                              const auto tgamma_n_plus_1
                                  = each_of_poisson_cdf([](const double x) { return stan::math::tgamma(x); }, n_val + 1.0);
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
