#pragma once
//// poisson_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/poisson_lpmf.hpp, term for term and in its order (its three sums:
//// sum(multiply_log(n, lambda)), then - sum(lambda) N / size(lambda), then - sum(lgamma(n + 1)) N / size(n); its
//// partials n / lambda - 1), written into the store of the evaluation made once instead of the containers Stan makes.
//// The counts are read in place (a number or a std::vector<int>); lambda is the one operand of the helper. A row out
//// of Stan's bounds is not computed; Stan's own checks throw Stan's message after the rows. Stan's LOG_ZERO returns
//// (an infinite lambda, or a lambda of 0 with a count not 0) give a constant, as Stan's do. The one node's reverse adds
//// the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_n, typename T_rate>
stan::return_type_t<T_rate> poisson_lpmf_by_chunks(const T_n& n,
                                                   const T_rate& lambda) {

      using stan::math::include_summand;
      static constexpr const char* function = "poisson_lpmf";
      NICO_AGENT_2_ENTERED(function);
      stan::math::check_consistent_sizes(function, "Random variable", n, "Rate parameter", lambda);
      const long R = static_cast<long>(stan::math::max_size(n, lambda));
      //// (cut MW3: the calculator's bytes of a row; before, chunk_size_of(R), kept)
      // const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(R);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_rate>());
      //// (the partials of a column kept in the store of the evaluation (kind 0) while its R of them fit in one chunk's
      ////  bytes; past it, worked out again by the reverse chunk by chunk from Stan's own partial line below (kind 3),
      ////  as inv_gamma_lpdf.hpp:29-44; kind 3 only when its columns of vars outnumber its columns of numbers)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_rate>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_rate>>::value && !stan::is_constant_all<T_rate>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_rate>>::value && stan::is_constant_all<T_rate>::value);
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (the counts, read in place; operand 0: lambda)
      stan::scalar_seq_view<T_n> n_vec(n);
      operand_run_by_chunks o[1] = {operand_of(lambda, R, kind_of_the_partials)};
      operand_run_by_chunks& lambda_o = o[0];
      constexpr bool lambda_has_vars = !stan::is_constant_all<T_rate>::value;
      constexpr bool n_is_a_column = !stan::is_stan_scalar<std::decay_t<T_n>>::value;
      //// (Stan's three sums, kept apart as Stan keeps them)
      double sum_of_multiply_log = 0.0;
      double sum_of_lambda = 0.0;
      double sum_of_lgamma = 0.0;
      bool every_row_checks = true;
      bool an_infinite_lambda = false;
      bool a_lambda_of_0_with_a_count = false;
      //// (Stan's own Eigen body of poisson_lpmf on each chunk, term for term: the sums of multiply_log(n, lambda),
      ////  lambda and lgamma(n + 1), and the partials n / lambda - 1. Stan's multiply_log and lgamma are its scalar
      ////  functions on each element, as Stan's vectorised calls run them; the counts are read in place as numbers. A
      ////  chunk after a failed check or one of Stan's LOG_ZERO returns takes no maths, as Stan throws or returns first)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      constexpr bool lambda_is_a_column = !stan::is_stan_scalar<std::decay_t<T_rate>>::value;
      const auto counts_of_the_chunk = [&](const long s, const long c) {
            if constexpr (!n_is_a_column) {
                  (void)s;
                  (void)c;
                  return static_cast<double>(n);
            } else {
                  using integer_of_n = std::decay_t<decltype(*n.data())>;
                  return Eigen::Map<const Eigen::Array<integer_of_n, -1, 1>>(n.data() + s, c).template cast<double>();
            }
      };
      const auto multiply_log_of = [](const auto& a, const auto& b) {
            constexpr bool a_is_a_number = std::is_arithmetic<std::decay_t<decltype(a)>>::value;
            constexpr bool b_is_a_number = std::is_arithmetic<std::decay_t<decltype(b)>>::value;
            if constexpr (a_is_a_number && b_is_a_number) {
                  return stan::math::multiply_log(static_cast<double>(a), static_cast<double>(b));
            } else if constexpr (a_is_a_number) {
                  const double a_dbl = static_cast<double>(a);
                  return b.unaryExpr([a_dbl](const double x) { return stan::math::multiply_log(a_dbl, x); });
            } else if constexpr (b_is_a_number) {
                  const double b_dbl = static_cast<double>(b);
                  return a.unaryExpr([b_dbl](const double x) { return stan::math::multiply_log(x, b_dbl); });
            } else {
                  return a.binaryExpr(b, [](const double x, const double y) { return stan::math::multiply_log(x, y); });
            }
      };
      const auto lgamma_of = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return stan::math::lgamma(static_cast<double>(e));
            } else {
                  return e.unaryExpr([](const double x) { return stan::math::lgamma(x); });
            }
      };
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(lambda_o, lambda, s, c);
            const auto n_val = counts_of_the_chunk(s, c);
            const auto lambda_val = values_of_the_chunk(lambda_o, lambda, s, c);
            //// (Stan's checks: n and lambda nonnegative)
            every_row_checks = every_row_checks && every_one_of(n_val >= 0.0) && every_one_of(lambda_val >= 0.0);
            if (!every_row_checks) continue;
            //// (Stan's LOG_ZERO returns: an infinite lambda; a lambda of 0 with a count not 0, row by row)
            an_infinite_lambda = an_infinite_lambda || any_one_of(lambda_val == infinity);
            if constexpr (n_is_a_column && lambda_is_a_column) {
                  a_lambda_of_0_with_a_count = a_lambda_of_0_with_a_count || any_one_of((lambda_val == 0.0) && (n_val != 0.0));
            } else {
                  a_lambda_of_0_with_a_count
                      = a_lambda_of_0_with_a_count || (any_one_of(lambda_val == 0.0) && any_one_of(n_val != 0.0));
            }
            if (an_infinite_lambda || a_lambda_of_0_with_a_count) continue;
            //// (cut SQ1: stock's sum(multiply_log(...)) has no packets, one sequential redux through every chunk)
            // sum_of_multiply_log += sum_of_the_chunk(multiply_log_of(n_val, lambda_val), c);
            add_the_sum_of_the_chunk(sum_of_multiply_log, multiply_log_of(n_val, lambda_val), c);
            //// (a column's own elements; a scalar is added once below, as Stan's sum over size(lambda) is)
            if (lambda_o.is_a_column) sum_of_lambda += sum_of_the_chunk(lambda_val, c);
            if constexpr (include_summand<propto>::value && n_is_a_column) {
                  //// (cut SQ1: stock's sum(lgamma(n + 1)) has no packets, one sequential redux through every chunk)
                  // sum_of_lgamma += sum_of_the_chunk(lgamma_of(n_val + 1.0), c);
                  add_the_sum_of_the_chunk(sum_of_lgamma, lgamma_of(n_val + 1.0), c);
            }
            //// (a column of kind 3 takes no partial here: the reverse works it out again, chunk by chunk)
            if constexpr (lambda_has_vars) {
                  if (!(lambda_o.is_a_column && kind_of_the_partials == 3)) {
                        take_the_partials_of_the_chunk(lambda_o, s, c, n_val / lambda_val - 1.0);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(lambda_o, lambda, s, c);
            for (long i = s; i < s + c; i++) {
                  const int n_i = n_vec[i];
                  const double lambda_i = lambda_o.value(i);
                  //// (Stan's checks: n and lambda nonnegative)
                  const bool row_checks = n_i >= 0 && !std::isnan(lambda_i) && lambda_i >= 0;
                  every_row_checks = every_row_checks && row_checks;
                  if (!row_checks) continue;
                  if (std::isinf(lambda_i)) {
                        an_infinite_lambda = true;
                        continue;
                  }
                  if (lambda_i == 0 && n_i != 0) a_lambda_of_0_with_a_count = true;
                  const double n_dbl = static_cast<double>(n_i);
                  sum_of_multiply_log += stan::math::multiply_log(n_dbl, lambda_i);
                  //// (a column's own elements; a scalar is added once below, as Stan's sum over size(lambda) is)
                  if (lambda_o.is_a_column) sum_of_lambda += lambda_i;
                  if constexpr (include_summand<propto>::value && n_is_a_column) {
                        sum_of_lgamma += stan::math::lgamma(n_dbl + 1.0);
                  }
                  if constexpr (lambda_has_vars) {
                        lambda_o.take_the_partial(i, n_dbl / lambda_i - 1.0);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", n);
            stan::math::check_nonnegative(function, "Rate parameter", stan::math::value_of(lambda));
      }
      if (an_infinite_lambda || a_lambda_of_0_with_a_count) {
            return stan::math::var(stan::math::LOG_ZERO);
      }
      const double N = static_cast<double>(R);
      if (!lambda_o.is_a_column) sum_of_lambda = lambda_o.number;
      if constexpr (include_summand<propto>::value && !n_is_a_column) {
            sum_of_lgamma = stan::math::lgamma(static_cast<double>(n_vec[0]) + 1.0);
      }
      //// (Stan's log density, its sums in its order)
      double logp = sum_of_multiply_log;
      if constexpr (include_summand<propto, T_rate>::value) {
            logp -= sum_of_lambda * N / static_cast<double>(stan::math::size(lambda));
      }
      if constexpr (include_summand<propto>::value) {
            logp -= sum_of_lgamma * N / static_cast<double>(stan::math::size(n));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partial of poisson_lpmf, as the chunk loop above takes it: n / lambda - 1; the counts read where
            ////  they are, one pointer and one number captured, nothing else)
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
            const auto partials_of_a_chunk = [n_data, n_one](const operand_run_by_chunks* operands,
                                                              const int k,
                                                              const long s,
                                                              const long m,
                                                              double* partials) {

                  (void)k;
                  const operand_run_by_chunks& lambda_r = operands[0];
                  for (long i = s; i < s + m; i++) {
                        const double n_dbl = static_cast<double>(n_data != nullptr ? n_data[i] : n_one);
                        partials[i - s] = n_dbl / lambda_r.value(i) - 1.0;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<1, decltype(partials_of_a_chunk)>(logp,
                                                                                                            o,
                                                                                                            R,
                                                                                                            rows_of_a_chunk,
                                                                                                            partials_of_a_chunk));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
