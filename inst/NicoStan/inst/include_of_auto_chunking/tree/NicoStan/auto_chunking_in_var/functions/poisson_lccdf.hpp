#pragma once
//// poisson_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/poisson_lccdf.hpp, term for term and in its order (log_Pi =
//// log(gamma_p(n + 1, lambda)), P = sum(log_Pi), the partials exp(n log(lambda) - lambda - lgamma(n + 1) - log_Pi)),
//// written into the store of the evaluation made once instead of the containers Stan makes. The counts are read in
//// place (a number or a std::vector<int>); lambda is the one operand of the helper. A row out of Stan's bounds is not
//// computed; Stan's own check throws Stan's message after the rows. A count below 0 gives Stan's constant 0. The one
//// node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_n, typename T_rate>
stan::return_type_t<T_rate> poisson_lccdf_by_chunks(const T_n& n,
                                                    const T_rate& lambda) {

      static constexpr const char* function = "poisson_lccdf";
      NICO_AGENT_2_ENTERED(function);
      stan::math::check_consistent_sizes(function, "Random variable", n, "Rate parameter", lambda);
      const long R = static_cast<long>(stan::math::max_size(n, lambda));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_rate>());
      //// (the counts, read in place; operand 0: lambda)
      stan::scalar_seq_view<T_n> n_vec(n);
      operand_run_by_chunks o[1] = {operand_of(lambda, R)};
      operand_run_by_chunks& lambda_o = o[0];
      constexpr bool lambda_has_vars = !stan::is_constant_all<T_rate>::value;
      double P = 0.0;
      bool every_row_checks = true;
      bool a_count_below_0 = false;
      //// (Stan's own Eigen body of poisson_lccdf on each chunk, term for term: log_Pi = log(gamma_p(n + 1, lambda)),
      ////  P = sum(log_Pi), the partials exp(n log(lambda) - lambda - lgamma(n + 1) - log_Pi); log_Pi held in the one
      ////  workspace of the chunks, taken once and reused for every chunk. Stan's gamma_p and lgamma are its scalar
      ////  functions on each element, as Stan's vectorised calls run them; the counts are read in place as numbers. A
      ////  chunk after a failed check or a count below 0 takes no maths, as Stan throws or returns before its maths)
      const auto counts_of_the_chunk = [&](const long s, const long c) {
            if constexpr (stan::is_stan_scalar<std::decay_t<T_n>>::value) {
                  (void)s;
                  (void)c;
                  return static_cast<double>(n);
            } else {
                  using integer_of_n = std::decay_t<decltype(*n.data())>;
                  return Eigen::Map<const Eigen::Array<integer_of_n, -1, 1>>(n.data() + s, c).template cast<double>();
            }
      };
      const auto gamma_p_of = [](const auto& a, const auto& z) {
            constexpr bool a_is_a_number = std::is_arithmetic<std::decay_t<decltype(a)>>::value;
            constexpr bool z_is_a_number = std::is_arithmetic<std::decay_t<decltype(z)>>::value;
            if constexpr (a_is_a_number && z_is_a_number) {
                  return stan::math::gamma_p(static_cast<double>(a), static_cast<double>(z));
            } else if constexpr (a_is_a_number) {
                  const double a_dbl = static_cast<double>(a);
                  return z.unaryExpr([a_dbl](const double x) { return stan::math::gamma_p(a_dbl, x); });
            } else if constexpr (z_is_a_number) {
                  const double z_dbl = static_cast<double>(z);
                  return a.unaryExpr([z_dbl](const double x) { return stan::math::gamma_p(x, z_dbl); });
            } else {
                  return a.binaryExpr(z, [](const double x, const double y) { return stan::math::gamma_p(x, y); });
            }
      };
      const auto lgamma_of = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return stan::math::lgamma(static_cast<double>(e));
            } else {
                  return e.unaryExpr([](const double x) { return stan::math::lgamma(x); });
            }
      };
      workspace_of_a_chunk w_log_Pi;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(lambda_o, lambda, s, c);
            const auto n_val = counts_of_the_chunk(s, c);
            const auto lambda_val = values_of_the_chunk(lambda_o, lambda, s, c);
            //// (Stan's check: lambda nonnegative)
            every_row_checks = every_row_checks && every_one_of(lambda_val >= 0.0);
            a_count_below_0 = a_count_below_0 || any_one_of(n_val < 0.0);
            if (!every_row_checks || a_count_below_0) continue;
            //// (Stan's own values and partials of the chunk)
            const auto log_Pi = w_log_Pi.hold(log_of(gamma_p_of(n_val + 1.0, lambda_val)), c);
            P += sum_of_the_chunk(log_Pi, c);
            if constexpr (lambda_has_vars) {
                  take_the_partials_of_the_chunk(
                      lambda_o, s, c, exp_of(n_val * log_of(lambda_val) - lambda_val - lgamma_of(n_val + 1.0) - log_Pi));
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(lambda_o, lambda, s, c);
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
                  const double log_Pi = std::log(stan::math::gamma_p(n_dbl + 1.0, lambda_i));
                  P += log_Pi;
                  //// (Stan's partial, row n)
                  if constexpr (lambda_has_vars) {
                        lambda_o.take_the_partial(i, std::exp(n_dbl * std::log(lambda_i) - lambda_i
                                                              - stan::math::lgamma(n_dbl + 1.0) - log_Pi));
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
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
