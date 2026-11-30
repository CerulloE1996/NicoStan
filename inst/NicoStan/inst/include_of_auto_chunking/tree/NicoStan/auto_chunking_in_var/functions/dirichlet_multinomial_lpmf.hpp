#pragma once
//// dirichlet_multinomial_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/dirichlet_multinomial_lpmf.hpp, term for term and in its order,
//// written into the store of the evaluation made once instead of the containers Stan makes. Stan's body needs the two
//// sums n_sum = sum(ns) and a_sum = sum(alpha) before its partials, so the rows run twice, chunk by chunk: the first
//// pass checks each chunk and adds the two sums; the second runs Stan's own Eigen expressions on the chunk's view of
//// alpha (values_of_the_chunk): select(ns > 0, log(ns), 0), select(ns > 0, lbeta(alpha, ns), 0) and the partials
//// select(ns > 0, digamma(alpha + ns) - digamma(alpha), 0) + digamma(a_sum) - digamma(a_sum + n_sum). The integer
//// data ns is read in place, never stored. The one node's reverse adds the adjoint times the partials chunk by chunk.
//// Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_prior_size>
stan::return_type_t<T_prior_size> dirichlet_multinomial_lpmf_by_chunks(const std::vector<int>& ns,
                                                                       const T_prior_size& alpha) {

      using stan::math::digamma;
      using stan::math::include_summand;
      using stan::math::lbeta;
      static const char* function = "dirichlet_multinomial_lpmf";
      stan::math::check_size_match(function, "Size of number of trials variable", ns.size(),
                                   "rows of prior size parameter", alpha.rows());
      const long R = static_cast<long>(ns.size());
      constexpr long bytes_of_a_row = bytes_of_a_row_of<std::vector<int>>() + bytes_of_a_row_of<T_prior_size>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operand 0: alpha; ns is integer data, read in place)
      operand_run_by_chunks o[1] = {operand_of(alpha, R)};
      operand_run_by_chunks& alpha_o = o[0];
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_prior_size>::value;
      using counts_of_a_chunk = Eigen::Map<const Eigen::Array<int, -1, 1>>;
      //// (pass 1: Stan's checks (ns nonnegative; alpha positive finite) and its two sums, n_sum = sum(ns) and
      ////  a_sum = sum(alpha_val))
      bool every_count_checks = true;
      bool every_alpha_checks = true;
      constexpr double infinity = std::numeric_limits<double>::infinity();
      int n_sum = 0;
      double a_sum = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(alpha_o, alpha, s, m);
            const counts_of_a_chunk ns_c(ns.data() + s, m);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, m);
            every_count_checks = every_count_checks && every_one_of(ns_c >= 0);
            every_alpha_checks = every_alpha_checks && every_one_of((alpha_val > 0.0) && (alpha_val < infinity));
            n_sum += ns_c.sum();
            a_sum += alpha_val.sum();
      }
      if (!every_count_checks) {
            //// (a count out of bounds: Stan's own check on the whole counts throws Stan's message)
            stan::math::check_nonnegative(function, "Number of trials variable", ns);
      }
      if (!every_alpha_checks) {
            stan::math::check_positive_finite(function, "Prior size parameter", stan::math::value_of(alpha));
      }
      if constexpr (!include_summand<propto, T_prior_size>::value) {
            return 0.0;
      }
      if (n_sum == 0) {
            return 0.0;
      }
      //// (pass 2: Stan's sums of the selects of log(ns) and lbeta(alpha, ns), and the partials of alpha)
      const double dig_diff = alpha_has_vars ? (digamma(a_sum) - digamma(a_sum + n_sum)) : 0.0;
      double sum_log_ns = 0.0;
      double sum_lbeta = 0.0;
      workspace_of_a_chunk w_ns_array;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            const counts_of_a_chunk ns_c(ns.data() + s, m);
            //// (Stan's ns_array, the counts as numbers ("otherwise Eigen's array log truncates"))
            const auto ns_array = w_ns_array.hold(ns_c.template cast<double>(), m);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, m);
            if constexpr (include_summand<propto>::value) {
                  //// (cut SQ1 b: stock's Eigen member select (:84) has no packets, one sequential redux through every chunk)
                  add_the_sum_of_the_chunk(sum_log_ns, (ns_array > 0).select(ns_array.log(), 0.0), m);
            }
            //// (Stan's lbeta(alpha_val, ns_array) and digamma(...) of arrays are apply_scalar_binary / apply_scalar_unary:
            ////  the scalar lbeta and digamma on each element; on a chunk they are those same scalar functions through
            ////  Eigen's binaryExpr / unaryExpr, so the containers' own route (whose stop fires above min(50,
            ////  chunk_size)) is never called)
            const auto lbeta_of = [](const double a, const double b) { return lbeta(a, b); };
            const auto digamma_of = [](const double a) { return digamma(a); };
            add_the_sum_of_the_chunk(sum_lbeta, (ns_array > 0).select(alpha_val.binaryExpr(ns_array, lbeta_of), 0.0), m);
            if constexpr (alpha_has_vars) {
                  take_the_partials_of_the_chunk(
                      alpha_o, s, m,
                      (ns_array > 0).select((alpha_val + ns_array).unaryExpr(digamma_of) - alpha_val.unaryExpr(digamma_of),
                                            0.0)
                          + dig_diff);
            }
      }
      //// (Stan's lp, in its order: log(n_sum) - sum(select(log(ns))), then + lbeta(a_sum, n_sum) - sum(select(lbeta)))
      double lp = 0.0;
      if constexpr (include_summand<propto>::value) {
            lp += std::log(static_cast<double>(n_sum)) - sum_log_ns;
      }
      lp += lbeta(a_sum, static_cast<double>(n_sum)) - sum_lbeta;
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(lp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
