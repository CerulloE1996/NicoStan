#pragma once
//// multinomial_logit_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/multinomial_logit_lpmf.hpp, term for term and in its order, on
//// each chunk's view of beta (values_of_the_chunk) and of the counts ns (mapped in place, never stored):
//// lp = lgamma(1 + sum(ns)) - sum(lgamma(1 + ns)) (dropped under propto, as stock), alpha = log_sum_exp(beta), then
//// lp += ns_i * (beta_i - alpha) for every ns_i != 0. Stan's log_sum_exp of the whole column is
//// max + log(sum(exp(beta - max))) (prim/fun/log_sum_exp.hpp): pass 1 runs the max chunk by chunk, pass 2 the sum of
//// exp(beta - max) chunk by chunk, pass 3 the value's terms and the partials. The partial of beta_i is what stock's
//// autodiff gives: ns_i - sum(ns) * exp(beta_i - alpha). The one node's reverse adds the adjoint times the partials
//// chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multinomial_logit_lpmf_declared.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <cmath>
#include <limits>

//// (agent 095, 25 Nov: the body of before the A1 fix, which wrote its own partials (stock has none), kept unused;
////  never defined, so never compiled. The body run now is below it)
#ifdef NICOSTAN_THE_HAND_PARTIALS_BODY_BEFORE_THE_A1_FIX_OF_25_NOV
namespace nico {
namespace chunked_functions {

template <bool propto, typename T_beta>
stan::return_type_t<T_beta> multinomial_logit_lpmf_by_chunks(const std::vector<int>& ns,
                                                             const T_beta& beta) {

      using stan::math::include_summand;
      static constexpr const char* function = "multinomial_logit_lpmf";
      stan::math::check_size_match(function, "Size of number of trials variable", ns.size(),
                                   "rows of log-probabilities parameter", beta.rows());
      const long R = static_cast<long>(beta.size());
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_beta>() + static_cast<long>(sizeof(int));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operand 0: beta; ns is integer data, read in place)
      operand_run_by_chunks o[1] = {operand_of(beta, R)};
      operand_run_by_chunks& beta_o = o[0];
      constexpr bool beta_has_vars = !stan::is_constant_all<T_beta>::value;
      constexpr double infinity = std::numeric_limits<double>::infinity();
      bool every_row_checks = true;
      //// (pass 1: Stan's checks (ns nonnegative, beta finite) and the max of beta, chunk by chunk)
      double max_of_beta = -infinity;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(beta_o, beta, s, m);
            const auto ns_c = Eigen::Map<const Eigen::Array<int, -1, 1>>(ns.data() + s, m);
            const auto beta_val = values_of_the_chunk(beta_o, beta, s, m);
            every_row_checks = every_row_checks && every_one_of(ns_c >= 0)
                               && every_one_of((beta_val > -infinity) && (beta_val < infinity));
            max_of_beta = std::max(max_of_beta, static_cast<double>(beta_val.maxCoeff()));
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Number of trials variable", ns);
            stan::math::check_finite(function, "log-probabilities parameter", stan::math::value_of(beta));
      }
      //// (pass 2: Stan's sum(exp(beta - max)) of log_sum_exp, chunk by chunk; the counts' sums of the lgamma terms)
      double sum_of_exp_of_beta_minus_max = 0.0;
      double sum_of_ns = 0.0;
      double sum_of_lgamma_of_1_plus_ns = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(beta_o, beta, s, m);
            const auto ns_c = Eigen::Map<const Eigen::Array<int, -1, 1>>(ns.data() + s, m);
            const auto beta_val = values_of_the_chunk(beta_o, beta, s, m);
            sum_of_exp_of_beta_minus_max += sum_of_the_chunk(exp_of(beta_val - max_of_beta), m);
            sum_of_ns += sum_of_the_chunk(ns_c.template cast<double>(), m);
            if constexpr (include_summand<propto>::value) {
                  //// (cut SQ1: stock's lgamma(1 + ns).sum() has no packets, one sequential redux through every chunk;
                  ////  before, sum_of_the_chunk, kept)
                  // sum_of_lgamma_of_1_plus_ns += sum_of_the_chunk(
                  //     (1.0 + ns_c.template cast<double>()).unaryExpr([](const double x) { return stan::math::lgamma(x); }),
                  //     m);
                  add_the_sum_of_the_chunk(sum_of_lgamma_of_1_plus_ns,
                                           (1.0 + ns_c.template cast<double>()).unaryExpr([](const double x) { return stan::math::lgamma(x); }),
                                           m);
            }
      }
      //// (Stan's log_sum_exp(beta): max + log(sum(exp(beta - max))))
      const double alpha = max_of_beta + std::log(sum_of_exp_of_beta_minus_max);
      double lp = 0.0;
      if constexpr (include_summand<propto>::value) {
            lp += stan::math::lgamma(1.0 + sum_of_ns) - sum_of_lgamma_of_1_plus_ns;
      }
      //// (pass 3: Stan's lp += ns_i * (beta_i - alpha) for ns_i != 0, and the partials, chunk by chunk)
      workspace_of_a_chunk w_ns_double;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(beta_o, beta, s, m);
            const auto ns_c = Eigen::Map<const Eigen::Array<int, -1, 1>>(ns.data() + s, m);
            const auto beta_val = values_of_the_chunk(beta_o, beta, s, m);
            const auto ns_double = w_ns_double.hold(ns_c.template cast<double>(), m);
            //// (cut SQ1 b: stock's loop (:43-46) adds each ns_i (beta_i - alpha) straight into lp, which holds the lgamma
            ////  terms (:39), skipping ns_i == 0; so each term in turn into lp itself, a skipped one as 0.0, which leaves lp
            ////  as it is)
            // lp += sum_of_the_chunk((ns_c != 0).select(ns_double * (beta_val - alpha), 0.0), m);
            add_the_sum_of_the_chunk(lp, (ns_c != 0).select(ns_double * (beta_val - alpha), 0.0), m);
            if constexpr (beta_has_vars) {
                  //// (cut ML2 step 1: stock's log_sum_exp callback takes (beta.val() - lse).exp() on val(), whose op has
                  ////  no packets (prim/eigen_plugins.h), so std::exp of each element)
                  // take_the_partials_of_the_chunk(beta_o, s, m, ns_double - sum_of_ns * exp_of(beta_val - alpha));
                  take_the_partials_of_the_chunk(beta_o, s, m, ns_double - sum_of_ns * (beta_val - alpha).unaryExpr([](const double v) { return std::exp(v); }));
            }
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(lp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
#endif

//// (agent 095, 25 Nov, A1 fix of #3's scan 21:4x: stock's multinomial_logit_lpmf has no partials of its own; its
////  gradient is Stan's autodiff through log_sum_exp, the subtractions, the products and the adds of lp. So the body
////  below runs those same Stan calls in stock's order, the rows chunk by chunk, and no partial is written here.
////  log_sum_exp of the whole column takes its own chunked route (functions/log_sum_exp.hpp), called outside a chunk)
namespace nico {
namespace chunked_functions {

template <bool propto, typename T_beta>
stan::return_type_t<T_beta> multinomial_logit_lpmf_by_chunks(const std::vector<int>& ns,
                                                             const T_beta& beta) {

      using stan::math::include_summand;
      using T_prob = stan::scalar_type_t<T_beta>;
      static constexpr const char* function = "multinomial_logit_lpmf";
      //// (stock prim/prob/multinomial_logit_lpmf.hpp, in its order: the sizes, the counts nonnegative (data, read in
      ////  place), then beta finite, chunk by chunk below)
      stan::math::check_size_match(function, "Size of number of trials variable", ns.size(),
                                   "rows of log-probabilities parameter", beta.rows());
      stan::math::check_nonnegative(function, "Number of trials variable", ns);
      const long R = static_cast<long>(beta.size());
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_beta>() + static_cast<long>(sizeof(int));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (beta's values read chunk by chunk: their nodes in the store of the evaluation, taken once; a read of the
      ////  nuisance block is read from the block, its partials going back through the one node)
      operand_run_by_chunks beta_o = operand_of(beta, R);
#ifdef NICOSTAN_THE_MAIN_TAPE_BODY_OF_AGENT_095_BEFORE_NESTED_AUTODIFF_22_0X
      if (beta_o.reads_the_block) {
            ::nico::auto_chunking::never_run_unchunked(
                "multinomial_logit_lpmf (beta is a read of the nuisance block: it has no vars for Stan's own calls)", R);
      }
      //// (stock's beta_ref.coeff(i), read from beta's store)
      const auto beta_of_the_row = [&](const long i) -> T_prob {
            if constexpr (stan::is_var<T_prob>::value) {
                  if (beta_o.vars != nullptr) return beta_o.vars[i * beta_o.stride];
                  return stan::math::var(beta_o.nodes[i]);
            } else {
                  return beta_o.value(i);
            }
      };
#endif
      //// (stock: check_finite(function, "log-probabilities parameter", beta_ref), chunk by chunk on the values; a row
      ////  not finite: stock's own check on the whole operand throws stock's message)
      bool every_row_checks = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(beta_o, beta, s, m);
            for (long i = s; i < s + m; i++) {
                  every_row_checks = every_row_checks && std::isfinite(beta_o.value(i));
            }
      }
      if (!every_row_checks) {
            stan::math::check_finite(function, "log-probabilities parameter", stan::math::value_of(beta));
      }
      //// (stock: ns_map = as_array_or_scalar(ns); lp += lgamma(1 + ns_map.sum()) - lgamma(1 + ns_map).sum(), numbers
      ////  only, the two sums chunk by chunk)
      decltype(auto) ns_map = stan::math::as_array_or_scalar(ns);
      double value_of_the_counts = 0.0;
      if constexpr (include_summand<propto>::value) {
            int sum_of_ns = 0;  // (an int, as stock's ns_map.sum())
            double sum_of_lgamma_of_1_plus_ns = 0.0;
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  sum_of_ns += ns_map.segment(s, m).sum();
                  //// (cut SQ1: stock's lgamma(1 + ns_map).sum() has no packets, one sequential redux through every
                  ////  chunk; before, each chunk's .sum() added, kept)
                  // sum_of_lgamma_of_1_plus_ns += stan::math::lgamma(1 + ns_map.segment(s, m)).sum();
                  add_the_sum_of_the_chunk(sum_of_lgamma_of_1_plus_ns, stan::math::lgamma(1 + ns_map.segment(s, m)), m);
            }
            value_of_the_counts = stan::math::lgamma(1 + sum_of_ns) - sum_of_lgamma_of_1_plus_ns;
      }
      //// (agent 095, 22:0x, Enzo's words via #2: "Stan's own calls under nested autodiff, with the inside_the_engine
      ////  guard held for the chunk". alpha = log_sum_exp(beta) is Stan's own call on the main tape, outside a chunk,
      ////  so it takes its own chunked route with its own partials. Then each chunk runs stock's
      ////  lp += ns[i] * (beta_i - alpha) on fresh vars under nested autodiff; the adjoints Stan's own reverse gives
      ////  beta_i and alpha are copied out of the nested tape as the partials of the one node (operands beta and alpha).
      ////  No partial is derived by hand)
      if constexpr (!include_summand<propto, T_prob>::value) {
            return value_of_the_counts;
      } else if constexpr (!stan::is_var<T_prob>::value) {
            const double alpha_of_numbers = stan::math::log_sum_exp(beta);
            double lp_of_numbers = value_of_the_counts;
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  fill_the_rows_of(beta_o, beta, s, m);
                  for (long i = s; i < s + m; i++) {
                        if (ns[i] != 0) lp_of_numbers += ns[i] * (beta_o.value(i) - alpha_of_numbers);
                  }
            }
            return lp_of_numbers;
      } else {
            const stan::math::var alpha = stan::math::log_sum_exp(beta);
            operand_run_by_chunks o[2] = {beta_o, operand_of(alpha, R)};
            //// (cut ML4: each chunk's nested tape below on numbers. Every node of it but alpha has one consumer: the adds
            ////  give each term the adjoint 1 (rev/core/operator_addition.hpp:61-72); n * diff is multiply_vd_vari
            ////  (avi->adj += adj * bd), or diff itself when n == 1 (operator_multiplication.hpp:133-147), so diff's
            ////  adjoint is 1.0 * n; the subtraction (operator_subtraction.hpp:65-76) sends it to beta and its negative to
            ////  alpha, from the chunk's last row back. The same numbers in the same order, no node made)
            {
                  double value = value_of_the_counts;
                  for (long s = 0; s < R; s += rows_of_a_chunk) {
                        const long m = std::min(R - s, rows_of_a_chunk);
                        fill_the_rows_of(o[0], beta, s, m);
                        //// (cut ML3, kept: stock adds each term in turn into lp, which holds the counts)
                        for (long k = 0; k < m; k++) {
                              if (ns[s + k] != 0) value += ns[s + k] * (o[0].value(s + k) - alpha.val());
                        }
                        double adjoint_of_alpha = 0.0;
                        for (long k = m - 1; k >= 0; k--) {
                              if (ns[s + k] != 0) {
                                    const double d = 1.0 * ns[s + k];
                                    o[0].take_the_partial(s + k, d);
                                    adjoint_of_alpha -= d;
                              } else {
                                    o[0].take_the_partial(s + k, 0.0);
                              }
                        }
                        o[1].take_the_partial(0, adjoint_of_alpha);
                  }
                  return stan::math::var(new node_of_a_function_run_by_chunks<2>(value, o, R, rows_of_a_chunk));
            }
#if 0
            //// (each chunk's nested tape of before ML4, kept, never compiled)
            //// (the chunk's inputs on the nested tape: one piece of the store, taken once, reused for every chunk)
            stan::math::var* const beta_of_a_chunk
                = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk));
            double value = value_of_the_counts;
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  fill_the_rows_of(o[0], beta, s, m);
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  const stan::math::var alpha_of_the_chunk(alpha.val());
                  for (long k = 0; k < m; k++) new (&beta_of_a_chunk[k]) stan::math::var(o[0].value(s + k));
                  //// (stock: if (ns[i] != 0) lp += ns[i] * (beta_ref.coeff(i) - alpha))
                  stan::math::var lp_of_the_chunk = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                        stan::math::var lp_rows(0.0);
                        for (long k = 0; k < m; k++) {
                              if (ns[s + k] != 0) lp_rows += ns[s + k] * (beta_of_a_chunk[k] - alpha_of_the_chunk);
                        }
                        return lp_rows;
                  });
                  //// (cut ML3: stock adds each term in turn into lp, which holds the counts (:39, :44-46), so each term in
                  ////  doubles into value in order, the same numbers as stock's autodiff arithmetic; before, the chunk's own
                  ////  total)
                  // value += lp_of_the_chunk.val();
                  for (long k = 0; k < m; k++) {
                        if (ns[s + k] != 0) value += ns[s + k] * (o[0].value(s + k) - alpha.val());
                  }
                  lp_of_the_chunk.grad();
                  for (long k = 0; k < m; k++) o[0].take_the_partial(s + k, beta_of_a_chunk[k].adj());
                  o[1].take_the_partial(0, alpha_of_the_chunk.adj());
            }
            return stan::math::var(new node_of_a_function_run_by_chunks<2>(value, o, R, rows_of_a_chunk));
#endif
      }
#ifdef NICOSTAN_THE_MAIN_TAPE_BODY_OF_AGENT_095_BEFORE_NESTED_AUTODIFF_22_0X
      //// (agent 095's 21:5x body, every chunk's calls on the main tape, kept, never compiled)
      stan::return_type_t<T_prob> lp(value_of_the_counts);
      if constexpr (include_summand<propto, T_prob>::value) {
            //// (stock: T_prob alpha = log_sum_exp(beta_ref); outside a chunk, so it takes its own chunked route)
            const T_prob alpha = stan::math::log_sum_exp(beta);
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  fill_the_rows_of(beta_o, beta, s, m);
                  //// (inside the chunk: every Stan call below runs Stan's own body)
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  //// (stock: if (ns[i] != 0) lp += ns[i] * (beta_ref.coeff(i) - alpha))
                  for (long i = s; i < s + m; i++) {
                        if (ns[i] != 0) {
                              lp += ns[i] * (beta_of_the_row(i) - alpha);
                        }
                  }
            }
      }
      return lp;
#endif

}

}  // namespace chunked_functions
}  // namespace nico
