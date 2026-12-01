#pragma once
//// multinomial_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/multinomial_lpmf.hpp, term for term (with the constants:
//// lgamma(1 + sum ns) - sum lgamma(ns + 1); with theta: sum multiply_log(ns, theta), the partial of theta_i ns_i /
//// theta_i, as the reverse of Stan's multiply_log(int, var) gives it), its rows the K categories, written into the
//// store of the evaluation made once instead of the K vars Stan makes. The counts ns are read in place as data. The
//// first pass, chunk by chunk, fills the rows and makes Stan's simplex check (its sum and its smallest element); the
//// second runs the value and each row's partial chunk by chunk (the calculator's chunk length); the one node's reverse
//// adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/err/check_simplex.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

//// (agent 095, 25 Nov: the body of before the A1 fix, which wrote its own partials (stock has none), kept unused;
////  never defined, so never compiled. The body run now is below it)
#ifdef NICOSTAN_THE_HAND_PARTIALS_BODY_BEFORE_THE_A1_FIX_OF_25_NOV
namespace nico {
namespace chunked_functions {

template <bool propto, typename T_prob>
stan::return_type_t<T_prob> multinomial_lpmf_by_chunks(const std::vector<int>& ns,
                                                       const T_prob& theta) {

      using stan::math::include_summand;
      static constexpr const char* function = "multinomial_lpmf";
      stan::math::check_size_match(function, "Size of number of trials variable", ns.size(),
                                   "rows of probabilities parameter", theta.rows());
      stan::math::check_nonnegative(function, "Number of trials variable", ns);
      const long R = static_cast<long>(ns.size());
      const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(R);
      //// (operand 0: theta)
      operand_run_by_chunks o[1] = {operand_of(theta, R)};
      operand_run_by_chunks& theta_o = o[0];
      //// (the first pass: the rows filled, the sum and the smallest of theta for Stan's simplex check)
      double sum_of_theta = 0.0;
      bool every_row_checks = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(theta_o, theta, s, c);
            for (long i = s; i < s + c; i++) {
                  const double theta_i = theta_o.value(i);
                  sum_of_theta += theta_i;
                  every_row_checks = every_row_checks && theta_i >= 0;
            }
      }
      if (!every_row_checks || !(std::fabs(1.0 - sum_of_theta) <= stan::math::CONSTRAINT_TOLERANCE)) {
            //// (not a simplex: Stan's own messages of check_simplex, made from the rows where the helper reads them,
            ////  never a whole vector of values)
            static constexpr const char* name = "Probabilities parameter";
            if (!(std::fabs(1.0 - sum_of_theta) <= stan::math::CONSTRAINT_TOLERANCE)) {
                  std::stringstream msg;
                  msg << "is not a valid simplex.";
                  msg.precision(10);
                  msg << " sum(" << name << ") = " << sum_of_theta << ", but should be ";
                  const std::string msg_str(msg.str());
                  stan::math::throw_domain_error(function, name, 1.0, msg_str.c_str());
            }
            for (long i = 0; i < R; i++) {
                  const double theta_i = theta_o.value(i);
                  if (!(theta_i >= 0)) {
                        std::ostringstream msg;
                        msg << "is not a valid simplex. " << name << "[" << i + stan::error_index::value << "]"
                            << " = ";
                        const std::string msg_str(msg.str());
                        stan::math::throw_domain_error(function, name, theta_i, msg_str.c_str(),
                                                       ", but should be greater than or equal to 0");
                  }
            }
      }
      //// (the second pass: Stan's two sums and each row's partial)
      double lp = 0.0;
      if constexpr (include_summand<propto>::value) {
            double sum = 1.0;
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long e = std::min(R, s + rows_of_a_chunk);
                  for (long i = s; i < e; i++) {
                        sum += ns[i];
                        lp -= stan::math::lgamma(ns[i] + 1.0);
                  }
            }
            lp += stan::math::lgamma(sum);
      }
      if constexpr (include_summand<propto, T_prob>::value) {
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long e = std::min(R, s + rows_of_a_chunk);
                  for (long i = s; i < e; i++) {
                        const double theta_i = theta_o.value(i);
                        lp += stan::math::multiply_log(ns[i], theta_i);
                        theta_o.take_the_partial(i, ns[i] / theta_i);
                  }
            }
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(lp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
#endif

//// (agent 095, 25 Nov, A1 fix of #3's scan 21:4x: stock's multinomial_lpmf has no partials of its own; its gradient
////  is Stan's autodiff through multiply_log and the adds of lp. So the body below runs those same Stan calls in
////  stock's order, the rows chunk by chunk, and no partial is written here)
namespace nico {
namespace chunked_functions {

template <bool propto, typename T_prob>
stan::return_type_t<T_prob> multinomial_lpmf_by_chunks(const std::vector<int>& ns,
                                                       const T_prob& theta) {

      using stan::math::include_summand;
      using T_value = stan::value_type_t<T_prob>;
      static constexpr const char* function = "multinomial_lpmf";
      //// (stock prim/prob/multinomial_lpmf.hpp, in its order: the sizes, the counts nonnegative (data, read in place),
      ////  then theta a simplex, chunk by chunk below)
      stan::math::check_size_match(function, "Size of number of trials variable", ns.size(),
                                   "rows of probabilities parameter", theta.rows());
      stan::math::check_nonnegative(function, "Number of trials variable", ns);
      const long R = static_cast<long>(ns.size());
      //// (cut MW2-9: the chunk by the calculator's bytes, theta's row and the int count ns[i]. Before, kept:)
      // const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(R);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_prob>() + 4L);
      //// (theta's vars read chunk by chunk: their nodes in the store of the evaluation, taken once)
      operand_run_by_chunks theta_o = operand_of(theta, R);
#ifdef NICOSTAN_THE_MAIN_TAPE_BODY_OF_AGENT_095_BEFORE_NESTED_AUTODIFF_22_0X
      if (theta_o.reads_the_block) {
            ::nico::auto_chunking::never_run_unchunked(
                "multinomial_lpmf (theta is a read of the nuisance block: it has no vars for Stan's own calls)", R);
      }
      //// (stock's theta_ref.coeff(i), read from theta's store)
      const auto theta_of_the_row = [&](const long i) -> T_value {
            if constexpr (stan::is_var<T_value>::value) {
                  if (theta_o.vars != nullptr) return theta_o.vars[i * theta_o.stride];
                  if (theta_o.of_operand != nullptr) return var_of_an_element_of_an_elementwise(theta_o, i);
                  return stan::math::var(theta_o.nodes[i]);
            } else {
                  return theta_o.value(i);
            }
      };
#endif
      //// (stock's check_simplex(function, "Probabilities parameter", theta_ref), chunk by chunk on the values: the sum
      ////  and every row nonnegative)
      double sum_of_theta = 0.0;
      bool every_row_checks = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(theta_o, theta, s, c);
            for (long i = s; i < s + c; i++) {
                  const double theta_i = theta_o.value(i);
                  sum_of_theta += theta_i;
                  every_row_checks = every_row_checks && theta_i >= 0;
            }
      }
      if (!every_row_checks || !(std::fabs(1.0 - sum_of_theta) <= stan::math::CONSTRAINT_TOLERANCE)) {
            //// (not a simplex: Stan's own messages of check_simplex, made from the rows where the helper reads them,
            ////  never a whole vector of values; the message code of before the A1 fix, unchanged)
            static constexpr const char* name = "Probabilities parameter";
            if (!(std::fabs(1.0 - sum_of_theta) <= stan::math::CONSTRAINT_TOLERANCE)) {
                  std::stringstream msg;
                  msg << "is not a valid simplex.";
                  msg.precision(10);
                  msg << " sum(" << name << ") = " << sum_of_theta << ", but should be ";
                  const std::string msg_str(msg.str());
                  stan::math::throw_domain_error(function, name, 1.0, msg_str.c_str());
            }
            for (long i = 0; i < R; i++) {
                  const double theta_i = theta_o.value(i);
                  if (!(theta_i >= 0)) {
                        std::ostringstream msg;
                        msg << "is not a valid simplex. " << name << "[" << i + stan::error_index::value << "]"
                            << " = ";
                        const std::string msg_str(msg.str());
                        stan::math::throw_domain_error(function, name, theta_i, msg_str.c_str(),
                                                       ", but should be greater than or equal to 0");
                  }
            }
      }
      //// (agent 095, 22:0x, Enzo's words via #2: "Stan's own calls under nested autodiff, with the inside_the_engine
      ////  guard held for the chunk". Stock's counts terms are numbers (lp -= lgamma(n + 1.0); lp += lgamma(sum)); then
      ////  each chunk runs stock's lp += multiply_log(ns[i], theta_i) on fresh vars under nested autodiff, and the
      ////  adjoints Stan's own reverse gives theta_i are copied out of the nested tape as the partials of the one node.
      ////  No partial is derived by hand)
      double value_of_the_counts = 0.0;
      if constexpr (include_summand<propto>::value) {
            double sum = 1.0;
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  for (long i = s; i < s + m; i++) {
                        sum += ns[i];
                        value_of_the_counts -= stan::math::lgamma(ns[i] + 1.0);
                  }
            }
            value_of_the_counts += stan::math::lgamma(sum);
      }
      if constexpr (!include_summand<propto, T_prob>::value) {
            return value_of_the_counts;
      } else if constexpr (!stan::is_var<T_value>::value) {
            double lp_of_numbers = value_of_the_counts;
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  fill_the_rows_of(theta_o, theta, s, m);
                  for (long i = s; i < s + m; i++) lp_of_numbers += stan::math::multiply_log(ns[i], theta_o.value(i));
            }
            return lp_of_numbers;
      } else {
            operand_run_by_chunks o[1] = {theta_o};
            //// (cut ML1: each chunk's nested tape below on numbers. Every node of it has one consumer: the adds' callbacks
            ////  (rev/core/operator_addition.hpp:61-72, avi->adj += vi.adj; bvi->adj += vi.adj) give every term the
            ////  adjoint 1 of the chunk's grad(), and multiply_log of an int and a parameter is multiply_log_dv_vari
            ////  (rev/fun/multiply_log.hpp, bvi->adj += adj * ad / bvi->val). The same numbers in the same order, no node
            ////  made)
            double value = value_of_the_counts;
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  fill_the_rows_of(o[0], theta, s, m);
                  //// (stock's lp_rows from 0, each row's multiply_log(n, theta) added in turn)
                  double lp_of_the_chunk = 0.0;
                  for (long k = 0; k < m; k++) {
                        const double theta_k = o[0].value(s + k);
                        lp_of_the_chunk += stan::math::multiply_log(ns[s + k], theta_k);
                        o[0].take_the_partial(s + k, (1.0 * ns[s + k]) / theta_k);
                  }
                  value += lp_of_the_chunk;
            }
            return stan::math::var(new node_of_a_function_run_by_chunks<1>(value, o, R, rows_of_a_chunk));
#if 0
            //// (each chunk's nested tape of before ML1, kept, never compiled)
            //// (the chunk's inputs on the nested tape: one piece of the store, taken once, reused for every chunk)
            stan::math::var* const theta_of_a_chunk
                = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk));
            double value = value_of_the_counts;
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  fill_the_rows_of(o[0], theta, s, m);
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  for (long k = 0; k < m; k++) new (&theta_of_a_chunk[k]) stan::math::var(o[0].value(s + k));
                  //// (stock: lp += multiply_log(ns[i], theta_ref.coeff(i)))
                  stan::math::var lp_of_the_chunk = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                        stan::math::var lp_rows(0.0);
                        for (long k = 0; k < m; k++) lp_rows += stan::math::multiply_log(ns[s + k], theta_of_a_chunk[k]);
                        return lp_rows;
                  });
                  value += lp_of_the_chunk.val();
                  lp_of_the_chunk.grad();
                  for (long k = 0; k < m; k++) o[0].take_the_partial(s + k, theta_of_a_chunk[k].adj());
            }
            return stan::math::var(new node_of_a_function_run_by_chunks<1>(value, o, R, rows_of_a_chunk));
#endif
      }
#ifdef NICOSTAN_THE_MAIN_TAPE_BODY_OF_AGENT_095_BEFORE_NESTED_AUTODIFF_22_0X
      //// (agent 095's 21:5x body, every chunk's calls on the main tape, kept, never compiled)
      stan::return_type_t<T_prob> lp(0.0);
      if constexpr (include_summand<propto>::value) {
            //// (stock: double sum = 1.0; for (int n : ns) { sum += n; lp -= lgamma(n + 1.0); } lp += lgamma(sum))
            double sum = 1.0;
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  for (long i = s; i < s + m; i++) {
                        const int n = ns[i];
                        sum += n;
                        lp -= stan::math::lgamma(n + 1.0);
                  }
            }
            lp += stan::math::lgamma(sum);
      }
      if constexpr (include_summand<propto, T_prob>::value) {
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  fill_the_rows_of(theta_o, theta, s, m);
                  //// (inside the chunk: every Stan call below runs Stan's own body)
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  //// (stock: lp += multiply_log(ns[i], theta_ref.coeff(i)))
                  for (long i = s; i < s + m; i++) {
                        lp += stan::math::multiply_log(ns[i], theta_of_the_row(i));
                  }
            }
      }
      return lp;
#endif

}

}  // namespace chunked_functions
}  // namespace nico
