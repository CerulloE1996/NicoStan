#pragma once
//// poisson_log_glm_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/poisson_log_glm_lpmf.hpp, in its order (theta = x beta + alpha;
//// theta_derivative = y - exp(theta); logp = - sum(lgamma(y + 1)) + sum(y theta - exp(theta)); the partials of beta
//// x' theta_derivative, of alpha theta_derivative (its sum for a scalar alpha); Stan's finite checks when the sum of
//// theta_derivative is not finite). The chunk's theta, then its theta_derivative, are in ONE chunk-sized store taken
//// once before the chunk loop (x.middleRows(s, c) beta into it, Eigen's own product, nothing made); beta's partials
//// are added chunk by chunk (x.middleRows(s, c)' times the chunk's theta_derivative) into beta's store of the
//// evaluation. The counts are read in place (a number or a std::vector<int>); x is read in place (data). The operands
//// of the one helper are alpha (N rows) and beta (K rows): one node of the helper for each when both are columns of
//// vars (the helper's node reads its operands over one length), else one node. Nothing bigger than
//// min(50, chunk_size) is made. (This replaces the fixed 32-row block of the header.)
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (matrix_read_in_place, the test of x at the entry, is in declarations_of_agent_2_of_autochunking_2.hpp)
template <bool propto, typename T_y, typename T_x, typename T_alpha, typename T_beta>
stan::return_type_t<T_x, T_alpha, T_beta> poisson_log_glm_lpmf_by_chunks(const T_y& y,
                                                                         const T_x& x,
                                                                         const T_alpha& alpha,
                                                                         const T_beta& beta) {

      using stan::math::include_summand;
      static constexpr const char* function = "poisson_log_glm_lpmf";
      NICO_AGENT_2_ENTERED(function);
      const long N = static_cast<long>(x.rows());
      const long K = static_cast<long>(x.cols());
      //// (Stan's checks before the rows, in Stan's order)
      stan::math::check_consistent_size(function, "Vector of dependent variables", y, N);
      stan::math::check_consistent_size(function, "Weight vector", beta, K);
      stan::math::check_consistent_size(function, "Vector of intercepts", alpha, N);
      stan::math::check_nonnegative(function, "Vector of dependent variables", y);
      //// (cut CC5: rows of x, K numbers each, so the calculator's elements of one chunk over K, as CC1; a chunk list
      ////  given for N keeps its own boundaries)
      //// (cut MW2-1: size the GLM chunk loop via the calculator so bytes_of_one_chunk governs it uniformly)
      constexpr long bytes_of_y = stan::is_stan_scalar<std::decay_t<T_y>>::value ? 0L : 4L;
      const long bytes_of_a_row = 8L * std::max(1L, K) + bytes_of_a_row_of<T_alpha>() + bytes_of_y;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(N, bytes_of_a_row);
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_alpha>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_beta>::value;
      constexpr bool y_is_a_column = !stan::is_stan_scalar<std::decay_t<T_y>>::value;
      //// (the counts, read in place; the operands alpha (N rows) and beta (K rows))
      stan::scalar_seq_view<T_y> y_vec(y);
      operand_run_by_chunks alpha_and_beta[2] = {operand_of(alpha, N), operand_of(beta, K)};
      operand_run_by_chunks& alpha_o = alpha_and_beta[0];
      operand_run_by_chunks& beta_o = alpha_and_beta[1];
      fill_the_rows_of(beta_o, beta, 0, K);
      //// (beta's numbers in one place for Eigen's product, and its partials from 0, both taken once)
      double* beta_numbers = ::nico::auto_chunking::numbers_of_the_evaluation(K);
      for (long k = 0; k < K; k++) beta_numbers[k] = beta_o.value(k);
      if constexpr (beta_has_vars) {
            for (long k = 0; k < K; k++) beta_o.partials[k] = 0.0;
      }
      const Eigen::Map<const Eigen::Matrix<double, -1, 1>> beta_vector(beta_numbers, K);
      //// (the ONE chunk-sized store: the chunk's theta, then its theta_derivative)
      double* store_of_a_chunk = ::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk);
      double sum_of_lgamma = 0.0;
      double sum_of_y_theta_less_exp_theta = 0.0;
      double theta_derivative_sum = 0.0;
      //// (Stan's own Eigen body on each chunk, term for term: theta += alpha, exp(theta) held in the one workspace of
      ////  the chunks, sum(lgamma(y + 1)) of a column of counts (Stan's scalar lgamma on each element, as
      ////  apply_scalar_unary runs it), sum(y theta - exp(theta)), theta_derivative = y - exp(theta) written over the
      ////  chunk's theta in its one store, its sum, and alpha's partials theta_derivative; the counts mapped where they
      ////  are, as doubles)
      //// (Pure-A1 single-pass register-resident chunk fusion: x*beta into store_of_a_chunk, then one fused loop over
      ////  0..c-1 computing theta, exp(theta), lgamma(y+1), y*theta - exp(theta), and theta_derivative = y - exp(theta)
      ////  written in place into store_of_a_chunk; zero w_exp_theta buffer, exact Stock sequential reduction order)
      workspace_of_a_chunk w_exp_theta;
      const double y_scalar = y_is_a_column ? 0.0 : static_cast<double>(y_vec[0]);
      for (long s = 0L; s < N; s += rows_of_a_chunk) {
            const long c = std::min(N - s, rows_of_a_chunk);
            fill_the_rows_of(alpha_o, alpha, s, c);
            Eigen::Map<Eigen::Matrix<double, -1, 1>> theta_of_the_chunk(store_of_a_chunk, c);
            theta_of_the_chunk.noalias() = x.middleRows(s, c) * beta_vector;
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, c);
            Eigen::Map<Eigen::Array<double, -1, 1>> theta_arr(store_of_a_chunk, c);
            theta_arr += alpha_val;
            if (w_exp_theta.room < c) {
                  w_exp_theta.place = ::nico::auto_chunking::numbers_of_the_evaluation(c);
                  w_exp_theta.room = c;
            }
            Eigen::Map<Eigen::Array<double, -1, 1>> exp_arr(w_exp_theta.place, c);
            exp_arr = theta_arr.exp();
            if constexpr (y_is_a_column) {
                  const auto y_arr = Eigen::Map<const Eigen::Array<std::decay_t<decltype(*y.data())>, -1, 1>>(y.data() + s, c).template cast<double>();
                  if constexpr (include_summand<propto>::value) {
                        for (long i = 0L; i < c; i += 1L) {
                              sum_of_lgamma += stan::math::lgamma(static_cast<double>(y.data()[s + i]) + 1.0);
                        }
                  }
                  sum_of_y_theta_less_exp_theta += (y_arr * theta_arr - exp_arr).sum();
                  theta_arr = y_arr - exp_arr;
            } else {
                  sum_of_y_theta_less_exp_theta += (y_scalar * theta_arr - exp_arr).sum();
                  theta_arr = y_scalar - exp_arr;
            }
            theta_derivative_sum += theta_arr.sum();
            if constexpr (alpha_has_vars) {
                  take_the_partials_of_the_chunk(alpha_o, s, c, array_of_a_chunk(store_of_a_chunk, c));
            }
            if constexpr (beta_has_vars) {
                  Eigen::Map<Eigen::Matrix<double, -1, 1>> partials_of_beta(beta_o.partials, K);
                  partials_of_beta.noalias() += x.middleRows(s, c).transpose() * theta_of_the_chunk;
            }
      }
      if (!std::isfinite(theta_derivative_sum)) {
            //// (Stan's checks: beta, alpha, then theta, made again chunk by chunk in the one store)
            stan::math::check_finite(function, "Weight vector", stan::math::value_of(beta));
            stan::math::check_finite(function, "Intercept", stan::math::value_of(alpha));
            for (long s = 0; s < N; s += rows_of_a_chunk) {
                  const long c = std::min(N - s, rows_of_a_chunk);
                  Eigen::Map<Eigen::Matrix<double, -1, 1>> theta_of_the_chunk(store_of_a_chunk, c);
                  theta_of_the_chunk.noalias() = x.middleRows(s, c) * beta_vector;
                  for (long i = s; i < s + c; i++) theta_of_the_chunk[i - s] += alpha_o.value(i);
                  stan::math::check_finite(function, "Matrix of independent variables", theta_of_the_chunk);
            }
      }
      //// (Stan's log density, its sums in its order; a scalar count's lgamma once, as Stan takes it)
      double logp = 0.0;
      if constexpr (include_summand<propto>::value) {
            if constexpr (!y_is_a_column) sum_of_lgamma = stan::math::lgamma(static_cast<double>(y_vec[0]) + 1.0);
            logp -= sum_of_lgamma;
      }
      logp += sum_of_y_theta_less_exp_theta;
      if (alpha_o.is_a_column && alpha_o.has_vars && beta_o.has_vars) {
            //// (two columns of different lengths: one node of the helper for each, their values added)
            return stan::math::var(new node_of_a_function_run_by_chunks<1>(logp, &alpha_o, N, rows_of_a_chunk))
                   + stan::math::var(new node_of_a_function_run_by_chunks<1>(
                       0.0, &beta_o, K, ::nico::auto_chunking::chunk_size_of(K)));
      }
      if (alpha_o.is_a_column) {
            return stan::math::var(new node_of_a_function_run_by_chunks<2>(logp, alpha_and_beta, N, rows_of_a_chunk));
      }
      //// (a scalar alpha: beta's K rows carry the node; the scalar's sum is read once)
      operand_run_by_chunks beta_and_alpha[2] = {beta_o, alpha_o};
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(
          logp, beta_and_alpha, K, ::nico::auto_chunking::chunk_size_of(K)));

}

}  // namespace chunked_functions
}  // namespace nico
