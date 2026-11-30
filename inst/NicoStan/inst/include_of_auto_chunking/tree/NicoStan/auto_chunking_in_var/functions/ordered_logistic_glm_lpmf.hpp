#pragma once
//// ordered_logistic_glm_lpmf, chunk by chunk (the one density design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/prob/ordered_logistic_glm_lpmf.hpp, term
//// for term (location = x beta; per row the cut above and below its category, cut1 = location - cuts_y1, cut2 =
//// location - cuts_y2; -log1p_exp(cut1), -log1p_exp(-cut2) and log1m_exp(cut1 - cut2) as Stan writes them; the
//// partials d1 and d2; location_derivative = d1 - d2, beta's partial location_derivative x, the cut above taking d2
//// and the cut below minus d1). The chunk's location, then its location_derivative, are in ONE chunk-sized store taken
//// once before the chunk loop (x.middleRows(s, c) beta into it, Eigen's own product, nothing made); beta's partials
//// are added chunk by chunk (x.middleRows(s, c)' times the chunk's location_derivative) into beta's store of the
//// evaluation; the cuts' partials are added row by row into theirs. The categories y and the matrix x are read in
//// place as data. Operands of the helper: beta (K rows) and the cuts (C - 1 rows), one node of the helper for each
//// when both hold vars, their values added (as poisson_log_glm_lpmf does), else one node. Nothing bigger than
//// min(50, chunk_size) is made. (This replaces the fixed 32-row block of the header, a fixed chunk constant.)
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/ordered_logistic_lpmf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stans_checks_on_the_rows_of_an_operand.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/log1m_exp.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_x, typename T_beta, typename T_cuts>
stan::return_type_t<T_x, T_beta, T_cuts> ordered_logistic_glm_lpmf_by_chunks(const T_y& y,
                                                                             const T_x& x,
                                                                             const T_beta& beta,
                                                                             const T_cuts& cuts) {

      static constexpr const char* function = "ordered_logistic_glm_lpmf";
      const long N = static_cast<long>(x.rows());
      const long K = static_cast<long>(x.cols());
      const long C = static_cast<long>(stan::math::size(cuts)) + 1;
      //// (Stan's checks before the rows, in Stan's order: sizes, categories, the cuts ordered and finite at the ends)
      stan::math::check_consistent_size(function, "Vector of dependent variables", y, N);
      stan::math::check_consistent_size(function, "Weight vector", beta, K);
      stan::math::check_bounded(function, "Vector of dependent variables", y, 1, C);
      constexpr bool beta_has_vars = !stan::is_constant_all<T_beta>::value;
      constexpr bool cuts_have_vars = !stan::is_constant_all<T_cuts>::value;
      operand_run_by_chunks cut_o = operand_of(cuts, C - 1);
      fill_the_rows_of(cut_o, cuts, 0, C - 1);
      if constexpr (cuts_have_vars) {
            for (long k = 0; k < C - 1; k++) cut_o.partials[k] = 0.0;
      }
      {
            bool the_cuts_check = true;
            for (long k = 1; k < C - 1; k++) the_cuts_check = the_cuts_check && cut_o.value(k) > cut_o.value(k - 1);
            if (C > 1) {
                  if (C > 2) the_cuts_check = the_cuts_check && std::isfinite(cut_o.value(C - 2));
                  the_cuts_check = the_cuts_check && std::isfinite(cut_o.value(0));
            }
            if (!the_cuts_check) {
                  stan::math::check_ordered(function, "Cut-points", stan::math::value_of(cuts));
                  if (C > 1) {
                        if (C > 2) stan::math::check_finite(function, "Final cut-point", cut_o.value(C - 2));
                        stan::math::check_finite(function, "First cut-point", cut_o.value(0));
                  }
            }
      }
      //// (cut CC5: rows of x, K numbers each, so the calculator's elements of one chunk over K, as CC1; a chunk list
      ////  given for N keeps its own boundaries)
      const long rows_of_a_chunk = ::nico::auto_chunking::first_rows_given_for(N) != nullptr
                                       ? ::nico::auto_chunking::chunk_size_of(N)
                                       : std::max(1L, ::nico::auto_chunking::chunk_size_of(N * std::max(1L, K)) / std::max(1L, K));
      stan::scalar_seq_view<T_y> y_seq(y);
      //// (beta's numbers in one place for Eigen's product, and its partials from 0, both in the store of the
      ////  evaluation)
      operand_run_by_chunks beta_o = operand_of(beta, K);
      fill_the_rows_of(beta_o, beta, 0, K);
      double* const beta_numbers = ::nico::auto_chunking::numbers_of_the_evaluation(K);
      for (long k = 0; k < K; k++) beta_numbers[k] = beta_o.value(k);
      if constexpr (beta_has_vars) {
            for (long k = 0; k < K; k++) beta_o.partials[k] = 0.0;
      }
      const Eigen::Map<const Eigen::Matrix<double, -1, 1>> beta_vector(beta_numbers, K);
      //// (the ONE chunk-sized store: the chunk's location, then its location_derivative)
      double* const store_of_a_chunk = ::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk);
      double logp = 0.0;
      double sum_of_location = 0.0;
      for (long s = 0; s < N; s += rows_of_a_chunk) {
            const long c = std::min(N - s, rows_of_a_chunk);
            Eigen::Map<Eigen::Matrix<double, -1, 1>> location_of_the_chunk(store_of_a_chunk, c);
            //// (Stan's location = x beta)
            location_of_the_chunk.noalias() = x.middleRows(s, c) * beta_vector;
            for (long i = s; i < s + c; i++) {
                  const long y_i = y_seq[i];
                  const double cuts_y1 = y_i != C ? cut_o.value(y_i - 1) : INFINITY;
                  const double cuts_y2 = y_i != 1 ? cut_o.value(y_i - 2) : -INFINITY;
                  const double location_i = location_of_the_chunk[i - s];
                  sum_of_location += location_i;
                  const double cut2 = location_i - cuts_y2;
                  const double cut1 = location_i - cuts_y1;
                  const double m_log_1p_exp_cut1 = (cut1 > 0.0 ? -cut1 : 0.0) - std::log1p(std::exp(-std::fabs(cut1)));
                  const double m_log_1p_exp_m_cut2
                      = (cut2 <= 0.0 ? cut2 : 0.0) - std::log1p(std::exp(-std::fabs(cut2)));
                  if (y_i == 1) {
                        logp += m_log_1p_exp_cut1;
                  } else if (y_i == C) {
                        logp += m_log_1p_exp_m_cut2;
                  } else {
                        logp += m_log_1p_exp_m_cut2 + stan::math::log1m_exp(cut1 - cut2) + m_log_1p_exp_cut1;
                  }
                  const double exp_m_cut1 = std::exp(-cut1);
                  const double exp_m_cut2 = std::exp(-cut2);
                  const double exp_cuts_diff = std::exp(cuts_y2 - cuts_y1);
                  const double d1 = (cut2 > 0 ? exp_m_cut2 / (1 + exp_m_cut2) : 1 / (1 + std::exp(cut2)))
                                    - exp_cuts_diff / (exp_cuts_diff - 1);
                  const double d2 = 1 / (1 - exp_cuts_diff)
                                    - (cut1 > 0 ? exp_m_cut1 / (1 + exp_m_cut1) : 1 / (1 + std::exp(cut1)));
                  location_of_the_chunk[i - s] = d1 - d2;
                  if constexpr (cuts_have_vars) {
                        if (y_i != C) cut_o.partials[y_i - 1] += d2;
                        if (y_i != 1) cut_o.partials[y_i - 2] -= d1;
                  }
            }
            //// (Stan's partial of beta, (location_derivative x)', this chunk's rows)
            if constexpr (beta_has_vars) {
                  Eigen::Map<Eigen::Matrix<double, -1, 1>> partials_of_beta(beta_o.partials, K);
                  partials_of_beta.noalias() += x.middleRows(s, c).transpose() * location_of_the_chunk;
            }
      }
      if (!std::isfinite(sum_of_location)) {
            //// (Stan's checks when the sum of the locations is not finite: beta, then x, Stan's own messages)
            stans_check_on_the_rows(function, "Weight vector", beta_o, K, stans_check_of_a_row::finite);
            stan::math::check_finite(function, "Matrix of independent variables", x);
      }
      return one_value_of_two_lengths(logp, beta_o, K, cut_o, C - 1);

}

}  // namespace chunked_functions
}  // namespace nico
