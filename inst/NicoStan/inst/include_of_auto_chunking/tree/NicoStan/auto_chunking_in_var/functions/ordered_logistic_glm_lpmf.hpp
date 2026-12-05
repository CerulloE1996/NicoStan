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
      //// (cut MW2-2: size the GLM chunk loop via the calculator so bytes_of_one_chunk governs it uniformly)
      constexpr long bytes_of_y = stan::is_stan_scalar<std::decay_t<T_y>>::value ? 0L : 4L;
      const long bytes_of_a_row = 8L * std::max(1L, K) + bytes_of_y + 16L;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(N, bytes_of_a_row);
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
      //// (Batch 15, Pure A1 hoist: cuts_numbers and the C - 2 interior category terms depend only on cuts, never on
      ////  location_i, so compute them once before the N-row loop in numbers_of_the_evaluation)
      double* const cuts_numbers = C > 1 ? ::nico::auto_chunking::numbers_of_the_evaluation(C - 1) : nullptr;
      double* const log1m_exp_cuts = C > 2 ? ::nico::auto_chunking::numbers_of_the_evaluation(C - 1) : nullptr;
      double* const term_d1_cuts = C > 2 ? ::nico::auto_chunking::numbers_of_the_evaluation(C - 1) : nullptr;
      double* const term_d2_cuts = C > 2 ? ::nico::auto_chunking::numbers_of_the_evaluation(C - 1) : nullptr;
      for (long k = 0; k < C - 1; k++) cuts_numbers[k] = cut_o.value(k);
      for (long k = 1; k < C - 1; k++) {
            const double diff = cuts_numbers[k - 1] - cuts_numbers[k];
            const double exp_d = std::exp(diff);
            log1m_exp_cuts[k] = stan::math::log1m_exp(diff);
            term_d1_cuts[k] = exp_d / (exp_d - 1.0);
            term_d2_cuts[k] = 1.0 / (1.0 - exp_d);
      }
      //// (the ONE chunk-sized store: the chunk's location, then its location_derivative)
      double* const store_of_a_chunk = ::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk);
      double* const cut1_buf = C > 1L ? ::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk) : nullptr;
      double* const cut2_buf = C > 1L ? ::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk) : nullptr;
      double* const e1_buf = C > 1L ? ::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk) : nullptr;
      double* const e2_buf = C > 1L ? ::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk) : nullptr;
      double logp = 0.0;
      double sum_of_location = 0.0;
      for (long s = 0L; s < N; s += rows_of_a_chunk) {
            const long c = std::min(N - s, rows_of_a_chunk);
            Eigen::Map<Eigen::Matrix<double, -1, 1>> location_of_the_chunk(store_of_a_chunk, c);
            location_of_the_chunk.noalias() = x.middleRows(s, c) * beta_vector;
            sum_of_location += location_of_the_chunk.sum();
            if (C == 1L) {
                  location_of_the_chunk.setZero();
                  continue;
            }
            for (long k = 0L; k < c; k += 1L) {
                  const long y_i = y_seq[s + k];
                  const double loc_k = store_of_a_chunk[k];
                  cut1_buf[k] = loc_k - ((y_i != C) ? cuts_numbers[y_i - 1L] : INFINITY);
                  cut2_buf[k] = loc_k - ((y_i != 1L) ? cuts_numbers[y_i - 2L] : -INFINITY);
            }
            const Eigen::Map<const Eigen::Array<double, -1, 1>> cut1_arr(cut1_buf, c);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> cut2_arr(cut2_buf, c);
            Eigen::Map<Eigen::Array<double, -1, 1>> e1_arr(e1_buf, c);
            Eigen::Map<Eigen::Array<double, -1, 1>> e2_arr(e2_buf, c);
            e1_arr = (-cut1_arr.abs()).exp();
            e2_arr = (-cut2_arr.abs()).exp();
            for (long k = 0L; k < c; k += 1L) {
                  const long y_i = y_seq[s + k];
                  if (y_i == 1L) {
                        const double cut1 = cut1_buf[k];
                        const double e1 = e1_buf[k];
                        logp += (cut1 > 0.0 ? -cut1 : 0.0) - std::log1p(e1);
                        const double d2 = 1.0 - ((cut1 > 0.0 ? e1 : 1.0) / (1.0 + e1));
                        store_of_a_chunk[k] = -d2;
                        if constexpr (cuts_have_vars) cut_o.partials[0] += d2;
                  } else if (y_i == C) {
                        const double cut2 = cut2_buf[k];
                        const double e2 = e2_buf[k];
                        logp += (cut2 <= 0.0 ? cut2 : 0.0) - std::log1p(e2);
                        const double d1 = (cut2 > 0.0 ? e2 : 1.0) / (1.0 + e2);
                        store_of_a_chunk[k] = d1;
                        if constexpr (cuts_have_vars) cut_o.partials[C - 2L] -= d1;
                  } else {
                        const long idx = y_i - 1L;
                        const double cut1 = cut1_buf[k];
                        const double cut2 = cut2_buf[k];
                        const double e1 = e1_buf[k];
                        const double e2 = e2_buf[k];
                        const double m_log_1p_exp_cut1 = (cut1 > 0.0 ? -cut1 : 0.0) - std::log1p(e1);
                        const double m_log_1p_exp_m_cut2 = (cut2 <= 0.0 ? cut2 : 0.0) - std::log1p(e2);
                        logp += m_log_1p_exp_m_cut2 + log1m_exp_cuts[idx] + m_log_1p_exp_cut1;
                        const double d1 = ((cut2 > 0.0 ? e2 : 1.0) / (1.0 + e2)) - term_d1_cuts[idx];
                        const double d2 = term_d2_cuts[idx] - ((cut1 > 0.0 ? e1 : 1.0) / (1.0 + e1));
                        store_of_a_chunk[k] = d1 - d2;
                        if constexpr (cuts_have_vars) {
                              cut_o.partials[idx] += d2;
                              cut_o.partials[idx - 1L] -= d1;
                        }
                  }
            }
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
