#pragma once
//// lkj_cov_lpdf, chunk by chunk (agent 103, 25 Nov; #2's A1 ruling of 21:44 and Enzo's words of 22:0x: inside each
//// chunk Stan's own maths only, no partial written by hand). Stock: stan/math/prim/prob/lkj_cov_lpdf.hpp (both
//// overloads, mu and sigma columns of K or scalars):
////   checks; sds = sqrt(diag(y)); lp += lognormal_lpdf<propto>(sds(k), mu(k), sigma(k)) for k = 0..K-1;
////   eta a number equal to 1: lp += lkj_corr_lpdf<propto>(y, eta), return;
////   else D = diag(1 / sds); lp += lkj_corr_lpdf<propto>(D y D, eta).
//// Here (his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562: every K x K piece one block of the store of the
//// evaluation, taken once, filled in place):
////  1. the diagonal chunk by chunk: each chunk's y(k, k), mu(k), sigma(k) new vars of a nested autodiff under
////     inside_the_engine, stock's own sqrt and lognormal_lpdf<propto> on each k in stock's order, grad(), each var's adj
////     copied into the operand store;
////  2. eta == 1 a number: stock's own call lkj_corr_lpdf<propto>(y, eta) (agent 103's chunked route,
////     functions/lkj_corr_lpdf.hpp);
////  3. else: the values of D y D into a block, chunk by chunk, as Eigen's D * y * D forms them ((d_i y_ij) d_j,
////     d = 1 / sqrt(diag)); stock's check_corr_matrix on that block (a Map, no copy); its LDLT in place (agent 077);
////     ONE nested autodiff: eta a var of its own, stock's do_lkj_constant and (eta - 1) sum(log(vectorD)) through
////     log_determinant_ldlt_of_the_held_factor (functions/log_determinant_ldlt.hpp, on 089's held factor; 097's maths,
////     moved there 22:5x), grad(): eta's adj, and the adjoints of D y D's K x K numbers in a block of
////     the store (the held route's reverse, Stan's rev/fun/log_determinant_ldlt.hpp);
////  4. those adjoints carried back to y by Stan's own autodiff, chunk by chunk of y's columns: the chunk's columns of y
////     and y's K diagonal numbers new vars of a nested autodiff, D y D's chunk formed from them by Stan's own sqrt,
////     division and products (as in 3), each element times its adjoint from 3 summed, grad(), each var's adj added into
////     y's operand store. That is the engine's own closing (operations_piece_09.hpp:2040-2052): the adjoints of one
////     piece's result seed Stan's autodiff of the next piece; no derivative is written by hand.
//// The DECISION stated in functions/lkj_corr_lpdf.hpp (the held LDLT's reverse puts A^-1 on both triangles) holds here.
#include <NicoStan/auto_chunking_in_var/functions/lkj_corr_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/lkj_cov_lpdf_declared.hpp>
#include <stan/math/prim/prob/lognormal_lpdf.hpp>
#include <stan/math/prim/prob/lkj_cov_lpdf.hpp>
#include <stan/math/prim/fun/sqrt.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_loc, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_loc, T_scale, T_shape> lkj_cov_lpdf_by_chunks(const T_y& y,
                                                                         const T_loc& mu,
                                                                         const T_scale& sigma,
                                                                         const T_shape& eta) {

      namespace p103 = pieces_of_agent_103;
      using stan::math::include_summand;
      static constexpr const char* function = "lkj_cov_lpdf";
      constexpr bool mu_is_a_column = stan::is_eigen<std::decay_t<T_loc>>::value;
      constexpr bool sigma_is_a_column = stan::is_eigen<std::decay_t<T_scale>>::value;
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      constexpr bool eta_has_vars = !stan::is_constant_all<T_shape>::value;
      using y_t = std::conditional_t<y_has_vars, stan::math::var, double>;
      using mu_t = std::conditional_t<mu_has_vars, stan::math::var, double>;
      using sigma_t = std::conditional_t<sigma_has_vars, stan::math::var, double>;
      using eta_t = std::conditional_t<eta_has_vars, stan::math::var, double>;
      //// (stock's checks, in stock's order for each overload)
      if constexpr (mu_is_a_column) {
            stan::math::check_size_match(function, "Rows of location parameter", mu.rows(), "columns of scale parameter",
                                         sigma.rows());
            stan::math::check_square(function, "random variable", y);
            stan::math::check_size_match(function, "Rows of random variable", y.rows(), "rows of location parameter",
                                         mu.rows());
      } else {
            stan::math::check_square(function, "random variable", y);
      }
      stan::math::check_positive(function, "Shape parameter", eta);
      stan::math::check_finite(function, "Location parameter", mu);
      stan::math::check_finite(function, "Scale parameter", sigma);
      const long K = static_cast<long>(y.rows());
      const long R = K * K;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>());
      const long rows_of_the_diagonal = std::max(1L, std::min(K, rows_of_a_chunk));
      const long columns_of_a_chunk = std::max(1L, rows_of_a_chunk / std::max(1L, K));
      operand_run_by_chunks o[4] = {y_has_vars ? one_operand_of_the_vars(R) : operand_run_by_chunks{},
                                    operand_of(mu, mu_is_a_column ? K : 1), operand_of(sigma, sigma_is_a_column ? K : 1),
                                    operand_of(eta, 1)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& sigma_o = o[2];
      operand_run_by_chunks& eta_o = o[3];
      double* const values = p103::values_and_nodes_of_a_matrix(y, y_o, rows_of_a_chunk);
      //// (stock's check on y's values in the block, the same numbers, so a held y is never made whole, design (B))
      if (!p103::values_are_finite(values, R)) {
            stan::math::check_finite(function, "Covariance matrix", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(values, K, K));
      }
      double lp = 0.0;
      //// (1. the lognormal terms of the diagonal, chunk by chunk, in stock's order; the chunk's vars of y's diagonal, mu and
      ////  sigma: one room of the store each, taken once, reused for every chunk, as categorical_logit_lpmf.hpp:134-135)
      const long elements_of_mu_v = mu_has_vars ? (mu_is_a_column ? rows_of_the_diagonal : 1) : 0;
      const long elements_of_sigma_v = sigma_has_vars ? (sigma_is_a_column ? rows_of_the_diagonal : 1) : 0;
      stan::math::var* const d_v
          = y_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_the_diagonal))
                       : nullptr;
      stan::math::var* const mu_v
          = mu_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(elements_of_mu_v))
                        : nullptr;
      stan::math::var* const sigma_v
          = sigma_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(elements_of_sigma_v))
                           : nullptr;
      //// (each diagonal element's sd = sqrt(d) by Stan's own sqrt, stock's sds = sqrt(diagonal); one room of the store,
      ////  taken once, reused for every chunk)
      stan::math::var* const sd_v
          = y_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_the_diagonal))
                       : nullptr;
      for (long s = 0; s < K; s += rows_of_the_diagonal) {
            const long m = std::min(K - s, rows_of_the_diagonal);
            const long m_of_mu = mu_has_vars ? (mu_is_a_column ? m : 1) : 0;
            const long m_of_sigma = sigma_has_vars ? (sigma_is_a_column ? m : 1) : 0;
            if constexpr (mu_is_a_column) fill_the_rows_of(mu_o, mu, s, m);
            if constexpr (sigma_is_a_column) fill_the_rows_of(sigma_o, sigma, s, m);
            //// (cut LKC3: the chunk's nested tape below on numbers. Its only nodes are the sqrts, one consumer each:
            ////  rev/fun/sqrt.hpp in the tree, value std::sqrt(avi->val_), callback avi->adj += vi.adj / (2 vi.val) when
            ////  vi.adj != 0 and vi.val != 0; mu and sigma are leaves that take lognormal's partials in row order. The same
            ////  numbers in the same order, no node made)
            {
                  double mu_adjoint_of_one = 0.0;
                  double sigma_adjoint_of_one = 0.0;
                  for (long j = 0; j < m; j++) {
                        const double y_dbl = std::sqrt(values[(s + j) + (s + j) * K]);
                        double y_partial = 0.0;
                        double mu_partial = 0.0;
                        double sigma_partial = 0.0;
                        if constexpr (stan::math::include_summand<propto, y_t, mu_t, sigma_t>::value) {
                              const double mu_dbl = mu_o.value(mu_is_a_column ? s + j : 0);
                              const double sigma_dbl = sigma_o.value(sigma_is_a_column ? s + j : 0);
                              stan::math::check_nonnegative("lognormal_lpdf", "Random variable", y_dbl);
                              stan::math::check_finite("lognormal_lpdf", "Location parameter", mu_dbl);
                              stan::math::check_positive_finite("lognormal_lpdf", "Scale parameter", sigma_dbl);
                              if (y_dbl == 0) {
                                    //// (stock returns LOG_ZERO for the whole call; a covariance matrix's diagonal is never 0)
                                    ::nico::auto_chunking::never_run_unchunked("lognormal_lpdf of a zero sd in lkj_cov_lpdf", m);
                              }
                              const double inv_sigma = stan::math::inv(sigma_dbl);
                              const double inv_sigma_sq = stan::math::square(inv_sigma);
                              const double log_y = std::log(y_dbl);
                              const double logy_m_mu = log_y - mu_dbl;
                              double logp = stan::math::NEG_LOG_SQRT_TWO_PI - 0.5 * (stan::math::square(logy_m_mu) * inv_sigma_sq);
                              if constexpr (stan::math::include_summand<propto, sigma_t>::value) logp -= std::log(sigma_dbl);
                              if constexpr (stan::math::include_summand<propto, y_t>::value) logp -= log_y;
                              lp += logp;
                              const double logy_m_mu_div_sigma = logy_m_mu * inv_sigma_sq;
                              //// (sd's adjoint, then the sqrt's callback into d)
                              const double sd_adjoint = -(1 + logy_m_mu_div_sigma) / y_dbl;
                              y_partial = (sd_adjoint != 0.0 && y_dbl != 0.0) ? sd_adjoint / (2.0 * y_dbl) : 0.0;
                              mu_partial = logy_m_mu_div_sigma;
                              sigma_partial = (logy_m_mu_div_sigma * logy_m_mu - 1) * inv_sigma;
                        }
                        if constexpr (y_has_vars) y_o.partials[(s + j) + (s + j) * K] += y_partial;
                        if constexpr (mu_has_vars) {
                              if constexpr (mu_is_a_column) mu_o.take_the_partial(s + j, mu_partial); else mu_adjoint_of_one += mu_partial;
                        }
                        if constexpr (sigma_has_vars) {
                              if constexpr (sigma_is_a_column) sigma_o.take_the_partial(s + j, sigma_partial); else sigma_adjoint_of_one += sigma_partial;
                        }
                  }
                  if constexpr (mu_has_vars && !mu_is_a_column) mu_o.take_the_partial(0, mu_adjoint_of_one);
                  if constexpr (sigma_has_vars && !sigma_is_a_column) sigma_o.take_the_partial(0, sigma_adjoint_of_one);
            }
#if 0
            //// (the chunk's nested tape of before LKC3, kept, never compiled)
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            if constexpr (y_has_vars) {
                  for (long j = 0; j < m; j++) new (d_v + j) stan::math::var(values[(s + j) + (s + j) * K]);
            }
            for (long j = 0; j < m_of_mu; j++) {
                  new (mu_v + j) stan::math::var(mu_o.value(mu_is_a_column ? s + j : 0));
            }
            for (long j = 0; j < m_of_sigma; j++) {
                  new (sigma_v + j) stan::math::var(sigma_o.value(sigma_is_a_column ? s + j : 0));
            }
            //// (the A1 route: each element's sd by Stan's own sqrt, the only autodiff; stock lognormal_lpdf's own lines on
            ////  the element's numbers (prim/prob/lognormal_lpdf.hpp :46-48 checks, :63-97 value and partials), adding its
            ////  partials into the adjoints of sd, mu and sigma as stock's partials<0>, <1> and <2>; then ONE grad() of the
            ////  chunk's tape, with no adjoint set to 1, so Stan's sqrt sends sd's adjoint into d)
            if constexpr (stan::math::include_summand<propto, y_t, mu_t, sigma_t>::value) {
                  ::nico::auto_chunking::inside_stans_own_body scope_of_stans_own_body;
                  for (long j = 0; j < m; j++) {
                        double y_dbl = 0.0;
                        if constexpr (y_has_vars) {
                              new (sd_v + j) stan::math::var(stan::math::sqrt(d_v[j]));
                              y_dbl = sd_v[j].val();
                        } else {
                              y_dbl = std::sqrt(values[(s + j) + (s + j) * K]);
                        }
                        const double mu_dbl = mu_o.value(mu_is_a_column ? s + j : 0);
                        const double sigma_dbl = sigma_o.value(sigma_is_a_column ? s + j : 0);
                        stan::math::check_nonnegative("lognormal_lpdf", "Random variable", y_dbl);
                        stan::math::check_finite("lognormal_lpdf", "Location parameter", mu_dbl);
                        stan::math::check_positive_finite("lognormal_lpdf", "Scale parameter", sigma_dbl);
                        if (y_dbl == 0) {
                              //// (stock returns LOG_ZERO for the whole call; a covariance matrix's diagonal is never 0)
                              ::nico::auto_chunking::never_run_unchunked("lognormal_lpdf of a zero sd in lkj_cov_lpdf", m);
                        }
                        const double inv_sigma = stan::math::inv(sigma_dbl);
                        const double inv_sigma_sq = stan::math::square(inv_sigma);
                        const double log_y = std::log(y_dbl);
                        const double logy_m_mu = log_y - mu_dbl;
                        double logp = stan::math::NEG_LOG_SQRT_TWO_PI - 0.5 * (stan::math::square(logy_m_mu) * inv_sigma_sq);
                        if constexpr (stan::math::include_summand<propto, sigma_t>::value) logp -= std::log(sigma_dbl);
                        if constexpr (stan::math::include_summand<propto, y_t>::value) logp -= log_y;
                        lp += logp;
                        const double logy_m_mu_div_sigma = logy_m_mu * inv_sigma_sq;
                        if constexpr (y_has_vars) sd_v[j].adj() += -(1 + logy_m_mu_div_sigma) / y_dbl;
                        if constexpr (mu_has_vars) mu_v[mu_is_a_column ? j : 0].adj() += logy_m_mu_div_sigma;
                        if constexpr (sigma_has_vars) {
                              sigma_v[sigma_is_a_column ? j : 0].adj() += (logy_m_mu_div_sigma * logy_m_mu - 1) * inv_sigma;
                        }
                  }
                  stan::math::grad();
            }
            if constexpr (y_has_vars) {
                  for (long j = 0; j < m; j++) y_o.partials[(s + j) + (s + j) * K] += d_v[j].adj();
            }
            if constexpr (mu_has_vars) {
                  for (long j = 0; j < m_of_mu; j++) {
                        mu_o.take_the_partial(mu_is_a_column ? s + j : 0, mu_v[j].adj());
                  }
            }
            if constexpr (sigma_has_vars) {
                  for (long j = 0; j < m_of_sigma; j++) {
                        sigma_o.take_the_partial(sigma_is_a_column ? s + j : 0, sigma_v[j].adj());
                  }
            }
#endif
      }
      const long rows[4] = {R, mu_is_a_column ? K : 1, sigma_is_a_column ? K : 1, 1};
      //// (2. eta a number equal to 1: stock's own call on y)
      if (stan::is_constant_all<T_shape>::value && stan::math::value_of(eta) == 1.0) {
            return p103::value_and_nodes_of_the_density(lp, o, rows, 4) + stan::math::lkj_corr_lpdf<propto>(y, eta);
      }
      //// (the place of the store before the carves of steps 3 and 4, which are dead once step 4's last reverse has
      ////  run: put back before the return, so the store holds them for this call only, as categorical_logit_lpmf.hpp)
      const auto place_before_the_correlation = ::nico::auto_chunking::place_of_the_store_of_the_evaluation();
      //// (3. D y D's numbers, as Eigen's D * y * D forms them, into a block; stock's lkj_corr_lpdf on them)
      double* const corr = ::nico::auto_chunking::numbers_of_the_evaluation(R);
      //// (each diagonal element's 1 / sqrt once, K of them, not two for each of the K^2 elements; the same numbers)
      double* const inverse_sd = ::nico::auto_chunking::numbers_of_the_evaluation(K);
      for (long k = 0; k < K; k++) inverse_sd[k] = 1.0 / std::sqrt(values[k + k * K]);
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            //// (the row and column of the chunk's first element, then stepped, never divided for each element)
            long i = s % K;
            long j = s / K;
            for (long e = s; e < s + n; e++) {
                  corr[e] = (inverse_sd[i] * values[e]) * inverse_sd[j];
                  i++;
                  if (i == K) {
                        i = 0;
                        j++;
                  }
            }
      }
      stan::math::check_positive("lkj_corr_lpdf", "Shape parameter", eta);
      {
            bool diagonal_is_near_one = true;
            for (long k = 0; k < K; k++) {
                  if (!(std::fabs(corr[k + k * K] - 1.0) <= stan::math::CONSTRAINT_TOLERANCE)) diagonal_is_near_one = false;
            }
            if (!diagonal_is_near_one || !p103::values_are_symmetric(corr, K) || !p103::values_are_finite(corr, R)) {
                  const Eigen::Map<const Eigen::Matrix<double, -1, -1>> corr_held(corr, K, K);
                  stan::math::check_corr_matrix("lkj_corr_lpdf", "Correlation matrix", corr_held);
            }
      }
      double* const corr_adjoints = y_has_vars ? ::nico::auto_chunking::numbers_of_the_evaluation(R) : nullptr;
      if constexpr (y_has_vars) {
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long n = std::min(R - s, rows_of_a_chunk);
                  for (long e = s; e < s + n; e++) corr_adjoints[e] = 0.0;
            }
      }
      const held_factor_of_a_left_solve h
          = p103::held_ldlt_of_the_values("lkj_corr_lpdf", "Correlation matrix", corr, K, rows_of_a_chunk);
      const long columns_of_the_inverse = std::min(K, columns_of_a_chunk);
      double* const work = ::nico::auto_chunking::numbers_of_the_evaluation(K * columns_of_the_inverse);
      const double eta_val = stan::math::value_of(eta);
      //// (cut LKC5: Stan's rev/fun/lgamma.hpp callback for do_lkj_constant + direct chunked BLAS3 LDLT TRSM for
      ////  log_det(corr), zero nested_rev_autodiff. Original nested_rev_autodiff preserved in else)
      constexpr bool lkc5_on_numbers = true;
      if constexpr (lkc5_on_numbers) {
            double d_eta_lkj = 0.0;
            if constexpr (include_summand<propto, T_shape>::value) {
                  lp += stan::math::do_lkj_constant(eta_val, static_cast<unsigned int>(K));
                  if constexpr (eta_has_vars) {
                        if (eta_val != 1.0) {
                              const long Km1 = K - 1;
                              double d_c = static_cast<double>(Km1) * stan::math::digamma(eta_val + 0.5 * static_cast<double>(Km1));
                              for (long k_i = 1; k_i <= Km1; k_i++) {
                                    d_c -= stan::math::digamma(eta_val + 0.5 * static_cast<double>(Km1 - k_i));
                              }
                              d_eta_lkj += d_c;
                        }
                  }
            }
            if constexpr (include_summand<propto, T_y, T_shape>::value) {
                  const Eigen::Map<Eigen::Matrix<double, -1, -1>> corr_factor(h.factor, K, K);
                  const double sum_values = corr_factor.diagonal().array().log().sum();
                  const double coef = eta_val - 1.0;
                  lp += coef * sum_values;
                  if constexpr (eta_has_vars) d_eta_lkj += sum_values;
                  if constexpr (y_has_vars) {
                        if (coef != 0.0) {
                              for (long c0 = 0; c0 < K; c0 += columns_of_the_inverse) {
                                    const long m = std::min(K - c0, columns_of_the_inverse);
                                    Eigen::Map<Eigen::Matrix<double, -1, -1>> inv_c(work, K, m);
                                    inv_c.setZero();
                                    for (long jj = 0; jj < m; jj++) inv_c(c0 + jj, jj) = 1.0;
                                    solve_in_place_by_the_ldlt_of_a_block(corr_factor, h.transpositions, inv_c);
                                    Eigen::Map<Eigen::Matrix<double, -1, -1>>(corr_adjoints + c0 * K, K, m).noalias()
                                        += coef * inv_c;
                              }
                        }
                  }
            }
            if constexpr (eta_has_vars) eta_o.take_the_partial(0, d_eta_lkj);
      } else {
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            eta_t eta_v = eta_val;
            stan::math::var lp_v = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                  stan::math::var lp_of_the_lkj = 0.0;
                  if constexpr (include_summand<propto, T_shape>::value) {
                        lp_of_the_lkj += stan::math::do_lkj_constant(eta_v, static_cast<unsigned int>(K));
                  }
                  if constexpr (!include_summand<propto, T_y, T_shape>::value) {
                        return lp_of_the_lkj;
                  } else {
                        stan::math::var sum_values
                            = log_determinant_ldlt_of_the_held_factor(h, corr_adjoints, work, columns_of_the_inverse);
                        lp_of_the_lkj += (eta_v - 1.0) * sum_values;
                        return lp_of_the_lkj;
                  }
            });
            lp += lp_v.val();
            lp_v.grad();
            if constexpr (eta_has_vars) eta_o.take_the_partial(0, eta_v.adj());
      }
      //// (4. the adjoints of D y D carried back to y by Stan's own autodiff, chunk by chunk of y's columns)
      if constexpr (y_has_vars) {
            //// (y's K diagonal vars and their K reciprocal square roots: one room of the store each, taken once, reused
            ////  for every block, as categorical_logit_lpmf.hpp:134-135)
            stan::math::var* const diagonal = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(K));
            stan::math::var* const d = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(K));
            //// (y's block of K x columns_of_a_chunk vars: one room of the store, taken once, reused for every block)
            double* const room_of_Y = ::nico::auto_chunking::numbers_of_the_evaluation(K * columns_of_a_chunk);
            //// (cut LKC1: d's K values once, Stan's own 1.0 / sqrt on the numbers (the values Stan's autodiff gives), and
            ////  the K sums of d's adjoints across the blocks; each block takes d as leaves of those values, and Stan's own
            ////  d = 1 / sqrt(diagonal) runs once after the blocks, seeded with the sums. Before, the K diagonal nodes and
            ////  the K d's were made again in every block, kept below)
            double* const d_values = ::nico::auto_chunking::numbers_of_the_evaluation(K);
            double* const sums_of_the_adjoints_of_d = ::nico::auto_chunking::numbers_of_the_evaluation(K);
            for (long i = 0; i < K; i++) {
                  d_values[i] = 1.0 / stan::math::sqrt(values[i + i * K]);
                  sums_of_the_adjoints_of_d[i] = 0.0;
            }
            //// (cut LKC2: each block's nested tape below on numbers. Every node of it has one consumer, so its grad() is
            ////  multiply_vv_vari::chain (rev/core/operator_multiplication.hpp:26-29, avi->adj_ += bvi->val_ * adj_;
            ////  bvi->adj_ += avi->val_ * adj_) in reverse creation order: the element (t * d_j) then t = d_i * Y_ij, from
            ////  the block's last element back. The same numbers in the same order of the adds; d's adjoints of the block in
            ////  the `diagonal` room (unused until the last step) read as numbers, no node made)
            double* const adjoints_of_d_of_the_block = reinterpret_cast<double*>(diagonal);
            for (long c0 = 0; c0 < K; c0 += columns_of_a_chunk) {
                  const long m = std::min(K - c0, columns_of_a_chunk);
                  //// (y's block of numbers through its operand, so a held y is read in its store, design (B))
                  const auto Yn = p103::own_block_of_the_chunk<double>(y, y_o, 0, c0, K, m, room_of_Y);
                  for (long i = 0; i < K; i++) adjoints_of_d_of_the_block[i] = 0.0;
                  for (long j = m - 1; j >= 0; j--) {
                        for (long i = K - 1; i >= 0; i--) {
                              const double A = corr_adjoints[i + (c0 + j) * K];
                              const double d_i = d_values[i];
                              const double Y_ij = Yn.coeff(i, j);
                              //// (the element's node: t's adjoint d_j * A, d_j's t * A, t = d_i * Y_ij)
                              const double t = d_i * Y_ij;
                              const double adjoint_of_t = d_values[c0 + j] * A;
                              adjoints_of_d_of_the_block[c0 + j] += t * A;
                              //// (t's node: d_i's Y_ij * t's adjoint, Y_ij's d_i * t's adjoint, one add an element as
                              ////  add_the_adjoints_of_the_block gave it)
                              adjoints_of_d_of_the_block[i] += Y_ij * adjoint_of_t;
                              y_o.partials[i + (c0 + j) * K] += d_i * adjoint_of_t;
                        }
                  }
                  for (long i = 0; i < K; i++) sums_of_the_adjoints_of_d[i] += adjoints_of_d_of_the_block[i];
            }
#if 0
            //// (each block's nested tape of before LKC2, kept, never compiled)
            for (long c0 = 0; c0 < K; c0 += columns_of_a_chunk) {
                  const long m = std::min(K - c0, columns_of_a_chunk);
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  //// (y's block through its operand, so a held y is read in its store, design (B))
                  auto Y = p103::own_block_of_the_chunk<stan::math::var>(y, y_o, 0, c0, K, m, room_of_Y);
                  // for (long i = 0; i < K; i++) new (diagonal + i) stan::math::var(values[i + i * K]);
                  //// (the seed form of gp_matern32_cov.hpp :400-428: each element of D y D by Stan's own two products, its
                  ////  node's adjoint seeded with that element's adjoint of corr, then the nested tape's own reverse sweep;
                  ////  two nodes an element, as stock's autodiff of D y D, no sum and no multiply by the adjoint)
                  {
                        ::nico::auto_chunking::inside_stans_own_body in_stans_own_body;
                        // for (long i = 0; i < K; i++) {
                        //       new (d + i) stan::math::var(1.0 / stan::math::sqrt(diagonal[i]));
                        // }
                        for (long i = 0; i < K; i++) new (d + i) stan::math::var(d_values[i]);
                        for (long j = 0; j < m; j++) {
                              for (long i = 0; i < K; i++) {
                                    const stan::math::var element = (d[i] * Y.coeff(i, j)) * d[c0 + j];
                                    element.vi_->adj_ += corr_adjoints[i + (c0 + j) * K];
                              }
                        }
                  }
                  stan::math::grad();
                  p103::add_the_adjoints_of_the_block(Y, y_o, K, 0, c0);
                  // for (long i = 0; i < K; i++) y_o.partials[i + i * K] += diagonal[i].adj();
                  for (long i = 0; i < K; i++) sums_of_the_adjoints_of_d[i] += d[i].adj();
            }
#endif
            //// (cut LKC4: Stan's rev/core/operator_division.hpp + rev/fun/sqrt.hpp chain() callbacks on doubles for
            ////  d_i = 1 / sqrt(y_ii), zero nested_rev_autodiff. Original nested_rev_autodiff block preserved in else)
            constexpr bool lkc4_number_callbacks = true;
            if constexpr (lkc4_number_callbacks) {
                  for (long i = 0; i < K; i++) {
                        const double y_ii = values[i + i * K];
                        const double s_i = std::sqrt(y_ii);
                        const double s_adj = -sums_of_the_adjoints_of_d[i] / (s_i * s_i);
                        y_o.partials[i + i * K] += (s_adj != 0.0 && s_i != 0.0) ? (s_adj / (2.0 * s_i)) : 0.0;
                  }
            } else {
                  //// (cut LKC1: Stan's own d = 1 / sqrt(diagonal) once, each d's adjoint seeded with its sum over the blocks)
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  for (long i = 0; i < K; i++) new (diagonal + i) stan::math::var(values[i + i * K]);
                  {
                        ::nico::auto_chunking::inside_stans_own_body in_stans_own_body;
                        for (long i = 0; i < K; i++) {
                              new (d + i) stan::math::var(1.0 / stan::math::sqrt(diagonal[i]));
                              d[i].vi_->adj_ += sums_of_the_adjoints_of_d[i];
                        }
                  }
                  stan::math::grad();
                  for (long i = 0; i < K; i++) y_o.partials[i + i * K] += diagonal[i].adj();
            }
      }
      ::nico::auto_chunking::back_to_the_place(place_before_the_correlation);
      return p103::value_and_nodes_of_the_density(lp, o, rows, 4);

}

}  // namespace chunked_functions
}  // namespace nico
