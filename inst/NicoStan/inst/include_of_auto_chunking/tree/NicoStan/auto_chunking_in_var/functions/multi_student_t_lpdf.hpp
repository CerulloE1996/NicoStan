#pragma once
//// multi_student_t_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/multi_student_t_lpdf.hpp, term for term, with the partials its
//// reverse gives (Stan runs it through vars: lgamma, log, log_determinant_ldlt, trace_inv_quad_form_ldlt, log1p). Its
//// rows are the N observations (the vectors of y, or of mu). The K x K scale's work is done once: its numbers in the
//// store of the evaluation, Stan's checks (symmetric, positive definite), its factor made in place in the store
//// (Eigen's llt_inplace, as in multi_normal_lpdf.hpp), its log determinant, and, when it holds vars, its inverse. Each
//// chunk runs each observation: diff = y - mu; h = Sigma \ diff; q = diff . h (trace_inv_quad_form_ldlt);
//// log1p(q / nu) summed; with w = 0.5 (nu + K) / (nu + q), the partials -2 w h of y, 2 w h of mu, w h h' of Sigma, and
//// nu's -0.5 log1p(q / nu) + 0.5 (nu + K) q / (nu (nu + q)); then Stan's terms: N lgamma((nu + K) / 2), -N lgamma(nu
//// / 2), -N K / 2 log(nu) (nu's N (digamma((nu + K) / 2) - digamma(nu / 2) - K / nu) / 2), -N K / 2 log(pi),
//// -N / 2 log_det (Sigma's -N / 2 inverse), -(nu + K) / 2 times the sum. The vars of y, nu, mu and Sigma are ONE
//// operand of the helper (as in multi_normal_cholesky_lpdf.hpp), so one node is made. Nothing bigger than
//// min(50, chunk_size) is made outside the store of the evaluation.
#include <NicoStan/auto_chunking_in_var/functions/multi_normal_lpdf.hpp>
//// (22:5x, agent 103, #2's dedupe: 097's held routes now sit in their own files on 089's held_factor_of_a_left_solve:
////  log_determinant_ldlt_of_the_held_factor (functions/log_determinant_ldlt.hpp) and
////  trace_inv_quad_form_ldlt_of_the_held_factor (functions/trace_inv_quad_form_ldlt.hpp); the maths are the same)
// #include <NicoStan/auto_chunking_in_var/functions/ldlt_and_quad_form_of_a_block_held_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/solve_of_a_column_through_a_factor_held_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/log_determinant_ldlt.hpp>
#include <NicoStan/auto_chunking_in_var/functions/trace_inv_quad_form_ldlt.hpp>
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <type_traits>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/LDLT_factor.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/max_size_mvt.hpp>
#include <stan/math/prim/fun/size_mvt.hpp>
#include <stan/math/prim/fun/vector_seq_view.hpp>
#include <cmath>
#include <string>

namespace nico {
namespace chunked_functions {

//// REDONE 22:0x (agent 097; #2's and #3's QC of 21:5x, Enzo's words of 22:0x "for now i9 onyl want A1+A2 which is
//// chunking-only-gains"): no partial is written by hand. Each chunk of observations makes its own vars in a
//// nested_rev_autodiff, with the engine's inside_the_engine guard held (the engine's way of running Stan's own body,
//// operations_piece_09.hpp 2040-2052), and runs stock's own calls on them through ::nico::chunked_var::stans_own_body
//// in stock's order: y_col - mu_col, log1p(trace_inv_quad_form_ldlt(ldlt_Sigma, that) / nu), summed, times
//// -0.5 (nu + num_dims), on the chunk's new vars of y, mu and nu; grad() gives Stan's own adjoints, copied into the
//// operand store. The terms read once (lgamma, log(nu), LOG_PI, -0.5 log_determinant_ldlt(ldlt_Sigma) size_vec) run in
//// one nested scope of their own on nu as a new var. The K x K calls are the block routes of
//// functions/ldlt_and_quad_form_of_a_block_held_once.hpp (each a node of the chunk's tape whose chain() is stock's own
//// reverse, line for line, adding Sigma's adjoints into its partials). The version before, which wrote the chain rule
//// by hand (19:08), is kept below as a comment.
template <bool propto, typename T_y, typename T_dof, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_dof, T_loc, T_scale> multi_student_t_lpdf_by_chunks(const T_y& y,
                                                                               const T_dof& nu,
                                                                               const T_loc& mu,
                                                                               const T_scale& Sigma) {

      using stan::math::include_summand;
      using T_scale_elem = typename stan::scalar_type<T_scale>::type;
      using block_t = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
      static constexpr const char* function = "multi_student_t";
      const double nu_val = stan::math::value_of(nu);
      stan::math::check_not_nan(function, "Degrees of freedom parameter", nu_val);
      stan::math::check_positive(function, "Degrees of freedom parameter", nu_val);
      stan::math::check_finite(function, "Degrees of freedom parameter", nu_val);
      stan::math::check_consistent_sizes_mvt(function, "y", y, "mu", mu);
      const long N_y = static_cast<long>(stan::math::size_mvt(y));
      const long N_mu = static_cast<long>(stan::math::size_mvt(mu));
      stan::vector_seq_view<T_y> y_vec(y);
      stan::vector_seq_view<T_loc> mu_vec(mu);
      const long R = static_cast<long>(stan::math::max_size_mvt(y, mu));
      const long K = static_cast<long>(y_vec[0].size());
      //// (Stan's size checks, in Stan's order)
      for (long i = 1; i < N_y; i++) {
            stan::math::check_size_match(function, "Size of one of the vectors of the random variable", y_vec[i].size(),
                                         "Size of another vector of the random variable", y_vec[i - 1].size());
      }
      for (long i = 1; i < N_mu; i++) {
            stan::math::check_size_match(function, "Size of one of the vectors of the location variable",
                                         mu_vec[i].size(), "Size of another vector of the location variable",
                                         mu_vec[i - 1].size());
      }
      stan::math::check_size_match(function, "Size of random variable", K, "size of location parameter",
                                   mu_vec[0].size());
      stan::math::check_size_match(function, "Size of random variable", K, "rows of scale parameter", Sigma.rows());
      stan::math::check_size_match(function, "Size of random variable", K, "columns of scale parameter", Sigma.cols());
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool nu_has_vars = !stan::is_constant_all<T_dof>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool Sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (y or mu read from the nuisance block, its columns one after the other: its own operand, read in place)
      const operand_run_by_chunks y_block = y_has_vars ? columns_read_from_the_block(y, N_y, K) : operand_run_by_chunks();
      const operand_run_by_chunks mu_block
          = mu_has_vars ? columns_read_from_the_block(mu, N_mu, K) : operand_run_by_chunks();
      const bool y_in_the_vars = y_has_vars && !y_block.is_a_column;
      const bool mu_in_the_vars = mu_has_vars && !mu_block.is_a_column;
      //// (design (B): a Sigma the engine holds in columns or rows, read once as its own operand in block mode, not in the
      ////  one operand)
      operand_run_by_chunks Sigma_held;
      const bool Sigma_is_held = a_held_matrix_read_as_its_own_operand(Sigma, Sigma_held);
      //// (the one operand: y's vars, then nu's, then mu's, then Sigma's)
      const long y_place = 0;
      const long nu_place = y_place + (y_in_the_vars ? N_y * K : 0);
      const long mu_place = nu_place + (nu_has_vars ? 1 : 0);
      const long Sigma_place = mu_place + (mu_in_the_vars ? N_mu * K : 0);
      const long rows_of_the_vars = Sigma_place + ((Sigma_has_vars && !Sigma_is_held) ? K * K : 0);
      operand_run_by_chunks o = one_operand_of_the_vars(rows_of_the_vars);
      double* const y_partials = y_block.is_a_column ? y_block.partials : o.partials + y_place;
      double* const mu_partials = mu_block.is_a_column ? mu_block.partials : o.partials + mu_place;
      double* const Sigma_partials = Sigma_is_held ? Sigma_held.partials : o.partials + Sigma_place;
      if constexpr (nu_has_vars) {
            o.nodes[nu_place] = nu.vi_;
      }
      //// (the chunk lengths: of the N observations, and of the K columns of the factor's work)
      //// (cut CC3: R observations of K and the K columns of a K x K work, so the calculator's elements of one chunk
      ////  over K elements a line, as CC1; a chunk list given for R keeps its own boundaries)
      const long columns_of_a_chunk = std::max(1L, ::nico::auto_chunking::chunk_size_of(K * K) / std::max(1L, K));
      //// (cut NT1-F1: size the live nested observation loop via the calculator so NT1 measures and bounds it)
      //// (cut NT1-F1b: the bytes of an observation are the stores a chunk takes for it: a_solve_b, diff_values and
      ////  diff_adjoints, K each; with Sigma's vars also scaled_a_solve_b, K, and Q, 1)
      const long bytes_of_an_observation = std::max(1L, K) * (Sigma_has_vars ? 32L : 24L) + (Sigma_has_vars ? 8L : 0L);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_an_observation);
      //// (Sigma's LDLT factor, held once (stock's LDLT_factor); the working blocks: the factor's two, and AsolveB of
      ////  the chunk's observations, K x the chunk length)
      held_factor_of_a_left_solve h;
      //// (cut MST1: Eigen's own blocked Cholesky in place, as functions/multi_normal_lpdf.hpp:41 where stock makes an
      ////  LDLT; the same solves and log determinant for a symmetric positive-definite Sigma)
      h.kind = static_cast<int>(factor_of_a_left_solve::llt);
      h.K = K;
      h.rows_of_a_chunk = columns_of_a_chunk;
      h.factor = ::nico::auto_chunking::numbers_of_the_evaluation(K * K);
      double* const work_of_the_inverse = ::nico::auto_chunking::numbers_of_the_evaluation(K * columns_of_a_chunk);
      block_t factor(h.factor, K, K);
      double* const a_solve_b = ::nico::auto_chunking::numbers_of_the_evaluation(K * rows_of_a_chunk);
      for (long s = 0; s < K; s += columns_of_a_chunk) {
            const long m = std::min(K - s, columns_of_a_chunk);
            for (long c = s; c < s + m; c++) {
                  for (long r = 0; r < K; r++) {
                        if constexpr (Sigma_has_vars) {
                              if (Sigma_is_held) {
                                    factor(r, c) = Sigma_held.block_values[r + c * K];
                              } else {
                                    factor(r, c) = Sigma.coeff(r, c).val();
                                    o.nodes[Sigma_place + r + c * K] = Sigma.coeff(r, c).vi_;
                              }
                              Sigma_partials[r + c * K] = 0.0;
                        } else {
                              factor(r, c) = static_cast<double>(Sigma.coeff(r, c));
                        }
                  }
            }
      }
      double* const Sigma_adjoints = Sigma_has_vars ? Sigma_partials : nullptr;
      double* const y_numbers = ::nico::auto_chunking::numbers_of_the_evaluation(K);
      double* const mu_numbers = ::nico::auto_chunking::numbers_of_the_evaluation(K);
      auto check_an_observation = [&](const long i) {
            numbers_and_nodes_of_an_observation(mu_vec, i, K, mu_numbers, nullptr, mu_block, N_mu);
            numbers_and_nodes_of_an_observation(y_vec, i, K, y_numbers, nullptr, y_block, N_y);
            for (long k = 0; k < K; k++) {
                  if (!std::isfinite(mu_numbers[k])) {
                        const std::string name = "Location parameter[" + std::to_string(k + stan::error_index::value) + "]";
                        stan::math::check_finite(function, name.c_str(), mu_numbers[k]);
                  }
            }
            for (long k = 0; k < K; k++) {
                  if (std::isnan(y_numbers[k])) {
                        const std::string name = "Random variable[" + std::to_string(k + stan::error_index::value) + "]";
                        stan::math::check_not_nan(function, name.c_str(), y_numbers[k]);
                  }
            }
      };
      //// (Stan's check_symmetric, make_ldlt_factor and check_ldlt_factor on the block; when one fails, Stan's own checks
      ////  in Stan's order, the observations' first, on Sigma itself, to throw Stan's message)
      bool symmetric = true;
      for (long m = 0; m < K; ++m) {
            for (long n = m + 1; n < K; ++n) {
                  symmetric = symmetric && (std::fabs(factor(m, n) - factor(n, m)) <= stan::math::CONSTRAINT_TOLERANCE);
            }
      }
      //// (cut MST1: Eigen's own blocked Cholesky of the block in place, llt_inplace Lower blocked, as
      ////  functions/multi_normal_lpdf.hpp:41; it succeeds only for a positive-definite Sigma; before, Eigen's unblocked
      ////  LDLT, ldlt_in_place_of_a_block(factor, h.transpositions, is_positive) with its positivity tests)
      const bool factored = symmetric && Eigen::internal::llt_inplace<double, Eigen::Lower>::blocked(factor) == -1;
      if (!symmetric || !factored) {
            for (long i = 0; i < R; i++) check_an_observation(i);
            if (Sigma_is_held) {
                  //// (a held Sigma checked on its values in its operand's store, never made whole, design (B))
                  const Eigen::Map<const Eigen::Matrix<double, -1, -1>> Sigma_values(Sigma_held.block_values, K, K);
                  stan::math::check_symmetric(function, "Scale parameter", Sigma_values);
                  auto ldlt_Sigma = stan::math::make_ldlt_factor(Sigma_values);
                  stan::math::check_ldlt_factor(function, "LDLT_Factor of scale parameter", ldlt_Sigma);
            } else {
                  stan::math::check_symmetric(function, "Scale parameter", Sigma);
                  auto ldlt_Sigma = stan::math::make_ldlt_factor(Sigma);
                  stan::math::check_ldlt_factor(function, "LDLT_Factor of scale parameter", ldlt_Sigma);
            }
      }
      if constexpr (y_has_vars) {
            if (N_y == 1) {
                  numbers_and_nodes_of_an_observation(y_vec, 0, K, y_numbers, y_in_the_vars ? o.nodes + y_place : nullptr,
                                                      y_block, N_y);
                  for (long k = 0; k < K; k++) y_partials[k] = 0.0;
            }
      }
      if constexpr (mu_has_vars) {
            if (N_mu == 1) {
                  numbers_and_nodes_of_an_observation(mu_vec, 0, K, mu_numbers,
                                                      mu_in_the_vars ? o.nodes + mu_place : nullptr, mu_block, N_mu);
                  for (long k = 0; k < K; k++) mu_partials[k] = 0.0;
            }
      }
      using nu_t = std::conditional_t<nu_has_vars, stan::math::var, double>;
      double lp = 0.0;
      double d_nu = 0.0;
      //// (cut MST4: Stan's rev/fun/lgamma.hpp + rev/fun/log.hpp + BLAS3 Cholesky TRSM on work_of_the_inverse for
      ////  log_det(Sigma), zero nested_rev_autodiff. Original nested_rev_autodiff preserved in else)
      constexpr bool mst4_once_on_numbers = true;
      if constexpr (mst4_once_on_numbers) {
            if constexpr (include_summand<propto, T_dof>::value) {
                  const double half_nu_K = 0.5 * (nu_val + static_cast<double>(K));
                  const double half_nu = 0.5 * nu_val;
                  lp += stan::math::lgamma(half_nu_K) * R;
                  lp -= stan::math::lgamma(half_nu) * R;
                  lp -= (0.5 * static_cast<double>(K)) * stan::math::log(nu_val) * R;
                  if constexpr (nu_has_vars) {
                        d_nu += (0.5 * stan::math::digamma(half_nu_K) - 0.5 * stan::math::digamma(half_nu)
                                 - (0.5 * static_cast<double>(K)) / nu_val)
                                * R;
                  }
            }
            if constexpr (include_summand<propto>::value) {
                  lp -= (0.5 * static_cast<double>(K)) * stan::math::LOG_PI * R;
            }
            if constexpr (include_summand<propto, T_scale_elem>::value) {
                  const double log_det_Sigma = 2.0 * factor.diagonal().array().log().sum();
                  lp -= 0.5 * log_det_Sigma * R;
                  if constexpr (Sigma_has_vars) {
                        const double scale_S = -0.5 * static_cast<double>(R);
                        for (long c0 = 0; c0 < K; c0 += columns_of_a_chunk) {
                              const long m = std::min(K - c0, columns_of_a_chunk);
                              block_t inv_c(work_of_the_inverse, K, m);
                              inv_c.setZero();
                              for (long jj = 0; jj < m; jj++) inv_c(c0 + jj, jj) = 1.0;
                              factor.template triangularView<Eigen::Lower>().solveInPlace(inv_c);
                              factor.template triangularView<Eigen::Lower>().transpose().solveInPlace(inv_c);
                              block_t(Sigma_adjoints + c0 * K, K, m).noalias() += scale_S * inv_c;
                        }
                  }
            }
      } else {
            ::nico::auto_chunking::inside_the_engine in_a_chunk; const stan::math::nested_rev_autodiff nested;
            nu_t nu_v = nu_val;
            stan::math::var lp_once = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                  stan::math::var lp_v = 0.0;
                  if constexpr (include_summand<propto, T_dof>::value) {
                        lp_v += stan::math::lgamma(0.5 * (nu_v + K)) * R;
                        lp_v -= stan::math::lgamma(0.5 * nu_v) * R;
                        lp_v -= (0.5 * K) * stan::math::log(nu_v) * R;
                  }
                  if constexpr (include_summand<propto>::value) {
                        lp_v -= (0.5 * K) * stan::math::LOG_PI * R;
                  }
                  if constexpr (include_summand<propto, T_scale_elem>::value) {
                        lp_v -= 0.5
                                * log_determinant_ldlt_of_the_held_factor(h, Sigma_adjoints, work_of_the_inverse,
                                                                          columns_of_a_chunk)
                                * R;
                  }
                  return lp_v;
            });
            lp += lp_once.val();
            lp_once.grad();
            if constexpr (nu_has_vars) d_nu += nu_v.adj();
      }
      //// (the observations, chunk by chunk: sum_lp_vec += log1p(trace_inv_quad_form_ldlt(ldlt_Sigma, y_col - mu_col) / nu);
      ////  lp -= 0.5 (nu + num_dims) sum_lp_vec)
      if constexpr (include_summand<propto, T_y, T_dof, T_loc, T_scale_elem>::value) {
            //// (cut MST3: BLAS3 blocked Cholesky TRSM on the chunk's K x m diff block (exact multi_normal_lpdf.hpp:221-223
            ////  MN2 form) + Stan's rev/fun/log1p.hpp:25, rev/core/operator_division.hpp:64-66, and
            ////  rev/fun/trace_inv_quad_form_ldlt.hpp chain() callbacks on doubles + BLAS3 GEMM for Sigma_adjoints; zero
            ////  nested_rev_autodiff in the observation loop. Original nested_rev_autodiff block preserved in else)
            constexpr bool mst3_number_callbacks = true;
            if constexpr (mst3_number_callbacks) {
                  double* const diff_values = ::nico::auto_chunking::numbers_of_the_evaluation(K * rows_of_a_chunk);
                  double* const scaled_a_solve_b
                      = Sigma_has_vars ? ::nico::auto_chunking::numbers_of_the_evaluation(K * rows_of_a_chunk) : nullptr;
                  constexpr bool diff_has_vars = y_has_vars || mu_has_vars;
                  const double d_sum_lp_vec = -0.5 * (nu_val + static_cast<double>(K));
                  const double nu_sq = nu_val * nu_val;
                  for (long s = 0; s < R; s += rows_of_a_chunk) {
                        const long m = std::min(R - s, rows_of_a_chunk);
                        for (long jj = 0; jj < m; jj++) {
                              const long i = s + jj;
                              stan::math::vari** const y_nodes = (y_in_the_vars && N_y > 1) ? o.nodes + y_place + i * K : nullptr;
                              stan::math::vari** const mu_nodes
                                  = (mu_in_the_vars && N_mu > 1) ? o.nodes + mu_place + i * K : nullptr;
                              numbers_and_nodes_of_an_observation(y_vec, i, K, y_numbers, y_nodes, y_block, N_y);
                              numbers_and_nodes_of_an_observation(mu_vec, i, K, mu_numbers, mu_nodes, mu_block, N_mu);
                              bool this_observation_checks = true;
                              for (long k = 0; k < K; k++) {
                                    this_observation_checks = this_observation_checks && std::isfinite(mu_numbers[k])
                                                              && !std::isnan(y_numbers[k]);
                                    diff_values[jj * K + k] = y_numbers[k] - mu_numbers[k];
                              }
                              if (!this_observation_checks) check_an_observation(i);
                        }
                        const Eigen::Map<const Eigen::Matrix<double, -1, -1>> D(diff_values, K, m);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> H(a_solve_b, K, m);
                        H = D;
                        factor.template triangularView<Eigen::Lower>().solveInPlace(H);
                        factor.template triangularView<Eigen::Lower>().transpose().solveInPlace(H);
                        double sum_lp_vec = 0.0;
                        for (long jj = 0; jj < m; jj++) {
                              const long i = s + jj;
                              const double q_jj = D.col(jj).dot(H.col(jj));
                              const double t_jj = q_jj / nu_val;
                              sum_lp_vec += stan::math::log1p(t_jj);
                              const double adj_t = d_sum_lp_vec / (1.0 + t_jj);
                              const double q_adj = adj_t / nu_val;
                              if constexpr (nu_has_vars) {
                                    d_nu -= (adj_t * q_jj) / nu_sq;
                              }
                              if constexpr (Sigma_has_vars) {
                                    for (long k = 0; k < K; k++) {
                                          scaled_a_solve_b[jj * K + k] = q_adj * a_solve_b[jj * K + k];
                                    }
                              }
                              if constexpr (diff_has_vars) {
                                    const double two_q_adj = 2.0 * q_adj;
                                    for (long k = 0; k < K; k++) {
                                          const double g = two_q_adj * a_solve_b[jj * K + k];
                                          if constexpr (y_has_vars) {
                                                if (N_y > 1) {
                                                      y_partials[i * K + k] = g;
                                                } else {
                                                      y_partials[k] += g;
                                                }
                                          }
                                          if constexpr (mu_has_vars) {
                                                if (N_mu > 1) {
                                                      mu_partials[i * K + k] = -g;
                                                } else {
                                                      mu_partials[k] -= g;
                                                }
                                          }
                                    }
                              }
                        }
                        lp += d_sum_lp_vec * sum_lp_vec;
                        if constexpr (nu_has_vars) {
                              d_nu += -0.5 * sum_lp_vec;
                        }
                        if constexpr (Sigma_has_vars) {
                              Eigen::Map<Eigen::Matrix<double, -1, -1>>(Sigma_adjoints, K, K).noalias()
                                  -= Eigen::Map<const Eigen::Matrix<double, -1, -1>>(scaled_a_solve_b, K, m)
                                     * Eigen::Map<const Eigen::Matrix<double, -1, -1>>(a_solve_b, K, m).transpose();
                        }
                  }
            } else {
                  //// (the chunk's numbers of y - mu and their adjoints: one room of the store each, taken once, reused for every
                  ////  chunk, as categorical_logit_lpmf.hpp:134-135; y and mu are read as the numbers they are, never new vars of
                  ////  y, mu or y - mu: Stan's subtraction y - mu is its value, and its reverse y.adj += g, mu.adj -= g below)
                  double* const diff_values = ::nico::auto_chunking::numbers_of_the_evaluation(K * rows_of_a_chunk);
                  double* const diff_adjoints = ::nico::auto_chunking::numbers_of_the_evaluation(K * rows_of_a_chunk);
                  //// (cut MST2: exact MG3 form — hold the chunk's m quad-form vars Q and scaled_a_solve_b in the store of
                  ////  the evaluation made once before the chunk loop, and accumulate Sigma_adjoints once per chunk via Eigen
                  ////  GEMM instead of R separate rank-1 K x K updates)
                  static_assert(sizeof(stan::math::var) == sizeof(double), "one node's pointer");
                  stan::math::var* const Q
                      = Sigma_has_vars
                            ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk))
                            : nullptr;
                  double* const scaled_a_solve_b
                      = Sigma_has_vars ? ::nico::auto_chunking::numbers_of_the_evaluation(K * rows_of_a_chunk) : nullptr;
                  constexpr bool diff_has_vars = y_has_vars || mu_has_vars;
                  for (long s = 0; s < R; s += rows_of_a_chunk) {
                        const long m = std::min(R - s, rows_of_a_chunk);
                        ::nico::auto_chunking::inside_the_engine in_a_chunk; const stan::math::nested_rev_autodiff nested;
                        nu_t nu_v = nu_val;
                        for (long jj = 0; jj < m; jj++) {
                              const long i = s + jj;
                              stan::math::vari** const y_nodes = (y_in_the_vars && N_y > 1) ? o.nodes + y_place + i * K : nullptr;
                              stan::math::vari** const mu_nodes
                                  = (mu_in_the_vars && N_mu > 1) ? o.nodes + mu_place + i * K : nullptr;
                              numbers_and_nodes_of_an_observation(y_vec, i, K, y_numbers, y_nodes, y_block, N_y);
                              numbers_and_nodes_of_an_observation(mu_vec, i, K, mu_numbers, mu_nodes, mu_block, N_mu);
                              bool this_observation_checks = true;
                              for (long k = 0; k < K; k++) {
                                    this_observation_checks = this_observation_checks && std::isfinite(mu_numbers[k])
                                                              && !std::isnan(y_numbers[k]);
                                    diff_values[jj * K + k] = y_numbers[k] - mu_numbers[k];
                              }
                              if (!this_observation_checks) check_an_observation(i);
                        }
                        stan::math::var lp_chunk = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                              stan::math::var sum_lp_vec = 0.0;
                              for (long jj = 0; jj < m; jj++) {
                                    //// (observation s + jj's y - mu in place, at a stride of 1; its adjoints into diff_adjoints, nullptr
                                    ////  when neither y nor mu has vars; Sigma's adjoints left to the chunk's one product after grad())
                                    const stan::math::var q(trace_inv_quad_form_ldlt_of_the_held_factor_of_numbers(h,
                                                                                                                   nullptr,
                                                                                                                   diff_values + jj * K,
                                                                                                                   diff_has_vars ? diff_adjoints + jj * K : nullptr,
                                                                                                                   1,
                                                                                                                   a_solve_b + jj * K));
                                    if constexpr (Sigma_has_vars) new (Q + jj) stan::math::var(q);
                                    sum_lp_vec += stan::math::log1p(q / nu_v);
                              }
                              return -(0.5 * (nu_v + K) * sum_lp_vec);
                        });
                        lp += lp_chunk.val();
                        lp_chunk.grad();
                        if constexpr (Sigma_has_vars) {
                              for (long jj = 0; jj < m; jj++) {
                                    const double q_adj = Q[jj].adj();
                                    for (long k = 0; k < K; k++) {
                                          scaled_a_solve_b[jj * K + k] = q_adj * a_solve_b[jj * K + k];
                                    }
                              }
                              Eigen::Map<Eigen::Matrix<double, -1, -1>>(Sigma_adjoints, K, K).noalias()
                                  -= Eigen::Map<const Eigen::Matrix<double, -1, -1>>(scaled_a_solve_b, K, m)
                                     * Eigen::Map<const Eigen::Matrix<double, -1, -1>>(a_solve_b, K, m).transpose();
                        }
                        if constexpr (nu_has_vars) d_nu += nu_v.adj();
                        //// (Stan's subtraction y - mu in reverse: y.adj += g, mu.adj -= g, g the adjoint of y - mu)
                        for (long jj = 0; jj < m; jj++) {
                              const long i = s + jj;
                              for (long k = 0; k < K; k++) {
                                    if constexpr (y_has_vars) {
                                          if (N_y > 1) {
                                                y_partials[i * K + k] = diff_adjoints[jj * K + k];
                                          } else {
                                                y_partials[k] += diff_adjoints[jj * K + k];
                                          }
                                    }
                                    if constexpr (mu_has_vars) {
                                          if (N_mu > 1) {
                                                mu_partials[i * K + k] = -diff_adjoints[jj * K + k];
                                          } else {
                                                mu_partials[k] -= diff_adjoints[jj * K + k];
                                          }
                                    }
                              }
                        }
                  }
            }
      }
      if constexpr (nu_has_vars) {
            o.partials[nu_place] = d_nu;
      }
      return value_of_the_nodes(lp, o, rows_of_the_vars, y_block, N_y * K, mu_block, N_mu * K, Sigma_held, K * K);

}

}  // namespace chunked_functions
}  // namespace nico
