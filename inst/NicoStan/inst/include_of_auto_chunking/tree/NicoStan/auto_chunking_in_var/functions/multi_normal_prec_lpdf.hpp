#pragma once
//// multi_normal_prec_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562). Stock (stan/math/prim/prob/multi_normal_prec_lpdf.hpp) has no partials of its own: its gradient is Stan's
//// autodiff through the calls of its body. So the chunks run those calls in stock's order, and every partial is the
//// partial of one call, from that call's own stock rev file, chained in the order Stan's reverse runs them (agent 097,
//// 25 Nov, A1 ruling of #2 21:44):
////   ldlt_Sigma = make_ldlt_factor(Sigma), its checks                     (Eigen's LDLT, in place on a block)
////   lp += 0.5 log_determinant_ldlt(ldlt_Sigma) N        (rev/fun/log_determinant_ldlt.hpp:33-36: A.adj += adj A^-1)
////   lp += NEG_LOG_SQRT_TWO_PI K N
////   sum_lp_vec += trace_quad_form(Sigma, y_i - mu_i), i = 1..N
////                         (rev/fun/trace_quad_form.hpp:117-140: res = (B^T A B).trace(); A.adj += res.adj B B^T,
////                          B.adj += res.adj (A + A^T) B; operator-: y.adj += B.adj, mu.adj -= B.adj)
////   lp -= 0.5 sum_lp_vec                                            (res.adj = -0.5 for every observation)
//// Stan's reverse runs the observations' trace_quad_forms first, then log_determinant_ldlt. The rows are the N
//// observations, run chunk by chunk of the calculator's chunk length: the chunk's B = y - mu is one k x m block, A B and
//// A^T B Eigen's own products into a second; Sigma's partials take res.adj B B^T as Eigen's own product of the chunk's
//// block (the sum over the chunk of res.adj b b^T). Then Sigma's 0.5 N A^-1, A^-1 = A.ldlt().solve(I), column chunk by
//// column chunk. Sigma's values and its LDLT factor are each held once in one k x k block of the store of the
//// evaluation (as stock holds arena_A and the LDLT_factor), the factor made by Eigen's own ldlt_inplace<Lower>::unblocked
//// and solved by Eigen's own LDLT solve step for step (agent 077's ldlt_in_place_of_a_block and
//// solve_in_place_by_the_ldlt_of_a_block, functions/inv_wishart_rng.hpp). Every working matrix is k x the chunk length,
//// taken once and reused, the last chunk a view of it. The vars of y, mu and Sigma are ONE operand of the helper (as in
//// multi_normal_cholesky_lpdf.hpp), so one node is made. Nothing bigger than min(50, chunk_size) is made outside the
//// store of the evaluation.
#include <NicoStan/auto_chunking_in_var/functions/multi_normal_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_wishart_rng.hpp>
//// (22:5x, agent 103, #2's dedupe: 097's held routes now sit in their own files on 089's held_factor_of_a_left_solve:
////  log_determinant_ldlt_of_the_held_factor (functions/log_determinant_ldlt.hpp) and trace_quad_form_of_values_held_once
////  (functions/trace_quad_form.hpp); the maths are the same)
// #include <NicoStan/auto_chunking_in_var/functions/ldlt_and_quad_form_of_a_block_held_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/solve_of_a_column_through_a_factor_held_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/log_determinant_ldlt.hpp>
#include <NicoStan/auto_chunking_in_var/functions/trace_quad_form.hpp>
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/LDLT_factor.hpp>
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
//// in stock's order: y_col - mu_col (operator-, on the chunk's new vars of y and mu), trace_quad_form(Sigma, that),
//// summed, times -0.5; grad() gives Stan's own adjoints, copied into the operand store. The K x K calls are the block
//// routes of functions/ldlt_and_quad_form_of_a_block_held_once.hpp (each a node of the chunk's tape whose chain() is
//// stock's own reverse, line for line, adding Sigma's adjoints into its partials): trace_quad_form on Sigma's values
//// held once, and, in one nested scope of its own, 0.5 log_determinant_ldlt(ldlt_Sigma) N + NEG_LOG_SQRT_TWO_PI K N.
//// The version of 21:5x, which wrote the chain rule by hand, is kept below as a comment.
template <bool propto, typename T_y, typename T_loc, typename T_covar>
stan::return_type_t<T_y, T_loc, T_covar> multi_normal_prec_lpdf_by_chunks(const T_y& y,
                                                                          const T_loc& mu,
                                                                          const T_covar& Sigma) {

      using stan::math::include_summand;
      using T_covar_elem = typename stan::scalar_type<T_covar>::type;
      using block_t = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
      static constexpr const char* function = "multi_normal_prec_lpdf";
      stan::math::check_positive(function, "Precision matrix rows", Sigma.rows());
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
                                         "Size of the first vector of the random variable", K);
      }
      for (long i = 1; i < N_mu; i++) {
            stan::math::check_size_match(function, "Size of one of the vectors of the location variable",
                                         mu_vec[i].size(), "Size of the first vector of the location variable",
                                         mu_vec[0].size());
      }
      stan::math::check_size_match(function, "Size of random variable", K, "size of location parameter",
                                   mu_vec[0].size());
      stan::math::check_size_match(function, "Size of random variable", K, "rows of covariance parameter",
                                   Sigma.rows());
      stan::math::check_size_match(function, "Size of random variable", K, "columns of covariance parameter",
                                   Sigma.cols());
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool Omega_has_vars = !stan::is_constant_all<T_covar>::value;
      //// (y or mu read from the nuisance block, its columns one after the other: its own operand, read in place)
      const operand_run_by_chunks y_block = y_has_vars ? columns_read_from_the_block(y, N_y, K) : operand_run_by_chunks();
      const operand_run_by_chunks mu_block
          = mu_has_vars ? columns_read_from_the_block(mu, N_mu, K) : operand_run_by_chunks();
      const bool y_in_the_vars = y_has_vars && !y_block.is_a_column;
      const bool mu_in_the_vars = mu_has_vars && !mu_block.is_a_column;
      //// (design (B): a Sigma the engine holds in columns or rows, read once as its own operand in block mode, not in the
      ////  one operand)
      operand_run_by_chunks Omega_held;
      const bool Omega_is_held = a_held_matrix_read_as_its_own_operand(Sigma, Omega_held);
      //// (the one operand: y's vars, then mu's, then Omega's)
      const long y_place = 0;
      const long mu_place = y_place + (y_in_the_vars ? N_y * K : 0);
      const long Omega_place = mu_place + (mu_in_the_vars ? N_mu * K : 0);
      const long rows_of_the_vars = Omega_place + ((Omega_has_vars && !Omega_is_held) ? K * K : 0);
      operand_run_by_chunks o = one_operand_of_the_vars(rows_of_the_vars);
      double* const y_partials = y_block.is_a_column ? y_block.partials : o.partials + y_place;
      double* const mu_partials = mu_block.is_a_column ? mu_block.partials : o.partials + mu_place;
      double* const Omega_partials = Omega_is_held ? Omega_held.partials : o.partials + Omega_place;
      //// (the chunk lengths: of the N observations, and of the K columns of the factor's work)
      //// (cut CC3: R observations of K and the K columns of a K x K work, so the calculator's elements of one chunk
      ////  over K elements a line, as CC1; a chunk list given for R keeps its own boundaries)
      const long rows_of_a_chunk = ::nico::auto_chunking::first_rows_given_for(R) != nullptr
                                       ? ::nico::auto_chunking::chunk_size_of(R)
                                       : std::max(1L, ::nico::auto_chunking::chunk_size_of(R * K) / std::max(1L, K));
      const long columns_of_a_chunk = std::max(1L, ::nico::auto_chunking::chunk_size_of(K * K) / std::max(1L, K));
      //// (Sigma's values (stock's arena_A of trace_quad_form) and its LDLT factor, each held once; the working blocks)
      constexpr bool Omega_is_plain_double_matrix
          = !Omega_has_vars
            && (std::is_same<std::decay_t<T_covar>, Eigen::Matrix<double, -1, -1>>::value
                || std::is_same<std::decay_t<T_covar>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                || std::is_same<std::decay_t<T_covar>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value);
      double* const Omega_numbers_store
          = Omega_is_plain_double_matrix ? nullptr : ::nico::auto_chunking::numbers_of_the_evaluation(K * K);
      const double* const Omega_numbers = [&]() -> const double* {
            if constexpr (Omega_is_plain_double_matrix) {
                  return Sigma.data();
            } else {
                  return Omega_numbers_store;
            }
      }();
      const Eigen::Map<const Eigen::Matrix<double, -1, -1>> Omega_val(Omega_numbers, K, K);
      held_factor_of_a_left_solve h;
      h.kind = static_cast<int>(factor_of_a_left_solve::ldlt);
      h.K = K;
      h.rows_of_a_chunk = columns_of_a_chunk;
      h.factor = ::nico::auto_chunking::numbers_of_the_evaluation(K * K);
      double* const work_of_the_inverse
          = Omega_has_vars ? ::nico::auto_chunking::numbers_of_the_evaluation(K * columns_of_a_chunk) : nullptr;
      block_t factor(h.factor, K, K);
      for (long s = 0; s < K; s += columns_of_a_chunk) {
            const long m = std::min(K - s, columns_of_a_chunk);
            for (long c = s; c < s + m; c++) {
                  for (long r = 0; r < K; r++) {
                        if constexpr (Omega_has_vars) {
                              double v = 0.0;
                              if (Omega_is_held) {
                                    v = Omega_held.block_values[r + c * K];
                              } else {
                                    v = Sigma.coeff(r, c).val();
                                    o.nodes[Omega_place + r + c * K] = Sigma.coeff(r, c).vi_;
                              }
                              Omega_numbers_store[r + c * K] = v;
                              Omega_partials[r + c * K] = 0.0;
                              factor(r, c) = v;
                        } else if constexpr (Omega_is_plain_double_matrix) {
                              factor(r, c) = Omega_numbers[r + c * K];
                        } else {
                              const double v = static_cast<double>(Sigma.coeff(r, c));
                              Omega_numbers_store[r + c * K] = v;
                              factor(r, c) = v;
                        }
                  }
            }
      }
      double* const Omega_adjoints = Omega_has_vars ? Omega_partials : nullptr;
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
      //// (Stan's check_symmetric, make_ldlt_factor and check_ldlt_factor on the blocks; when one fails, Stan's own
      ////  checks in Stan's order, the observations' first, to throw Stan's message)
      bool symmetric = true;
      for (long m = 0; m < K; ++m) {
            for (long n = m + 1; n < K; ++n) {
                  symmetric = symmetric && (std::fabs(Omega_val(m, n) - Omega_val(n, m)) <= stan::math::CONSTRAINT_TOLERANCE);
            }
      }
      bool is_positive = false;
      const bool factored = symmetric && ldlt_in_place_of_a_block(factor, h.transpositions, is_positive);
      if (!symmetric || !factored || !is_positive || !(factor.diagonal().array() > 0).all()) {
            for (long i = 0; i < R; i++) check_an_observation(i);
            stan::math::check_symmetric(function, "Precision matrix", Omega_val);
            auto ldlt_Omega = stan::math::make_ldlt_factor(Omega_val);
            stan::math::check_ldlt_factor(function, "LDLT_Factor of precision parameter", ldlt_Omega);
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
      double lp = 0.0;
      //// (the terms read once, in stock's order: 0.5 log_determinant_ldlt(ldlt_Sigma) size_vec, NEG_LOG_SQRT_TWO_PI
      ////  size_y size_vec)
      {
            ::nico::auto_chunking::inside_the_engine in_a_chunk; const stan::math::nested_rev_autodiff nested;
            stan::math::var lp_once = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                  stan::math::var lp_v = 0.0;
                  if constexpr (include_summand<propto, T_covar_elem>::value) {
                        lp_v += 0.5
                                * log_determinant_ldlt_of_the_held_factor(h, Omega_adjoints, work_of_the_inverse,
                                                                          columns_of_a_chunk)
                                * R;
                  }
                  if constexpr (include_summand<propto>::value) {
                        lp_v += stan::math::NEG_LOG_SQRT_TWO_PI * K * R;
                  }
                  return lp_v;
            });
            lp += lp_once.val();
            lp_once.grad();
      }
      //// (cut MNP1: exact MN2/MNC2/MSTC1 BLAS3 form — chunk's m diffs in K x m block D, AD = Omega_val * D,
      ////  sum_lp_vec += D.col(jj).dot(AD.col(jj)), Omega_adjoints -= 0.5 * D * D^T, and when diff_has_vars
      ////  BD = Omega_val^T * D + AD (two separate .noalias() lines, zero hidden Eigen temporary), zero nested_rev_autodiff)
      if constexpr (include_summand<propto, T_y, T_loc, T_covar_elem>::value) {
            constexpr bool diff_has_vars = y_has_vars || mu_has_vars;
            const long columns_of_the_blocks = std::max(1L, std::min(R, rows_of_a_chunk));
            double* const diff_values = ::nico::auto_chunking::numbers_of_the_evaluation(K * columns_of_the_blocks);
            double* const ad_values = ::nico::auto_chunking::numbers_of_the_evaluation(K * columns_of_the_blocks);
            double* const diff_adjoints
                = diff_has_vars ? ::nico::auto_chunking::numbers_of_the_evaluation(K * columns_of_the_blocks) : nullptr;
            double sum_lp_vec = 0.0;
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
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> AD(ad_values, K, m);
                  AD.noalias() = Omega_val * D;
                  for (long jj = 0; jj < m; jj++) {
                        sum_lp_vec += D.col(jj).dot(AD.col(jj));
                  }
                  if constexpr (Omega_has_vars) {
                        Eigen::Map<Eigen::Matrix<double, -1, -1>>(Omega_adjoints, K, K).noalias()
                            -= 0.5 * D * D.transpose();
                  }
                  if constexpr (diff_has_vars) {
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> BD(diff_adjoints, K, m);
                        BD.noalias() = Omega_val.transpose() * D;
                        BD.noalias() += AD;
                        for (long jj = 0; jj < m; jj++) {
                              const long i = s + jj;
                              for (long k = 0; k < K; k++) {
                                    const double g = -0.5 * BD(k, jj);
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
            }
            lp -= 0.5 * sum_lp_vec;
      }
      return value_of_the_nodes(lp, o, rows_of_the_vars, y_block, N_y * K, mu_block, N_mu * K, Omega_held, K * K);

}

/* (the version of 21:5x, the chain rule written by hand; kept as a comment, agent 097, 22:0x)
template <bool propto, typename T_y, typename T_loc, typename T_covar>
stan::return_type_t<T_y, T_loc, T_covar> multi_normal_prec_lpdf_by_chunks_with_its_derived_partials(const T_y& y,
                                                                          const T_loc& mu,
                                                                          const T_covar& Sigma) {

      using stan::math::include_summand;
      using T_covar_elem = typename stan::scalar_type<T_covar>::type;
      using block_t = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
      static constexpr const char* function = "multi_normal_prec_lpdf";
      stan::math::check_positive(function, "Precision matrix rows", Sigma.rows());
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
                                         "Size of the first vector of the random variable", K);
      }
      for (long i = 1; i < N_mu; i++) {
            stan::math::check_size_match(function, "Size of one of the vectors of the location variable",
                                         mu_vec[i].size(), "Size of the first vector of the location variable",
                                         mu_vec[0].size());
      }
      stan::math::check_size_match(function, "Size of random variable", K, "size of location parameter",
                                   mu_vec[0].size());
      stan::math::check_size_match(function, "Size of random variable", K, "rows of covariance parameter",
                                   Sigma.rows());
      stan::math::check_size_match(function, "Size of random variable", K, "columns of covariance parameter",
                                   Sigma.cols());
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool Omega_has_vars = !stan::is_constant_all<T_covar>::value;
      //// (y or mu read from the nuisance block, its columns one after the other: its own operand, read in place)
      const operand_run_by_chunks y_block = y_has_vars ? columns_read_from_the_block(y, N_y, K) : operand_run_by_chunks();
      const operand_run_by_chunks mu_block
          = mu_has_vars ? columns_read_from_the_block(mu, N_mu, K) : operand_run_by_chunks();
      const bool y_in_the_vars = y_has_vars && !y_block.is_a_column;
      const bool mu_in_the_vars = mu_has_vars && !mu_block.is_a_column;
      //// (the one operand: y's vars, then mu's, then Omega's)
      const long y_place = 0;
      const long mu_place = y_place + (y_in_the_vars ? N_y * K : 0);
      const long Omega_place = mu_place + (mu_in_the_vars ? N_mu * K : 0);
      const long rows_of_the_vars = Omega_place + (Omega_has_vars ? K * K : 0);
      operand_run_by_chunks o = one_operand_of_the_vars(rows_of_the_vars);
      double* const y_partials = y_block.is_a_column ? y_block.partials : o.partials + y_place;
      double* const mu_partials = mu_block.is_a_column ? mu_block.partials : o.partials + mu_place;
      //// (the chunk lengths: of the N observations, and of the K columns of A^-1)
      //// (cut CC3: as above)
      const long rows_of_a_chunk = ::nico::auto_chunking::first_rows_given_for(R) != nullptr
                                       ? ::nico::auto_chunking::chunk_size_of(R)
                                       : std::max(1L, ::nico::auto_chunking::chunk_size_of(R * K) / std::max(1L, K));
      const long columns_of_a_chunk = std::max(1L, ::nico::auto_chunking::chunk_size_of(K * K) / std::max(1L, K));
      //// (Sigma's values (stock's arena_A) and its LDLT factor, held once; the working blocks, k x a chunk each)
      block_t Omega_val(::nico::auto_chunking::numbers_of_the_evaluation(K * K), K, K);
      block_t factor(::nico::auto_chunking::numbers_of_the_evaluation(K * K), K, K);
      double* const B_numbers = ::nico::auto_chunking::numbers_of_the_evaluation(K * rows_of_a_chunk);
      double* const AB_numbers = ::nico::auto_chunking::numbers_of_the_evaluation(K * rows_of_a_chunk);
      double* const inverse_numbers = Omega_has_vars ? ::nico::auto_chunking::numbers_of_the_evaluation(K * columns_of_a_chunk)
                                                     : nullptr;
      for (long s = 0; s < K; s += columns_of_a_chunk) {
            const long m = std::min(K - s, columns_of_a_chunk);
            for (long c = s; c < s + m; c++) {
                  for (long r = 0; r < K; r++) {
                        if constexpr (Omega_has_vars) {
                              Omega_val(r, c) = Sigma.coeff(r, c).val();
                              o.nodes[Omega_place + r + c * K] = Sigma.coeff(r, c).vi_;
                              o.partials[Omega_place + r + c * K] = 0.0;
                        } else {
                              Omega_val(r, c) = static_cast<double>(Sigma.coeff(r, c));
                        }
                        factor(r, c) = Omega_val(r, c);
                  }
            }
      }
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
      //// (Stan's check_symmetric (|y(m, n) - y(n, m)| <= CONSTRAINT_TOLERANCE for n > m), make_ldlt_factor and
      ////  check_ldlt_factor (info() == Success, isPositive(), vectorD() > 0) on the blocks; when one fails, Stan's own
      ////  checks in Stan's order, the observations' first, to throw Stan's message)
      bool symmetric = true;
      for (long m = 0; m < K; ++m) {
            for (long n = m + 1; n < K; ++n) {
                  symmetric = symmetric && (std::fabs(Omega_val(m, n) - Omega_val(n, m)) <= stan::math::CONSTRAINT_TOLERANCE);
            }
      }
      int* transpositions = nullptr;
      bool is_positive = false;
      const bool factored = symmetric && ldlt_in_place_of_a_block(factor, transpositions, is_positive);
      if (!symmetric || !factored || !is_positive || !(factor.diagonal().array() > 0).all()) {
            for (long i = 0; i < R; i++) check_an_observation(i);
            stan::math::check_symmetric(function, "Precision matrix", Omega_val);
            auto ldlt_Omega = stan::math::make_ldlt_factor(Omega_val);
            stan::math::check_ldlt_factor(function, "LDLT_Factor of precision parameter", ldlt_Omega);
      }
      //// (Stan's log_determinant_ldlt: the sum of the logs of vectorD, prim/fun/log_determinant_ldlt.hpp)
      const double log_det = factor.diagonal().array().log().sum();
      double lp = 0.0;
      if constexpr (include_summand<propto, T_covar_elem>::value) {
            lp += 0.5 * log_det * R;
      }
      if constexpr (include_summand<propto>::value) {
            lp += stan::math::NEG_LOG_SQRT_TWO_PI * K * R;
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
      block_t partials_of_Omega(Omega_has_vars ? o.partials + Omega_place : nullptr, Omega_has_vars ? K : 0,
                                Omega_has_vars ? K : 0);
      //// (the observations, chunk by chunk: B = y - mu, trace_quad_form's value and its reverse with res.adj = -0.5)
      double sum_lp_vec = 0.0;
      constexpr double adjoint_of_each_trace_quad_form = -0.5;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            block_t B(B_numbers, K, m);
            block_t AB(AB_numbers, K, m);
            for (long jj = 0; jj < m; jj++) {
                  const long i = s + jj;
                  stan::math::vari** const y_nodes = (y_in_the_vars && N_y > 1) ? o.nodes + y_place + i * K : nullptr;
                  stan::math::vari** const mu_nodes = (mu_in_the_vars && N_mu > 1) ? o.nodes + mu_place + i * K : nullptr;
                  numbers_and_nodes_of_an_observation(y_vec, i, K, y_numbers, y_nodes, y_block, N_y);
                  numbers_and_nodes_of_an_observation(mu_vec, i, K, mu_numbers, mu_nodes, mu_block, N_mu);
                  bool this_observation_checks = true;
                  for (long k = 0; k < K; k++) {
                        this_observation_checks = this_observation_checks && std::isfinite(mu_numbers[k])
                                                  && !std::isnan(y_numbers[k]);
                        //// (operator-: B = y_col - mu_col)
                        B(k, jj) = y_numbers[k] - mu_numbers[k];
                  }
                  if (!this_observation_checks) check_an_observation(i);
            }
            //// (trace_quad_form.hpp:126-128: res = B^T (A B), each observation's own)
            AB.noalias() = Omega_val * B;
            for (long jj = 0; jj < m; jj++) sum_lp_vec += B.col(jj).dot(AB.col(jj));
            //// (trace_quad_form.hpp:131-140, A.adj += res.adj B B^T: the chunk's sum of res.adj b b^T)
            if constexpr (Omega_has_vars) {
                  //// (the scalar on the left factor, so Eigen's own product adds into the partials with no
                  ////  k x k temporary)
                  partials_of_Omega.noalias() += (adjoint_of_each_trace_quad_form * B) * B.transpose();
            }
            //// (B.adj += res.adj (A + A^T) B, then operator-'s y.adj += B.adj, mu.adj -= B.adj)
            if constexpr (y_has_vars || mu_has_vars) {
                  AB.noalias() += Omega_val.transpose() * B;
                  for (long jj = 0; jj < m; jj++) {
                        const long i = s + jj;
                        for (long k = 0; k < K; k++) {
                              const double adjoint_of_B = adjoint_of_each_trace_quad_form * AB(k, jj);
                              if constexpr (y_has_vars) {
                                    if (N_y > 1) {
                                          y_partials[i * K + k] = adjoint_of_B;
                                    } else {
                                          y_partials[k] += adjoint_of_B;
                                    }
                              }
                              if constexpr (mu_has_vars) {
                                    if (N_mu > 1) {
                                          mu_partials[i * K + k] = -adjoint_of_B;
                                    } else {
                                          mu_partials[k] -= adjoint_of_B;
                                    }
                              }
                        }
                  }
            }
      }
      lp -= 0.5 * sum_lp_vec;
      //// (log_determinant_ldlt.hpp:33-36 with adj = 0.5 N: Sigma.adj += 0.5 N A^-1, A^-1 = A.ldlt().solve(I) column chunk
      ////  by column chunk)
      if constexpr (Omega_has_vars && include_summand<propto, T_covar_elem>::value) {
            for (long s = 0; s < K; s += columns_of_a_chunk) {
                  const long m = std::min(K - s, columns_of_a_chunk);
                  block_t inverse_c(inverse_numbers, K, m);
                  inverse_c.setZero();
                  for (long jj = 0; jj < m; jj++) inverse_c(s + jj, jj) = 1.0;
                  solve_in_place_by_the_ldlt_of_a_block(factor, transpositions, inverse_c);
                  partials_of_Omega.middleCols(s, m) += (0.5 * static_cast<double>(R)) * inverse_c;
            }
      }
      return value_of_the_nodes(lp, o, rows_of_the_vars, y_block, N_y * K, mu_block, N_mu * K);

}
*/

}  // namespace chunked_functions
}  // namespace nico
