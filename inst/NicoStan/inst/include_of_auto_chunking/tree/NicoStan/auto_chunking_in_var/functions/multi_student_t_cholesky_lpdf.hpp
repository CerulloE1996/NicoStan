#pragma once
//// multi_student_t_cholesky_lpdf, chunk by chunk (the one density design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/prob/multi_student_t_cholesky_lpdf.hpp,
//// term for term. Its rows are the N observations (the vectors of y, or of mu). The K x K factor's work is done once:
//// its numbers in the store of the evaluation, Stan's checks, the sum of the log of its diagonal. Each chunk runs Stan's
//// own maths of each observation: diff = y - mu; half = L \ diff; scaled_diff = L' \ half; dot_half = half . half;
//// G = scaled_diff . diff; nu's partial 0.5 (digamma((nu + K) / 2) - digamma(nu / 2) - log1p(G / nu)
//// + (G - K) / (G + nu)); scaled_diff times (nu + K) / (dot_half + nu); the partials -scaled_diff of y, scaled_diff of
//// mu, the lower triangle of scaled_diff half' of L; log1p(dot_half / nu) summed; then L's diagonal less N / L_kk, and
//// the log density's terms in Stan's order. The vars of y, nu, mu and L are ONE operand of the helper (as in
//// multi_normal_cholesky_lpdf.hpp), so one node is made. Nothing bigger than min(50, chunk_size) is made outside the
//// store of the evaluation.
#include <NicoStan/auto_chunking_in_var/functions/multi_normal_cholesky_lpdf.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/max_size_mvt.hpp>
#include <stan/math/prim/fun/size_mvt.hpp>
#include <stan/math/prim/fun/vector_seq_view.hpp>
#include <cmath>
#include <string>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_dof, typename T_loc, typename T_covar>
stan::return_type_t<T_y, T_dof, T_loc, T_covar> multi_student_t_cholesky_lpdf_by_chunks(const T_y& y,
                                                                                        const T_dof& nu,
                                                                                        const T_loc& mu,
                                                                                        const T_covar& L) {

      using stan::math::include_summand;
      using T_covar_elem = typename stan::scalar_type<T_covar>::type;
      static constexpr const char* function = "multi_student_t_cholesky";
      stan::math::check_consistent_sizes_mvt(function, "y", y, "mu", mu);
      const long N_y = static_cast<long>(stan::math::size_mvt(y));
      const long N_mu = static_cast<long>(stan::math::size_mvt(mu));
      stan::vector_seq_view<T_y> y_vec(y);
      stan::vector_seq_view<T_loc> mu_vec(mu);
      const long R = static_cast<long>(stan::math::max_size_mvt(y, mu));
      const double nu_val = stan::math::value_of(nu);
      stan::math::check_not_nan(function, "Degrees of freedom parameter", nu_val);
      stan::math::check_positive(function, "Degrees of freedom parameter", nu_val);
      stan::math::check_finite(function, "Degrees of freedom parameter", nu_val);
      const long K = static_cast<long>(L.rows());
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool nu_has_vars = !stan::is_constant_all<T_dof>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool L_has_vars = !stan::is_constant_all<T_covar>::value;
      //// (design (B): an L the engine holds in columns or rows, read once as its own operand in block mode, not in the one
      ////  operand)
      operand_run_by_chunks L_held;
      const bool L_is_held = a_held_matrix_read_as_its_own_operand(L, L_held);
      //// (the factor's numbers, once, in the store of the evaluation, from the store its own operand reads when held;
      ////  Stan's check of it)
      //// (cut MSC1: a plain matrix of doubles is read where it is, multi_normal_cholesky_lpdf.hpp :460-474's form; L_numbers
      ////  is only read after; before, its K K values were copied into the store each gradient, kept:)
      // double* const L_numbers = ::nico::auto_chunking::numbers_of_the_evaluation(K * K);
      // if (L_is_held) {
      //       const long held_elements = std::min(K * K, static_cast<long>(L.size()));
      //       for (long k = 0; k < held_elements; k++) L_numbers[k] = L_held.block_values[k];
      // } else {
      //       for (long c = 0; c < K; c++) {
      //             for (long r = 0; r < K; r++) L_numbers[r + c * K] = stan::math::value_of(L.coeff(r, c));
      //       }
      // }
      constexpr bool L_is_plain_double_matrix
          = !L_has_vars
            && (std::is_same<std::decay_t<T_covar>, Eigen::Matrix<double, -1, -1>>::value
                || std::is_same<std::decay_t<T_covar>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                || std::is_same<std::decay_t<T_covar>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value);
      double* const L_numbers_store
          = L_is_plain_double_matrix ? nullptr : ::nico::auto_chunking::numbers_of_the_evaluation(K * K);
      const double* const L_numbers = [&]() -> const double* {
            if constexpr (L_is_plain_double_matrix) {
                  return L.data();
            } else {
                  return L_numbers_store;
            }
      }();
      if constexpr (!L_is_plain_double_matrix) {
            if (L_is_held) {
                  const long held_elements = std::min(K * K, static_cast<long>(L.size()));
                  for (long k = 0; k < held_elements; k++) L_numbers_store[k] = L_held.block_values[k];
            } else {
                  for (long c = 0; c < K; c++) {
                        for (long r = 0; r < K; r++) L_numbers_store[r + c * K] = stan::math::value_of(L.coeff(r, c));
                  }
            }
      }
      const Eigen::Map<const Eigen::Matrix<double, -1, -1>> L_val(L_numbers, K, K);
      stan::math::check_cholesky_factor(function, "scale parameter", L_val);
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
      stan::math::check_size_match(function, "Size of random variable", y_vec[0].size(), "rows of scale parameter",
                                   L.rows());
      stan::math::check_size_match(function, "Size of location parameter", mu_vec[0].size(), "rows of scale parameter",
                                   L.rows());
      stan::math::check_size_match(function, "Size of random variable", y_vec[0].size(), "columns of scale parameter",
                                   L.cols());
      //// (y or mu read from the nuisance block, its columns one after the other: its own operand, read in place)
      const operand_run_by_chunks y_block = y_has_vars ? columns_read_from_the_block(y, N_y, K) : operand_run_by_chunks();
      const operand_run_by_chunks mu_block
          = mu_has_vars ? columns_read_from_the_block(mu, N_mu, K) : operand_run_by_chunks();
      const bool y_in_the_vars = y_has_vars && !y_block.is_a_column;
      const bool mu_in_the_vars = mu_has_vars && !mu_block.is_a_column;
      //// (the one operand: y's vars, then nu's, then mu's, then L's)
      const long y_place = 0;
      const long nu_place = y_place + (y_in_the_vars ? N_y * K : 0);
      const long mu_place = nu_place + (nu_has_vars ? 1 : 0);
      const long L_place = mu_place + (mu_in_the_vars ? N_mu * K : 0);
      const long rows_of_the_vars = L_place + ((L_has_vars && !L_is_held) ? K * K : 0);
      operand_run_by_chunks o = one_operand_of_the_vars(rows_of_the_vars);
      double* const y_partials = y_block.is_a_column ? y_block.partials : o.partials + y_place;
      double* const mu_partials = mu_block.is_a_column ? mu_block.partials : o.partials + mu_place;
      double* const L_partials = L_is_held ? L_held.partials : o.partials + L_place;
      if constexpr (nu_has_vars) {
            o.nodes[nu_place] = nu.vi_;
            o.partials[nu_place] = 0.0;
      }
      if constexpr (L_has_vars) {
            if (!L_is_held) {
                  for (long c = 0; c < K; c++) {
                        for (long r = 0; r < K; r++) o.nodes[L_place + r + c * K] = L.coeff(r, c).vi_;
                  }
            }
            for (long r = 0; r < K * K; r++) L_partials[r] = 0.0;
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
      if constexpr (y_has_vars) {
            if (N_y == 1) {
                  numbers_and_nodes_of_an_observation(y_vec, 0, K, y_numbers, y_in_the_vars ? o.nodes + y_place : nullptr, y_block, N_y);
                  for (long k = 0; k < K; k++) y_partials[k] = 0.0;
            }
      }
      if constexpr (mu_has_vars) {
            if (N_mu == 1) {
                  numbers_and_nodes_of_an_observation(mu_vec, 0, K, mu_numbers, mu_in_the_vars ? o.nodes + mu_place : nullptr, mu_block, N_mu);
                  for (long k = 0; k < K; k++) mu_partials[k] = 0.0;
            }
      }
      Eigen::Map<Eigen::Matrix<double, -1, -1>> L_deriv(L_has_vars ? L_partials : nullptr,
                                                         L_has_vars ? K : 0, L_has_vars ? K : 0);
      //// (Stan's terms before the observations)
      double lp = 0.0;
      if constexpr (include_summand<propto>::value) {
            lp += -0.5 * K * stan::math::LOG_PI * R;
      }
      const double inv_nu = 1.0 / nu_val;
      const double nu_plus_dims = nu_val + K;
      const double half_nu = 0.5 * nu_val;
      const double digamma_vals = nu_has_vars ? stan::math::digamma(half_nu + 0.5 * K) - stan::math::digamma(half_nu)
                                              : 0.0;
      if constexpr (include_summand<propto, T_dof>::value) {
            lp += stan::math::lgamma(0.5 * nu_plus_dims) * R;
            lp += -stan::math::lgamma(0.5 * nu_val) * R;
            lp += -(0.5 * K) * std::log(nu_val) * R;
      }
      if constexpr (include_summand<propto, T_covar_elem>::value) {
            double sum_of_log_diagonal = 0.0;
            for (long k = 0; k < K; k++) sum_of_log_diagonal += std::log(L_val(k, k));
            lp += -sum_of_log_diagonal * R;
      }
      //// (the chunks: each observation's own maths, its nodes and partials in the one operand)
      //// (cut CC3: R observations of K, so the calculator's elements of one chunk over K elements an observation, as
      ////  CC1; a chunk list given for R keeps its own boundaries)
      const long rows_of_a_chunk = ::nico::auto_chunking::first_rows_given_for(R) != nullptr
                                       ? ::nico::auto_chunking::chunk_size_of(R)
                                       : std::max(1L, ::nico::auto_chunking::chunk_size_of(R * K) / std::max(1L, K));
      double sum_lp_vec = 0.0;
      //// (cut MSTC1: exact MNC2 form — each chunk's c observations solved together in K x c blocks D, HH, SD
      ////  taken once before the chunks from the store of the evaluation, using BLAS3 triangular solves and
      ////  one chunked GEMM L_deriv += SD * HH^T per chunk instead of R rank-1 passes)
      const long columns_of_the_blocks = std::max(1L, std::min(R, rows_of_a_chunk));
      double* const diffs_of_a_chunk = ::nico::auto_chunking::numbers_of_the_evaluation(K * columns_of_the_blocks);
      double* const halves_of_a_chunk = ::nico::auto_chunking::numbers_of_the_evaluation(K * columns_of_the_blocks);
      double* const scaled_diffs_of_a_chunk = ::nico::auto_chunking::numbers_of_the_evaluation(K * columns_of_the_blocks);
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            const long c = e - s;
            for (long i = s; i < e; i++) {
                  stan::math::vari** const y_nodes = (y_in_the_vars && N_y > 1) ? o.nodes + y_place + i * K : nullptr;
                  stan::math::vari** const mu_nodes = (mu_in_the_vars && N_mu > 1) ? o.nodes + mu_place + i * K : nullptr;
                  numbers_and_nodes_of_an_observation(y_vec, i, K, y_numbers, y_nodes, y_block, N_y);
                  numbers_and_nodes_of_an_observation(mu_vec, i, K, mu_numbers, mu_nodes, mu_block, N_mu);
                  bool this_observation_checks = true;
                  double* const diff_i = diffs_of_a_chunk + (i - s) * K;
                  for (long k = 0; k < K; k++) {
                        this_observation_checks = this_observation_checks && std::isfinite(mu_numbers[k])
                                                  && !std::isnan(y_numbers[k]);
                        diff_i[k] = y_numbers[k] - mu_numbers[k];
                  }
                  if (!this_observation_checks) check_an_observation(i);
            }
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> D(diffs_of_a_chunk, K, c);
            Eigen::Map<Eigen::Matrix<double, -1, -1>> HH(halves_of_a_chunk, K, c);
            Eigen::Map<Eigen::Matrix<double, -1, -1>> SD(scaled_diffs_of_a_chunk, K, c);
            HH = D;
            L_val.template triangularView<Eigen::Lower>().solveInPlace(HH);
            SD = HH;
            L_val.template triangularView<Eigen::Lower>().transpose().solveInPlace(SD);
            for (long i = s; i < e; i++) {
                  const long j = i - s;
                  const double dot_half = HH.col(j).squaredNorm();
                  if constexpr (nu_has_vars) {
                        const double G = SD.col(j).dot(D.col(j));
                        o.partials[nu_place] += 0.5 * (digamma_vals - std::log1p(G * inv_nu) + (G - K) / (G + nu_val));
                  }
                  SD.col(j) *= nu_plus_dims / (dot_half + nu_val);
                  if constexpr (y_has_vars) {
                        if (N_y > 1) {
                              for (long k = 0; k < K; k++) y_partials[i * K + k] = -SD(k, j);
                        } else {
                              for (long k = 0; k < K; k++) y_partials[k] -= SD(k, j);
                        }
                  }
                  if constexpr (mu_has_vars) {
                        if (N_mu > 1) {
                              for (long k = 0; k < K; k++) mu_partials[i * K + k] = SD(k, j);
                        } else {
                              for (long k = 0; k < K; k++) mu_partials[k] += SD(k, j);
                        }
                  }
                  sum_lp_vec += std::log1p(dot_half * inv_nu);
            }
            if constexpr (L_has_vars) {
                  L_deriv.noalias() += SD * HH.transpose();
            }
      }
      if constexpr (L_has_vars) {
            L_deriv.template triangularView<Eigen::StrictlyUpper>().setZero();
            for (long k = 0; k < K; k++) L_deriv(k, k) -= static_cast<double>(R) / L_val(k, k);
      }
      lp += -0.5 * nu_plus_dims * sum_lp_vec;
      return value_of_the_nodes(lp, o, rows_of_the_vars, y_block, N_y * K, mu_block, N_mu * K, L_held, K * K);

}

}  // namespace chunked_functions
}  // namespace nico
