#pragma once
//// multi_normal_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/multi_normal_lpdf.hpp, term for term. Its rows are the N
//// observations (the vectors of y, or of mu). The K x K covariance's work is done once: its numbers in the store of the
//// evaluation, Stan's checks (symmetric, positive definite), its factor made in place in the store (Eigen's in-place
//// Cholesky, llt_inplace, where Stan makes an LDLT object that holds its own copy: the same Sigma \ diff and log
//// determinant to roundoff), its log determinant, and, when it holds vars, its inverse (the factor's solve of the
//// identity, as Stan's mdivide_left_ldlt of the identity). Each chunk runs Stan's own maths of each observation:
//// diff = y - mu; half = Sigma \ diff; sum_lp_vec += diff . half; the partials -half of y, half of mu, and
//// 0.5 half half' of Sigma; then -0.5 sum_lp_vec, -0.5 N log_det, NEG_LOG_SQRT_TWO_PI K N, and Sigma's -0.5 N inverse.
//// The vars of y, mu and Sigma are ONE operand of the helper (as in multi_normal_cholesky_lpdf.hpp), so one node is
//// made. Nothing bigger than min(50, chunk_size) is made outside the store of the evaluation.
#include <NicoStan/auto_chunking_in_var/functions/multi_normal_cholesky_lpdf.hpp>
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

//// (a symmetric positive definite K x K matrix in the store: its lower Cholesky factor made in place, Eigen's own
////  llt_inplace, nothing made; true when the factor is made and the matrix is symmetric)
inline bool factor_in_place_of_a_symmetric_positive_definite_matrix(const double* const numbers,
                                                                    double* const factor_numbers,
                                                                    const long K) {

      bool symmetric = true;
      for (long c = 0; c < K; c++) {
            for (long r = 0; r < c; r++) {
                  symmetric = symmetric
                              && std::fabs(numbers[r + c * K] - numbers[c + r * K]) <= stan::math::CONSTRAINT_TOLERANCE;
            }
      }
      for (long r = 0; r < K * K; r++) factor_numbers[r] = numbers[r];
      Eigen::Map<Eigen::Matrix<double, -1, -1>> factor(factor_numbers, K, K);
      const bool made = Eigen::internal::llt_inplace<double, Eigen::Lower>::blocked(factor) == -1;
      return symmetric && made;

}

template <bool propto, typename T_y, typename T_loc, typename T_covar>
stan::return_type_t<T_y, T_loc, T_covar> multi_normal_lpdf_by_chunks(const T_y& y,
                                                                     const T_loc& mu,
                                                                     const T_covar& Sigma) {

      using stan::math::include_summand;
      static constexpr const char* function = "multi_normal_lpdf";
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
      constexpr bool Sigma_has_vars = !stan::is_constant_all<T_covar>::value;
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
      //// (the one operand: y's vars, then mu's, then Sigma's)
      const long y_place = 0;
      const long mu_place = y_place + (y_in_the_vars ? N_y * K : 0);
      const long Sigma_place = mu_place + (mu_in_the_vars ? N_mu * K : 0);
      const long rows_of_the_vars = Sigma_place + ((Sigma_has_vars && !Sigma_is_held) ? K * K : 0);
      operand_run_by_chunks o = one_operand_of_the_vars(rows_of_the_vars);
      double* const y_partials = y_block.is_a_column ? y_block.partials : o.partials + y_place;
      double* const mu_partials = mu_block.is_a_column ? mu_block.partials : o.partials + mu_place;
      double* const Sigma_partials = Sigma_is_held ? Sigma_held.partials : o.partials + Sigma_place;
      //// (Sigma's numbers, once, in the store of the evaluation; when Sigma is a plain data matrix of doubles, map its
      ////  own buffer directly and copy only once into factor_numbers)
      constexpr bool Sigma_is_plain_double_matrix
          = !Sigma_has_vars
            && (std::is_same<std::decay_t<T_covar>, Eigen::Matrix<double, -1, -1>>::value
                || std::is_same<std::decay_t<T_covar>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                || std::is_same<std::decay_t<T_covar>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value);
      double* const Sigma_numbers_store
          = Sigma_is_plain_double_matrix ? nullptr : ::nico::auto_chunking::numbers_of_the_evaluation(K * K);
      const double* const Sigma_numbers_ro
          = [&]() -> const double* {
                if constexpr (Sigma_is_plain_double_matrix) {
                      return Sigma.data();
                } else {
                      return Sigma_numbers_store;
                }
          }();
      double* const factor_numbers = ::nico::auto_chunking::numbers_of_the_evaluation(K * K);
      if constexpr (!Sigma_is_plain_double_matrix) {
            if (Sigma_is_held) {
                  for (long k = 0; k < K * K; k++) Sigma_numbers_store[k] = Sigma_held.block_values[k];
            } else {
                  for (long c = 0; c < K; c++) {
                        for (long r = 0; r < K; r++) {
                              if constexpr (Sigma_has_vars) {
                                    Sigma_numbers_store[r + c * K] = Sigma.coeff(r, c).val();
                                    o.nodes[Sigma_place + r + c * K] = Sigma.coeff(r, c).vi_;
                              } else {
                                    Sigma_numbers_store[r + c * K] = static_cast<double>(Sigma.coeff(r, c));
                              }
                        }
                  }
            }
      }
      const Eigen::Map<const Eigen::Matrix<double, -1, -1>> Sigma_val(Sigma_numbers_ro, K, K);
      const Eigen::Map<const Eigen::Matrix<double, -1, -1>> L(factor_numbers, K, K);
      double* const two_columns = ::nico::auto_chunking::numbers_of_the_evaluation(2 * K);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> diff(two_columns, K);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> half(two_columns + K, K);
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
      //// (Stan's checks of Sigma when it is not symmetric or not positive definite, every observation checked first,
      ////  as Stan checks them first; Stan's own checks throw Stan's own messages)
      if (!factor_in_place_of_a_symmetric_positive_definite_matrix(Sigma_numbers_ro, factor_numbers, K)) {
            for (long i = 0; i < R; i++) check_an_observation(i);
            stan::math::check_symmetric(function, "Covariance matrix", Sigma_val);
            auto ldlt_Sigma = stan::math::make_ldlt_factor(Sigma_val);
            stan::math::check_ldlt_factor(function, "LDLT_Factor of covariance parameter", ldlt_Sigma);
      }
      double log_det = 0.0;
      for (long k = 0; k < K; k++) log_det += 2.0 * std::log(L(k, k));
      double logp = 0.0;
      if constexpr (include_summand<propto>::value) {
            logp += stan::math::NEG_LOG_SQRT_TWO_PI * K * R;
      }
      //// (one y or one mu of vars: its K nodes once, its partials summed from 0; Sigma's partials from 0)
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
      if constexpr (Sigma_has_vars) {
            for (long r = 0; r < K * K; r++) Sigma_partials[r] = 0.0;
      }
      Eigen::Map<Eigen::Matrix<double, -1, -1>> partials_of_Sigma(Sigma_has_vars ? Sigma_partials : nullptr,
                                                                   Sigma_has_vars ? K : 0, Sigma_has_vars ? K : 0);
      //// (the chunks: each observation's own maths, its nodes and partials in the one operand)
      //// (cut CC3: R observations of K, so the calculator's elements of one chunk over K elements an observation, as
      ////  CC1; a chunk list given for R keeps its own boundaries)
      const long rows_of_a_chunk = ::nico::auto_chunking::first_rows_given_for(R) != nullptr
                                       ? ::nico::auto_chunking::chunk_size_of(R)
                                       : std::max(1L, ::nico::auto_chunking::chunk_size_of(R * K) / std::max(1L, K));
      double sum_lp_vec = 0.0;
      //// (cut MN2: each chunk's c observations solved together, as stock solves all of them in one matrix solve: their
      ////  diffs into the K x c block D, H = D, the factor's two triangular solves on the whole block (BLAS3), then each
      ////  observation's dot and partials from its column, and Sigma's partials as one product 0.5 H H^T. D and H are two
      ////  blocks of the store of the evaluation, chunk-sized, taken once before the chunks. The loop of one observation
      ////  at a time it replaces is kept below as a comment)
      const long columns_of_the_blocks = std::max(1L, std::min(R, rows_of_a_chunk));
      double* const diffs_of_a_chunk = ::nico::auto_chunking::numbers_of_the_evaluation(K * columns_of_the_blocks);
      double* const halves_of_a_chunk = ::nico::auto_chunking::numbers_of_the_evaluation(K * columns_of_the_blocks);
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
            Eigen::Map<Eigen::Matrix<double, -1, -1>> H(halves_of_a_chunk, K, c);
            //// (H = Sigma \ D: the factor's two triangular solves, in place on the block)
            H = D;
            L.template triangularView<Eigen::Lower>().solveInPlace(H);
            L.template triangularView<Eigen::Lower>().transpose().solveInPlace(H);
            for (long i = s; i < e; i++) {
                  const long j = i - s;
                  sum_lp_vec += D.col(j).dot(H.col(j));
                  if constexpr (y_has_vars) {
                        if (N_y > 1) {
                              for (long k = 0; k < K; k++) y_partials[i * K + k] = -H(k, j);
                        } else {
                              for (long k = 0; k < K; k++) y_partials[k] -= H(k, j);
                        }
                  }
                  if constexpr (mu_has_vars) {
                        if (N_mu > 1) {
                              for (long k = 0; k < K; k++) mu_partials[i * K + k] = H(k, j);
                        } else {
                              for (long k = 0; k < K; k++) mu_partials[k] += H(k, j);
                        }
                  }
            }
            if constexpr (Sigma_has_vars) {
                  partials_of_Sigma.noalias() += 0.5 * H * H.transpose();
            }
      }
      //// (the loop of one observation at a time MN2 replaces, kept)
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long e = std::min(R, s + rows_of_a_chunk);
      //       for (long i = s; i < e; i++) {
      //             ... numbers_and_nodes_of_an_observation of y and mu, the checks, diff[k] = y - mu ...
      //             half = diff;
      //             L.template triangularView<Eigen::Lower>().solveInPlace(half);
      //             L.template triangularView<Eigen::Lower>().transpose().solveInPlace(half);
      //             sum_lp_vec += diff.dot(half);
      //             ... y_partials -half, mu_partials +half ...
      //             if constexpr (Sigma_has_vars) partials_of_Sigma.noalias() += 0.5 * half * half.transpose();
      //       }
      // }
      (void)diff;
      (void)half;
      logp += -0.5 * sum_lp_vec;
      if constexpr (Sigma_has_vars) {
            //// (Sigma's inverse, the factor's solve of the identity, in the store; Stan's -0.5 N inverse; cut MN1: over
            ////  Sigma's numbers, which nothing reads after the factor but the failure path, and that throws)
            Eigen::Map<Eigen::Matrix<double, -1, -1>> inv_Sigma(Sigma_numbers_store, K, K);
            inv_Sigma.setIdentity();
            L.template triangularView<Eigen::Lower>().solveInPlace(inv_Sigma);
            L.template triangularView<Eigen::Lower>().transpose().solveInPlace(inv_Sigma);
            logp += -0.5 * log_det * R;
            partials_of_Sigma.noalias() += -0.5 * static_cast<double>(R) * inv_Sigma;
      } else {
            if constexpr (include_summand<propto>::value) {
                  logp += -0.5 * log_det * R;
            }
      }
      return value_of_the_nodes(logp, o, rows_of_the_vars, y_block, N_y * K, mu_block, N_mu * K, Sigma_held, K * K);

}

}  // namespace chunked_functions
}  // namespace nico
