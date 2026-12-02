#pragma once
//// multi_gp_cholesky_lpdf, chunk by chunk (agent 103, 25 Nov; #2's A1 ruling of 21:44 and Enzo's words of 22:0x:
//// inside each chunk Stan's own maths only, no partial written by hand). Stock: stan/math/prim/prob/
//// multi_gp_cholesky_lpdf.hpp:
////   checks; y.rows() == 0 -> 0;
////   lp += NEG_LOG_SQRT_TWO_PI y.size(); lp -= sum(log(L.diagonal())) y.rows(); lp += 0.5 y.cols() sum(log(w));
////   lp -= 0.5 sum_i w(i) dot_self(mdivide_left_tri_low(L, y.row(i)')).
//// Here (his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): L's values held once in the store as agent 089's
//// held factor (functions/solve_of_a_column_through_a_factor_held_once.hpp), its nodes and partials in its operand
//// store. Then, each in a nested autodiff under inside_the_engine, Stan's own calls on the chunk's own new vars, grad(),
//// and each var's adj copied into the operand store:
////  - a chunk of L's diagonal: - sum(log(the chunk's diagonal)) y.rows();
////  - a chunk of whole rows of y (and the same rows of w): 0.5 y.cols() sum(log(w's rows)), and for each row
////    w(i) dot_self(X(i)) with X = mdivide_left_tri_low(L, the rows as columns) through agent 022's block route
////    (functions/mdivide_left_tri.hpp, mdivide_left_tri_low_of_a_block_held_once: L read held once, its reverse
////    Stan's rev/fun/mdivide_left_tri.hpp, L's adjoints added into L's partials), -0.5 their sum.
//// The terms are summed in stock's order. One node an operand length (y, L, w); each adds its adjoint times its
//// partials chunk by chunk.
#include <NicoStan/auto_chunking_in_var/functions/lkj_corr_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/mdivide_left_tri.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multi_gp_cholesky_lpdf_declared.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/dot_self.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/sum.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_covar, typename T_w>
stan::return_type_t<T_y, T_covar, T_w> multi_gp_cholesky_lpdf_by_chunks(const T_y& y,
                                                                        const T_covar& L,
                                                                        const T_w& w) {

      namespace p103 = pieces_of_agent_103;
      using stan::math::include_summand;
      static constexpr const char* function = "multi_gp_cholesky_lpdf";
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool L_has_vars = !stan::is_constant_all<T_covar>::value;
      constexpr bool w_has_vars = !stan::is_constant_all<T_w>::value;
      stan::math::check_size_match(function, "Size of random variable (rows y)", y.rows(), "Size of kernel scales (w)",
                                   w.size());
      stan::math::check_size_match(function, "Size of random variable", y.cols(), "rows of covariance parameter",
                                   L.rows());
      const long n = static_cast<long>(y.rows());
      const long K = static_cast<long>(y.cols());
      const long R = n * K;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>());
      const long rows_of_y_in_a_chunk = std::max(1L, rows_of_a_chunk / std::max(1L, K));
      operand_run_by_chunks o[3] = {y_has_vars ? one_operand_of_the_vars(R) : operand_run_by_chunks{},
                                    L_has_vars ? one_operand_of_the_vars(K * K) : operand_run_by_chunks{},
                                    operand_of(w, n)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& L_o = o[1];
      operand_run_by_chunks& w_o = o[2];
      //// (y's and L's values into blocks and their nodes into their operands once, column-major, as stock's edges add
      ////  their adjoints; a held y or L read once in its store, design (B))
      double* const y_values = p103::values_and_nodes_of_a_matrix(y, y_o, rows_of_a_chunk);
      //// (cut MG1: L of numbers is read where it is, as stock reads L_ref: the route's gate admits only a plain matrix or
      ////  Map of numbers with a plain buffer (prim/prob/multi_gp_cholesky_lpdf.hpp :52-68), so its K K values are
      ////  L.data() column-major, and the solves only read them; before, they were copied into the store each gradient,
      ////  kept. L of vars still takes its values and nodes into its block)
      // double* const L_values = p103::values_and_nodes_of_a_matrix(L, L_o, rows_of_a_chunk);
      double* const L_values = [&]() -> double* {
            if constexpr (!L_has_vars) {
                  return const_cast<double*>(L.data());
            } else {
                  return p103::values_and_nodes_of_a_matrix(L, L_o, rows_of_a_chunk);
            }
      }();
      const bool L_is_square = L.rows() == L.cols();
      //// (stock's checks on the values in the blocks: y finite, L a Cholesky factor, w positive and finite; stock's own
      ////  check calls on the values, in stock's order, only when one fails)
      bool every_element_checks = p103::values_are_finite(y_values, R);
      for (long j = 0; j < K && every_element_checks && L_is_square; j++) {
            for (long i = 0; i < j; i++) {
                  if (L_values[i + j * K] != 0.0) every_element_checks = false;
            }
            if (!(L_values[j + j * K] > 0.0)) every_element_checks = false;
      }
      for (long s = 0; s < n; s += rows_of_a_chunk) {
            const long m = std::min(n - s, rows_of_a_chunk);
            fill_the_rows_of(w_o, w, s, m);
            for (long i = s; i < s + m; i++) {
                  const double w_i = w_o.value(i);
                  if (!(std::isfinite(w_i) && w_i > 0.0)) every_element_checks = false;
            }
      }
      if (!every_element_checks || !L_is_square) {
            stan::math::check_finite(function, "Random variable", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(y_values, n, K));
            stan::math::check_cholesky_factor(function, "Cholesky decomposition of kernel matrix",
                                              Eigen::Map<const Eigen::Matrix<double, -1, -1>>(L_values, L.rows(), L.cols()));
            stan::math::check_positive_finite(function, "Kernel scales", w);
      }
      if (n == 0) return 0;
      //// (L held once: its values the factor of agent 089's held factor, its nodes and partials in its operand)
      held_factor_of_a_left_solve f;
      f.K = K;
      f.rows_of_a_chunk = std::max(1L, std::min(K, rows_of_a_chunk));
      f.factor = L_values;
      double* const L_adjoints = L_has_vars ? L_o.partials : nullptr;
      double lp_constant = 0.0;
      double lp_of_L = 0.0;
      double lp_of_w = 0.0;
      double lp_of_the_rows = 0.0;
      if constexpr (include_summand<propto>::value) {
            lp_constant = stan::math::NEG_LOG_SQRT_TWO_PI * static_cast<double>(R);
      }
      //// (- sum(log(L.diagonal())) y.rows(), a chunk of the diagonal at a time)
      //// (cut MGC1: Stan's rev/fun/log.hpp:20 on L.diagonal() and w + BLAS3 TRSM forward/reverse + BLAS3 GEMM for
      ////  L_adjoints (strict upper triangle zeroed once after the chunk loop), zero nested_rev_autodiff. Original
      ////  nested_rev_autodiff path preserved below)
      constexpr bool mgc1_number_callbacks = true;
      if constexpr (mgc1_number_callbacks) {
            if constexpr (include_summand<propto, T_covar>::value) {
                  for (long s = 0; s < K; s += f.rows_of_a_chunk) {
                        const long m = std::min(K - s, f.rows_of_a_chunk);
                        double sum_of_the_logs = 0.0;
                        for (long j = 0; j < m; j++) {
                              const double d = f.factor[(s + j) + (s + j) * K];
                              sum_of_the_logs += stan::math::log(d);
                              if constexpr (L_has_vars) {
                                    L_o.partials[(s + j) + (s + j) * K] += -static_cast<double>(n) / d;
                              }
                        }
                        lp_of_L += -sum_of_the_logs * static_cast<double>(n);
                  }
            }
            double* const work = ::nico::auto_chunking::numbers_of_the_evaluation(K * rows_of_y_in_a_chunk);
            double* const x_adj_work
                = (y_has_vars || L_has_vars) ? ::nico::auto_chunking::numbers_of_the_evaluation(K * rows_of_y_in_a_chunk) : nullptr;
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> L_mat(f.factor, K, K);
            for (long s = 0; s < n; s += rows_of_y_in_a_chunk) {
                  const long m = std::min(n - s, rows_of_y_in_a_chunk);
                  fill_the_rows_of(w_o, w, s, m);
                  if constexpr (include_summand<propto, T_w>::value) {
                        double sum_of_the_logs = 0.0;
                        for (long j = 0; j < m; j++) sum_of_the_logs += stan::math::log(w_o.value(s + j));
                        lp_of_w += 0.5 * static_cast<double>(K) * sum_of_the_logs;
                  }
                  if constexpr (include_summand<propto, T_y, T_w, T_covar>::value) {
                        for (long j = 0; j < m; j++) {
                              for (long c = 0; c < K; c++) {
                                    work[j * K + c] = y_values[(s + j) + c * n];
                              }
                        }
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> X_mat(work, K, m);
                        L_mat.template triangularView<Eigen::Lower>().solveInPlace(X_mat);
                        double sum_lp_vec = 0.0;
                        for (long j = 0; j < m; j++) {
                              const double w_j = w_o.value(s + j);
                              const double dot_j = X_mat.col(j).squaredNorm();
                              sum_lp_vec += w_j * dot_j;
                              if constexpr (w_has_vars) {
                                    const double w_log_part
                                        = include_summand<propto, T_w>::value ? ((0.5 * static_cast<double>(K)) / w_j) : 0.0;
                                    w_o.take_the_partial(s + j, w_log_part - 0.5 * dot_j);
                              }
                              if constexpr (y_has_vars || L_has_vars) {
                                    for (long c = 0; c < K; c++) {
                                          x_adj_work[j * K + c] = -w_j * work[j * K + c];
                                    }
                              }
                        }
                        lp_of_the_rows += -0.5 * sum_lp_vec;
                        if constexpr (y_has_vars || L_has_vars) {
                              Eigen::Map<Eigen::Matrix<double, -1, -1>> G_mat(x_adj_work, K, m);
                              L_mat.template triangularView<Eigen::Lower>().transpose().solveInPlace(G_mat);
                              if constexpr (y_has_vars) {
                                    for (long j = 0; j < m; j++) {
                                          for (long c = 0; c < K; c++) {
                                                y_o.partials[(s + j) + c * n] += x_adj_work[j * K + c];
                                          }
                                    }
                              }
                              if constexpr (L_has_vars) {
                                    Eigen::Map<Eigen::Matrix<double, -1, -1>>(L_adjoints, K, K).noalias()
                                        -= G_mat * X_mat.transpose();
                              }
                        }
                  } else if constexpr (w_has_vars) {
                        for (long j = 0; j < m; j++) {
                              w_o.take_the_partial(s + j, (0.5 * static_cast<double>(K)) / w_o.value(s + j));
                        }
                  }
            }
            if constexpr (L_has_vars && include_summand<propto, T_y, T_w, T_covar>::value) {
                  for (long j = 0; j < K; j++) {
                        for (long i = 0; i < j; i++) {
                              L_adjoints[i + j * K] = 0.0;
                        }
                  }
            }
      }
      if constexpr (!mgc1_number_callbacks) {
      if constexpr (include_summand<propto, T_covar>::value) {
        if constexpr (!L_has_vars) {
            //// (L of numbers, as stock works out sum(log(L.diagonal())) y.rows() on numbers: a chunk of the diagonal
            ////  at a time, Stan's own log of each number, no vars, no nested scope, no grad)
            for (long s = 0; s < K; s += f.rows_of_a_chunk) {
                  const long m = std::min(K - s, f.rows_of_a_chunk);
                  double sum_of_the_logs = 0.0;
                  for (long j = 0; j < m; j++) sum_of_the_logs += stan::math::log(f.factor[(s + j) + (s + j) * K]);
                  lp_of_L += -sum_of_the_logs * static_cast<double>(n);
            }
        } else {
            //// (the chunk's diagonal vars: one room of the store, taken once, reused for every chunk, as
            ////  categorical_logit_lpmf.hpp:134-135)
            stan::math::var* const diagonal
                = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(f.rows_of_a_chunk));
            for (long s = 0; s < K; s += f.rows_of_a_chunk) {
                  const long m = std::min(K - s, f.rows_of_a_chunk);
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  for (long j = 0; j < m; j++) new (diagonal + j) stan::math::var(f.factor[(s + j) + (s + j) * K]);
                  //// (Stan's log of each of the chunk's m diagonal elements, summed one at a time as
                  ////  inv_wishart_cholesky_lpdf.hpp does: no vector of m and no copy of it onto the arena)
                  stan::math::var lp_v = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                        stan::math::var sum_of_the_logs = 0.0;
                        for (long j = 0; j < m; j++) sum_of_the_logs += stan::math::log(diagonal[j]);
                        return -sum_of_the_logs * static_cast<double>(n);
                  });
                  lp_of_L += lp_v.val();
                  lp_v.grad();
                  //// (L of numbers has no store: its operand has no partials; run 22:3x, segmentation fault)
                  if constexpr (L_has_vars) {
                        for (long j = 0; j < m; j++) L_o.partials[(s + j) + (s + j) * K] += diagonal[j].adj();
                  }
            }
        }
      }
      //// (whole rows of y and w, chunk by chunk: 0.5 y.cols() sum(log(w)); - 0.5 sum_i w(i) dot_self(L^-1 y.row(i)'))
      double* const work = ::nico::auto_chunking::numbers_of_the_evaluation(K * rows_of_y_in_a_chunk);
      //// (the chunk's new vars of x = L^-1 y and of w: one room of the store each, taken once, reused for every chunk, as
      ////  categorical_logit_lpmf.hpp:134-135; y is read by the solve where its values are held, never new vars of y)
      stan::math::var* const x_room
          = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(K * rows_of_y_in_a_chunk));
      stan::math::var* const W
          = w_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_y_in_a_chunk))
                       : nullptr;
      for (long s = 0; s < n; s += rows_of_y_in_a_chunk) {
            const long m = std::min(n - s, rows_of_y_in_a_chunk);
            fill_the_rows_of(w_o, w, s, m);
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            if constexpr (w_has_vars) {
                  for (long j = 0; j < m; j++) new (W + j) stan::math::var(w_o.value(s + j));
            }
            double value_of_w = 0.0;
            double value_of_the_rows = 0.0;
            stan::math::var lp_v = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                  stan::math::var lp_w = 0.0;
                  stan::math::var lp_rows = 0.0;
                  if constexpr (include_summand<propto, T_w>::value) {
                        //// (Stan's log of each of the chunk's m weights, summed one at a time: no vector of m and no copy of
                        ////  it onto the arena)
                        if constexpr (w_has_vars) {
                              stan::math::var sum_of_the_logs = 0.0;
                              for (long j = 0; j < m; j++) sum_of_the_logs += stan::math::log(W[j]);
                              lp_w = 0.5 * static_cast<double>(K) * sum_of_the_logs;
                        } else {
                              double sum_of_the_logs = 0.0;
                              for (long j = 0; j < m; j++) sum_of_the_logs += stan::math::log(w_o.value(s + j));
                              lp_w = 0.5 * static_cast<double>(K) * sum_of_the_logs;
                        }
                  }
                  if constexpr (include_summand<propto, T_y, T_w, T_covar>::value) {
                        //// (row s + j of y is column j of B: element (s + j, c) at y_values[(s + j) + c n], so a column
                        ////  stride of 1 and an element stride of n; its adjoints go to y's partials at the same places)
                        double* const y_adjoints = y_has_vars ? y_o.partials + s : nullptr;
                        const stan::math::var* const X = mdivide_left_tri_low_of_a_block_of_numbers_held_once(f,
                                                                                                             L_adjoints,
                                                                                                             y_values + s,
                                                                                                             y_adjoints,
                                                                                                             n,
                                                                                                             1,
                                                                                                             m,
                                                                                                             work,
                                                                                                             x_room);
                        stan::math::var sum_lp_vec = 0.0;
                        //// (Stan's dot_self of row j's K elements: Stan's dot_self on pieces of a fixed 48 elements when a
                        ////  chunk holds more than 48, its copy of each onto the arena of that fixed size, and Stan's square
                        ////  of each element left over, one at a go, the parts added)
                        const bool pieces_of_48 = ::nico::auto_chunking::chunk_size_of_the_model() - 1 >= 48;
                        for (long j = 0; j < m; j++) {
                              stan::math::var dot_of_the_row = 0.0;
                              long c = 0;
                              if (pieces_of_48) {
                                    for (; c + 48 <= K; c += 48) {
                                          dot_of_the_row += stan::math::dot_self(Eigen::Map<const Eigen::Matrix<stan::math::var_value<double>, 48, 1>>(X + j * K + c));
                                    }
                              }
                              for (; c < K; c++) dot_of_the_row += stan::math::square(X[j * K + c]);
                              if constexpr (w_has_vars) {
                                    sum_lp_vec += W[j] * dot_of_the_row;
                              } else {
                                    sum_lp_vec += w_o.value(s + j) * dot_of_the_row;
                              }
                        }
                        lp_rows = -0.5 * sum_lp_vec;
                  }
                  value_of_w = lp_w.val();
                  value_of_the_rows = lp_rows.val();
                  return lp_w + lp_rows;
            });
            lp_of_w += value_of_w;
            lp_of_the_rows += value_of_the_rows;
            //// (y's partials of these rows are written by the solve's node during this grad())
            lp_v.grad();
            if constexpr (w_has_vars) {
                  for (long j = 0; j < m; j++) w_o.take_the_partial(s + j, W[j].adj());
            }
      }
      }
      const double lp = lp_constant + lp_of_L + lp_of_w + lp_of_the_rows;
      const long rows[3] = {R, K * K, n};
      return p103::value_and_nodes_of_the_density(lp, o, rows, 3);

}

}  // namespace chunked_functions
}  // namespace nico
