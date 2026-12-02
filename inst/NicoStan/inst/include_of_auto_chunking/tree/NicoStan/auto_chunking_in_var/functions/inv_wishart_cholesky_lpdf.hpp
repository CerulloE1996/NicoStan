#pragma once
//// inv_wishart_cholesky_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562). Stock (stan/math/prim/prob/inv_wishart_cholesky_lpdf.hpp) has no partials of its own: its gradient is
//// Stan's autodiff through the calls of its body. So the chunks run those calls in stock's order, and every partial is
//// the partial of one call, from that call's own stock rev file, chained in the order Stan's reverse runs them (agent
//// 097, 25 Nov, A1 ruling of #2 21:44):
////   lp += k LOG_TWO (1 - 0.5 nu) - lmgamma(k, 0.5 nu)          (Stan's own scalar functions, run on nu as stock does)
////   C = mdivide_left_tri<Lower>(L_Y, L_S)                        (rev/fun/mdivide_left_tri.hpp: C = A.tri<Lower>.solve(B))
////   dot = sum_i dot_self(C.row(i).head(i + 1))                   (rev/fun/dot_self.hpp:34: v.adj += 2 res.adj v)
////   linspaced(i) = nu + 1 + i; dp = dot_product(linspaced, log(diag(L_Y)))
////                                       (rev/fun/dot_product.hpp:51-52: v1.adj += adj v2, v2.adj += adj v1; log.hpp:53-54)
////   s = sum(log(diag(L_S)))                                       (rev/fun/sum.hpp:33; log.hpp:53-54)
////   lp += -0.5 dot - dp + nu s                                   (operator*, operator-, operator+)
//// Stan's reverse runs the last first: nu s (nu.adj += s, s.adj += nu), sum, log of diag(L_S), dot_product, log of
//// diag(L_Y), linspaced (nu.adj += its adjoints), then the dot_selfs (adjC = 2 (-0.5) C on and below the diagonal) and
//// mdivide_left_tri's reverse (mdivide_left_tri.hpp:82-102): adjB = A.tri<Lower>.transpose().solve(adjC);
//// adjA = -adjB C^T, its lower triangle only, into A; adjB into B. Pass A runs the diagonal terms chunk by chunk of the
//// k diagonal rows; pass B runs the solve and its reverse chunk by chunk of the k columns of L_S. A's values are held
//// once in one k x k block (as stock's vari holds them, Map<matrix_d>(A_, M_, M_)), the factor of every solve; every
//// working matrix (the chunk's columns of C, its adjC / adjB, a piece of adjB C^T) is k x columns_of_a_chunk, one
//// block each of the store of the evaluation (numbers_of_the_evaluation), taken once and reused for every chunk,
//// the last chunk a view of it. The solves are Eigen's own triangularView solveInPlace, as stock calls them. Stan's
//// check_cholesky_factor runs on the values in place; only when one fails does Stan's own check run on the whole
//// operand, to throw Stan's message. Nothing bigger than min(50, chunk_size) is made outside the store.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multi_normal_cholesky_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_wishart_cholesky_lpdf_declared.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/lmgamma.hpp>
#include <NicoStan/auto_chunking_in_var/functions/mdivide_left_tri.hpp>
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <cmath>
#include <type_traits>

namespace nico {
namespace chunked_functions {

//// REDONE 22:0x (agent 097; #2's and #3's QC of 21:5x): no partial is written by hand. As agent 022's
//// wishart_cholesky_lpdf: each chunk makes its own vars in a nested_rev_autodiff (the engine's way of running Stan's own
//// body, operations_piece_09.hpp 2040-2052) and runs stock's own calls on them through ::nico::chunked_var::stans_own_body
//// in stock's order; grad() gives Stan's own adjoints, copied into the operand store.
////   pass A, chunks of the k diagonal rows: k LOG_TWO (1 - 0.5 nu) - lmgamma(k, 0.5 nu) (the first chunk),
////     - dot_product(linspaced_rv, log(diag(L_Y))) + nu sum(log(diag(L_S))), linspaced_rv(i) = (nu + 1) + i, on the
////     chunk's new vars of nu, L_Y(i, i) and L_S(i, i)
////   pass B, chunks of the k columns of L_S: C = mdivide_left_tri<Lower>(L_Y, block) through agent 022's block route
////     (functions/mdivide_left_tri.hpp, mdivide_left_tri_low_of_a_block_held_once: L_Y held once in the store, its
////     adjoints added into L_Y's partials by the route's own reverse, stock's), then -0.5 times stock's dot_self of
////     each row's head(i + 1), the block's share (each column's part on and below the diagonal)
//// The version of 21:5x, which wrote the chain rule by hand, is kept below as a comment.
template <bool propto, typename T_y, typename T_dof, typename T_scale>
stan::return_type_t<T_y, T_dof, T_scale> inv_wishart_cholesky_lpdf_by_chunks(const T_y& L_Y,
                                                                             const T_dof& nu,
                                                                             const T_scale& L_S) {

      using stan::math::include_summand;
      static constexpr const char* function = "inv_wishart_cholesky_lpdf";
      const long k = static_cast<long>(L_Y.rows());
      //// (Stan's checks, in Stan's order)
      stan::math::check_greater(function, "Degrees of freedom parameter", nu, k - 1);
      stan::math::check_square(function, "Cholesky random variable", L_Y);
      stan::math::check_square(function, "Cholesky Scale parameter", L_S);
      stan::math::check_size_match(function, "side length of random variable", L_Y.rows(),
                                   "side length of scale parameter", L_S.rows());
      //// (L_Y or L_S held by the engine in columns or rows (a cholesky_factor_cov parameter): read once as its own
      ////  operand in block mode, never made whole by .coeff() (a_held_matrix_read_as_its_own_operand,
      ////  multi_normal_cholesky_lpdf.hpp:88-118, as lkj_corr_lpdf.hpp:66 reads one); element (i, j) at i + j k of that
      ////  read's values, and that operand takes the place of the matrix's own below)
      operand_run_by_chunks L_Y_held;
      operand_run_by_chunks L_S_held;
      const bool L_Y_is_held = a_held_matrix_read_as_its_own_operand(L_Y, L_Y_held);
      const bool L_S_is_held = a_held_matrix_read_as_its_own_operand(L_S, L_S_held);
      const auto y_of = [&](const long i, const long j) -> double {
            return L_Y_is_held ? L_Y_held.block_values[i + j * k] : stan::math::value_of(L_Y.coeff(i, j));
      };
      const auto s_of = [&](const long i, const long j) -> double {
            return L_S_is_held ? L_S_held.block_values[i + j * k] : stan::math::value_of(L_S.coeff(i, j));
      };
      //// (Stan's check_cholesky_factor on the values in place; Stan's own check only when one fails)
      const auto passes_stans_check_of_a_cholesky_factor = [](const auto& L, const auto& value_at) {
            if (!(L.cols() <= L.rows() && L.cols() > 0)) return false;
            const long K = static_cast<long>(L.rows());
            for (long j = 0; j < static_cast<long>(L.cols()); j++) {
                  for (long i = 0; i < j && i < K; i++) {
                        if (value_at(i, j) != 0.0) return false;
                  }
                  if (j < K && !(value_at(j, j) > 0.0)) return false;
            }
            return true;
      };
      if (!passes_stans_check_of_a_cholesky_factor(L_Y, y_of)) {
            stan::math::check_cholesky_factor(function, "Cholesky random variable", L_Y);
      }
      if (!passes_stans_check_of_a_cholesky_factor(L_S, s_of)) {
            stan::math::check_cholesky_factor(function, "Cholesky Scale matrix", L_S);
      }
      constexpr bool L_Y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool L_S_has_vars = !stan::is_constant_all<T_scale>::value;
      constexpr bool nu_has_vars = !stan::is_constant_all<T_dof>::value;
      const long elements = k * k;
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements, bytes_of_a_row);
      //// (whole columns in a chunk: the calculator's chunk length over the elements, at least one column, as agent 022)
      const long columns_of_a_chunk = std::max(1L, rows_of_a_chunk / std::max(1L, k));
      //// (operand 0: L_Y's k x k vars, column-major; operand 1: L_S's; operand 2: nu)
      operand_run_by_chunks o[3] = {L_Y_has_vars ? one_operand_of_the_vars(elements) : operand_run_by_chunks{},
                                    L_S_has_vars ? one_operand_of_the_vars(elements) : operand_run_by_chunks{},
                                    operand_of(nu, elements)};
      operand_run_by_chunks& L_Y_o = o[0];
      operand_run_by_chunks& L_S_o = o[1];
      operand_run_by_chunks& nu_o = o[2];
      //// (L_Y held once in the store, agent 089's held factor, the A of every block's solve; the nodes of the vars and
      ////  their partials from 0, chunk by chunk)
      held_factor_of_a_left_solve f;
      f.K = k;
      f.rows_of_a_chunk = rows_of_a_chunk;
      f.factor = ::nico::auto_chunking::numbers_of_the_evaluation(elements);
      //// (a held matrix's own operand in the place of its operand of nodes, read and added through its block)
      if (L_Y_is_held) L_Y_o = L_Y_held;
      if (L_S_is_held) L_S_o = L_S_held;
      for (long s = 0; s < elements; s += rows_of_a_chunk) {
            const long n = std::min(elements - s, rows_of_a_chunk);
            for (long e = s; e < s + n; e++) {
                  f.factor[e] = y_of(e % k, e / k);
                  if constexpr (L_Y_has_vars) {
                        if (!L_Y_is_held) L_Y_o.nodes[e] = L_Y.coeff(e % k, e / k).vi_;
                        L_Y_o.partials[e] = 0.0;
                  }
                  if constexpr (L_S_has_vars) {
                        if (!L_S_is_held) L_S_o.nodes[e] = L_S.coeff(e % k, e / k).vi_;
                        L_S_o.partials[e] = 0.0;
                  }
            }
      }
      double* const a_adjoints = L_Y_has_vars ? L_Y_o.partials : nullptr;
      using nu_t = std::conditional_t<nu_has_vars, stan::math::var, double>;
      const double nu_val = stan::math::value_of(nu);
      double lp = 0.0;
      double d_nu = 0.0;
      //// (cut IWSC1: pure-A1 Stan rev/fun lmgamma+digamma+log on diagonals + BLAS3 TRSM forward/reverse + BLAS3 GEMM
      ////  for L_Y_o.partials (strict upper triangle zeroed once after the column loop); zero nested_rev_autodiff.
      ////  Original nested_rev_autodiff path preserved below)
      constexpr bool iwsc1_number_callbacks = true;
      if constexpr (iwsc1_number_callbacks) {
            if constexpr (include_summand<propto, T_dof>::value) {
                  lp += static_cast<double>(k) * stan::math::LOG_TWO * (1.0 - 0.5 * nu_val);
                  double lmgamma_val = static_cast<double>(k) * static_cast<double>(k - 1) * stan::math::LOG_PI_OVER_FOUR;
                  double d_lmgamma = 0.0;
                  for (long j = 1; j <= k; j++) {
                        const double arg = 0.5 * nu_val + 0.5 * static_cast<double>(1 - j);
                        lmgamma_val += stan::math::lgamma(arg);
                        if constexpr (nu_has_vars) d_lmgamma += stan::math::digamma(arg);
                  }
                  lp -= lmgamma_val;
                  if constexpr (nu_has_vars) {
                        d_nu += -0.5 * static_cast<double>(k) * stan::math::LOG_TWO - 0.5 * d_lmgamma;
                  }
            }
            if constexpr (include_summand<propto, T_dof, T_scale, T_y>::value) {
                  double dot_diag = 0.0;
                  double sum_log_s = 0.0;
                  for (long i = 0; i < k; i++) {
                        const double y_ii = f.factor[i + i * k];
                        const double s_ii = s_of(i, i);
                        const double log_y_ii = stan::math::log(y_ii);
                        const double log_s_ii = stan::math::log(s_ii);
                        const double linspaced_i = nu_val + 1.0 + static_cast<double>(i);
                        dot_diag += linspaced_i * log_y_ii;
                        sum_log_s += log_s_ii;
                        if constexpr (nu_has_vars) d_nu += -log_y_ii + log_s_ii;
                        if constexpr (L_Y_has_vars) L_Y_o.partials[i + i * k] += -linspaced_i / y_ii;
                        if constexpr (L_S_has_vars) L_S_o.partials[i + i * k] += nu_val / s_ii;
                  }
                  lp += -dot_diag + nu_val * sum_log_s;
                  double* const work = ::nico::auto_chunking::numbers_of_the_evaluation(k * columns_of_a_chunk);
                  double* const B_adjoints
                      = (L_Y_has_vars || L_S_has_vars) ? ::nico::auto_chunking::numbers_of_the_evaluation(k * columns_of_a_chunk) : nullptr;
                  const Eigen::Map<const Eigen::Matrix<double, -1, -1>> L_Y_mat(f.factor, k, k);
                  for (long c0 = 0; c0 < k; c0 += columns_of_a_chunk) {
                        const long m = std::min(k - c0, columns_of_a_chunk);
                        for (long j = 0; j < m; j++) {
                              for (long i = 0; i < k; i++) work[j * k + i] = s_of(i, c0 + j);
                        }
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> C_mat(work, k, m);
                        L_Y_mat.template triangularView<Eigen::Lower>().solveInPlace(C_mat);
                        double dot_LYinvLS = 0.0;
                        for (long j = 0; j < m; j++) {
                              const long c = c0 + j;
                              if constexpr (L_Y_has_vars || L_S_has_vars) {
                                    for (long e = 0; e < c; e++) B_adjoints[j * k + e] = 0.0;
                              }
                              for (long e = c; e < k; e++) {
                                    const double c_ej = work[j * k + e];
                                    dot_LYinvLS += c_ej * c_ej;
                                    if constexpr (L_Y_has_vars || L_S_has_vars) B_adjoints[j * k + e] = -c_ej;
                              }
                        }
                        lp += -0.5 * dot_LYinvLS;
                        if constexpr (L_Y_has_vars || L_S_has_vars) {
                              Eigen::Map<Eigen::Matrix<double, -1, -1>> G_mat(B_adjoints, k, m);
                              L_Y_mat.template triangularView<Eigen::Lower>().transpose().solveInPlace(G_mat);
                              if constexpr (L_S_has_vars) {
                                    for (long j = 0; j < m; j++) {
                                          for (long i = 0; i < k; i++) L_S_o.partials[(c0 + j) * k + i] += B_adjoints[j * k + i];
                                    }
                              }
                              if constexpr (L_Y_has_vars) {
                                    Eigen::Map<Eigen::Matrix<double, -1, -1>>(a_adjoints, k, k).noalias()
                                        -= G_mat * C_mat.transpose();
                              }
                        }
                  }
                  if constexpr (L_Y_has_vars) {
                        for (long j = 0; j < k; j++) {
                              for (long i = 0; i < j; i++) a_adjoints[i + j * k] = 0.0;
                        }
                  }
            }
            if constexpr (nu_has_vars) {
                  nu_o.take_the_partial(0, d_nu);
            }
            return stan::math::var(new node_of_a_function_run_by_chunks<3>(lp, o, elements, rows_of_a_chunk));
      }
      //// (pass A: the chunks of the k diagonal rows; the chunk's diagonal vars of L_Y and L_S: one room of the store each,
      ////  taken once, reused for every chunk, as categorical_logit_lpmf.hpp:134-135)
      stan::math::var* const y_diagonal
          = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(columns_of_a_chunk));
      stan::math::var* const s_diagonal
          = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(columns_of_a_chunk));
      for (long s = 0; s < k; s += columns_of_a_chunk) {
            const long m = std::min(k - s, columns_of_a_chunk);
            const bool first_chunk = (s == 0);
            ::nico::auto_chunking::inside_the_engine in_a_chunk; const stan::math::nested_rev_autodiff nested;
            nu_t nu_v = nu_val;
            for (long i = 0; i < m; i++) {
                  new (y_diagonal + i) stan::math::var(f.factor[(s + i) + (s + i) * k]);
                  new (s_diagonal + i) stan::math::var(s_of(s + i, s + i));
            }
            stan::math::var lp_chunk = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                  stan::math::var lp_v = 0.0;
                  if constexpr (include_summand<propto, T_dof>::value) {
                        if (first_chunk) {
                              lp_v += k * stan::math::LOG_TWO * (1 - 0.5 * nu_v);
                              lp_v -= stan::math::lmgamma(static_cast<int>(k), 0.5 * nu_v);
                        }
                  }
                  if constexpr (include_summand<propto, T_dof, T_scale, T_y>::value) {
                        const auto nu_plus_1 = nu_v + 1;
                        stan::math::var dot_of_the_chunk = 0.0;
                        stan::math::var sum_of_the_chunk = 0.0;
                        for (long i = 0; i < m; i++) {
                              const auto linspaced_i = nu_plus_1 + (s + i);
                              dot_of_the_chunk += linspaced_i * stan::math::log(y_diagonal[i]);
                              sum_of_the_chunk += stan::math::log(s_diagonal[i]);
                        }
                        lp_v += -dot_of_the_chunk + nu_v * sum_of_the_chunk;
                  }
                  return lp_v;
            });
            lp += lp_chunk.val();
            lp_chunk.grad();
            if constexpr (nu_has_vars) d_nu += nu_v.adj();
            for (long i = 0; i < m; i++) {
                  if constexpr (L_Y_has_vars) L_Y_o.partials[(s + i) + (s + i) * k] += y_diagonal[i].adj();
                  if constexpr (L_S_has_vars) L_S_o.partials[(s + i) + (s + i) * k] += s_diagonal[i].adj();
            }
      }
      //// (pass B: the chunks of the k columns of L_S, B = the block's columns as new vars of the chunk)
      if constexpr (include_summand<propto, T_dof, T_scale, T_y>::value) {
            double* const work = ::nico::auto_chunking::numbers_of_the_evaluation(k * columns_of_a_chunk);
            //// (the block's numbers of L_S and their adjoints, and the vars of C: one room of the store each, taken once,
            ////  reused for every block, as categorical_logit_lpmf.hpp:134-135; L_S's block is read by the solve alone, as
            ////  the numbers it is, never new vars of it; its adjoints are added into L_S's partials after the block)
            double* const B_values = ::nico::auto_chunking::numbers_of_the_evaluation(k * columns_of_a_chunk);
            double* const B_adjoints = ::nico::auto_chunking::numbers_of_the_evaluation(k * columns_of_a_chunk);
            double* const B_adjoints_or_none = L_S_has_vars ? B_adjoints : nullptr;
            stan::math::var* const c_room
                = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(k * columns_of_a_chunk));
            for (long c0 = 0; c0 < k; c0 += columns_of_a_chunk) {
                  const long m = std::min(k - c0, columns_of_a_chunk);
                  ::nico::auto_chunking::inside_the_engine in_a_chunk; const stan::math::nested_rev_autodiff nested;
                  //// (cut IWS1: L_S of numbers is read by the solve where it is, L_S.data() + c0 k, element stride 1 and
                  ////  column stride k, the solve's own strided form (it copies them into work itself); the route's gate
                  ////  admits for numbers only a plain matrix or a Map of one (prim/prob/inv_wishart_cholesky_lpdf.hpp
                  ////  :57-60); before, every block was first copied into B_values, kept for L_S of vars)
                  // for (long j = 0; j < m; j++) {
                  //       for (long i = 0; i < k; i++) {
                  //             B_values[j * k + i] = s_of(i, c0 + j);
                  //       }
                  // }
                  const double* const B_of_the_block = [&]() -> const double* {
                        if constexpr (L_S_has_vars) {
                              for (long j = 0; j < m; j++) {
                                    for (long i = 0; i < k; i++) {
                                          B_values[j * k + i] = s_of(i, c0 + j);
                                    }
                              }
                              return B_values;
                        } else {
                              return L_S.data() + c0 * k;
                        }
                  }();
                  stan::math::var lp_block = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                        // const stan::math::var* const C = mdivide_left_tri_low_of_a_block_of_numbers_held_once(f, a_adjoints, B_values, B_adjoints_or_none, 1, k, m, work, c_room);
                        const stan::math::var* const C = mdivide_left_tri_low_of_a_block_of_numbers_held_once(f, a_adjoints, B_of_the_block, B_adjoints_or_none, 1, k, m, work, c_room);
                        stan::math::var dot_LYinvLS = 0.0;
                        //// (Stan's dot_self of each column's k - c lower elements: Stan's dot_self on pieces of a fixed 48
                        ////  elements when a chunk holds more than 48, its copy of each onto the arena of that fixed size, and
                        ////  Stan's square of each element left over, one at a go, the parts added)
                        const bool pieces_of_48 = ::nico::auto_chunking::chunk_size_of_the_model() - 1 >= 48;
                        for (long j = 0; j < m; j++) {
                              const long c = c0 + j;
                              long e = c;
                              if (pieces_of_48) {
                                    for (; e + 48 <= k; e += 48) {
                                          dot_LYinvLS += stan::math::dot_self(Eigen::Map<const Eigen::Matrix<stan::math::var_value<double>, 48, 1>>(C + j * k + e));
                                    }
                              }
                              for (; e < k; e++) dot_LYinvLS += stan::math::square(C[j * k + e]);
                        }
                        return -0.5 * dot_LYinvLS;
                  });
                  lp += lp_block.val();
                  lp_block.grad();
                  if constexpr (L_S_has_vars) {
                        for (long j = 0; j < m; j++) {
                              for (long i = 0; i < k; i++) L_S_o.partials[(c0 + j) * k + i] += B_adjoints[j * k + i];
                        }
                  }
            }
      }
      if constexpr (nu_has_vars) {
            nu_o.take_the_partial(0, d_nu);
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(lp, o, elements, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
