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

/* (the version of 21:5x, the chain rule written by hand; kept as a comment, agent 097, 22:0x)
template <bool propto, typename T_y, typename T_dof, typename T_scale>
stan::return_type_t<T_y, T_dof, T_scale> inv_wishart_cholesky_lpdf_by_chunks_with_its_derived_partials(const T_y& L_Y,
                                                                             const T_dof& nu,
                                                                             const T_scale& L_S) {

      using stan::math::include_summand;
      using T_return = stan::return_type_t<T_y, T_dof, T_scale>;
      using block_t = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
      using const_block_t = Eigen::Map<const Eigen::Matrix<double, -1, -1>>;
      static constexpr const char* function = "inv_wishart_cholesky_lpdf";
      const long k = static_cast<long>(L_Y.rows());
      //// (Stan's checks, in Stan's order)
      stan::math::check_greater(function, "Degrees of freedom parameter", nu, k - 1);
      stan::math::check_square(function, "Cholesky random variable", L_Y);
      stan::math::check_square(function, "Cholesky Scale parameter", L_S);
      stan::math::check_size_match(function, "side length of random variable", L_Y.rows(),
                                   "side length of scale parameter", L_S.rows());
      //// (Stan's check_cholesky_factor on the values in place: columns <= rows, columns > 0, zero above the diagonal,
      ////  a positive diagonal)
      const auto passes_stans_check_of_a_cholesky_factor = [](const auto& L) {
            if (!(L.cols() <= L.rows() && L.cols() > 0)) return false;
            const long K = static_cast<long>(L.rows());
            for (long j = 0; j < static_cast<long>(L.cols()); j++) {
                  for (long i = 0; i < j && i < K; i++) {
                        if (stan::math::value_of(L.coeff(i, j)) != 0.0) return false;
                  }
                  if (j < K && !(stan::math::value_of(L.coeff(j, j)) > 0.0)) return false;
            }
            return true;
      };
      if (!passes_stans_check_of_a_cholesky_factor(L_Y)) {
            stan::math::check_cholesky_factor(function, "Cholesky random variable", L_Y);
      }
      if (!passes_stans_check_of_a_cholesky_factor(L_S)) {
            stan::math::check_cholesky_factor(function, "Cholesky Scale matrix", L_S);
      }
      T_return lp(0.0);
      if constexpr (include_summand<propto, T_dof>::value) {
            lp += k * stan::math::LOG_TWO * (1 - 0.5 * nu);
            lp -= stan::math::lmgamma(static_cast<int>(k), 0.5 * nu);
      }
      if constexpr (!include_summand<propto, T_dof, T_scale, T_y>::value) {
            return lp;
      }
      constexpr bool L_Y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool L_S_has_vars = !stan::is_constant_all<T_scale>::value;
      constexpr bool nu_has_vars = !stan::is_constant_all<T_dof>::value;
      const long elements = k * k;
      //// (the chunks cut the k columns of the solve and the k rows of the diagonal; a column is k elements of each
      ////  matrix)
      const long bytes_of_a_row = k * (bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale>());
      const long columns_of_a_chunk = rows_of_a_chunk_by_the_calculator(k, bytes_of_a_row);
      //// (operand 0: L_Y's k x k vars, column-major; operand 1: L_S's; operand 2: nu; their nodes and partials in the
      ////  store of the evaluation, the one operand of a multivariate density, multi_normal_cholesky_lpdf.hpp)
      operand_run_by_chunks o[3] = {L_Y_has_vars ? one_operand_of_the_vars(elements) : operand_run_by_chunks{},
                                    L_S_has_vars ? one_operand_of_the_vars(elements) : operand_run_by_chunks{},
                                    operand_of(nu, elements)};
      operand_run_by_chunks& L_Y_o = o[0];
      operand_run_by_chunks& L_S_o = o[1];
      operand_run_by_chunks& nu_o = o[2];
      //// (A's values held once, the factor of every solve; the three working blocks, k x columns_of_a_chunk each)
      double* const A_numbers = ::nico::auto_chunking::numbers_of_the_evaluation(elements);
      double* const C_numbers = ::nico::auto_chunking::numbers_of_the_evaluation(k * columns_of_a_chunk);
      double* const adj_numbers = ::nico::auto_chunking::numbers_of_the_evaluation(k * columns_of_a_chunk);
      double* const piece_numbers
          = L_Y_has_vars ? ::nico::auto_chunking::numbers_of_the_evaluation(k * columns_of_a_chunk) : nullptr;
      const const_block_t A(A_numbers, k, k);
      //// (set up, chunk by chunk of columns: the nodes of the vars, their partials zeroed, A's values into its block)
      for (long s = 0; s < k; s += columns_of_a_chunk) {
            const long m = std::min(k - s, columns_of_a_chunk);
            for (long e = s * k; e < (s + m) * k; e++) {
                  A_numbers[e] = stan::math::value_of(L_Y.coeff(e % k, e / k));
                  if constexpr (L_Y_has_vars) {
                        L_Y_o.nodes[e] = L_Y.coeff(e % k, e / k).vi_;
                        L_Y_o.partials[e] = 0.0;
                  }
                  if constexpr (L_S_has_vars) {
                        L_S_o.nodes[e] = L_S.coeff(e % k, e / k).vi_;
                        L_S_o.partials[e] = 0.0;
                  }
            }
      }
      const double nu_val = stan::math::value_of(nu);
      //// (pass A, chunk by chunk of the k diagonal rows: Stan's linspaced, log(diag(L_Y)), dot_product, log(diag(L_S)),
      ////  sum, forward; then their reverse in Stan's order)
      double dp = 0.0;
      double s_log_diag_L_S = 0.0;
      double nu_partial = 0.0;
      for (long s = 0; s < k; s += columns_of_a_chunk) {
            const long m = std::min(k - s, columns_of_a_chunk);
            for (long i = s; i < s + m; i++) {
                  const double linspaced_i = nu_val + 1 + i;
                  const double y_ii = A(i, i);
                  const double log_y_ii = std::log(y_ii);
                  dp += linspaced_i * log_y_ii;
                  s_log_diag_L_S += std::log(stan::math::value_of(L_S.coeff(i, i)));
            }
      }
      for (long s = 0; s < k; s += columns_of_a_chunk) {
            const long m = std::min(k - s, columns_of_a_chunk);
            for (long i = s; i < s + m; i++) {
                  const double linspaced_i = nu_val + 1 + i;
                  const double y_ii = A(i, i);
                  const double s_ii = stan::math::value_of(L_S.coeff(i, i));
                  //// (nu s: nu.adj += s (once, below), s.adj = nu; sum's partial (sum.hpp:33): log(L_S(i, i)).adj = s.adj;
                  ////  log's partial (log.hpp:53-54): L_S(i, i).adj += log.adj / L_S(i, i))
                  if constexpr (L_S_has_vars) {
                        L_S_o.partials[i + i * k] += nu_val / s_ii;
                  }
                  //// (- dp: dp.adj = -1; dot_product's partials (dot_product.hpp:51-52): linspaced(i).adj += -1 log(L_Y(i, i)),
                  ////  log(L_Y(i, i)).adj += -1 linspaced(i); log's partial: L_Y(i, i).adj += log.adj / L_Y(i, i))
                  if constexpr (L_Y_has_vars) {
                        L_Y_o.partials[i + i * k] += (-1.0 * linspaced_i) / y_ii;
                  }
                  //// (linspaced(i) = nu_plus_1 + i, nu_plus_1 = nu + 1: nu.adj += linspaced(i).adj)
                  nu_partial += -1.0 * std::log(y_ii);
            }
      }
      nu_partial += s_log_diag_L_S;
      //// (pass B, chunk by chunk of the k columns of L_S: Stan's C = A^-1 B on the chunk's columns, the dot_selfs' share
      ////  of them, then the reverse of the dot_selfs and of mdivide_left_tri on the same columns)
      double dot_LYinvLS = 0.0;
      for (long s = 0; s < k; s += columns_of_a_chunk) {
            const long m = std::min(k - s, columns_of_a_chunk);
            block_t C(C_numbers, k, m);
            block_t adj(adj_numbers, k, m);
            for (long jj = 0; jj < m; jj++) {
                  for (long i = 0; i < k; i++) C(i, jj) = stan::math::value_of(L_S.coeff(i, s + jj));
            }
            //// (mdivide_left_tri.hpp:71: c_map = a_map.triangularView<Lower>().solve(c_map), Eigen's own solve)
            A.template triangularView<Eigen::Lower>().solveInPlace(C);
            //// (dot_self(C.row(i).head(i + 1)): the chunk's elements on and below the diagonal; its partial
            ////  (dot_self.hpp:34) with res.adj = -0.5 (operator* of -0.5 dot): adjC = 2 (-0.5) C there, 0 above)
            for (long jj = 0; jj < m; jj++) {
                  const long j = s + jj;
                  for (long i = 0; i < k; i++) {
                        if (i >= j) {
                              dot_LYinvLS += C(i, jj) * C(i, jj);
                              adj(i, jj) = 2.0 * (-0.5) * C(i, jj);
                        } else {
                              adj(i, jj) = 0.0;
                        }
                  }
            }
            //// (mdivide_left_tri.hpp:82-85: adjB = A.triangularView<Lower>().transpose().solve(adjC), in place)
            A.template triangularView<Eigen::Lower>().transpose().solveInPlace(adj);
            //// (mdivide_left_tri.hpp:102: B.adj += adjB)
            if constexpr (L_S_has_vars) {
                  for (long jj = 0; jj < m; jj++) {
                        for (long i = 0; i < k; i++) L_S_o.partials[i + (s + jj) * k] += adj(i, jj);
                  }
            }
            //// (mdivide_left_tri.hpp:86-93: adjA = -adjB C^T, its lower triangle into A; the chunk's share, a piece of
            ////  columns_of_a_chunk columns of adjA at a time, Eigen's own product into the piece's block)
            if constexpr (L_Y_has_vars) {
                  for (long t = 0; t < k; t += columns_of_a_chunk) {
                        const long mt = std::min(k - t, columns_of_a_chunk);
                        block_t piece(piece_numbers, k, mt);
                        piece.noalias() = -adj * C.middleRows(t, mt).transpose();
                        for (long jj = 0; jj < mt; jj++) {
                              const long j = t + jj;
                              for (long i = j; i < k; i++) L_Y_o.partials[i + j * k] += piece(i, jj);
                        }
                  }
            }
      }
      if constexpr (nu_has_vars) {
            take_the_partials_of_the_chunk(nu_o, 0, 1, nu_partial);
      }
      //// (lp += -0.5 dot - dp + nu s, Stan's expression in its order)
      const double value = -0.5 * dot_LYinvLS - dp + nu_val * s_log_diag_L_S;
      return lp + stan::math::var(new node_of_a_function_run_by_chunks<3>(value, o, elements, columns_of_a_chunk * k));

}
*/

}  // namespace chunked_functions
}  // namespace nico
