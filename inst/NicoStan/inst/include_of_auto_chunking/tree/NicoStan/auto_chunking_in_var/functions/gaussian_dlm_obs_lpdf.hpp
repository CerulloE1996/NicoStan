#pragma once
//// gaussian_dlm_obs_lpdf with V a column, chunk by chunk over the columns of y (cut GD1, d766ab3d's lap87 finding;
//// his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562). Stock: stan/math/prim/prob/gaussian_dlm_obs_lpdf.hpp,
//// its second overload (:221-305): its size checks and value checks in its order, then the sequential Kalman filter,
//// for each column i of y: m = G m; C = quad_form_sym(C, G') + W; for each row j: f = F_j . m;
//// Q = trace_quad_form(C, F_j) + V_j (Q0 positive at i = 0); Q_inv = 1 / Q; e = y(j, i) - f;
//// A = (C F_j) Q_inv; m += A e; C -= Q (A A'); C = 0.5 (C + C'); lp -= 0.5 (log(Q) + square(e) Q_inv).
//// With vars, stock's numbers are those of Stan's reverse functions: rev multiply (G m.val(), C.val() F_j), rev
//// quad_form (quad_form.hpp compute: B' A B, then 0.5 (Cd + Cd') into its own M), rev trace_quad_form (prim :31,
//// B.cwiseProduct(A B).sum()), rev dot_product (:57-58, v1.dot(v2.val())). The forward here runs them as Eigen's own
//// products on Maps of rooms of the store; C = 0.5 * (C + transpose(C)) is Eigen's assignment in place of an
//// expression that reads C, column-major, so each coefficient reads the ones already written before it, as here.
//// Forward: the columns of y in chunks (multi_gp_lpdf.hpp:51-53's form), in numbers, lp summed in stock's order, the
//// (m, C) at the start of each chunk kept in one block of the store. Reverse, when an operand holds vars, as
//// poisson_binomial_lpmf.hpp:122-152: chunks from the last, each under inside_the_engine and nested autodiff, new vars
//// of the chunk's first (m, C), of F, G, V, W when they hold vars, and of the chunk's columns of y when y holds vars;
//// stock's step on them, Stan's own operations on stan::math::var one coefficient at a go; grad of the chunk's lp
//// plus the end (m, C) dotted with the adjoints carried from the chunk after; the partials added into the operands'
//// partials; the first (m, C)'s adjoints carried to the chunk before, and at chunk 0 into m0's and C0's partials.
//// One node an operand with vars. Every block is taken from the store of the evaluation once, before the loops;
//// nothing is made in them.
#include <NicoStan/auto_chunking_in_var/functions/lkj_corr_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gaussian_dlm_obs_lpdf_declared.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <algorithm>
#include <cmath>
#include <new>
#include <type_traits>

namespace nico {
namespace chunked_functions {

namespace pieces_of_gaussian_dlm_obs {

//// (Stan's check_pos_semidefinite, prim/err/check_pos_semidefinite.hpp, step for step on a block of values: symmetric,
////  rows positive, no NaN, the test of a matrix of one row, then Eigen's own LDLT (ldlt_in_place_of_a_block, the
////  algorithm ldlt() runs) on a copy in the store, and stock's test: info() not Success, or a number of vectorD below 0)
inline void check_pos_semidefinite_of_the_values(const char* function,
                                                 const char* name,
                                                 const double* values,
                                                 const long rows,
                                                 const long cols) {

      const Eigen::Map<const Eigen::Matrix<double, -1, -1>> y_ref(values, rows, cols);
      stan::math::check_symmetric(function, name, y_ref);
      stan::math::check_positive(function, name, "rows", y_ref.rows());
      stan::math::check_not_nan(function, name, y_ref);
      if (y_ref.rows() == 1 && !(y_ref(0, 0) >= 0.0)) {
            stan::math::throw_domain_error(function, name, "is not positive semi-definite.", "");
      }
      double* const copy = ::nico::auto_chunking::numbers_of_the_evaluation(rows * rows);
      for (long e = 0; e < rows * rows; e++) copy[e] = values[e];
      Eigen::Map<Eigen::Matrix<double, -1, -1>> factor(copy, rows, rows);
      int* transpositions_of_the_factor = nullptr;
      bool factor_is_positive = false;
      const bool factored = ldlt_in_place_of_a_block(factor, transpositions_of_the_factor, factor_is_positive);
      if (!factored || (factor.diagonal().array() < 0.0).any()) {
            stan::math::throw_domain_error(function, name, "is not positive semi-definite.", "");
      }

}

//// (the operand's vars of the chunk when it holds vars, else its values)
template <bool has_vars>
inline auto pointer_of_the_operand(const stan::math::var* vars,
                                   const double* values) {

      if constexpr (has_vars) {
            return vars;
      } else {
            return values;
      }

}

//// (stock's C = 0.5 * (C + transpose(C)), :298: Eigen's assignment in place, column by column, each coefficient
////  (k, l) from C(k, l) and C(l, k) as they stand when it is reached)
template <typename S>
inline void stans_half_of_C_plus_its_transpose_in_place(S* C,
                                                        const long n) {

      for (long l = 0; l < n; l++) {
            for (long k = 0; k < n; k++) C[k + l * n] = 0.5 * (C[k + l * n] + C[l + k * n]);
      }

}

//// (one column i of y in numbers, stock's loop body (:285-302) with the numbers of Stan's reverse functions, each an
////  Eigen expression on Maps of rooms of the store; m, C the state in place; a, GC, ret, CF rooms; F (n by r), G and
////  its transpose Gt (n by n), W (n by n) column-major, V (r), y_column (r); quad_form_sym's check_symmetric of C and
////  the Q0 check as stock makes them)
inline void one_column_of_stans_filter_in_numbers(const char* function,
                                                  const long n,
                                                  const long r,
                                                  const bool the_first_column,
                                                  double* m,
                                                  double* C,
                                                  double* a,
                                                  double* GC,
                                                  double* ret,
                                                  double* CF,
                                                  const double* F,
                                                  const double* G,
                                                  const double* Gt,
                                                  const double* V,
                                                  const double* W,
                                                  const double* y_column,
                                                  double& lp) {

      Eigen::Map<Eigen::Matrix<double, -1, 1>> m_m(m, n);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> a_m(a, n);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> CF_m(CF, n);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> C_m(C, n, n);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> GC_m(GC, n, n);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> ret_m(ret, n, n);
      const Eigen::Map<const Eigen::Matrix<double, -1, -1>> G_m(G, n, n);
      const Eigen::Map<const Eigen::Matrix<double, -1, -1>> Gt_m(Gt, n, n);
      const Eigen::Map<const Eigen::Matrix<double, -1, -1>> W_m(W, n, n);
      //// m = multiply(G_ref, m): rev multiply's G * m.val()
      a_m.noalias() = G_m * m_m;
      m_m = a_m;
      //// C = quad_form_sym(C, transpose(G_ref)) + W_ref: its check_symmetric; rev quad_form's B' A B with B = G',
      //// left product first; M = 0.5 (Cd + Cd'); then + W
      stan::math::check_symmetric("quad_form_sym", "A", C_m);
      GC_m.noalias() = Gt_m.transpose() * C_m;
      ret_m.noalias() = GC_m * Gt_m;
      C_m = 0.5 * (ret_m + ret_m.transpose()) + W_m;
      for (long j = 0; j < r; j++) {
            const Eigen::Map<const Eigen::Matrix<double, -1, 1>> Fj(F + j * n, n);
            //// f = dot_product(Fj, m): rev dot_product's Fj.dot(m.val())
            const double f = Fj.dot(m_m);
            //// Q = trace_quad_form(C, Fj) + V_ref.coeff(j): B.cwiseProduct(A * B).sum()
            CF_m.noalias() = C_m * Fj;
            const double Q = Fj.cwiseProduct(CF_m).sum() + V[j];
            if (the_first_column) stan::math::check_positive(function, "Q0", Q);
            const double Q_inv = 1.0 / Q;
            //// e = y_ref.coeff(j, i) - f
            const double e = y_column[j] - f;
            //// A = multiply(multiply(C, Fj), Q_inv): C.val() * Fj made again, then times Q_inv
            CF_m.noalias() = C_m * Fj;
            a_m = CF_m * Q_inv;
            //// m += multiply(A, e)
            m_m += a_m * e;
            //// C -= multiply(Q, multiply(A, transpose(A))): the outer product A A', then Q times it
            GC_m.noalias() = a_m * a_m.transpose();
            C_m -= Q * GC_m;
            //// C = 0.5 * (C + transpose(C))
            stans_half_of_C_plus_its_transpose_in_place(C, n);
            //// lp -= 0.5 * (log(Q) + square(e) * Q_inv)
            lp -= 0.5 * (stan::math::log(Q) + stan::math::square(e) * Q_inv);
      }

}

//// (the same column on vars for the reverse: Stan's own operations on stan::math::var, one coefficient at a go, in
////  the rooms m, C, a, GC, ret, CF; F, G, V, W, y_column vars or numbers)
template <typename SF, typename SG, typename SV, typename SW, typename SY>
inline void one_column_of_stans_filter_on_vars(const long n,
                                               const long r,
                                               stan::math::var* m,
                                               stan::math::var* C,
                                               stan::math::var* a,
                                               stan::math::var* GC,
                                               stan::math::var* ret,
                                               stan::math::var* CF,
                                               const SF* F,
                                               const SG* G,
                                               const SV* V,
                                               const SW* W,
                                               const SY* y_column,
                                               stan::math::var& lp) {

      //// m = G m
      for (long k = 0; k < n; k++) {
            stan::math::var sum = G[k] * m[0];
            for (long l = 1; l < n; l++) sum += G[k + l * n] * m[l];
            a[k] = sum;
      }
      for (long k = 0; k < n; k++) m[k] = a[k];
      //// C = 0.5 (ret + ret') + W with ret = (G C) G'
      for (long l = 0; l < n; l++) {
            for (long k = 0; k < n; k++) {
                  stan::math::var sum = G[k] * C[l * n];
                  for (long q = 1; q < n; q++) sum += G[k + q * n] * C[q + l * n];
                  GC[k + l * n] = sum;
            }
      }
      for (long l = 0; l < n; l++) {
            for (long k = 0; k < n; k++) {
                  stan::math::var sum = GC[k] * G[l];
                  for (long q = 1; q < n; q++) sum += GC[k + q * n] * G[l + q * n];
                  ret[k + l * n] = sum;
            }
      }
      for (long l = 0; l < n; l++) {
            for (long k = 0; k < n; k++) C[k + l * n] = 0.5 * (ret[k + l * n] + ret[l + k * n]) + W[k + l * n];
      }
      for (long j = 0; j < r; j++) {
            const SF* const Fj = F + j * n;
            stan::math::var f = Fj[0] * m[0];
            for (long k = 1; k < n; k++) f += Fj[k] * m[k];
            for (long k = 0; k < n; k++) {
                  stan::math::var sum = C[k] * Fj[0];
                  for (long l = 1; l < n; l++) sum += C[k + l * n] * Fj[l];
                  CF[k] = sum;
            }
            stan::math::var trace = Fj[0] * CF[0];
            for (long k = 1; k < n; k++) trace += Fj[k] * CF[k];
            const stan::math::var Q = trace + V[j];
            const stan::math::var Q_inv = 1.0 / Q;
            const stan::math::var e = y_column[j] - f;
            for (long k = 0; k < n; k++) {
                  stan::math::var sum = C[k] * Fj[0];
                  for (long l = 1; l < n; l++) sum += C[k + l * n] * Fj[l];
                  a[k] = sum * Q_inv;
            }
            for (long k = 0; k < n; k++) m[k] += a[k] * e;
            for (long l = 0; l < n; l++) {
                  for (long k = 0; k < n; k++) C[k + l * n] -= Q * (a[k] * a[l]);
            }
            stans_half_of_C_plus_its_transpose_in_place(C, n);
            lp -= 0.5 * (stan::math::log(Q) + stan::math::square(e) * Q_inv);
      }

}

}  // namespace pieces_of_gaussian_dlm_obs

template <bool propto, typename T_y, typename T_F, typename T_G, typename T_V, typename T_W, typename T_m0,
          typename T_C0>
stan::return_type_t<T_y, T_F, T_G, T_V, T_W, T_m0, T_C0> gaussian_dlm_obs_lpdf_by_chunks(const T_y& y,
                                                                                       const T_F& F,
                                                                                       const T_G& G,
                                                                                       const T_V& V,
                                                                                       const T_W& W,
                                                                                       const T_m0& m0,
                                                                                       const T_C0& C0) {

      namespace p103 = pieces_of_agent_103;
      namespace pg = pieces_of_gaussian_dlm_obs;
      static constexpr const char* function = "gaussian_dlm_obs_lpdf";
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool F_has_vars = !stan::is_constant_all<T_F>::value;
      constexpr bool G_has_vars = !stan::is_constant_all<T_G>::value;
      constexpr bool V_has_vars = !stan::is_constant_all<T_V>::value;
      constexpr bool W_has_vars = !stan::is_constant_all<T_W>::value;
      constexpr bool m0_has_vars = !stan::is_constant_all<T_m0>::value;
      constexpr bool C0_has_vars = !stan::is_constant_all<T_C0>::value;
      //// (stock's size checks, :238-244)
      stan::math::check_size_match(function, "columns of F", F.cols(), "rows of y", y.rows());
      stan::math::check_size_match(function, "rows of F", F.rows(), "rows of G", G.rows());
      stan::math::check_size_match(function, "rows of G", G.rows(), "columns of G", G.cols());
      stan::math::check_size_match(function, "size of V", V.size(), "rows of y", y.rows());
      stan::math::check_size_match(function, "rows of W", W.rows(), "rows of G", G.rows());
      stan::math::check_size_match(function, "size of m0", m0.size(), "rows of G", G.rows());
      stan::math::check_size_match(function, "rows of C0", C0.rows(), "rows of G", G.rows());
      const long r = static_cast<long>(y.rows());
      const long T = static_cast<long>(y.cols());
      const long n = static_cast<long>(G.rows());
      const long R = r * T;
      const long W_rows = static_cast<long>(W.rows());
      const long W_cols = static_cast<long>(W.cols());
      const long C0_rows = static_cast<long>(C0.rows());
      const long C0_cols = static_cast<long>(C0.cols());
      const long rows_of_a_chunk = std::max(1L, rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>()));
      //// (cut GD1 c, cdb946f3's FASTER WAY: the columns of a chunk from the calculator over the bytes one column's reverse
      ////  makes, so a chunk is his bytes of the real work: the varis of one_column_of_stans_filter_on_vars counted from
      ////  its lines, 4 n^3 + 3 n^2 - n + r (9 n^2 + 5 n + 7), each the tree's bytes of a var; before, y's bytes alone)
      //// const long columns_of_a_chunk = std::max(1L, rows_of_a_chunk / std::max(1L, r));
      const long varis_of_a_column = 4 * n * n * n + 3 * n * n - n + r * (9 * n * n + 5 * n + 7);
      const long bytes_of_a_column = std::max(1L, varis_of_a_column) * bytes_of_a_row_of<Eigen::Matrix<stan::math::var, -1, 1>>();
      const long columns_of_a_chunk = std::max(1L, rows_of_a_chunk_by_the_calculator(T, bytes_of_a_column));
      //// (the seven operands and their rows in rooms of the store, as one_operand_of_the_vars takes its own)
      constexpr long numbers_of_an_operand = (sizeof(operand_run_by_chunks) + sizeof(double) - 1) / sizeof(double);
      operand_run_by_chunks* const o
          = reinterpret_cast<operand_run_by_chunks*>(::nico::auto_chunking::numbers_of_the_evaluation(7 * numbers_of_an_operand));
      new (o + 0) operand_run_by_chunks(y_has_vars ? one_operand_of_the_vars(std::max(1L, R)) : operand_run_by_chunks{});
      new (o + 1) operand_run_by_chunks(F_has_vars ? one_operand_of_the_vars(std::max(1L, n * r)) : operand_run_by_chunks{});
      new (o + 2) operand_run_by_chunks(G_has_vars ? one_operand_of_the_vars(std::max(1L, n * n)) : operand_run_by_chunks{});
      new (o + 3) operand_run_by_chunks(operand_of(V, r));
      new (o + 4) operand_run_by_chunks(W_has_vars ? one_operand_of_the_vars(std::max(1L, W_rows * W_cols)) : operand_run_by_chunks{});
      new (o + 5) operand_run_by_chunks(operand_of(m0, n));
      new (o + 6) operand_run_by_chunks(C0_has_vars ? one_operand_of_the_vars(std::max(1L, C0_rows * C0_cols)) : operand_run_by_chunks{});
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& F_o = o[1];
      operand_run_by_chunks& G_o = o[2];
      operand_run_by_chunks& V_o = o[3];
      operand_run_by_chunks& W_o = o[4];
      operand_run_by_chunks& m0_o = o[5];
      operand_run_by_chunks& C0_o = o[6];
      //// (the values (and the nodes, partials zeroed) of each operand in one block of the store)
      double* const y_values = p103::values_and_nodes_of_a_matrix(y, y_o, rows_of_a_chunk);
      double* const F_values = p103::values_and_nodes_of_a_matrix(F, F_o, rows_of_a_chunk);
      double* const G_values = p103::values_and_nodes_of_a_matrix(G, G_o, rows_of_a_chunk);
      double* const V_values = ::nico::auto_chunking::numbers_of_the_evaluation(std::max(1L, r));
      for (long s = 0; s < r; s += rows_of_a_chunk) {
            const long k = std::min(r - s, rows_of_a_chunk);
            fill_the_rows_of(V_o, V, s, k);
            for (long i = s; i < s + k; i++) V_values[i] = V_o.value(i);
      }
      double* const W_values = p103::values_and_nodes_of_a_matrix(W, W_o, rows_of_a_chunk);
      double* const m0_values = ::nico::auto_chunking::numbers_of_the_evaluation(std::max(1L, n));
      for (long s = 0; s < n; s += rows_of_a_chunk) {
            const long k = std::min(n - s, rows_of_a_chunk);
            fill_the_rows_of(m0_o, m0, s, k);
            for (long i = s; i < s + k; i++) m0_values[i] = m0_o.value(i);
      }
      double* const C0_values = p103::values_and_nodes_of_a_matrix(C0, C0_o, rows_of_a_chunk);
      //// (stock's value checks in its order, :254-266, on the blocks)
      if (!p103::values_are_finite(y_values, R)) {
            stan::math::check_finite(function, "y", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(y_values, r, T));
      }
      if (!p103::values_are_finite(F_values, n * r)) {
            stan::math::check_finite(function, "F", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(F_values, n, r));
      }
      if (!p103::values_are_finite(G_values, n * n)) {
            stan::math::check_finite(function, "G", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(G_values, n, n));
      }
      stan::math::check_nonnegative(function, "V", Eigen::Map<const Eigen::Matrix<double, -1, 1>>(V_values, r));
      stan::math::check_finite(function, "V", Eigen::Map<const Eigen::Matrix<double, -1, 1>>(V_values, r));
      pg::check_pos_semidefinite_of_the_values(function, "W", W_values, W_rows, W_cols);
      stan::math::check_finite(function, "W", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(W_values, W_rows, W_cols));
      stan::math::check_finite(function, "m0", Eigen::Map<const Eigen::Matrix<double, -1, 1>>(m0_values, n));
      pg::check_pos_semidefinite_of_the_values(function, "C0", C0_values, C0_rows, C0_cols);
      stan::math::check_finite(function, "C0", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(C0_values, C0_rows, C0_cols));
      if (T == 0 || r == 0) {
            return 0.0;
      }
      double lp = 0.0;
      if constexpr (stan::math::include_summand<propto>::value) {
            lp -= stan::math::HALF_LOG_TWO_PI * static_cast<double>(r) * static_cast<double>(T);
      }
      if constexpr (stan::math::include_summand<propto, T_y, T_F, T_G, T_V, T_W, T_m0, T_C0>::value) {
            const long n_chunks = (T + columns_of_a_chunk - 1) / columns_of_a_chunk;
            const long state = n + n * n;
            //// (the (m, C) at the start of each chunk, G' (stock's transpose(G_ref), the B of quad_form), and the
            ////  forward's rooms, taken once)
            double* const kept = ::nico::auto_chunking::numbers_of_the_evaluation(n_chunks * state);
            double* const Gt_values = ::nico::auto_chunking::numbers_of_the_evaluation(n * n);
            for (long l = 0; l < n; l++) {
                  for (long k = 0; k < n; k++) Gt_values[k + l * n] = G_values[l + k * n];
            }
            double* const m_d = ::nico::auto_chunking::numbers_of_the_evaluation(n);
            double* const C_d = ::nico::auto_chunking::numbers_of_the_evaluation(n * n);
            double* const a_d = ::nico::auto_chunking::numbers_of_the_evaluation(n);
            double* const GC_d = ::nico::auto_chunking::numbers_of_the_evaluation(n * n);
            double* const ret_d = ::nico::auto_chunking::numbers_of_the_evaluation(n * n);
            double* const CF_d = ::nico::auto_chunking::numbers_of_the_evaluation(n);
            //// (m{m0_ref}, C{C0_ref})
            for (long k = 0; k < n; k++) m_d[k] = m0_values[k];
            for (long e = 0; e < n * n; e++) C_d[e] = C0_values[e];
            for (long c = 0; c < n_chunks; c++) {
                  const long s = c * columns_of_a_chunk;
                  const long nc = std::min(T - s, columns_of_a_chunk);
                  for (long k = 0; k < n; k++) kept[c * state + k] = m_d[k];
                  for (long e = 0; e < n * n; e++) kept[c * state + n + e] = C_d[e];
                  for (long i = s; i < s + nc; i++) {
                        pg::one_column_of_stans_filter_in_numbers(function, n, r, i == 0, m_d, C_d, a_d, GC_d, ret_d, CF_d,
                                                                  F_values, G_values, Gt_values, V_values, W_values,
                                                                  y_values + i * r, lp);
                  }
            }
            //// (the reverse, chunks from the last; the rooms of vars taken once, as categorical_logit_lpmf.hpp:134-135)
            stan::math::var* const m_first = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(n));
            stan::math::var* const C_first = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(n * n));
            stan::math::var* const m_v = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(n));
            stan::math::var* const C_v = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(n * n));
            stan::math::var* const a_v = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(n));
            stan::math::var* const GC_v = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(n * n));
            stan::math::var* const ret_v = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(n * n));
            stan::math::var* const CF_v = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(n));
            stan::math::var* const F_v
                = F_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(n * r)) : nullptr;
            stan::math::var* const G_v
                = G_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(n * n)) : nullptr;
            stan::math::var* const V_v
                = V_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(r)) : nullptr;
            stan::math::var* const W_v
                = W_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(n * n)) : nullptr;
            stan::math::var* const y_v
                = y_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(r * columns_of_a_chunk))
                             : nullptr;
            double* const adjoint_of_m = ::nico::auto_chunking::numbers_of_the_evaluation(n);
            double* const adjoint_of_C = ::nico::auto_chunking::numbers_of_the_evaluation(n * n);
            double* const partial_of_V = V_has_vars ? ::nico::auto_chunking::numbers_of_the_evaluation(r) : nullptr;
            for (long k = 0; k < n; k++) adjoint_of_m[k] = 0.0;
            for (long e = 0; e < n * n; e++) adjoint_of_C[e] = 0.0;
            if constexpr (V_has_vars) {
                  for (long j = 0; j < r; j++) partial_of_V[j] = 0.0;
            }
            for (long c = n_chunks - 1; c >= 0; c--) {
                  const long s = c * columns_of_a_chunk;
                  const long nc = std::min(T - s, columns_of_a_chunk);
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  for (long k = 0; k < n; k++) new (m_first + k) stan::math::var(kept[c * state + k]);
                  for (long e = 0; e < n * n; e++) new (C_first + e) stan::math::var(kept[c * state + n + e]);
                  for (long k = 0; k < n; k++) new (m_v + k) stan::math::var(m_first[k]);
                  for (long e = 0; e < n * n; e++) new (C_v + e) stan::math::var(C_first[e]);
                  for (long k = 0; k < n; k++) new (a_v + k) stan::math::var(m_first[k]);
                  for (long e = 0; e < n * n; e++) new (GC_v + e) stan::math::var(C_first[e]);
                  for (long e = 0; e < n * n; e++) new (ret_v + e) stan::math::var(C_first[e]);
                  for (long k = 0; k < n; k++) new (CF_v + k) stan::math::var(m_first[k]);
                  if constexpr (F_has_vars) {
                        for (long e = 0; e < n * r; e++) new (F_v + e) stan::math::var(F_values[e]);
                  }
                  if constexpr (G_has_vars) {
                        for (long e = 0; e < n * n; e++) new (G_v + e) stan::math::var(G_values[e]);
                  }
                  if constexpr (V_has_vars) {
                        for (long j = 0; j < r; j++) new (V_v + j) stan::math::var(V_values[j]);
                  }
                  if constexpr (W_has_vars) {
                        for (long e = 0; e < n * n; e++) new (W_v + e) stan::math::var(W_values[e]);
                  }
                  if constexpr (y_has_vars) {
                        for (long e = 0; e < r * nc; e++) new (y_v + e) stan::math::var(y_values[s * r + e]);
                  }
                  const auto* const F_p = pg::pointer_of_the_operand<F_has_vars>(F_v, F_values);
                  const auto* const G_p = pg::pointer_of_the_operand<G_has_vars>(G_v, G_values);
                  const auto* const V_p = pg::pointer_of_the_operand<V_has_vars>(V_v, V_values);
                  const auto* const W_p = pg::pointer_of_the_operand<W_has_vars>(W_v, W_values);
                  const auto* const y_p = pg::pointer_of_the_operand<y_has_vars>(y_v, y_values + s * r);
                  stan::math::var seeded = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                        stan::math::var lp_of_the_chunk = 0.0;
                        for (long q = 0; q < nc; q++) {
                              pg::one_column_of_stans_filter_on_vars(n, r, m_v, C_v, a_v, GC_v, ret_v, CF_v, F_p, G_p, V_p,
                                                                     W_p, y_p + q * r, lp_of_the_chunk);
                        }
                        stan::math::var dotted = lp_of_the_chunk;
                        for (long k = 0; k < n; k++) dotted += adjoint_of_m[k] * m_v[k];
                        for (long e = 0; e < n * n; e++) dotted += adjoint_of_C[e] * C_v[e];
                        return dotted;
                  });
                  seeded.grad();
                  if constexpr (F_has_vars) {
                        for (long e = 0; e < n * r; e++) F_o.partials[e] += F_v[e].adj();
                  }
                  if constexpr (G_has_vars) {
                        for (long e = 0; e < n * n; e++) G_o.partials[e] += G_v[e].adj();
                  }
                  if constexpr (V_has_vars) {
                        for (long j = 0; j < r; j++) partial_of_V[j] += V_v[j].adj();
                  }
                  if constexpr (W_has_vars) {
                        for (long e = 0; e < n * n; e++) W_o.partials[e] += W_v[e].adj();
                  }
                  if constexpr (y_has_vars) {
                        for (long e = 0; e < r * nc; e++) y_o.partials[s * r + e] = y_v[e].adj();
                  }
                  for (long k = 0; k < n; k++) adjoint_of_m[k] = m_first[k].adj();
                  for (long e = 0; e < n * n; e++) adjoint_of_C[e] = C_first[e].adj();
            }
            if constexpr (V_has_vars) {
                  for (long j = 0; j < r; j++) V_o.take_the_partial(j, partial_of_V[j]);
            }
            if constexpr (m0_has_vars) {
                  for (long k = 0; k < n; k++) m0_o.take_the_partial(k, adjoint_of_m[k]);
            }
            if constexpr (C0_has_vars) {
                  for (long e = 0; e < n * n; e++) C0_o.partials[e] = adjoint_of_C[e];
            }
      }
      long* const rows = reinterpret_cast<long*>(::nico::auto_chunking::numbers_of_the_evaluation(7));
      rows[0] = R;
      rows[1] = n * r;
      rows[2] = n * n;
      rows[3] = r;
      rows[4] = W_rows * W_cols;
      rows[5] = n;
      rows[6] = C0_rows * C0_cols;
      return p103::value_and_nodes_of_the_density(lp, o, rows, 7);

}

}  // namespace chunked_functions
}  // namespace nico
