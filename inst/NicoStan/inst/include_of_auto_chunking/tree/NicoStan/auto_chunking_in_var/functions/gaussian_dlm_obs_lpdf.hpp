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
                        //// (one column i of y in numbers, stock's loop body (:285-302) with the numbers of Stan's reverse
                        ////  functions, each an Eigen expression on Maps of the rooms; m_d, C_d the state in place)
                        Eigen::Map<Eigen::Matrix<double, -1, 1>> m_m(m_d, n);
                        Eigen::Map<Eigen::Matrix<double, -1, 1>> a_m(a_d, n);
                        Eigen::Map<Eigen::Matrix<double, -1, 1>> CF_m(CF_d, n);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> C_m(C_d, n, n);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> GC_m(GC_d, n, n);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> ret_m(ret_d, n, n);
                        const Eigen::Map<const Eigen::Matrix<double, -1, -1>> G_m(G_values, n, n);
                        const Eigen::Map<const Eigen::Matrix<double, -1, -1>> Gt_m(Gt_values, n, n);
                        const Eigen::Map<const Eigen::Matrix<double, -1, -1>> W_m(W_values, n, n);
                        const double* const y_column = y_values + i * r;
                        //// m = multiply(G_ref, m): rev multiply's G * m.val()
                        a_m.noalias() = G_m * m_m;
                        m_m = a_m;
                        //// C = quad_form_sym(C, transpose(G_ref)) + W_ref: its check_symmetric; rev quad_form's B' A B with
                        //// B = G', left product first; M = 0.5 (Cd + Cd'); then + W
                        stan::math::check_symmetric("quad_form_sym", "A", C_m);
                        GC_m.noalias() = Gt_m.transpose() * C_m;
                        ret_m.noalias() = GC_m * Gt_m;
                        C_m = 0.5 * (ret_m + ret_m.transpose()) + W_m;
                        for (long j = 0; j < r; j++) {
                              const Eigen::Map<const Eigen::Matrix<double, -1, 1>> Fj(F_values + j * n, n);
                              //// f = dot_product(Fj, m): rev dot_product's Fj.dot(m.val())
                              const double f = Fj.dot(m_m);
                              //// Q = trace_quad_form(C, Fj) + V_ref.coeff(j): B.cwiseProduct(A * B).sum()
                              CF_m.noalias() = C_m * Fj;
                              const double Q = Fj.cwiseProduct(CF_m).sum() + V_values[j];
                              if (i == 0) stan::math::check_positive(function, "Q0", Q);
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
                              pg::stans_half_of_C_plus_its_transpose_in_place(C_d, n);
                              //// lp -= 0.5 * (log(Q) + square(e) * Q_inv)
                              lp -= 0.5 * (stan::math::log(Q) + stan::math::square(e) * Q_inv);
                        }
                  }
            }
            //// (cut GD2: checkpointed chunk forward replay on doubles into chunk_tape + exact Stan rev/core+rev/fun
            ////  chain() callbacks on doubles including exact reverse of stans_half_of_C_plus_its_transpose_in_place
            ////  and Eigen noalias matrix multiplies; zero nested_rev_autodiff and zero per-column variable nodes.
            ////  Original nested_rev_autodiff path preserved below)
            constexpr bool gd2_number_callbacks = true;
            if constexpr (gd2_number_callbacks) {
                  constexpr bool any_has_vars
                      = y_has_vars || F_has_vars || G_has_vars || V_has_vars || W_has_vars || m0_has_vars || C0_has_vars;
                  if constexpr (!any_has_vars) {
                        return lp;
                  } else {
                        double* const adjoint_of_m = ::nico::auto_chunking::numbers_of_the_evaluation(n);
                        double* const adjoint_of_C = ::nico::auto_chunking::numbers_of_the_evaluation(n * n);
                        double* const partial_of_V = V_has_vars ? ::nico::auto_chunking::numbers_of_the_evaluation(r) : nullptr;
                        for (long k = 0; k < n; k++) adjoint_of_m[k] = 0.0;
                        for (long e = 0; e < n * n; e++) adjoint_of_C[e] = 0.0;
                        if constexpr (V_has_vars) {
                              for (long j = 0; j < r; j++) partial_of_V[j] = 0.0;
                        }
                        const long obs_stride = n + n * n + 2 * n + 3;
                        const long col_stride = n + 2 * n * n + r * obs_stride;
                        double* const chunk_tape
                            = ::nico::auto_chunking::numbers_of_the_evaluation(std::max(1L, columns_of_a_chunk * col_stride));
                        const Eigen::Map<const Eigen::Matrix<double, -1, -1>> G_m(G_values, n, n);
                        const Eigen::Map<const Eigen::Matrix<double, -1, -1>> Gt_m(Gt_values, n, n);
                        const Eigen::Map<const Eigen::Matrix<double, -1, -1>> W_m(W_values, n, n);
                        Eigen::Map<Eigen::Matrix<double, -1, 1>> m_m(m_d, n);
                        Eigen::Map<Eigen::Matrix<double, -1, 1>> a_m(a_d, n);
                        Eigen::Map<Eigen::Matrix<double, -1, 1>> CF_m(CF_d, n);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> C_m(C_d, n, n);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> GC_m(GC_d, n, n);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> ret_m(ret_d, n, n);
                        for (long c = n_chunks - 1; c >= 0; c--) {
                              const long s = c * columns_of_a_chunk;
                              const long nc = std::min(T - s, columns_of_a_chunk);
                              for (long k = 0; k < n; k++) m_d[k] = kept[c * state + k];
                              for (long e = 0; e < n * n; e++) C_d[e] = kept[c * state + n + e];
                              for (long q = 0; q < nc; q++) {
                                    double* const col_rec = chunk_tape + q * col_stride;
                                    for (long k = 0; k < n; k++) col_rec[k] = m_d[k];
                                    for (long e = 0; e < n * n; e++) col_rec[n + e] = C_d[e];
                                    a_m.noalias() = G_m * m_m;
                                    m_m = a_m;
                                    GC_m.noalias() = Gt_m.transpose() * C_m;
                                    for (long e = 0; e < n * n; e++) col_rec[n + n * n + e] = GC_d[e];
                                    ret_m.noalias() = GC_m * Gt_m;
                                    C_m = 0.5 * (ret_m + ret_m.transpose()) + W_m;
                                    double* const obs_base = col_rec + n + 2 * n * n;
                                    const double* const y_column = y_values + (s + q) * r;
                                    for (long j = 0; j < r; j++) {
                                          double* const obs = obs_base + j * obs_stride;
                                          double* const m_j = obs;
                                          double* const C_j = obs + n;
                                          double* const CF_j = obs + n + n * n;
                                          double* const A_j = obs + n + n * n + n;
                                          double* const sc_j = obs + n + n * n + 2 * n;
                                          for (long k = 0; k < n; k++) m_j[k] = m_d[k];
                                          for (long e = 0; e < n * n; e++) C_j[e] = C_d[e];
                                          const Eigen::Map<const Eigen::Matrix<double, -1, 1>> Fj(F_values + j * n, n);
                                          const double f_j = Fj.dot(m_m);
                                          CF_m.noalias() = C_m * Fj;
                                          for (long k = 0; k < n; k++) CF_j[k] = CF_d[k];
                                          const double Q_j = Fj.cwiseProduct(CF_m).sum() + V_values[j];
                                          const double Q_inv_j = 1.0 / Q_j;
                                          const double e_j = y_column[j] - f_j;
                                          a_m = CF_m * Q_inv_j;
                                          for (long k = 0; k < n; k++) A_j[k] = a_d[k];
                                          sc_j[0] = Q_j;
                                          sc_j[1] = Q_inv_j;
                                          sc_j[2] = e_j;
                                          m_m += a_m * e_j;
                                          GC_m.noalias() = a_m * a_m.transpose();
                                          C_m -= Q_j * GC_m;
                                          pg::stans_half_of_C_plus_its_transpose_in_place(C_d, n);
                                    }
                              }
                              for (long q = nc - 1; q >= 0; q--) {
                                    const double* const col_rec = chunk_tape + q * col_stride;
                                    const double* const obs_base = col_rec + n + 2 * n * n;
                                    for (long j = r - 1; j >= 0; j--) {
                                          const double* const obs = obs_base + j * obs_stride;
                                          const double* const m_j = obs;
                                          const double* const C_j = obs + n;
                                          const double* const CF_j = obs + n + n * n;
                                          const double* const A_j = obs + n + n * n + n;
                                          const double* const sc_j = obs + n + n * n + 2 * n;
                                          const double Q_j = sc_j[0];
                                          const double Q_inv_j = sc_j[1];
                                          const double e_j = sc_j[2];
                                          const double* const Fj = F_values + j * n;
                                          double adj_Q = -0.5 / Q_j;
                                          double adj_Q_inv = -0.5 * (e_j * e_j);
                                          double adj_e = -e_j * Q_inv_j;
                                          for (long l = n - 1; l >= 0; l--) {
                                                for (long k = n - 1; k >= 0; k--) {
                                                      const double g = adjoint_of_C[k + l * n];
                                                      adjoint_of_C[k + l * n] = 0.0;
                                                      adjoint_of_C[k + l * n] += 0.5 * g;
                                                      adjoint_of_C[l + k * n] += 0.5 * g;
                                                }
                                          }
                                          for (long k = 0; k < n; k++) a_d[k] = 0.0;
                                          for (long l = 0; l < n; l++) {
                                                for (long k = 0; k < n; k++) {
                                                      const double g = -adjoint_of_C[k + l * n];
                                                      adj_Q += g * (A_j[k] * A_j[l]);
                                                      a_d[k] += g * Q_j * A_j[l];
                                                      a_d[l] += g * Q_j * A_j[k];
                                                }
                                          }
                                          for (long k = 0; k < n; k++) {
                                                a_d[k] += adjoint_of_m[k] * e_j;
                                                adj_e += adjoint_of_m[k] * A_j[k];
                                          }
                                          for (long k = 0; k < n; k++) {
                                                adj_Q_inv += a_d[k] * CF_j[k];
                                                const double g_k = a_d[k] * Q_inv_j;
                                                for (long l = 0; l < n; l++) {
                                                      adjoint_of_C[k + l * n] += g_k * Fj[l];
                                                      if constexpr (F_has_vars) F_o.partials[j * n + l] += g_k * C_j[k + l * n];
                                                }
                                          }
                                          if constexpr (y_has_vars) y_o.partials[(s + q) * r + j] = adj_e;
                                          const double adj_f = -adj_e;
                                          adj_Q -= adj_Q_inv / (Q_j * Q_j);
                                          if constexpr (V_has_vars) partial_of_V[j] += adj_Q;
                                          for (long k = 0; k < n; k++) {
                                                if constexpr (F_has_vars) F_o.partials[j * n + k] += adj_Q * CF_j[k];
                                                const double adj_CF_k = adj_Q * Fj[k];
                                                for (long l = 0; l < n; l++) {
                                                      adjoint_of_C[k + l * n] += adj_CF_k * Fj[l];
                                                      if constexpr (F_has_vars) F_o.partials[j * n + l] += adj_CF_k * C_j[k + l * n];
                                                }
                                          }
                                          for (long k = 0; k < n; k++) {
                                                adjoint_of_m[k] += adj_f * Fj[k];
                                                if constexpr (F_has_vars) F_o.partials[j * n + k] += adj_f * m_j[k];
                                          }
                                    }
                                    if constexpr (W_has_vars) {
                                          for (long e = 0; e < n * n; e++) W_o.partials[e] += adjoint_of_C[e];
                                    }
                                    for (long l = 0; l < n; l++) {
                                          for (long k = 0; k < n; k++) {
                                                ret_d[k + l * n] = 0.5 * (adjoint_of_C[k + l * n] + adjoint_of_C[l + k * n]);
                                          }
                                    }
                                    const Eigen::Map<const Eigen::Matrix<double, -1, -1>> GC_saved(col_rec + n + n * n, n, n);
                                    const Eigen::Map<const Eigen::Matrix<double, -1, -1>> C_in_saved(col_rec + n, n, n);
                                    const Eigen::Map<const Eigen::Matrix<double, -1, 1>> m_in_saved(col_rec, n);
                                    GC_m.noalias() = ret_m * G_m;
                                    if constexpr (G_has_vars) {
                                          Eigen::Map<Eigen::Matrix<double, -1, -1>>(G_o.partials, n, n).noalias()
                                              += ret_m.transpose() * GC_saved;
                                    }
                                    Eigen::Map<Eigen::Matrix<double, -1, -1>>(adjoint_of_C, n, n).noalias()
                                        = G_m.transpose() * GC_m;
                                    if constexpr (G_has_vars) {
                                          Eigen::Map<Eigen::Matrix<double, -1, -1>>(G_o.partials, n, n).noalias()
                                              += GC_m * C_in_saved.transpose();
                                    }
                                    for (long k = 0; k < n; k++) CF_d[k] = adjoint_of_m[k];
                                    Eigen::Map<Eigen::Matrix<double, -1, 1>>(adjoint_of_m, n).noalias()
                                        = G_m.transpose() * CF_m;
                                    if constexpr (G_has_vars) {
                                          Eigen::Map<Eigen::Matrix<double, -1, -1>>(G_o.partials, n, n).noalias()
                                              += CF_m * m_in_saved.transpose();
                                    }
                              }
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
                        long* const rows_gd2 = reinterpret_cast<long*>(::nico::auto_chunking::numbers_of_the_evaluation(7));
                        rows_gd2[0] = R;
                        rows_gd2[1] = n * r;
                        rows_gd2[2] = n * n;
                        rows_gd2[3] = r;
                        rows_gd2[4] = W_rows * W_cols;
                        rows_gd2[5] = n;
                        rows_gd2[6] = C0_rows * C0_cols;
                        return p103::value_and_nodes_of_the_density(lp, o, rows_gd2, 7);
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
                              //// (the same column on vars for the reverse: Stan's own operations on stan::math::var, one
                              ////  coefficient at a go, in the rooms m_v, C_v, a_v, GC_v, ret_v, CF_v)
                              const auto* const y_column = y_p + q * r;
                              //// m = G m
                              for (long k = 0; k < n; k++) {
                                    stan::math::var sum = G_p[k] * m_v[0];
                                    for (long l = 1; l < n; l++) sum += G_p[k + l * n] * m_v[l];
                                    a_v[k] = sum;
                              }
                              for (long k = 0; k < n; k++) m_v[k] = a_v[k];
                              //// C = 0.5 (ret + ret') + W with ret = (G C) G'
                              for (long l = 0; l < n; l++) {
                                    for (long k = 0; k < n; k++) {
                                          stan::math::var sum = G_p[k] * C_v[l * n];
                                          for (long u = 1; u < n; u++) sum += G_p[k + u * n] * C_v[u + l * n];
                                          GC_v[k + l * n] = sum;
                                    }
                              }
                              for (long l = 0; l < n; l++) {
                                    for (long k = 0; k < n; k++) {
                                          stan::math::var sum = GC_v[k] * G_p[l];
                                          for (long u = 1; u < n; u++) sum += GC_v[k + u * n] * G_p[l + u * n];
                                          ret_v[k + l * n] = sum;
                                    }
                              }
                              for (long l = 0; l < n; l++) {
                                    for (long k = 0; k < n; k++) C_v[k + l * n] = 0.5 * (ret_v[k + l * n] + ret_v[l + k * n]) + W_p[k + l * n];
                              }
                              for (long j = 0; j < r; j++) {
                                    const auto* const Fj = F_p + j * n;
                                    stan::math::var f = Fj[0] * m_v[0];
                                    for (long k = 1; k < n; k++) f += Fj[k] * m_v[k];
                                    for (long k = 0; k < n; k++) {
                                          stan::math::var sum = C_v[k] * Fj[0];
                                          for (long l = 1; l < n; l++) sum += C_v[k + l * n] * Fj[l];
                                          CF_v[k] = sum;
                                    }
                                    stan::math::var trace = Fj[0] * CF_v[0];
                                    for (long k = 1; k < n; k++) trace += Fj[k] * CF_v[k];
                                    const stan::math::var Q = trace + V_p[j];
                                    const stan::math::var Q_inv = 1.0 / Q;
                                    const stan::math::var e = y_column[j] - f;
                                    for (long k = 0; k < n; k++) {
                                          stan::math::var sum = C_v[k] * Fj[0];
                                          for (long l = 1; l < n; l++) sum += C_v[k + l * n] * Fj[l];
                                          a_v[k] = sum * Q_inv;
                                    }
                                    for (long k = 0; k < n; k++) m_v[k] += a_v[k] * e;
                                    for (long l = 0; l < n; l++) {
                                          for (long k = 0; k < n; k++) C_v[k + l * n] -= Q * (a_v[k] * a_v[l]);
                                    }
                                    pg::stans_half_of_C_plus_its_transpose_in_place(C_v, n);
                                    lp_of_the_chunk -= 0.5 * (stan::math::log(Q) + stan::math::square(e) * Q_inv);
                              }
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

//// ---- Cut GD1 b: V a matrix, stock's first overload (prim :69-184), on GD1's form. Per column i, with vars stock's
//// ---- numbers are those of Stan's reverse functions and of its prim inverse_spd on stan::math::var: a = G m;
//// ---- R = quad_form_sym(C, G') + W; f = F' a; Q = quad_form_sym(R, F) + V; Q_inv = inverse_spd(Q); e = y_i - f;
//// ---- A = (R F) Q_inv; m = a + A e; C = R - quad_form_sym(Q, A'); lp -= 0.5 (log_determinant_spd(Q)
//// ---- + trace_quad_form(Q_inv, e)). The numbers' inverse_spd is functions/inverse_spd.hpp's own forward of stock on
//// ---- vars (IS3, :582-668); log_determinant_spd's LDLT is of Q's numbers (rev log_determinant_spd :15-36), Eigen's
//// ---- on doubles (ldlt_steps_in_the_store). A transposed operand stock's rev functions copy plain first (G', F', A')
//// ---- is copied into a room, so each product is the kernel stock runs (cdb946f3's point of 12:2x).
namespace pieces_of_gaussian_dlm_obs {

//// (the rooms of one column with V a matrix: numbers, taken once before the loops; the factor of Q's LDLT used for the
////  solve and the second factor of log_determinant_spd, with their temps and transpositions)
struct rooms_of_a_column_with_a_matrix_V {

      double* a;
      double* R;
      double* GC;
      double* ret;
      double* f;
      double* FR;
      double* Qd;
      double* Q;
      double* factor;
      double* factor_of_the_log_determinant;
      double* temp;
      int* transpositions;
      int* transpositions_of_the_log_determinant;
      double* Q_inv;
      double* e;
      double* RF;
      double* A;
      double* Ae;
      double* At;
      double* AQ;
      double* AQAt;
      double* Qe;
      long kc;
      long mc;

};

//// (the rooms of one column with V a matrix on vars, for the reverse)
struct rooms_of_a_column_with_a_matrix_V_on_vars {

      stan::math::var* a;
      stan::math::var* R;
      stan::math::var* GC;
      stan::math::var* ret;
      stan::math::var* f;
      stan::math::var* FR;
      stan::math::var* Q;
      stan::math::var* factor;
      stan::math::var* temp;
      int* transpositions;
      stan::math::var* Q_inv;
      stan::math::var* e;
      stan::math::var* RF;
      stan::math::var* A;
      stan::math::var* AQ;
      stan::math::var* AQAt;

};

//// (Eigen's ldlt_inplace<Lower>::unblocked on a room of vars, what stock's inverse_spd runs on stan::math::var (LDLT.h),
////  its transpositions and temp in rooms; true when Eigen's info() would be Success)
inline bool ldlt_of_a_room_of_vars(stan::math::var* factor,
                                   stan::math::var* temp_room,
                                   int* transpositions_of_the_factor,
                                   const long k,
                                   Eigen::internal::SignMatrix& sign) {

      Eigen::Map<Eigen::Matrix<stan::math::var, -1, -1>> mat(factor, k, k);
      Eigen::Map<Eigen::Matrix<stan::math::var, -1, 1>> temp(temp_room, k);
      transpositions_in_the_storage_made_once transpositions{transpositions_of_the_factor, k};
      sign = Eigen::internal::ZeroSign;
      return Eigen::internal::ldlt_inplace<Eigen::Lower>::unblocked(mat, transpositions, temp, sign);

}

}  // namespace pieces_of_gaussian_dlm_obs

template <bool propto, typename T_y, typename T_F, typename T_G, typename T_V, typename T_W, typename T_m0,
          typename T_C0>
stan::return_type_t<T_y, T_F, T_G, T_V, T_W, T_m0, T_C0> gaussian_dlm_obs_lpdf_with_a_matrix_V_by_chunks(const T_y& y,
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
      //// (stock's size checks, :84-90)
      stan::math::check_size_match(function, "columns of F", F.cols(), "rows of y", y.rows());
      stan::math::check_size_match(function, "rows of F", F.rows(), "rows of G", G.rows());
      stan::math::check_size_match(function, "rows of V", V.rows(), "rows of y", y.rows());
      stan::math::check_size_match(function, "rows of W", W.rows(), "rows of G", G.rows());
      stan::math::check_size_match(function, "size of m0", m0.size(), "rows of G", G.rows());
      stan::math::check_size_match(function, "rows of C0", C0.rows(), "rows of G", G.rows());
      stan::math::check_square(function, "G", G);
      const long r = static_cast<long>(y.rows());
      const long T = static_cast<long>(y.cols());
      const long n = static_cast<long>(G.rows());
      const long R = r * T;
      const long V_rows = static_cast<long>(V.rows());
      const long V_cols = static_cast<long>(V.cols());
      const long W_rows = static_cast<long>(W.rows());
      const long W_cols = static_cast<long>(W.cols());
      const long C0_rows = static_cast<long>(C0.rows());
      const long C0_cols = static_cast<long>(C0.cols());
      const long rows_of_a_chunk = std::max(1L, rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>()));
      //// (GD1 c's form: the columns of a chunk from the calculator over the bytes one column's reverse makes; the varis of
      ////  one_column_of_stans_filter_with_a_matrix_V_on_vars, an upper count of its products, solves and LDLTs)
      const long varis_of_a_column = 4 * n * n * n + 6 * n * n * r + 6 * n * r * r + 3 * r * r * r + 6 * n * n + 13 * r * r
                                     + 4 * n * r + 6 * r + n + 5;
      const long bytes_of_a_column = std::max(1L, varis_of_a_column) * bytes_of_a_row_of<Eigen::Matrix<stan::math::var, -1, 1>>();
      const long columns_of_a_chunk = std::max(1L, rows_of_a_chunk_by_the_calculator(T, bytes_of_a_column));
      //// (the seven operands and their rows in rooms of the store, as GD1)
      constexpr long numbers_of_an_operand = (sizeof(operand_run_by_chunks) + sizeof(double) - 1) / sizeof(double);
      operand_run_by_chunks* const o
          = reinterpret_cast<operand_run_by_chunks*>(::nico::auto_chunking::numbers_of_the_evaluation(7 * numbers_of_an_operand));
      new (o + 0) operand_run_by_chunks(y_has_vars ? one_operand_of_the_vars(std::max(1L, R)) : operand_run_by_chunks{});
      new (o + 1) operand_run_by_chunks(F_has_vars ? one_operand_of_the_vars(std::max(1L, n * r)) : operand_run_by_chunks{});
      new (o + 2) operand_run_by_chunks(G_has_vars ? one_operand_of_the_vars(std::max(1L, n * n)) : operand_run_by_chunks{});
      new (o + 3) operand_run_by_chunks(V_has_vars ? one_operand_of_the_vars(std::max(1L, V_rows * V_cols)) : operand_run_by_chunks{});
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
      double* const y_values = p103::values_and_nodes_of_a_matrix(y, y_o, rows_of_a_chunk);
      double* const F_values = p103::values_and_nodes_of_a_matrix(F, F_o, rows_of_a_chunk);
      double* const G_values = p103::values_and_nodes_of_a_matrix(G, G_o, rows_of_a_chunk);
      double* const V_values = p103::values_and_nodes_of_a_matrix(V, V_o, rows_of_a_chunk);
      double* const W_values = p103::values_and_nodes_of_a_matrix(W, W_o, rows_of_a_chunk);
      double* const m0_values = ::nico::auto_chunking::numbers_of_the_evaluation(std::max(1L, n));
      for (long s = 0; s < n; s += rows_of_a_chunk) {
            const long k = std::min(n - s, rows_of_a_chunk);
            fill_the_rows_of(m0_o, m0, s, k);
            for (long i = s; i < s + k; i++) m0_values[i] = m0_o.value(i);
      }
      double* const C0_values = p103::values_and_nodes_of_a_matrix(C0, C0_o, rows_of_a_chunk);
      //// (stock's value checks in its order, :100-112, on the blocks)
      if (!p103::values_are_finite(y_values, R)) {
            stan::math::check_finite(function, "y", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(y_values, r, T));
      }
      if (!p103::values_are_finite(F_values, n * r)) {
            stan::math::check_finite(function, "F", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(F_values, n, r));
      }
      if (!p103::values_are_finite(G_values, n * n)) {
            stan::math::check_finite(function, "G", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(G_values, n, n));
      }
      stan::math::check_finite(function, "V", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(V_values, V_rows, V_cols));
      pg::check_pos_semidefinite_of_the_values(function, "V", V_values, V_rows, V_cols);
      stan::math::check_finite(function, "W", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(W_values, W_rows, W_cols));
      pg::check_pos_semidefinite_of_the_values(function, "W", W_values, W_rows, W_cols);
      stan::math::check_finite(function, "m0", Eigen::Map<const Eigen::Matrix<double, -1, 1>>(m0_values, n));
      pg::check_pos_semidefinite_of_the_values(function, "C0", C0_values, C0_rows, C0_cols);
      stan::math::check_finite(function, "C0", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(C0_values, C0_rows, C0_cols));
      if (R == 0) {
            return 0.0;
      }
      double lp = 0.0;
      if constexpr (stan::math::include_summand<propto>::value) {
            lp -= stan::math::HALF_LOG_TWO_PI * static_cast<double>(r) * static_cast<double>(T);
      }
      if constexpr (stan::math::include_summand<propto, T_y, T_F, T_G, T_V, T_W, T_m0, T_C0>::value) {
            namespace ac = ::nico::auto_chunking;
            const long n_chunks = (T + columns_of_a_chunk - 1) / columns_of_a_chunk;
            const long state = n + n * n;
            double* const kept = ac::numbers_of_the_evaluation(n_chunks * state);
            //// (G' and F', the plain copies stock's rev functions take of transpose(G_ref) and transpose(F_ref))
            double* const Gt_values = ac::numbers_of_the_evaluation(n * n);
            for (long l = 0; l < n; l++) {
                  for (long k = 0; k < n; k++) Gt_values[k + l * n] = G_values[l + k * n];
            }
            double* const Ft_values = ac::numbers_of_the_evaluation(r * n);
            for (long l = 0; l < n; l++) {
                  for (long j = 0; j < r; j++) Ft_values[j + l * r] = F_values[l + j * n];
            }
            double* const m_d = ac::numbers_of_the_evaluation(n);
            double* const C_d = ac::numbers_of_the_evaluation(n * n);
            pg::rooms_of_a_column_with_a_matrix_V w;
            w.a = ac::numbers_of_the_evaluation(n);
            w.R = ac::numbers_of_the_evaluation(n * n);
            w.GC = ac::numbers_of_the_evaluation(n * n);
            w.ret = ac::numbers_of_the_evaluation(n * n);
            w.f = ac::numbers_of_the_evaluation(r);
            w.FR = ac::numbers_of_the_evaluation(r * n);
            w.Qd = ac::numbers_of_the_evaluation(r * r);
            w.Q = ac::numbers_of_the_evaluation(r * r);
            w.factor = ac::numbers_of_the_evaluation(r * r);
            w.factor_of_the_log_determinant = ac::numbers_of_the_evaluation(r * r);
            w.temp = ac::numbers_of_the_evaluation(r);
            void* place_of_the_view = nullptr;
            w.transpositions = ac::integers_in_storage_made_once(static_cast<std::size_t>(r), place_of_the_view);
            w.transpositions_of_the_log_determinant = ac::integers_in_storage_made_once(static_cast<std::size_t>(r), place_of_the_view);
            w.Q_inv = ac::numbers_of_the_evaluation(r * r);
            w.e = ac::numbers_of_the_evaluation(r);
            w.RF = ac::numbers_of_the_evaluation(n * r);
            w.A = ac::numbers_of_the_evaluation(n * r);
            w.Ae = ac::numbers_of_the_evaluation(n);
            w.At = ac::numbers_of_the_evaluation(r * n);
            w.AQ = ac::numbers_of_the_evaluation(n * r);
            w.AQAt = ac::numbers_of_the_evaluation(n * n);
            w.Qe = ac::numbers_of_the_evaluation(r);
            blocking_of_a_solve_of_eigen_on_vars(r, r, r, w.kc, w.mc);
            //// (Eigen::Matrix<T_lp, -1, 1> m{m0_ref}; Eigen::Matrix<T_lp, -1, -1> C{C0_ref})
            for (long k = 0; k < n; k++) m_d[k] = m0_values[k];
            for (long e = 0; e < n * n; e++) C_d[e] = C0_values[e];
            for (long c = 0; c < n_chunks; c++) {
                  const long s = c * columns_of_a_chunk;
                  const long nc = std::min(T - s, columns_of_a_chunk);
                  for (long k = 0; k < n; k++) kept[c * state + k] = m_d[k];
                  for (long e = 0; e < n * n; e++) kept[c * state + n + e] = C_d[e];
                  for (long i = s; i < s + nc; i++) {
                        //// (one column i of y in numbers, V a matrix, stock's loop body (:131-158) with the numbers of
                        ////  Stan's reverse functions, each an Eigen expression on Maps of the rooms; m_d, C_d the state in
                        ////  place)
                        const double* const y_column = y_values + i * r;
                        Eigen::Map<Eigen::Matrix<double, -1, 1>> m_m(m_d, n);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> C_m(C_d, n, n);
                        Eigen::Map<Eigen::Matrix<double, -1, 1>> a_m(w.a, n);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> R_m(w.R, n, n);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> GC_m(w.GC, n, n);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> ret_m(w.ret, n, n);
                        Eigen::Map<Eigen::Matrix<double, -1, 1>> f_m(w.f, r);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> FR_m(w.FR, r, n);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> Qd_m(w.Qd, r, r);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> Q_m(w.Q, r, r);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> Q_inv_m(w.Q_inv, r, r);
                        Eigen::Map<Eigen::Matrix<double, -1, 1>> e_m(w.e, r);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> RF_m(w.RF, n, r);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> A_m(w.A, n, r);
                        Eigen::Map<Eigen::Matrix<double, -1, 1>> Ae_m(w.Ae, n);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> At_m(w.At, r, n);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> AQ_m(w.AQ, n, r);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> AQAt_m(w.AQAt, n, n);
                        Eigen::Map<Eigen::Matrix<double, -1, 1>> Qe_m(w.Qe, r);
                        const Eigen::Map<const Eigen::Matrix<double, -1, -1>> F_m(F_values, n, r);
                        const Eigen::Map<const Eigen::Matrix<double, -1, -1>> Ft_m(Ft_values, r, n);
                        const Eigen::Map<const Eigen::Matrix<double, -1, -1>> G_m(G_values, n, n);
                        const Eigen::Map<const Eigen::Matrix<double, -1, -1>> Gt_m(Gt_values, n, n);
                        const Eigen::Map<const Eigen::Matrix<double, -1, -1>> V_m(V_values, r, r);
                        const Eigen::Map<const Eigen::Matrix<double, -1, -1>> W_m(W_values, n, n);
                        const Eigen::Map<const Eigen::Matrix<double, -1, 1>> y_m(y_column, r);
                        //// a = multiply(G_ref, m): rev multiply's G * m.val()
                        a_m.noalias() = G_m * m_m;
                        //// R = quad_form_sym(C, transpose(G_ref)) + W_ref: check_symmetric; rev quad_form's B' A B, B = G',
                        //// left first; M = 0.5 (Cd + Cd'); then + W
                        stan::math::check_symmetric("quad_form_sym", "A", C_m);
                        GC_m.noalias() = Gt_m.transpose() * C_m;
                        ret_m.noalias() = GC_m * Gt_m;
                        R_m = 0.5 * (ret_m + ret_m.transpose()) + W_m;
                        //// f = multiply(transpose(F_ref), a): rev multiply's plain copy of F' times a.val()
                        f_m.noalias() = Ft_m * a_m;
                        //// Q = quad_form_sym(R, F_ref) + V_ref: check_symmetric; B' A B with B = F, left first;
                        //// M = 0.5 (Cd + Cd'); + V
                        stan::math::check_symmetric("quad_form_sym", "A", R_m);
                        FR_m.noalias() = F_m.transpose() * R_m;
                        Qd_m.noalias() = FR_m * F_m;
                        Q_m = 0.5 * (Qd_m + Qd_m.transpose()) + V_m;
                        //// Q_inv = inverse_spd(Q): stock's prim body on stan::math::var, as functions/inverse_spd.hpp IS3
                        //// :587-666 runs it in numbers: check_symmetric; mmt = 0.5 (m + m'); the LDLT; its three checks;
                        //// then ldlt.solve(I)
                        stan::math::check_symmetric("inverse_spd", "m", Q_m);
                        for (long q = 0; q < r; q++) {
                              for (long p = 0; p < q; p++) {
                                    const double v = 0.5 * (w.Q[p + q * r] + w.Q[q + p * r]);
                                    w.factor[p + q * r] = v;
                                    w.factor[q + p * r] = v;
                              }
                              const double d = w.Q[q + q * r];
                              w.factor[q + q * r] = 0.5 * (d + d);
                        }
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> mat(w.factor, r, r);
                        Eigen::Map<Eigen::Matrix<double, -1, 1>> temp(w.temp, r);
                        Eigen::internal::SignMatrix sign = Eigen::internal::ZeroSign;
                        const bool ret = ldlt_steps_in_the_store_as_stock_on_vars(w.factor, nullptr, w.temp, w.transpositions, r, sign);
                        if (!ret) {
                              stan::math::throw_domain_error("invese_spd", "LDLT factor failed", "", "");
                        }
                        if (!(sign == Eigen::internal::PositiveSemiDef || sign == Eigen::internal::ZeroSign)) {
                              stan::math::throw_domain_error("invese_spd", "matrix not positive definite", "", "");
                        }
                        for (long k = 0; k < r; k++) {
                              if (!(mat.coeff(k, k) > 0.0)) {
                                    temp = mat.diagonal();
                                    stan::math::check_positive("inverse_spd", "matrix not positive definite", temp);
                              }
                        }
                        const double tolerance = (std::numeric_limits<double>::min)();
                        Q_inv_m.setZero();
                        for (long j = 0; j < r; j++) Q_inv_m.coeffRef(j, j) = 1.0;
                        transpositions_of_the_ldlt_on_rows(Q_inv_m, w.transpositions, true);
                        unit_lower_solved_as_stock_on_vars(w.factor, r, w.Q_inv, r, 0, w.kc, w.mc);
                        for (long k = 0; k < r; k++) {
                              const double d = mat.coeff(k, k);
                              if (std::abs(d) > tolerance) {
                                    Q_inv_m.row(k) /= d;
                              } else {
                                    Q_inv_m.row(k).setZero();
                              }
                        }
                        unit_upper_of_the_transpose_solved_as_stock_on_vars(w.factor, r, w.Q_inv, r, 0, w.kc, w.mc);
                        transpositions_of_the_ldlt_on_rows(Q_inv_m, w.transpositions, false);
                        //// e = y_ref.col(i) - f
                        e_m = y_m - f_m;
                        //// A = multiply(multiply(R, F_ref), Q_inv): R.val() * F, then times Q_inv.val()
                        RF_m.noalias() = R_m * F_m;
                        A_m.noalias() = RF_m * Q_inv_m;
                        //// m = a + multiply(A, e)
                        Ae_m.noalias() = A_m * e_m;
                        m_m = a_m + Ae_m;
                        //// C = R - quad_form_sym(Q, transpose(A)): check_symmetric; B' A B with B = A' (rev quad_form's
                        //// copy of it), left first; M = 0.5 (Cd + Cd'); R minus it
                        stan::math::check_symmetric("quad_form_sym", "A", Q_m);
                        At_m = A_m.transpose();
                        AQ_m.noalias() = At_m.transpose() * Q_m;
                        AQAt_m.noalias() = AQ_m * At_m;
                        C_m = R_m - 0.5 * (AQAt_m + AQAt_m.transpose());
                        //// lp -= 0.5 * (log_determinant_spd(Q) + trace_quad_form(Q_inv, e)): rev log_determinant_spd on
                        //// Q's numbers, its own LDLT of Q (not of mmt), its checks and messages, sum(log(vectorD)); prim
                        //// trace_quad_form :31
                        stan::math::check_symmetric("log_determinant", "M", Q_m);
                        for (long q = 0; q < r * r; q++) w.factor_of_the_log_determinant[q] = w.Q[q];
                        Eigen::internal::SignMatrix sign_of_the_log_determinant = Eigen::internal::ZeroSign;
                        const bool factored = ldlt_steps_in_the_store(w.factor_of_the_log_determinant, nullptr, w.temp,
                                                                      w.transpositions_of_the_log_determinant, r,
                                                                      sign_of_the_log_determinant);
                        if (!factored) {
                              stan::math::throw_domain_error("log_determinant_spd", "matrix argument", 0.0, "failed LDLT factorization");
                        }
                        bool a_number_of_D_is_too_small = false;
                        for (long k = 0; k < r; k++) {
                              if (w.factor_of_the_log_determinant[k + k * r] <= 1e-16) a_number_of_D_is_too_small = true;
                        }
                        if (sign_of_the_log_determinant == Eigen::internal::NegativeSemiDef
                            || sign_of_the_log_determinant == Eigen::internal::ZeroSign || a_number_of_D_is_too_small) {
                              stan::math::throw_domain_error("log_determinant_spd", "matrix argument", 0.0, "matrix is negative definite");
                        }
                        double log_determinant = stan::math::log(w.factor_of_the_log_determinant[0]);
                        for (long k = 1; k < r; k++) log_determinant += stan::math::log(w.factor_of_the_log_determinant[k + k * r]);
                        Qe_m.noalias() = Q_inv_m * e_m;
                        const double trace = e_m.cwiseProduct(Qe_m).sum();
                        lp -= 0.5 * (log_determinant + trace);
                  }
            }
            //// (cut GD3: exact Stan rev/core and rev/fun callbacks on doubles with Eigen .noalias() GEMMs for matrix-V
            ////  Kalman filter, zero nested_rev_autodiff and zero slice allocations of taped elements. Original
            ////  nested_rev_autodiff block preserved below)
            if constexpr (true) {
                  const long tape_stride = 2 * n + 2 * n * n + 2 * r * r + r + 3 * n * r;
                  const long nc_max = std::min(T, columns_of_a_chunk);
                  double* const chunk_tape = ac::numbers_of_the_evaluation(std::max(1L, nc_max * tape_stride));
                  double* const adjoint_of_m = ac::numbers_of_the_evaluation(n);
                  double* const adjoint_of_C = ac::numbers_of_the_evaluation(n * n);
                  double* const adj_a_buf = ac::numbers_of_the_evaluation(n);
                  double* const adj_R_buf = ac::numbers_of_the_evaluation(n * n);
                  double* const adj_AQAt_buf = ac::numbers_of_the_evaluation(n * n);
                  double* const adj_GC_buf = ac::numbers_of_the_evaluation(n * n);
                  double* const adj_AQ_buf = ac::numbers_of_the_evaluation(n * r);
                  double* const adj_A_buf = ac::numbers_of_the_evaluation(n * r);
                  double* const adj_RF_buf = ac::numbers_of_the_evaluation(n * r);
                  double* const adj_FR_buf = ac::numbers_of_the_evaluation(r * n);
                  double* const adj_Q_buf = ac::numbers_of_the_evaluation(r * r);
                  double* const adj_Q_inv_buf = ac::numbers_of_the_evaluation(r * r);
                  double* const adj_mmt_buf = ac::numbers_of_the_evaluation(r * r);
                  double* const adj_Q_tmp_buf = ac::numbers_of_the_evaluation(r * r);
                  double* const adj_e_buf = ac::numbers_of_the_evaluation(r);
                  double* const adj_f_buf = ac::numbers_of_the_evaluation(r);
                  for (long k = 0; k < n; k++) adjoint_of_m[k] = 0.0;
                  for (long e = 0; e < n * n; e++) adjoint_of_C[e] = 0.0;
                  const Eigen::Map<const Eigen::Matrix<double, -1, -1>> F_m(F_values, n, r);
                  const Eigen::Map<const Eigen::Matrix<double, -1, -1>> Ft_m(Ft_values, r, n);
                  const Eigen::Map<const Eigen::Matrix<double, -1, -1>> G_m(G_values, n, n);
                  const Eigen::Map<const Eigen::Matrix<double, -1, -1>> Gt_m(Gt_values, n, n);
                  const Eigen::Map<const Eigen::Matrix<double, -1, -1>> V_m(V_values, r, r);
                  const Eigen::Map<const Eigen::Matrix<double, -1, -1>> W_m(W_values, n, n);
                  Eigen::Map<Eigen::Matrix<double, -1, 1>> m_m(m_d, n);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> C_m(C_d, n, n);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> GC_m(w.GC, n, n);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> ret_m(w.ret, n, n);
                  Eigen::Map<Eigen::Matrix<double, -1, 1>> f_m(w.f, r);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> FR_m(w.FR, r, n);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> Qd_m(w.Qd, r, r);
                  Eigen::Map<Eigen::Matrix<double, -1, 1>> Ae_m(w.Ae, n);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> At_m(w.At, r, n);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> AQAt_m(w.AQAt, n, n);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> mat_fac(w.factor, r, r);
                  Eigen::Map<Eigen::Matrix<double, -1, 1>> adj_m_m(adjoint_of_m, n);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> adj_C_m(adjoint_of_C, n, n);
                  Eigen::Map<Eigen::Matrix<double, -1, 1>> adj_a_m(adj_a_buf, n);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> adj_R_m(adj_R_buf, n, n);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> adj_AQAt_m(adj_AQAt_buf, n, n);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> adj_GC_m(adj_GC_buf, n, n);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> adj_AQ_m(adj_AQ_buf, n, r);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> adj_A_m(adj_A_buf, n, r);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> adj_RF_m(adj_RF_buf, n, r);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> adj_FR_m(adj_FR_buf, r, n);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> adj_Q_m(adj_Q_buf, r, r);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> adj_Q_inv_m(adj_Q_inv_buf, r, r);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> adj_mmt_m(adj_mmt_buf, r, r);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> adj_Q_tmp_m(adj_Q_tmp_buf, r, r);
                  Eigen::Map<Eigen::Matrix<double, -1, 1>> adj_e_m(adj_e_buf, r);
                  Eigen::Map<Eigen::Matrix<double, -1, 1>> adj_f_m(adj_f_buf, r);
                  const double tolerance = (std::numeric_limits<double>::min)();
                  for (long c = n_chunks - 1; c >= 0; c--) {
                        const long s = c * columns_of_a_chunk;
                        const long nc = std::min(T - s, columns_of_a_chunk);
                        for (long k = 0; k < n; k++) m_d[k] = kept[c * state + k];
                        for (long e = 0; e < n * n; e++) C_d[e] = kept[c * state + n + e];
                        for (long q = 0; q < nc; q++) {
                              double* const slot = chunk_tape + q * tape_stride;
                              double* const m_in_p = slot;
                              double* const C_in_p = m_in_p + n;
                              double* const a_p = C_in_p + n * n;
                              double* const R_p = a_p + n;
                              double* const Q_p = R_p + n * n;
                              double* const Q_inv_p = Q_p + r * r;
                              double* const e_p = Q_inv_p + r * r;
                              double* const RF_p = e_p + r;
                              double* const A_p = RF_p + n * r;
                              double* const AQ_p = A_p + n * r;
                              for (long k = 0; k < n; k++) m_in_p[k] = m_d[k];
                              for (long e = 0; e < n * n; e++) C_in_p[e] = C_d[e];
                              Eigen::Map<Eigen::Matrix<double, -1, 1>> a_s(a_p, n);
                              Eigen::Map<Eigen::Matrix<double, -1, -1>> R_s(R_p, n, n);
                              Eigen::Map<Eigen::Matrix<double, -1, -1>> Q_s(Q_p, r, r);
                              Eigen::Map<Eigen::Matrix<double, -1, -1>> Q_inv_s(Q_inv_p, r, r);
                              Eigen::Map<Eigen::Matrix<double, -1, 1>> e_s(e_p, r);
                              Eigen::Map<Eigen::Matrix<double, -1, -1>> RF_s(RF_p, n, r);
                              Eigen::Map<Eigen::Matrix<double, -1, -1>> A_s(A_p, n, r);
                              Eigen::Map<Eigen::Matrix<double, -1, -1>> AQ_s(AQ_p, n, r);
                              const Eigen::Map<const Eigen::Matrix<double, -1, 1>> y_m(y_values + (s + q) * r, r);
                              a_s.noalias() = G_m * m_m;
                              GC_m.noalias() = Gt_m.transpose() * C_m;
                              ret_m.noalias() = GC_m * Gt_m;
                              R_s = 0.5 * (ret_m + ret_m.transpose()) + W_m;
                              f_m.noalias() = Ft_m * a_s;
                              FR_m.noalias() = F_m.transpose() * R_s;
                              Qd_m.noalias() = FR_m * F_m;
                              Q_s = 0.5 * (Qd_m + Qd_m.transpose()) + V_m;
                              for (long u = 0; u < r; u++) {
                                    for (long p = 0; p < u; p++) {
                                          const double v = 0.5 * (Q_p[p + u * r] + Q_p[u + p * r]);
                                          w.factor[p + u * r] = v;
                                          w.factor[u + p * r] = v;
                                    }
                                    const double d = Q_p[u + u * r];
                                    w.factor[u + u * r] = 0.5 * (d + d);
                              }
                              Eigen::internal::SignMatrix sign = Eigen::internal::ZeroSign;
                              (void)ldlt_steps_in_the_store_as_stock_on_vars(w.factor, nullptr, w.temp, w.transpositions, r, sign);
                              Q_inv_s.setZero();
                              for (long j = 0; j < r; j++) Q_inv_s.coeffRef(j, j) = 1.0;
                              transpositions_of_the_ldlt_on_rows(Q_inv_s, w.transpositions, true);
                              unit_lower_solved_as_stock_on_vars(w.factor, r, Q_inv_p, r, 0, w.kc, w.mc);
                              for (long k = 0; k < r; k++) {
                                    const double d = mat_fac.coeff(k, k);
                                    if (std::abs(d) > tolerance) {
                                          Q_inv_s.row(k) /= d;
                                    } else {
                                          Q_inv_s.row(k).setZero();
                                    }
                              }
                              unit_upper_of_the_transpose_solved_as_stock_on_vars(w.factor, r, Q_inv_p, r, 0, w.kc, w.mc);
                              transpositions_of_the_ldlt_on_rows(Q_inv_s, w.transpositions, false);
                              e_s = y_m - f_m;
                              RF_s.noalias() = R_s * F_m;
                              A_s.noalias() = RF_s * Q_inv_s;
                              Ae_m.noalias() = A_s * e_s;
                              m_m = a_s + Ae_m;
                              At_m = A_s.transpose();
                              AQ_s.noalias() = At_m.transpose() * Q_s;
                              AQAt_m.noalias() = AQ_s * At_m;
                              C_m = R_s - 0.5 * (AQAt_m + AQAt_m.transpose());
                        }
                        for (long q = nc - 1; q >= 0; q--) {
                              const double* const slot = chunk_tape + q * tape_stride;
                              const double* const m_in_p = slot;
                              const double* const C_in_p = m_in_p + n;
                              const double* const a_p = C_in_p + n * n;
                              const double* const R_p = a_p + n;
                              const double* const Q_p = R_p + n * n;
                              const double* const Q_inv_p = Q_p + r * r;
                              const double* const e_p = Q_inv_p + r * r;
                              const double* const RF_p = e_p + r;
                              const double* const A_p = RF_p + n * r;
                              const double* const AQ_p = A_p + n * r;
                              const Eigen::Map<const Eigen::Matrix<double, -1, 1>> m_in(m_in_p, n);
                              const Eigen::Map<const Eigen::Matrix<double, -1, -1>> C_in(C_in_p, n, n);
                              const Eigen::Map<const Eigen::Matrix<double, -1, 1>> a_s(a_p, n);
                              const Eigen::Map<const Eigen::Matrix<double, -1, -1>> R_s(R_p, n, n);
                              const Eigen::Map<const Eigen::Matrix<double, -1, -1>> Q_s(Q_p, r, r);
                              const Eigen::Map<const Eigen::Matrix<double, -1, -1>> Q_inv_s(Q_inv_p, r, r);
                              const Eigen::Map<const Eigen::Matrix<double, -1, 1>> e_s(e_p, r);
                              const Eigen::Map<const Eigen::Matrix<double, -1, -1>> RF_s(RF_p, n, r);
                              const Eigen::Map<const Eigen::Matrix<double, -1, -1>> A_s(A_p, n, r);
                              const Eigen::Map<const Eigen::Matrix<double, -1, -1>> AQ_s(AQ_p, n, r);
                              adj_Q_m = -0.25 * (Q_inv_s + Q_inv_s.transpose());
                              adj_Q_inv_m.noalias() = -0.5 * (e_s * e_s.transpose());
                              adj_e_m.noalias() = -0.5 * (Q_inv_s * e_s);
                              adj_e_m.noalias() += -0.5 * (Q_inv_s.transpose() * e_s);
                              adj_R_m = adj_C_m;
                              adj_AQAt_m = -0.5 * (adj_C_m + adj_C_m.transpose());
                              adj_AQ_m.noalias() = adj_AQAt_m * A_s;
                              adj_A_m.noalias() = adj_AQAt_m.transpose() * AQ_s;
                              adj_A_m.noalias() += adj_AQ_m * Q_s.transpose();
                              adj_Q_m.noalias() += A_s.transpose() * adj_AQ_m;
                              adj_a_m = adj_m_m;
                              adj_A_m.noalias() += adj_m_m * e_s.transpose();
                              adj_e_m.noalias() += A_s.transpose() * adj_m_m;
                              adj_RF_m.noalias() = adj_A_m * Q_inv_s.transpose();
                              adj_Q_inv_m.noalias() += RF_s.transpose() * adj_A_m;
                              adj_R_m.noalias() += adj_RF_m * F_m.transpose();
                              if constexpr (F_has_vars) {
                                    Eigen::Map<Eigen::Matrix<double, -1, -1>>(F_o.partials, n, r).noalias() += R_s.transpose() * adj_RF_m;
                              }
                              if constexpr (y_has_vars) {
                                    Eigen::Map<Eigen::Matrix<double, -1, 1>>(y_o.partials + (s + q) * r, r) = adj_e_m;
                              }
                              adj_f_m = -adj_e_m;
                              adj_Q_tmp_m.noalias() = Q_inv_s.transpose() * adj_Q_inv_m;
                              adj_mmt_m.noalias() = -(adj_Q_tmp_m * Q_inv_s.transpose());
                              adj_Q_m += 0.5 * (adj_mmt_m + adj_mmt_m.transpose());
                              if constexpr (V_has_vars) {
                                    Eigen::Map<Eigen::Matrix<double, -1, -1>>(V_o.partials, r, r) += adj_Q_m;
                              }
                              adj_mmt_m = 0.5 * (adj_Q_m + adj_Q_m.transpose());
                              adj_FR_m.noalias() = adj_mmt_m * F_m.transpose();
                              if constexpr (F_has_vars) {
                                    FR_m.noalias() = F_m.transpose() * R_s;
                                    Eigen::Map<Eigen::Matrix<double, -1, -1>>(F_o.partials, n, r).noalias() += FR_m.transpose() * adj_mmt_m;
                                    Eigen::Map<Eigen::Matrix<double, -1, -1>>(F_o.partials, n, r).noalias() += R_s * adj_FR_m.transpose();
                              }
                              adj_R_m.noalias() += F_m * adj_FR_m;
                              adj_a_m.noalias() += F_m * adj_f_m;
                              if constexpr (F_has_vars) {
                                    Eigen::Map<Eigen::Matrix<double, -1, -1>>(F_o.partials, n, r).noalias() += a_s * adj_f_m.transpose();
                              }
                              if constexpr (W_has_vars) {
                                    Eigen::Map<Eigen::Matrix<double, -1, -1>>(W_o.partials, n, n) += adj_R_m;
                              }
                              adj_AQAt_m = 0.5 * (adj_R_m + adj_R_m.transpose());
                              adj_GC_m.noalias() = adj_AQAt_m * G_m;
                              if constexpr (G_has_vars) {
                                    GC_m.noalias() = G_m * C_in;
                                    Eigen::Map<Eigen::Matrix<double, -1, -1>>(G_o.partials, n, n).noalias() += adj_AQAt_m.transpose() * GC_m;
                                    Eigen::Map<Eigen::Matrix<double, -1, -1>>(G_o.partials, n, n).noalias() += adj_GC_m * C_in.transpose();
                              }
                              adj_C_m.noalias() = G_m.transpose() * adj_GC_m;
                              if constexpr (G_has_vars) {
                                    Eigen::Map<Eigen::Matrix<double, -1, -1>>(G_o.partials, n, n).noalias() += adj_a_m * m_in.transpose();
                              }
                              adj_m_m.noalias() = G_m.transpose() * adj_a_m;
                        }
                  }
                  if constexpr (m0_has_vars) {
                        for (long k = 0; k < n; k++) m0_o.take_the_partial(k, adjoint_of_m[k]);
                  }
                  if constexpr (C0_has_vars) {
                        for (long e = 0; e < n * n; e++) C0_o.partials[e] = adjoint_of_C[e];
                  }
            }
            if constexpr (false) {
            //// (the reverse, chunks from the last, as GD1; every room of vars filled before it is read)
            stan::math::var* const m_first = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(n));
            stan::math::var* const C_first = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(n * n));
            stan::math::var* const m_v = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(n));
            stan::math::var* const C_v = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(n * n));
            pg::rooms_of_a_column_with_a_matrix_V_on_vars wv;
            wv.a = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(n));
            wv.R = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(n * n));
            wv.GC = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(n * n));
            wv.ret = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(n * n));
            wv.f = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(r));
            wv.FR = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(r * n));
            wv.Q = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(r * r));
            wv.factor = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(r * r));
            wv.temp = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(r));
            wv.transpositions = ac::integers_in_storage_made_once(static_cast<std::size_t>(r), place_of_the_view);
            wv.Q_inv = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(r * r));
            wv.e = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(r));
            wv.RF = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(n * r));
            wv.A = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(n * r));
            wv.AQ = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(n * r));
            wv.AQAt = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(n * n));
            stan::math::var* const F_v = F_has_vars ? reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(n * r)) : nullptr;
            stan::math::var* const G_v = G_has_vars ? reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(n * n)) : nullptr;
            stan::math::var* const V_v = V_has_vars ? reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(r * r)) : nullptr;
            stan::math::var* const W_v = W_has_vars ? reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(n * n)) : nullptr;
            stan::math::var* const y_v
                = y_has_vars ? reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(r * columns_of_a_chunk)) : nullptr;
            double* const adjoint_of_m = ac::numbers_of_the_evaluation(n);
            double* const adjoint_of_C = ac::numbers_of_the_evaluation(n * n);
            for (long k = 0; k < n; k++) adjoint_of_m[k] = 0.0;
            for (long e = 0; e < n * n; e++) adjoint_of_C[e] = 0.0;
            for (long c = n_chunks - 1; c >= 0; c--) {
                  const long s = c * columns_of_a_chunk;
                  const long nc = std::min(T - s, columns_of_a_chunk);
                  ac::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  for (long k = 0; k < n; k++) new (m_first + k) stan::math::var(kept[c * state + k]);
                  for (long e = 0; e < n * n; e++) new (C_first + e) stan::math::var(kept[c * state + n + e]);
                  for (long k = 0; k < n; k++) new (m_v + k) stan::math::var(m_first[k]);
                  for (long e = 0; e < n * n; e++) new (C_v + e) stan::math::var(C_first[e]);
                  for (long k = 0; k < n; k++) new (wv.a + k) stan::math::var(m_first[k]);
                  for (long e = 0; e < n * n; e++) new (wv.R + e) stan::math::var(C_first[e]);
                  for (long e = 0; e < n * n; e++) new (wv.GC + e) stan::math::var(C_first[e]);
                  for (long e = 0; e < n * n; e++) new (wv.ret + e) stan::math::var(C_first[e]);
                  for (long e = 0; e < n * n; e++) new (wv.AQAt + e) stan::math::var(C_first[e]);
                  for (long e = 0; e < n * r; e++) new (wv.FR + e) stan::math::var(m_first[0]);
                  for (long e = 0; e < n * r; e++) new (wv.RF + e) stan::math::var(m_first[0]);
                  for (long e = 0; e < n * r; e++) new (wv.A + e) stan::math::var(m_first[0]);
                  for (long e = 0; e < n * r; e++) new (wv.AQ + e) stan::math::var(m_first[0]);
                  for (long e = 0; e < r * r; e++) new (wv.Q + e) stan::math::var(m_first[0]);
                  for (long e = 0; e < r * r; e++) new (wv.factor + e) stan::math::var(m_first[0]);
                  for (long e = 0; e < r * r; e++) new (wv.Q_inv + e) stan::math::var(m_first[0]);
                  for (long j = 0; j < r; j++) new (wv.f + j) stan::math::var(m_first[0]);
                  for (long j = 0; j < r; j++) new (wv.e + j) stan::math::var(m_first[0]);
                  for (long j = 0; j < r; j++) new (wv.temp + j) stan::math::var(m_first[0]);
                  if constexpr (F_has_vars) {
                        for (long e = 0; e < n * r; e++) new (F_v + e) stan::math::var(F_values[e]);
                  }
                  if constexpr (G_has_vars) {
                        for (long e = 0; e < n * n; e++) new (G_v + e) stan::math::var(G_values[e]);
                  }
                  if constexpr (V_has_vars) {
                        for (long e = 0; e < r * r; e++) new (V_v + e) stan::math::var(V_values[e]);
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
                              //// (the same column on vars for the reverse: Stan's own operations on stan::math::var one
                              ////  coefficient at a go; the LDLT Eigen's own on the room; LDLT::solve(I)'s steps (P, unit
                              ////  lower, D, unit upper, P') one coefficient at a go; log_determinant_spd as sum(log(D)) of
                              ////  that LDLT, whose gradient is stock's Q^-T)
                              const auto* const y_column = y_p + q * r;
                              //// a = G m
                              for (long k = 0; k < n; k++) {
                                    stan::math::var sum = G_p[k] * m_v[0];
                                    for (long l = 1; l < n; l++) sum += G_p[k + l * n] * m_v[l];
                                    wv.a[k] = sum;
                              }
                              //// R = 0.5 (ret + ret') + W with ret = (G C) G'
                              for (long l = 0; l < n; l++) {
                                    for (long k = 0; k < n; k++) {
                                          stan::math::var sum = G_p[k] * C_v[l * n];
                                          for (long u = 1; u < n; u++) sum += G_p[k + u * n] * C_v[u + l * n];
                                          wv.GC[k + l * n] = sum;
                                    }
                              }
                              for (long l = 0; l < n; l++) {
                                    for (long k = 0; k < n; k++) {
                                          stan::math::var sum = wv.GC[k] * G_p[l];
                                          for (long u = 1; u < n; u++) sum += wv.GC[k + u * n] * G_p[l + u * n];
                                          wv.ret[k + l * n] = sum;
                                    }
                              }
                              for (long l = 0; l < n; l++) {
                                    for (long k = 0; k < n; k++) wv.R[k + l * n] = 0.5 * (wv.ret[k + l * n] + wv.ret[l + k * n]) + W_p[k + l * n];
                              }
                              //// f = F' a
                              for (long j = 0; j < r; j++) {
                                    stan::math::var sum = F_p[j * n] * wv.a[0];
                                    for (long k = 1; k < n; k++) sum += F_p[k + j * n] * wv.a[k];
                                    wv.f[j] = sum;
                              }
                              //// Q = 0.5 (Qd + Qd') + V with Qd = (F' R) F, Qd held in the Q_inv room until the solve writes it
                              for (long l = 0; l < n; l++) {
                                    for (long j = 0; j < r; j++) {
                                          stan::math::var sum = F_p[j * n] * wv.R[l * n];
                                          for (long u = 1; u < n; u++) sum += F_p[u + j * n] * wv.R[u + l * n];
                                          wv.FR[j + l * r] = sum;
                                    }
                              }
                              stan::math::var* const Qd = wv.Q_inv;
                              for (long l = 0; l < r; l++) {
                                    for (long j = 0; j < r; j++) {
                                          stan::math::var sum = wv.FR[j] * F_p[l * n];
                                          for (long u = 1; u < n; u++) sum += wv.FR[j + u * r] * F_p[u + l * n];
                                          Qd[j + l * r] = sum;
                                    }
                              }
                              for (long l = 0; l < r; l++) {
                                    for (long j = 0; j < r; j++) wv.Q[j + l * r] = 0.5 * (Qd[j + l * r] + Qd[l + j * r]) + V_p[j + l * r];
                              }
                              //// Q_inv = inverse_spd(Q): mmt; Eigen's LDLT on the room; solve(I)
                              for (long u = 0; u < r; u++) {
                                    for (long p = 0; p < u; p++) {
                                          const stan::math::var v = 0.5 * (wv.Q[p + u * r] + wv.Q[u + p * r]);
                                          wv.factor[p + u * r] = v;
                                          wv.factor[u + p * r] = v;
                                    }
                                    wv.factor[u + u * r] = 0.5 * (wv.Q[u + u * r] + wv.Q[u + u * r]);
                              }
                              Eigen::internal::SignMatrix sign = Eigen::internal::ZeroSign;
                              pg::ldlt_of_a_room_of_vars(wv.factor, wv.temp, wv.transpositions, r, sign);
                              const double tolerance = (std::numeric_limits<double>::min)();
                              for (long l = 0; l < r; l++) {
                                    for (long j = 0; j < r; j++) wv.Q_inv[j + l * r] = (j == l) ? 1.0 : 0.0;
                              }
                              for (long i = 0; i < r; i++) {
                                    const long t = wv.transpositions[i];
                                    if (t != i) {
                                          for (long l = 0; l < r; l++) std::swap(wv.Q_inv[i + l * r], wv.Q_inv[t + l * r]);
                                    }
                              }
                              for (long l = 0; l < r; l++) {
                                    for (long i = 1; i < r; i++) {
                                          for (long k = 0; k < i; k++) wv.Q_inv[i + l * r] -= wv.factor[i + k * r] * wv.Q_inv[k + l * r];
                                    }
                                    for (long i = 0; i < r; i++) {
                                          if (std::abs(wv.factor[i + i * r].val()) > tolerance) {
                                                wv.Q_inv[i + l * r] = wv.Q_inv[i + l * r] / wv.factor[i + i * r];
                                          } else {
                                                wv.Q_inv[i + l * r] = 0.0;
                                          }
                                    }
                                    for (long i = r - 2; i >= 0; i--) {
                                          for (long k = i + 1; k < r; k++) wv.Q_inv[i + l * r] -= wv.factor[k + i * r] * wv.Q_inv[k + l * r];
                                    }
                              }
                              for (long i = r - 1; i >= 0; i--) {
                                    const long t = wv.transpositions[i];
                                    if (t != i) {
                                          for (long l = 0; l < r; l++) std::swap(wv.Q_inv[i + l * r], wv.Q_inv[t + l * r]);
                                    }
                              }
                              //// e = y - f
                              for (long j = 0; j < r; j++) wv.e[j] = y_column[j] - wv.f[j];
                              //// A = (R F) Q_inv
                              for (long l = 0; l < r; l++) {
                                    for (long k = 0; k < n; k++) {
                                          stan::math::var sum = wv.R[k] * F_p[l * n];
                                          for (long u = 1; u < n; u++) sum += wv.R[k + u * n] * F_p[u + l * n];
                                          wv.RF[k + l * n] = sum;
                                    }
                              }
                              for (long l = 0; l < r; l++) {
                                    for (long k = 0; k < n; k++) {
                                          stan::math::var sum = wv.RF[k] * wv.Q_inv[l * r];
                                          for (long u = 1; u < r; u++) sum += wv.RF[k + u * n] * wv.Q_inv[u + l * r];
                                          wv.A[k + l * n] = sum;
                                    }
                              }
                              //// m = a + A e
                              for (long k = 0; k < n; k++) {
                                    stan::math::var sum = wv.A[k] * wv.e[0];
                                    for (long j = 1; j < r; j++) sum += wv.A[k + j * n] * wv.e[j];
                                    m_v[k] = wv.a[k] + sum;
                              }
                              //// C = R - 0.5 (AQAt + AQAt') with AQAt = (A Q) A'
                              for (long l = 0; l < r; l++) {
                                    for (long k = 0; k < n; k++) {
                                          stan::math::var sum = wv.A[k] * wv.Q[l * r];
                                          for (long u = 1; u < r; u++) sum += wv.A[k + u * n] * wv.Q[u + l * r];
                                          wv.AQ[k + l * n] = sum;
                                    }
                              }
                              for (long l = 0; l < n; l++) {
                                    for (long k = 0; k < n; k++) {
                                          stan::math::var sum = wv.AQ[k] * wv.A[l];
                                          for (long u = 1; u < r; u++) sum += wv.AQ[k + u * n] * wv.A[l + u * n];
                                          wv.AQAt[k + l * n] = sum;
                                    }
                              }
                              for (long l = 0; l < n; l++) {
                                    for (long k = 0; k < n; k++) C_v[k + l * n] = wv.R[k + l * n] - 0.5 * (wv.AQAt[k + l * n] + wv.AQAt[l + k * n]);
                              }
                              //// lp -= 0.5 (log_determinant_spd(Q) + trace_quad_form(Q_inv, e)): sum(log(D)) of the LDLT of Q's
                              //// symmetric part, in the factor room (cut GD1 d, FUNCTIONS-QC's GD1b-sym: rev log_determinant_spd adds
                              //// log_det.adj() Q^-T to every element, and an LDLT reads the lower triangle alone, so the same
                              //// stan::math::var 0.5 (Q(p, q) + Q(q, p)) goes in both places; for a symmetric Q its value is the same
                              //// and its gradient is stock's)
                              for (long u = 0; u < r; u++) {
                                    for (long p = 0; p < u; p++) {
                                          const stan::math::var v = 0.5 * (wv.Q[p + u * r] + wv.Q[u + p * r]);
                                          wv.factor[p + u * r] = v;
                                          wv.factor[u + p * r] = v;
                                    }
                                    wv.factor[u + u * r] = wv.Q[u + u * r];
                              }
                              Eigen::internal::SignMatrix sign_of_the_log_determinant = Eigen::internal::ZeroSign;
                              pg::ldlt_of_a_room_of_vars(wv.factor, wv.temp, wv.transpositions, r, sign_of_the_log_determinant);
                              stan::math::var log_determinant = stan::math::log(wv.factor[0]);
                              for (long k = 1; k < r; k++) log_determinant += stan::math::log(wv.factor[k + k * r]);
                              stan::math::var trace = 0.0;
                              for (long j = 0; j < r; j++) {
                                    stan::math::var sum = wv.Q_inv[j] * wv.e[0];
                                    for (long u = 1; u < r; u++) sum += wv.Q_inv[j + u * r] * wv.e[u];
                                    trace += wv.e[j] * sum;
                              }
                              lp_of_the_chunk -= 0.5 * (log_determinant + trace);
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
                        for (long e = 0; e < r * r; e++) V_o.partials[e] += V_v[e].adj();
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
            if constexpr (m0_has_vars) {
                  for (long k = 0; k < n; k++) m0_o.take_the_partial(k, adjoint_of_m[k]);
            }
            if constexpr (C0_has_vars) {
                  for (long e = 0; e < n * n; e++) C0_o.partials[e] = adjoint_of_C[e];
            }
            }
      }
      long* const rows = reinterpret_cast<long*>(::nico::auto_chunking::numbers_of_the_evaluation(7));
      rows[0] = R;
      rows[1] = n * r;
      rows[2] = n * n;
      rows[3] = V_rows * V_cols;
      rows[4] = W_rows * W_cols;
      rows[5] = n;
      rows[6] = C0_rows * C0_cols;
      return p103::value_and_nodes_of_the_density(lp, o, rows, 7);

}

}  // namespace chunked_functions
}  // namespace nico
