#pragma once
//// The rows of b (R x K) solved through a K x K matrix A held once per evaluation (agent 101, 25 Nov): the one route of
//// mdivide_right_spd, mdivide_right_ldlt, mdivide_right_tri<Lower / Upper>, mdivide_right_tri_low and inverse_spd.
////
//// Stock's bodies (real stock, ~/.bridgestan/bridgestan-2.6.2/stan/lib/stan_math/stan/math):
//// - prim/fun/mdivide_right_spd.hpp:   mdivide_left_spd(A, b^T)^T     -> rev/fun/mdivide_left_spd.hpp:286-296 (LLT)
//// - prim/fun/mdivide_right_ldlt.hpp:  mdivide_left_ldlt(A, b^T)^T    -> rev/fun/mdivide_left_ldlt.hpp:45-50 (LDLT given)
//// - prim/fun/inverse_spd.hpp:         LDLT of 0.5 (m + m^T), solve(I); #2's route for it: mdivide_left of I by blocks
////                                     through 089's held factor (here its LDLT, as stock factors it)
//// - prim/fun/mdivide_right_tri.hpp:   A.triangularView<T>().transpose().solve(b^T)^T, i.e.
////                                     mdivide_left_tri<opposite of T>(A^T, b^T)^T -> rev/fun/mdivide_left_tri.hpp:77-102
//// Row i of the result is column i of stock's left solve, so each row is one column of 089's route
//// (functions/solve_of_a_column_through_a_factor_held_once.hpp): the factor (LLT / LDLT) or the triangle is held ONCE in
//// the store of the evaluation, and every row is solved through it with 089's own block solves (left_solve_by_blocks,
//// solve_with_the_held_factor, solve_transposed_with_the_held_factor; agent 077's LDLT steps, functions/inv_wishart_rng.hpp).
//// Its partials are stock's own, from the rev files above, never derived here: adjB = M^{-T} adjX through the held
//// matrix, b's adjoints += adjB, A's adjoints -= adjB x^T (on the triangle for mdivide_left_tri, put back at A's own
//// places; for inverse_spd through stock's 0.5 (m + m^T), half to (p, q) and half to (q, p)). x's R x K values, their
//// adjoints, one row of K numbers of work and A's K x K numbers are blocks of the store of the evaluation (his BayesMVP
//// pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562); nothing else is made. Rows run chunk by chunk of the calculator's chunk
//// length (rows_of_a_chunk_by_the_calculator).
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_wishart_rng.hpp>
#include <NicoStan/auto_chunking_in_var/functions/solve_of_a_column_through_a_factor_held_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/rows_solved_through_a_matrix_held_once_declared.hpp>
#include <stan/math/prim/err/check_symmetric.hpp>
#include <stan/math/prim/err/check_not_nan.hpp>
#include <stan/math/prim/err/check_positive.hpp>
#include <stan/math/prim/err/throw_domain_error.hpp>
#include <algorithm>
#include <cmath>
#include <type_traits>

namespace nico {
namespace chunked_functions {

//// (what one call holds: the kind, R rows of b, K, the calculator's chunk length, 089's held factor (for a triangle its
////  factor is A's values), inverse_spd's 0.5 (m + m^T), and x's values, x's adjoints and the row of work in the store)
struct rows_solved_through_a_matrix_held_once {

      int kind = 0;
      long R = 0;
      long K = 0;
      long rows_of_a_chunk = 1;
      held_factor_of_a_left_solve f;
      bool half_to_each_side = false;
      double* x_values = nullptr;
      double* x_adjoints = nullptr;
      double* work = nullptr;
      //// (cut IS1, #3's design: the solved adjoints of one chunk of rows, K x rows_of_a_chunk, column j the row s + j,
      ////  and A's adjoint as one K x K sum G = -adjB x, stock's one product (rev/fun/mdivide_left_ldlt.hpp:58-60), both
      ////  blocks of the store of the evaluation made with x)
      double* adjoints_of_a_chunk = nullptr;
      double* G = nullptr;

};

//// (row i of an R x K column-major block into the work row)
inline void row_into_the_work(const double* x,
                              const long R,
                              const long K,
                              const long i,
                              double* work) {

      for (long k = 0; k < K; k++) work[k] = x[i + k * R];

}

//// (the forward solve of one row in place in the work row: stock's left solve of column i)
inline void solve_one_row(const rows_solved_through_a_matrix_held_once& h,
                          double* work) {

      namespace lb = left_solve_by_blocks;
      if (h.kind == static_cast<int>(matrix_held_for_rows::symmetric_factor)) {
            //// (mdivide_left_spd / _ldlt: A^{-1} b_i^T through the held LLT / LDLT)
            solve_with_the_held_factor(h.f, work);
      } else if (h.kind == static_cast<int>(matrix_held_for_rows::lower_triangle)) {
            //// (stock: A.triangularView<Lower>().transpose().solve(b^T), the upper triangle A^T)
            lb::solve_with_the_transposed_lower_triangle(h.f.factor, h.K, work, h.f.rows_of_a_chunk);
      } else {
            lb::solve_with_the_transposed_upper_triangle(h.f.factor, h.K, work, h.f.rows_of_a_chunk);
      }

}

//// (adjB of one row in place in the work row, stock's reverse adjB = M^{-T} adjX, M the matrix stock's left solve reads:
////  A for LLT / LDLT (symmetric: the same solve), A^T for the triangles, so M^{-T} = A^{-1})
inline void solve_the_adjoint_of_one_row(const rows_solved_through_a_matrix_held_once& h,
                                         double* work) {

      namespace lb = left_solve_by_blocks;
      if (h.kind == static_cast<int>(matrix_held_for_rows::symmetric_factor)) {
            solve_transposed_with_the_held_factor(h.f, work);
      } else if (h.kind == static_cast<int>(matrix_held_for_rows::lower_triangle)) {
            lb::solve_with_the_lower_triangle(h.f.factor, h.K, work, h.f.rows_of_a_chunk);
      } else {
            lb::solve_with_the_upper_triangle(h.f.factor, h.K, work, h.f.rows_of_a_chunk);
      }

}

class node_of_rows_solved_through_a_matrix_held_once final : public stan::math::vari {

public:
      rows_solved_through_a_matrix_held_once h_;
      matrix_operand_run_by_chunks a_;
      matrix_operand_run_by_chunks b_;

      node_of_rows_solved_through_a_matrix_held_once(const rows_solved_through_a_matrix_held_once& h,
                                                     const matrix_operand_run_by_chunks& a,
                                                     const matrix_operand_run_by_chunks& b)
          : stan::math::vari(0.0),
            h_(h),
            a_(a),
            b_(b) {}

      void chain() final {

            const long R = h_.R;
            const long K = h_.K;
            const long r = h_.rows_of_a_chunk;
            double* const y = h_.work;
            const double* const x = h_.x_values;
            const bool symmetric = h_.kind == static_cast<int>(matrix_held_for_rows::symmetric_factor);
            const bool lower = h_.kind == static_cast<int>(matrix_held_for_rows::lower_triangle);
            //// (cut IS1, #3's design: each chunk's solved adjoints kept as the K x c block Y_c, then A's adjoint summed as
            ////  one K x K product G -= Y_c X_c (X_c the chunk's rows of x), stock's adjA = -adjB x^T as one product
            ////  (rev/fun/mdivide_left_ldlt.hpp:58-60), and A's adjoint takes G once an element after the last chunk,
            ////  in place of K x K adds a row; y, the forward's work row, is not read here)
            (void)y;
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> X(x, R, K);
            double* const Y_store = h_.adjoints_of_a_chunk;
            double* const G_store = h_.G;
            const bool A_takes_G = a_.has_vars && G_store != nullptr;
            if (A_takes_G) {
                  for (long k = 0; k < K * K; k++) G_store[k] = 0.0;
            }
            //// (cut ISB1: through a held LDLT (symmetric, so M^{-T} = M^{-1}) the chunk's c rows of adjX are solved together,
            ////  one solve_in_place_by_the_ldlt_of_a_block on Y_c, then b's adds in the same (i, k) order; every other kind
            ////  keeps the row loop)
            //// (cut RSB1: BLAS3 TRSM / LDLT block solve for every kind of held matrix in reverse reusing Y_store,
            ////  replacing the scalar column loop for LLT, lower_triangle, and upper_triangle. Original guard kept below)
            const bool the_chunk_is_solved_together
                = (symmetric && (h_.f.kind == static_cast<int>(factor_of_a_left_solve::ldlt)
                                 || h_.f.kind == static_cast<int>(factor_of_a_left_solve::llt)))
                  || !symmetric;
            for (long s = 0; s < R; s += r) {
                  const long e = std::min(R, s + r);
                  const long c = e - s;
                  if (the_chunk_is_solved_together) {
                        for (long i = s; i < e; i++) row_into_the_work(h_.x_adjoints, R, K, i, Y_store + (i - s) * K);
                        const Eigen::Map<Eigen::Matrix<double, -1, -1>> factor(h_.f.factor, K, K);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> Y_block(Y_store, K, c);
                        if (symmetric && h_.f.kind == static_cast<int>(factor_of_a_left_solve::ldlt)) {
                              solve_in_place_by_the_ldlt_of_a_block(factor, h_.f.transpositions, Y_block);
                        } else if (symmetric && h_.f.kind == static_cast<int>(factor_of_a_left_solve::llt)) {
                              factor.triangularView<Eigen::Lower>().solveInPlace(Y_block);
                              factor.transpose().triangularView<Eigen::Upper>().solveInPlace(Y_block);
                        } else if (lower) {
                              factor.triangularView<Eigen::Lower>().solveInPlace(Y_block);
                        } else {
                              factor.triangularView<Eigen::Upper>().solveInPlace(Y_block);
                        }
                        if (b_.has_vars) {
                              for (long i = s; i < e; i++) {
                                    const double* const y_i = Y_store + (i - s) * K;
                                    for (long k = 0; k < K; k++) b_.add_to_the_adjoint(i + k * R, y_i[k]);
                              }
                        }
                  }
                  for (long i = s; i < e && !the_chunk_is_solved_together; i++) {
                        double* const y_i = Y_store + (i - s) * K;
                        //// (adjB = M^{-T} adjX for row i, stock's rev file)
                        row_into_the_work(h_.x_adjoints, R, K, i, y_i);
                        solve_the_adjoint_of_one_row(h_, y_i);
                        //// (stock: arena_B.adj() += adjB; row i of b is column i of b^T)
                        if (b_.has_vars) {
                              for (long k = 0; k < K; k++) b_.add_to_the_adjoint(i + k * R, y_i[k]);
                        }
                  }
                  if (A_takes_G) {
                        //// (stock: arena_A.adj() -= adjB * res.val().transpose(), the chunk's c columns of each)
                        const Eigen::Map<const Eigen::Matrix<double, -1, -1>> Y_c(Y_store, K, c);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> G(G_store, K, K);
                        G.noalias() -= Y_c * X.middleRows(s, c);
                  }
            }
            if (!A_takes_G) return;
            if (symmetric) {
                  for (long q = 0; q < K; q++) {
                        for (long p = 0; p < K; p++) {
                              const double g_pq = G_store[p + q * K];
                              if (h_.half_to_each_side) {
                                    //// (inverse_spd: stock's mmt = 0.5 (m + m^T) gives half of mmt's adjoint to m(p, q)
                                    ////  and half to m(q, p))
                                    a_.add_to_the_adjoint(p + q * K, 0.5 * g_pq);
                                    a_.add_to_the_adjoint(q + p * K, 0.5 * g_pq);
                              } else {
                                    a_.add_to_the_adjoint(p + q * K, g_pq);
                              }
                        }
                  }
            } else {
                  //// (stock rev/fun/mdivide_left_tri.hpp:86-99 for M = A^T: adjM = -adjB x^T on M's triangle; M(p, q) is
                  ////  A(q, p), so A(q, p) += G(p, q) on A's own triangle, the pairs the old body added)
                  for (long p = 0; p < K; p++) {
                        const long q_first = lower ? p : 0;
                        const long q_last = lower ? K : p + 1;
                        for (long q = q_first; q < q_last; q++) {
                              a_.add_to_the_adjoint(q + p * K, G_store[p + q * K]);
                        }
                  }
            }

      }

};

//// (the R x K result of vars over x's values and adjoints in the store, holding no rows of its own: by columns of R as
////  operations_piece_11.hpp:3750-3759 holds a matrix result when R >= K, by rows of K (stride R) as :3760-3768 when
////  R < K; a row vector (R = 1) holds one operation, as a row of vars the engine holds)
template <typename Result>
inline Result result_of_vars_held_over_the_store(const double* x_values,
                                                 double* x_adjoints,
                                                 const long R,
                                                 const long K) {

      namespace ac = ::nico::auto_chunking;
      Result result;
      if constexpr (std::is_same<Result, ac::var_matrix>::value) {
            auto& st = reinterpret_cast<ac::var_matrix_storage&>(result);
            if (R >= K) {
                  st.nico_wait(R, K);
                  for (long c = 0; c < K; c++) {
                        st.nico_hold_the_column(
                            c, ac::hold_an_arena_column_with_adjoints(x_values + c * R, x_adjoints + c * R, R, 1));
                  }
            } else {
                  st.nico_wait_in_rows(R, K);
                  for (long i = 0; i < R; i++) {
                        st.nico_hold_the_row(i, ac::hold_an_arena_column_with_adjoints(x_values + i, x_adjoints + i, K, R));
                  }
            }
      } else {
            static_assert(std::is_same<Result, Eigen::Matrix<stan::math::var, 1, -1>>::value,
                          "a matrix or a row vector of vars");
            using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
            reinterpret_cast<row_storage&>(result).nico_hold(
                ac::hold_an_arena_column_with_adjoints(x_values, x_adjoints, K, 1), K);
      }
      return result;

}

//// (is_read_in_place_by_rows, the gate's test of an operand: in rows_solved_through_a_matrix_held_once_declared.hpp, so
////  the wirings read it)

//// (A's values into the block of the store, chunk by chunk; for the spd functions stock's checks on the values in
////  place, check_symmetric (prim/err/check_symmetric.hpp: |A(m, n) - A(n, m)| <= 1e-8) and check_not_nan: when one
////  fails, stock's own check runs on the whole operand and throws stock's message)
template <typename TA>
inline void values_of_A_into_the_block(matrix_operand_run_by_chunks& a_o,
                                       const TA& A,
                                       double* block,
                                       const long K,
                                       const long r,
                                       const char* function,
                                       const char* name,
                                       const bool checks_symmetric_and_not_nan) {

      values_into_a_block(a_o, A, block, K * K, r);
      if (!checks_symmetric_and_not_nan) return;
      bool every_element_checks = true;
      for (long q = 0; q < K && every_element_checks; q++) {
            for (long p = 0; p < K; p++) {
                  const double a_pq = block[p + q * K];
                  if (std::isnan(a_pq) || !(std::fabs(a_pq - block[q + p * K]) <= 1e-8)) {
                        every_element_checks = false;
                        break;
                  }
            }
      }
      if (!every_element_checks) {
            stan::math::check_symmetric(function, name, A);
            stan::math::check_not_nan(function, name, A);
      }

}

//// (b's values read chunk by chunk into its operand's store, taken once)
template <typename TB>
inline matrix_operand_run_by_chunks operand_of_b_read_by_chunks(const TB& b,
                                                               const long R,
                                                               const long K,
                                                               const long r) {

      matrix_operand_run_by_chunks b_o = matrix_operand_of(b);
      for (long s = 0; s < R * K; s += r) {
            fill_the_elements_of(b_o, b, s, std::min(R * K - s, r));
      }
      return b_o;

}

//// (the forward of every row into x, chunk by chunk of rows: row i of b (or of I) into the work row, stock's left
////  solve of column i through the held matrix, the row back into x)
inline void forward_of_every_row(rows_solved_through_a_matrix_held_once& h,
                                 const matrix_operand_run_by_chunks& b_o,
                                 const bool b_is_the_identity) {

      const long R = h.R;
      const long K = h.K;
      const long r = h.rows_of_a_chunk;
      h.work = ::nico::auto_chunking::numbers_of_the_evaluation(K);
      //// (cut ISB1: through a held LDLT, each chunk's c rows solved together, Eigen's own LDLT solve of a K x c block
      ////  (solve_in_place_by_the_ldlt_of_a_block, as stock's ldlt.solve of all its columns together) over the chunk's
      ////  store adjoints_of_a_chunk, made before this forward; every other kind keeps the row loop below)
      //// (cut RSB1: extend ISB1 chunked block solve to LLT, lower_triangle, and upper_triangle via BLAS3 TRSM
      ////  reusing adjoints_of_a_chunk. Original scalar loop preserved below)
      const bool symmetric_fwd = h.kind == static_cast<int>(matrix_held_for_rows::symmetric_factor);
      const bool lower_fwd = h.kind == static_cast<int>(matrix_held_for_rows::lower_triangle);
      const bool can_block_solve_fwd
          = (h.adjoints_of_a_chunk != nullptr)
            && ((symmetric_fwd && (h.f.kind == static_cast<int>(factor_of_a_left_solve::ldlt)
                                   || h.f.kind == static_cast<int>(factor_of_a_left_solve::llt)))
                || !symmetric_fwd);
      if (can_block_solve_fwd) {
            const Eigen::Map<Eigen::Matrix<double, -1, -1>> factor(h.f.factor, K, K);
            for (long s = 0; s < R; s += r) {
                  const long e = std::min(R, s + r);
                  const long c = e - s;
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> block(h.adjoints_of_a_chunk, K, c);
                  for (long i = s; i < e; i++) {
                        double* const column = h.adjoints_of_a_chunk + (i - s) * K;
                        if (b_is_the_identity) {
                              for (long k = 0; k < K; k++) column[k] = (k == i) ? 1.0 : 0.0;
                        } else {
                              for (long k = 0; k < K; k++) column[k] = b_o.value(i + k * R);
                        }
                  }
                  if (symmetric_fwd && h.f.kind == static_cast<int>(factor_of_a_left_solve::ldlt)) {
                        solve_in_place_by_the_ldlt_of_a_block(factor, h.f.transpositions, block);
                  } else if (symmetric_fwd && h.f.kind == static_cast<int>(factor_of_a_left_solve::llt)) {
                        factor.triangularView<Eigen::Lower>().solveInPlace(block);
                        factor.transpose().triangularView<Eigen::Upper>().solveInPlace(block);
                  } else if (lower_fwd) {
                        factor.transpose().triangularView<Eigen::Upper>().solveInPlace(block);
                  } else {
                        factor.transpose().triangularView<Eigen::Lower>().solveInPlace(block);
                  }
                  for (long i = s; i < e; i++) {
                        const double* const column = h.adjoints_of_a_chunk + (i - s) * K;
                        for (long k = 0; k < K; k++) h.x_values[i + k * R] = column[k];
                        if (h.x_adjoints != nullptr) {
                              for (long k = 0; k < K; k++) h.x_adjoints[i + k * R] = 0.0;
                        }
                  }
            }
            return;
      }
      for (long s = 0; s < R; s += r) {
            const long e = std::min(R, s + r);
            for (long i = s; i < e; i++) {
                  if (b_is_the_identity) {
                        for (long k = 0; k < K; k++) h.work[k] = (k == i) ? 1.0 : 0.0;
                  } else {
                        for (long k = 0; k < K; k++) h.work[k] = b_o.value(i + k * R);
                  }
                  solve_one_row(h, h.work);
                  for (long k = 0; k < K; k++) h.x_values[i + k * R] = h.work[k];
                  if (h.x_adjoints != nullptr) {
                        for (long k = 0; k < K; k++) h.x_adjoints[i + k * R] = 0.0;
                  }
            }
      }

}

//// (a result of vars: x and its adjoints in the store, the node with stock's partials, the result held over them)
template <typename Result>
inline Result rows_of_vars_solved(rows_solved_through_a_matrix_held_once& h,
                                  const matrix_operand_run_by_chunks& a_o,
                                  const matrix_operand_run_by_chunks& b_o,
                                  const bool b_is_the_identity) {

      namespace ac = ::nico::auto_chunking;
      h.x_values = ac::numbers_of_the_evaluation(h.R * h.K);
      h.x_adjoints = ac::numbers_of_the_evaluation(h.R * h.K);
      //// (cut IS1: the solved adjoints of one chunk of rows, and A's K x K sum, beside x)
      h.adjoints_of_a_chunk = ac::numbers_of_the_evaluation(h.K * std::max(1L, std::min(h.R, h.rows_of_a_chunk)));
      h.G = a_o.has_vars ? ac::numbers_of_the_evaluation(h.K * h.K) : nullptr;
      forward_of_every_row(h, b_o, b_is_the_identity);
      (void)(new node_of_rows_solved_through_a_matrix_held_once(h, a_o, b_o));
      return result_of_vars_held_over_the_store<Result>(h.x_values, h.x_adjoints, h.R, h.K);

}

//// (a result of numbers: x written into the storage made once and given as a view of it, as
////  functions/draws_of_an_rng_in_storage_made_once.hpp:66-75 gives an Eigen result of numbers; Plain is stock's own
////  return type, named by the caller)
template <typename Plain>
inline Eigen::Map<Plain> rows_of_numbers_solved(rows_solved_through_a_matrix_held_once& h,
                                                const matrix_operand_run_by_chunks& b_o,
                                                const bool b_is_the_identity) {

      Eigen::Map<Plain> x = eigen_of_draws_in_storage_made_once<Plain>(h.R, h.K);
      h.x_values = x.data();
      h.x_adjoints = nullptr;
      forward_of_every_row(h, b_o, b_is_the_identity);
      return x;

}

//// (the LLT of A held once, as 089's mdivide_left_spd_by_chunks factors it: Eigen's own llt_inplace<double,
////  Lower>::blocked on the block, then stock's not-positive-definite message (prim/err/check_pos_definite.hpp:84-88))
inline void llt_of_the_block_held_once(rows_solved_through_a_matrix_held_once& h,
                                       const char* function) {

      Eigen::Map<Eigen::Matrix<double, -1, -1>> F(h.f.factor, h.K, h.K);
      const bool ok = Eigen::internal::llt_inplace<double, Eigen::Lower>::blocked(F) == -1;
      if (!ok || !(F.diagonal().array() > 0.0).all()) {
            stan::math::throw_domain_error(function, "Matrix", " is not positive definite", "A");
      }

}

}  // namespace chunked_functions
}  // namespace nico
