#pragma once
//// The matrix functions of a var_value matrix (Stan's var<Matrix>), chunk by chunk (his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562), in place of the old routes of their rev/fun files with a fixed width of 32 and
//// whole arena results made in the call (removed 25 Nov):
////   mdivide_left, mdivide_left_spd, mdivide_left_tri, mdivide_left_ldlt: X = A^{-1} B, run by blocks of columns of the
////     right-hand side B at the chunk size of the one calculator (for_each_chunk, chunk_size_of); A^{-1} solved once
////     from a factor of A (Eigen's own partial-pivot LU or LLT, run in place over a copy in the store; the triangle;
////     the LDLT factor given) a block of columns of the identity at a time; the reverse, Stan's own adjB = A^{-T} adjX
////     and adjA -= adjB X^T (its triangle for mdivide_left_tri), block by block of columns;
////   log_determinant, log_determinant_spd, log_determinant_ldlt: the log determinant from the factor, its gradient
////     A^{-T} solved a block of columns at a time, added block by block in the reverse;
////   matrix_power: Stan's own powers M^i = M M^{i-1} and its own reverse loop, block by block of columns;
////   multiply_lower_tri_self_transpose: Stan's own tril(L) tril(L)^T and its own reverse, block by block of rows.
//// Every result, factor, pivot, inverse and power sits in the store of the evaluation made once
//// (numbers_of_the_evaluation, var_matrix_in_the_store_of_the_evaluation); no factor object is made (Eigen's in-place
//// factor functions run over the store); a matrix of numbers is read where it is in the forward (the reverse never
//// reads it) or copied into the store when a factor is made in place over it.
//// (WITHDRAWN 25 Nov, commented out whole: RULE BROKEN, the coordinator's audit: inverse_by_blocks_of_columns held a
////  full K x K inverse (lines 67-79), lu_in_the_store held and copied a full K x K LU (85-115), llt_in_the_store a full
////  K x K LLT (139-153), and the column loop over K made K x len blocks not proven within min(50, chunk_size); nothing
////  in the tree reaches this file (operations.hpp's include and every rev file's route are commented out); the design
////  under review is /tmp/chat_d_task1/stan_functions/design_traces_of_part_2.md)
#if 0
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/matrix_functions_run_by_chunks_declared.hpp>
#include <algorithm>
#include <cmath>
#include <utility>

namespace nico {
namespace chunked_functions {

using map_of_a_matrix_function_t = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
using const_map_of_a_matrix_function_t = Eigen::Map<const Eigen::Matrix<double, -1, -1>>;

//// (an operand's values where they are, and a var_value's adjoints; a matrix of numbers has none)
template <typename X>
inline const double* values_of_a_matrix_operand(const X& x) {

      if constexpr (stan::is_var_matrix<std::decay_t<X>>::value) {
            return x.val().data();
      } else {
            return x.data();
      }

}
template <typename X>
inline double* adjoints_of_a_matrix_operand(const X& x) {

      if constexpr (stan::is_var_matrix<std::decay_t<X>>::value) {
            return x.adj().data();
      } else {
            (void)x;
            return nullptr;
      }

}
//// (n numbers copied into the store of the evaluation chunk by chunk, for a factor made in place over them)
inline double* copy_into_the_store_of_the_evaluation(const double* x,
                                                     const long n) {

      namespace ac = ::nico::auto_chunking;
      double* const store = ac::numbers_of_the_evaluation(n);
      ac::for_each_chunk(n, [store, x](const long s, const long len) {
            for (long i = s; i < s + len; i++) store[i] = x[i];
      });
      return store;

}
//// (A^{-1}, K x K, in the store of the evaluation: the identity a block of columns at a time, solved in place by
////  solve(block), the factor's own solve)
template <typename Solve>
inline double* inverse_by_blocks_of_columns(const long K,
                                            const Solve& solve) {

      namespace ac = ::nico::auto_chunking;
      double* const inverse = ac::numbers_of_the_evaluation(K * K);
      map_of_a_matrix_function_t the_inverse(inverse, K, K);
      ac::for_each_chunk(K, [&](const long s, const long len) {
            auto columns = the_inverse.middleCols(s, len);
            columns.setZero();
            for (long j = 0; j < len; j++) columns(s + j, j) = 1.0;
            solve(columns);
      });
      return inverse;

}
//// (Eigen's own partial-pivot LU, partial_lu_inplace (what PartialPivLU runs), in place over a copy of A in the store,
////  its row transpositions in the store; the factor's solve of a block: the transpositions, the unit lower triangle, the
////  upper triangle, as PartialPivLU's own _solve_impl)
struct lu_in_the_store {

      double* lu = nullptr;
      int* transpositions = nullptr;
      long K = 0;

      lu_in_the_store(const double* a_values,
                      const long K_)
          : K(K_) {

            namespace ac = ::nico::auto_chunking;
            lu = copy_into_the_store_of_the_evaluation(a_values, K * K);
            static_assert(sizeof(int) <= sizeof(double), "an int fits in one number");
            transpositions = reinterpret_cast<int*>(ac::numbers_of_the_evaluation(K));
            map_of_a_matrix_function_t the_lu(lu, K, K);
            Eigen::Map<Eigen::Matrix<int, -1, 1>> the_indices(transpositions, K);
            Eigen::TranspositionsWrapper<Eigen::Map<Eigen::Matrix<int, -1, 1>>> the_transpositions(the_indices);
            int number_of_transpositions = 0;
            Eigen::internal::partial_lu_inplace(the_lu, the_transpositions, number_of_transpositions);

      }
      template <typename Block>
      void solve(Block& columns) const {

            for (long k = 0; k < K; k++) {
                  const long t = transpositions[k];
                  if (t != k) columns.row(k).swap(columns.row(t));
            }
            const const_map_of_a_matrix_function_t the_lu(lu, K, K);
            the_lu.template triangularView<Eigen::UnitLower>().solveInPlace(columns);
            the_lu.template triangularView<Eigen::Upper>().solveInPlace(columns);

      }
      double log_absolute_determinant() const {

            namespace ac = ::nico::auto_chunking;
            const const_map_of_a_matrix_function_t the_lu(lu, K, K);
            double value = 0.0;
            ac::for_each_chunk(K, [&](const long s, const long len) {
                  value += the_lu.diagonal().segment(s, len).array().abs().log().sum();
            });
            return value;

      }

};
//// (Eigen's own blocked LLT, llt_inplace<double, Lower>::blocked (what LLT runs), in place over a copy of A in the
////  store; its solve of a block: L, then L^T, as LLT's own _solve_impl; -1 from the factor is success)
struct llt_in_the_store {

      double* l = nullptr;
      long K = 0;
      bool positive_definite = false;

      llt_in_the_store(const double* a_values,
                       const long K_)
          : K(K_) {

            l = copy_into_the_store_of_the_evaluation(a_values, K * K);
            map_of_a_matrix_function_t the_l(l, K, K);
            positive_definite = Eigen::internal::llt_inplace<double, Eigen::Lower>::blocked(the_l) == -1;

      }
      template <typename Block>
      void solve(Block& columns) const {

            const const_map_of_a_matrix_function_t the_l(l, K, K);
            the_l.template triangularView<Eigen::Lower>().solveInPlace(columns);
            the_l.template triangularView<Eigen::Lower>().transpose().solveInPlace(columns);

      }
      double log_determinant() const {

            namespace ac = ::nico::auto_chunking;
            const const_map_of_a_matrix_function_t the_l(l, K, K);
            double value = 0.0;
            ac::for_each_chunk(K, [&](const long s, const long len) {
                  value += 2.0 * the_l.diagonal().segment(s, len).array().log().sum();
            });
            return value;

      }

};

//// (A^{-1} for a kind of square matrix: the LU for a general one, the LLT for a symmetric positive definite one (Stan's
////  own checks: symmetric, not NaN, positive definite), the triangle itself)
inline double* inverse_of_a_kind(const double* a_values,
                                 const long K,
                                 const int kind,
                                 const char* function) {

      if (kind == general_square_matrix) {
            const lu_in_the_store lu(a_values, K);
            return inverse_by_blocks_of_columns(K, [&lu](auto& columns) { lu.solve(columns); });
      } else if (kind == symmetric_positive_definite_matrix) {
            const const_map_of_a_matrix_function_t a(a_values, K, K);
            stan::math::check_symmetric(function, "A", a);
            stan::math::check_not_nan(function, "A", a);
            const llt_in_the_store llt(a_values, K);
            if (!llt.positive_definite) {
                  stan::math::throw_domain_error(function, "Matrix", "", "is not positive definite");
            }
            return inverse_by_blocks_of_columns(K, [&llt](auto& columns) { llt.solve(columns); });
      } else if (kind == lower_triangle) {
            const const_map_of_a_matrix_function_t a(a_values, K, K);
            return inverse_by_blocks_of_columns(
                K, [&a](auto& columns) { a.template triangularView<Eigen::Lower>().solveInPlace(columns); });
      } else {
            const const_map_of_a_matrix_function_t a(a_values, K, K);
            return inverse_by_blocks_of_columns(
                K, [&a](auto& columns) { a.template triangularView<Eigen::Upper>().solveInPlace(columns); });
      }

}

//// (X = A^{-1} B from A^{-1} in the store, by blocks of columns of B; its reverse adjB = A^{-T} adjX, adjA -= adjB X^T,
////  the triangle of adjA for a triangular A)
template <typename B>
stan::math::var_value<values_of_an_operand_t<B>> left_division_from_the_inverse(const double* inverse,
                                                                                const long K,
                                                                                double* a_adjoints,
                                                                                const int kind,
                                                                                const B& b) {

      namespace ac = ::nico::auto_chunking;
      using M = values_of_an_operand_t<B>;
      const long C = static_cast<long>(b.cols());
      const double* const b_values = values_of_a_matrix_operand(b);
      double* const b_adjoints = adjoints_of_a_matrix_operand(b);
      double* x_values = nullptr;
      double* x_adjoints = nullptr;
      stan::math::var_value<M> x = var_matrix_in_the_store_of_the_evaluation<M>(K, C, x_values, x_adjoints);
      {
            const const_map_of_a_matrix_function_t the_inverse(inverse, K, K);
            const const_map_of_a_matrix_function_t vb(b_values, K, C);
            map_of_a_matrix_function_t vx(x_values, K, C);
            ac::for_each_chunk(C, [&](const long s, const long len) {
                  vx.middleCols(s, len).noalias() = the_inverse * vb.middleCols(s, len);
            });
      }
      const long most_columns = std::max(1L, std::min(C, ac::chunk_size_of(C)));
      double* const adjb_of_a_block = ac::numbers_of_the_evaluation(K * most_columns);
      double* const adja = a_adjoints != nullptr ? ac::numbers_of_the_evaluation(K * K) : nullptr;
      stan::math::reverse_pass_callback(
          [inverse, K, C, a_adjoints, b_adjoints, x_values, x_adjoints, adjb_of_a_block, adja, kind]() mutable {
                const const_map_of_a_matrix_function_t the_inverse(inverse, K, K);
                const const_map_of_a_matrix_function_t vx(x_values, K, C);
                const const_map_of_a_matrix_function_t g(x_adjoints, K, C);
                if (adja != nullptr) map_of_a_matrix_function_t(adja, K, K).setZero();
                ac::for_each_chunk(C, [&](const long s, const long len) {
                      map_of_a_matrix_function_t adjb(adjb_of_a_block, K, len);
                      adjb.noalias() = the_inverse.transpose() * g.middleCols(s, len);
                      if (b_adjoints != nullptr) map_of_a_matrix_function_t(b_adjoints, K, C).middleCols(s, len) += adjb;
                      if (adja != nullptr) {
                            map_of_a_matrix_function_t(adja, K, K).noalias() -= adjb * vx.middleCols(s, len).transpose();
                      }
                });
                if (a_adjoints != nullptr) {
                      map_of_a_matrix_function_t the_adjoints(a_adjoints, K, K);
                      const const_map_of_a_matrix_function_t sum_of_the_blocks(adja, K, K);
                      for (long j = 0; j < K; j++) {
                            for (long i = 0; i < K; i++) {
                                  const bool in_the_triangle = kind == lower_triangle   ? i >= j
                                                               : kind == upper_triangle ? i <= j
                                                                                        : true;
                                  if (in_the_triangle) the_adjoints(i, j) += sum_of_the_blocks(i, j);
                            }
                      }
                }
          });
      return x;

}

template <typename A, typename B>
stan::math::var_value<values_of_an_operand_t<B>> left_division_by_chunks(const A& a,
                                                                         const B& b,
                                                                         const int kind) {

      const long K = static_cast<long>(a.rows());
      const char* const function = kind == symmetric_positive_definite_matrix ? "mdivide_left_spd"
                                   : kind == general_square_matrix          ? "mdivide_left"
                                                                            : "mdivide_left_tri";
      const double* const inverse = inverse_of_a_kind(values_of_a_matrix_operand(a), K, kind, function);
      return left_division_from_the_inverse(inverse, K, adjoints_of_a_matrix_operand(a), kind, b);

}

template <typename F, typename B>
stan::math::var_value<values_of_an_operand_t<B>> left_division_of_a_factor_by_chunks(F& factor,
                                                                                     const B& b) {

      const long K = static_cast<long>(factor.matrix().rows());
      const double* const inverse
          = inverse_by_blocks_of_columns(K, [&factor](auto& columns) { factor.ldlt().solveInPlace(columns); });
      return left_division_from_the_inverse(inverse, K, adjoints_of_a_matrix_operand(factor.matrix()),
                                            general_square_matrix, b);

}

//// (the reverse of a log determinant: adjA += adj inverse^T, or adj inverse for a symmetric factor, block by block of
////  columns)
inline void add_the_inverse_to_the_adjoints(const double* inverse,
                                            double* adjoints,
                                            const long K,
                                            const double adj,
                                            const bool transposed) {

      namespace ac = ::nico::auto_chunking;
      const const_map_of_a_matrix_function_t the_inverse(inverse, K, K);
      map_of_a_matrix_function_t the_adjoints(adjoints, K, K);
      ac::for_each_chunk(K, [&](const long s, const long len) {
            if (transposed) {
                  the_adjoints.middleCols(s, len) += adj * the_inverse.middleRows(s, len).transpose();
            } else {
                  the_adjoints.middleCols(s, len) += adj * the_inverse.middleCols(s, len);
            }
      });

}

template <typename A>
stan::math::var log_determinant_by_chunks(const A& a,
                                          const int kind) {

      const long K = static_cast<long>(a.rows());
      const double* const a_values = values_of_a_matrix_operand(a);
      double value = 0.0;
      const double* inverse = nullptr;
      if (kind == general_square_matrix) {
            //// (log |det A| from the LU's diagonal, as Stan's logAbsDeterminant)
            const lu_in_the_store lu(a_values, K);
            value = lu.log_absolute_determinant();
            inverse = inverse_by_blocks_of_columns(K, [&lu](auto& columns) { lu.solve(columns); });
      } else {
            //// (log_determinant_spd: the LLT of the symmetric matrix; a matrix the factor fails on stops as Stan's)
            const llt_in_the_store llt(a_values, K);
            if (!llt.positive_definite) {
                  constexpr double y = 0;
                  stan::math::throw_domain_error("log_determinant_spd", "matrix argument", y,
                                                 "matrix is negative definite");
            }
            value = llt.log_determinant();
            inverse = inverse_by_blocks_of_columns(K, [&llt](auto& columns) { llt.solve(columns); });
      }
      double* const adjoints = adjoints_of_a_matrix_operand(a);
      return stan::math::make_callback_var(value, [inverse, adjoints, K](auto& vi) mutable {
            add_the_inverse_to_the_adjoints(inverse, adjoints, K, vi.adj(), true);
      });

}

template <typename F>
stan::math::var log_determinant_of_a_factor_by_chunks(F& factor) {

      namespace ac = ::nico::auto_chunking;
      const long K = static_cast<long>(factor.matrix().rows());
      double value = 0.0;
      ac::for_each_chunk(K, [&](const long s, const long len) {
            value += factor.ldlt().vectorD().segment(s, len).array().log().sum();
      });
      const double* const inverse
          = inverse_by_blocks_of_columns(K, [&factor](auto& columns) { factor.ldlt().solveInPlace(columns); });
      double* const adjoints = adjoints_of_a_matrix_operand(factor.matrix());
      return stan::math::make_callback_var(value, [inverse, adjoints, K](auto& vi) mutable {
            add_the_inverse_to_the_adjoints(inverse, adjoints, K, vi.adj(), false);
      });

}

//// (Stan's own matrix_power for n >= 2: M^i = M M^{i-1}, the powers 2 .. n - 1 in the store; its own reverse:
////  adj_M += adj_C (M^{i-1})^T and adj_C = M^T adj_C for i = n .. 2, then M.adj += adj_M + adj_C)
template <typename A>
stan::math::var_value<values_of_an_operand_t<A>> matrix_power_by_chunks(const A& a,
                                                                        const int n) {

      namespace ac = ::nico::auto_chunking;
      using M = values_of_an_operand_t<A>;
      const long K = static_cast<long>(a.rows());
      const long KK = K * K;
      const double* const m = values_of_a_matrix_operand(a);
      double* const m_adjoints = adjoints_of_a_matrix_operand(a);
      double* result_values = nullptr;
      double* result_adjoints = nullptr;
      stan::math::var_value<M> result = var_matrix_in_the_store_of_the_evaluation<M>(K, K, result_values, result_adjoints);
      double* const powers = n > 2 ? ac::numbers_of_the_evaluation(static_cast<long>(n - 2) * KK) : nullptr;
      const auto power = [m, powers, result_values, KK, n](const int i) -> double* {
            if (i == 1) return const_cast<double*>(m);
            if (i == n) return result_values;
            return powers + static_cast<long>(i - 2) * KK;
      };
      const const_map_of_a_matrix_function_t vm(m, K, K);
      for (int i = 2; i <= n; i++) {
            map_of_a_matrix_function_t next(power(i), K, K);
            const const_map_of_a_matrix_function_t previous(power(i - 1), K, K);
            ac::for_each_chunk(K, [&](const long s, const long len) {
                  next.middleCols(s, len).noalias() = vm * previous.middleCols(s, len);
            });
      }
      double* const adj_c = ac::numbers_of_the_evaluation(KK);
      double* const adj_c_next = ac::numbers_of_the_evaluation(KK);
      double* const adj_m = ac::numbers_of_the_evaluation(KK);
      stan::math::reverse_pass_callback(
          [m, m_adjoints, powers, result_values, result_adjoints, adj_c, adj_c_next, adj_m, K, KK, n]() mutable {
                const auto power_r = [m, powers, result_values, KK, n](const int i) -> const double* {
                      if (i == 1) return m;
                      if (i == n) return result_values;
                      return powers + static_cast<long>(i - 2) * KK;
                };
                const const_map_of_a_matrix_function_t vm_r(m, K, K);
                double* c = adj_c;
                double* c_next = adj_c_next;
                ac::for_each_chunk(KK, [&](const long s, const long len) {
                      for (long i = s; i < s + len; i++) {
                            c[i] = result_adjoints[i];
                            adj_m[i] = 0.0;
                      }
                });
                for (int i = n; i > 1; --i) {
                      const const_map_of_a_matrix_function_t the_c(c, K, K);
                      const const_map_of_a_matrix_function_t p(power_r(i - 1), K, K);
                      map_of_a_matrix_function_t the_m(adj_m, K, K);
                      map_of_a_matrix_function_t the_c_next(c_next, K, K);
                      ac::for_each_chunk(K, [&](const long s, const long len) {
                            the_m.middleCols(s, len).noalias() += the_c * p.middleRows(s, len).transpose();
                      });
                      ac::for_each_chunk(K, [&](const long s, const long len) {
                            the_c_next.middleCols(s, len).noalias() = vm_r.transpose() * the_c.middleCols(s, len);
                      });
                      std::swap(c, c_next);
                }
                ac::for_each_chunk(KK, [&](const long s, const long len) {
                      for (long i = s; i < s + len; i++) m_adjoints[i] += adj_m[i] + c[i];
                });
          });
      return result;

}

//// (Stan's own multiply_lower_tri_self_transpose: tril(L) tril(L)^T, R x R, by blocks of its columns; its own reverse
////  L.adj += ((G^T + G) tril(L)) on its lower triangle, by blocks of rows; tril(L) copied into the store)
template <typename A>
stan::math::var_value<values_of_an_operand_t<A>> multiply_lower_tri_self_transpose_by_chunks(const A& a) {

      namespace ac = ::nico::auto_chunking;
      using M = values_of_an_operand_t<A>;
      const long R = static_cast<long>(a.rows());
      const long C = static_cast<long>(a.cols());
      const double* const l = values_of_a_matrix_operand(a);
      double* const l_adjoints = adjoints_of_a_matrix_operand(a);
      double* const lower = ac::numbers_of_the_evaluation(R * C);
      ac::for_each_chunk(C, [&](const long s, const long len) {
            for (long j = s; j < s + len; j++) {
                  for (long i = 0; i < R; i++) lower[i + j * R] = i >= j ? l[i + j * R] : 0.0;
            }
      });
      double* result_values = nullptr;
      double* result_adjoints = nullptr;
      stan::math::var_value<M> result = var_matrix_in_the_store_of_the_evaluation<M>(R, R, result_values, result_adjoints);
      {
            const const_map_of_a_matrix_function_t lt(lower, R, C);
            map_of_a_matrix_function_t vr(result_values, R, R);
            ac::for_each_chunk(R, [&](const long s, const long len) {
                  vr.middleCols(s, len).noalias() = lt * lt.middleRows(s, len).transpose();
            });
      }
      const long most_rows = std::max(1L, std::min(R, ac::chunk_size_of(R)));
      double* const block = ac::numbers_of_the_evaluation(most_rows * C);
      stan::math::reverse_pass_callback([lower, l_adjoints, result_adjoints, block, R, C]() mutable {
            const const_map_of_a_matrix_function_t lt(lower, R, C);
            const const_map_of_a_matrix_function_t g(result_adjoints, R, R);
            ac::for_each_chunk(R, [&](const long s, const long len) {
                  map_of_a_matrix_function_t t(block, len, C);
                  t.noalias() = g.middleCols(s, len).transpose() * lt;
                  t.noalias() += g.middleRows(s, len) * lt;
                  for (long j = 0; j < C; j++) {
                        for (long i = 0; i < len; i++) {
                              if (s + i >= j) l_adjoints[(s + i) + j * R] += t(i, j);
                        }
                  }
            });
      });
      return result;

}

}  // namespace chunked_functions
}  // namespace nico
#endif
