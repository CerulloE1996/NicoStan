#pragma once
//// mdivide_left (Householder QR, stan/math/rev/fun/mdivide_left.hpp), mdivide_left_spd (LLT, rev/fun/mdivide_left_spd.hpp)
//// and mdivide_left_ldlt (the LDLT factor given, rev/fun/mdivide_left_ldlt.hpp) of a K x K matrix A (vars or numbers) and
//// a column b of K (vars or numbers), chunk by chunk (agent 089, 25 Nov). His BayesMVP pattern (MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): the K x K factor, its K coefficients, its working column, x, x's adjoints and adjB are each one block of the
//// storage made once (eigen_of_draws_in_storage_made_once for the factor, its coefficients and its working column,
//// integers_in_storage_made_once for LDLT's transpositions; numbers_of_the_evaluation for x, its adjoints and adjB, as
//// functions/mdivide_left_tri.hpp), taken once per call and filled in place; nothing else is made. A's and b's values go
//// into the blocks chunk by chunk of the calculator's chunk length. The factor is Eigen's own in-place step of the
//// decomposition stock calls (HouseholderQR::computeInPlace's householder_qr_inplace_unblocked on the block;
//// LLT::compute's llt_inplace<double, Lower>::blocked on the block; LDLT: the factor stock was given, copied into the
//// block). The QR and LLT triangular solves run by blocks of the calculator's chunk length (Eigen's own triangularView
//// solveInPlace on the block's diagonal piece, Eigen's own product for the rest: block substitution, as
//// functions/mdivide_left_tri.hpp); Q and Q^T are Eigen's own applyHouseholderOnTheLeft, reflector by reflector, in
//// Eigen's order; the LDLT solve is agent 077's solve_in_place_by_the_ldlt_of_a_block (functions/inv_wishart_rng.hpp,
//// LDLT.h _solve_impl_transposed step for step), never a second copy. The reverse is Stan's own: adjB = A^{-T} adjX
//// through the same held factor (QR: Q R^{-T} adjX; LLT: L^{-T} L^{-1} adjX; LDLT: the LDLT solve), adjA -= adjB x^T,
//// adjb += adjB, by chunks in stock's order.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_wishart_rng.hpp>
#include <NicoStan/auto_chunking_in_var/functions/solve_of_a_column_through_a_factor_held_once_declared.hpp>
#include <stan/math/prim/err/check_square.hpp>
#include <stan/math/prim/err/check_multiplicable.hpp>
#include <stan/math/prim/err/throw_domain_error.hpp>
#include <algorithm>
#include <cstddef>

namespace nico {
namespace chunked_functions {

//// (the factor held for one call: its kind, K, the K x K factor (column-major), QR's K Householder coefficients,
////  LDLT's K transpositions, and the calculator's chunk length)
struct held_factor_of_a_left_solve {

      int kind = 0;
      long K = 0;
      double* factor = nullptr;
      double* coefficients = nullptr;
      int* transpositions = nullptr;
      long rows_of_a_chunk = 1;

};

namespace left_solve_by_blocks {

using const_block_t = Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>>;
using column_t = Eigen::Map<Eigen::Matrix<double, -1, 1>>;
using const_column_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;

//// (x <- L^{-1} x, L the lower triangle of F: blocks from the first; block [s, e): Eigen's own solve of the block's
////  diagonal piece, then x[e:K] -= F[e:K, s:e] x[s:e])
inline void solve_with_the_lower_triangle(const double* F,
                                          const long K,
                                          double* x,
                                          const long r) {

      for (long s = 0; s < K; s += r) {
            const long m = std::min(K - s, r);
            const long e = s + m;
            column_t x_blk(x + s, m);
            const_block_t diag(F + s + s * K, m, m, Eigen::OuterStride<>(K));
            diag.triangularView<Eigen::Lower>().solveInPlace(x_blk);
            if (e < K) {
                  const_block_t below(F + e + s * K, K - e, m, Eigen::OuterStride<>(K));
                  column_t(x + e, K - e).noalias() -= below * x_blk;
            }
      }

}
//// (y <- L^{-T} y, L the lower triangle of F: blocks from the last; block [s, e): y[s:e] -= F[e:K, s:e]^T y[e:K], then
////  Eigen's own solve of the block's transposed piece)
inline void solve_with_the_transposed_lower_triangle(const double* F,
                                                     const long K,
                                                     double* y,
                                                     const long r) {

      const long n_blocks = (K + r - 1) / r;
      for (long q = n_blocks - 1; q >= 0; q--) {
            const long s = q * r;
            const long m = std::min(K - s, r);
            const long e = s + m;
            column_t y_blk(y + s, m);
            if (e < K) {
                  const_block_t below(F + e + s * K, K - e, m, Eigen::OuterStride<>(K));
                  y_blk.noalias() -= below.transpose() * const_column_t(y + e, K - e);
            }
            const_block_t diag(F + s + s * K, m, m, Eigen::OuterStride<>(K));
            diag.transpose().triangularView<Eigen::Upper>().solveInPlace(y_blk);
      }

}
//// (x <- R^{-1} x, R the upper triangle of F: blocks from the last; block [s, e): x[s:e] -= F[s:e, e:K] x[e:K], then
////  Eigen's own solve of the block's diagonal piece)
inline void solve_with_the_upper_triangle(const double* F,
                                          const long K,
                                          double* x,
                                          const long r) {

      const long n_blocks = (K + r - 1) / r;
      for (long q = n_blocks - 1; q >= 0; q--) {
            const long s = q * r;
            const long m = std::min(K - s, r);
            const long e = s + m;
            column_t x_blk(x + s, m);
            if (e < K) {
                  const_block_t right(F + s + e * K, m, K - e, Eigen::OuterStride<>(K));
                  x_blk.noalias() -= right * const_column_t(x + e, K - e);
            }
            const_block_t diag(F + s + s * K, m, m, Eigen::OuterStride<>(K));
            diag.triangularView<Eigen::Upper>().solveInPlace(x_blk);
      }

}
//// (y <- R^{-T} y, R the upper triangle of F: blocks from the first; block [s, e): Eigen's own solve of the block's
////  transposed piece, then y[e:K] -= F[s:e, e:K]^T y[s:e])
inline void solve_with_the_transposed_upper_triangle(const double* F,
                                                     const long K,
                                                     double* y,
                                                     const long r) {

      for (long s = 0; s < K; s += r) {
            const long m = std::min(K - s, r);
            const long e = s + m;
            column_t y_blk(y + s, m);
            const_block_t diag(F + s + s * K, m, m, Eigen::OuterStride<>(K));
            diag.transpose().triangularView<Eigen::Lower>().solveInPlace(y_blk);
            if (e < K) {
                  const_block_t right(F + s + e * K, m, K - e, Eigen::OuterStride<>(K));
                  column_t(y + e, K - e).noalias() -= right.transpose() * y_blk;
            }
      }

}
//// (Householder reflector k of the QR factor F applied to x[k:K]: Eigen's own applyHouseholderOnTheLeft, its essential
////  part F[k+1:K, k], its coefficient h[k]; the workspace is one number, as a column has one column)
inline void apply_the_reflector(const double* F,
                                const double* h,
                                const long K,
                                const long k,
                                double* x) {

      double workspace[1];
      column_t tail(x + k, K - k);
      const_column_t essential(F + (k + 1) + k * K, K - k - 1);
      tail.applyHouseholderOnTheLeft(essential, h[k], workspace);

}

}  // namespace left_solve_by_blocks

//// (x <- A^{-1} x through the held factor, as stock's solve: QR, HouseholderQR::_solve_impl (c = Q^T b, then R's upper
////  solve); LLT, LLT::solveInPlace (L, then L^T); LDLT, LDLT::_solve_impl_transposed (P, L, D's pseudo-inverse, L^T, P^T))
inline void solve_with_the_held_factor(const held_factor_of_a_left_solve& f,
                                       double* x) {

      namespace lb = left_solve_by_blocks;
      const long K = f.K;
      const long r = f.rows_of_a_chunk;
      if (f.kind == static_cast<int>(factor_of_a_left_solve::householder_qr)) {
            //// (Q^T = H_{K-1} ... H_0: reflector 0 first, as Eigen's householderQ().adjoint() applies them)
            for (long k = 0; k < K; k++) lb::apply_the_reflector(f.factor, f.coefficients, K, k, x);
            lb::solve_with_the_upper_triangle(f.factor, K, x, r);
      } else if (f.kind == static_cast<int>(factor_of_a_left_solve::llt)) {
            lb::solve_with_the_lower_triangle(f.factor, K, x, r);
            lb::solve_with_the_transposed_lower_triangle(f.factor, K, x, r);
      } else {
            const Eigen::Map<Eigen::Matrix<double, -1, -1>> factor(f.factor, K, K);
            Eigen::Map<Eigen::Matrix<double, -1, -1>> dst(x, K, 1);
            solve_in_place_by_the_ldlt_of_a_block(factor, f.transpositions, dst);
      }

}
//// (y <- A^{-T} y through the held factor, as stock's reverse: QR, Q R^{-T} y (householderQ() * R^T.solve(adj));
////  LLT and LDLT, A symmetric, the same solve as the forward)
inline void solve_transposed_with_the_held_factor(const held_factor_of_a_left_solve& f,
                                                  double* y) {

      namespace lb = left_solve_by_blocks;
      const long K = f.K;
      if (f.kind == static_cast<int>(factor_of_a_left_solve::householder_qr)) {
            lb::solve_with_the_transposed_upper_triangle(f.factor, K, y, f.rows_of_a_chunk);
            //// (Q = H_0 ... H_{K-1}: reflector K-1 first)
            for (long k = K - 1; k >= 0; k--) lb::apply_the_reflector(f.factor, f.coefficients, K, k, y);
      } else {
            solve_with_the_held_factor(f, y);
      }

}

class node_of_a_left_solve_run_by_chunks final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks a_;
      matrix_operand_run_by_chunks b_;
      held_factor_of_a_left_solve f_;
      const double* x_values_;
      const double* x_adjoints_;
      double* adj_b_;

      node_of_a_left_solve_run_by_chunks(const matrix_operand_run_by_chunks& a,
                                         const matrix_operand_run_by_chunks& b,
                                         const held_factor_of_a_left_solve& f,
                                         const double* x_values,
                                         const double* x_adjoints,
                                         double* adj_b)
          : stan::math::vari(0.0),
            a_(a),
            b_(b),
            f_(f),
            x_values_(x_values),
            x_adjoints_(x_adjoints),
            adj_b_(adj_b) {}

      void chain() final {

            const long K = f_.K;
            const long r = f_.rows_of_a_chunk;
            //// (adjB = adjX, by chunks, then A^{-T} adjB through the held factor)
            for (long s = 0; s < K; s += r) {
                  const long e = std::min(K, s + r);
                  for (long i = s; i < e; i++) adj_b_[i] = x_adjoints_[i];
            }
            solve_transposed_with_the_held_factor(f_, adj_b_);
            //// (stock: arena_A.adj() -= adjB * res.val().transpose(), column by column; arena_B.adj() += adjB)
            if (a_.has_vars) {
                  for (long j = 0; j < K; j++) {
                        const double x_j = x_values_[j];
                        for (long s = 0; s < K; s += r) {
                              const long e = std::min(K, s + r);
                              for (long i = s; i < e; i++) a_.add_to_the_adjoint(i + j * K, -adj_b_[i] * x_j);
                        }
                  }
            }
            if (b_.has_vars) {
                  for (long s = 0; s < K; s += r) {
                        const long e = std::min(K, s + r);
                        for (long i = s; i < e; i++) b_.add_to_the_adjoint(i, adj_b_[i]);
                  }
            }

      }

};

//// (the values of an operand of `elements` elements into a block, chunk by chunk of the calculator's chunk length)
template <typename T>
inline void values_into_a_block(matrix_operand_run_by_chunks& o,
                                const T& x,
                                double* block,
                                const long elements,
                                const long rows_of_a_chunk) {

      for (long s = 0; s < elements; s += rows_of_a_chunk) {
            const long n = std::min(elements - s, rows_of_a_chunk);
            fill_the_elements_of(o, x, s, n);
            for (long k = s; k < s + n; k++) block[k] = o.value(k);
      }

}

//// (x = A^{-1} b and its node: x and its adjoints in the store; the result a column of vars holding no rows of its own,
////  a handle onto the engine's operation over x's values and adjoints, as functions/mdivide_left_tri.hpp returns it)
template <typename Result, typename TB>
inline Result solve_and_hold(const held_factor_of_a_left_solve& f,
                             const matrix_operand_run_by_chunks& a_o,
                             const TB& b) {

      namespace ac = ::nico::auto_chunking;
      const long K = f.K;
      const long r = f.rows_of_a_chunk;
      matrix_operand_run_by_chunks b_o = matrix_operand_of(b);
      double* const x_values = ac::numbers_of_the_evaluation(K);
      double* const x_adjoints = ac::numbers_of_the_evaluation(K);
      double* const adj_b = ac::numbers_of_the_evaluation(K);
      values_into_a_block(b_o, b, x_values, K, r);
      for (long s = 0; s < K; s += r) {
            const long e = std::min(K, s + r);
            for (long i = s; i < e; i++) x_adjoints[i] = 0.0;
      }
      solve_with_the_held_factor(f, x_values);
      (void)(new node_of_a_left_solve_run_by_chunks(a_o, b_o, f, x_values, x_adjoints, adj_b));
      //// (cut MSV1: a var_value result, made over x's two stores as var_matrix_over_two_stores_of_the_evaluation makes
      ////  one, a view, nothing copied; made after the node, so the node reads x_adjoints after the result's reverse)
      if constexpr (stan::is_var_matrix<Result>::value) {
            const Eigen::Map<typename Result::value_type> values_of_the_result(x_values, K, 1);
            const Eigen::Map<typename Result::value_type> adjoints_of_the_result(x_adjoints, K, 1);
            return Result(new stan::math::vari_value<typename Result::value_type>(values_of_the_result,
                                                                                 adjoints_of_the_result));
      } else {
            Result result;
            ac::storage_of(result).nico_hold(ac::hold_an_arena_column_with_adjoints(x_values, x_adjoints, K, 1), K);
            return result;
      }

}

//// (mdivide_left: stock's checks (check_square, check_multiplicable), then A's values into the factor's block and
////  Eigen's own in-place Householder QR of the block (HouseholderQR::computeInPlace calls householder_qr_inplace_blocked,
////  whose panels are householder_qr_inplace_unblocked; the unblocked step on the whole block is used: the same
////  reflectors, and no panel matrix T made in the call))
template <typename Result, typename TA, typename TB>
inline Result mdivide_left_by_chunks(const TA& A,
                                     const TB& b) {

      stan::math::check_square("mdivide_left", "A", A);
      stan::math::check_multiplicable("mdivide_left", "A", A, "B", b);
      held_factor_of_a_left_solve f;
      f.kind = static_cast<int>(factor_of_a_left_solve::householder_qr);
      f.K = static_cast<long>(A.rows());
      f.rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(f.K, bytes_of_a_row_of<TB>() + 16);
      const long K = f.K;
      auto F = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(K, K);
      auto h = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, 1>>(K, 1);
      auto working = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, 1>>(K, 1);
      f.factor = F.data();
      f.coefficients = h.data();
      matrix_operand_run_by_chunks a_o = matrix_operand_of(A);
      values_into_a_block(a_o, A, f.factor, K * K, f.rows_of_a_chunk);
      Eigen::internal::householder_qr_inplace_unblocked(F, h, working.data());
      return solve_and_hold<Result>(f, a_o, b);

}

//// (mdivide_left_spd: stock's checks are run by the caller before (check_multiplicable, check_symmetric,
////  check_not_nan); A's values into the factor's block, Eigen's own LLT::compute step (llt_inplace<double,
////  Lower>::blocked) on it, then stock's check_pos_definite test and message on the factor,
////  prim/err/check_pos_definite.hpp:84-88)
template <typename Result, typename TA, typename TB>
inline Result mdivide_left_spd_by_chunks(const TA& A,
                                         const TB& b) {

      held_factor_of_a_left_solve f;
      f.kind = static_cast<int>(factor_of_a_left_solve::llt);
      f.K = static_cast<long>(A.rows());
      f.rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(f.K, bytes_of_a_row_of<TB>() + 16);
      const long K = f.K;
      auto F = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(K, K);
      f.factor = F.data();
      matrix_operand_run_by_chunks a_o = matrix_operand_of(A);
      values_into_a_block(a_o, A, f.factor, K * K, f.rows_of_a_chunk);
      const bool ok = Eigen::internal::llt_inplace<double, Eigen::Lower>::blocked(F) == -1;
      if (!ok || !(F.diagonal().array() > 0.0).all()) {
            stan::math::throw_domain_error("mdivide_left_spd", "Matrix", " is not positive definite", "A");
      }
      return solve_and_hold<Result>(f, a_o, b);

}

//// (mdivide_left_ldlt: the factor stock was given (A.ldlt(), made by make_ldlt_factor), its LDL^T numbers and its
////  transpositions copied into the blocks chunk by chunk, so the reverse reads them after the factor's own scope ends,
////  as stock's make_chainable_ptr(A.ldlt()) keeps a copy; A's vars are A.matrix(), as stock's arena_A)
template <typename Result, typename TF, typename TB>
inline Result mdivide_left_ldlt_by_chunks(TF& A,
                                          const TB& b) {

      const auto& ldlt = A.ldlt();
      const auto& AM = A.matrix();
      held_factor_of_a_left_solve f;
      f.kind = static_cast<int>(factor_of_a_left_solve::ldlt);
      f.K = static_cast<long>(AM.rows());
      f.rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(f.K, bytes_of_a_row_of<TB>() + 16);
      const long K = f.K;
      const long r = f.rows_of_a_chunk;
      auto F = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(K, K);
      f.factor = F.data();
      void* place_of_the_view = nullptr;
      f.transpositions = ::nico::auto_chunking::integers_in_storage_made_once(
          static_cast<std::size_t>(K > 0 ? K : 1), place_of_the_view);
      const auto& LDL = ldlt.matrixLDLT();
      //// (cut DIV6: k % K and k / K stepped with k instead of two integer divisions an element)
      long row_of_k = 0;
      long column_of_k = 0;
      for (long s = 0; s < K * K; s += r) {
            const long n = std::min(K * K - s, r);
            for (long k = s; k < s + n; k++) {
                  f.factor[k] = LDL.coeff(row_of_k, column_of_k);
                  if (++row_of_k == K) {
                        row_of_k = 0;
                        column_of_k++;
                  }
            }
      }
      const auto& P = ldlt.transpositionsP();
      for (long s = 0; s < K; s += r) {
            const long e = std::min(K, s + r);
            for (long i = s; i < e; i++) f.transpositions[i] = static_cast<int>(P.coeff(i));
      }
      matrix_operand_run_by_chunks a_o = matrix_operand_of(AM);
      for (long s = 0; s < K * K; s += r) {
            const long n = std::min(K * K - s, r);
            fill_the_elements_of(a_o, AM, s, n);
      }
      return solve_and_hold<Result>(f, a_o, b);

}

//// ---- mdivide_left_ldlt(A, B) of a K x m column block B of new vars of a chunk's nested tape, A held once as an LDLT
//// factor in a held_factor_of_a_left_solve (moved here from agent 097's ldlt_and_quad_form_of_a_block_held_once.hpp
//// by agent 103, 25 Nov, #2's dedupe; #3 read 097's maths as PASS). Stan's own body of stan/math/rev/fun/
//// mdivide_left_ldlt.hpp:39-50: res = A.ldlt().solve(B.val()); reverse adjB = A.ldlt().solve(res.adj());
//// A.adj -= adjB res^T; B.adj += adjB. Each column solved by solve_with_the_held_factor above (LDLT.h
//// _solve_impl_transposed step for step). A's adjoints go into the numbers given (its operand's partials in the
//// store), or nowhere when A is data. work: 2 K m numbers given by the caller (adjB, then res's values), one block
//// of the store reused by every column block.
class node_of_mdivide_left_ldlt_of_a_block_of_the_held_factor final : public stan::math::vari {

public:
      held_factor_of_a_left_solve f_;
      double* a_adjoints_;
      const stan::math::var* b_vars_;
      const stan::math::var* x_vars_;
      const long m_;
      double* work_;

      node_of_mdivide_left_ldlt_of_a_block_of_the_held_factor(const held_factor_of_a_left_solve& f,
                                                               double* a_adjoints,
                                                               const stan::math::var* b_vars,
                                                               const stan::math::var* x_vars,
                                                               const long m,
                                                               double* work)
          : stan::math::vari(0.0),
            f_(f),
            a_adjoints_(a_adjoints),
            b_vars_(b_vars),
            x_vars_(x_vars),
            m_(m),
            work_(work) {}

      void chain() final {

            using block_t = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
            const long K = f_.K;
            double* const adj_b = work_;
            double* const res = work_ + K * m_;
            //// (cut SLF1: LDLT and LLT solve the chunk's m columns via BLAS3 TRSM; other kinds preserved in else)
            for (long k = 0; k < K * m_; k++) adj_b[k] = x_vars_[k].adj();
            if (f_.kind == static_cast<int>(factor_of_a_left_solve::ldlt)) {
                  const block_t factor(f_.factor, K, K);
                  block_t columns(adj_b, K, m_);
                  solve_in_place_by_the_ldlt_of_a_block(factor, f_.transpositions, columns);
            } else if (f_.kind == static_cast<int>(factor_of_a_left_solve::llt)) {
                  const block_t factor(f_.factor, K, K);
                  block_t columns(adj_b, K, m_);
                  factor.template triangularView<Eigen::Lower>().solveInPlace(columns);
                  factor.template triangularView<Eigen::Lower>().transpose().solveInPlace(columns);
            } else {
                  for (long j = 0; j < m_; j++) solve_with_the_held_factor(f_, adj_b + j * K);
            }
            //// (stock: arena_A.adj() -= adjB * res.val_op().transpose())
            if (a_adjoints_ != nullptr) {
                  for (long k = 0; k < K * m_; k++) res[k] = x_vars_[k].val();
                  block_t(a_adjoints_, K, K).noalias() -= block_t(adj_b, K, m_) * block_t(res, K, m_).transpose();
            }
            //// (stock: arena_B.adj() += adjB)
            for (long k = 0; k < K * m_; k++) b_vars_[k].vi_->adj_ += adj_b[k];

      }

};

//// (the helper of before, kept: it made x as a chunk-length container on each chunk's nested tape)
//// inline ::nico::auto_chunking::new_vars_of_a_chunk mdivide_left_ldlt_of_a_block_of_the_held_factor(
////     const held_factor_of_a_left_solve& f,
////     double* a_adjoints,
////     const ::nico::auto_chunking::new_vars_of_a_chunk& B,
////     const long m,
////     double* work) {
////       const long K = f.K;
////       for (long k = 0; k < K * m; k++) work[k] = B.coeff(k).val();
////       for (long j = 0; j < m; j++) solve_with_the_held_factor(f, work + j * K);
////       ::nico::auto_chunking::new_vars_of_a_chunk X(K * m);
////       for (long k = 0; k < K * m; k++) new (&X.coeffRef(k)) stan::math::var(work[k]);
////       (void)(new node_of_mdivide_left_ldlt_of_a_block_of_the_held_factor(f, a_adjoints, B.data(), X.data(), m, work));
////       return X;
//// }
//// (B: the block's K m vars, in a room of the store the caller took once before its chunk loop; x_room: the room the
////  K m new vars of x are made in, taken the same way, as categorical_logit_lpmf.hpp:134-135; x_room is returned. No
////  container is made here)
inline stan::math::var* mdivide_left_ldlt_of_a_block_of_the_held_factor(const held_factor_of_a_left_solve& f,
                                                                       double* a_adjoints,
                                                                       const stan::math::var* B,
                                                                       const long m,
                                                                       double* work,
                                                                       stan::math::var* x_room) {

      const long K = f.K;
      //// (res = A.ldlt().solve(B.val()), block TRSM for LDLT and LLT)
      for (long k = 0; k < K * m; k++) work[k] = B[k].val();
      if (f.kind == static_cast<int>(factor_of_a_left_solve::ldlt)) {
            const Eigen::Map<Eigen::Matrix<double, -1, -1>> factor(f.factor, K, K);
            Eigen::Map<Eigen::Matrix<double, -1, -1>> columns(work, K, m);
            solve_in_place_by_the_ldlt_of_a_block(factor, f.transpositions, columns);
      } else if (f.kind == static_cast<int>(factor_of_a_left_solve::llt)) {
            const Eigen::Map<Eigen::Matrix<double, -1, -1>> factor(f.factor, K, K);
            Eigen::Map<Eigen::Matrix<double, -1, -1>> columns(work, K, m);
            factor.template triangularView<Eigen::Lower>().solveInPlace(columns);
            factor.template triangularView<Eigen::Lower>().transpose().solveInPlace(columns);
      } else {
            for (long j = 0; j < m; j++) solve_with_the_held_factor(f, work + j * K);
      }
      for (long k = 0; k < K * m; k++) new (x_room + k) stan::math::var(work[k]);
      (void)(new node_of_mdivide_left_ldlt_of_a_block_of_the_held_factor(f, a_adjoints, B, x_room, m, work));
      return x_room;

}

//// ---- The same block solve when B is numbers the caller holds, K m of them one column after the other (as the block
//// solve of numbers of mdivide_left_tri.hpp): its values at b_values, and, when B has vars, its adjoints written at
//// b_adjoints in the same layout, never new vars of B. Stan's own body as above, in stock's order: res =
//// A.ldlt().solve(B.val()); reverse adjB = A.ldlt().solve(res.adj()), A.adj -= adjB res^T, B.adj = adjB (B is read by
//// this solve alone, so its adjoint is adjB, written where the caller reads it; the caller adds it into its partials).
class node_of_mdivide_left_ldlt_of_a_block_of_numbers_of_the_held_factor final : public stan::math::vari {

public:
      held_factor_of_a_left_solve f_;
      double* a_adjoints_;
      double* b_adjoints_;
      const stan::math::var* x_vars_;
      const long m_;
      double* work_;

      node_of_mdivide_left_ldlt_of_a_block_of_numbers_of_the_held_factor(const held_factor_of_a_left_solve& f,
                                                                         double* a_adjoints,
                                                                         double* b_adjoints,
                                                                         const stan::math::var* x_vars,
                                                                         const long m,
                                                                         double* work)
          : stan::math::vari(0.0),
            f_(f),
            a_adjoints_(a_adjoints),
            b_adjoints_(b_adjoints),
            x_vars_(x_vars),
            m_(m),
            work_(work) {}

      void chain() final {

            using block_t = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
            const long K = f_.K;
            double* const adj_b = work_;
            double* const res = work_ + K * m_;
            //// (cut SLF1: LDLT and LLT solve the chunk's m columns via BLAS3 TRSM; other kinds preserved in else)
            for (long k = 0; k < K * m_; k++) adj_b[k] = x_vars_[k].adj();
            if (f_.kind == static_cast<int>(factor_of_a_left_solve::ldlt)) {
                  const block_t factor(f_.factor, K, K);
                  block_t columns(adj_b, K, m_);
                  solve_in_place_by_the_ldlt_of_a_block(factor, f_.transpositions, columns);
            } else if (f_.kind == static_cast<int>(factor_of_a_left_solve::llt)) {
                  const block_t factor(f_.factor, K, K);
                  block_t columns(adj_b, K, m_);
                  factor.template triangularView<Eigen::Lower>().solveInPlace(columns);
                  factor.template triangularView<Eigen::Lower>().transpose().solveInPlace(columns);
            } else {
                  for (long j = 0; j < m_; j++) solve_with_the_held_factor(f_, adj_b + j * K);
            }
            //// (stock: arena_A.adj() -= adjB * res.val_op().transpose())
            if (a_adjoints_ != nullptr) {
                  for (long k = 0; k < K * m_; k++) res[k] = x_vars_[k].val();
                  block_t(a_adjoints_, K, K).noalias() -= block_t(adj_b, K, m_) * block_t(res, K, m_).transpose();
            }
            //// (stock: arena_B.adj() += adjB, B's adjoints starting at 0 as a new var's do)
            if (b_adjoints_ != nullptr) {
                  for (long k = 0; k < K * m_; k++) b_adjoints_[k] = adj_b[k];
            }

      }

};

inline stan::math::var* mdivide_left_ldlt_of_a_block_of_numbers_of_the_held_factor(const held_factor_of_a_left_solve& f,
                                                                                  double* a_adjoints,
                                                                                  const double* b_values,
                                                                                  double* b_adjoints,
                                                                                  const long m,
                                                                                  double* work,
                                                                                  stan::math::var* x_room) {

      const long K = f.K;
      //// (res = A.ldlt().solve(B.val()), block TRSM for LDLT and LLT)
      for (long k = 0; k < K * m; k++) work[k] = b_values[k];
      if (f.kind == static_cast<int>(factor_of_a_left_solve::ldlt)) {
            const Eigen::Map<Eigen::Matrix<double, -1, -1>> factor(f.factor, K, K);
            Eigen::Map<Eigen::Matrix<double, -1, -1>> columns(work, K, m);
            solve_in_place_by_the_ldlt_of_a_block(factor, f.transpositions, columns);
      } else if (f.kind == static_cast<int>(factor_of_a_left_solve::llt)) {
            const Eigen::Map<Eigen::Matrix<double, -1, -1>> factor(f.factor, K, K);
            Eigen::Map<Eigen::Matrix<double, -1, -1>> columns(work, K, m);
            factor.template triangularView<Eigen::Lower>().solveInPlace(columns);
            factor.template triangularView<Eigen::Lower>().transpose().solveInPlace(columns);
      } else {
            for (long j = 0; j < m; j++) solve_with_the_held_factor(f, work + j * K);
      }
      for (long k = 0; k < K * m; k++) new (x_room + k) stan::math::var(work[k]);
      (void)(new node_of_mdivide_left_ldlt_of_a_block_of_numbers_of_the_held_factor(f, a_adjoints, b_adjoints, x_room, m,
                                                                                    work));
      return x_room;

}

}  // namespace chunked_functions
}  // namespace nico
