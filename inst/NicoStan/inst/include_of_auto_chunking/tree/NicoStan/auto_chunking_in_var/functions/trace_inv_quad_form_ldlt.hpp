#pragma once
//// trace_inv_quad_form_ldlt(A, B) = trace(B^T A^-1 B) of Stan's LDLT_factor A (K x K; vars, a var_value or numbers) and
//// a K x M matrix B, chunk by chunk over the columns of B (agent 102, 25 Nov; his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562: one store for the evaluation, carved from the workspace made once).
//// The factor stock was given (A.ldlt(), Eigen's LDLT made by make_ldlt_factor) is held once in the store as agent
//// 089's held factor (held_factor_of_a_left_solve, functions/solve_of_a_column_through_a_factor_held_once.hpp, its LDLT
//// numbers and transpositions copied chunk by chunk as mdivide_left_ldlt_by_chunks copies them), and every column is
//// solved through it by 089's solve_with_the_held_factor (agent 077's LDLT.h solve step for step): that is stock's
//// A.ldlt().solve(B.val()), column by column, block by block, in one working block of the store. Stock keeps the whole
//// of AsolveB on the arena; here it is not kept (Enzo 22:1x, storage must not grow with N as stock's does): each block
//// is solved again in the reverse through the same held factor.
//// Forward: Stan's own body of stan/math/prim/fun/trace_inv_quad_form_ldlt.hpp, B.cwiseProduct(mdivide_left_ldlt(A,
//// B)).sum(), on each block of columns: value += sum of B_blk .* X_blk.
//// Reverse: stock's own partials, stan/math/rev/fun/trace_inv_quad_form_ldlt.hpp: A.adj += -adj X X^T (the sum over
//// the blocks of X_blk X_blk^T, in place in A's adjoint block of the store) and B.adj += 2 adj X. No partial of our own.
#include <NicoStan/auto_chunking_in_var/functions/trace_quad_form.hpp>
#include <NicoStan/auto_chunking_in_var/functions/trace_inv_quad_form_ldlt_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (the LDLT factor stock was given, held once in the store of the evaluation for the solves of one call: its LDL^T
////  numbers and its transpositions, chunk by chunk, as mdivide_left_ldlt_by_chunks (agent 089) copies them)
template <typename TF>
inline held_factor_of_a_left_solve held_ldlt_factor_of(TF& A,
                                                       const long r) {

      const auto& ldlt = A.ldlt();
      held_factor_of_a_left_solve f;
      f.kind = static_cast<int>(factor_of_a_left_solve::ldlt);
      f.K = static_cast<long>(A.matrix().rows());
      f.rows_of_a_chunk = r;
      const long K = f.K;
      f.factor = ::nico::auto_chunking::numbers_of_the_evaluation(std::max(1L, K * K));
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
      return f;

}
//// (X_blk = A^-1 B_blk, the block of B's columns [c0, c0 + m): B's values of the block into the working block X, then
////  each column solved in place through the held factor)
inline void solve_the_columns_through_the_held_factor(const held_factor_of_a_left_solve& f,
                                                      const double* B_values,
                                                      double* X,
                                                      const long c0,
                                                      const long m) {

      const long K = f.K;
      for (long k = 0; k < K * m; k++) X[k] = B_values[c0 * K + k];
      //// (cut TIQ1: block LDLT / BLAS3 TRSM on the whole K x m chunk when m > 1, zero new buffers. Original
      ////  column-by-column loop preserved below)
      if (m > 1 && f.kind == static_cast<int>(factor_of_a_left_solve::ldlt)) {
            const Eigen::Map<Eigen::Matrix<double, -1, -1>> factor(f.factor, K, K);
            Eigen::Map<Eigen::Matrix<double, -1, -1>> X_blk(X, K, m);
            solve_in_place_by_the_ldlt_of_a_block(factor, f.transpositions, X_blk);
            return;
      }
      if (m > 1 && f.kind == static_cast<int>(factor_of_a_left_solve::llt)) {
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> factor(f.factor, K, K);
            Eigen::Map<Eigen::Matrix<double, -1, -1>> X_blk(X, K, m);
            factor.triangularView<Eigen::Lower>().solveInPlace(X_blk);
            factor.transpose().triangularView<Eigen::Upper>().solveInPlace(X_blk);
            return;
      }
      for (long j = 0; j < m; j++) solve_with_the_held_factor(f, X + j * K);

}

class node_of_trace_inv_quad_form_ldlt_run_by_chunks final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks a_;
      matrix_operand_run_by_chunks b_;
      held_factor_of_a_left_solve f_;
      const double* B_;
      double* X_;
      double* A_adjoint_;
      const long K_;
      const long M_;
      const long columns_;
      const long r_;

      node_of_trace_inv_quad_form_ldlt_run_by_chunks(const double value,
                                                     const matrix_operand_run_by_chunks& a,
                                                     const matrix_operand_run_by_chunks& b,
                                                     const held_factor_of_a_left_solve& f,
                                                     const double* B,
                                                     double* X,
                                                     double* A_adjoint,
                                                     const long K,
                                                     const long M,
                                                     const long columns,
                                                     const long r)
          : stan::math::vari(value),
            a_(a),
            b_(b),
            f_(f),
            B_(B),
            X_(X),
            A_adjoint_(A_adjoint),
            K_(K),
            M_(M),
            columns_(columns),
            r_(r) {}

      void chain() final {

            namespace tb = trace_forms_by_blocks;
            const double adj = this->adj_;
            if (a_.has_vars) {
                  tb::zeros_by_chunks(A_adjoint_, K_ * K_, r_);
            }
            tb::block_t A_adjoint(a_.has_vars ? A_adjoint_ : X_, a_.has_vars ? K_ : 0, a_.has_vars ? K_ : 0);
            for (long c0 = 0; c0 < M_; c0 += columns_) {
                  const long m = std::min(M_ - c0, columns_);
                  solve_the_columns_through_the_held_factor(f_, B_, X_, c0, m);
                  const tb::const_block_t X(X_, K_, m);
                  //// (stock: arena_A.adj() += -res.adj() * AsolveB * AsolveB.transpose())
                  if (a_.has_vars) {
                        A_adjoint.noalias() += -adj * X * X.transpose();
                  }
                  //// (stock: arena_B.adj() += 2 * res.adj() * AsolveB)
                  if (b_.has_vars) {
                        tb::add_into_the_adjoints(b_, c0 * K_, X_, 2 * adj, K_ * m, r_);
                  }
            }
            if (a_.has_vars) {
                  tb::add_into_the_adjoints(a_, 0, A_adjoint_, 1.0, K_ * K_, r_);
            }

      }

};

template <typename TF, typename TB>
inline bool trace_inv_quad_form_ldlt_runs_by_chunks(TF& A,
                                                    const TB& B) {

      return runs_by_chunks(static_cast<long>(A.matrix().size() + B.size()))
             && trace_forms_by_blocks::is_read_in_place(B);

}

template <typename Result, typename TF, typename TB>
inline Result trace_inv_quad_form_ldlt_by_chunks(TF& A,
                                                 const TB& B) {

      namespace ac = ::nico::auto_chunking;
      namespace tb = trace_forms_by_blocks;
      using TA = std::decay_t<decltype(A.matrix())>;
      stan::math::check_multiplicable("trace_inv_quad_form_ldlt", "A", A.matrix(), "B", B);
      const long K = static_cast<long>(A.matrix().rows());
      const long M = static_cast<long>(B.cols());
      if (K == 0) {
            return Result(0.0);
      }
      const long r = rows_of_a_chunk_by_the_calculator(K * K + K * M, bytes_of_a_row_of<TA>() + bytes_of_a_row_of<TB>());
      const long columns = tb::columns_of_a_block(r, K);
      const held_factor_of_a_left_solve f = held_ldlt_factor_of(A, r);
      matrix_operand_run_by_chunks a_o = matrix_operand_of(A.matrix());
      matrix_operand_run_by_chunks b_o = matrix_operand_of(B);
      for (long s = 0; s < K * K; s += r) {
            fill_the_elements_of(a_o, A.matrix(), s, std::min(K * K - s, r));
      }
      const double* const B_values = tb::values_held_once(b_o, B, K * M, r);
      double* const X_values = ac::numbers_of_the_evaluation(std::max(1L, K * columns));
      const tb::const_block_t B_v(B_values, K, M);
      //// (Stan's own B.cwiseProduct(mdivide_left_ldlt(A, B)).sum(), block by block of B's columns)
      double value = 0.0;
      for (long c0 = 0; c0 < M; c0 += columns) {
            const long m = std::min(M - c0, columns);
            solve_the_columns_through_the_held_factor(f, B_values, X_values, c0, m);
            const tb::const_block_t X(X_values, K, m);
            value += B_v.middleCols(c0, m).cwiseProduct(X).sum();
      }
      if constexpr (stan::is_constant_all<TA, TB>::value) {
            return value;
      } else {
            double* const A_adjoint = a_o.has_vars ? ac::numbers_of_the_evaluation(std::max(1L, K * K)) : nullptr;
            return stan::math::var(new node_of_trace_inv_quad_form_ldlt_run_by_chunks(
                value, a_o, b_o, f, B_values, X_values, A_adjoint, K, M, columns, r));
      }

}

//// ---- trace_inv_quad_form_ldlt(A, b) of a column b of K new vars of a chunk's nested tape, A held once as an LDLT
//// factor in a held_factor_of_a_left_solve (moved here from agent 097's ldlt_and_quad_form_of_a_block_held_once.hpp
//// by agent 103, 25 Nov, #2's dedupe; #3 read 097's maths as PASS). Stan's own body of stan/math/rev/fun/
//// trace_inv_quad_form_ldlt.hpp:39-50: AsolveB = A.ldlt().solve(b.val()) (089's solve_with_the_held_factor) into
//// the K numbers given (one column of the caller's block, never shared with another call); res = (b^T AsolveB).trace();
//// reverse A.adj += -res.adj AsolveB AsolveB^T (into the numbers given, or nowhere when A is data);
//// b.adj += 2 res.adj AsolveB.
class node_of_trace_inv_quad_form_ldlt_of_the_held_factor final : public stan::math::vari {

public:
      double* a_adjoints_;
      const stan::math::var* b_vars_;
      const double* a_solve_b_;
      const long K_;

      node_of_trace_inv_quad_form_ldlt_of_the_held_factor(const double value,
                                                          double* a_adjoints,
                                                          const stan::math::var* b_vars,
                                                          const double* a_solve_b,
                                                          const long K)
          : stan::math::vari(value),
            a_adjoints_(a_adjoints),
            b_vars_(b_vars),
            a_solve_b_(a_solve_b),
            K_(K) {}

      void chain() final {

            using const_column_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;
            const_column_t h(a_solve_b_, K_);
            if (a_adjoints_ != nullptr) {
                  Eigen::Map<Eigen::Matrix<double, -1, -1>>(a_adjoints_, K_, K_).noalias() += (-adj_ * h) * h.transpose();
            }
            for (long k = 0; k < K_; k++) b_vars_[k].vi_->adj_ += 2 * adj_ * h[k];

      }

};

inline stan::math::var trace_inv_quad_form_ldlt_of_the_held_factor(const held_factor_of_a_left_solve& f,
                                                                   double* a_adjoints,
                                                                   const stan::math::var* b_vars,
                                                                   double* a_solve_b) {

      const long K = f.K;
      for (long k = 0; k < K; k++) a_solve_b[k] = b_vars[k].val();
      solve_with_the_held_factor(f, a_solve_b);
      double value = 0.0;
      for (long k = 0; k < K; k++) value += b_vars[k].val() * a_solve_b[k];
      return stan::math::var(
          new node_of_trace_inv_quad_form_ldlt_of_the_held_factor(value, a_adjoints, b_vars, a_solve_b, K));

}

//// ---- The same when b is numbers where the caller already holds them (element k at b_values[k b_stride]) and, when b
//// has vars, the place its adjoints go (the same layout): never new vars of b. Stan's own body as above, in stock's
//// order: AsolveB = A.ldlt().solve(b.val()); res = b^T AsolveB; reverse A.adj += -res.adj AsolveB AsolveB^T and
//// b.adj = 2 res.adj AsolveB (b is read by this call alone, so its adjoint is that, written where the caller reads it).
class node_of_trace_inv_quad_form_ldlt_of_the_held_factor_of_numbers final : public stan::math::vari {

public:
      double* a_adjoints_;
      double* b_adjoints_;
      const long b_stride_;
      const double* a_solve_b_;
      const long K_;

      node_of_trace_inv_quad_form_ldlt_of_the_held_factor_of_numbers(const double value,
                                                                     double* a_adjoints,
                                                                     double* b_adjoints,
                                                                     const long b_stride,
                                                                     const double* a_solve_b,
                                                                     const long K)
          : stan::math::vari(value),
            a_adjoints_(a_adjoints),
            b_adjoints_(b_adjoints),
            b_stride_(b_stride),
            a_solve_b_(a_solve_b),
            K_(K) {}

      void chain() final {

            using const_column_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;
            const_column_t h(a_solve_b_, K_);
            if (a_adjoints_ != nullptr) {
                  Eigen::Map<Eigen::Matrix<double, -1, -1>>(a_adjoints_, K_, K_).noalias() += (-adj_ * h) * h.transpose();
            }
            if (b_adjoints_ != nullptr) {
                  for (long k = 0; k < K_; k++) b_adjoints_[k * b_stride_] = 2 * adj_ * h[k];
            }

      }

};

inline stan::math::var trace_inv_quad_form_ldlt_of_the_held_factor_of_numbers(const held_factor_of_a_left_solve& f,
                                                                              double* a_adjoints,
                                                                              const double* b_values,
                                                                              double* b_adjoints,
                                                                              const long b_stride,
                                                                              double* a_solve_b) {

      const long K = f.K;
      for (long k = 0; k < K; k++) a_solve_b[k] = b_values[k * b_stride];
      solve_with_the_held_factor(f, a_solve_b);
      double value = 0.0;
      for (long k = 0; k < K; k++) value += b_values[k * b_stride] * a_solve_b[k];
      return stan::math::var(new node_of_trace_inv_quad_form_ldlt_of_the_held_factor_of_numbers(value, a_adjoints,
                                                                                                b_adjoints, b_stride,
                                                                                                a_solve_b, K));

}

}  // namespace chunked_functions
}  // namespace nico
