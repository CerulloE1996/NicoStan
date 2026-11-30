#pragma once
//// trace_gen_quad_form(D, A, B) = trace(D B^T A B) of an M x M matrix D, a K x K matrix A and a K x M matrix B (vars, a
//// var_value or numbers, any mix), chunk by chunk over the M columns (agent 102, 25 Nov; his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562: one store for the evaluation, carved from the workspace made once).
//// Forward: Stan's own body of stan/math/prim/fun/trace_gen_quad_form.hpp, (B D^T).cwiseProduct(A B).sum(), and of the
//// var_value overload of stan/math/rev/fun/trace_gen_quad_form.hpp (arena_BDT = B D^T, or B D in the branches at
//// :217, :233, :255; arena_AB = A B; res = trace(BDT^T AB)), on each block of columns: BDT's block = B times the
//// block's rows of D transposed (or the block's columns of D), AB's block = A B_blk, each in a working block of the
//// store; value += sum of BDT_blk .* AB_blk. Stock keeps the whole of BDT and AB on the arena for its reverse; here
//// neither is kept (Enzo 22:1x, storage must not grow with N as stock's does): each block is made again in the reverse.
//// Reverse: stock's own partials (the var_value overload's callback, the same as trace_gen_quad_form_vari's
//// computeAdjoints): A.adj += adj BDT B^T (the sum over the blocks of BDT_blk B_blk^T, in place in A's adjoint block),
//// B.adj += adj (AB D + A^T BDT) (its block of columns: AB times the block's columns of D, taken as A (B times the
//// block's columns of D), plus A^T BDT_blk), D.adj += adj AB^T B (its block of columns: AB^T B_blk, taken as
//// B^T (A^T B_blk)). No partial of our own; the products are associated block by block, the same terms as stock's.
#include <NicoStan/auto_chunking_in_var/functions/trace_quad_form.hpp>
#include <NicoStan/auto_chunking_in_var/functions/trace_gen_quad_form_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (BDT's block of columns [c0, c0 + m): B D^T or B D, as the call's stock body forms it)
template <bool D_is_transposed>
inline void block_of_B_times_D(const trace_forms_by_blocks::const_block_t& B,
                               const trace_forms_by_blocks::const_block_t& D,
                               trace_forms_by_blocks::block_t& W,
                               const long c0,
                               const long m) {

      if constexpr (D_is_transposed) {
            W.noalias() = B * D.middleRows(c0, m).transpose();
      } else {
            W.noalias() = B * D.middleCols(c0, m);
      }

}

template <bool D_is_transposed>
class node_of_trace_gen_quad_form_run_by_chunks final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks d_;
      matrix_operand_run_by_chunks a_;
      matrix_operand_run_by_chunks b_;
      const double* D_;
      const double* A_;
      const double* B_;
      double* A_adjoint_;
      double* work_1_;
      double* work_2_;
      double* work_3_;
      const long K_;
      const long M_;
      const long columns_;
      const long r_;

      node_of_trace_gen_quad_form_run_by_chunks(const double value,
                                                const matrix_operand_run_by_chunks& d,
                                                const matrix_operand_run_by_chunks& a,
                                                const matrix_operand_run_by_chunks& b,
                                                const double* D,
                                                const double* A,
                                                const double* B,
                                                double* A_adjoint,
                                                double* work_1,
                                                double* work_2,
                                                double* work_3,
                                                const long K,
                                                const long M,
                                                const long columns,
                                                const long r)
          : stan::math::vari(value),
            d_(d),
            a_(a),
            b_(b),
            D_(D),
            A_(A),
            B_(B),
            A_adjoint_(A_adjoint),
            work_1_(work_1),
            work_2_(work_2),
            work_3_(work_3),
            K_(K),
            M_(M),
            columns_(columns),
            r_(r) {}

      void chain() final {

            namespace tb = trace_forms_by_blocks;
            const double C_adj = this->adj_;
            const tb::const_block_t D(D_, M_, M_);
            const tb::const_block_t A(A_, K_, K_);
            const tb::const_block_t B(B_, K_, M_);
            //// (stock: arena_A.adj() += C_adj * arena_BDT * arena_B.val_op().transpose())
            if (a_.has_vars) {
                  tb::block_t A_adjoint(A_adjoint_, K_, K_);
                  tb::zeros_by_chunks(A_adjoint_, K_ * K_, r_);
                  for (long c0 = 0; c0 < M_; c0 += columns_) {
                        const long m = std::min(M_ - c0, columns_);
                        tb::block_t BDT(work_1_, K_, m);
                        block_of_B_times_D<D_is_transposed>(B, D, BDT, c0, m);
                        A_adjoint.noalias() += C_adj * BDT * B.middleCols(c0, m).transpose();
                  }
                  tb::add_into_the_adjoints(a_, 0, A_adjoint_, 1.0, K_ * K_, r_);
            }
            //// (stock: arena_B.adj() += C_adj * (arena_AB * arena_D.val_op() + arena_A.val_op().transpose() * arena_BDT))
            if (b_.has_vars) {
                  for (long c0 = 0; c0 < M_; c0 += columns_) {
                        const long m = std::min(M_ - c0, columns_);
                        tb::block_t BDT(work_1_, K_, m);
                        tb::block_t BD(work_2_, K_, m);
                        tb::block_t W(work_3_, K_, m);
                        block_of_B_times_D<D_is_transposed>(B, D, BDT, c0, m);
                        BD.noalias() = B * D.middleCols(c0, m);
                        W.noalias() = A * BD;
                        W.noalias() += A.transpose() * BDT;
                        tb::add_into_the_adjoints(b_, c0 * K_, work_3_, C_adj, K_ * m, r_);
                  }
            }
            //// (stock: arena_D.adj() += C_adj * (arena_AB.transpose() * arena_B.val_op()))
            if (d_.has_vars) {
                  for (long c0 = 0; c0 < M_; c0 += columns_) {
                        const long m = std::min(M_ - c0, columns_);
                        tb::block_t AtB(work_1_, K_, m);
                        tb::block_t W(work_3_, M_, m);
                        AtB.noalias() = A.transpose() * B.middleCols(c0, m);
                        W.noalias() = B.transpose() * AtB;
                        tb::add_into_the_adjoints(d_, c0 * M_, work_3_, C_adj, M_ * m, r_);
                  }
            }

      }

};

template <typename TD, typename TA, typename TB>
inline bool trace_gen_quad_form_runs_by_chunks(const TD& D,
                                               const TA& A,
                                               const TB& B) {

      namespace tb = trace_forms_by_blocks;
      return runs_by_chunks(static_cast<long>(D.size() + A.size() + B.size())) && tb::is_read_in_place(D)
             && tb::is_read_in_place(A) && tb::is_read_in_place(B);

}

template <typename Result, bool D_is_transposed, typename TD, typename TA, typename TB>
inline Result trace_gen_quad_form_by_chunks(const TD& D,
                                            const TA& A,
                                            const TB& B) {

      namespace ac = ::nico::auto_chunking;
      namespace tb = trace_forms_by_blocks;
      stan::math::check_square("trace_gen_quad_form", "A", A);
      stan::math::check_square("trace_gen_quad_form", "D", D);
      stan::math::check_multiplicable("trace_gen_quad_form", "A", A, "B", B);
      stan::math::check_multiplicable("trace_gen_quad_form", "B", B, "D", D);
      const long K = static_cast<long>(A.rows());
      const long M = static_cast<long>(B.cols());
      const long r = rows_of_a_chunk_by_the_calculator(
          M * M + K * K + K * M, bytes_of_a_row_of<TD>() + bytes_of_a_row_of<TA>() + bytes_of_a_row_of<TB>());
      const long columns = tb::columns_of_a_block(r, std::max(K, M));
      const long working = std::max(1L, std::max(K, M) * columns);
      matrix_operand_run_by_chunks d_o = matrix_operand_of(D);
      matrix_operand_run_by_chunks a_o = matrix_operand_of(A);
      matrix_operand_run_by_chunks b_o = matrix_operand_of(B);
      const double* const D_values = tb::values_held_once(d_o, D, M * M, r);
      const double* const A_values = tb::values_held_once(a_o, A, K * K, r);
      const double* const B_values = tb::values_held_once(b_o, B, K * M, r);
      double* const work_1 = ac::numbers_of_the_evaluation(working);
      double* const work_2 = ac::numbers_of_the_evaluation(working);
      const tb::const_block_t D_v(D_values, M, M);
      const tb::const_block_t A_v(A_values, K, K);
      const tb::const_block_t B_v(B_values, K, M);
      //// (Stan's own (B D^T).cwiseProduct(A B).sum(), block by block of the M columns)
      double value = 0.0;
      for (long c0 = 0; c0 < M; c0 += columns) {
            const long m = std::min(M - c0, columns);
            tb::block_t BDT(work_1, K, m);
            tb::block_t AB(work_2, K, m);
            block_of_B_times_D<D_is_transposed>(B_v, D_v, BDT, c0, m);
            AB.noalias() = A_v * B_v.middleCols(c0, m);
            value += BDT.cwiseProduct(AB).sum();
      }
      if constexpr (stan::is_constant_all<TD, TA, TB>::value) {
            return value;
      } else {
            double* const A_adjoint = a_o.has_vars ? ac::numbers_of_the_evaluation(std::max(1L, K * K)) : nullptr;
            double* const work_3 = ac::numbers_of_the_evaluation(working);
            return stan::math::var(new node_of_trace_gen_quad_form_run_by_chunks<D_is_transposed>(
                value, d_o, a_o, b_o, D_values, A_values, B_values, A_adjoint, work_1, work_2, work_3, K, M, columns,
                r));
      }

}

}  // namespace chunked_functions
}  // namespace nico
