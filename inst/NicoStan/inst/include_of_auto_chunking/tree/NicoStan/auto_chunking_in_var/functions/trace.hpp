#pragma once
//// trace of a plain matrix of vars, chunk by chunk (the one design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/rev/fun/trace.hpp (the value arena_m.val().trace(), the sum of the
//// diagonal; its reverse arena_m.adj().diagonal().array() += vi.adj(), so the partial of every diagonal element is 1).
//// The diagonal (min(rows, cols) elements, element i at i x (rows + 1)) is the one operand: its nodes and partials sit
//// in the store of the evaluation made once (numbers_of_the_evaluation), filled chunk by chunk at the calculator's
//// chunk length (chunk_size_of); one node, whose reverse adds the adjoint times the partials chunk by chunk. (No
//// chunked trace existed before: the installed tree of 24 Nov has only the old route of a fixed width of 32.)
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_m>
stan::math::var trace_by_chunks(const T_m& m) {

      namespace ac = ::nico::auto_chunking;
      const long K = static_cast<long>(std::min(m.rows(), m.cols()));
      //// (cut MW2-11: size the diagonal chunk loop via the calculator so bytes_of_one_chunk governs it uniformly)
      // const long rows_of_a_chunk = ac::chunk_size_of(K);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(K, 16L);
      const long stride = static_cast<long>(m.rows()) + 1;
      //// (the one operand: the diagonal, a column of K nodes in the store of the evaluation, and its K partials)
      operand_run_by_chunks d_o;
      d_o.is_a_column = true;
      d_o.has_vars = true;
      d_o.partials = ac::numbers_of_the_evaluation(K);
      static_assert(sizeof(stan::math::vari*) == sizeof(double), "a node's pointer fits in one number");
      d_o.nodes = reinterpret_cast<stan::math::vari**>(ac::numbers_of_the_evaluation(K));
      const stan::math::var* const first = m.data();
      double value = 0.0;
      for (long s = 0; s < K; s += rows_of_a_chunk) {
            const long c = std::min(K - s, rows_of_a_chunk);
            for (long i = s; i < s + c; i++) {
                  d_o.nodes[i] = first[i * stride].vi_;
            }
            //// (Stan's own body on the chunk: the sum of its diagonal values; the partial of each 1)
            const auto x = values_of_the_chunk(d_o, m, s, c);
            value += x.sum();
            take_the_partials_of_the_chunk(d_o, s, c, 1.0);
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(value, &d_o, K, rows_of_a_chunk));

}

//// trace of a var_value matrix, chunk by chunk (open rows batch 1, 25 Nov): Stan's own maths of
//// stan/math/rev/fun/trace.hpp (arena_m.val_op().trace(); its reverse arena_m.adj().diagonal().array() += vi.adj()),
//// the diagonal read in place where the var_value keeps it (its values and adjoints, element i at i x (rows + 1), the
//// helper's read of a block at a stride); the partial of each diagonal element 1, in the store of the evaluation.
template <typename T_m>
stan::math::var trace_of_a_var_value_by_chunks(const T_m& m) {

      namespace ac = ::nico::auto_chunking;
      const long K = static_cast<long>(std::min(m.rows(), m.cols()));
      //// (cut MW2-11: size the diagonal chunk loop via the calculator so bytes_of_one_chunk governs it uniformly)
      // const long rows_of_a_chunk = ac::chunk_size_of(K);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(K, 8L);
      operand_run_by_chunks d_o;
      //// (cut BC1: its adjoints written in place; one made before the open loop chunk is outer and not in the chunk's
      ////  reads, so flagged)
      if (::nico::made_once_per_chain::this_thread_has_a_chain()
          && (ac::c09_chunk_active_of_this_chain() & 1) != 0 && stan::math::ChainableStack::instance_ != nullptr
          && !stan::math::ChainableStack::instance_->memalloc_.c09_in_window(ac::off_tls_aux().c09_mem_cp, static_cast<const void*>(m.vi_->adj_.data()))) {
            ac::off_tls_aux().c09_block_column_in_the_open_chunk = true;
      }
      d_o.is_a_column = true;
      d_o.has_vars = true;
      d_o.reads_the_block = true;
      d_o.block_values = m.vi_->val_.data();
      d_o.block_gradient = m.vi_->adj_.data();
      d_o.stride = static_cast<long>(m.rows()) + 1;
      d_o.partials = ac::numbers_of_the_evaluation(K);
      double value = 0.0;
      for (long s = 0; s < K; s += rows_of_a_chunk) {
            const long c = std::min(K - s, rows_of_a_chunk);
            const auto x = values_of_the_chunk(d_o, m.val(), s, c);
            value += x.sum();
            take_the_partials_of_the_chunk(d_o, s, c, 1.0);
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(value, &d_o, K, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
