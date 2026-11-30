#pragma once
//// max of a column of vars (Eigen column vector or std::vector of vars), chunk by chunk, A1 (agent 096, 25 Nov, the
//// fix of #3's hand-partials QC and #2's 21:44 ruling): stock stan/math/prim/fun/max.hpp:41-49 has no partials of its
//// own (real stock has no rev/fun/max.hpp; #3 checked, 21:49). Its body is Eigen's x.maxCoeff() on the vars: Eigen's
//// redux of scalar_max_op, res = coeff(0), then res = std::max(res, coeff(i)) = (res < x_i) ? x_i : res, in row
//// order; it returns that row's OWN var, so the gradient reaches that var by Stan's autodiff with nothing added. Here
//// that same fold runs chunk by chunk over each chunk's values (the operand's piece of the one workspace of the
//// chunks, taken once) and the row's own var is returned: no node, no partial. (The fold is written as Eigen's redux
//// writes it, not x.maxCoeff() on each chunk, because a chunk whose first value is NaN would hide the rest of that
//// chunk, where stock's one fold does not.) Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stdexcept>

namespace nico {
namespace chunked_functions {

//// (row i of a column operand as its OWN var, the var stock's Eigen body reads: the column's own node, the
////  parameters' own var, or the nuisance block's one var of that value (the engine's nuisance_value,
////  operations_piece_02.hpp:196); used by max, min and prod, which return or multiply the rows' own vars)
inline stan::math::var own_var_of_a_row(const operand_run_by_chunks& o,
                                        const long i) {

      if (o.reads_the_block) {
            const auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            const double* const place = o.block_values + i * o.stride;
            if (o.block_values == nullptr) {
                  throw std::domain_error("own_var_of_a_row: a read of a held column with no values");
            }
            if (block == nullptr || block->values == nullptr || place < block->values
                || place >= block->values + block->size) {
                  //// (a column held over two stores of the evaluation, not the nuisance block (a bounded parameter's
                  ////  constrained values, elementwise_constrain_by_chunks): the row's value, and its adjoint added into
                  ////  the row's place of the held adjoints, which the column's own node passes back, as stock's row var
                  ////  passes its adjoint back; one node of one value, operations_piece_04.hpp soa_element_vari)
                  if (o.block_gradient == nullptr) {
                        throw std::domain_error("own_var_of_a_row: a held column outside the nuisance block with no adjoints");
                  }
                  return stan::math::var(new ::nico::auto_chunking::soa_element_vari(*place, o.block_gradient + i * o.stride));
            }
            return ::nico::auto_chunking::nuisance_value(static_cast<std::size_t>(place - block->values));
      }
      //// (a held operand replayed at its elements (operand_of's replay branch): the row's value in its replay store, its
      ////  adjoint into the row's place of the replay adjoints, which node_that_replays_a_held_operand passes back)
      if (o.replayed_operation >= 0) {
            return stan::math::var(new ::nico::auto_chunking::soa_element_vari(o.replay_values[i], o.replay_adjoints + i));
      }
      if (o.vars != nullptr) return o.vars[i * o.stride];
      if (o.of_operand != nullptr) return var_of_an_element_of_an_elementwise(o, i);
      return stan::math::var(o.nodes[i]);

}

template <typename T_m>
stan::math::var max_by_chunks(const T_m& m) {

      const long R = static_cast<long>(m.size());
      //// (stock max.hpp:45-46: a floating-point container of size 0 gives -infinity)
      if (R == 0) return stan::math::var(stan::math::NEGATIVE_INFTY);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_m>());
      //// (operand 0: m, a column of vars; its store the evaluation's, taken once; kind 1: max reads each row's value and
      ////  returns that row's own node, never a partial, so no partials store of R)
      operand_run_by_chunks m_o = operand_of(m, R, 1);
      double res = 0.0;
      long row_of_res = 0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(m_o, m, s, c);
            const auto x = values_of_the_chunk(m_o, m, s, c);
            //// (Eigen's redux of stock's maxCoeff: res = coeff(0), then res = std::max(res, coeff(i)), in row order)
            for (long i = 0; i < c; i++) {
                  if (s == 0 && i == 0) {
                        res = x(0);
                        row_of_res = 0;
                  } else if (res < x(i)) {
                        res = x(i);
                        row_of_res = s + i;
                  }
            }
      }
      //// (stock returns that row's own var)
      return own_var_of_a_row(m_o, row_of_res);

}

}  // namespace chunked_functions
}  // namespace nico

//// ---- The route before agent 096's A1 fix (25 Nov), one node with a hand partial 1 at the row of the max: commented
//// ---- out with #if 0, never compiled, not deleted (his rule: never delete).
#if 0
//// max of a column of vars (Eigen column vector or std::vector of vars), chunk by chunk (the one design, his BayesMVP
//// pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/fun/max.hpp:75-81 (an empty
//// floating-point container gives -infinity; otherwise x.maxCoeff()), here run on each chunk's values with Eigen's own
//// maxCoeff(&i), the chunks combined in row order keeping the first largest row (as Eigen's maxCoeff keeps the first).
//// Stock returns that row's var itself, so its partial is 1 and every other row's is 0: one node with one column
//// operand, its partials in the store of the evaluation made once. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/constants.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_m>
stan::math::var max_by_chunks(const T_m& m) {

      const long R = static_cast<long>(m.size());
      //// (stock max.hpp:77-78: a floating-point container of size 0 gives -infinity)
      if (R == 0) return stan::math::var(stan::math::NEGATIVE_INFTY);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_m>());
      //// (operand 0: m, a column of vars)
      operand_run_by_chunks o[1] = {operand_of(m, R)};
      operand_run_by_chunks& m_o = o[0];
      double value = 0.0;
      long row_of_the_max = -1;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(m_o, m, s, c);
            //// (Stan's own body on the chunk: x.maxCoeff(), here with the row it was found at)
            const auto x = values_of_the_chunk(m_o, m, s, c);
            Eigen::Index i = 0;
            const double max_of_the_chunk = x.maxCoeff(&i);
            if (row_of_the_max < 0 || max_of_the_chunk > value) {
                  value = max_of_the_chunk;
                  row_of_the_max = s + static_cast<long>(i);
            }
            take_the_partials_of_the_chunk(m_o, s, c, 0.0);
      }
      //// (the row stock returns gets partial 1, as its own var does in stock)
      m_o.partials[row_of_the_max] = 1.0;
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(value, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
#endif  //// (end of the route before agent 096's A1 fix)
