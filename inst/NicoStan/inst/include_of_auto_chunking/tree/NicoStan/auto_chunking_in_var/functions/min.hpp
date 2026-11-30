#pragma once
//// min of a column of vars (Eigen column vector or std::vector of vars), chunk by chunk, A1 (agent 096, 25 Nov, the
//// fix of #3's hand-partials QC and #2's 21:44 ruling): stock stan/math/prim/fun/min.hpp:40-48 has no partials of its
//// own (real stock has no rev/fun/min.hpp; #3 checked, 21:49). Its body is Eigen's x.minCoeff() on the vars: Eigen's
//// redux of scalar_min_op, res = coeff(0), then res = std::min(res, coeff(i)) = (x_i < res) ? x_i : res, in row
//// order; it returns that row's OWN var, so the gradient reaches that var by Stan's autodiff with nothing added. Here
//// that same fold runs chunk by chunk over each chunk's values (the operand's piece of the one workspace of the
//// chunks, taken once) and the row's own var is returned (own_var_of_a_row, functions/max.hpp): no node, no partial.
//// Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/max.hpp>
#include <stan/math/prim/fun/constants.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_m>
stan::math::var min_by_chunks(const T_m& m) {

      const long R = static_cast<long>(m.size());
      //// (stock min.hpp:44-45: a floating-point container of size 0 gives infinity)
      if (R == 0) return stan::math::var(stan::math::INFTY);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_m>());
      //// (operand 0: m, a column of vars; its store the evaluation's, taken once; cut MN3, kind 1, as max: min reads each
      ////  row's value and returns that row's own node, never a partial, so no partials store of R)
      operand_run_by_chunks m_o = operand_of(m, R, 1);
      double res = 0.0;
      long row_of_res = 0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(m_o, m, s, c);
            const auto x = values_of_the_chunk(m_o, m, s, c);
            //// (Eigen's redux of stock's minCoeff: res = coeff(0), then res = std::min(res, coeff(i)), in row order)
            for (long i = 0; i < c; i++) {
                  if (s == 0 && i == 0) {
                        res = x(0);
                        row_of_res = 0;
                  } else if (x(i) < res) {
                        res = x(i);
                        row_of_res = s + i;
                  }
            }
      }
      //// (stock returns that row's own node. Cut MN4: a column held on the arena with its own adjoints, outside this
      ////  chain's nuisance block, is read by own_var_of_a_row itself (functions/max.hpp, its soa_element_vari arm, which
      ////  also carries the evaluation's epoch), as max does; the second copy of that read below is kept under #if 0)
#if 0
      if (m_o.reads_the_block) {
            const auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            const double* const place = m_o.block_values + row_of_res * m_o.stride;
            if ((block == nullptr || block->values == nullptr || place < block->values
                 || place >= block->values + block->size) && m_o.block_gradient != nullptr) {
                  double* const adjoint = m_o.block_gradient + row_of_res * m_o.stride;
                  ::nico::auto_chunking::zero_the_nuisance_gradient_first_written(adjoint, 1);
                  return stan::math::var(new ::nico::auto_chunking::nuisance_row_vari(*place, adjoint));
            }
      }
#endif  //// (end of the second copy, cut MN4)
      return own_var_of_a_row(m_o, row_of_res);

}

}  // namespace chunked_functions
}  // namespace nico

//// ---- The route before agent 096's A1 fix (25 Nov), one node with a hand partial 1 at the row of the min: commented
//// ---- out with #if 0, never compiled, not deleted (his rule: never delete).
#if 0
//// min of a column of vars, chunk by chunk (his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own
//// maths of stan/math/prim/fun/min.hpp:28-29 (Eigen's x.minCoeff(): the first row taken, then each later row taken
//// when its value is strictly less, in row order; the result is that row's var itself, so its partial is 1 and every
//// other row's 0), here one node. The forward runs chunk by chunk (chunk_size_of, the one calculator), finding the
//// row of the least value over the chunks in stock's order; a second pass over the chunks writes the partials (1 at
//// that row, 0 elsewhere) in the store of the evaluation made once. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_m>
stan::math::var min_by_chunks(const T_m& m) {

      const long R = static_cast<long>(m.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_m>());
      //// (the one operand: m, a column of vars)
      operand_run_by_chunks o[1] = {operand_of(m, R)};
      double value = 0.0;
      long row_of_the_min = 0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(o[0], m, s, c);
            const auto x = values_of_the_chunk(o[0], m, s, c);
            for (long i = 0; i < c; i++) {
                  if ((s == 0 && i == 0) || x(i) < value) {
                        value = x(i);
                        row_of_the_min = s + i;
                  }
            }
      }
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            take_the_partials_of_the_chunk(o[0], s, c, 0.0);
            if (row_of_the_min >= s && row_of_the_min < s + c) {
                  o[0].partials[row_of_the_min] = 1.0;
            }
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(value, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
#endif  //// (end of the route before agent 096's A1 fix)
