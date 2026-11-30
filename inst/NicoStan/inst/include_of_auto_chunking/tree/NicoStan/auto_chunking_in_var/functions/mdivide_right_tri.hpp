#pragma once
//// mdivide_right_tri<TriView>(b, A) of b (R x K or 1 x K) and a K x K triangular A (Lower or Upper), numbers or vars,
//// chunk by chunk (agent 101, 25 Nov). Stock's body (prim/fun/mdivide_right_tri.hpp): check_square, check_multiplicable
//// and the TriView check (run by the wiring before this route, stock's own lines), then
//// A.triangularView<TriView>().transpose().solve(b^T)^T, the left triangular solve mdivide_left_tri<opposite>(A^T, b^T)^T
//// (cut MT1: stock 2.6.2 has no rev mdivide_right_tri, so stock runs Eigen's triangular solve on vars; its b adjoints,
//// adjB = M^{-T} adjX, and A's off-diagonal -adjB x^T are stock's terms summed by blocks; A's diagonal is not, and a
//// triangle of vars stops by name below). A's values are held once in the store, read by every row of b through 089's block solves (the same
//// left_solve_by_blocks agent 022's mdivide_left_tri block route reads): functions/rows_solved_through_a_matrix_held_once.hpp.
#include <NicoStan/auto_chunking_in_var/functions/rows_solved_through_a_matrix_held_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/mdivide_right_tri_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (cut MT2: stock's own tape on numbers for a triangle of vars, #3's LT2, defined in functions/mdivide_right_tri_low.hpp,
////  which includes this file; both reach every unit through included_by_the_one_worker_agent_101.hpp)
template <Eigen::UpLoType TriView, typename Plain, typename TB, typename TA>
inline result_of_rows_solved_t<Plain> mdivide_right_tri_of_a_triangle_of_vars(const TB& b,
                                                                            const TA& A);

template <Eigen::UpLoType TriView, typename Plain, typename TB, typename TA>
inline result_of_rows_solved_t<Plain> mdivide_right_tri_by_chunks(const TB& b,
                                                                  const TA& A) {

      //// (cut MT1, cdb946f3 for #3: stock 2.6.2 has no rev mdivide_right_tri; prim :39-44 runs Eigen's triangular solve
      ////  on vars, whose TriangularSolverMatrix makes a = 1 / A_ii a node and multiplies by it, so A_ii's partial is
      ////  that reciprocal's, A_ii.adj -= r.adj / (A_ii A_ii). The route's closed form -(adjB_i x_i) is another
      ////  expression, so a triangle of vars takes LT2's literal route (cut MT2); MT1's stop it replaces, kept. b of
      ////  vars with A of numbers keeps the route: b's adjoints and A's off-diagonal ones are stock's terms summed by
      ////  blocks)
      if constexpr (!stan::is_constant_all<TA>::value) {
            // stop_when_it_cannot_run_by_chunks_yet("auto-chunking: mdivide_right_tri with a triangle of vars: the "
            //                                       "diagonal's partial of stock's reciprocal is not yet written, cannot "
            //                                       "run by chunks yet (cut MT1)",
            //                                       static_cast<long>(A.size()));
            return mdivide_right_tri_of_a_triangle_of_vars<TriView, Plain>(b, A);
      }
      rows_solved_through_a_matrix_held_once h;
      h.kind = static_cast<int>(TriView == Eigen::Lower ? matrix_held_for_rows::lower_triangle
                                                        : matrix_held_for_rows::upper_triangle);
      h.R = static_cast<long>(b.rows());
      h.K = static_cast<long>(A.rows());
      const long K = h.K;
      //// (cut CC3: rows of the R x K b, so the calculator's elements of one chunk over K elements a row, as CC1; a
      ////  chunk list given for R keeps its own boundaries)
      h.rows_of_a_chunk = ::nico::auto_chunking::first_rows_given_for(h.R) != nullptr
                              //// (cut MR1, MI1's form: a row of b is K entries, so its bytes are K of them)
                              ? rows_of_a_chunk_by_the_calculator(h.R, K * (bytes_of_a_row_of<TB>() + 16))
                              : std::max(1L, rows_of_a_chunk_by_the_calculator(h.R * K, bytes_of_a_row_of<TB>() + 16)
                                                 / std::max(1L, K));
      h.f.K = K;
      //// (cut MR1: a row of the K x K factor is K entries)
      h.f.rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(K, K * (bytes_of_a_row_of<TB>() + 16));
      h.f.factor = ::nico::auto_chunking::numbers_of_the_evaluation(K * K);
      matrix_operand_run_by_chunks a_o = matrix_operand_of(A);
      values_of_A_into_the_block(a_o, A, h.f.factor, K, h.f.rows_of_a_chunk, "mdivide_right_tri", "A", false);
      const matrix_operand_run_by_chunks b_o = operand_of_b_read_by_chunks(b, h.R, K, h.rows_of_a_chunk);
      if constexpr (std::is_same<typename Plain::Scalar, double>::value) {
            return rows_of_numbers_solved<Plain>(h, b_o, false);
      } else {
            return rows_of_vars_solved<Plain>(h, a_o, b_o, false);
      }

}

}  // namespace chunked_functions
}  // namespace nico
