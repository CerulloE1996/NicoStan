#pragma once
//// mdivide_right_ldlt(b, A) of b (R x K or 1 x K) and the LDLT_factor A of a K x K matrix, numbers or vars, chunk by
//// chunk (agent 101, 25 Nov). Stock's body (prim/fun/mdivide_right_ldlt.hpp): check_multiplicable, check_ldlt_factor
//// (both run by the wiring before this route, stock's own lines), then mdivide_left_ldlt(A, b^T)^T, whose reverse is
//// stock's own (rev/fun/mdivide_left_ldlt.hpp:45-50: adjB = ldlt.solve(adjX), A.adj() -= adjB res^T, B.adj() += adjB).
//// The factor stock was given is copied into the store once, as 089's mdivide_left_ldlt_by_chunks copies it (so the
//// reverse reads it after the factor's own scope, as stock's make_chainable_ptr(A.ldlt()) keeps a copy), and every row
//// of b is solved through it: functions/rows_solved_through_a_matrix_held_once.hpp.
#include <NicoStan/auto_chunking_in_var/functions/rows_solved_through_a_matrix_held_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/mdivide_right_ldlt_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename Plain, typename TB, typename TF>
inline result_of_rows_solved_t<Plain> mdivide_right_ldlt_by_chunks(const TB& b,
                                                                   TF& A) {

      const auto& ldlt = A.ldlt();
      const auto& AM = A.matrix();
      rows_solved_through_a_matrix_held_once h;
      h.kind = static_cast<int>(matrix_held_for_rows::symmetric_factor);
      h.R = static_cast<long>(b.rows());
      h.K = static_cast<long>(AM.rows());
      const long K = h.K;
      //// (cut CC3: rows of the R x K b, so the calculator's elements of one chunk over K elements a row, as CC1; a
      ////  chunk list given for R keeps its own boundaries)
      h.rows_of_a_chunk = ::nico::auto_chunking::first_rows_given_for(h.R) != nullptr
                              //// (cut MR1, MI1's form: a row of b is K entries, so its bytes are K of them)
                              ? rows_of_a_chunk_by_the_calculator(h.R, K * (bytes_of_a_row_of<TB>() + 16))
                              : std::max(1L, rows_of_a_chunk_by_the_calculator(h.R * K, bytes_of_a_row_of<TB>() + 16)
                                                 / std::max(1L, K));
      h.f.kind = static_cast<int>(factor_of_a_left_solve::ldlt);
      h.f.K = K;
      //// (cut MR1: a row of the K x K factor is K entries)
      h.f.rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(K, K * (bytes_of_a_row_of<TB>() + 16));
      const long r = h.f.rows_of_a_chunk;
      h.f.factor = ::nico::auto_chunking::numbers_of_the_evaluation(K * K);
      void* place_of_the_view = nullptr;
      h.f.transpositions = ::nico::auto_chunking::integers_in_storage_made_once(
          static_cast<std::size_t>(K > 0 ? K : 1), place_of_the_view);
      //// (the LDL^T numbers and the transpositions stock was given, chunk by chunk)
      const auto& LDL = ldlt.matrixLDLT();
      //// (cut DIV6: k % K and k / K stepped with k instead of two integer divisions an element)
      long row_of_k = 0;
      long column_of_k = 0;
      for (long s = 0; s < K * K; s += r) {
            const long n = std::min(K * K - s, r);
            for (long k = s; k < s + n; k++) {
                  h.f.factor[k] = LDL.coeff(row_of_k, column_of_k);
                  if (++row_of_k == K) {
                        row_of_k = 0;
                        column_of_k++;
                  }
            }
      }
      const auto& P = ldlt.transpositionsP();
      for (long s = 0; s < K; s += r) {
            const long e = std::min(K, s + r);
            for (long i = s; i < e; i++) h.f.transpositions[i] = static_cast<int>(P.coeff(i));
      }
      //// (A's vars are A.matrix(), as stock's arena_A)
      matrix_operand_run_by_chunks a_o = matrix_operand_of(AM);
      for (long s = 0; s < K * K; s += r) {
            fill_the_elements_of(a_o, AM, s, std::min(K * K - s, r));
      }
      const matrix_operand_run_by_chunks b_o = operand_of_b_read_by_chunks(b, h.R, K, h.rows_of_a_chunk);
      if constexpr (std::is_same<typename Plain::Scalar, double>::value) {
            return rows_of_numbers_solved<Plain>(h, b_o, false);
      } else {
            return rows_of_vars_solved<Plain>(h, a_o, b_o, false);
      }

}

}  // namespace chunked_functions
}  // namespace nico
