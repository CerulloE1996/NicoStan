#pragma once
//// csr_extract_w of a row-major sparse matrix of vars chunk by chunk (his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/fun/csr_extract_w.hpp, w[nze] =
//// *(A.valuePtr() + nze) for every non-zero in storage order. Here the result's values are the non-zeros' values and
//// its adjoints are its own, both in the store of the evaluation made once; the non-zeros' nodes sit in the store
//// too (operand_of a map onto A's values). One node, made before the result is handed back, whose reverse adds the
//// result's adjoint k to non-zero k's adjoint, chunk by chunk: the same gradient as stock's result, which is A's own
//// vars. Nothing about a model.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/csr_extract_w_declared.hpp>
//// (the dense matrix's route below is the engine's one rearrangement, as functions/to_vector.hpp:6 takes it)
#include <NicoStan/auto_chunking_in_var/functions/rearrangement_run_by_chunks.hpp>
#include <algorithm>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// The index map of csr_extract_w of a DENSE matrix of vars (the rearrangement's own form, one per name,
//// rearrangement_run_by_chunks.hpp:6-7). Real stock (bridgestan-2.6.2 stan_math prim/fun/csr_extract_w.hpp:46-48):
////   Eigen::SparseMatrix<scalar_type_t<T>, Eigen::RowMajor> B = to_ref(A).sparseView();
////   return csr_extract_w(B);
//// and csr_extract_w(B), same file 27: w[nze] = *(A.valuePtr() + nze); so element k of stock's result is A's own
//// element (its node) at the k-th kept element in ROW-MAJOR order (B is RowMajor). Eigen keeps an element unless
//// isMuchSmallerThan(value, reference, epsilon) (eigen_3.4.0 SparseCore/SparseView.h:118), reference = Scalar(0)
//// (Core/MatrixBase.h:252), and isMuchSmallerThan is numext::abs(x) <= numext::abs(y) * prec (Core/MathFunctions.h:1885),
//// that is |value| <= 0: an element is kept exactly when the test std::abs(value) <= 0.0 is false (so a NaN is kept,
//// as there). The rearrangement calls the map once for each k = 0, 1, ... in order (rearrangement_run_by_chunks.hpp:
//// 261-263), so the map walks A in row-major order from where it stopped: element (r, c) of A is element r + c * rows
//// of its column-major operand.
struct index_of_the_kept_elements_of_a_dense_matrix {

      operand_of_a_rearrangement o;
      long rows;
      long cols;
      mutable long r;
      mutable long c;
      __attribute__((always_inline)) inline const operand_of_a_rearrangement& operator()(const long k,
                                                                                          long& j) const {

            (void)k;
            for (;;) {
                  const long element = r + c * rows;
                  c++;
                  if (c == cols) {
                        c = 0;
                        r++;
                  }
                  if (!(std::abs(o.value(element)) <= 0.0)) {
                        j = element;
                        return o;
                  }
            }

      }

};

//// The route of csr_extract_w of a DENSE matrix of vars, real stock's prim/fun/csr_extract_w.hpp:46-48: no node of this
//// file's own, no partial written here; the engine's one rearrangement takes A's elements in place (its reverse adds
//// the result's adjoint into the element's adjoint, as stock's result IS that element's node)
template <typename Result, typename DenseOfVars>
Result csr_extract_w_of_a_dense_matrix_by_chunks(const DenseOfVars& A) {

      const long rows = static_cast<long>(A.rows());
      const long cols = static_cast<long>(A.cols());
      const long elements = rows * cols;
      //// (the calculator's chunk size, the bytes of one element of a matrix of vars, bytes_of_a_row_of)
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements, bytes_of_a_row_of<DenseOfVars>());
      //// (A read as any container function reads it, append_col.hpp:66-74: its nodes, or a matrix the engine holds in
      ////  columns or rows read where it is, in the store of the evaluation, filled chunk by chunk)
      matrix_operand_run_by_chunks a_o = matrix_operand_of(A);
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            fill_the_elements_of(a_o, A, s, std::min(elements, s + elements_of_a_chunk) - s);
      }
      operand_of_a_rearrangement o;
      o.has_vars = true;
      if (a_o.nodes != nullptr) {
            static_assert(sizeof(stan::math::var_value<double>) == sizeof(stan::math::vari*), "one node's pointer");
            o.vars = reinterpret_cast<const stan::math::var_value<double>*>(a_o.nodes);
      } else {
            o.values = a_o.values;
            o.adjoints = a_o.adjoints;
            //// (adjoints read where the nuisance block keeps its gradient are zeroed and recorded first, as the
            ////  rearrangement's own reader does for every operand (operand_of_a_rearrangement_of, its last block); a span
            ////  outside the block is left as it is)
            if (o.adjoints != nullptr && elements > 0) {
                  ::nico::auto_chunking::zero_the_nuisance_gradient_first_written(o.adjoints, elements);
            }
      }
      //// (the length of stock's result, B.nonZeros(): the kept elements, counted chunk by chunk)
      long kept = 0;
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            const long e = std::min(elements, s + elements_of_a_chunk);
            for (long k = s; k < e; k++) {
                  if (!(std::abs(o.value(k)) <= 0.0)) kept++;
            }
      }
      //// (cut CW2, d766ab3d design PASS: carve the three stores of the evaluation — values, adjoints, places —
      ////  unconditionally at fixed elements = rows * cols on EVERY evaluation, sizing and sampling alike, even when
      ////  kept == 0. Previously, calling give_back + rearrangement_by_chunks(kept, ...) made three separate
      ////  numbers_of_the_evaluation(kept) big_requests whose size varied with the number of non-zeros kept (e.g.
      ////  23904 at init vs 29880 during sampling), tripping seal(). Fixed-size elements carves keep the exact same
      ////  3 big_requests slots and sizes on every evaluation, and only [0, kept) is filled and exposed to the result.)
      namespace ac = ::nico::auto_chunking;
      static_assert(sizeof(double*) == sizeof(double), "a place fits in one number");
      double* const values = ac::numbers_of_the_evaluation(elements);
      double* const adjoints = ac::numbers_of_the_evaluation(elements);
      double** const places = reinterpret_cast<double**>(ac::numbers_of_the_evaluation(elements));
      if (kept == 0) return Result();
      const index_of_the_kept_elements_of_a_dense_matrix index_of{o, rows, cols, 0, 0};
      const long chunk_n = rows_of_a_chunk_by_the_calculator(kept, 24);
      for (long s = 0; s < kept; s += chunk_n) {
            const long e = std::min(kept, s + chunk_n);
            for (long k = s; k < e; k++) {
                  long j = 0;
                  const operand_of_a_rearrangement& op = index_of(k, j);
                  values[k] = op.value(j);
                  adjoints[k] = 0.0;
                  places[k] = op.place_of_the_adjoint(j);
            }
      }
      (void)(new node_of_a_rearrangement_run_by_chunks(places, adjoints, kept, chunk_n));
      return result_held_over_the_two_stores<Result>(values, adjoints, kept, 1);

}

//// A1 (#2's ruling 21:44, #3's QC 21:5x; agent 099, 25 Nov; the text above is of before it): stock's csr_extract_w
//// has no partials of its own (prim/fun only); its body makes w = Zero(nnz), then w[nze] = *(A.valuePtr() + nze) for
//// every non-zero, so every element of stock's result is A's own var (the Zero is overwritten in full, its one
//// Scalar(0) reaches no element and is not made here). So each chunk now places A's own vars, in storage order,
//// into the store of the evaluation made once (numbers_of_the_evaluation, one var one node's pointer), and the result
//// reads them where they are (nico_view, as functions/ordered_free.hpp:153-155). No node of this file's own: no
//// partial is written here. The hand adjoints are kept below, never compiled.
template <typename Result, typename SparseOfVars>
void csr_extract_w_by_chunks(Result& result,
                             const SparseOfVars& A) {

      namespace ac = ::nico::auto_chunking;
      const long R = static_cast<long>(A.nonZeros());
      //// (the calculator's chunk size: one element reads A's var and writes the result's, 8 + 8 bytes)
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, 16);
      static_assert(sizeof(stan::math::var) == sizeof(double), "a var is one node's pointer, one number");
      stan::math::var* const w = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(R));
      const stan::math::var* const non_zeros = A.valuePtr();
      //// (stock: w[nze] = *(A.valuePtr() + nze))
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            ac::inside_the_engine in_a_chunk;
            for (long nze = s; nze < e; nze++) {
                  new (&w[nze]) stan::math::var(non_zeros[nze]);
            }
      }
      ac::storage_of(result).nico_view(w, R);

}

#ifdef NICOSTAN_THE_HAND_ADJOINTS_OF_BEFORE_THE_A1_RULING_OF_21_44
//// (the hand adjoints of before #2's A1 ruling of 21:44, kept, never compiled)
class node_of_csr_extract_w_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks a_;
      const double* result_adjoints_;
      const long elements_;
      const long rows_of_a_chunk_;

      node_of_csr_extract_w_run_by_chunks(const operand_run_by_chunks& a,
                                          const double* result_adjoints,
                                          const long elements,
                                          const long rows_of_a_chunk)
          : stan::math::vari(0.0),
            a_(a),
            result_adjoints_(result_adjoints),
            elements_(elements),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            //// (cut CS1, dba69e16's read PASS 00:0x: the place of a's adds taken once, in add_to_the_adjoint's own order
            ////  (a replay, replay_adjoints; a block read at stride 1, block_gradient, zeroed where first written once with
            ////  its flag); nullptr keeps add_to_the_adjoint an element)
            double* adds = nullptr;
            if (a_.has_vars && a_.is_a_column && a_.of_operand == nullptr) {
                  if (a_.replayed_operation >= 0) {
                        adds = a_.replay_adjoints;
                  } else if (a_.reads_the_block && a_.stride == 1) {
                        if (!a_.gradient_zeroed_where_first_written) {
                              a_.zero_the_gradient_of_the_rows_where_first_written(0, a_.rows_of_the_read);
                              a_.gradient_zeroed_where_first_written = true;
                        }
                        adds = a_.block_gradient;
                  }
            }
            //// (cut CX1, UN2's: a plain column of nodes, add_to_the_adjoint's own last case, its place chosen once)
            stan::math::vari* const* nodes = nullptr;
            if (adds == nullptr && a_.is_a_column && a_.has_vars && a_.of_operand == nullptr && a_.replayed_operation < 0
                && !a_.reads_the_block && a_.vars == nullptr && a_.plain_adds == nullptr && a_.nodes != nullptr) {
                  nodes = a_.nodes;
            }
            for (long s = 0; s < elements_; s += rows_of_a_chunk_) {
                  const long e = std::min(elements_, s + rows_of_a_chunk_);
                  if (adds != nullptr) {
                        for (long k = s; k < e; k++) adds[k] += result_adjoints_[k];
                  } else if (nodes != nullptr) {
                        for (long k = s; k < e; k++) nodes[k]->adj_ += result_adjoints_[k];
                  } else {
                        for (long k = s; k < e; k++) a_.add_to_the_adjoint(k, result_adjoints_[k]);
                  }
            }

      }

};

template <typename Result, typename SparseOfVars>
void csr_extract_w_by_chunks(Result& result,
                             const SparseOfVars& A) {

      namespace ac = ::nico::auto_chunking;
      const long R = static_cast<long>(A.nonZeros());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, 32);
      //// (A's non-zeros as one column, read where they are: a map, nothing copied)
      const Eigen::Map<const Eigen::Matrix<stan::math::var, -1, 1>> non_zeros(A.valuePtr(), R);
      operand_run_by_chunks a_o = operand_of(non_zeros, R);
      double* const result_values = ac::numbers_of_the_evaluation(R);
      double* const result_adjoints = ac::numbers_of_the_evaluation(R);
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            fill_the_rows_of(a_o, non_zeros, s, e - s);
            for (long k = s; k < e; k++) {
                  result_values[k] = a_o.value(k);
                  result_adjoints[k] = 0.0;
            }
      }
      (void)(new node_of_csr_extract_w_run_by_chunks(a_o, result_adjoints, R, rows_of_a_chunk));
      ac::storage_of(result).nico_hold(ac::hold_an_arena_column_with_adjoints(result_values, result_adjoints, R, 1), R);

}
#endif

}  // namespace chunked_functions
}  // namespace nico
