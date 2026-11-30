#pragma once
//// diag_matrix of a column of vars, chunk by chunk over the k x k result's elements (his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/fun/diag_matrix.hpp, v.asDiagonal() into a
//// matrix: element (i, i) is v(i), every other element 0. In stock the diagonal elements are v's own vars (so their
//// adjoints are v's adjoints) and the others constant zeros (their adjoints go nowhere); here the result's values and
//// adjoints sit in the store of the evaluation made once (numbers_of_the_evaluation), the caller's matrix is filled
//// in with handles onto the two stores (hold_a_matrix_over_two_stores_of_the_evaluation, as
//// functions/gp_exp_quad_cov.hpp), and one node adds the adjoint of (i, i) into v(i), chunk by chunk. The elements
//// are cut by the calculator (rows_of_a_chunk_by_the_calculator). Nothing bigger than min(50, chunk_size) is made.
//// (The files the use-what-exists hook named were opened: stock copies, a test, a .stan signature; none a chunked
//// diag_matrix.) Agent 032, 25 Nov.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/diag_matrix_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stochastic_column_constrain.hpp>
#include <algorithm>

namespace nico {
namespace chunked_functions {

//// A1 (#2's ruling 21:44, #3's QC 21:5x; agent 099, 25 Nov; the text above is of before it): stock's diag_matrix has
//// no partials of its own (prim/fun only); its body is `return v.asDiagonal();`, which Eigen assigns to the dense
//// result as dst.setZero() then dst.diagonal() = v (Eigen 3.4 AssignEvaluator.h, Assignment<..., Diagonal2Dense>):
//// setZero copies ONE Scalar(0), Eigen's scalar_constant_op, into every element, and each diagonal element is v(i)'s
//// own var. So each chunk now places the same vars, in stock's order: one Stan var(0.0) made once for the call (as
//// Eigen's setZero makes one), copied into every element chunk by chunk, then v's own vars onto the diagonal chunk
//// by chunk. No new vari carries an adjoint that Stan would not have made; no partial is written here. The result's
//// vars sit in the store of the evaluation made once (numbers_of_the_evaluation, as functions/ordered_free.hpp:137-138),
//// read in place by the engine's own read of vars (read_of_the_parameters, operations_piece_02.hpp:164-192). The
//// hand adjoints are kept below, never compiled.
template <typename Result, typename T_v>
Result diag_matrix_by_chunks(const T_v& v) {

      namespace ac = ::nico::auto_chunking;
      const long k = static_cast<long>(v.size());
      const long elements = k * k;
      //// (the bytes of one element: the operand it is read from, bytes_of_a_row_of, and the result's var, 8)
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements, bytes_of_a_row_of<T_v>() + 8);
      Result result;
      if (k == 0) {
            return result;
      }
      static_assert(sizeof(stan::math::var) == sizeof(double), "a var is one node's pointer, one number");
      //// (stock, Eigen's setZero: one Scalar(0), copied into every element)
      stan::math::var zero;
      {
            ac::inside_the_engine in_a_chunk;
            zero = stan::math::var(0.0);
      }
      //// (the result held in its k columns, each one operation giving v(j) at row j and the zero elsewhere, chunk by
      ////  chunk to its reader (hold_a_column_of_a_diagonal, operations_piece_02.hpp): the k diagonal places and the
      ////  one zero in the store of the evaluation, no k x k store; where the engine would not hold the columns
      ////  (read_of_the_parameters' own test, operations_piece_02.hpp), the k x k elements as before)
      const bool held_in_columns = ac::rows_are_cut(k) && ac::state_of_this_thread().inside == 0 && ac::evaluation_runs();
      stan::math::var* const x = held_in_columns
                                     ? nullptr
                                     : reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(elements));
      stan::math::var* const diagonal = held_in_columns
                                            ? reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(k))
                                            : nullptr;
      stan::math::var* const place_of_the_zero = held_in_columns
                                                     ? reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(1))
                                                     : nullptr;
      if (held_in_columns) {
            new (place_of_the_zero) stan::math::var(zero);
      } else {
            for (long s = 0; s < elements; s += elements_of_a_chunk) {
                  const long e = std::min(elements, s + elements_of_a_chunk);
                  ac::inside_the_engine in_a_chunk;
                  for (long m = s; m < e; m++) {
                        new (&x[m]) stan::math::var(zero);
                  }
            }
      }
      //// (stock, Eigen's dst.diagonal() = v: v's own vars, element (i, i) at i (k + 1))
      // const stan::math::var* const v_elements = v.data();
      // for (long s = 0; s < k; s += elements_of_a_chunk) {
      //       const long e = std::min(k, s + elements_of_a_chunk);
      //       ac::inside_the_engine in_a_chunk;
      //       for (long i = s; i < e; i++) {
      //             x[i * (k + 1)] = v_elements[i];
      //       }
      // }
      //// (a v held by the engine (a read of the nuisance block): its vars of each chunk's rows only, through the
      ////  engine's read at rows (vars_of_the_operation_at_rows), never v.data(), which makes the held block whole)
      bool v_is_held = false;
      std::uintptr_t v_operation = 0;
      if constexpr (std::is_same<std::decay_t<T_v>, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
            const auto& v_storage = ac::storage_of(const_cast<std::decay_t<T_v>&>(v));
            if (v_storage.nico_holds_an_operation()) {
                  v_is_held = true;
                  v_operation = v_storage.nico_operation();
            }
      }
      const stan::math::var* const v_elements = v_is_held ? nullptr : v.data();
      for (long s = 0; s < k; s += elements_of_a_chunk) {
            const long e = std::min(k, s + elements_of_a_chunk);
            ac::inside_the_engine in_a_chunk;
            const stan::math::var* v_of_the_chunk = v_is_held ? nullptr : v_elements + s;
            if (v_is_held) {
                  long* const rows_of_the_chunk = ac::rows_kept_for_a_read(e - s);
                  for (long i = 0; i < e - s; i++) rows_of_the_chunk[i] = s + i;
                  v_of_the_chunk = ac::vars_of_the_operation_at_rows(v_operation, rows_of_the_chunk, e - s);
            }
            for (long i = s; i < e; i++) {
                  if (held_in_columns) {
                        new (&diagonal[i]) stan::math::var(v_of_the_chunk[i - s]);
                  } else {
                        x[i * (k + 1)] = v_of_the_chunk[i - s];
                  }
            }
      }
      if (held_in_columns) {
            auto& storage = reinterpret_cast<ac::var_matrix_storage&>(result);
            storage.nico_wait(k, k);
            for (long j = 0; j < k; j++) {
                  storage.nico_hold_the_column(j, ac::hold_a_column_of_a_diagonal(diagonal + j, place_of_the_zero, j, k));
            }
            return result;
      }
      ac::read_of_the_parameters(result, x, k, k);
      return result;

}

#ifdef NICOSTAN_THE_HAND_ADJOINTS_OF_BEFORE_THE_A1_RULING_OF_21_44
//// (the hand adjoints of before #2's A1 ruling of 21:44, kept, never compiled)
class node_of_diag_matrix_run_by_chunks final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks v_;
      const double* result_adjoints_;
      const long k_;
      const long elements_of_a_chunk_;

      node_of_diag_matrix_run_by_chunks(const matrix_operand_run_by_chunks& v,
                                        const double* result_adjoints,
                                        const long k,
                                        const long elements_of_a_chunk)
          : stan::math::vari(0.0),
            v_(v),
            result_adjoints_(result_adjoints),
            k_(k),
            elements_of_a_chunk_(elements_of_a_chunk) {}

      void chain() final {

            //// (the adjoint of the diagonal element (i, i) is v(i)'s, as stock's diagonal element is v(i) itself)
            const long elements = k_ * k_;
            for (long s = 0; s < elements; s += elements_of_a_chunk_) {
                  const long e = std::min(elements, s + elements_of_a_chunk_);
                  //// (the diagonal elements in [s, e): column j holds (j, j) at j * (k + 1))
                  for (long j = s / k_; j < k_ && j * (k_ + 1) < e; j++) {
                        const long d = j * (k_ + 1);
                        if (d >= s) v_.add_to_the_adjoint(j, result_adjoints_[d]);
                  }
            }

      }

};

template <typename Result, typename T_v>
Result diag_matrix_by_chunks(const T_v& v) {

      namespace ac = ::nico::auto_chunking;
      const long k = static_cast<long>(v.size());
      const long elements = k * k;
      //// (the bytes of one element: the operand it is read from, bytes_of_a_row_of, and the result's value and adjoint,
      ////  16, as append_row.hpp:64-67)
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements, bytes_of_a_row_of<T_v>() + 16);
      Result result;
      if (k == 0) {
            return result;
      }
      matrix_operand_run_by_chunks v_o = matrix_operand_of(v);
      for (long s = 0; s < k; s += elements_of_a_chunk) {
            fill_the_elements_of(v_o, v, s, std::min(k, s + elements_of_a_chunk) - s);
      }
      double* const result_values = ac::numbers_of_the_evaluation(elements);
      double* const result_adjoints = ac::numbers_of_the_evaluation(elements);
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            const long e = std::min(elements, s + elements_of_a_chunk);
            long i = s % k;
            long j = s / k;
            for (long m = s; m < e; m++, i = (i + 1 == k) ? 0 : i + 1, j += (i == 0) ? 1 : 0) {
                  result_values[m] = (i == j) ? v_o.value(j) : 0.0;
                  result_adjoints[m] = 0.0;
            }
      }
      (void)(new node_of_diag_matrix_run_by_chunks(v_o, result_adjoints, k, elements_of_a_chunk));
      hold_a_matrix_over_two_stores_of_the_evaluation(result, result_values, result_adjoints, k, k);
      return result;

}
#endif

}  // namespace chunked_functions
}  // namespace nico
