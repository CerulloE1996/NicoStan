#pragma once
//// to_var_value of a plain column, row vector or matrix of vars, chunk by chunk (the one design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562; agent 088, 25 Nov): Stan's own body of stan/math/rev/fun/to_var_value.hpp
//// (a_arena = a; res a var_value over a's values; its reverse a_arena.adj() += res.adj()) with the result's values and
//// adjoints in two pieces of the store of the evaluation made once (var_matrix_over_two_stores_of_the_evaluation,
//// functions/elementwise_function_run_by_chunks.hpp: the var_value's two matrices views of them, nothing copied) in
//// place of the whole arena copy of a and the var_value's own arena matrices. The values are read chunk by chunk from
//// a's own store (operand_of for a column: a read of the nuisance block or of the parameters where it is; else
//// matrix_operand_of, a's nodes in the store); one node, made after the result as stock's callback is, adds each
//// element's result adjoint into a's adjoint chunk by chunk in stock's order. Its node also serves
//// functions/to_soa_sparse_matrix.hpp.
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/to_var_value_declared.hpp>
#include <algorithm>
#include <type_traits>

namespace nico {
namespace chunked_functions {

//// (the reverse of a result whose element i takes its adjoint straight into the operand's element i, as stock's
////  a_arena.adj() += res.adj(): O a column operand (operand_run_by_chunks) or a matrix operand
////  (matrix_operand_run_by_chunks), each with add_to_the_adjoint(i, d))
template <typename O>
class node_adding_each_result_adjoint_run_by_chunks final : public stan::math::vari {

public:
      O x_;
      const double* result_adjoints_;
      const long rows_;
      const long rows_of_a_chunk_;

      node_adding_each_result_adjoint_run_by_chunks(const O& x,
                                                    const double* result_adjoints,
                                                    const long rows,
                                                    const long rows_of_a_chunk)
          : stan::math::vari(0.0), x_(x), result_adjoints_(result_adjoints), rows_(rows), rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            for (long s = 0; s < rows_; s += rows_of_a_chunk_) {
                  const long e = std::min(rows_, s + rows_of_a_chunk_);
                  for (long i = s; i < e; i++) x_.add_to_the_adjoint(i, result_adjoints_[i]);
            }

      }

};

template <typename T>
bool to_var_value_runs_by_chunks(const T& a) {

      using D = std::decay_t<T>;
      if (!runs_by_chunks(static_cast<long>(a.size()))) return false;
      if constexpr (std::is_same<D, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
            return rows_are_read_by_chunks(a);
      } else {
            return is_a_matrix_operand_read_by_chunks<D>::value;
      }

}

template <typename T>
stan::math::var_value<values_of_to_var_value_t<T>> to_var_value_by_chunks(const T& a) {

      namespace ac = ::nico::auto_chunking;
      using D = std::decay_t<T>;
      using values_t = values_of_to_var_value_t<T>;
      const long R = static_cast<long>(a.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T>() + 16);
      double* const values = ac::numbers_of_the_evaluation(R);
      double* const adjoints = ac::numbers_of_the_evaluation(R);
      if constexpr (std::is_same<D, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
            operand_run_by_chunks a_o = operand_of(a, R, 1);
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long c = std::min(R - s, rows_of_a_chunk);
                  fill_the_rows_of(a_o, a, s, c);
                  for (long i = s; i < s + c; i++) {
                        values[i] = a_o.value(i);
                        adjoints[i] = 0.0;
                  }
            }
            stan::math::var_value<values_t> res
                = var_matrix_over_two_stores_of_the_evaluation<values_t>(values, adjoints, a.rows(), a.cols());
            (void)(new node_adding_each_result_adjoint_run_by_chunks<operand_run_by_chunks>(a_o, adjoints, R,
                                                                                            rows_of_a_chunk));
            return res;
      } else {
            matrix_operand_run_by_chunks a_o = matrix_operand_of(a);
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long c = std::min(R - s, rows_of_a_chunk);
                  fill_the_elements_of(a_o, a, s, c);
                  for (long i = s; i < s + c; i++) {
                        values[i] = a_o.value(i);
                        adjoints[i] = 0.0;
                  }
            }
            stan::math::var_value<values_t> res
                = var_matrix_over_two_stores_of_the_evaluation<values_t>(values, adjoints, a.rows(), a.cols());
            (void)(new node_adding_each_result_adjoint_run_by_chunks<matrix_operand_run_by_chunks>(a_o, adjoints, R,
                                                                                                   rows_of_a_chunk));
            return res;
      }

}

}  // namespace chunked_functions
}  // namespace nico
