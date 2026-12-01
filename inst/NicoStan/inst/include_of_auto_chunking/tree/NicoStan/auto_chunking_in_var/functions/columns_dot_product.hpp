#pragma once
//// columns_dot_product of two matrices (one of them a var_value) chunk by chunk (his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/rev/fun/columns_dot_product.hpp. The forward:
//// element j of the result is the sum over i of v1(i, j) * v2(i, j) (Stan's
//// (v1.val().array() * v2.val().array()).colwise().sum()); the reverse: v1.adj(i, j) += v2(i, j) * g(j),
//// v2.adj(i, j) += v1(i, j) * g(j) (Stan's v2.val() * res.adj().asDiagonal(), v1.val() * res.adj().asDiagonal()).
//// The result (one number a column) and its adjoints sit in the store of the evaluation made once; the operands'
//// elements are cut by the calculator (chunk_size_of); one node.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#include <algorithm>

namespace nico {
namespace chunked_functions {

class node_of_columns_dot_product_run_by_chunks final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks v1_;
      matrix_operand_run_by_chunks v2_;
      const double* result_adjoints_;
      const long elements_of_a_chunk_;
      //// (a result of plain vars, at most min(50, chunk_size) columns: its nodes, in the store of the evaluation)
      stan::math::vari* const* result_nodes_ = nullptr;

      node_of_columns_dot_product_run_by_chunks(const matrix_operand_run_by_chunks& v1,
                                                const matrix_operand_run_by_chunks& v2,
                                                const double* result_adjoints,
                                                const long elements_of_a_chunk)
          : stan::math::vari(0.0),
            v1_(v1),
            v2_(v2),
            result_adjoints_(result_adjoints),
            elements_of_a_chunk_(elements_of_a_chunk) {}

      void chain() final {

            const long R = v1_.rows;
            const long elements = v1_.rows * v1_.cols;
            //// (cut DIV6: the column k / R stepped with k instead of an integer division an element)
            long row_of_k = 0;
            long column_of_k = 0;
            for (long s = 0; s < elements; s += elements_of_a_chunk_) {
                  const long e = std::min(elements, s + elements_of_a_chunk_);
                  for (long k = s; k < e; k++) {
                        const double g = result_nodes_ != nullptr ? result_nodes_[column_of_k]->adj_
                                                                  : result_adjoints_[column_of_k];
                        if (v1_.has_vars) v1_.add_to_the_adjoint(k, v2_.value(k) * g);
                        if (v2_.has_vars) v2_.add_to_the_adjoint(k, v1_.value(k) * g);
                        if (++row_of_k == R) {
                              row_of_k = 0;
                              column_of_k++;
                        }
                  }
            }

      }

};

//// (cut CDP2: the result's type itself, a var_value as before or a plain row of vars held over the same two stores)
template <typename Result, typename T1, typename T2>
Result columns_dot_product_by_chunks(const T1& v1,
                                     const T2& v2) {

      namespace ac = ::nico::auto_chunking;
      const long R = static_cast<long>(v1.rows());
      const long C = static_cast<long>(v1.cols());
      const long elements = R * C;
      const long elements_of_a_chunk
          = rows_of_a_chunk_by_the_calculator(elements, bytes_of_a_row_of<T1>() + bytes_of_a_row_of<T2>());
      matrix_operand_run_by_chunks v1_o = matrix_operand_of(v1);
      matrix_operand_run_by_chunks v2_o = matrix_operand_of(v2);
      double* const result_values = ac::numbers_of_the_evaluation(C);
      double* const result_adjoints = ac::numbers_of_the_evaluation(C);
      for (long j = 0; j < C; j++) {
            result_values[j] = 0.0;
            result_adjoints[j] = 0.0;
      }
      //// (cut DIV6: the column k / R stepped with k instead of an integer division an element; the same sums in the
      ////  same order)
      long row_of_k = 0;
      long column_of_k = 0;
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            const long n = std::min(elements, s + elements_of_a_chunk) - s;
            fill_the_elements_of(v1_o, v1, s, n);
            fill_the_elements_of(v2_o, v2, s, n);
            for (long k = s; k < s + n; k++) {
                  result_values[column_of_k] += v1_o.value(k) * v2_o.value(k);
                  if (++row_of_k == R) {
                        row_of_k = 0;
                        column_of_k++;
                  }
            }
      }
      (void)(new node_of_columns_dot_product_run_by_chunks(v1_o, v2_o, result_adjoints, elements_of_a_chunk));
      if constexpr (stan::is_var_matrix<Result>::value) {
            const Eigen::Map<typename Result::value_type> values_of_the_result(result_values, 1, C);
            const Eigen::Map<typename Result::value_type> adjoints_of_the_result(result_adjoints, 1, C);
            return Result(new stan::math::vari_value<typename Result::value_type>(values_of_the_result,
                                                                                 adjoints_of_the_result));
      } else {
            //// (a row as hold_the_result_over_two_stores holds one: the column held over the stores, then its transpose)
            ac::var_vector column;
            ac::storage_of(column).nico_hold(ac::hold_an_arena_column_with_adjoints(result_values, result_adjoints, C, 1), C);
            Result result = stan::math::transpose(column);
            return result;
      }

}
//// (the overload of plain Eigen matrices, one of them of vars, stock rev/fun/columns_dot_product.hpp:46-58: the result
////  is a row of C plain vars, made here only when C is no bigger than min(50, chunk_size); the same forward, chunk by
////  chunk over the elements in column-major order, and the same one node, which reads the result's adjoints from its
////  C nodes (their pointers in the store of the evaluation made once). Stan's own order: element j of the result is
////  dot_product(v1.col(j), v2.col(j)), the sum over i of v1(i, j) * v2(i, j))
template <typename Result, typename T1, typename T2>
Result columns_dot_product_of_plain_matrices_by_chunks(const T1& v1,
                                                       const T2& v2) {

      namespace ac = ::nico::auto_chunking;
      const long R = static_cast<long>(v1.rows());
      const long C = static_cast<long>(v1.cols());
      const long elements = R * C;
      const long elements_of_a_chunk
          = rows_of_a_chunk_by_the_calculator(elements, bytes_of_a_row_of<T1>() + bytes_of_a_row_of<T2>());
      matrix_operand_run_by_chunks v1_o = matrix_operand_of(v1);
      matrix_operand_run_by_chunks v2_o = matrix_operand_of(v2);
      double* const result_values = ac::numbers_of_the_evaluation(C);
      static_assert(sizeof(stan::math::vari*) == sizeof(double), "a node's pointer fits in one number");
      stan::math::vari** const result_nodes = reinterpret_cast<stan::math::vari**>(ac::numbers_of_the_evaluation(C));
      for (long j = 0; j < C; j++) result_values[j] = 0.0;
      //// (cut DIV6: the column k / R stepped with k instead of an integer division an element; the same sums in the
      ////  same order)
      long row_of_k = 0;
      long column_of_k = 0;
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            const long n = std::min(elements, s + elements_of_a_chunk) - s;
            fill_the_elements_of(v1_o, v1, s, n);
            fill_the_elements_of(v2_o, v2, s, n);
            for (long k = s; k < s + n; k++) {
                  result_values[column_of_k] += v1_o.value(k) * v2_o.value(k);
                  if (++row_of_k == R) {
                        row_of_k = 0;
                        column_of_k++;
                  }
            }
      }
      auto* node = new node_of_columns_dot_product_run_by_chunks(v1_o, v2_o, nullptr, elements_of_a_chunk);
      node->result_nodes_ = result_nodes;
      //// (C, the result's size, is no bigger than min(50, chunk_size): the gate of the wiring)
      Result ret(1, C);
      for (long j = 0; j < C; j++) {
            result_nodes[j] = new stan::math::vari(result_values[j], false);
            ret.coeffRef(j) = stan::math::var(result_nodes[j]);
      }
      return ret;

}

}  // namespace chunked_functions
}  // namespace nico
