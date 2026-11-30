#pragma once
//// elt_multiply of var_value matrices, chunk by chunk, on the elementwise route of var_value matrices
//// (functions/elementwise_of_var_value_matrices.hpp): Stan's own maths of stan/math/rev/fun/elt_multiply.hpp (value
//// m1 * m2 elementwise; its reverse m1.adj += m2 * ret.adj, m2.adj += m1 * ret.adj, so the partials are m2 and m1)
#include <NicoStan/auto_chunking_in_var/functions/elementwise_of_var_value_matrices.hpp>

namespace nico {
namespace chunked_functions {

template <typename M, typename T1, typename T2>
inline stan::math::var_value<M> elt_multiply_of_var_values(const T1& m1,
                                                           const T2& m2) {

      namespace ac = ::nico::auto_chunking;
      long rows = 0;
      long cols = 0;
      dimensions_of_the_first_matrix(rows, cols, m1, m2);
      const long elements = rows * cols;
      //// (the bytes of an element: each operand's, bytes_of_a_row_of (operands_of_a_function_run_by_chunks.hpp:713), and
      ////  the result's value and adjoint, 16, as elementwise_function_run_by_chunks.hpp:74)
      const long rows_of_a_chunk
          = rows_of_a_chunk_by_the_calculator(elements, bytes_of_a_row_of<T1>() + bytes_of_a_row_of<T2>() + 16);
      //// (cut EM7: an operand whose partials will be the other's values (EM2's var_value block, EM6's stanc data) is
      ////  made with no partials of its own, so no R-long store is taken for it)
      constexpr bool partials_of_a_are_b = is_a_var_value_of_a_plain_matrix<std::decay_t<T2>>::value
                                           || std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                                           || number_column_is_read_in_place_under_kind_3<std::decay_t<T2>>();
      constexpr bool partials_of_b_are_a = is_a_var_value_of_a_plain_matrix<std::decay_t<T1>>::value
                                           || std::is_same<std::decay_t<T1>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                                           || number_column_is_read_in_place_under_kind_3<std::decay_t<T1>>();
      //// (cut EM8 b: a var_value column whose partial is the other's one number, a scalar, keeps it once as kind 1 (DV1), so
      ////  it takes no store either)
      constexpr bool a_takes_one_number = is_a_var_value_of_a_plain_matrix<std::decay_t<T1>>::value
                                          && (std::is_arithmetic<std::decay_t<T2>>::value
                                              || std::is_same<std::decay_t<T2>, stan::math::var_value<double>>::value);
      constexpr bool b_takes_one_number = is_a_var_value_of_a_plain_matrix<std::decay_t<T2>>::value
                                          && (std::is_arithmetic<std::decay_t<T1>>::value
                                              || std::is_same<std::decay_t<T1>, stan::math::var_value<double>>::value);
      operand_run_by_chunks a = operand_of_an_elementwise_operand(m1, partials_of_a_are_b || a_takes_one_number ? 0L : elements);
      operand_run_by_chunks b = operand_of_an_elementwise_operand(m2, partials_of_b_are_a || b_takes_one_number ? 0L : elements);
      const operand_run_by_chunks none;
      //// (cut EM2: each operand's partial is the other's value, which stock reads in place (m1.adj += m2.val * ret.adj);
      ////  where the other is a var_value, its val_ is one block on the arena until recover_memory, so the partials point
      ////  at it and no copy of R is made. A matrix of numbers is copied as before: its data need not outlive the call
      ////  (stock's to_arena copies it for that reason). A scalar other operand keeps its kind 1 factor)
      //// (cut EM6: stanc's data, a non-const Map of a column-major matrix or of a column of numbers, is a member of the
      ////  model over its own storage, alive when the reverse reads it (KD1's rule), so it is read in place too; a const
      ////  Map, as Stan Math's own temporary ones are, is still copied)
      constexpr bool a_is_stancs_data = std::is_same<std::decay_t<T1>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                                        || number_column_is_read_in_place_under_kind_3<std::decay_t<T1>>();
      constexpr bool b_is_stancs_data = std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                                        || number_column_is_read_in_place_under_kind_3<std::decay_t<T2>>();
      const double* const values_of_a = a.reads_the_block ? a.block_values : (a_is_stancs_data ? a.numbers : nullptr);
      const double* const values_of_b = b.reads_the_block ? b.block_values : (b_is_stancs_data ? b.numbers : nullptr);
      const bool a_reads_b = a.has_vars && values_of_b != nullptr;
      const bool b_reads_a = b.has_vars && values_of_a != nullptr;
      if (a_reads_b) a.partials = const_cast<double*>(values_of_b);
      if (b_reads_a) b.partials = const_cast<double*>(values_of_a);
      double* const values = ac::numbers_of_the_evaluation(elements);
      double* const adjoints = ac::numbers_of_the_evaluation(elements);
      for (long s = 0; s < elements; s += rows_of_a_chunk) {
            const long n = std::min(elements - s, rows_of_a_chunk);
            const auto a_of_the_chunk = values_of_an_elementwise_chunk(a, m1, s, n);
            const auto b_of_the_chunk = values_of_an_elementwise_chunk(b, m2, s, n);
            partials_of_a_chunk(values + s, n) = a_of_the_chunk * b_of_the_chunk;
            partials_of_a_chunk(adjoints + s, n).setZero();
            //// (cut EM8 c: an operand that takes one number keeps it from the first chunk only; the number is the same
            ////  for every chunk, and a NaN, unequal to itself, must not send the column back to its empty store)
            if (!a_reads_b && (!a_takes_one_number || s == 0)) store_the_partials_of_the_chunk(a, s, n, b_of_the_chunk);
            if (!b_reads_a && (!b_takes_one_number || s == 0)) store_the_partials_of_the_chunk(b, s, n, a_of_the_chunk);
      }
      stan::math::var_value<M> result = var_value_over_two_stores<M>(values, adjoints, rows, cols);
      (void)(new node_of_an_elementwise_result_run_by_chunks(a, b, none, adjoints, elements, rows_of_a_chunk));
      return result;

}

}  // namespace chunked_functions
}  // namespace nico
