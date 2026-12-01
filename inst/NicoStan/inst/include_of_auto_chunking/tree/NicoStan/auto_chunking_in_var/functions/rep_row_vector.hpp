#pragma once
//// rep_row_vector of one stan::math::var into a var_value row, chunk by chunk (the one design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/rev/fun/rep_row_vector.hpp (every value is
//// x.val(); its reverse adds the sum of the result's adjoints into x's adjoint), run on each chunk of the calculator's
//// chunks. The result's values and adjoints are two pieces of the store of the evaluation made once
//// (var_matrix_in_the_store_of_the_evaluation), never an arena copy of n values; the reverse is one callback made
//// right after the result, as make_callback_var's order. rows and cols give the shape, so rep_vector (n, 1) and
//// rep_matrix of one stan::math::var (m, n) are the same maths.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <algorithm>

namespace nico {
namespace chunked_functions {

template <typename M>
stan::math::var_value<M> rep_of_a_var_by_chunks(const stan::math::var& x,
                                                const long rows,
                                                const long cols) {

      const long n = rows * cols;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(n, bytes_of_a_row_of<stan::math::var_value<M>>());
      double* values = nullptr;
      double* adjoints = nullptr;
      stan::math::var_value<M> result = var_matrix_in_the_store_of_the_evaluation<M>(rows, cols, values, adjoints);
      //// (stock: rep_row_vector(x.val(), n), every value x.val())
      const double value_of_x = x.val();
      for (long s = 0; s < n; s += rows_of_a_chunk) {
            const long len = std::min(n - s, rows_of_a_chunk);
            Eigen::Map<Eigen::Array<double, -1, 1>>(values + s, len).setConstant(value_of_x);
      }
      stan::math::reverse_pass_callback([x, adjoints, n, rows_of_a_chunk]() mutable {
            //// (stock: x.adj() += vi.adj().sum())
            double sum_of_the_adjoints = 0.0;
            for (long s = 0; s < n; s += rows_of_a_chunk) {
                  const long len = std::min(n - s, rows_of_a_chunk);
                  sum_of_the_adjoints += Eigen::Map<const Eigen::Array<double, -1, 1>>(adjoints + s, len).sum();
            }
            x.adj() += sum_of_the_adjoints;
      });
      return result;

}

}  // namespace chunked_functions
}  // namespace nico
