#pragma once
//// rep_matrix(var_value<Vec>, int n) chunk by chunk: values and adjoints in numbers_of_the_evaluation via
//// var_matrix_in_the_store_of_the_evaluation, 100% column-major sequential writes and adjoint accumulations.
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/rep_matrix_var_vec_declared.hpp>
#include <stan/math/rev/core/reverse_pass_callback.hpp>
#include <algorithm>

namespace nico {
namespace chunked_functions {

template <typename M, typename Vec>
stan::math::var_value<M> rep_var_vec_to_matrix_by_chunks(const Vec& x,
                                                         const long n) {

      constexpr bool is_row = stan::is_row_vector<Vec>::value;
      const long len = static_cast<long>(x.size());
      const long rows = is_row ? n : len;
      const long cols = is_row ? len : n;
      const long total = rows * cols;
      double* values = nullptr;
      double* adjoints = nullptr;
      stan::math::var_value<M> result = var_matrix_in_the_store_of_the_evaluation<M>(rows, cols, values, adjoints);
      const long step = rows_of_a_chunk_by_the_calculator(total, 16);
      const double* const x_val = x.vi_->val_.data();
      if constexpr (is_row) {
            for (long j = 0; j < cols; j++) {
                  const double v = x_val[j];
                  double* const col_vals = values + j * rows;
                  for (long s = 0; s < rows; s += step) {
                        const long e = std::min(rows, s + step);
                        for (long i = s; i < e; i++) col_vals[i] = v;
                  }
            }
      } else {
            for (long j = 0; j < cols; j++) {
                  double* const col_vals = values + j * rows;
                  for (long s = 0; s < rows; s += step) {
                        const long e = std::min(rows, s + step);
                        for (long i = s; i < e; i++) col_vals[i] = x_val[i];
                  }
            }
      }
      stan::math::reverse_pass_callback([x, adjoints, rows, cols, step]() mutable {
            double* const x_adj = x.vi_->adj_.data();
            if constexpr (is_row) {
                  for (long j = 0; j < cols; j++) {
                        const double* const col_adjs = adjoints + j * rows;
                        double acc = 0.0;
                        for (long s = 0; s < rows; s += step) {
                              const long e = std::min(rows, s + step);
                              for (long i = s; i < e; i++) acc += col_adjs[i];
                        }
                        x_adj[j] += acc;
                  }
            } else {
                  for (long j = 0; j < cols; j++) {
                        const double* const col_adjs = adjoints + j * rows;
                        for (long s = 0; s < rows; s += step) {
                              const long e = std::min(rows, s + step);
                              for (long i = s; i < e; i++) x_adj[i] += col_adjs[i];
                        }
                  }
            }
      });
      return result;

}

}  // namespace chunked_functions
}  // namespace nico
