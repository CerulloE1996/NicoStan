#pragma once
//// to_matrix, chunk by chunk: Stan's own maths of stan/math/prim/fun/to_matrix.hpp. Of a vector, or of x with m and n in
//// column-major order: element k of the result is element k of x (copy_by_chunks). In row-major order
//// (col_major false): Stan's to_matrix(x, n, m) then transposeInPlace, or result(i, j) = x[i n + j], so element
//// (r, c) is x's element c + r n (to_matrix_in_rows_by_chunks). Of an array of rows x (std::vector of row vectors or of
//// std::vectors): result.coeffRef(ij) = x[j][i], element (r, c) is row r's element c (to_matrix_of_rows_by_chunks).
//// All run by functions/rearrangement_run_by_chunks.hpp.
#include <NicoStan/auto_chunking_in_var/functions/rearrangement_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/to_array_1d.hpp>

namespace nico {
namespace chunked_functions {

struct index_of_a_matrix_in_rows {

      operand_of_a_rearrangement o;
      long m;
      long n;
      //// (cut D4: r = k % m and c = k / m stepped with k instead of two integer divisions an element;
      ////  rearrangement_by_chunks calls this once for every k = 0..n-1 in order, rearrangement_run_by_chunks.hpp:298-302)
      mutable long r = 0;
      mutable long c = 0;
      __attribute__((always_inline)) inline const operand_of_a_rearrangement& operator()(const long k,
                                                                                          long& j) const {

            (void)k;
            j = c + r * n;
            if (++r == m) {
                  r = 0;
                  c++;
            }
            return o;

      }

};
template <typename R, typename X>
R to_matrix_in_rows_by_chunks(const X& x,
                              const long m,
                              const long n) {

      bool read = false;
      const index_of_a_matrix_in_rows index_of{operand_of_a_rearrangement_of(x, read), m, n};
      //// (cut TR1: over a read of the nuisance block or a var_value's values and adjoints (RA1's test,
      ////  rearrangement_run_by_chunks.hpp), element k = (r, c) of the m x n result is x's element j = c + r n
      ////  (:27-28): the forward copies the values at j stride, and the node's transposed mode adds each adjoint into
      ////  adjoints + j stride, k up, so the places are not kept; every other operand, and vars in place (RV1), keep
      ////  rearrangement_by_chunks)
      const operand_of_a_rearrangement& o = index_of.o;
      if (!o.is_a_scalar && o.vars == nullptr && o.adjoints != nullptr && o.has_vars) {
            namespace ac = ::nico::auto_chunking;
            const long elements = m * n;
            const long elements_of_the_copy = rows_of_a_chunk_by_the_calculator(elements, 24);
            double* const values_of_the_copy = ac::numbers_of_the_evaluation(elements);
            double* const adjoints_of_the_copy = ac::numbers_of_the_evaluation(elements);
            const double* const values_of_the_block = o.values;
            const long stride = o.stride;
            for (long s = 0; s < elements; s += elements_of_the_copy) {
                  const long e = std::min(elements, s + elements_of_the_copy);
                  long r = s % m;
                  long c = s / m;
                  for (long k = s; k < e; k++) {
                        values_of_the_copy[k] = values_of_the_block[(c + r * n) * stride];
                        adjoints_of_the_copy[k] = 0.0;
                        if (++r == m) {
                              r = 0;
                              c++;
                        }
                  }
            }
            (void)(new node_of_a_rearrangement_run_by_chunks(o.adjoints, stride, adjoints_of_the_copy, elements,
                                                             elements_of_the_copy, m, n));
            return result_held_over_the_two_stores<R>(values_of_the_copy, adjoints_of_the_copy, m, n);
      }
      return rearrangement_by_chunks<R>(m, n, index_of.o.has_vars, index_of);

}
template <typename R, typename T>
R to_matrix_of_rows_by_chunks(const T& x) {

      using Row = std::decay_t<decltype(x[0])>;
      const long rows = static_cast<long>(x.size());
      const long cols = static_cast<long>(x[0].size());
      const index_of_an_array_of_rows<T, false> index_of{x, rows, cols};
      return rearrangement_by_chunks<R>(rows, cols, stan::is_var<stan::value_type_t<Row>>::value, index_of);

}

}  // namespace chunked_functions
}  // namespace nico
