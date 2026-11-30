#pragma once
//// symmetrize_from_lower_tri(m) and symmetrize_from_upper_tri(m), chunk by chunk: Stan's own maths of
//// stan/math/prim/fun/symmetrize_from_lower_tri.hpp and symmetrize_from_upper_tri.hpp
//// (m.template selfadjointView<Eigen::Lower>() / <Eigen::Upper>() into a K x K matrix: element (r, c) is m(r, c) on and
//// below (above) the diagonal, m(c, r) above (below) it), run by functions/rearrangement_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/rearrangement_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool Lower>
struct index_of_symmetrize {

      operand_of_a_rearrangement o;
      long K;
      //// (cut D4: r = k % K and c = k / K stepped with k instead of two integer divisions an element;
      ////  rearrangement_by_chunks calls this once for every k = 0..n-1 in order, rearrangement_run_by_chunks.hpp:298-302)
      mutable long r = 0;
      mutable long c = 0;
      __attribute__((always_inline)) inline const operand_of_a_rearrangement& operator()(const long k,
                                                                                          long& j) const {

            (void)k;
            const bool in_the_triangle = Lower ? (r >= c) : (r <= c);
            j = in_the_triangle ? (r + c * K) : (c + r * K);
            if (++r == K) {
                  r = 0;
                  c++;
            }
            return o;

      }

};
template <bool Lower, typename R, typename X>
R symmetrize_by_chunks(const X& m) {

      namespace ac = ::nico::auto_chunking;
      bool read = false;
      const long K = static_cast<long>(m.rows());
      const index_of_symmetrize<Lower> index_of{operand_of_a_rearrangement_of(m, read), K};
      //// (cut SY1: over a read of the nuisance block or a var_value's values and adjoints (RA1's test,
      ////  rearrangement_run_by_chunks.hpp), element k = (r, c) is the operand's element j, j = r + c K in the triangle
      ////  and c + r K across it (:24-25): the forward copies the values at j stride, and the node's symmetric mode adds
      ////  each adjoint into adjoints + j stride, k up, so the K K places are not kept; every other operand, and vars in
      ////  place (RV1), keep rearrangement_by_chunks)
      const operand_of_a_rearrangement& o = index_of.o;
      if (!o.is_a_scalar && o.vars == nullptr && o.adjoints != nullptr && o.has_vars) {
            const long n = K * K;
            const long elements_of_the_copy = rows_of_a_chunk_by_the_calculator(n, 24);
            double* const values_of_the_copy = ac::numbers_of_the_evaluation(n);
            double* const adjoints_of_the_copy = ac::numbers_of_the_evaluation(n);
            const double* const values_of_the_block = o.values;
            const long stride = o.stride;
            for (long s = 0; s < n; s += elements_of_the_copy) {
                  const long e = std::min(n, s + elements_of_the_copy);
                  long r = s % K;
                  long c = s / K;
                  for (long k = s; k < e; k++) {
                        const bool in_the_triangle = Lower ? (r >= c) : (r <= c);
                        const long j = in_the_triangle ? (r + c * K) : (c + r * K);
                        values_of_the_copy[k] = values_of_the_block[j * stride];
                        adjoints_of_the_copy[k] = 0.0;
                        if (++r == K) {
                              r = 0;
                              c++;
                        }
                  }
            }
            (void)(new node_of_a_rearrangement_run_by_chunks(o.adjoints, stride, adjoints_of_the_copy, K,
                                                             elements_of_the_copy, Lower));
            return result_held_over_the_two_stores<R>(values_of_the_copy, adjoints_of_the_copy, K, K);
      }
      return rearrangement_by_chunks<R>(K, K, index_of.o.has_vars, index_of);

}

}  // namespace chunked_functions
}  // namespace nico
