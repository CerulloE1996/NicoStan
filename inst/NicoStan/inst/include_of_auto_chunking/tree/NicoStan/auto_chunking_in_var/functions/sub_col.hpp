#pragma once
//// sub_col(m, i, j, nrows), chunk by chunk: Stan's own maths of stan/math/prim/fun/sub_col.hpp
//// (m.col(j - 1).segment(i - 1, nrows): element k of the result is m(i - 1 + k, j - 1), at (i - 1 + k) + (j - 1) rows in
//// column-major order), run by functions/rearrangement_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/rearrangement_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

struct index_of_sub_col {

      operand_of_a_rearrangement o;
      long first;
      __attribute__((always_inline)) inline const operand_of_a_rearrangement& operator()(const long k,
                                                                                          long& j) const {

            j = first + k;
            return o;

      }
      //// (cut RA3, functions/rearrangement_run_by_chunks.hpp: j = first + k, the affine copy (first, 1))
      static constexpr bool is_an_affine_copy = true;
      long offset_of_the_copy() const { return first; }
      long step_of_the_copy() const { return 1; }

};
template <typename R, typename X>
R sub_col_by_chunks(const X& m,
                    const long i,
                    const long j,
                    const long nrows) {

      bool read = false;
      const index_of_sub_col index_of{operand_of_a_rearrangement_of(m, read),
                                      (i - 1) + (j - 1) * static_cast<long>(m.rows())};
      return rearrangement_by_chunks<R>(nrows, 1, index_of.o.has_vars, index_of);

}

}  // namespace chunked_functions
}  // namespace nico
