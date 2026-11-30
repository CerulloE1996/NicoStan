#pragma once
//// sub_row(m, i, j, ncols), chunk by chunk: Stan's own maths of stan/math/prim/fun/sub_row.hpp
//// (m.row(i - 1).segment(j - 1, ncols): element k of the result is m(i - 1, j - 1 + k), at (i - 1) + (j - 1 + k) rows in
//// column-major order), run by functions/rearrangement_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/rearrangement_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

struct index_of_sub_row {

      operand_of_a_rearrangement o;
      long first;
      long rows;
      __attribute__((always_inline)) inline const operand_of_a_rearrangement& operator()(const long k,
                                                                                          long& j) const {

            j = first + k * rows;
            return o;

      }
      //// (cut RA3, functions/rearrangement_run_by_chunks.hpp: j = first + k rows, the affine copy (first, rows))
      static constexpr bool is_an_affine_copy = true;
      long offset_of_the_copy() const { return first; }
      long step_of_the_copy() const { return rows; }

};
template <typename R, typename X>
R sub_row_by_chunks(const X& m,
                    const long i,
                    const long j,
                    const long ncols) {

      bool read = false;
      const long rows = static_cast<long>(m.rows());
      const index_of_sub_row index_of{operand_of_a_rearrangement_of(m, read), (i - 1) + (j - 1) * rows, rows};
      return rearrangement_by_chunks<R>(1, ncols, index_of.o.has_vars, index_of);

}

}  // namespace chunked_functions
}  // namespace nico
