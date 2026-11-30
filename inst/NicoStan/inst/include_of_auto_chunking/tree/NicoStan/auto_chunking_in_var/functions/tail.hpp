#pragma once
//// tail(v, n), chunk by chunk: Stan's own maths of stan/math/prim/fun/tail.hpp (v.tail(n), and for a std::vector
//// std::vector<T> s(sv.end() - n, sv.end()): element k of the result is element size - n + k of v), run by
//// functions/rearrangement_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/rearrangement_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

struct index_of_tail {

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
R tail_by_chunks(const X& v,
                 const long n) {

      bool read = false;
      const index_of_tail index_of{operand_of_a_rearrangement_of(v, read), static_cast<long>(v.size()) - n};
      //// (a row's tail is a row; a column's or a std::vector's is a column: Stan's own trait, which a std::vector result
      ////  has no RowsAtCompileTime for)
      if constexpr (stan::is_eigen_row_vector<std::decay_t<R>>::value) {
            return rearrangement_by_chunks<R>(1, n, index_of.o.has_vars, index_of);
      } else {
            return rearrangement_by_chunks<R>(n, 1, index_of.o.has_vars, index_of);
      }

}

}  // namespace chunked_functions
}  // namespace nico
