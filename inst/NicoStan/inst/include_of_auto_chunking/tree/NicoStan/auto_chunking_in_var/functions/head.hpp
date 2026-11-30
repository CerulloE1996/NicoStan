#pragma once
//// head(v, n), chunk by chunk: Stan's own maths of stan/math/prim/fun/head.hpp (v.head(n), and for a std::vector
//// std::vector<T> s(sv.begin(), sv.begin() + n): element k of the result is element k of v), run by
//// functions/rearrangement_run_by_chunks.hpp (the twin of functions/tail.hpp, whose first element is size - n; here 0)
#include <NicoStan/auto_chunking_in_var/functions/rearrangement_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename R, typename X>
R head_by_chunks(const X& v,
                 const long n) {

      bool read = false;
      //// (element k of the result is element k of v: the shared copy map of rearrangement_run_by_chunks.hpp)
      const index_of_a_copy index_of{operand_of_a_rearrangement_of(v, read)};
      if constexpr (std::is_same<std::decay_t<R>, std::vector<stan::math::var>>::value) {
            return rearrangement_by_chunks<R>(n, 1, index_of.o.has_vars, index_of);
      } else if constexpr (std::decay_t<R>::RowsAtCompileTime == 1) {
            return rearrangement_by_chunks<R>(1, n, index_of.o.has_vars, index_of);
      } else {
            return rearrangement_by_chunks<R>(n, 1, index_of.o.has_vars, index_of);
      }

}

}  // namespace chunked_functions
}  // namespace nico
