#pragma once
//// minus of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/prim/fun/minus.hpp:20 (-x, which
//// for a var is operator-(a) of stan/math/rev/core/operator_unary_negative.hpp: the value -a, partial -1), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

struct minus_run_by_chunks {

      static inline double value(const double x) {

            return -x;

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)x;
            (void)value;
            return -1.0;

      }

};

}  // namespace chunked_functions
}  // namespace nico
