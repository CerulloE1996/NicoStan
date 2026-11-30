#pragma once
//// eval of an expression that is a column of vars read in place (a segment, head, tail or Map of a column of vars:
//// direct access, inner stride 1), chunk by chunk: Stan's own body of stan/math/prim/fun/eval.hpp is arg.eval(), the
//// plain copy of the expression's elements, so each element of the result is that element of arg (the value x; the
//// result's adjoint goes to that element unchanged, partial 1), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

struct eval_run_by_chunks {

      static inline double value(const double x) { return x; }
      static inline double partial(const double x,
                                   const double value) {

            (void)x;
            (void)value;
            return 1.0;

      }

};

}  // namespace chunked_functions
}  // namespace nico
