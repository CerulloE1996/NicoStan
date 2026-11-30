#pragma once
//// trunc of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/trunc.hpp (value
//// trunc(a.val()), which is std::trunc as Stan's trunc_fun calls it; a var with no reverse, so nothing is added to
//// a.adj() and the partial is 0), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct trunc_run_by_chunks {
      //// (cut ZP1: stock's trunc of a parameter is a leaf holding std::trunc of its value, with no node and no reverse)
      static constexpr bool has_no_partial = true;

      static inline double value(const double x) { return std::trunc(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)x;
            (void)value;
            return 0.0;

      }

};

}  // namespace chunked_functions
}  // namespace nico
