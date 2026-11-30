#pragma once
//// cos of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/cos.hpp (value
//// std::cos(x); its reverse a.adj() -= vi.adj() * std::sin(a.val()), so the partial is -std::sin(x)), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct cos_run_by_chunks {

      static inline double value(const double x) { return std::cos(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return -std::sin(x);

      }

};

}  // namespace chunked_functions
}  // namespace nico
