#pragma once
//// sin of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/sin.hpp (value std::sin(x);
//// its reverse a.adj() += vi.adj() * std::cos(a.val()), so the partial is std::cos(x)), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct sin_run_by_chunks {

      static inline double value(const double x) { return std::sin(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return std::cos(x);

      }

};

}  // namespace chunked_functions
}  // namespace nico
