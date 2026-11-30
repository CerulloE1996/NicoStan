#pragma once
//// tan of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/tan.hpp (value std::tan(x);
//// its reverse a.adj() += vi.adj() * (1.0 + vi.val() * vi.val()), so the partial is 1.0 + value * value), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct tan_run_by_chunks {

      static inline double value(const double x) { return std::tan(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)x;
            return 1.0 + value * value;

      }

};

}  // namespace chunked_functions
}  // namespace nico
