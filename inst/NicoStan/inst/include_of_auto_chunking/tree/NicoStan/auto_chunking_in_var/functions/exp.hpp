#pragma once
//// exp of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/exp.hpp (value std::exp(x);
//// its reverse a.adj() += vi.adj() * vi.val(), so the partial is the value), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct exp_run_by_chunks {

      static inline double value(const double x) { return std::exp(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)x;
            return value;

      }

};

}  // namespace chunked_functions
}  // namespace nico
