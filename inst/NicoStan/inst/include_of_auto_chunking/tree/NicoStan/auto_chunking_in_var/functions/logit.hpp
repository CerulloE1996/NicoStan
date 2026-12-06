#pragma once
//// logit of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/logit.hpp (value logit(u);
//// its reverse u.adj() += vi.adj() * (1.0 / (u - square(u))), so the partial is 1.0 / (u - square(u))), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct logit_run_by_chunks {

      static inline double value(const double x) { return stan::math::logit(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return 1.0 / (x - stan::math::square(x));

      }

};

}  // namespace chunked_functions
}  // namespace nico
