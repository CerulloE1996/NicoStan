#pragma once
//// lgamma of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/lgamma.hpp (value
//// lgamma(x); its reverse a.adj() += vi.adj() * digamma(x), so the partial is digamma(x)), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct lgamma_run_by_chunks {

      static inline double value(const double x) { return stan::math::lgamma(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return stan::math::digamma(x);

      }

};

}  // namespace chunked_functions
}  // namespace nico
