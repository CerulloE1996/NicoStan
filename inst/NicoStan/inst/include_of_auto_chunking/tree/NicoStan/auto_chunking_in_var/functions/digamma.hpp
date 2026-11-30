#pragma once
//// digamma of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/digamma.hpp (value
//// stan::math::digamma(x); its reverse a.adj() += vi.adj() * trigamma(a.val()), so the partial is
//// stan::math::trigamma(x)), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/trigamma.hpp>

namespace nico {
namespace chunked_functions {

struct digamma_run_by_chunks {

      static inline double value(const double x) { return stan::math::digamma(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return stan::math::trigamma(x);

      }

};

}  // namespace chunked_functions
}  // namespace nico
