#pragma once
//// trigamma of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/trigamma.hpp, which is
//// trigamma_impl(u) of stan/math/prim/fun/trigamma.hpp run on vars (its value is trigamma_impl of the double, and its
//// reverse adds vi.adj() times the derivative of that same trigamma_impl expression into u.adj()). So the value is
//// Stan's own double trigamma, and the partial is the derivative of Stan's own trigamma_impl, taken by Stan's own
//// forward mode (stan/math/fwd/fun/trigamma.hpp: trigamma_impl of an fvar<double> with tangent 1), the same
//// expression, no maths written here. (A model's build includes stan/math/rev.hpp only, so Stan's forward-mode
//// trigamma header is included here.) Run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <stan/math/fwd/fun/floor.hpp>
#include <stan/math/fwd/fun/trigamma.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct trigamma_run_by_chunks {

      static inline double value(const double x) { return stan::math::trigamma(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return stan::math::trigamma(stan::math::fvar<double>(x, 1.0)).d_;

      }

};

}  // namespace chunked_functions
}  // namespace nico
