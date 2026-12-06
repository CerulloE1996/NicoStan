#pragma once
//// square of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/square.hpp (value
//// square(x.val()); its reverse x.adj() += vi.adj() * 2.0 * x.val(), so the partial is 2.0 * x), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct square_run_by_chunks {

      static inline double value(const double x) { return stan::math::square(x); }
      //// (cut EW3: stock rev/fun/square.hpp's own line for a scalar, x.adj() += vi.adj() * 2.0 * x.val())
      static inline double adjoint(const double adj, const double x, const double v) {

            (void)v;
            return adj * 2.0 * x;

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return 2.0 * x;

      }

};

}  // namespace chunked_functions
}  // namespace nico
