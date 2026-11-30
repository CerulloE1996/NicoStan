#pragma once
//// log1m of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/log1m.hpp (value log1m(x);
//// its reverse a.adj() += vi.adj() / (x - 1.0), so the partial is 1 / (x - 1.0)), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct log1m_run_by_chunks {

      static inline double value(const double x) { return stan::math::log1m(x); }
      //// (cut EW3: stock rev/fun/log1m.hpp's own line, a.adj() += vi.adj() / (a.val() - 1.0))
      static inline double adjoint(const double adj, const double x, const double v) {

            (void)v;
            return adj / (x - 1.0);

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return 1.0 / (x - 1.0);

      }

};

}  // namespace chunked_functions
}  // namespace nico
