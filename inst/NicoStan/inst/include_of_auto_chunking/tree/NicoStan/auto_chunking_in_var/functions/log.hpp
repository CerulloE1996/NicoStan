#pragma once
//// log of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/log.hpp (value std::log(x);
//// its reverse a.adj() += vi.adj() / x, so the partial is 1 / x), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct log_run_by_chunks {

      static inline double value(const double x) { return std::log(x); }
      //// (cut EW3: stock rev/fun/log.hpp's own line, a.adj() += vi.adj() / a.val())
      static inline double adjoint(const double adj, const double x, const double v) {

            (void)v;
            return adj / x;

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return 1.0 / x;

      }

};

}  // namespace chunked_functions
}  // namespace nico
