#pragma once
//// log10 of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/log10.hpp (value
//// std::log10(x); its reverse a.adj() += vi.adj() / (LOG_TEN * x), so the partial is 1 / (LOG_TEN * x)), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct log10_run_by_chunks {

      static inline double value(const double x) { return std::log10(x); }
      //// (cut EW3: stock rev/fun/log10.hpp's own line, a.adj() += vi.adj() / (LOG_TEN * a.val()))
      static inline double adjoint(const double adj, const double x, const double v) {

            (void)v;
            return adj / (stan::math::LOG_TEN * x);

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return 1.0 / (stan::math::LOG_TEN * x);

      }

};

}  // namespace chunked_functions
}  // namespace nico
