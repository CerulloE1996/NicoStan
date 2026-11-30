#pragma once
//// log2 of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/log2.hpp (value
//// std::log2(x), as Stan's log2_fun uses std::log2 for a double; its reverse a.adj() += vi.adj() / (LOG_TWO * x), so
//// the partial is 1 / (LOG_TWO * x)), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct log2_run_by_chunks {

      static inline double value(const double x) { return std::log2(x); }
      //// (cut EW3: stock rev/fun/log2.hpp's own line, a.adj() += vi.adj() / (LOG_TWO * a.val()))
      static inline double adjoint(const double adj, const double x, const double v) {

            (void)v;
            return adj / (stan::math::LOG_TWO * x);

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return 1.0 / (stan::math::LOG_TWO * x);

      }

};

}  // namespace chunked_functions
}  // namespace nico
