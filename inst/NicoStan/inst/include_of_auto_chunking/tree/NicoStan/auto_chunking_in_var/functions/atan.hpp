#pragma once
//// atan of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/atan.hpp (value
//// std::atan(x); its reverse x.adj() += vi.adj() / (1.0 + (x * x)), so the partial is 1 / (1.0 + (x * x))), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct atan_run_by_chunks {

      static inline double value(const double x) { return std::atan(x); }
      //// (cut EW3: stock rev/fun/atan.hpp's own line, x.adj() += vi.adj() / (1.0 + (x.val() * x.val())))
      static inline double adjoint(const double adj, const double x, const double v) {

            (void)v;
            return adj / (1.0 + (x * x));

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return 1.0 / (1.0 + (x * x));

      }

};

}  // namespace chunked_functions
}  // namespace nico
