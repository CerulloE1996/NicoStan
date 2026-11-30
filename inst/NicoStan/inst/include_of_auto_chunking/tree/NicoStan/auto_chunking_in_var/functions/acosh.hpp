#pragma once
//// acosh of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/acosh.hpp (value
//// stan::math::acosh(x), with its check that x >= 1; its reverse x.adj() += vi.adj() / std::sqrt(x * x - 1.0), so
//// the partial is 1 / std::sqrt(x * x - 1.0)), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/acosh.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct acosh_run_by_chunks {

      static inline double value(const double x) { return stan::math::acosh(x); }
      //// (cut EW3: stock rev/fun/acosh.hpp's own line, x.adj() += vi.adj() / std::sqrt(x.val() * x.val() - 1.0))
      static inline double adjoint(const double adj, const double x, const double v) {

            (void)v;
            return adj / std::sqrt(x * x - 1.0);

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return 1.0 / std::sqrt(x * x - 1.0);

      }

};

}  // namespace chunked_functions
}  // namespace nico
