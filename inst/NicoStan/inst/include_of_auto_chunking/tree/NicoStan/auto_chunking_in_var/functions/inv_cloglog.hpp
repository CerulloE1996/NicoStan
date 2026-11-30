#pragma once
//// inv_cloglog of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/inv_cloglog.hpp (value
//// inv_cloglog(x) = 1 - exp(-exp(x)); its reverse a.adj() += vi.adj() * exp(x - exp(x)), so the partial is
//// exp(x - exp(x))), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct inv_cloglog_run_by_chunks {

      static inline double value(const double x) { return stan::math::inv_cloglog(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return std::exp(x - std::exp(x));

      }

};

}  // namespace chunked_functions
}  // namespace nico
