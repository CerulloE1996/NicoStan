#pragma once
//// sinh of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/sinh.hpp (value
//// std::sinh(x); its reverse a.adj() += vi.adj() * std::cosh(a.val()), so the partial is std::cosh(x)), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct sinh_run_by_chunks {

      static inline double value(const double x) { return std::sinh(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return std::cosh(x);

      }

};

}  // namespace chunked_functions
}  // namespace nico
