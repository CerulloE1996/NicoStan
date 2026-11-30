#pragma once
//// acos of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/acos.hpp (value
//// std::acos(x); its reverse x.adj() -= vi.adj() / std::sqrt(1.0 - (x * x)), so the partial is
//// -1 / std::sqrt(1.0 - (x * x))), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct acos_run_by_chunks {

      static inline double value(const double x) { return std::acos(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return -1.0 / std::sqrt(1.0 - (x * x));

      }
      //// (cut EW2: stock's own adjoint line, x.adj() -= vi.adj() / std::sqrt(1.0 - (x.val() * x.val())))
      static inline double adjoint(const double adj,
                                   const double x,
                                   const double value) {

            (void)value;
            return -(adj / std::sqrt(1.0 - (x * x)));

      }

};

}  // namespace chunked_functions
}  // namespace nico
