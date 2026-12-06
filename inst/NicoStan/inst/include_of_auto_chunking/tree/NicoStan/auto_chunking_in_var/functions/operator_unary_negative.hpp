#pragma once
//// operator- of a var_value matrix, chunk by chunk: Stan's own maths of stan/math/rev/core/operator_unary_negative.hpp
//// (value -a.val(); its reverse a.adj().coeffRef(i, j) -= vi.adj().coeff(i, j), so the partial is -1, the adjoints
//// added in stock's column-major order), run by functions/elementwise_function_run_by_chunks.hpp (the same route as
//// functions/Phi.hpp and functions/abs.hpp)
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

struct operator_unary_negative_run_by_chunks {

      static inline double value(const double x) { return -x; }
      static inline double partial(const double x,
                                   const double value) {

            (void)x;
            (void)value;
            return -1.0;

      }

};

}  // namespace chunked_functions
}  // namespace nico
