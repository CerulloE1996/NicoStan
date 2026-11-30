#pragma once
//// tanh of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/tanh.hpp (value
//// std::tanh(x); its reverse a.adj() += vi.adj_ / (a_cosh * a_cosh), a_cosh = std::cosh(a.val()), so the partial is
//// 1 / (a_cosh * a_cosh)), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct tanh_run_by_chunks {

      static inline double value(const double x) { return std::tanh(x); }
      //// (cut EW3: stock rev/fun/tanh.hpp's own lines, a_cosh = std::cosh(a.val()); a.adj() += vi.adj_ / (a_cosh * a_cosh))
      static inline double adjoint(const double adj, const double x, const double v) {

            (void)v;
            const double a_cosh = std::cosh(x);
            return adj / (a_cosh * a_cosh);

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            const double a_cosh = std::cosh(x);
            return 1.0 / (a_cosh * a_cosh);

      }

};

}  // namespace chunked_functions
}  // namespace nico
