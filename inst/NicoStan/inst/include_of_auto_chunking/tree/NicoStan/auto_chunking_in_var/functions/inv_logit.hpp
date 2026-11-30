#pragma once
//// inv_logit of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/inv_logit.hpp (value
//// inv_logit(x); its reverse a.adj() += vi.adj() * vi.val() * (1 - vi.val()), so the partial is
//// value * (1 - value)), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct inv_logit_run_by_chunks {

      static inline double value(const double x) { return stan::math::inv_logit(x); }
      //// (cut EW3: stock rev/fun/inv_logit.hpp's own line, a.adj() += vi.adj() * vi.val() * (1.0 - vi.val()))
      static inline double adjoint(const double adj, const double x, const double v) {

            (void)x;
            return adj * v * (1.0 - v);

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)x;
            return value * (1.0 - value);

      }

};

}  // namespace chunked_functions
}  // namespace nico
