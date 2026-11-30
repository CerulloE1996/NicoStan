#pragma once
//// exp2 of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/exp2.hpp (value
//// std::exp2(x); its reverse a.adj() += vi.adj() * vi.val() * LOG_TWO, so the partial is value * LOG_TWO), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct exp2_run_by_chunks {

      static inline double value(const double x) { return std::exp2(x); }
      //// (cut EW3: stock rev/fun/exp2.hpp's own line, a.adj() += vi.adj() * vi.val() * LOG_TWO)
      static inline double adjoint(const double adj, const double x, const double v) {

            (void)x;
            return adj * v * stan::math::LOG_TWO;

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)x;
            return value * stan::math::LOG_TWO;

      }

};

}  // namespace chunked_functions
}  // namespace nico
