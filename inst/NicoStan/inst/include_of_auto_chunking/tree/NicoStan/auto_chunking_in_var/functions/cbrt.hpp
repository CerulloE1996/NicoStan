#pragma once
//// cbrt of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/cbrt.hpp (value cbrt(x),
//// which is std::cbrt (cbrt_fun of stan/math/prim/fun/cbrt.hpp); its reverse a.adj() += vi.adj() / (3.0 * vi.val() *
//// vi.val()), so the partial is 1 / (3.0 * value * value)), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct cbrt_run_by_chunks {

      static inline double value(const double x) { return std::cbrt(x); }
      //// (cut EW3: stock rev/fun/cbrt.hpp's own line, a.adj() += vi.adj() / (3.0 * vi.val() * vi.val()))
      static inline double adjoint(const double adj, const double x, const double v) {

            (void)x;
            return adj / (3.0 * v * v);

      }
      //// (cut EW4: stock's var_value arm, rev/fun/cbrt.hpp :54, a.adj().array() += vi.adj().array() / (3.0 *
      ////  vi.val().array().square()): the square first, then 3.0 times it)
      static inline double adjoint_of_a_var_value(const double adj, const double x, const double v) {

            (void)x;
            return adj / (3.0 * (v * v));

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)x;
            return 1.0 / (3.0 * value * value);

      }

};

}  // namespace chunked_functions
}  // namespace nico
