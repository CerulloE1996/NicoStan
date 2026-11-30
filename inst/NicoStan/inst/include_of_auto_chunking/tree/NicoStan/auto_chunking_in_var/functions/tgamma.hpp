#pragma once
//// tgamma of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/tgamma.hpp (value
//// tgamma(a.val()), Stan's own double tgamma with its check; its reverse a.adj() += vi.adj() * vi.val() *
//// digamma(a.val()), so the partial is value * digamma(x)), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct tgamma_run_by_chunks {

      static inline double value(const double x) { return stan::math::tgamma(x); }
      //// (cut EW3: stock rev/fun/tgamma.hpp's own line, a.adj() += vi.adj() * vi.val() * digamma(a.val()))
      static inline double adjoint(const double adj, const double x, const double v) {

            return adj * v * stan::math::digamma(x);

      }
      static inline double partial(const double x,
                                   const double value) {

            return value * stan::math::digamma(x);

      }

};

}  // namespace chunked_functions
}  // namespace nico
