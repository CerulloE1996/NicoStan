#pragma once
//// lambert_w0 and lambert_wm1 of a column of vars, chunk by chunk: Stan's own scalar maths of
//// stan/math/rev/fun/lambert_w.hpp (values lambert_w0(x) and lambert_wm1(x); each reverse a.adj() += vi.adj() /
//// (x + exp(vi.val())), so each partial is 1 / (x + exp(value))), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct lambert_w0_run_by_chunks {

      static inline double value(const double x) { return stan::math::lambert_w0(x); }
      //// (cut EW3: stock rev/fun/lambert_w.hpp's own line, a.adj() += vi.adj() / (a.val() + exp(vi.val())))
      static inline double adjoint(const double adj, const double x, const double v) {

            return adj / (x + std::exp(v));

      }
      static inline double partial(const double x,
                                   const double value) {

            return 1.0 / (x + std::exp(value));

      }

};

struct lambert_wm1_run_by_chunks {

      static inline double value(const double x) { return stan::math::lambert_wm1(x); }
      //// (cut EW3: stock rev/fun/lambert_w.hpp's own line, a.adj() += vi.adj() / (a.val() + exp(vi.val())))
      static inline double adjoint(const double adj, const double x, const double v) {

            return adj / (x + std::exp(v));

      }
      static inline double partial(const double x,
                                   const double value) {

            return 1.0 / (x + std::exp(value));

      }

};

}  // namespace chunked_functions
}  // namespace nico
