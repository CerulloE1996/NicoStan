#pragma once
//// step of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/step.hpp (value
//// a.vi_->val_ < 0.0 ? 0.0 : 1.0, Stan's own step of the double; a new vari with no reverse, so nothing is added to
//// a.adj() and the partial is 0), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct step_run_by_chunks {
      //// (cut ZP1: stock's step of a parameter is a new vari holding 0 or 1, whose chain adds nothing)
      static constexpr bool has_no_partial = true;

      static inline double value(const double x) { return stan::math::step(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)x;
            (void)value;
            return 0.0;

      }

};

}  // namespace chunked_functions
}  // namespace nico
