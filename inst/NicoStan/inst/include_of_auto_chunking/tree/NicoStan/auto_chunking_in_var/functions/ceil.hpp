#pragma once
//// ceil of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/ceil.hpp (value
//// std::ceil(x); Stan returns var(std::ceil(a.val())), a new var with no reverse into a, so the partial is 0), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct ceil_run_by_chunks {
      //// (cut ZP1: stock's ceil of a parameter is a leaf holding std::ceil of its value, with no node and no reverse)
      static constexpr bool has_no_partial = true;

      static inline double value(const double x) { return std::ceil(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)x;
            (void)value;
            return 0.0;

      }

};

}  // namespace chunked_functions
}  // namespace nico
