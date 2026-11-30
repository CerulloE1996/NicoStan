#pragma once
//// hypot of a pair (a column and a column, or a column and one number / one var), chunk by chunk: Stan's own scalar
//// maths of stan/math/rev/fun/hypot.hpp (value hypot(a, b) of the doubles, std::hypot; its reverse
//// a.adj() += vi.adj() * a / vi.val(), b.adj() += vi.adj() * b / vi.val(), the same in its var-number and number-var
//// forms), run by functions/elementwise_function_of_a_pair_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct hypot_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return std::hypot(a, b);

      }
      //// (cut PR2: stock rev/fun/hypot.hpp's own lines, a.adj() += vi.adj() * a.val() / vi.val(), and b's likewise)
      static inline double adjoint_of_a(const double adj, const double a, const double b, const double value) {

            (void)b;
            return adj * a / value;

      }
      static inline double adjoint_of_b(const double adj, const double a, const double b, const double value) {

            (void)a;
            return adj * b / value;

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)b;
            return a / value;

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)a;
            return b / value;

      }

};

}  // namespace chunked_functions
}  // namespace nico
