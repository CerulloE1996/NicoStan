#pragma once
//// ldexp of a pair (a column of vars and one int), chunk by chunk: Stan's own scalar maths of
//// stan/math/rev/fun/ldexp.hpp (value ldexp(a, b) = std::ldexp, stan/math/prim/fun/ldexp.hpp; its reverse
//// a.adj() += ldexp(vi.adj(), b), so the partial of a is ldexp(1.0, b), the same scaling by 2^b), run by
//// functions/elementwise_function_of_a_pair_run_by_chunks.hpp. The int b reaches the template as one int (a
//// std::vector<int> or a column of ints is not an operand it takes, so those calls keep Stan's route).
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/prim/fun/ldexp.hpp>

namespace nico {
namespace chunked_functions {

struct ldexp_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::ldexp(a, static_cast<int>(b));

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)a;
            (void)value;
            return stan::math::ldexp(1.0, static_cast<int>(b));

      }
      //// (b is an int: a partial of an int is never used, the template takes no partial of a number, so 0)
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)a;
            (void)b;
            (void)value;
            return 0.0;

      }

};

}  // namespace chunked_functions
}  // namespace nico
