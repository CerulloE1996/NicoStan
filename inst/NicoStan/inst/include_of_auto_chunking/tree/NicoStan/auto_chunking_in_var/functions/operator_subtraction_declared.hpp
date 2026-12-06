#pragma once
//// (what stan/math/rev/core/operator_subtraction.hpp reads to run subtract chunk by chunk: the pair route, declared in
////  functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp, and the name's maths, defined HERE in full,
////  so the struct is complete wherever the wiring is reached (rev/core is reached early, e.g. from
////  prim/fun/inverse_spd.hpp inside <stan/math.hpp>; an incomplete struct there broke every build, coordinator 25 Nov))
//// subtract (operator-) of a pair: Stan's own scalar maths of stan/math/rev/core/operator_subtraction.hpp. Its value:
//// a - b (stock lines 39-62: a.val() - b.val()); its reverse adds +vi.adj() into a and -vi.adj() into b (stock lines
//// 42-43, 54, 61, 77-78, 98, 115, 125, 135, 150-151, 169-170), so the partial of a is 1 and of b is -1, with no NaN
//// case (stock adds the adjoint whatever the values).
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp>

namespace nico {
namespace chunked_functions {

struct operator_subtraction_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return a - b;

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)a;
            (void)b;
            (void)value;
            return 1.0;

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)a;
            (void)b;
            (void)value;
            return -1.0;

      }

};

}  // namespace chunked_functions
}  // namespace nico
