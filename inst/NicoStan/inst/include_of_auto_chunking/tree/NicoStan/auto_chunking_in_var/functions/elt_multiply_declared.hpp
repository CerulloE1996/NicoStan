#pragma once
//// (what stan/math/rev/fun/elt_multiply.hpp reads to run elt_multiply of a pair (a column and a column, or a column
////  and one number / one var) chunk by chunk: the pair route, declared in
////  functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp and defined in
////  functions/elementwise_function_of_a_pair_run_by_chunks.hpp, and the name's maths, defined HERE in full so the struct
////  is complete wherever the wiring is reached, as functions/operator_subtraction_declared.hpp)
//// elt_multiply of a pair: Stan's own maths of stan/math/rev/fun/elt_multiply.hpp. Its value: m1 * m2 elementwise
//// (stock line 63, arena_m1.val().cwiseProduct(arena_m2.val())); its reverse adds m2 * ret.adj into m1 and
//// m1 * ret.adj into m2 (stock lines 68-69, 79, 87), so the partial of a is b and of b is a.
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp>

namespace nico {
namespace chunked_functions {

struct elt_multiply_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return a * b;

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)a;
            (void)value;
            return b;

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)b;
            (void)value;
            return a;

      }

};

}  // namespace chunked_functions
}  // namespace nico
