#pragma once
//// modified_bessel_second_kind of a pair (one int v and a column of vars), chunk by chunk: Stan's own scalar maths of
//// stan/math/rev/fun/modified_bessel_second_kind.hpp (value modified_bessel_second_kind(v, z) of
//// stan/math/prim/fun/modified_bessel_second_kind.hpp; its reverse z.adj() -= vi.adj() * (v *
//// modified_bessel_second_kind(v, z) / z + modified_bessel_second_kind(v - 1, z))), run by
//// functions/elementwise_function_of_a_pair_run_by_chunks.hpp. The int v reaches the template as one int (a
//// std::vector<int> or a column of ints is not an operand it takes, so those calls keep Stan's route).
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/prim/fun/modified_bessel_second_kind.hpp>

namespace nico {
namespace chunked_functions {

struct modified_bessel_second_kind_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::modified_bessel_second_kind(static_cast<int>(a), b);

      }
      //// (a is the int v: a partial of an int is never used, the template takes no partial of a number, so 0)
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)a;
            (void)b;
            (void)value;
            return 0.0;

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            const int v = static_cast<int>(a);
            return -(a * stan::math::modified_bessel_second_kind(v, b) / b
                     + stan::math::modified_bessel_second_kind(v - 1, b));

      }

};

}  // namespace chunked_functions
}  // namespace nico
