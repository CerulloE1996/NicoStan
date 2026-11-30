#pragma once
//// bessel_second_kind of a pair (one int order v and a column of vars), chunk by chunk: Stan's own scalar maths of
//// stan/math/rev/fun/bessel_second_kind.hpp (bessel_second_kind(int v, const var& a): value bessel_second_kind(v, a)
//// of the double, Stan's own boost::math::cyl_neumann; its reverse a.adj() += vi.adj() * (v * value / a
//// - bessel_second_kind(v + 1, a))), run by functions/elementwise_function_of_a_pair_run_by_chunks.hpp. The order v
//// is an int in every var form of Stan's, so it reaches here only as one int (a number of the pair, read as a double
//// and turned back into the int it was); a std::vector<int> or an Eigen int column of orders is not an operand of
//// the pair, so those calls keep Stan's route.
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/prim/fun/bessel_second_kind.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct bessel_second_kind_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::bessel_second_kind(static_cast<int>(a), b);

      }
      //// (the order is an int: Stan has no partial of it, and the template never asks for it, since an int operand
      ////  has no vars; 0)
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

            const int v = static_cast<int>(a);
            return v * value / b - stan::math::bessel_second_kind(v + 1, b);

      }

};

}  // namespace chunked_functions
}  // namespace nico
