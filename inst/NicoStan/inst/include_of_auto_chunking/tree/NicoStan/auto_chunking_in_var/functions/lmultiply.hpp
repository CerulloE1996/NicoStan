#pragma once
//// lmultiply of a pair (a column and a column, or a column and one number / one var), chunk by chunk: Stan's own
//// scalar maths of stan/math/rev/fun/lmultiply.hpp (value lmultiply(a, b) of stan/math/prim/fun/lmultiply.hpp, 0 when
//// a and b are 0, else a * log(b); its reverse a.adj() += vi.adj() * log(b), b.adj() += vi.adj() * a / b; the form
//// lmultiply(1.0, var b) returns log(b), whose partial 1 / b is the same a / b), run by
//// functions/elementwise_function_of_a_pair_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/prim/fun/lmultiply.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct lmultiply_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::lmultiply(a, b);

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)a;
            (void)value;
            return std::log(b);

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            return a / b;

      }
      //// (cut EP1: stock's own adjoint lines, lmultiply_vv_vari: a += adj_ * log(b), b += adj_ * a / b)
      static inline double adjoint_of_a(const double adj,
                                        const double a,
                                        const double b,
                                        const double value) {

            (void)a;
            (void)value;
            return adj * std::log(b);

      }
      static inline double adjoint_of_b(const double adj,
                                        const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            return adj * a / b;

      }
      //// (cut EP1: with a var_value matrix a, or a matrix of numbers a, and one stan::math::var b, stock adds the sum of
      ////  adj * a, divided by b, once; the route reads this flag)
      static constexpr bool b_of_one_var_divides_the_sum = true;

};

}  // namespace chunked_functions
}  // namespace nico
