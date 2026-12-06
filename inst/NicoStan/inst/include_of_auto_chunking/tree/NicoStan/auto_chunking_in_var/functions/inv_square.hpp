#pragma once
//// inv_square of a column of vars, chunk by chunk. Stan's container inv_square (stan/math/prim/fun/inv_square.hpp) is
//// inv(square(x)): one value per element, through Stan's own square (stan/math/rev/fun/square.hpp: value square(x),
//// reverse x.adj() += vi.adj() * 2.0 * x) and Stan's own inv (stan/math/rev/fun/inv.hpp: value inv(s) = 1 / s,
//// reverse s.adj() -= vi.adj() / square(s)). So the value is inv(square(x)) and the partial is the two reverses in
//// turn, -(1 / square(s)) * 2.0 * x with s = square(x); run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct inv_square_run_by_chunks {

      static inline double value(const double x) { return stan::math::inv(stan::math::square(x)); }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            const double s = stan::math::square(x);
            return (-1.0 / stan::math::square(s)) * 2.0 * x;

      }
      //// (cut EW2: stock's own two adjoint lines in turn: inv's s.adj() -= vi.adj() / square(s), from 0, then square's
      ////  x.adj() += s.adj() * 2.0 * x)
      static inline double adjoint(const double adj,
                                   const double x,
                                   const double value) {

            (void)value;
            const double s = stan::math::square(x);
            const double s_adj = -(adj / stan::math::square(s));
            return s_adj * 2.0 * x;

      }
      //// (cut EW2b: a var_value's stock lines, inv's denom = square(s) with s = x x, s.adj -= adj / denom, then
      ////  square's var_value line x.adj() += (2.0 * x.val().array() * vi.adj().array()))
      static inline double adjoint_of_a_var_value(const double adj,
                                                  const double x,
                                                  const double value) {

            (void)value;
            const double s = x * x;
            const double s_adj = -(adj / (s * s));
            return (2.0 * x) * s_adj;

      }

};

}  // namespace chunked_functions
}  // namespace nico
