#pragma once
//// inv of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/inv.hpp (value inv(x),
//// which is 1.0 / x (inv_fun of stan/math/prim/fun/inv.hpp); its reverse a.adj() -= vi.adj() / square(a.val()), so
//// the partial is -1 / stan::math::square(x)), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/square.hpp>

namespace nico {
namespace chunked_functions {

struct inv_run_by_chunks {

      static inline double value(const double x) { return 1.0 / x; }
      //// (cut EW3: stock rev/fun/inv.hpp's own line, a.adj() -= vi.adj() / denom, denom = square(a.val()), added as its
      ////  negation)
      static inline double adjoint(const double adj, const double x, const double v) {

            (void)v;
            return -(adj / stan::math::square(x));

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return -1.0 / stan::math::square(x);

      }
      static inline void value_chunk(const double* const x,
                                     double* const out,
                                     const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = 1.0 / Eigen::Map<const Eigen::Array<double, -1, 1>>(x, n);

      }
      static inline void adjoint_chunk(const double* const adj,
                                       const double* const x,
                                       const double* const val,
                                       double* const dst,
                                       const long n,
                                       const bool assigned) {

            (void)val;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(adj, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> x_arr(x, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(dst, n);
            if (assigned) {
                  g_arr = -(a_arr / x_arr.square());
            } else {
                  g_arr += -(a_arr / x_arr.square());
            }

      }

};

}  // namespace chunked_functions
}  // namespace nico
