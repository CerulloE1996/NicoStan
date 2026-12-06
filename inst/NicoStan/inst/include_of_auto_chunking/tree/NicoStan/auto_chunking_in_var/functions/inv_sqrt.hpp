#pragma once
//// inv_sqrt of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/inv_sqrt.hpp (value
//// inv_sqrt(x); its reverse a.adj() -= 0.5 * vi.adj() / (x * sqrt(x)), so the partial is -0.5 / (x * sqrt(x))), run
//// by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct inv_sqrt_run_by_chunks {

      static inline double value(const double x) { return stan::math::inv_sqrt(x); }
      //// (cut EW3: stock rev/fun/inv_sqrt.hpp's own line, a.adj() -= 0.5 * vi.adj() / denom, denom = a.val() *
      ////  sqrt(a.val()), added as its negation)
      static inline double adjoint(const double adj, const double x, const double v) {

            (void)v;
            return -(0.5 * adj / (x * std::sqrt(x)));

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return -0.5 / (x * std::sqrt(x));

      }
      static inline void value_chunk(const double* const x,
                                     double* const out,
                                     const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = 1.0 / Eigen::Map<const Eigen::Array<double, -1, 1>>(x, n).sqrt();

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
                  g_arr = -(0.5 * a_arr / (x_arr * x_arr.sqrt()));
            } else {
                  g_arr += -(0.5 * a_arr / (x_arr * x_arr.sqrt()));
            }

      }

};

}  // namespace chunked_functions
}  // namespace nico
