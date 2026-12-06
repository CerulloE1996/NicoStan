#pragma once
//// sin of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/sin.hpp (value std::sin(x);
//// its reverse a.adj() += vi.adj() * std::cos(a.val()), so the partial is std::cos(x)), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct sin_run_by_chunks {

      static inline double value(const double x) { return std::sin(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return std::cos(x);

      }
      static inline void value_chunk(const double* const x,
                                     double* const out,
                                     const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = Eigen::Map<const Eigen::Array<double, -1, 1>>(x, n).sin();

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
                  g_arr = a_arr * x_arr.cos();
            } else {
                  g_arr += a_arr * x_arr.cos();
            }

      }

};

}  // namespace chunked_functions
}  // namespace nico
