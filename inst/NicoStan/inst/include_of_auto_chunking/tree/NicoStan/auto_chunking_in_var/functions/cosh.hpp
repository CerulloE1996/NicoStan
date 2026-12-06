#pragma once
//// cosh of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/cosh.hpp (value
//// std::cosh(x); its reverse a.adj() += vi.adj() * std::sinh(a.val()), so the partial is std::sinh(x)), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct cosh_run_by_chunks {

      static inline double value(const double x) { return std::cosh(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return std::sinh(x);

      }
      static inline void value_chunk(const double* const x,
                                     double* const out,
                                     const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = Eigen::Map<const Eigen::Array<double, -1, 1>>(x, n).cosh();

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
                  g_arr = a_arr * x_arr.sinh();
            } else {
                  g_arr += a_arr * x_arr.sinh();
            }

      }

};

}  // namespace chunked_functions
}  // namespace nico
