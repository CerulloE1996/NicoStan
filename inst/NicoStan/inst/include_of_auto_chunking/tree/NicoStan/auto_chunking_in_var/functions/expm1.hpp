#pragma once
//// expm1 of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/expm1.hpp (value
//// expm1(x), which is std::expm1 (expm1_fun of stan/math/prim/fun/expm1.hpp); its reverse a.adj() += vi.adj() *
//// (vi.val() + 1.0), so the partial is value + 1.0), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct expm1_run_by_chunks {

      static inline double value(const double x) { return std::expm1(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)x;
            return value + 1.0;

      }
      static inline void value_chunk(const double* const x,
                                     double* const out,
                                     const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = Eigen::Map<const Eigen::Array<double, -1, 1>>(x, n).expm1();

      }
      static inline void adjoint_chunk(const double* const adj,
                                       const double* const x,
                                       const double* const val,
                                       double* const dst,
                                       const long n,
                                       const bool assigned) {

            (void)x;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(adj, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> v_arr(val, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(dst, n);
            if (assigned) {
                  g_arr = a_arr * (v_arr + 1.0);
            } else {
                  g_arr += a_arr * (v_arr + 1.0);
            }

      }

};

}  // namespace chunked_functions
}  // namespace nico
