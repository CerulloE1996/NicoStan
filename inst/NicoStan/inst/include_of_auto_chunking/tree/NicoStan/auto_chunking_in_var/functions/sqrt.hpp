#pragma once
//// sqrt of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/sqrt.hpp (value
//// std::sqrt(x); its reverse a.adj() += vi.adj() / (2.0 * vi.val()) when vi.val() != 0.0 and nothing otherwise, so
//// the partial is 1 / (2.0 * value), or 0 where the value is 0), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct sqrt_run_by_chunks {

      static inline double value(const double x) { return std::sqrt(x); }
      //// (cut EW3: stock rev/fun/sqrt.hpp's own line, when vi.val() != 0.0, a.adj() += vi.adj() / (2.0 * vi.val()))
      static inline double adjoint(const double adj, const double x, const double v) {

            (void)x;
            if (v != 0.0) {
                  return adj / (2.0 * v);
            }
            return 0.0;

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)x;
            if (value != 0.0) {
                  return 1.0 / (2.0 * value);
            }
            return 0.0;

      }
      static inline void value_chunk(const double* const x,
                                     double* const out,
                                     const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = Eigen::Map<const Eigen::Array<double, -1, 1>>(x, n).sqrt();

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
                  g_arr = (v_arr != 0.0).select(a_arr / (2.0 * v_arr), 0.0);
            } else {
                  g_arr += (v_arr != 0.0).select(a_arr / (2.0 * v_arr), 0.0);
            }

      }

};

}  // namespace chunked_functions
}  // namespace nico
