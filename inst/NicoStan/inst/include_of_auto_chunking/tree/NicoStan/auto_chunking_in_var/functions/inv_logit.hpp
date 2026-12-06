#pragma once
//// inv_logit of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/inv_logit.hpp (value
//// inv_logit(x); its reverse a.adj() += vi.adj() * vi.val() * (1 - vi.val()), so the partial is
//// value * (1 - value)), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct inv_logit_run_by_chunks {

      static inline double value(const double x) { return stan::math::inv_logit(x); }
      //// (cut EW3: stock rev/fun/inv_logit.hpp's own line, a.adj() += vi.adj() * vi.val() * (1.0 - vi.val()))
      static inline double adjoint(const double adj, const double x, const double v) {

            (void)x;
            return adj * v * (1.0 - v);

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)x;
            return value * (1.0 - value);

      }
      static inline void value_chunk(const double* const x,
                                     double* const out,
                                     const long n) {

            const Eigen::Map<const Eigen::Array<double, -1, 1>> x_arr(x, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> out_arr(out, n);
            out_arr = (-x_arr.abs()).exp();
            out_arr = (x_arr >= 0.0).select(1.0, out_arr) / (1.0 + out_arr);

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
                  g_arr = a_arr * v_arr * (1.0 - v_arr);
            } else {
                  g_arr += a_arr * v_arr * (1.0 - v_arr);
            }

      }

};

}  // namespace chunked_functions
}  // namespace nico
