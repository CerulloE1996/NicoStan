#pragma once
//// tanh of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/tanh.hpp (value
//// std::tanh(x); its reverse a.adj() += vi.adj_ / (a_cosh * a_cosh), a_cosh = std::cosh(a.val()), so the partial is
//// 1 / (a_cosh * a_cosh)), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct tanh_run_by_chunks {

      static inline double value(const double x) { return std::tanh(x); }
      //// (cut EW3: stock rev/fun/tanh.hpp's own lines, a_cosh = std::cosh(a.val()); a.adj() += vi.adj_ / (a_cosh * a_cosh))
      static inline double adjoint(const double adj, const double x, const double v) {

            (void)v;
            const double a_cosh = std::cosh(x);
            return adj / (a_cosh * a_cosh);

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            const double a_cosh = std::cosh(x);
            return 1.0 / (a_cosh * a_cosh);

      }
      static inline void value_chunk(const double* const x,
                                     double* const out,
                                     const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = Eigen::Map<const Eigen::Array<double, -1, 1>>(x, n).tanh();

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
                  g_arr = a_arr / x_arr.cosh().square();
            } else {
                  g_arr += a_arr / x_arr.cosh().square();
            }

      }

};

}  // namespace chunked_functions
}  // namespace nico
