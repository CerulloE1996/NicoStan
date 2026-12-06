#pragma once
//// (what stan/math/rev/core/operator_subtraction.hpp reads to run subtract chunk by chunk: the pair route, declared in
////  functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp, and the name's maths, defined HERE in full,
////  so the struct is complete wherever the wiring is reached (rev/core is reached early, e.g. from
////  prim/fun/inverse_spd.hpp inside <stan/math.hpp>; an incomplete struct there broke every build, coordinator 25 Nov))
//// subtract (operator-) of a pair: Stan's own scalar maths of stan/math/rev/core/operator_subtraction.hpp. Its value:
//// a - b (stock lines 39-62: a.val() - b.val()); its reverse adds +vi.adj() into a and -vi.adj() into b (stock lines
//// 42-43, 54, 61, 77-78, 98, 115, 125, 135, 150-151, 169-170), so the partial of a is 1 and of b is -1, with no NaN
//// case (stock adds the adjoint whatever the values).
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp>

namespace nico {
namespace chunked_functions {

struct operator_subtraction_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return a - b;

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)a;
            (void)b;
            (void)value;
            return 1.0;

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)a;
            (void)b;
            (void)value;
            return -1.0;

      }
      static inline void value_chunk_vv(const double* const a,
                                        const double* const b,
                                        double* const out,
                                        const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = Eigen::Map<const Eigen::Array<double, -1, 1>>(a, n)
                  - Eigen::Map<const Eigen::Array<double, -1, 1>>(b, n);

      }
      static inline void value_chunk_vs(const double* const a,
                                        const double b,
                                        double* const out,
                                        const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = Eigen::Map<const Eigen::Array<double, -1, 1>>(a, n) - b;

      }
      static inline void value_chunk_sv(const double a,
                                        const double* const b,
                                        double* const out,
                                        const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = a - Eigen::Map<const Eigen::Array<double, -1, 1>>(b, n);

      }
      static inline void adjoint_a_chunk_vv(const double* const r,
                                            const double* const a,
                                            const double* const b,
                                            const double* const val,
                                            double* const dst,
                                            const long n,
                                            const bool assigned) {

            (void)a;
            (void)b;
            (void)val;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(dst, n);
            if (assigned) {
                  g_arr = r_arr;
            } else {
                  g_arr += r_arr;
            }

      }
      static inline void adjoint_a_chunk_vs(const double* const r,
                                            const double* const a,
                                            const double b,
                                            const double* const val,
                                            double* const dst,
                                            const long n,
                                            const bool assigned) {

            (void)a;
            (void)b;
            (void)val;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(dst, n);
            if (assigned) {
                  g_arr = r_arr;
            } else {
                  g_arr += r_arr;
            }

      }
      static inline void adjoint_b_chunk_vv(const double* const r,
                                            const double* const a,
                                            const double* const b,
                                            const double* const val,
                                            double* const dst,
                                            const long n,
                                            const bool assigned) {

            (void)a;
            (void)b;
            (void)val;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(dst, n);
            if (assigned) {
                  g_arr = -r_arr;
            } else {
                  g_arr -= r_arr;
            }

      }
      static inline void adjoint_b_chunk_sv(const double* const r,
                                            const double a,
                                            const double* const b,
                                            const double* const val,
                                            double* const dst,
                                            const long n,
                                            const bool assigned) {

            (void)a;
            (void)b;
            (void)val;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(dst, n);
            if (assigned) {
                  g_arr = -r_arr;
            } else {
                  g_arr -= r_arr;
            }

      }
      static inline double adjoint_scalar_a_chunk_sv(const double* const r,
                                                     const double a,
                                                     const double* const b,
                                                     const double* const val,
                                                     const long n) {

            (void)a;
            (void)b;
            (void)val;
            return Eigen::Map<const Eigen::Array<double, -1, 1>>(r, n).sum();

      }
      static inline double adjoint_scalar_b_chunk_vs(const double* const r,
                                                     const double* const a,
                                                     const double b,
                                                     const double* const val,
                                                     const long n) {

            (void)a;
            (void)b;
            (void)val;
            return -Eigen::Map<const Eigen::Array<double, -1, 1>>(r, n).sum();

      }

};

}  // namespace chunked_functions
}  // namespace nico
