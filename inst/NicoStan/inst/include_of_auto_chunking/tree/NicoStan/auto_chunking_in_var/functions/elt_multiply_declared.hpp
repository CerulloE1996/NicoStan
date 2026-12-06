#pragma once
//// (what stan/math/rev/fun/elt_multiply.hpp reads to run elt_multiply of a pair (a column and a column, or a column
////  and one number / one var) chunk by chunk: the pair route, declared in
////  functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp and defined in
////  functions/elementwise_function_of_a_pair_run_by_chunks.hpp, and the name's maths, defined HERE in full so the struct
////  is complete wherever the wiring is reached, as functions/operator_subtraction_declared.hpp)
//// elt_multiply of a pair: Stan's own maths of stan/math/rev/fun/elt_multiply.hpp. Its value: m1 * m2 elementwise
//// (stock line 63, arena_m1.val().cwiseProduct(arena_m2.val())); its reverse adds m2 * ret.adj into m1 and
//// m1 * ret.adj into m2 (stock lines 68-69, 79, 87), so the partial of a is b and of b is a.
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp>

namespace nico {
namespace chunked_functions {

struct elt_multiply_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return a * b;

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)a;
            (void)value;
            return b;

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)b;
            (void)value;
            return a;

      }
      static inline void value_chunk_vv(const double* const a,
                                        const double* const b,
                                        double* const out,
                                        const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = Eigen::Map<const Eigen::Array<double, -1, 1>>(a, n)
                  * Eigen::Map<const Eigen::Array<double, -1, 1>>(b, n);

      }
      static inline void value_chunk_vs(const double* const a,
                                        const double b,
                                        double* const out,
                                        const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = Eigen::Map<const Eigen::Array<double, -1, 1>>(a, n) * b;

      }
      static inline void value_chunk_sv(const double a,
                                        const double* const b,
                                        double* const out,
                                        const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = a * Eigen::Map<const Eigen::Array<double, -1, 1>>(b, n);

      }
      static inline void adjoint_a_chunk_vv(const double* const r,
                                            const double* const a,
                                            const double* const b,
                                            const double* const val,
                                            double* const dst,
                                            const long n,
                                            const bool assigned) {

            (void)a;
            (void)val;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> b_arr(b, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(dst, n);
            if (assigned) {
                  g_arr = r_arr * b_arr;
            } else {
                  g_arr += r_arr * b_arr;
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
            (void)val;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(dst, n);
            if (assigned) {
                  g_arr = r_arr * b;
            } else {
                  g_arr += r_arr * b;
            }

      }
      static inline void adjoint_b_chunk_vv(const double* const r,
                                            const double* const a,
                                            const double* const b,
                                            const double* const val,
                                            double* const dst,
                                            const long n,
                                            const bool assigned) {

            (void)b;
            (void)val;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(a, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(dst, n);
            if (assigned) {
                  g_arr = r_arr * a_arr;
            } else {
                  g_arr += r_arr * a_arr;
            }

      }
      static inline void adjoint_b_chunk_sv(const double* const r,
                                            const double a,
                                            const double* const b,
                                            const double* const val,
                                            double* const dst,
                                            const long n,
                                            const bool assigned) {

            (void)b;
            (void)val;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(dst, n);
            if (assigned) {
                  g_arr = r_arr * a;
            } else {
                  g_arr += r_arr * a;
            }

      }
      static inline double adjoint_scalar_a_chunk_sv(const double* const r,
                                                     const double a,
                                                     const double* const b,
                                                     const double* const val,
                                                     const long n) {

            (void)a;
            (void)val;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> b_arr(b, n);
            return (r_arr * b_arr).sum();

      }
      static inline double adjoint_scalar_b_chunk_vs(const double* const r,
                                                     const double* const a,
                                                     const double b,
                                                     const double* const val,
                                                     const long n) {

            (void)b;
            (void)val;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(a, n);
            return (r_arr * a_arr).sum();

      }

};

}  // namespace chunked_functions
}  // namespace nico
