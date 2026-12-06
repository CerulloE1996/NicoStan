#pragma once
//// (what stan/math/rev/fun/elt_divide.hpp reads to run elt_divide of a pair (a column and a column, or a column and
////  one number / one var) chunk by chunk: the pair route, declared in
////  functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp and defined in
////  functions/elementwise_function_of_a_pair_run_by_chunks.hpp, and the name's maths, defined HERE in full so the struct
////  is complete wherever the wiring is reached, as functions/operator_subtraction_declared.hpp)
//// elt_divide of a pair: Stan's own maths of stan/math/rev/fun/elt_divide.hpp. Its value: m1 / m2 elementwise (stock
//// line 64, arena_m1.val().array() / arena_m2.val().array()); its reverse adds ret.adj / m2 into m1 and
//// -ret.val * ret.adj / m2 into m2 (stock lines 68-71, 81, 89-90), so the partial of a is 1 / b and of b is
//// -value / b.
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp>

namespace nico {
namespace chunked_functions {

struct elt_divide_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return a / b;

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)a;
            (void)value;
            return 1.0 / b;

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)a;
            return -value / b;

      }
      static inline void value_chunk_vv(const double* const a,
                                        const double* const b,
                                        double* const out,
                                        const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = Eigen::Map<const Eigen::Array<double, -1, 1>>(a, n)
                  / Eigen::Map<const Eigen::Array<double, -1, 1>>(b, n);

      }
      static inline void value_chunk_vs(const double* const a,
                                        const double b,
                                        double* const out,
                                        const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = Eigen::Map<const Eigen::Array<double, -1, 1>>(a, n) / b;

      }
      static inline void value_chunk_sv(const double a,
                                        const double* const b,
                                        double* const out,
                                        const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = a / Eigen::Map<const Eigen::Array<double, -1, 1>>(b, n);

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
                  g_arr = r_arr / b_arr;
            } else {
                  g_arr += r_arr / b_arr;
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
            const double inv_b = 1.0 / b;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(dst, n);
            if (assigned) {
                  g_arr = r_arr * inv_b;
            } else {
                  g_arr += r_arr * inv_b;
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
            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> b_arr(b, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> v_arr(val, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(dst, n);
            if (assigned) {
                  g_arr = r_arr * (-v_arr / b_arr);
            } else {
                  g_arr += r_arr * (-v_arr / b_arr);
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
            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> b_arr(b, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> v_arr(val, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(dst, n);
            if (assigned) {
                  g_arr = r_arr * (-v_arr / b_arr);
            } else {
                  g_arr += r_arr * (-v_arr / b_arr);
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
            return (r_arr / b_arr).sum();

      }
      static inline double adjoint_scalar_b_chunk_vs(const double* const r,
                                                     const double* const a,
                                                     const double b,
                                                     const double* const val,
                                                     const long n) {

            (void)a;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> v_arr(val, n);
            return (r_arr * (-v_arr / b)).sum();

      }

};

//// (agent 100, 25 Nov) elt_divide of one number or one var over a column (stan/math/prim/fun/elt_divide.hpp, the
//// (Scal, Mat) overload, stock body (s / m.array()).matrix()): each element is Stan's own operator/ of
//// stan/math/rev/core/operator_division.hpp, so its value is a / b and its partials are exactly that file's:
//// var / var adds vi.adj() / divisor.val() into a and -vi.adj() * dividend.val() / (divisor.val() * divisor.val())
//// into b (lines 61-66); var / number adds vi.adj() / divisor (line 90); number / var adds
//// -vi.adj() * dividend / (divisor.val() * divisor.val()) (line 109). So the partial of a is 1 / b and of b is
//// -a / (b * b).
struct elt_divide_of_a_number_over_a_column_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return a / b;

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)a;
            (void)value;
            return 1.0 / b;

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            return -a / (b * b);

      }
      static inline void value_chunk_vv(const double* const a,
                                        const double* const b,
                                        double* const out,
                                        const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = Eigen::Map<const Eigen::Array<double, -1, 1>>(a, n)
                  / Eigen::Map<const Eigen::Array<double, -1, 1>>(b, n);

      }
      static inline void value_chunk_vs(const double* const a,
                                        const double b,
                                        double* const out,
                                        const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = Eigen::Map<const Eigen::Array<double, -1, 1>>(a, n) / b;

      }
      static inline void value_chunk_sv(const double a,
                                        const double* const b,
                                        double* const out,
                                        const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = a / Eigen::Map<const Eigen::Array<double, -1, 1>>(b, n);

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
                  g_arr = r_arr / b_arr;
            } else {
                  g_arr += r_arr / b_arr;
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
            const double inv_b = 1.0 / b;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(dst, n);
            if (assigned) {
                  g_arr = r_arr * inv_b;
            } else {
                  g_arr += r_arr * inv_b;
            }

      }
      static inline void adjoint_b_chunk_vv(const double* const r,
                                            const double* const a,
                                            const double* const b,
                                            const double* const val,
                                            double* const dst,
                                            const long n,
                                            const bool assigned) {

            (void)val;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(a, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> b_arr(b, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(dst, n);
            if (assigned) {
                  g_arr = r_arr * (-a_arr / (b_arr * b_arr));
            } else {
                  g_arr += r_arr * (-a_arr / (b_arr * b_arr));
            }

      }
      static inline void adjoint_b_chunk_sv(const double* const r,
                                            const double a,
                                            const double* const b,
                                            const double* const val,
                                            double* const dst,
                                            const long n,
                                            const bool assigned) {

            (void)val;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> b_arr(b, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(dst, n);
            if (assigned) {
                  g_arr = r_arr * (-a / (b_arr * b_arr));
            } else {
                  g_arr += r_arr * (-a / (b_arr * b_arr));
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
            return (r_arr / b_arr).sum();

      }
      static inline double adjoint_scalar_b_chunk_vs(const double* const r,
                                                     const double* const a,
                                                     const double b,
                                                     const double* const val,
                                                     const long n) {

            (void)val;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(a, n);
            return (r_arr * (-a_arr / (b * b))).sum();

      }

};

}  // namespace chunked_functions
}  // namespace nico
