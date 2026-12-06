#pragma once
//// (what stan/math/rev/core/operator_addition.hpp reads to run add of a pair chunk by chunk, agent 056 of the one
////  worker, 25 Nov 2026. Its maths struct and its one call are here, complete, because add is reached from inside
////  Stan's own headers before the include list of the one worker is read: an incomplete struct there stops every build,
////  as operator_subtraction's did at 21:00, agent 007. The chunk loop is functions/elementwise_function_of_a_pair_run_by_chunks.hpp)
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp>
#include <stan/math/prim/err/check_matching_dims.hpp>

namespace nico {
namespace chunked_functions {

//// (Stan's own maths of stan/math/rev/core/operator_addition.hpp: the value a + b, arena_a.val() + arena_b.val();
////  a partial of 1 for each operand, its reverse adds ret.adj() into each)
struct operator_addition_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return a + b;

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
            return 1.0;

      }
      static inline void value_chunk_vv(const double* const a,
                                        const double* const b,
                                        double* const out,
                                        const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = Eigen::Map<const Eigen::Array<double, -1, 1>>(a, n)
                  + Eigen::Map<const Eigen::Array<double, -1, 1>>(b, n);

      }
      static inline void value_chunk_vs(const double* const a,
                                        const double b,
                                        double* const out,
                                        const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = Eigen::Map<const Eigen::Array<double, -1, 1>>(a, n) + b;

      }
      static inline void value_chunk_sv(const double a,
                                        const double* const b,
                                        double* const out,
                                        const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = a + Eigen::Map<const Eigen::Array<double, -1, 1>>(b, n);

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
                  g_arr = r_arr;
            } else {
                  g_arr += r_arr;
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
                  g_arr = r_arr;
            } else {
                  g_arr += r_arr;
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
            return Eigen::Map<const Eigen::Array<double, -1, 1>>(r, n).sum();

      }

};

//// (a and b: a column of vars and a column, or a column and one number / one var; the sizes checked as stock's
////  check_matching_dims("add", "a", a, "b", b) when both are columns)
template <typename A, typename B>
inline result_of_a_pair_t<A, B> operator_addition_by_chunks(const A& a,
                                                            const B& b) {

      if constexpr (stan::is_eigen_col_vector<A>::value && stan::is_eigen_col_vector<B>::value) {
            stan::math::check_matching_dims("add", "a", a, "b", b);
      }
      return elementwise_of_a_pair_by_chunks<operator_addition_run_by_chunks, result_of_a_pair_t<A, B>>(a, b);

}

}  // namespace chunked_functions
}  // namespace nico
