#pragma once
//// pow of a pair (a column and a column, a column and one number / one var, or one number / one var and a column),
//// chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/pow.hpp, its forms of a column of vars (the matrix
//// forms, which a column of vars takes; prim/fun/pow.hpp's container form takes numbers only): the value
//// std::pow(a, b) (Stan's scalar pow, prim/fun/pow.hpp; the matrix forms take Eigen's pow of the same numbers);
//// the reverse a.adj() += vi.adj() * vi.val() * b / a, b.adj() += vi.adj() * vi.val() * log(a), and both partials
//// 0 where a is 0 ("partials zero, avoids 0 & log(0)"). Stan's own special exponents of a number (0.5, 1, 2, -2, -1,
//// -0.5: sqrt, the base, square, inv_square, inv, inv_sqrt) are left to Stan's route by the entry, each of those
//// run by chunks in its own file. Run by functions/elementwise_function_of_a_pair_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct pow_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return std::pow(a, b);

      }
      //// (cut PR2: stock rev/fun/pow.hpp's own lines, nothing when the base is 0, else vi_mul = vi.adj() * vi.val(),
      ////  base.adj() += vi_mul * exponent / base, exponent.adj() += vi_mul * std::log(base))
      static inline double adjoint_of_a(const double adj, const double a, const double b, const double value) {

            if (a == 0.0) return 0.0;
            const double vi_mul = adj * value;
            return vi_mul * b / a;

      }
      static inline double adjoint_of_b(const double adj, const double a, const double b, const double value) {

            (void)b;
            if (a == 0.0) return 0.0;
            const double vi_mul = adj * value;
            return vi_mul * std::log(a);

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            if (a == 0.0) return 0.0;
            return value * b / a;

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)b;
            if (a == 0.0) return 0.0;
            return value * std::log(a);

      }
      static inline void value_chunk_vv(const double* const a,
                                        const double* const b,
                                        double* const out,
                                        const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = Eigen::pow(Eigen::Map<const Eigen::Array<double, -1, 1>>(a, n),
                             Eigen::Map<const Eigen::Array<double, -1, 1>>(b, n));

      }
      static inline void value_chunk_vs(const double* const a,
                                        const double b,
                                        double* const out,
                                        const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = Eigen::pow(Eigen::Map<const Eigen::Array<double, -1, 1>>(a, n), b);

      }
      static inline void value_chunk_sv(const double a,
                                        const double* const b,
                                        double* const out,
                                        const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = Eigen::pow(a, Eigen::Map<const Eigen::Array<double, -1, 1>>(b, n));

      }
      static inline void adjoint_a_chunk_vv(const double* const r,
                                            const double* const a,
                                            const double* const b,
                                            const double* const val,
                                            double* const dst,
                                            const long n,
                                            const bool assigned) {

            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(a, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> b_arr(b, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> v_arr(val, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(dst, n);
            if (assigned) {
                  g_arr = (a_arr == 0.0).select(0.0, (r_arr * v_arr) * b_arr / a_arr);
            } else {
                  g_arr += (a_arr == 0.0).select(0.0, (r_arr * v_arr) * b_arr / a_arr);
            }

      }
      static inline void adjoint_a_chunk_vs(const double* const r,
                                            const double* const a,
                                            const double b,
                                            const double* const val,
                                            double* const dst,
                                            const long n,
                                            const bool assigned) {

            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(a, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> v_arr(val, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(dst, n);
            if (assigned) {
                  g_arr = (a_arr == 0.0).select(0.0, (r_arr * v_arr) * b / a_arr);
            } else {
                  g_arr += (a_arr == 0.0).select(0.0, (r_arr * v_arr) * b / a_arr);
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
            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(a, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> v_arr(val, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(dst, n);
            if (assigned) {
                  g_arr = (a_arr == 0.0).select(0.0, (r_arr * v_arr) * a_arr.log());
            } else {
                  g_arr += (a_arr == 0.0).select(0.0, (r_arr * v_arr) * a_arr.log());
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
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(dst, n);
            if (a == 0.0) {
                  if (assigned) {
                        g_arr.setZero();
                  }
                  return;
            }
            const double la = std::log(a);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> v_arr(val, n);
            if (assigned) {
                  g_arr = (r_arr * v_arr) * la;
            } else {
                  g_arr += (r_arr * v_arr) * la;
            }

      }
      static inline double adjoint_scalar_a_chunk_sv(const double* const r,
                                                     const double a,
                                                     const double* const b,
                                                     const double* const val,
                                                     const long n) {

            if (a == 0.0) return 0.0;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> b_arr(b, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> v_arr(val, n);
            return ((r_arr * v_arr) * b_arr / a).sum();

      }
      static inline double adjoint_scalar_b_chunk_vs(const double* const r,
                                                     const double* const a,
                                                     const double b,
                                                     const double* const val,
                                                     const long n) {

            (void)b;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> r_arr(r, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(a, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> v_arr(val, n);
            return ((a_arr == 0.0).select(0.0, (r_arr * v_arr) * a_arr.log())).sum();

      }

};

}  // namespace chunked_functions
}  // namespace nico
