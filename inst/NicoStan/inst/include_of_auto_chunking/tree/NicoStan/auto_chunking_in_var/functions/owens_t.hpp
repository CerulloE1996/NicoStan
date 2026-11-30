#pragma once
//// owens_t of a pair (a column and a column, or a column and one number / one var), chunk by chunk: Stan's own scalar
//// maths of stan/math/rev/fun/owens_t.hpp (value owens_t(h, a) = boost::math::owens_t, stan/math/prim/fun/owens_t.hpp;
//// its reverse h.adj() += vi.adj() * erf(a * h * INV_SQRT_TWO) * exp(-square(h) * 0.5) * INV_SQRT_TWO_PI * -0.5,
//// a.adj() += vi.adj() * exp(-square(h) * 0.5 * (1 + square(a))) / ((1 + square(a)) * TWO_PI), the same in its three
//// forms), run by functions/elementwise_function_of_a_pair_run_by_chunks.hpp. A column of vars goes to Stan's
//// rev/fun/owens_t.hpp forms, not to the container form of prim/fun/owens_t.hpp, so the entries are in the rev file.
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/erf.hpp>
#include <stan/math/prim/fun/owens_t.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct owens_t_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::owens_t(a, b);

      }
      //// (cut PR2: stock rev/fun/owens_t.hpp's own lines, left to right: h.adj() += ret.adj() * erf(a h INV_SQRT_TWO) *
      ////  exp(neg_h_sq_div_2) * INV_SQRT_TWO_PI * -0.5 and a.adj() += ret.adj() * exp(neg_h_sq_div_2 * one_p_a_sq) /
      ////  (one_p_a_sq * TWO_PI); a is h, b is a in Stan's names)
      static inline double adjoint_of_a(const double adj, const double a, const double b, const double value) {

            (void)value;
            const double neg_h_sq_div_2 = -stan::math::square(a) * 0.5;
            return adj * stan::math::erf(b * a * stan::math::INV_SQRT_TWO) * std::exp(neg_h_sq_div_2)
                   * stan::math::INV_SQRT_TWO_PI * -0.5;

      }
      static inline double adjoint_of_b(const double adj, const double a, const double b, const double value) {

            (void)value;
            const double neg_h_sq_div_2 = -stan::math::square(a) * 0.5;
            const double one_p_a_sq = 1.0 + stan::math::square(b);
            return adj * std::exp(neg_h_sq_div_2 * one_p_a_sq) / (one_p_a_sq * stan::math::TWO_PI);

      }
      //// (a is h, b is a in Stan's names)
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            const double neg_h_sq_div_2 = -stan::math::square(a) * 0.5;
            return stan::math::erf(b * a * stan::math::INV_SQRT_TWO) * std::exp(neg_h_sq_div_2)
                   * stan::math::INV_SQRT_TWO_PI * -0.5;

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            const double neg_h_sq_div_2 = -stan::math::square(a) * 0.5;
            const double one_p_a_sq = 1.0 + stan::math::square(b);
            return std::exp(neg_h_sq_div_2 * one_p_a_sq) / (one_p_a_sq * stan::math::TWO_PI);

      }

};

}  // namespace chunked_functions
}  // namespace nico
