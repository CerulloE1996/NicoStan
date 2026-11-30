#pragma once
//// gamma_p of a pair (a column and a column, or a column and one number / one var), chunk by chunk: Stan's own scalar
//// maths of stan/math/rev/fun/gamma_p.hpp (value gamma_p(a, b) of the doubles, Stan's own boost::math::gamma_p with
//// its checks). Its reverse, the same in all three forms: a or b infinite sets each var's adjoint to NaN (here the
//// partial NaN, which turns the adjoint into NaN the same way); |b / a| > 10 adds nothing (partial 0); otherwise
//// a.adj() += vi.adj() * grad_reg_lower_inc_gamma(a, b) and b.adj() += vi.adj() * exp(-b + (a - 1) * log(b)
//// - lgamma(a)). The partial of a is not closed form: it is Stan's own double helper grad_reg_lower_inc_gamma (with
//// its default precision and steps, as Stan's call takes it). Run by
//// functions/elementwise_function_of_a_pair_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/prim/fun/gamma_p.hpp>
#include <stan/math/prim/fun/grad_reg_lower_inc_gamma.hpp>
#include <stan/math/prim/fun/is_inf.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <cmath>
#include <limits>

namespace nico {
namespace chunked_functions {

struct gamma_p_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::gamma_p(a, b);

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            if (stan::math::is_inf(a) || stan::math::is_inf(b)) return std::numeric_limits<double>::quiet_NaN();
            if (std::fabs(b / a) > 10) return 0.0;
            return stan::math::grad_reg_lower_inc_gamma(a, b);

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            if (stan::math::is_inf(a) || stan::math::is_inf(b)) return std::numeric_limits<double>::quiet_NaN();
            if (std::fabs(b / a) > 10) return 0.0;
            return std::exp(-b + (a - 1.0) * std::log(b) - stan::math::lgamma(a));

      }

};

}  // namespace chunked_functions
}  // namespace nico
