#pragma once
//// multiply_log of a pair (a column and a column, or a column and one number / one var), chunk by chunk: Stan's own
//// scalar maths of stan/math/rev/fun/multiply_log.hpp (value multiply_log(a, b) of stan/math/prim/fun/multiply_log.hpp,
//// 0 when a and b are 0, else a * log(b); its reverse a.adj() += vi.adj() * log(b), b.adj() += vi.adj() * a / b; the
//// form multiply_log(1.0, var b) returns log(b), whose partial 1 / b is the same a / b), run by
//// functions/elementwise_function_of_a_pair_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct multiply_log_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::multiply_log(a, b);

      }
      //// (cut PR2: stock rev/fun/multiply_log.hpp's own lines, multiply_log_vv_vari's avi_->adj_ += adj_ * log(b) and
      ////  bvi_->adj_ += adj_ * a / b; and, as #3's lmultiply, the flag of stock's one add of the sum over a when b is one
      ////  number of a var_value's call, for the route)
      static constexpr bool b_of_one_var_divides_the_sum = true;
      static inline double adjoint_of_a(const double adj, const double a, const double b, const double value) {

            (void)a;
            (void)value;
            return adj * std::log(b);

      }
      static inline double adjoint_of_b(const double adj, const double a, const double b, const double value) {

            (void)value;
            return adj * a / b;

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)a;
            (void)value;
            return std::log(b);

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            return a / b;

      }

};

}  // namespace chunked_functions
}  // namespace nico
