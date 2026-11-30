#pragma once
//// lmgamma of a pair (one int k and a column of vars), chunk by chunk: Stan's own scalar maths of
//// stan/math/rev/fun/lmgamma.hpp (value lmgamma(k, x) of stan/math/prim/fun/lmgamma.hpp; its reverse
//// x.adj() += vi.adj() * sum over i = 1..k of digamma(x + (1.0 - i) / 2.0), so that sum is the partial of x), run by
//// functions/elementwise_function_of_a_pair_run_by_chunks.hpp. The int k reaches the template as one int (a
//// std::vector<int> or a column of ints is not an operand it takes, so those calls keep Stan's route).
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/lmgamma.hpp>

namespace nico {
namespace chunked_functions {

struct lmgamma_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::lmgamma(static_cast<int>(a), b);

      }
      //// (a is the int k: a partial of an int is never used, the template takes no partial of a number, so 0)
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)a;
            (void)b;
            (void)value;
            return 0.0;

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            const int k = static_cast<int>(a);
            double deriv = 0;
            for (int i = 1; i < k + 1; i++) {
                  deriv += stan::math::digamma(b + (1.0 - i) / 2.0);
            }
            return deriv;

      }

};

}  // namespace chunked_functions
}  // namespace nico
