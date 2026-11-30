#pragma once
//// fmin of a pair (a column and a column, or a column and one number / one var), chunk by chunk: Stan's own scalar
//// maths of stan/math/rev/fun/fmin.hpp, which returns one of its operands itself (so a partial of 1 for the one
//// returned, 0 for the other): both NaN gives NaN partials; a NaN gives b (partial of b 1); b NaN gives a (partial of
//// a 1); else a < b gives a, otherwise b. That is the var-var form exactly. The var-number form (a var, b a number)
//// returns a when a <= b, so at a tie a == b exactly it gives a the partial 1 where this file gives 0: the one place
//// this file and Stan's var-number form differ, a tie of a value with the number, which a continuous parameter meets
//// with probability 0. The number-var form (b <= a ? b : a) is matched exactly. The value is Stan's own double fmin
//// (std::fmin), the same value in every case. Run by functions/elementwise_function_of_a_pair_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/fmax.hpp>
#include <stan/math/prim/fun/fmin.hpp>
#include <cmath>
#include <limits>

namespace nico {
namespace chunked_functions {

struct fmin_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::fmin(a, b);

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            if (std::isnan(a)) return std::isnan(b) ? std::numeric_limits<double>::quiet_NaN() : 0.0;
            if (std::isnan(b)) return 1.0;
            return a < b ? 1.0 : 0.0;

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            if (std::isnan(b)) return std::isnan(a) ? std::numeric_limits<double>::quiet_NaN() : 0.0;
            if (std::isnan(a)) return 1.0;
            return a < b ? 0.0 : 1.0;

      }

};

//// (cut FM1: stock's own fmin of each element, keeping the vars it returns, as fmax; functions/fmax.hpp)
template <typename Result, typename A, typename B>
Result fmin_returning_stans_own_vars_by_chunks(const A& a,
                                               const B& b) {

      return pair_returning_stans_own_vars_by_chunks<Result, fmin_run_by_chunks>(a, b, [](const auto& u, const auto& v) {
            return stan::math::fmin(u, v);
      });

}

}  // namespace chunked_functions
}  // namespace nico
