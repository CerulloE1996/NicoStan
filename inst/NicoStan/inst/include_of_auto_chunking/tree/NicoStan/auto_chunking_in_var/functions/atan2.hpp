#pragma once
//// atan2 of a pair (a column and a column, or a column and one number / one var), chunk by chunk: Stan's own scalar
//// maths of stan/math/rev/fun/atan2.hpp (value std::atan2(a, b); its reverse a.adj() += vi.adj * b / (a^2 + b^2),
//// b.adj() += -vi.adj * a / (a^2 + b^2)), run by functions/elementwise_function_of_a_pair_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct atan2_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return std::atan2(a, b);

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            const double a_sq_plus_b_sq = (a * a) + (b * b);
            return b / a_sq_plus_b_sq;

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            const double a_sq_plus_b_sq = (a * a) + (b * b);
            return -a / a_sq_plus_b_sq;

      }
      //// (Stan's own adds, as written in stan/math/rev/fun/atan2.hpp: both operands with adjoints, lines 58-60; a
      ////  with an adjoint and b a number, lines 97-98; a a number and b with an adjoint, lines 159-160. adj is
      ////  vi.adj_; a and b their values)
      static inline double adjoint_of_a(const double adj,
                                        const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            double a_sq_plus_b_sq = (a * a) + (b * b);
            return adj * b / a_sq_plus_b_sq;

      }
      static inline double adjoint_of_b(const double adj,
                                        const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            double a_sq_plus_b_sq = (a * a) + (b * b);
            return -adj * a / a_sq_plus_b_sq;

      }

};

}  // namespace chunked_functions
}  // namespace nico
