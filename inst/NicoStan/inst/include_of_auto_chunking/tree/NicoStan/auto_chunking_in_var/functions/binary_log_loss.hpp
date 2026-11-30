#pragma once
//// binary_log_loss of a pair (one int y and a column of vars y_hat), chunk by chunk: Stan's own scalar maths of
//// stan/math/rev/fun/binary_log_loss.hpp (binary_log_loss(int y, const var& y_hat): y == 0 gives value
//// -log1p(-y_hat) and reverse y_hat.adj() += vi.adj() / (1 - y_hat); otherwise value -std::log(y_hat) and reverse
//// y_hat.adj() -= vi.adj() / y_hat), run by functions/elementwise_function_of_a_pair_run_by_chunks.hpp. The value is
//// taken as the var form takes it (stan::math::log1p of the double, and std::log), not through the double form's
//// log1m. y is an int in every var form of Stan's, so it reaches here only as one int (a number of the pair, read as
//// a double and turned back into the int it was); a std::vector<int> of y is not an operand of the pair, so those
//// calls keep Stan's route.
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct binary_log_loss_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            if (static_cast<int>(a) == 0) {
                  return -stan::math::log1p(-b);
            } else {
                  return -std::log(b);
            }

      }
      //// (y is an int: Stan has no partial of it, and the template never asks for it, since an int operand has no
      ////  vars; 0)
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
            if (static_cast<int>(a) == 0) {
                  return 1.0 / (1.0 - b);
            } else {
                  return -1.0 / b;
            }

      }
      //// (Stan's own adds, as written in stan/math/rev/fun/binary_log_loss.hpp: y == 0, line 55,
      ////  y_hat.adj() += vi.adj() / (1.0 - y_hat.val()); otherwise, line 59, y_hat.adj() -= vi.adj() / y_hat.val().
      ////  adj is vi.adj(), a is y, b is y_hat's value; y is an int, so Stan has no add of it and the template never
      ////  asks for it: 0)
      static inline double adjoint_of_a(const double adj,
                                        const double a,
                                        const double b,
                                        const double value) {

            (void)adj;
            (void)a;
            (void)b;
            (void)value;
            return 0.0;

      }
      static inline double adjoint_of_b(const double adj,
                                        const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            if (static_cast<int>(a) == 0) {
                  return adj / (1.0 - b);
            } else {
                  return -(adj / b);
            }

      }

};

}  // namespace chunked_functions
}  // namespace nico
