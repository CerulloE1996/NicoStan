#pragma once
//// log_diff_exp of a pair (a column and a column, or a column and one number / one var), chunk by chunk: Stan's own
//// scalar maths of stan/math/rev/fun/log_diff_exp.hpp, value log_diff_exp(a, b) of stan/math/prim/fun/log_diff_exp.hpp.
//// Stan's reverse has two forms, so there are two structs here, and the entry in stan/math/prim/fun/log_diff_exp.hpp
//// takes the first when both operands have vars and the second when one operand is numbers:
//// - both vars (log_diff_exp_vv_vari): a.adj() -= vi.adj() / expm1(b - a), b.adj() -= vi.adj() / expm1(a - b);
//// - one var, one number (log_diff_exp_vd_vari / _dv_vari): the same partial of the var, except that when the value
////   is -inf, a takes vi.adj() (b = -inf) or vi.adj() * inf, and b takes -vi.adj() * inf.
//// Run by functions/elementwise_function_of_a_pair_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/expm1.hpp>
#include <stan/math/prim/fun/log_diff_exp.hpp>

namespace nico {
namespace chunked_functions {

struct log_diff_exp_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::log_diff_exp(a, b);

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            return -1.0 / stan::math::expm1(b - a);

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            return -1.0 / stan::math::expm1(a - b);

      }

};

//// (one operand numbers: Stan's log_diff_exp_vd_vari for a var a, log_diff_exp_dv_vari for a var b; the partial of the
////  numbers is never used)
struct log_diff_exp_with_one_number_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::log_diff_exp(a, b);

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            if (value == stan::math::NEGATIVE_INFTY) {
                  return (b == stan::math::NEGATIVE_INFTY) ? 1.0 : stan::math::INFTY;
            }
            return -1.0 / stan::math::expm1(b - a);

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            if (value == stan::math::NEGATIVE_INFTY) {
                  return -stan::math::INFTY;
            }
            return -1.0 / stan::math::expm1(a - b);

      }

};

}  // namespace chunked_functions
}  // namespace nico
