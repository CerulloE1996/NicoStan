#pragma once
//// log_modified_bessel_first_kind of a pair (a column and a column, or a column and one number / one var), chunk by
//// chunk. Stan has no rev/fun file for it: its var form is stan/math/prim/fun/log_modified_bessel_first_kind.hpp, the
//// one template run on vars (its value is that template's value on the doubles, and its reverse adds vi.adj() times
//// the derivative of that same expression into each var). So the value is Stan's own double
//// log_modified_bessel_first_kind(v, z), and each partial is the derivative of that same template, taken by Stan's
//// own forward mode (the template run on an fvar<double> with tangent 1 in v, or in z), the same expression, no maths
//// written here. (A model's build includes stan/math/rev.hpp only, so the forward-mode headers the template calls are
//// included here.) Run by functions/elementwise_function_of_a_pair_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/fwd/core.hpp>
#include <stan/math/fwd/meta.hpp>
#include <stan/math/fwd/fun/value_of.hpp>
#include <stan/math/fwd/fun/value_of_rec.hpp>
#include <stan/math/fwd/fun/is_inf.hpp>
#include <stan/math/fwd/fun/is_nan.hpp>
#include <stan/math/fwd/fun/exp.hpp>
#include <stan/math/fwd/fun/inv.hpp>
#include <stan/math/fwd/fun/lgamma.hpp>
#include <stan/math/fwd/fun/log.hpp>
#include <stan/math/fwd/fun/log1p.hpp>
#include <stan/math/fwd/fun/log1p_exp.hpp>
#include <stan/math/fwd/fun/log_sum_exp.hpp>
#include <stan/math/fwd/fun/multiply_log.hpp>
#include <stan/math/fwd/fun/pow.hpp>
#include <stan/math/fwd/fun/sqrt.hpp>
#include <stan/math/fwd/fun/square.hpp>
#include <stan/math/prim/fun/log_modified_bessel_first_kind.hpp>
//// (cut BL2: the nested pass of one element's own tape)
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <stan/math/rev/core/grad.hpp>

namespace nico {
namespace chunked_functions {

struct log_modified_bessel_first_kind_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::log_modified_bessel_first_kind(a, b);

      }
      //// (a is the order v, b is z)
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            return stan::math::log_modified_bessel_first_kind(stan::math::fvar<double>(a, 1.0), b).d_;

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            return stan::math::log_modified_bessel_first_kind(a, stan::math::fvar<double>(b, 1.0)).d_;

      }
      //// (cut BL2: stock's own tape of the one element. Prim's template run on stan::math::var in a nested pass, the
      ////  operands of vars made from the element's numbers and the other kept a double, stock's own type mix; the
      ////  result's adjoint set to the element's adjoint, grad() over the nested tape alone, each nested operand's adj()
      ////  given back; the nested varis are freed when the pass ends)
      static inline double adjoint_of_a(const double adj,
                                        const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            //// (cut NT4: 1-element nested scope in chain(), opens no calculator slot so it charges no unrelated site)
            const the_callers_open_calculator_slot_kept nt4_slot(0, 0);
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            const stan::math::var a_v = a;
            const stan::math::var result = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                  return stan::math::log_modified_bessel_first_kind(a_v, b);
            });
            result.vi_->adj_ = adj;
            stan::math::grad();
            return a_v.adj();

      }
      static inline double adjoint_of_b(const double adj,
                                        const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            //// (cut NT4: 1-element nested scope in chain(), opens no calculator slot so it charges no unrelated site)
            const the_callers_open_calculator_slot_kept nt4_slot(0, 0);
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            const stan::math::var b_v = b;
            const stan::math::var result = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                  return stan::math::log_modified_bessel_first_kind(a, b_v);
            });
            result.vi_->adj_ = adj;
            stan::math::grad();
            return b_v.adj();

      }
      static inline void adjoints_of_a_and_b(const double adj,
                                             const double a,
                                             const double b,
                                             const double value,
                                             double& adjoint_a,
                                             double& adjoint_b) {

            (void)value;
            //// (cut NT4: 1-element nested scope in chain(), opens no calculator slot so it charges no unrelated site)
            const the_callers_open_calculator_slot_kept nt4_slot(0, 0);
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            const stan::math::var a_v = a;
            const stan::math::var b_v = b;
            const stan::math::var result = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                  return stan::math::log_modified_bessel_first_kind(a_v, b_v);
            });
            result.vi_->adj_ = adj;
            stan::math::grad();
            adjoint_a = a_v.adj();
            adjoint_b = b_v.adj();

      }

};

}  // namespace chunked_functions
}  // namespace nico
