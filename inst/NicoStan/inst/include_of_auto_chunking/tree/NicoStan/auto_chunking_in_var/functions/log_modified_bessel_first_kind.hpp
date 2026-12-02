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
#include <stan/math/prim/fun/digamma.hpp>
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
            //// (cut BL3: pure-A1 Stan rev callbacks on doubles via single-pass adjoints_of_a_and_b, zero
            ////  nested_rev_autodiff. Original nested_rev_autodiff block preserved below)
            if constexpr (true) {
                  double adj_a = 0.0;
                  double adj_b = 0.0;
                  adjoints_of_a_and_b(adj, a, b, value, adj_a, adj_b);
                  return adj_a;
            }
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
            //// (cut BL3: pure-A1 Stan rev callbacks on doubles via single-pass adjoints_of_a_and_b, zero
            ////  nested_rev_autodiff. Original nested_rev_autodiff block preserved below)
            if constexpr (true) {
                  double adj_a = 0.0;
                  double adj_b = 0.0;
                  adjoints_of_a_and_b(adj, a, b, value, adj_a, adj_b);
                  return adj_b;
            }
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
            //// (cut BL3: exact Stan rev/fun log_sum_exp, lgamma, log, log1p callbacks on doubles in one single pass,
            ////  plus fvar<double> on closed-form special branches, zero nested_rev_autodiff. Original
            ////  nested_rev_autodiff block preserved below)
            if constexpr (true) {
                  const double v = a;
                  const double z = b;
                  if (z == 0.0) {
                        adjoint_a = 0.0;
                        adjoint_b = 0.0;
                        return;
                  }
                  if (stan::math::is_inf(z)) {
                        adjoint_a = 0.0;
                        adjoint_b = adj;
                        return;
                  }
                  if (v == 0.0 || v == 1.0) {
                        adjoint_a = 0.0;
                        adjoint_b = adj * stan::math::log_modified_bessel_first_kind(v, stan::math::fvar<double>(z, 1.0)).d_;
                        return;
                  }
                  if (z > 100.0) {
                        const double lim = std::pow((v * v + 2.5) / (2.0 * z), 3.0) / 24.0;
                        if (lim < (stan::math::EPSILON * 10.0)) {
                              adjoint_a = adj * stan::math::log_modified_bessel_first_kind(stan::math::fvar<double>(v, 1.0), z).d_;
                              adjoint_b = adj * stan::math::log_modified_bessel_first_kind(v, stan::math::fvar<double>(z, 1.0)).d_;
                              return;
                        }
                  }
                  const double log_half_z = std::log(0.5 * z);
                  const double inv_z = 1.0 / z;
                  double lgam = (v > -1.0) ? stan::math::lgamma(v + 1.0) : 0.0;
                  double d_lgam_dv = (v > -1.0) ? stan::math::digamma(v + 1.0) : 0.0;
                  double lcons = (2.0 + v) * log_half_z;
                  const double d_lcons_dv = log_half_z;
                  double d_lcons_dz = (2.0 + v) * inv_z;
                  double out = 0.0;
                  double d_out_dv = 0.0;
                  double d_out_dz = 0.0;
                  if (v > -1.0) {
                        const double a0 = v * log_half_z - lgam;
                        const double d_a0_dv = log_half_z - d_lgam_dv;
                        const double d_a0_dz = v * inv_z;
                        const double a1 = lcons - stan::math::lgamma(v + 2.0);
                        const double d_a1_dv = d_lcons_dv - stan::math::digamma(v + 2.0);
                        const double d_a1_dz = d_lcons_dz;
                        out = stan::math::log_sum_exp(a0, a1);
                        const double w0 = std::exp(a0 - out);
                        const double w1 = std::exp(a1 - out);
                        d_out_dv = w0 * d_a0_dv + w1 * d_a1_dv;
                        d_out_dz = w0 * d_a0_dz + w1 * d_a1_dz;
                        lgam += stan::math::log1p(v);
                        d_lgam_dv += 1.0 / (1.0 + v);
                  } else {
                        out = lcons;
                        d_out_dv = d_lcons_dv;
                        d_out_dz = d_lcons_dz;
                  }
                  double m = 2.0;
                  double lfac = 0.0;
                  double old_out = 0.0;
                  do {
                        lfac += std::log(m);
                        lgam += std::log(v + m);
                        d_lgam_dv += 1.0 / (v + m);
                        lcons += 2.0 * log_half_z;
                        d_lcons_dz += 2.0 * inv_z;
                        const double term = lcons - lfac - lgam;
                        const double d_term_dv = d_lcons_dv - d_lgam_dv;
                        const double d_term_dz = d_lcons_dz;
                        old_out = out;
                        out = stan::math::log_sum_exp(out, term);
                        const double w_old = std::exp(old_out - out);
                        const double w_term = std::exp(term - out);
                        d_out_dv = w_old * d_out_dv + w_term * d_term_dv;
                        d_out_dz = w_old * d_out_dz + w_term * d_term_dz;
                        m += 1.0;
                  } while (out > old_out || out < old_out);
                  adjoint_a = adj * d_out_dv;
                  adjoint_b = adj * d_out_dz;
                  return;
            }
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
