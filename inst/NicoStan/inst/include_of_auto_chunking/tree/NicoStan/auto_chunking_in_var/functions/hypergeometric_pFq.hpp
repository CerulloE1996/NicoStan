#pragma once
//// hypergeometric_pFq of a and b (columns of numbers or of vars) and z (a number or a var), chunk by chunk (agent 104,
//// 25 Nov; his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562). Stan's own maths of stan/math/rev/fun/
//// hypergeometric_pFq.hpp (stock ~/.bridgestan/bridgestan-2.6.2 lines 30-52): its value Stan's own prim
//// hypergeometric_pFq(a.val(), b.val(), value_of(z)), and its partials Stan's own grad_pFq<grad_a, grad_b, grad_z>
//// (stock prim/fun/grad_pFq.hpp lines 87-201, precision 1e-14 and max_steps 1e6 as stock's defaults), never a partial
//// of its own. a's and b's values, and every vector of grad_pFq of the length of a or b (a_k, b_k, a_pos_k, b_pos_k,
//// a_sign, b_sign, digamma_a, digamma_b and the partials themselves), are blocks of the store of the evaluation made
//// once; a_grad and b_grad, only read within one step of the series, are one chunk long. The series is grad_pFq's
//// own while loop, and within each of its steps every element-wise line of grad_pFq runs on each chunk of the
//// calculator's chunks, in stock's order of the lines, under the engine's inside_the_engine guard held for the chunk;
//// its maxCoeff, sum and prod are taken chunk by chunk and joined (max and the product of the signs exactly; the sums
//// of log(a_k) and log(b_k) as the sums of their chunks' sums, as every function run by chunks sums). The value of the
//// series and z's partial read a and b in place (boost's own series over the whole of both: each of its terms is a
//// product over every element, so it has no chunk), with nothing made. The one node's reverse adds the adjoint times
//// the partials of a, chunk by chunk, then of b, then z's, stock's order of its callback. Nothing bigger than
//// min(50, chunk_size) is made. (Searched first: NicoStan's older tree copy of rev/fun/hypergeometric_pFq.hpp, in
//// R_library_for_the_CLC_MVOP_real_APMS_fits_24_Nov, is Stan's own whole body with a fixed chunk of 32 in its
//// reverse only, and boost's hypergeometric_pFq_checked_series.hpp is the value's series; neither chunks grad_pFq.)
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/hypergeometric_pFq.hpp>
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/prod.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/abs.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/floor.hpp>
#include <stan/math/prim/fun/select.hpp>
#include <stan/math/prim/fun/sign.hpp>
#include <stan/math/prim/fun/value_of_rec.hpp>
#include <algorithm>
#include <cmath>
#include <limits>

namespace nico {
namespace chunked_functions {

//// (the one node: a's partials chunk by chunk, then b's, then z's, as stock's callback adds them)
class node_of_hypergeometric_pFq_run_by_chunks final : public stan::math::vari {

public:
      //// (cut NE3: the three operand records in the store of the evaluation made once, as node_of_a_function_run_by_chunks
      ////  keeps its K (operands_of_a_function_run_by_chunks.hpp:911-947); held by value they made the node more than
      ////  min(50, chunk_size) numbers on Stan's arena, which the container rule stops)
      operand_run_by_chunks* operands_ = nullptr;
      const long rows_of_a_;
      const long rows_of_b_;
      const long rows_of_a_chunk_of_a_;
      const long rows_of_a_chunk_of_b_;

      node_of_hypergeometric_pFq_run_by_chunks(const double value,
                                               const operand_run_by_chunks* operands,
                                               const long rows_of_a,
                                               const long rows_of_b,
                                               const long rows_of_a_chunk_of_a,
                                               const long rows_of_a_chunk_of_b)
          : stan::math::vari(value),
            rows_of_a_(rows_of_a),
            rows_of_b_(rows_of_b),
            rows_of_a_chunk_of_a_(rows_of_a_chunk_of_a),
            rows_of_a_chunk_of_b_(rows_of_a_chunk_of_b) {

            const long numbers_of_a_record = static_cast<long>((sizeof(operand_run_by_chunks) + sizeof(double) - 1)
                                                               / sizeof(double));
            double* const place = ::nico::auto_chunking::numbers_of_the_evaluation(3 * numbers_of_a_record);
            operands_ = reinterpret_cast<operand_run_by_chunks*>(place);
            for (int k = 0; k < 3; k++) ::new (static_cast<void*>(operands_ + k)) operand_run_by_chunks(operands[k]);

      }
      void chain() final {

            const double a_of_the_node = this->adj_;
            const long rows[2] = {rows_of_a_, rows_of_b_};
            const long rows_of_a_chunk[2] = {rows_of_a_chunk_of_a_, rows_of_a_chunk_of_b_};
            for (int k = 0; k < 2; k++) {
                  const operand_run_by_chunks& o = operands_[k];
                  if (!o.has_vars || rows[k] <= 0) continue;
                  //// (stock: arena.adj() += vi.adj() * grad, element by element, first to last)
                  ::nico::auto_chunking::for_each_chunk_of(rows[k], rows_of_a_chunk[k], [&](const long s, const long n) {
                        const double a = a_of_the_node * o.factor_of_the_partials;
                        for (long i = s; i < s + n; i++) o.add_to_the_adjoint(i, a * o.partials[i]);
                  });
            }
            const operand_run_by_chunks& z = operands_[2];
            if (z.has_vars) z.node->adj_ += a_of_the_node * z.partial_of_the_scalar;

      }

};

//// (one of a and b as grad_pFq holds it: its values and the vectors of its length, blocks of the store made once)
struct side_of_grad_pFq_in_the_store {

      long n = 0;
      long rows_of_a_chunk = 1;
      const double* values = nullptr;
      double* ret = nullptr;
      double* k_of = nullptr;
      double* digamma = nullptr;
      int* pos_k = nullptr;
      int* sign_of = nullptr;
      double* grad_of_a_chunk = nullptr;
      int all_pos_k = 0;

};
inline int* integers_of_the_store(const long n) {

      void* place_of_the_view = nullptr;
      return ::nico::auto_chunking::integers_in_storage_made_once(static_cast<std::size_t>(n > 0 ? n : 1),
                                                                   place_of_the_view);

}
inline void take_the_blocks_of_a_side(side_of_grad_pFq_in_the_store& side) {

      namespace ac = ::nico::auto_chunking;
      const long n = side.n > 0 ? side.n : 1;
      side.k_of = ac::numbers_of_the_evaluation(n);
      side.digamma = ac::numbers_of_the_evaluation(n);
      side.pos_k = integers_of_the_store(n);
      side.sign_of = integers_of_the_store(n);
      side.grad_of_a_chunk = ac::numbers_of_the_evaluation(side.rows_of_a_chunk > 0 ? side.rows_of_a_chunk : 1);

}
using integers_of_a_chunk = Eigen::Map<Eigen::Array<int, -1, 1>>;

//// (Stan's own grad_pFq, stock prim/fun/grad_pFq.hpp lines 97-201, on the blocks of a and b, chunk by chunk within
////  each step of its series; ret_z its z partial)
template <bool calc_a, bool calc_b, bool calc_z>
inline void grad_pFq_by_chunks(side_of_grad_pFq_in_the_store& A,
                               side_of_grad_pFq_in_the_store& B,
                               double& ret_z,
                               const double pfq_val,
                               const double z,
                               const double precision,
                               const int max_steps) {

      namespace ac = ::nico::auto_chunking;
      using std::max;
      using stan::math::abs;
      using stan::math::exp;
      using stan::math::floor;
      using stan::math::inv;
      using stan::math::log;
      using stan::math::log1p;
      using stan::math::select;
      using stan::math::sign;
      using stan::math::value_of_rec;
      //// (each chunk of a side: rows [s, s + c) of its blocks)
      auto for_each_chunk_of_the_side = [](const side_of_grad_pFq_in_the_store& side, const auto& body) {
            for (long s = 0; s < side.n; s += side.rows_of_a_chunk) {
                  const long c = std::min(side.n - s, side.rows_of_a_chunk);
                  ac::inside_the_engine in_a_chunk;
                  body(s, c);
            }
      };
      if (calc_a || calc_b) {
            static constexpr double dbl_min = std::numeric_limits<double>::min();
            //// (stock: ret_a.setConstant(-pfq_val); ret_b.setConstant(pfq_val); a_k, b_k, a_pos_k, b_pos_k, a_sign,
            ////  b_sign, digamma_a, digamma_b, each line on each chunk)
            const double first_of_the_side[2] = {-pfq_val, pfq_val};
            side_of_grad_pFq_in_the_store* sides[2] = {&A, &B};
            for (int t = 0; t < 2; t++) {
                  side_of_grad_pFq_in_the_store& side = *sides[t];
                  side.all_pos_k = 0;
                  bool first_chunk = true;
                  for_each_chunk_of_the_side(side, [&](const long s, const long c) {
                        partials_of_a_chunk(side.ret + s, c).setConstant(first_of_the_side[t]);
                        const array_of_a_chunk x_array(side.values + s, c);
                        partials_of_a_chunk k_of(side.k_of + s, c);
                        k_of = (x_array == 0.0).select(dbl_min, abs(x_array));
                        integers_of_a_chunk pos_k(side.pos_k + s, c);
                        pos_k = (x_array < 0.0).select(-floor(value_of_rec(x_array)), 0).template cast<int>();
                        const int max_of_the_chunk = pos_k.maxCoeff();
                        side.all_pos_k = first_chunk ? max_of_the_chunk : std::max(side.all_pos_k, max_of_the_chunk);
                        first_chunk = false;
                        integers_of_a_chunk sign_of(side.sign_of + s, c);
                        sign_of = select(pos_k == 0, 1, -1);
                        partials_of_a_chunk(side.digamma + s, c).setOnes();
                  });
            }
            int k = 0;
            int base_sign = 1;
            const double log_z = log(abs(z));
            const int z_sign = sign(value_of_rec(z));
            double curr_log_prec = stan::math::NEGATIVE_INFTY;
            double log_base = 0;
            while ((k < 10 || curr_log_prec > log(precision)) && (k <= max_steps)) {
                  curr_log_prec = stan::math::NEGATIVE_INFTY;
                  //// (stock: a_grad = log(abs(digamma_a)) + log_base; ret_a += exp(a_grad) * base_sign *
                  ////  sign(digamma_a); curr_log_prec = max(curr_log_prec, a_grad.maxCoeff()); digamma_a += inv(a_k) *
                  ////  a_sign; then the same for b with -=)
                  for (int t = 0; t < 2; t++) {
                        if ((t == 0 && !calc_a) || (t == 1 && !calc_b)) continue;
                        side_of_grad_pFq_in_the_store& side = *sides[t];
                        for_each_chunk_of_the_side(side, [&](const long s, const long c) {
                              partials_of_a_chunk digamma(side.digamma + s, c);
                              partials_of_a_chunk grad(side.grad_of_a_chunk, c);
                              grad = log(abs(digamma)) + log_base;
                              if (t == 0) {
                                    partials_of_a_chunk(side.ret + s, c) += exp(grad) * base_sign * sign(value_of_rec(digamma));
                              } else {
                                    partials_of_a_chunk(side.ret + s, c) -= exp(grad) * base_sign * sign(value_of_rec(digamma));
                              }
                              curr_log_prec = max(curr_log_prec, grad.maxCoeff());
                              const array_of_a_chunk k_of(side.k_of + s, c);
                              const integers_of_a_chunk sign_of(side.sign_of + s, c);
                              digamma += inv(k_of) * sign_of;
                        });
                  }
                  //// (stock: log_base += (sum(log(a_k)) + log_z) - (sum(log(b_k)) + log1p(k)); base_sign *= z_sign *
                  ////  a_sign.prod() * b_sign.prod())
                  double sums_of_log_k[2] = {0.0, 0.0};
                  int prods_of_sign[2] = {1, 1};
                  for (int t = 0; t < 2; t++) {
                        side_of_grad_pFq_in_the_store& side = *sides[t];
                        for_each_chunk_of_the_side(side, [&](const long s, const long c) {
                              const array_of_a_chunk k_of(side.k_of + s, c);
                              sums_of_log_k[t] += stan::math::sum(log(k_of));
                              prods_of_sign[t] *= integers_of_a_chunk(side.sign_of + s, c).prod();
                        });
                  }
                  log_base += (sums_of_log_k[0] + log_z) - (sums_of_log_k[1] + log1p(k));
                  base_sign *= z_sign * prods_of_sign[0] * prods_of_sign[1];
                  //// (stock's negative value handling, line for line; b's test is on all_a_pos_k, as stock writes it)
                  for (int t = 0; t < 2; t++) {
                        side_of_grad_pFq_in_the_store& side = *sides[t];
                        if (k < A.all_pos_k) {
                              for_each_chunk_of_the_side(side, [&](const long s, const long c) {
                                    partials_of_a_chunk k_of(side.k_of + s, c);
                                    integers_of_a_chunk sign_of(side.sign_of + s, c);
                                    const integers_of_a_chunk pos_k(side.pos_k + s, c);
                                    k_of = (k_of == 1.0 && sign_of == -1)
                                               .select(dbl_min, (k_of < 1.0 && sign_of == -1)
                                                                    .select(1.0 - k_of, k_of + 1.0 * sign_of));
                                    sign_of = select(k == pos_k - 1, 1, sign_of);
                              });
                        } else {
                              for_each_chunk_of_the_side(side, [&](const long s, const long c) {
                                    partials_of_a_chunk(side.k_of + s, c) += 1.0;
                                    if (k == side.all_pos_k) {
                                          integers_of_a_chunk(side.sign_of + s, c).setOnes();
                                    }
                              });
                        }
                  }
                  k += 1;
            }
      }
      if (calc_z) {
            //// (stock: hypergeometric_pFq(add(a, 1.0), add(b, 1.0), z) * prod(a) / prod(b), a and b read in place)
            const Eigen::Map<const Eigen::Matrix<double, -1, 1>> a(A.values, A.n);
            const Eigen::Map<const Eigen::Matrix<double, -1, 1>> b(B.values, B.n);
            ret_z = stan::math::hypergeometric_pFq(stan::math::add(a, 1.0), stan::math::add(b, 1.0), z)
                    * stan::math::prod(a) / stan::math::prod(b);
      }

}

template <typename Ta, typename Tb, typename Tz>
stan::math::var hypergeometric_pFq_by_chunks(const Ta& a,
                                             const Tb& b,
                                             const Tz& z) {

      namespace ac = ::nico::auto_chunking;
      constexpr bool grad_a = stan::is_var<stan::scalar_type_t<Ta>>::value;
      constexpr bool grad_b = stan::is_var<stan::scalar_type_t<Tb>>::value;
      constexpr bool grad_z = stan::is_var<std::decay_t<Tz>>::value;
      const long p = static_cast<long>(a.size());
      const long q = static_cast<long>(b.size());
      const long rows_of_a_chunk_of_a = rows_of_a_chunk_by_the_calculator(p, bytes_of_a_row_of<Ta>());
      const long rows_of_a_chunk_of_b = rows_of_a_chunk_by_the_calculator(q, bytes_of_a_row_of<Tb>());
      //// (operand 0: a, operand 1: b, operand 2: z)
      operand_run_by_chunks o[3] = {operand_of(a, p), operand_of(b, q), operand_of(z, 1)};
      //// (a's and b's values: a column of numbers in place, a column of vars into its block, chunk by chunk)
      side_of_grad_pFq_in_the_store sides[2];
      sides[0].n = p;
      sides[1].n = q;
      sides[0].rows_of_a_chunk = rows_of_a_chunk_of_a > 0 ? rows_of_a_chunk_of_a : 1;
      sides[1].rows_of_a_chunk = rows_of_a_chunk_of_b > 0 ? rows_of_a_chunk_of_b : 1;
      auto values_of_a_side = [&](operand_run_by_chunks& op, const auto& x, side_of_grad_pFq_in_the_store& side) {
            if (!op.has_vars) {
                  side.values = op.numbers;
                  return;
            }
            double* const values = ac::numbers_of_the_evaluation(side.n > 0 ? side.n : 1);
            for (long s = 0; s < side.n; s += side.rows_of_a_chunk) {
                  const long c = std::min(side.n - s, side.rows_of_a_chunk);
                  fill_the_rows_of(op, x, s, c);
                  partials_of_a_chunk(values + s, c) = values_of_the_chunk(op, x, s, c);
            }
            side.values = values;
      };
      values_of_a_side(o[0], a, sides[0]);
      values_of_a_side(o[1], b, sides[1]);
      const double z_value = number_of(z);
      //// (stock: pfq_val = hypergeometric_pFq(a.val(), b.val(), value_of(z)), Stan's own prim, a and b read in place)
      const Eigen::Map<const Eigen::Matrix<double, -1, 1>> a_values(sides[0].values, p);
      const Eigen::Map<const Eigen::Matrix<double, -1, 1>> b_values(sides[1].values, q);
      const double pfq_val = stan::math::hypergeometric_pFq(a_values, b_values, z_value);
      //// (stock: grad_pFq<grad_a, grad_b, grad_z>(pfq_val, a.val(), b.val(), value_of(z)); its partials of a and b
      ////  written into the operands' own partials, or into a block when the side has no vars, as stock fills both)
      for (int t = 0; t < 2; t++) {
            sides[t].ret = o[t].has_vars ? o[t].partials : ac::numbers_of_the_evaluation(sides[t].n > 0 ? sides[t].n : 1);
            take_the_blocks_of_a_side(sides[t]);
      }
      double grad_of_z = 0.0;
      grad_pFq_by_chunks<grad_a, grad_b, grad_z>(sides[0], sides[1], grad_of_z, pfq_val, z_value, 1e-14,
                                                 static_cast<int>(1e6));
      if (o[2].has_vars) o[2].partial_of_the_scalar = grad_of_z;
      return stan::math::var(new node_of_hypergeometric_pFq_run_by_chunks(pfq_val, o, p, q, sides[0].rows_of_a_chunk,
                                                                          sides[1].rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
