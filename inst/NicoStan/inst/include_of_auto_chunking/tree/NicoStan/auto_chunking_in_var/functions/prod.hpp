#pragma once
//// prod of a column of vars, chunk by chunk, A1 (agent 096, 25 Nov, the fix of #3's hand-partials QC and #2's 21:44
//// ruling): stock stan/math/prim/fun/prod.hpp:32-37 and 49-53 has no partials of its own (real stock has no
//// rev/fun/prod.hpp; #3 checked, 21:49). Its body is Eigen's v.prod() on the vars: Eigen's redux of
//// scalar_product_op, res = coeff(0), then res = res * coeff(i) for i = 1 .. R - 1 in row order, each product Stan's
//// own operator*(var, var) (rev/core/operator_multiplication.hpp, its own vari), so the gradient is Stan's autodiff
//// through those products. Here (#2's ruling of 22:1x on #3's 22:08 check: a chunk's own per-element nodes never stay
//// on the main tape) that same fold, the same Stan products in the same order, runs one chunk at a time on a nested
//// tape, as functions/neg_binomial_2_lcdf.hpp (agent 098) and operations_piece_09.hpp:2040-2052 run Stan's own body:
//// the engine's guard held for the chunk, a stan::math::nested_rev_autodiff, the chunk's rows as vars of the nested
//// tape, the fold through ::nico::chunked_var::stans_own_body, then grad() and each row's adj() copied into the
//// operand's store. The chunks chain through one carried value, the product of the rows before the chunk: it enters
//// chunk k as a var of the nested tape, so its adj() (Stan's autodiff) is the adjoint chunk k passes back to the
//// chunk before it; after the last chunk, each chunk's adjoints are multiplied by the carried adjoints of every
//// chunk after it (the chain rule through the one carried value, the numbers all Stan's own adj()). The main tape
//// keeps one node (node_of_a_function_run_by_chunks<1>). No partial of this file's own formula. Stores: the operand's
//// partials (the evaluation's, taken once), the chunk's nodes (one chunk long) and one carried adjoint a chunk, all
//// from numbers_of_the_evaluation, taken once before the chunk loop.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/max.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <stan/math/rev/core/operator_multiplication.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_v>
stan::math::var prod_by_chunks(const T_v& v) {

      namespace ac = ::nico::auto_chunking;
      const long R = static_cast<long>(v.size());
      //// (stock prod.hpp:33-35 and 50-52: an empty container gives 1)
      if (R == 0) return stan::math::var(1.0);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_v>());
      const long number_of_chunks = (R + rows_of_a_chunk - 1) / rows_of_a_chunk;
      //// (operand 0: v, a column of vars; its partials the evaluation's store, taken once)
      operand_run_by_chunks o[1] = {operand_of(v, R)};
      operand_run_by_chunks& v_o = o[0];
      //// (taken once before the chunk loop: the nodes of one chunk's rows on its nested tape, and each chunk's adjoint
      ////  of the carried value)
      //// (cut PR1: the chunk's running products before each row, pre, in place of the chunk's nodes; the same call and
      ////  size. Before:)
      // static_assert(sizeof(stan::math::vari*) == sizeof(double), "a node's pointer fits in one number");
      // stan::math::vari** const nodes_of_the_chunk
      //     = reinterpret_cast<stan::math::vari**>(ac::numbers_of_the_evaluation(rows_of_a_chunk));
      double* const pre = ac::numbers_of_the_evaluation(rows_of_a_chunk);
      double* const adjoint_of_the_carried_value = ac::numbers_of_the_evaluation(number_of_chunks);
      double carried = 0.0;
      long k = 0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(v_o, v, s, c);
            //// (cut PR1: the chunk's fold and its nested grad() on numbers. Each nested node of the fold below had one
            ////  consumer, so its grad() was multiply_vv_vari::chain (rev/core/operator_multiplication.hpp:26-29,
            ////  avi->adj_ += bvi->val_ * adj_; bvi->adj_ += avi->val_ * adj_) from the last node back with the seed 1:
            ////  the same numbers in the same order, with no node made)
            {
                  double r = carried;
                  for (long i = s; i < s + c; i++) {
                        const double x_i = v_o.value(i);
                        if (i == 0) {
                              r = x_i;
                        } else {
                              pre[i - s] = r;
                              r = r * x_i;
                        }
                  }
                  carried = r;
                  double A = 1.0;
                  for (long i = s + c - 1; i >= s; i--) {
                        if (i == 0) {
                              v_o.take_the_partial(i, A);
                        } else {
                              v_o.take_the_partial(i, pre[i - s] * A);
                              A = v_o.value(i) * A;
                        }
                  }
                  //// (chunk 0 starts from row 0 itself, not from a carried value)
                  adjoint_of_the_carried_value[k] = (s == 0) ? 0.0 : A;
            }
            k++;
      }
#if 0
      //// (the fold on a nested tape of before PR1, kept, never compiled)
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(v_o, v, s, c);
            {
                  //// (inside the chunk: the engine's guard, operations_piece_00.hpp:2271-2288, and a nested tape)
                  ac::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  stan::math::var carried_v = carried;
                  //// (Eigen's redux of stock's v.prod(): res = coeff(0), then res = res * coeff(i), Stan's own operator*)
                  stan::math::var res = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                        stan::math::var r = carried_v;
                        for (long i = s; i < s + c; i++) {
                              stan::math::var x_i = v_o.value(i);
                              nodes_of_the_chunk[i - s] = x_i.vi_;
                              if (i == 0) {
                                    r = x_i;
                              } else {
                                    r = r * x_i;
                              }
                        }
                        return r;
                  });
                  carried = res.val();
                  res.grad();
                  for (long i = s; i < s + c; i++) v_o.take_the_partial(i, nodes_of_the_chunk[i - s]->adj_);
                  //// (chunk 0 starts from row 0 itself, not from a carried value)
                  adjoint_of_the_carried_value[k] = (s == 0) ? 0.0 : carried_v.adj();
            }
            k++;
      }
#endif
      //// (the chain through the one carried value: chunk k's adjoints times the carried adjoints of every later chunk)
      double adjoint_of_the_end_of_the_chunk = 1.0;
      for (long kk = number_of_chunks - 1; kk >= 0; kk--) {
            const long s = kk * rows_of_a_chunk;
            const long c = std::min(R - s, rows_of_a_chunk);
            partials_of_a_chunk(v_o.partials + s, c) *= adjoint_of_the_end_of_the_chunk;
            adjoint_of_the_end_of_the_chunk *= adjoint_of_the_carried_value[kk];
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(carried, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico

//// ---- The route of agent 096 of 22:0x (25 Nov), the same fold with every product node on the main tape: struck by
//// ---- #2's 22:1x ruling (per-element nodes grow the main tape with R), commented out with #if 0, not deleted.
#if 0
template <typename T_v>
stan::math::var prod_by_chunks(const T_v& v) {

      const long R = static_cast<long>(v.size());
      if (R == 0) return stan::math::var(1.0);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_v>());
      operand_run_by_chunks o[1] = {operand_of(v, R)};
      operand_run_by_chunks& v_o = o[0];
      stan::math::var res;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(v_o, v, s, c);
            for (long i = s; i < s + c; i++) {
                  if (i == 0) {
                        res = own_var_of_a_row(v_o, 0);
                  } else {
                        res = res * own_var_of_a_row(v_o, i);
                  }
            }
      }
      return res;

}
#endif  //// (end of the route of agent 096 of 22:0x)

//// ---- The route before agent 096's A1 fix (25 Nov), one node with hand partials (the product of every other row):
//// ---- commented out with #if 0, never compiled, not deleted (his rule: never delete).
#if 0
//// prod of a column of vars, chunk by chunk (the one design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/fun/prod.hpp (the product of the elements in their order, Eigen's v.prod() on
//// vars, one product node per element in stock), here one node whose partial for row i is the product of every other
//// row, as stock's chain of products gives it (no division, so a row at 0 gives the same partials as stock). The
//// forward runs chunk by chunk over the rows (the calculator's chunk length), keeping the running product and writing
//// each row's product of the rows before it as its partial; a second pass, chunk by chunk from the last row back,
//// multiplies each partial by the product of the rows after it. The partials sit in the store of the evaluation made
//// once; the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50,
//// chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// The node of prod: its partials in the store hold each row's product of the rows before it; its reverse runs the
//// chunks from the last back to the first, keeps the product of the rows after the row, and adds the adjoint times
//// (the product before) times (the product after) into the row's var: the same numbers, in the same order of
//// multiplication, as the second pass in the forward gave.
class node_of_prod_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks v_;
      const long rows_;
      const long rows_of_a_chunk_;

      node_of_prod_run_by_chunks(const double value,
                                 const operand_run_by_chunks& v,
                                 const long rows,
                                 const long rows_of_a_chunk)
          : stan::math::vari(value), v_(v), rows_(rows), rows_of_a_chunk_(rows_of_a_chunk) {}
      void chain() final {

            if (!v_.has_vars || !v_.is_a_column || rows_ <= 0) return;
            const double a = this->adj_;
            double product_of_the_rows_after = 1.0;
            const long last_first_row = ((rows_ - 1) / rows_of_a_chunk_) * rows_of_a_chunk_;
            for (long s = last_first_row; s >= 0; s -= rows_of_a_chunk_) {
                  const long e = std::min(rows_, s + rows_of_a_chunk_);
                  for (long i = e - 1; i >= s; i--) {
                        v_.add_to_the_adjoint(i, a * (v_.partials[i] * product_of_the_rows_after));
                        product_of_the_rows_after *= v_.value(i);
                  }
            }

      }

};
template <typename T_v>
stan::math::var prod_by_chunks(const T_v& v) {

      const long R = static_cast<long>(stan::math::size(v));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_v>());
      //// (operand 0: v, a column of vars)
      operand_run_by_chunks o[1] = {operand_of(v, R)};
      operand_run_by_chunks& v_o = o[0];
      //// (the forward: the running product, and each row's product of the rows before it as its partial)
      double product = 1.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(v_o, v, s, c);
            for (long i = s; i < s + c; i++) {
                  v_o.take_the_partial(i, product);
                  product *= v_o.value(i);
            }
      }
      //// (the product of the rows after each row is made in the reverse, in its one pass from the last chunk back, so
      ////  the forward is the only pass before it)
      return stan::math::var(new node_of_prod_run_by_chunks(product, v_o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
#endif  //// (end of the route before agent 096's A1 fix)
