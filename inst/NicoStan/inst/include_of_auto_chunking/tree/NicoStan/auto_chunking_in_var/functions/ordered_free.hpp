#pragma once
//// ordered_free of N ordered values y into N free values x, chunk by chunk (the one design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/constraint/ordered_free.hpp
//// (check_ordered; x[0] = y[0], x[i] = log(y[i] - y[i - 1])), in its order, as Stan's autodiff runs it on a column of
//// vars: subtract's partials 1 and -1, log's 1 / (y[i] - y[i - 1]) (stan/math/rev/fun/subtract.hpp, log.hpp). x's
//// values and adjoints sit in the store of the evaluation made once; each row's partial 1 / (y[i] - y[i - 1]) sits in
//// y's operand store. One node; its reverse is stock's tape run backwards, i = N - 1 down to 1 (y[i] += x_adj[i] d_i,
//// y[i - 1] -= x_adj[i] d_i), then y[0] += x_adj[0], chunk by chunk from the last chunk.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/ordered_free_declared.hpp>
#include <stan/math/prim/err/check_ordered.hpp>
#include <cmath>

//// (agent 095, 25 Nov: the body of before the A1 fix, which wrote its own partials and node (stock has none), kept
////  unused; never defined, so never compiled. The body run now is below it)
#ifdef NICOSTAN_THE_HAND_PARTIALS_BODY_BEFORE_THE_A1_FIX_OF_25_NOV
namespace nico {
namespace chunked_functions {

class node_of_an_ordered_free_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks y_;
      const double* x_adjoints_;
      const long N_;
      const long rows_of_a_chunk_;

      node_of_an_ordered_free_run_by_chunks(const operand_run_by_chunks& y,
                                            const double* x_adjoints,
                                            const long N,
                                            const long rows_of_a_chunk)
          : stan::math::vari(0.0),
            y_(y),
            x_adjoints_(x_adjoints),
            N_(N),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            const long last_start = ((N_ - 1) / rows_of_a_chunk_) * rows_of_a_chunk_;
            //// (cut UN3, UN2's: a plain column of nodes, add_to_the_adjoint's own last case, its place chosen once)
            stan::math::vari* const* nodes = nullptr;
            if (y_.is_a_column && y_.has_vars && y_.of_operand == nullptr && y_.replayed_operation < 0 && !y_.reads_the_block
                && y_.vars == nullptr && y_.plain_adds == nullptr && y_.nodes != nullptr) {
                  nodes = y_.nodes;
            }
            for (long s = last_start; s >= 0; s -= rows_of_a_chunk_) {
                  const long e = std::min(N_, s + rows_of_a_chunk_);
                  if (nodes != nullptr) {
                        for (long i = e - 1; i >= s; i--) {
                              if (i > 0) {
                                    const double a = x_adjoints_[i] * y_.partials[i];
                                    nodes[i]->adj_ += a;
                                    nodes[i - 1]->adj_ += -a;
                              } else {
                                    nodes[0]->adj_ += x_adjoints_[0];
                              }
                        }
                        continue;
                  }
                  for (long i = e - 1; i >= s; i--) {
                        if (i > 0) {
                              const double a = x_adjoints_[i] * y_.partials[i];
                              y_.add_to_the_adjoint(i, a);
                              y_.add_to_the_adjoint(i - 1, -a);
                        } else {
                              y_.add_to_the_adjoint(0, x_adjoints_[0]);
                        }
                  }
            }

      }

};

template <typename T>
stan::plain_type_t<T> ordered_free_by_chunks(const T& y) {

      namespace ac = ::nico::auto_chunking;
      const long N = static_cast<long>(y.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(N, bytes_of_a_row_of<T>() + 16);
      operand_run_by_chunks y_o = operand_of(y, N);
      double* const x_values = ac::numbers_of_the_evaluation(N);
      double* const x_adjoints = ac::numbers_of_the_evaluation(N);
      double previous_y = 0.0;
      bool ordered = true;
      for (long s = 0; s < N; s += rows_of_a_chunk) {
            const long e = std::min(N, s + rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, e - s);
            for (long i = s; i < e; i++) {
                  const double y_i = y_o.value(i);
                  if (i == 0) {
                        x_values[0] = y_i;
                        y_o.partials[0] = 1.0;
                  } else {
                        if (!(y_i > previous_y)) ordered = false;
                        const double difference = y_i - previous_y;
                        x_values[i] = std::log(difference);
                        y_o.partials[i] = 1.0 / difference;
                  }
                  x_adjoints[i] = 0.0;
                  previous_y = y_i;
            }
      }
      //// (stock's check_ordered on the whole y, only when a chunk found a row out of order: it throws stock's message)
      if (!ordered) stan::math::check_ordered("stan::math::ordered_free", "Ordered variable", y);
      new node_of_an_ordered_free_run_by_chunks(y_o, x_adjoints, N, rows_of_a_chunk);
      //// (x holds no rows of its own: a handle onto the engine's operation over x_values and x_adjoints)
      stan::plain_type_t<T> x;
      ac::storage_of(x).nico_hold(ac::hold_an_arena_column_with_adjoints(x_values, x_adjoints, N, 1), N);
      return x;

}

}  // namespace chunked_functions
}  // namespace nico
#endif

//// (agent 095, 25 Nov, A1 fix of #3's scan 21:4x: stock's ordered_free has no partials of its own; its gradient is
////  Stan's autodiff through the subtraction and log of each row. So each chunk runs those same Stan calls in stock's
////  order, x[0] = y[0], x[i] = log(y[i] - y[i - 1]), and no partial is written here. x's N vars sit in the store of the
////  evaluation (taken once for the call) and x views them, as the engine's view_of_the_parameters does)
namespace nico {
namespace chunked_functions {

//// (agent 095, 22:0x, Enzo's words via #2: "Stan's own calls under nested autodiff, with the inside_the_engine guard
////  held for the chunk". x's N values and adjoints sit in the store of the evaluation (the engine holds x over them).
////  The one node's reverse runs, chunk by chunk from the last, stock's own x[0] = y[0], x[i] = log(y[i] - y[i - 1]) on
////  fresh vars of the chunk's rows (and the row before it) under nested autodiff, seeds each x[i] with its adjoint and
////  runs Stan's own reverse of the nested tape; the adjoints that gives the y rows are added to y. No partial is
////  derived by hand)
class node_of_an_ordered_free_by_nested_autodiff final : public stan::math::vari {

public:
      operand_run_by_chunks y_;
      const double* x_adjoints_;
      stan::math::var* y_of_a_chunk_;
      const long N_;
      const long rows_of_a_chunk_;

      node_of_an_ordered_free_by_nested_autodiff(const operand_run_by_chunks& y,
                                                 const double* x_adjoints,
                                                 stan::math::var* y_of_a_chunk,
                                                 const long N,
                                                 const long rows_of_a_chunk)
          : stan::math::vari(0.0),
            y_(y),
            x_adjoints_(x_adjoints),
            y_of_a_chunk_(y_of_a_chunk),
            N_(N),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            const long last_start = ((N_ - 1) / rows_of_a_chunk_) * rows_of_a_chunk_;
            //// (cut OF1: the nested tape of each chunk below on numbers. Each of its nodes has one consumer, so its grad()
            ////  is Stan's own callbacks from the last row back: rev/fun/log.hpp:93-96, a.adj += vi.adj / a.val, and
            ////  rev/core/operator_subtraction.hpp:72-76, avi->adj += vi.adj; bvi->adj -= vi.adj. The same numbers in the
            ////  same order of the adds; acc reads the node's own piece y_of_a_chunk_ as numbers, no node made)
            double* const acc = reinterpret_cast<double*>(y_of_a_chunk_);
            for (long s = last_start; s >= 0; s -= rows_of_a_chunk_) {
                  const long e = std::min(N_, s + rows_of_a_chunk_);
                  const long first = (s == 0) ? 0 : s - 1;
                  for (long r = first; r < e; r++) acc[r - first] = 0.0;
                  //// (stock: x[0] = y_ref[0], row 0 itself, its adjoint added before the grad())
                  if (s == 0) acc[0] += x_adjoints_[0];
                  for (long i = e - 1; i >= std::max(s, 1L); i--) {
                        //// (stock: x.coeffRef(i) = log(y_ref.coeff(i) - y_ref.coeff(i - 1)): the log's callback, then the
                        ////  subtraction's)
                        const double g = x_adjoints_[i] / (y_.value(i) - y_.value(i - 1));
                        acc[i - first] += g;
                        acc[i - 1 - first] -= g;
                  }
                  for (long r = first; r < e; r++) y_.add_to_the_adjoint(r, acc[r - first]);
            }
#if 0
            //// (the nested tape of each chunk of before OF1, kept, never compiled)
            for (long s = last_start; s >= 0; s -= rows_of_a_chunk_) {
                  const long e = std::min(N_, s + rows_of_a_chunk_);
                  const long first = (s == 0) ? 0 : s - 1;
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  for (long r = first; r < e; r++) new (&y_of_a_chunk_[r - first]) stan::math::var(y_.value(r));
                  for (long i = s; i < e; i++) {
                        if (i == 0) {
                              //// (stock: x[0] = y_ref[0], the same var)
                              y_of_a_chunk_[0].vi_->adj_ += x_adjoints_[0];
                        } else {
                              //// (stock: x.coeffRef(i) = log(y_ref.coeff(i) - y_ref.coeff(i - 1)))
                              stan::math::var x_i = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                                    return stan::math::log(y_of_a_chunk_[i - first] - y_of_a_chunk_[i - 1 - first]);
                              });
                              x_i.vi_->adj_ = x_adjoints_[i];
                        }
                  }
                  //// (Stan's own reverse of the nested tape only)
                  stan::math::grad();
                  for (long r = first; r < e; r++) y_.add_to_the_adjoint(r, y_of_a_chunk_[r - first].adj());
            }
#endif

      }

};

template <typename T>
stan::plain_type_t<T> ordered_free_by_chunks(const T& y) {

      namespace ac = ::nico::auto_chunking;
      const long N = static_cast<long>(y.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(N, bytes_of_a_row_of<T>() + 16);
      //// (y's values read chunk by chunk: their nodes in the store of the evaluation, taken once)
      operand_run_by_chunks y_o = operand_of(y, N);
      //// (stock: check_ordered("stan::math::ordered_free", "Ordered variable", y_ref), chunk by chunk on the values;
      ////  a row out of order: stock's own check on the whole y throws stock's message)
      bool every_row_is_ordered = true;
      for (long s = 0; s < N; s += rows_of_a_chunk) {
            const long m = std::min(N - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            for (long i = (s == 0 ? 1 : s); i < s + m; i++) {
                  every_row_is_ordered = every_row_is_ordered && (y_o.value(i) > y_o.value(i - 1));
            }
      }
      if (!every_row_is_ordered) stan::math::check_ordered("stan::math::ordered_free", "Ordered variable", y);
      //// (x's values: stock's own x[0] = y[0], x[i] = log(y[i] - y[i - 1]) on the numbers; x's adjoints zero; both in
      ////  the store of the evaluation, taken once; the chunk's y vars of the reverse: one piece of the store, taken once)
      double* const x_values = ac::numbers_of_the_evaluation(N);
      double* const x_adjoints = ac::numbers_of_the_evaluation(N);
      static_assert(sizeof(stan::math::var) == sizeof(double), "a var is one node's pointer, one number");
      stan::math::var* const y_of_a_chunk
          = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(rows_of_a_chunk + 1));
      for (long s = 0; s < N; s += rows_of_a_chunk) {
            const long m = std::min(N - s, rows_of_a_chunk);
            for (long i = s; i < s + m; i++) {
                  x_values[i] = (i == 0) ? y_o.value(0) : stan::math::log(y_o.value(i) - y_o.value(i - 1));
                  x_adjoints[i] = 0.0;
            }
      }
      new node_of_an_ordered_free_by_nested_autodiff(y_o, x_adjoints, y_of_a_chunk, N, rows_of_a_chunk);
      //// (x holds no rows of its own: a handle onto the engine's operation over x_values and x_adjoints)
      stan::plain_type_t<T> x;
      ac::storage_of(x).nico_hold(ac::hold_an_arena_column_with_adjoints(x_values, x_adjoints, N, 1), N);
      return x;

}

//// (agent 095's 21:5x body, every chunk's calls on the main tape, kept, never compiled)
#ifdef NICOSTAN_THE_MAIN_TAPE_BODY_OF_AGENT_095_BEFORE_NESTED_AUTODIFF_22_0X
template <typename T>
stan::plain_type_t<T> ordered_free_by_chunks(const T& y) {

      namespace ac = ::nico::auto_chunking;
      const long N = static_cast<long>(y.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(N, bytes_of_a_row_of<T>() + 16);
      //// (y's vars read chunk by chunk: their nodes in the store of the evaluation, taken once)
      operand_run_by_chunks y_o = operand_of(y, N);
      if (y_o.reads_the_block) {
            ac::never_run_unchunked("ordered_free (y is a read of the nuisance block: it has no vars for Stan's own calls)",
                                    N);
      }
      //// (stock's y_ref.coeff(i), read from y's store)
      const auto y_of_the_row = [&](const long i) -> stan::math::var {
            if (y_o.vars != nullptr) return y_o.vars[i * y_o.stride];
            return stan::math::var(y_o.nodes[i]);
      };
      //// (stock: check_ordered("stan::math::ordered_free", "Ordered variable", y_ref), chunk by chunk on the values;
      ////  a row out of order: stock's own check on the whole y throws stock's message)
      bool ordered = true;
      for (long s = 0; s < N; s += rows_of_a_chunk) {
            const long m = std::min(N - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            for (long i = (s == 0 ? 1 : s); i < s + m; i++) {
                  ordered = ordered && (y_o.value(i) > y_o.value(i - 1));
            }
      }
      if (!ordered) stan::math::check_ordered("stan::math::ordered_free", "Ordered variable", y);
      //// (stock: plain_type_t<EigVec> x(k); its N vars in the store of the evaluation, taken once for the call)
      static_assert(sizeof(stan::math::var) == sizeof(double), "a var is one node's pointer, one number");
      stan::math::var* const x_vars = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(N));
      for (long s = 0; s < N; s += rows_of_a_chunk) {
            const long m = std::min(N - s, rows_of_a_chunk);
            //// (inside the chunk: every Stan call below runs Stan's own body)
            ac::inside_the_engine in_a_chunk;
            for (long i = s; i < s + m; i++) {
                  if (i == 0) {
                        //// (stock: x[0] = y_ref[0])
                        new (&x_vars[0]) stan::math::var(y_of_the_row(0));
                  } else {
                        //// (stock: x.coeffRef(i) = log(y_ref.coeff(i) - y_ref.coeff(i - 1)))
                        new (&x_vars[i]) stan::math::var(stan::math::log(y_of_the_row(i) - y_of_the_row(i - 1)));
                  }
            }
      }
      //// (x reads its vars where they are, in the store of the evaluation: a writer takes a buffer of its own first)
      stan::plain_type_t<T> x;
      ac::storage_of(x).nico_view(x_vars, N);
      return x;

}
#endif

}  // namespace chunked_functions
}  // namespace nico
