#pragma once
//// One elementwise function of a pair of operands (a vectorised binary scalar function: atan2, pow, hypot, fdim,
//// fmod, beta, lbeta ...), chunk by chunk, the one design as functions/elementwise_function_run_by_chunks.hpp: each
//// name's own file gives Stan's own scalar maths of that name (its rev/fun file: the value, and the two partials its
//// reverse adds); this file runs it over the rows chunk by chunk. Each operand is a column (of vars or of numbers) or
//// one number or one var. The result's values and adjoints, and each var operand's partials (one a row), sit in the
//// store of the evaluation made once; the result is returned as a vector the engine holds over its values and
//// adjoints. One node, made before the result is returned: its reverse adds the result's adjoint times each partial
//// into each var operand (a column row by row; one var takes the sum over the rows), chunk by chunk.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (whether the name's Of gives Stan's own adds, adjoint_of_a and adjoint_of_b (adjoint, a, b, value), each the
////  right-hand side of its rev/fun file's a.adj() += ... / b.adj() += ... as written there)
template <typename Of, typename = void>
struct of_gives_stans_own_adds : std::false_type {};
template <typename Of>
struct of_gives_stans_own_adds<Of, std::void_t<decltype(Of::adjoint_of_a(0.0, 0.0, 0.0, 0.0)),
                                               decltype(Of::adjoint_of_b(0.0, 0.0, 0.0, 0.0))>> : std::true_type {};

//// (whether the name's Of gives both partials at once, partials_of_a_and_b(a, b, value, pa, pb), as its rev/fun
////  file's reverse does when both are vars: a term both partials share is computed once, as there)
template <typename Of, typename = void>
struct of_gives_both_partials : std::false_type {};
template <typename Of>
struct of_gives_both_partials<Of, std::void_t<decltype(Of::partials_of_a_and_b(0.0, 0.0, 0.0,
                                                                                std::declval<double&>(),
                                                                                std::declval<double&>()))>>
    : std::true_type {};
//// (cut PR1, cdb946f3's 14:0x: whether the name's Of gives Stan's own adds when both operands are vars, as its rev
////  file's both-vars arm writes them, adjoints_of_a_and_b(adjoint, a, b, value, da, db): a shared term once, each add
////  grouped as there; tested first where both are vars)
template <typename Of, typename = void>
struct of_gives_stans_own_pair_adds : std::false_type {};
template <typename Of>
struct of_gives_stans_own_pair_adds<Of, std::void_t<decltype(Of::adjoints_of_a_and_b(0.0, 0.0, 0.0, 0.0,
                                                                                      std::declval<double&>(),
                                                                                      std::declval<double&>()))>>
    : std::true_type {};
template <typename Of, typename = void>
struct of_has_pair_value_chunk : std::false_type {};
template <typename Of>
struct of_has_pair_value_chunk<Of, std::void_t<decltype(Of::value_chunk_vv(static_cast<const double*>(nullptr),
                                                                           static_cast<const double*>(nullptr),
                                                                           static_cast<double*>(nullptr),
                                                                           0L)),
                                               decltype(Of::value_chunk_vs(static_cast<const double*>(nullptr),
                                                                           0.0,
                                                                           static_cast<double*>(nullptr),
                                                                           0L)),
                                               decltype(Of::value_chunk_sv(0.0,
                                                                           static_cast<const double*>(nullptr),
                                                                           static_cast<double*>(nullptr),
                                                                           0L))>>
    : std::true_type {};
template <typename Of, typename = void>
struct of_has_pair_adjoint_a_chunk : std::false_type {};
template <typename Of>
struct of_has_pair_adjoint_a_chunk<Of, std::void_t<decltype(Of::adjoint_a_chunk_vv(static_cast<const double*>(nullptr),
                                                                                   static_cast<const double*>(nullptr),
                                                                                   static_cast<const double*>(nullptr),
                                                                                   static_cast<const double*>(nullptr),
                                                                                   static_cast<double*>(nullptr),
                                                                                   0L,
                                                                                   false)),
                                                   decltype(Of::adjoint_a_chunk_vs(static_cast<const double*>(nullptr),
                                                                                   static_cast<const double*>(nullptr),
                                                                                   0.0,
                                                                                   static_cast<const double*>(nullptr),
                                                                                   static_cast<double*>(nullptr),
                                                                                   0L,
                                                                                   false))>>
    : std::true_type {};
template <typename Of, typename = void>
struct of_has_pair_adjoint_b_chunk : std::false_type {};
template <typename Of>
struct of_has_pair_adjoint_b_chunk<Of, std::void_t<decltype(Of::adjoint_b_chunk_vv(static_cast<const double*>(nullptr),
                                                                                   static_cast<const double*>(nullptr),
                                                                                   static_cast<const double*>(nullptr),
                                                                                   static_cast<const double*>(nullptr),
                                                                                   static_cast<double*>(nullptr),
                                                                                   0L,
                                                                                   false)),
                                                   decltype(Of::adjoint_b_chunk_sv(static_cast<const double*>(nullptr),
                                                                                   0.0,
                                                                                   static_cast<const double*>(nullptr),
                                                                                   static_cast<const double*>(nullptr),
                                                                                   static_cast<double*>(nullptr),
                                                                                   0L,
                                                                                   false))>>
    : std::true_type {};
template <typename Of, typename = void>
struct of_has_pair_adjoint_scalar_a_chunk : std::false_type {};
template <typename Of>
struct of_has_pair_adjoint_scalar_a_chunk<Of, std::void_t<decltype(Of::adjoint_scalar_a_chunk_sv(static_cast<const double*>(nullptr),
                                                                                                 0.0,
                                                                                                 static_cast<const double*>(nullptr),
                                                                                                 static_cast<const double*>(nullptr),
                                                                                                 0L))>>
    : std::true_type {};
template <typename Of, typename = void>
struct of_has_pair_adjoint_scalar_b_chunk : std::false_type {};
template <typename Of>
struct of_has_pair_adjoint_scalar_b_chunk<Of, std::void_t<decltype(Of::adjoint_scalar_b_chunk_vs(static_cast<const double*>(nullptr),
                                                                                                 static_cast<const double*>(nullptr),
                                                                                                 0.0,
                                                                                                 static_cast<const double*>(nullptr),
                                                                                                 0L))>>
    : std::true_type {};

//// (each partial is taken in the reverse, from the row's a, b and value, Stan's own partials of that name: no stored
////  partials, the same maths computed once)
template <typename Of>
class node_of_an_elementwise_function_of_a_pair_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks& a_;
      operand_run_by_chunks& b_;
      const double* result_values_;
      const double* result_adjoints_;
      const long rows_;
      const long rows_of_a_chunk_;

      node_of_an_elementwise_function_of_a_pair_run_by_chunks(const operand_run_by_chunks& a,
                                                              const operand_run_by_chunks& b,
                                                              const double* result_values,
                                                              const double* result_adjoints,
                                                              const long rows,
                                                              const long rows_of_a_chunk)
          : stan::math::vari(0.0),
            a_(a_record_in_the_store_of_the_evaluation(a)),
            b_(a_record_in_the_store_of_the_evaluation(b)),
            result_values_(result_values),
            result_adjoints_(result_adjoints),
            rows_(rows),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            double sum_of_a = 0.0;
            double sum_of_b = 0.0;
            //// (an arena column at stride 1 (a bounded parameter's values and gradient where they are) or a column of
            ////  numbers (its store of kind 3): its values, and its gradient, read through one pointer taken once a chunk,
            ////  the gradient zeroed where first written once for the whole read before the adds, as add_to_the_adjoint
            ////  does at its first add; so no element pays value()'s five tests or add_to_the_adjoint's four. Every other
            ////  kind (a read of the parameters, a replayed operation, a function of an operand, a scalar) keeps value()
            ////  and add_to_the_adjoint an element, as before)
            //// (cut PR1, #3's design: each operand's values and the place of its adds taken once, before the chunks, in
            ////  value()'s and add_to_the_adjoint's own order (a function of an operand: none; a replayed operation:
            ////  replay_values, replay_adjoints; a block read at stride 1: block_values, block_gradient; a column of
            ////  numbers: numbers), so a replay (a bounded parameter held by the engine) also takes the loops chosen once a
            ////  chunk, and the mirror (b with vars, a with none) has its own loop below)
            const auto values_of = [](const operand_run_by_chunks& o) -> const double* {
                  if (!o.is_a_column || o.of_operand != nullptr) return nullptr;
                  if (o.replayed_operation >= 0) return o.replay_values;
                  if (o.reads_the_block) return o.stride == 1 ? o.block_values : nullptr;
                  if (o.vars != nullptr || o.has_vars) return nullptr;
                  return o.numbers;
            };
            const auto adds_of = [](const operand_run_by_chunks& o) -> double* {
                  if (!o.has_vars || !o.is_a_column || o.of_operand != nullptr) return nullptr;
                  if (o.replayed_operation >= 0) return o.replay_adjoints;
                  if (o.reads_the_block && o.stride == 1) return o.block_gradient;
                  return nullptr;
            };
            //// (cut PR2: a plain column of nodes, value()'s and add_to_the_adjoint()'s own last case (operands
            ////  :155-205), its node pointers taken once here, as UN2 in the unary node)
            const auto nodes_of = [](const operand_run_by_chunks& o) -> stan::math::vari* const* {
                  if (!o.is_a_column || !o.has_vars || o.of_operand != nullptr || o.replayed_operation >= 0) return nullptr;
                  if (o.reads_the_block || o.vars != nullptr || o.plain_values != nullptr || o.plain_adds != nullptr) return nullptr;
                  return o.nodes;
            };
            stan::math::vari* const* const a_nodes = nodes_of(a_);
            stan::math::vari* const* const b_nodes = nodes_of(b_);
            const double* const a_values = values_of(a_);
            const double* const b_values = values_of(b_);
            double* const a_gradient = adds_of(a_);
            double* const b_gradient = adds_of(b_);
            //// (cut EF-PAIR: in place of the zeroing of each block read whole here, each chunk's engine call below zeroes
            ////  its rows where first written, or records them for this node to assign; a's call first, then b's)
            const bool a_chunks_decide = a_gradient != nullptr && a_.replayed_operation < 0
                                         && a_.gradient_zeroed_where_first_written == false;
            const bool b_chunks_decide = b_gradient != nullptr && b_.replayed_operation < 0
                                         && b_.gradient_zeroed_where_first_written == false;
            const bool a_has_rows = a_.has_vars && a_.is_a_column;
            const bool b_has_rows = b_.has_vars && b_.is_a_column;
            auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            for (long s = 0; s < rows_; s += rows_of_a_chunk_) {
                  const long e = std::min(rows_, s + rows_of_a_chunk_);
                  //// (cut EF-PAIR: the loops below write a and b element by element, so a may assign only when b's span
                  ////  is known not to meet a's rows (b's call gave true after a's had recorded them, or b holds no rows),
                  ////  and b only when a's rows were recorded before b's call (a decides by its chunks, or holds no
                  ////  rows); a call that gave true but may not assign has written no zeros, so its rows are filled
                  ////  with 0 here, the write the whole-read zeroing made before, and are added into)
                  const bool a_true = a_chunks_decide
                                      && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, a_gradient + s, e - s);
                  const bool b_true = b_chunks_decide
                                      && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, b_gradient + s, e - s);
                  const bool a_assigns = a_true && (b_has_rows == false || (b_chunks_decide && b_true));
                  const bool b_assigns = b_true && (a_has_rows == false || a_chunks_decide);
                  if (a_true && a_assigns == false) std::fill(a_gradient + s, a_gradient + e, 0.0);
                  if (b_true && b_assigns == false) std::fill(b_gradient + s, b_gradient + e, 0.0);
                  const auto put_into_a = [&](const long i, const double x) {
                        if (a_assigns) {
                              a_gradient[i] = x;
                        } else {
                              a_gradient[i] += x;
                        }
                  };
                  const auto put_into_b = [&](const long i, const double x) {
                        if (b_assigns) {
                              b_gradient[i] = x;
                        } else {
                              b_gradient[i] += x;
                        }
                  };
                  //// (the case of the chunk chosen once a chunk, not an element: both columns of vars read in place, or
                  ////  a's in place with b holding no vars; each loop makes the same adds, from the same partials or
                  ////  Stan's own adds, as the loop of every element below, which keeps every other case)
                  if (a_gradient != nullptr && b_gradient != nullptr) {
                        if constexpr (of_has_pair_adjoint_a_chunk<Of>::value && of_has_pair_adjoint_b_chunk<Of>::value) {
                              if (a_values != nullptr && b_values != nullptr) {
                                    const long chunk_len = e - s;
                                    const bool disjoint_spans = (b_gradient + e <= a_gradient + s)
                                                                || (a_gradient + e <= b_gradient + s);
                                    Of::adjoint_a_chunk_vv(result_adjoints_ + s,
                                                           a_values + s,
                                                           b_values + s,
                                                           result_values_ + s,
                                                           a_gradient + s,
                                                           chunk_len,
                                                           a_assigns);
                                    Of::adjoint_b_chunk_vv(result_adjoints_ + s,
                                                           a_values + s,
                                                           b_values + s,
                                                           result_values_ + s,
                                                           b_gradient + s,
                                                           chunk_len,
                                                           b_assigns && disjoint_spans);
                                    continue;
                              }
                        }
                        for (long i = s; i < e; i += 1L) {
                              const double av = a_values[i];
                              const double bv = b_values[i];
                              const double r = result_adjoints_[i];
                              if constexpr (of_gives_stans_own_pair_adds<Of>::value) {
                                    //// (cut PR1: Stan's own adds of the both-vars arm)
                                    double da = 0.0;
                                    double db = 0.0;
                                    Of::adjoints_of_a_and_b(r, av, bv, result_values_[i], da, db);
                                    put_into_a(i, da);
                                    put_into_b(i, db);
                              } else if constexpr (of_gives_both_partials<Of>::value) {
                                    double pa = 0.0;
                                    double pb = 0.0;
                                    Of::partials_of_a_and_b(av, bv, result_values_[i], pa, pb);
                                    put_into_a(i, r * pa);
                                    put_into_b(i, r * pb);
                              } else if constexpr (of_gives_stans_own_adds<Of>::value) {
                                    put_into_a(i, Of::adjoint_of_a(r, av, bv, result_values_[i]));
                                    put_into_b(i, Of::adjoint_of_b(r, av, bv, result_values_[i]));
                              } else {
                                    put_into_a(i, r * Of::partial_of_a(av, bv, result_values_[i]));
                                    put_into_b(i, r * Of::partial_of_b(av, bv, result_values_[i]));
                              }
                        }
                        continue;
                  }
                  if (a_gradient != nullptr && b_.has_vars == false) {
                        if constexpr (of_has_pair_adjoint_a_chunk<Of>::value) {
                              if (a_values != nullptr) {
                                    const long chunk_len = e - s;
                                    if (b_values != nullptr) {
                                          Of::adjoint_a_chunk_vv(result_adjoints_ + s,
                                                                 a_values + s,
                                                                 b_values + s,
                                                                 result_values_ + s,
                                                                 a_gradient + s,
                                                                 chunk_len,
                                                                 a_assigns);
                                          continue;
                                    } else if (b_.is_a_column == false) {
                                          Of::adjoint_a_chunk_vs(result_adjoints_ + s,
                                                                 a_values + s,
                                                                 b_.number,
                                                                 result_values_ + s,
                                                                 a_gradient + s,
                                                                 chunk_len,
                                                                 a_assigns);
                                          continue;
                                    }
                              }
                        }
                        for (long i = s; i < e; i += 1L) {
                              const double av = a_values[i];
                              const double bv = b_values != nullptr ? b_values[i] : b_.value(i);
                              const double r = result_adjoints_[i];
                              if constexpr (of_gives_stans_own_adds<Of>::value) {
                                    put_into_a(i, Of::adjoint_of_a(r, av, bv, result_values_[i]));
                              } else {
                                    put_into_a(i, r * Of::partial_of_a(av, bv, result_values_[i]));
                              }
                        }
                        continue;
                  }
                  //// (cut PR1: the mirror, b's adds in place with a holding no vars, the same add as b's line below)
                  if (b_gradient != nullptr && a_.has_vars == false) {
                        if constexpr (of_has_pair_adjoint_b_chunk<Of>::value) {
                              if (b_values != nullptr) {
                                    const long chunk_len = e - s;
                                    if (a_values != nullptr) {
                                          Of::adjoint_b_chunk_vv(result_adjoints_ + s,
                                                                 a_values + s,
                                                                 b_values + s,
                                                                 result_values_ + s,
                                                                 b_gradient + s,
                                                                 chunk_len,
                                                                 b_assigns);
                                          continue;
                                    } else if (a_.is_a_column == false) {
                                          Of::adjoint_b_chunk_sv(result_adjoints_ + s,
                                                                 a_.number,
                                                                 b_values + s,
                                                                 result_values_ + s,
                                                                 b_gradient + s,
                                                                 chunk_len,
                                                                 b_assigns);
                                          continue;
                                    }
                              }
                        }
                        for (long i = s; i < e; i += 1L) {
                              const double av = a_values != nullptr ? a_values[i] : a_.value(i);
                              const double bv = b_values[i];
                              const double r = result_adjoints_[i];
                              if constexpr (of_gives_stans_own_adds<Of>::value) {
                                    put_into_b(i, Of::adjoint_of_b(r, av, bv, result_values_[i]));
                              } else {
                                    put_into_b(i, r * Of::partial_of_b(av, bv, result_values_[i]));
                              }
                        }
                        continue;
                  }
                  if (a_gradient != nullptr && b_.has_vars && b_.is_a_column == false) {
                        if constexpr (of_has_pair_adjoint_a_chunk<Of>::value && of_has_pair_adjoint_scalar_b_chunk<Of>::value) {
                              if (a_values != nullptr) {
                                    const long chunk_len = e - s;
                                    Of::adjoint_a_chunk_vs(result_adjoints_ + s,
                                                           a_values + s,
                                                           b_.number,
                                                           result_values_ + s,
                                                           a_gradient + s,
                                                           chunk_len,
                                                           a_assigns);
                                    sum_of_b += Of::adjoint_scalar_b_chunk_vs(result_adjoints_ + s,
                                                                              a_values + s,
                                                                              b_.number,
                                                                              result_values_ + s,
                                                                              chunk_len);
                                    continue;
                              }
                        }
                  }
                  if (b_gradient != nullptr && a_.has_vars && a_.is_a_column == false) {
                        if constexpr (of_has_pair_adjoint_b_chunk<Of>::value && of_has_pair_adjoint_scalar_a_chunk<Of>::value) {
                              if (b_values != nullptr) {
                                    const long chunk_len = e - s;
                                    Of::adjoint_b_chunk_sv(result_adjoints_ + s,
                                                           a_.number,
                                                           b_values + s,
                                                           result_values_ + s,
                                                           b_gradient + s,
                                                           chunk_len,
                                                           b_assigns);
                                    sum_of_a += Of::adjoint_scalar_a_chunk_sv(result_adjoints_ + s,
                                                                              a_.number,
                                                                              b_values + s,
                                                                              result_values_ + s,
                                                                              chunk_len);
                                    continue;
                              }
                        }
                  }
                  if (a_.has_vars == false && a_values != nullptr && b_.has_vars && b_.is_a_column == false) {
                        if constexpr (of_has_pair_adjoint_scalar_b_chunk<Of>::value) {
                              sum_of_b += Of::adjoint_scalar_b_chunk_vs(result_adjoints_ + s,
                                                                        a_values + s,
                                                                        b_.number,
                                                                        result_values_ + s,
                                                                        e - s);
                              continue;
                        }
                  }
                  if (b_.has_vars == false && b_values != nullptr && a_.has_vars && a_.is_a_column == false) {
                        if constexpr (of_has_pair_adjoint_scalar_a_chunk<Of>::value) {
                              sum_of_a += Of::adjoint_scalar_a_chunk_sv(result_adjoints_ + s,
                                                                        a_.number,
                                                                        b_values + s,
                                                                        result_values_ + s,
                                                                        e - s);
                              continue;
                        }
                  }
                  //// (cut PR2: both operands plain columns of nodes, read and added through their node pointers; av and
                  ////  bv read first, then a's add and b's, the generic loop's order, so x + x adds as before)
                  if (a_nodes != nullptr && b_nodes != nullptr) {
                        for (long i = s; i < e; i++) {
                              const double av = a_nodes[i]->val_;
                              const double bv = b_nodes[i]->val_;
                              const double r = result_adjoints_[i];
                              if constexpr (of_gives_stans_own_pair_adds<Of>::value) {
                                    //// (cut PR1: Stan's own adds of the both-vars arm)
                                    double da = 0.0;
                                    double db = 0.0;
                                    Of::adjoints_of_a_and_b(r, av, bv, result_values_[i], da, db);
                                    a_nodes[i]->adj_ += da;
                                    b_nodes[i]->adj_ += db;
                              } else if constexpr (of_gives_both_partials<Of>::value) {
                                    double pa = 0.0;
                                    double pb = 0.0;
                                    Of::partials_of_a_and_b(av, bv, result_values_[i], pa, pb);
                                    a_nodes[i]->adj_ += r * pa;
                                    b_nodes[i]->adj_ += r * pb;
                              } else if constexpr (of_gives_stans_own_adds<Of>::value) {
                                    const double da = Of::adjoint_of_a(r, av, bv, result_values_[i]);
                                    a_nodes[i]->adj_ += da;
                                    const double db = Of::adjoint_of_b(r, av, bv, result_values_[i]);
                                    b_nodes[i]->adj_ += db;
                              } else {
                                    const double da = r * Of::partial_of_a(av, bv, result_values_[i]);
                                    a_nodes[i]->adj_ += da;
                                    const double db = r * Of::partial_of_b(av, bv, result_values_[i]);
                                    b_nodes[i]->adj_ += db;
                              }
                        }
                        continue;
                  }
                  //// (cut PR2: a plain column of nodes for a, with b holding no vars, and the mirror)
                  if (a_nodes != nullptr && !b_.has_vars) {
                        for (long i = s; i < e; i++) {
                              const double av = a_nodes[i]->val_;
                              const double bv = b_values != nullptr ? b_values[i] : b_.value(i);
                              const double r = result_adjoints_[i];
                              if constexpr (of_gives_stans_own_adds<Of>::value) {
                                    a_nodes[i]->adj_ += Of::adjoint_of_a(r, av, bv, result_values_[i]);
                              } else {
                                    a_nodes[i]->adj_ += r * Of::partial_of_a(av, bv, result_values_[i]);
                              }
                        }
                        continue;
                  }
                  if (b_nodes != nullptr && !a_.has_vars) {
                        for (long i = s; i < e; i++) {
                              const double av = a_values != nullptr ? a_values[i] : a_.value(i);
                              const double bv = b_nodes[i]->val_;
                              const double r = result_adjoints_[i];
                              if constexpr (of_gives_stans_own_adds<Of>::value) {
                                    b_nodes[i]->adj_ += Of::adjoint_of_b(r, av, bv, result_values_[i]);
                              } else {
                                    b_nodes[i]->adj_ += r * Of::partial_of_b(av, bv, result_values_[i]);
                              }
                        }
                        continue;
                  }
                  for (long i = s; i < e; i++) {
                        const double av = a_values != nullptr ? a_values[i] : a_.value(i);
                        const double bv = b_values != nullptr ? b_values[i] : b_.value(i);
                        const double r = result_adjoints_[i];
                        if constexpr (of_gives_stans_own_pair_adds<Of>::value || of_gives_both_partials<Of>::value) {
                              //// (both operands hold vars: both at once, the shared term once; cut PR1: Stan's own adds of
                              ////  the both-vars arm when the name gives them, else r times both partials)
                              if (a_.has_vars && b_.has_vars) {
                                    double da = 0.0;
                                    double db = 0.0;
                                    if constexpr (of_gives_stans_own_pair_adds<Of>::value) {
                                          Of::adjoints_of_a_and_b(r, av, bv, result_values_[i], da, db);
                                    } else {
                                          double pa = 0.0;
                                          double pb = 0.0;
                                          Of::partials_of_a_and_b(av, bv, result_values_[i], pa, pb);
                                          da = r * pa;
                                          db = r * pb;
                                    }
                                    if (a_gradient != nullptr) {
                                          put_into_a(i, da);
                                    } else if (a_.is_a_column) {
                                          a_.add_to_the_adjoint(i, da);
                                    } else {
                                          sum_of_a += da;
                                    }
                                    if (b_gradient != nullptr) {
                                          put_into_b(i, db);
                                    } else if (b_.is_a_column) {
                                          b_.add_to_the_adjoint(i, db);
                                    } else {
                                          sum_of_b += db;
                                    }
                                    continue;
                              }
                        }
                        //// (a name whose Of gives Stan's own add of its rev/fun file as written there,
                        ////  adjoint_of_a / adjoint_of_b (adjoint, a, b, value), has it used as written; any other
                        ////  name keeps r times its partial; chosen at compile time)
                        if (a_.has_vars) {
                              // const double d = r * Of::partial_of_a(av, bv, result_values_[i]);
                              double d;
                              if constexpr (of_gives_stans_own_adds<Of>::value) {
                                    d = Of::adjoint_of_a(r, av, bv, result_values_[i]);
                              } else {
                                    d = r * Of::partial_of_a(av, bv, result_values_[i]);
                              }
                              if (a_gradient != nullptr) {
                                    put_into_a(i, d);
                              } else if (a_.is_a_column) {
                                    a_.add_to_the_adjoint(i, d);
                              } else {
                                    sum_of_a += d;
                              }
                        }
                        if (b_.has_vars) {
                              // const double d = r * Of::partial_of_b(av, bv, result_values_[i]);
                              double d;
                              if constexpr (of_gives_stans_own_adds<Of>::value) {
                                    d = Of::adjoint_of_b(r, av, bv, result_values_[i]);
                              } else {
                                    d = r * Of::partial_of_b(av, bv, result_values_[i]);
                              }
                              if (b_gradient != nullptr) {
                                    put_into_b(i, d);
                              } else if (b_.is_a_column) {
                                    b_.add_to_the_adjoint(i, d);
                              } else {
                                    sum_of_b += d;
                              }
                        }
                  }
            }
            //// (cut EF-PAIR: every chunk's rows are now zeroed where first written or assigned, so the flags are set
            ////  once, after the chunks, as the whole-read zeroing set them before)
            if (a_chunks_decide) a_.gradient_zeroed_where_first_written = true;
            if (b_chunks_decide) b_.gradient_zeroed_where_first_written = true;
            if (a_.has_vars && !a_.is_a_column) a_.node->adj_ += sum_of_a;
            if (b_.has_vars && !b_.is_a_column) b_.node->adj_ += sum_of_b;

      }

};

template <typename T>
long rows_of_an_operand_of_a_pair(const T& x) {

      if constexpr (stan::is_stan_scalar<std::decay_t<T>>::value) {
            (void)x;
            return -1;
      } else {
            return static_cast<long>(x.size());
      }

}

template <typename A, typename B>
bool elementwise_of_a_pair_runs_by_chunks(const A& a,
                                          const B& b) {

      if constexpr (is_an_operand_of_a_function_of_a_pair<A>() && is_an_operand_of_a_function_of_a_pair<B>()
                    && !stan::is_constant_all<A, B>::value
                    && !(stan::is_stan_scalar<std::decay_t<A>>::value && stan::is_stan_scalar<std::decay_t<B>>::value)) {
            namespace ac = ::nico::auto_chunking;
            //// (cut EFP_HELD1, of 4be88fe1's Bug #5: inside an open c09 loop chunk, or when either operand holds a
            ////  non-leaf engine operation (not a read of the real nuisance block, not a read of the parameters, not an
            ////  elementwise of an operand made here), this route is not taken and the call goes on to every_call_taken)
            if (::nico::made_once_per_chain::this_thread_has_a_chain()
                && (ac::c09_chunk_active_of_this_chain() & 1) != 0) {
                  return false;
            }
            const auto is_non_leaf_held = [](const auto& x) -> bool {
                  if constexpr (stan::is_eigen_col_vector<std::decay_t<decltype(x)>>::value
                                && stan::is_var<stan::value_type_t<std::decay_t<decltype(x)>>>::value
                                && std::is_same<std::decay_t<decltype(x)>, stan::plain_type_t<std::decay_t<decltype(x)>>>::value) {
                        const auto& storage_of_x = ac::storage_of(const_cast<std::decay_t<decltype(x)>&>(x));
                        if (storage_of_x.nico_holds_an_operation()) {
                              const ac::operation& op
                                  = ac::state_of_this_thread().pool[static_cast<long>(storage_of_x.nico_operation()) - 1];
                              const auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
                              const bool reads_the_real_block
                                  = op.reads_the_nuisance_block && op.nuisance_values != nullptr
                                    && op.nuisance_gradient != nullptr && block != nullptr
                                    && block->values != nullptr && block->size > 0
                                    && op.nuisance_values >= block->values
                                    && op.nuisance_values < block->values + block->size;
                              const bool a_leaf = reads_the_real_block || is_a_read_of_the_parameters(op)
                                                  || op.forward == &forward_of_an_elementwise_of_an_operand;
                              if (!a_leaf) return true;
                        }
                  }
                  return false;
            };
            if (is_non_leaf_held(a) || is_non_leaf_held(b)) return false;
            const long ra = rows_of_an_operand_of_a_pair(a);
            const long rb = rows_of_an_operand_of_a_pair(b);
            const long R = ra >= 0 ? ra : rb;
            if (ra >= 0 && rb >= 0 && ra != rb) return false;
            return R > 0 && runs_by_chunks(R) && ac::rows_are_cut(R) && rows_are_read_by_chunks(a)
                   && rows_are_read_by_chunks(b);
      } else {
            return false;
      }

}

//// (the operand's store; the partials are taken in the reverse from the row's a, b and value, so no operand takes a
////  partials store: kind 1, as sum's operand (operands :92-98), which operand_of gives no partials store. A column of
////  numbers is read again in the reverse, after the call returned and a temporary argument is gone: kind 3, its numbers
////  copied into the store of the evaluation chunk by chunk by fill_the_rows_of (operands :526-534, :581-586), as Stan's
////  own reverse callbacks copy a data operand they read into the arena)
template <typename T>
operand_run_by_chunks operand_of_a_function_of_a_pair(const T& x,
                                                      const long R) {

      if constexpr (!stan::is_stan_scalar<std::decay_t<T>>::value
                    && !stan::is_var<stan::scalar_type_t<std::decay_t<T>>>::value) {
            return operand_of(x, R, 3);
      } else {
            return operand_of(x, R, 1);
      }

}

//// (Of: the name's maths, static double value(double a, double b), static double partial_of_a(double a, double b,
////  double value), static double partial_of_b(double a, double b, double value): Stan's own scalar maths of that name;
////  R: the rows of the column operand)
template <typename Of, typename Result, typename A, typename B>
Result elementwise_of_a_pair_by_chunks(const A& a,
                                       const B& b) {

      namespace ac = ::nico::auto_chunking;
      const long ra = rows_of_an_operand_of_a_pair(a);
      const long R = ra >= 0 ? ra : rows_of_an_operand_of_a_pair(b);
      const long rows_of_a_chunk
          = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<A>() + bytes_of_a_row_of<B>() + 16);
      operand_run_by_chunks a_o = operand_of_a_function_of_a_pair(a, R);
      operand_run_by_chunks b_o = operand_of_a_function_of_a_pair(b, R);
      double* const result_values = ac::numbers_of_the_evaluation(R);
      double* const result_adjoints = ac::numbers_of_the_evaluation(R);
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            const long n = e - s;
            fill_the_rows_of(a_o, a, s, n);
            fill_the_rows_of(b_o, b, s, n);
            //// (each chunk's values as Stan's own body reads them, values_of_the_chunk: one Map in place (a column of
            ////  numbers, an arena column at stride 1) or the operand's piece of the one workspace, taken once a chunk, so
            ////  no element pays value()'s tests; a scalar operand is its one number, chosen at compile time)
            const auto a_of_the_chunk = values_of_the_chunk(a_o, a, s, n);
            const auto b_of_the_chunk = values_of_the_chunk(b_o, b, s, n);
            Eigen::Map<Eigen::Array<double, -1, 1>>(result_adjoints + s, n).setZero();
            constexpr bool a_is_scalar = stan::is_stan_scalar<std::decay_t<A>>::value;
            constexpr bool b_is_scalar = stan::is_stan_scalar<std::decay_t<B>>::value;
            if constexpr (of_has_pair_value_chunk<Of>::value && (a_is_scalar == false) && (b_is_scalar == false)) {
                  Of::value_chunk_vv(a_of_the_chunk.data(), b_of_the_chunk.data(), result_values + s, n);
            } else if constexpr (of_has_pair_value_chunk<Of>::value && (a_is_scalar == false) && b_is_scalar) {
                  Of::value_chunk_vs(a_of_the_chunk.data(), b_of_the_chunk, result_values + s, n);
            } else if constexpr (of_has_pair_value_chunk<Of>::value && a_is_scalar && (b_is_scalar == false)) {
                  Of::value_chunk_sv(a_of_the_chunk, b_of_the_chunk.data(), result_values + s, n);
            } else {
                  for (long i = 0; i < n; i += 1L) {
                        const double av = [&]() -> double {
                              if constexpr (a_is_scalar) return a_of_the_chunk;
                              else return a_of_the_chunk[i];
                        }();
                        const double bv = [&]() -> double {
                              if constexpr (b_is_scalar) return b_of_the_chunk;
                              else return b_of_the_chunk[i];
                        }();
                        result_values[s + i] = Of::value(av, bv);
                  }
            }
      }
      (void)(new node_of_an_elementwise_function_of_a_pair_run_by_chunks<Of>(a_o, b_o, result_values, result_adjoints,
                                                                             R, rows_of_a_chunk));
      //// (the result holds no rows of its own: a handle onto the engine's operation over its values and adjoints)
      Result result;
      ac::storage_of(result).nico_hold(ac::hold_an_arena_column_with_adjoints(result_values, result_adjoints, R, 1), R);
      return result;

}

}  // namespace chunked_functions
}  // namespace nico
