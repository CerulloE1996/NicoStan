#pragma once
//// add_diag of a matrix (of vars or numbers) and a vector or scalar (of vars or numbers), at least one of them vars,
//// chunk by chunk (his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of
//// stan/math/prim/fun/add_diag.hpp. Stock: out = mat; out.diagonal().array() += to_add, so element (i, j) of the
//// result is mat(i, j), plus to_add(i) (or the scalar to_add) when i == j and i < min(R, C); its reverse: each
//// element's adjoint goes into mat(i, j), and a diagonal element's adjoint also into to_add(i) (or the scalar). The
//// result's values and adjoints sit in the store of the evaluation made once (numbers_of_the_evaluation); each of its
//// columns is held by the engine over its piece of them (hold_an_arena_column_with_adjoints), so the result holds no
//// elements of its own (Result: stock's own return type, given by the wiring). The elements are cut at the
//// calculator's chunk size (rows_of_a_chunk_by_the_calculator). One node, made before the result is returned, so its
//// reverse runs after every reader of the result. Nothing about a model.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/add_diag_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stochastic_column_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <algorithm>
#include <cstring>
#include <type_traits>

namespace nico {
namespace chunked_functions {

//// A1 + memory that does not grow like stock's (#2's rulings 21:44 and 22:08, Enzo 22:1x "make sure it doesnt grow
//// with N"; agent 099, 25 Nov; the text above is of before it): stock's add_diag has no partials of its own (prim/fun
//// only); its gradient is Stan's autodiff through its two statements, out = mat (each element mat(i, j) itself, or a
//// number made a var by Stan's own constructor) and out.diagonal().array() += to_add (Stan's own operator+= on each
//// diagonal element). Forward: those two statements on the numbers, chunk by chunk (the copy over every element,
//// then the diagonal), into the result's values in the store of the evaluation made once; the result is held over its
//// values and adjoints (hold_a_matrix_over_two_stores_of_the_evaluation, functions/stochastic_column_constrain.hpp:27).
//// One node on the main tape, made before the result is held (so its reverse runs after every reader). Its reverse,
//// chunk by chunk from the last, holding inside_the_engine (operations_piece_00.hpp:2271): the chunk's own vars of
//// mat's elements and of to_add made in a nested_rev_autodiff, stock's two statements on them through
//// chunked_var::stans_own_body (Stan's own copy and operator+=), each element of out seeded with its adjoint, Stan's
//// grad() on the nested tape, then each var's adj added into its operand; the nested tape is freed before the next
//// chunk (as functions/poisson_binomial_log_probs.hpp:94-140). No partial is written by hand and no vari of a chunk
//// stays on the main tape. The chunk's vars sit in one piece of the store of the evaluation taken once for the call.
template <bool m_has_vars, bool a_has_vars, bool a_is_a_scalar>
class node_of_add_diag_by_stans_own_body final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks m_;
      operand_run_by_chunks a_;
      const double* result_adjoints_;
      stan::math::var* vars_of_a_chunk_;
      const long rows_;
      const long cols_;
      const long length_of_the_diagonal_;
      const long elements_of_a_chunk_;
      //// (cut NT4: the forward calculator call's site, reopened in chain() so the diagonal nested scopes charge it)
      const std::uintptr_t forward_nt1_site_;

      node_of_add_diag_by_stans_own_body(const matrix_operand_run_by_chunks& m,
                                         const operand_run_by_chunks& a,
                                         const double* result_adjoints,
                                         stan::math::var* vars_of_a_chunk,
                                         const long rows,
                                         const long cols,
                                         const long length_of_the_diagonal,
                                         const long elements_of_a_chunk,
                                         const std::uintptr_t forward_nt1_site)
          : stan::math::vari(0.0),
            m_(m),
            a_(a),
            result_adjoints_(result_adjoints),
            vars_of_a_chunk_(vars_of_a_chunk),
            rows_(rows),
            cols_(cols),
            length_of_the_diagonal_(length_of_the_diagonal),
            elements_of_a_chunk_(elements_of_a_chunk),
            forward_nt1_site_(forward_nt1_site) {}

      void chain() final {

            //// (cut AD4: Stan's rev/core/operator_addition.hpp chain() callbacks on doubles: every element of m takes
            ////  result_adjoints_[k] and every diagonal element adds result_adjoints_[d + d * rows_] to a_; zero
            ////  nested_rev_autodiff. Original nested_rev_autodiff block preserved in else)
            constexpr bool ad4_number_callbacks = true;
            const long c = elements_of_a_chunk_;
            const long L = length_of_the_diagonal_;
            if constexpr (ad4_number_callbacks) {
                  if constexpr (m_has_vars) {
                        const long elements = rows_ * cols_;
                        if (m_.nodes == nullptr && m_.adjoints != nullptr) {
                              for (long s = 0; s < elements; s += c) {
                                    const long e = std::min(elements, s + c);
                                    Eigen::Map<Eigen::Array<double, -1, 1>>(m_.adjoints + s, e - s)
                                        += Eigen::Map<const Eigen::Array<double, -1, 1>>(result_adjoints_ + s, e - s);
                              }
                        } else {
                              for (long s = 0; s < elements; s += c) {
                                    const long e = std::min(elements, s + c);
                                    for (long k = s; k < e; k++) m_.add_to_the_adjoint(k, result_adjoints_[k]);
                              }
                        }
                  }
                  if constexpr (a_has_vars) {
                        const long diagonal_chunks = (L + c - 1) / c;
                        if constexpr (a_is_a_scalar) {
                              double sum_diag = 0.0;
                              for (long q = diagonal_chunks - 1; q >= 0; q--) {
                                    const long s = q * c;
                                    const long m = std::min(L - s, c);
                                    for (long t = 0; t < m; t++) {
                                          const long d = s + t;
                                          sum_diag += result_adjoints_[d + d * rows_];
                                    }
                              }
                              a_.node->adj_ += sum_diag;
                        } else {
                              for (long q = diagonal_chunks - 1; q >= 0; q--) {
                                    const long s = q * c;
                                    const long m = std::min(L - s, c);
                                    for (long t = 0; t < m; t++) {
                                          const long d = s + t;
                                          a_.add_to_the_adjoint(d, result_adjoints_[d + d * rows_]);
                                    }
                              }
                        }
                  }
                  return;
            }
            using V = stan::math::var;
            V* const m_vars = vars_of_a_chunk_;
            V* const a_vars = vars_of_a_chunk_ + c;
            V* const out = vars_of_a_chunk_ + 2 * c;
            V* const a_scalar = vars_of_a_chunk_ + 3 * c;
            //// (cut AD2, dba69e16's design 08:4x: only the L = min(R, C) diagonal elements make vars in Stan's own body,
            ////  so the nested body runs over the diagonal alone, in chunks of c; every other element of m takes its one
            ////  add, the result's adjoint, in one pass that steps over the diagonal. The old pass over all R C elements,
            ////  a nested tape and grad() per chunk of R C, is kept below as a comment)
            if constexpr (m_has_vars) {
                  //// (by the calculator's chunks of c over k, the row i and column j stepped from the chunk's first k,
                  ////  as the old pass stepped them: the same adds in the same order)
                  const long elements = rows_ * cols_;
                  if (m_.nodes == nullptr && m_.adjoints != nullptr) {
                        //// (cut AD3: m's adjoints one piece: each column segment of the chunk one or two adds of Maps,
                        ////  before and after its diagonal place, as stock's one adj() += ret.adj(); the column worked out
                        ////  once a segment; the same one add an element, in the same order)
                        for (long s = 0; s < elements; s += c) {
                              const long e = std::min(elements, s + c);
                              long k = s;
                              while (k < e) {
                                    const long j = k / rows_;
                                    const long column_end = std::min(e, (j + 1) * rows_);
                                    const long d = j < L ? j * rows_ + j : -1;
                                    if (d >= k && d < column_end) {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(m_.adjoints + k, d - k)
                                              += Eigen::Map<const Eigen::Array<double, -1, 1>>(result_adjoints_ + k, d - k);
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(m_.adjoints + d + 1, column_end - d - 1)
                                              += Eigen::Map<const Eigen::Array<double, -1, 1>>(result_adjoints_ + d + 1,
                                                                                               column_end - d - 1);
                                    } else {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(m_.adjoints + k, column_end - k)
                                              += Eigen::Map<const Eigen::Array<double, -1, 1>>(result_adjoints_ + k,
                                                                                               column_end - k);
                                    }
                                    k = column_end;
                              }
                        }
                  } else {
                        for (long s = 0; s < elements; s += c) {
                              const long e = std::min(elements, s + c);
                              long i = s % rows_;
                              long j = s / rows_;
                              for (long k = s; k < e; k++, i = (i + 1 == rows_) ? 0 : i + 1, j += (i == 0) ? 1 : 0) {
                                    if (i == j && i < L) continue;
                                    m_.add_to_the_adjoint(k, result_adjoints_[k]);
                              }
                        }
                  }
            }
            const long diagonal_chunks = (L + c - 1) / c;
            //// (cut NT4: reopen the forward calculator slot for the diagonal nested chunks, putting the caller's back on exit)
            const the_callers_open_calculator_slot_kept nt4_slot(forward_nt1_site_, elements_of_a_chunk_);
            for (long q = diagonal_chunks - 1; q >= 0; q--) {
                  const long s = q * c;
                  const long m = std::min(L - s, c);
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  ::nico::chunked_var::stans_own_body([&]() -> double {
                        if constexpr (a_is_a_scalar && a_has_vars) {
                              new (a_scalar) V(a_.number);
                        }
                        for (long t = 0; t < m; t++) {
                              const long d = s + t;
                              const long k = d + d * rows_;
                              if constexpr (m_has_vars) {
                                    new (&m_vars[t]) V(m_.value(k));
                                    new (&out[t]) V(m_vars[t]);
                              } else {
                                    new (&out[t]) V(m_.value(k));
                              }
                              if constexpr (a_is_a_scalar && a_has_vars) {
                                    out[t] += a_scalar[0];
                              } else if constexpr (a_has_vars) {
                                    new (&a_vars[t]) V(a_.value(d));
                                    out[t] += a_vars[t];
                              } else {
                                    out[t] += a_.value(d);
                              }
                              out[t].vi_->adj_ = result_adjoints_[k];
                        }
                        stan::math::grad();
                        return 0.0;
                  });
                  for (long t = 0; t < m; t++) {
                        const long d = s + t;
                        if constexpr (m_has_vars) m_.add_to_the_adjoint(d + d * rows_, m_vars[t].adj());
                        if constexpr (a_has_vars && !a_is_a_scalar) a_.add_to_the_adjoint(d, a_vars[t].adj());
                  }
                  if constexpr (a_is_a_scalar && a_has_vars) a_.node->adj_ += a_scalar[0].adj();
            }
            return;
#if 0  //// (the old pass over all R C elements, kept for comparison, not compiled)
            const long elements = rows_ * cols_;
            const long chunks = (elements + c - 1) / c;
            for (long q = chunks - 1; q >= 0; q--) {
                  const long s = q * c;
                  const long m = std::min(elements - s, c);
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  ::nico::chunked_var::stans_own_body([&]() -> double {
                        if constexpr (a_is_a_scalar && a_has_vars) {
                              new (a_scalar) V(a_.number);
                        }
                        //// (the row i and column j of element k, stepped from the first of the chunk, no division a element)
                        long i = s % rows_;
                        long j = s / rows_;
                        for (long t = 0; t < m; t++, i = (i + 1 == rows_) ? 0 : i + 1, j += (i == 0) ? 1 : 0) {
                              const long k = s + t;
                              const bool on_the_diagonal = (i == j) && i < length_of_the_diagonal_;
                              //// (off the diagonal stock's out is a copy of the same vari, with no node of its own: nothing
                              ////  to run; its adjoint is added to mat's below, as the shared vari would take it)
                              if (!on_the_diagonal) continue;
                              //// (stock: out = mat)
                              if constexpr (m_has_vars) {
                                    new (&m_vars[t]) V(m_.value(k));
                                    new (&out[t]) V(m_vars[t]);
                              } else {
                                    new (&out[t]) V(m_.value(k));
                              }
                              //// (stock: out.diagonal().array() += to_add)
                              if (on_the_diagonal) {
                                    if constexpr (a_is_a_scalar && a_has_vars) {
                                          out[t] += a_scalar[0];
                                    } else if constexpr (a_has_vars) {
                                          new (&a_vars[t]) V(a_.value(i));
                                          out[t] += a_vars[t];
                                    } else {
                                          out[t] += a_.value(i);
                                    }
                              }
                              out[t].vi_->adj_ = result_adjoints_[k];
                        }
                        stan::math::grad();
                        return 0.0;
                  });
                  long i = s % rows_;
                  long j = s / rows_;
                  for (long t = 0; t < m; t++, i = (i + 1 == rows_) ? 0 : i + 1, j += (i == 0) ? 1 : 0) {
                        const long k = s + t;
                        const bool on_the_diagonal = (i == j) && i < length_of_the_diagonal_;
                        if constexpr (m_has_vars) m_.add_to_the_adjoint(k, on_the_diagonal ? m_vars[t].adj() : result_adjoints_[k]);
                        if constexpr (a_has_vars && !a_is_a_scalar) {
                              if (on_the_diagonal) a_.add_to_the_adjoint(i, a_vars[t].adj());
                        }
                  }
                  if constexpr (a_is_a_scalar && a_has_vars) a_.node->adj_ += a_scalar[0].adj();
            }
#endif

      }

};

template <typename Result, typename T_m, typename T_a>
Result add_diag_by_chunks(const T_m& mat,
                          const T_a& to_add) {

      namespace ac = ::nico::auto_chunking;
      const long rows = static_cast<long>(mat.rows());
      const long cols = static_cast<long>(mat.cols());
      const long length_of_the_diagonal = std::min(rows, cols);
      //// (stock's own check, stan/math/prim/fun/add_diag.hpp: a vector to_add has one element for each of the diagonal)
      if constexpr (stan::is_vector<T_a>::value) {
            stan::math::check_consistent_size("add_diag", "number of elements of to_add", to_add,
                                              static_cast<size_t>(length_of_the_diagonal));
      }
      const long elements = rows * cols;
      //// (the calculator's chunk size; its second argument is not read, operands_of_a_function_run_by_chunks.hpp:22-31)
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements, 32);
      //// (cut NT4: keep this forward calculator site so chain()'s diagonal nested scopes charge it before the seal)
      std::uintptr_t forward_nt1_site = 0;
      if (::nico::made_once_per_chain::this_thread_has_a_chain()) {
            const ::nico::made_once_per_chain::state_of_a_chain& chain = ::nico::made_once_per_chain::state_of_this_chain();
            if (!chain.is_sealed && chain.nt1_table != nullptr && chain.nt1_open_call >= 0
                && chain.nt1_open_call < chain.nt1_capacity) {
                  forward_nt1_site = chain.nt1_table[3 * chain.nt1_open_call];
            }
      }
      matrix_operand_run_by_chunks m_o = matrix_operand_of(mat);
      //// (cut KP2c: no store of partials; the node's replay reads to_add's values in the reverse, so a column of
      ////  numbers is kind 3, copied into the store chunk by chunk below, and never read from a gone temporary)
      constexpr int kind_of_to_add
          = (!stan::is_stan_scalar<std::decay_t<T_a>>::value && stan::is_constant_all<T_a>::value) ? 3 : 1;
      operand_run_by_chunks a_o = operand_of(to_add, length_of_the_diagonal, kind_of_to_add);
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            fill_the_elements_of(m_o, mat, s, std::min(elements, s + elements_of_a_chunk) - s);
      }
      for (long s = 0; s < length_of_the_diagonal; s += elements_of_a_chunk) {
            fill_the_rows_of(a_o, to_add, s, std::min(length_of_the_diagonal, s + elements_of_a_chunk) - s);
      }
      double* const result_values = ac::numbers_of_the_evaluation(elements);
      double* const result_adjoints = ac::numbers_of_the_evaluation(elements);
      //// (forward, stock: out = mat, then out.diagonal().array() += to_add, on the numbers)
      const bool m_direct_vals = (m_o.nodes == nullptr && m_o.values != nullptr);
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            const long e = std::min(elements, s + elements_of_a_chunk);
            if (e > s) {
                  std::memset(result_adjoints + s, 0, static_cast<std::size_t>(e - s) * sizeof(double));
                  if (m_direct_vals) {
                        std::memcpy(result_values + s, m_o.values + s, static_cast<std::size_t>(e - s) * sizeof(double));
                  } else {
                        for (long k = s; k < e; k += 1L) {
                              result_values[k] = m_o.value(k);
                        }
                  }
            }
      }
      for (long s = 0; s < length_of_the_diagonal; s += elements_of_a_chunk) {
            const long e = std::min(length_of_the_diagonal, s + elements_of_a_chunk);
            for (long i = s; i < e; i++) result_values[i * (rows + 1)] += a_o.value(i);
      }
      static_assert(sizeof(stan::math::var) == sizeof(double), "a var is one node's pointer, one number");
      //// (cut AD4: chain() runs Stan's rev/core/operator_addition.hpp callbacks on doubles, so no vars_of_a_chunk needed)
      constexpr bool ad4_number_callbacks = true;
      stan::math::var* const vars_of_a_chunk
          = ad4_number_callbacks ? nullptr
                                 : reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(3 * elements_of_a_chunk + 1));
      constexpr bool m_has_vars = !stan::is_constant_all<T_m>::value;
      constexpr bool a_has_vars = !stan::is_constant_all<T_a>::value;
      constexpr bool a_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_a>>::value;
      // (void)(new node_of_add_diag_by_stans_own_body<m_has_vars, a_has_vars, a_is_a_scalar>(
      //     m_o, a_o, result_adjoints, vars_of_a_chunk, rows, cols, length_of_the_diagonal, elements_of_a_chunk));
      (void)(new node_of_add_diag_by_stans_own_body<m_has_vars, a_has_vars, a_is_a_scalar>(m_o, a_o, result_adjoints,
                                                                                           vars_of_a_chunk, rows, cols,
                                                                                           length_of_the_diagonal,
                                                                                           elements_of_a_chunk,
                                                                                           forward_nt1_site));
      Result out;
      hold_a_matrix_over_two_stores_of_the_evaluation(out, result_values, result_adjoints, rows, cols);
      return out;

}

#ifdef NICOSTAN_THE_MAIN_TAPE_VERSION_OF_AGENT_099_OF_BEFORE_ENZOS_RULING_OF_22_1X
//// (agent 099's 22:0x version, kept, never compiled: it ran Stan's copy and operator+= on the main tape)
//// A1 (#2's ruling 21:44, #3's QC 21:5x; agent 099, 25 Nov; the text above is of before it): stock's add_diag has no
//// partials of its own (prim/fun only, no vari, no callback); its gradient is Stan's autodiff through its two
//// statements. So each chunk now runs those statements as Stan's own calls, in stock's order:
////   Eigen::Matrix<return_type_t<T_m, T_a>, -1, -1> out = mat;   (each element mat(i, j) itself: a var copied, its
////                                                                  own node; a number made a var by Stan's own
////                                                                  constructor, as Eigen's assignment makes it)
////   out.diagonal().array() += to_add;                            (each diagonal element Stan's own operator+=)
//// chunk by chunk over the elements, then over the diagonal (stock runs the copy first, then the diagonal). The
//// result's vars sit in the store of the evaluation made once (numbers_of_the_evaluation, one var one node's pointer,
//// as functions/ordered_free.hpp:137-138 keeps its x), and out reads them where they are, by the engine's own read of
//// vars in place (read_of_the_parameters, operations_piece_02.hpp:164-192: held columns or rows over them when cut).
//// No node of this file's own: no partial is written here. The hand adjoints are kept below, never compiled.
template <typename Result, typename T_m, typename T_a>
Result add_diag_by_chunks(const T_m& mat,
                          const T_a& to_add) {

      namespace ac = ::nico::auto_chunking;
      const long rows = static_cast<long>(mat.rows());
      const long cols = static_cast<long>(mat.cols());
      const long length_of_the_diagonal = std::min(rows, cols);
      //// (stock's own check, stan/math/prim/fun/add_diag.hpp: a vector to_add has one element for each of the diagonal)
      if constexpr (stan::is_vector<T_a>::value) {
            stan::math::check_consistent_size("add_diag", "number of elements of to_add", to_add,
                                              static_cast<size_t>(length_of_the_diagonal));
      }
      const long elements = rows * cols;
      //// (the calculator's chunk size: one element reads the operand's element and writes the result's var)
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements, bytes_of_a_row_of<T_m>() + 8);
      static_assert(sizeof(stan::math::var) == sizeof(double), "a var is one node's pointer, one number");
      stan::math::var* const x = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(elements));
      //// (mat is a plain column-major matrix the engine does not hold (the wiring's gate): its own elements, read where
      ////  they are; element k at k)
      const auto* const mat_elements = mat.data();
      //// (stock: out = mat)
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            const long e = std::min(elements, s + elements_of_a_chunk);
            ac::inside_the_engine in_a_chunk;
            for (long k = s; k < e; k++) {
                  new (&x[k]) stan::math::var(mat_elements[k]);
            }
      }
      //// (stock: out.diagonal().array() += as_array_or_scalar(as_column_vector_or_scalar(to_add)); diagonal element i at
      ////  i (rows + 1))
      if constexpr (stan::is_stan_scalar<std::decay_t<T_a>>::value) {
            for (long s = 0; s < length_of_the_diagonal; s += elements_of_a_chunk) {
                  const long e = std::min(length_of_the_diagonal, s + elements_of_a_chunk);
                  ac::inside_the_engine in_a_chunk;
                  for (long i = s; i < e; i++) {
                        x[i * (rows + 1)] += to_add;
                  }
            }
      } else {
            //// (to_add's own elements, as Stan's own body reads them)
            const auto* const to_add_elements = to_add.data();
            for (long s = 0; s < length_of_the_diagonal; s += elements_of_a_chunk) {
                  const long e = std::min(length_of_the_diagonal, s + elements_of_a_chunk);
                  ac::inside_the_engine in_a_chunk;
                  for (long i = s; i < e; i++) {
                        x[i * (rows + 1)] += to_add_elements[i];
                  }
            }
      }
      //// (out reads its vars where they are, in the store of the evaluation)
      Result out;
      ac::read_of_the_parameters(out, x, rows, cols);
      return out;

}
#endif

#ifdef NICOSTAN_THE_HAND_ADJOINTS_OF_BEFORE_THE_A1_RULING_OF_21_44
//// (the hand adjoints of before #2's A1 ruling of 21:44, kept, never compiled)
class node_of_add_diag_run_by_chunks final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks m_;
      operand_run_by_chunks a_;
      const double* result_adjoints_;
      const long rows_;
      const long cols_;
      const long length_of_the_diagonal_;
      const long elements_of_a_chunk_;

      node_of_add_diag_run_by_chunks(const matrix_operand_run_by_chunks& m,
                                     const operand_run_by_chunks& a,
                                     const double* result_adjoints,
                                     const long rows,
                                     const long cols,
                                     const long length_of_the_diagonal,
                                     const long elements_of_a_chunk)
          : stan::math::vari(0.0),
            m_(m),
            a_(a),
            result_adjoints_(result_adjoints),
            rows_(rows),
            cols_(cols),
            length_of_the_diagonal_(length_of_the_diagonal),
            elements_of_a_chunk_(elements_of_a_chunk) {}

      void chain() final {

            const long elements = rows_ * cols_;
            for (long s = 0; s < elements; s += elements_of_a_chunk_) {
                  const long e = std::min(elements, s + elements_of_a_chunk_);
                  long i = s % rows_;
                  long j = s / rows_;
                  for (long k = s; k < e; k++, i = (i + 1 == rows_) ? 0 : i + 1, j += (i == 0) ? 1 : 0) {
                        const double g = result_adjoints_[k];
                        if (m_.has_vars) m_.add_to_the_adjoint(k, g);
                        if (a_.has_vars && i == j && i < length_of_the_diagonal_) {
                              if (a_.is_a_column) {
                                    a_.add_to_the_adjoint(i, g);
                              } else {
                                    a_.node->adj_ += g;
                              }
                        }
                  }
            }

      }

};

template <typename Result, typename T_m, typename T_a>
Result add_diag_by_chunks(const T_m& mat,
                          const T_a& to_add) {

      namespace ac = ::nico::auto_chunking;
      using storage_of_the_result = Eigen::DenseStorage<stan::math::var, -1, -1, -1, 0>;
      const long rows = static_cast<long>(mat.rows());
      const long cols = static_cast<long>(mat.cols());
      const long length_of_the_diagonal = std::min(rows, cols);
      //// (stock's own check, stan/math/prim/fun/add_diag.hpp: a vector to_add has one element for each of the diagonal)
      if constexpr (stan::is_vector<T_a>::value) {
            stan::math::check_consistent_size("add_diag", "number of elements of to_add", to_add,
                                              static_cast<size_t>(length_of_the_diagonal));
      }
      const long elements = rows * cols;
      //// (the calculator's chunk size; its second argument is not read, operands_of_a_function_run_by_chunks.hpp:22-31,
      ////  passed as functions/append_row.hpp passes it)
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements, 32);
      matrix_operand_run_by_chunks m_o = matrix_operand_of(mat);
      operand_run_by_chunks a_o = operand_of(to_add, length_of_the_diagonal);
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            fill_the_elements_of(m_o, mat, s, std::min(elements, s + elements_of_a_chunk) - s);
      }
      for (long s = 0; s < length_of_the_diagonal; s += elements_of_a_chunk) {
            fill_the_rows_of(a_o, to_add, s, std::min(length_of_the_diagonal, s + elements_of_a_chunk) - s);
      }
      double* const result_values = ac::numbers_of_the_evaluation(elements);
      double* const result_adjoints = ac::numbers_of_the_evaluation(elements);
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            const long e = std::min(elements, s + elements_of_a_chunk);
            long i = s % rows;
            long j = s / rows;
            for (long k = s; k < e; k++, i = (i + 1 == rows) ? 0 : i + 1, j += (i == 0) ? 1 : 0) {
                  double v = m_o.value(k);
                  if (i == j && i < length_of_the_diagonal) v += a_o.value(i);
                  result_values[k] = v;
                  result_adjoints[k] = 0.0;
            }
      }
      (void)(new node_of_add_diag_run_by_chunks(m_o, a_o, result_adjoints, rows, cols, length_of_the_diagonal,
                                                elements_of_a_chunk));
      //// (the result holds no elements of its own: each column a handle onto the engine's operation over its piece of
      ////  the values and adjoints, as stan/math/prim/fun/add_diag.hpp's held columns are given to out)
      Result out;
      auto& out_st = reinterpret_cast<storage_of_the_result&>(out);
      out_st.nico_wait(rows, cols);
      for (long j = 0; j < cols; j++) {
            const std::uintptr_t h
                = ac::hold_an_arena_column_with_adjoints(result_values + j * rows, result_adjoints + j * rows, rows, 1);
            ac::operation_is_shared(h);
            ac::a_vector_holds_the_operation(h);
            out_st.nico_hold_the_column(j, h);
      }
      return out;

}
#endif

}  // namespace chunked_functions
}  // namespace nico
