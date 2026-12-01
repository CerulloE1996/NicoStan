#pragma once
//// quad_form_diag(m, v) of a K x K matrix m and a vector v of K, either of vars, chunk by chunk (the one design, his
//// BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/fun/quad_form_diag.hpp
//// (v.asDiagonal() * m * v.asDiagonal(): element (i, j) is (v_i m_ij) v_j, two products of vars), run over the K K
//// elements in column-major order, chunk by chunk at the chunk size of the one calculator. Its reverse is those two
//// products' own: m_ij's adjoint += a v_i v_j, v_i's += a m_ij v_j, v_j's += a v_i m_ij, a the element's adjoint. m
//// and v are read as the gather route reads a source (functions/gather_of_a_container_run_by_chunks.hpp); the
//// result's values and adjoints sit in the store of the evaluation made once; the result is the caller's matrix,
//// filled in by reference with handles onto the two stores. One node, made before the result is filled in. The
//// decision is Rule 0's: the K K elements of the result against min(50, chunk_size), never K alone (the route kept
//// below it in prim/fun/quad_form_diag.hpp tests K > 50, one axis).
#include <NicoStan/auto_chunking_in_var/functions/gather_of_a_container_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_0.hpp>
#include <stan/math/prim/err.hpp>
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <algorithm>

namespace nico {
namespace chunked_functions {

#ifdef NICOSTAN_THE_HAND_ADJOINTS_OF_BEFORE_THE_A1_RULING_OF_21_44
//// (the hand adjoints of before #2's A1 ruling of 21:44, kept, never compiled)
class node_of_quad_form_diag_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks m_;
      operand_run_by_chunks v_;
      const double* result_adjoints_;
      const long K_;
      const long rows_of_a_chunk_;

      node_of_quad_form_diag_run_by_chunks(const operand_run_by_chunks& m,
                                           const operand_run_by_chunks& v,
                                           const double* result_adjoints,
                                           const long K,
                                           const long rows_of_a_chunk)
          : stan::math::vari(0.0),
            m_(m),
            v_(v),
            result_adjoints_(result_adjoints),
            K_(K),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            const long n = K_ * K_;
            //// (cut DIV5: i = k % K_ and j = k / K_ stepped with k instead of two integer divisions an element)
            long i_next = 0;
            long j_next = 0;
            for (long s = 0; s < n; s += rows_of_a_chunk_) {
                  const long e = std::min(n, s + rows_of_a_chunk_);
                  for (long k = s; k < e; k++) {
                        const long i = i_next;
                        const long j = j_next;
                        if (++i_next == K_) {
                              i_next = 0;
                              j_next++;
                        }
                        const double a = result_adjoints_[k];
                        const double v_i = v_.value(i);
                        const double v_j = v_.value(j);
                        const double m_ij = m_.value(k);
                        if (m_.has_vars) m_.add_to_the_adjoint(k, a * v_i * v_j);
                        if (v_.has_vars) {
                              v_.add_to_the_adjoint(i, a * m_ij * v_j);
                              v_.add_to_the_adjoint(j, a * v_i * m_ij);
                        }
                  }
            }

      }

};
#endif

template <typename M, typename V>
inline bool quad_form_diag_runs_by_chunks(const M& m,
                                          const V& v) {

      if constexpr (quad_form_diag_has_a_chunked_route<M, V>::value) {
            const long n = static_cast<long>(m.size());
            return n > 0 && runs_by_chunks_at_or_above_min_of_50_and_chunk_size(n) && source_of_a_gather_is_read_by_chunks(m)
                   && source_of_a_gather_is_read_by_chunks(v);
      } else {
            return false;
      }

}

//// A1 + memory that does not grow like stock's (#2's rulings 21:44 and 22:08, Enzo 22:1x "make sure it doesnt grow
//// with N"; agent 099, 25 Nov): stock's quad_form_diag has no partials of its own (prim/fun only); its body
//// v.asDiagonal() * x * v.asDiagonal() is evaluated by Eigen coefficient by coefficient in column-major order,
//// element (i, j) = (v(i) * x(i, j)) * v(j): two of Stan's own operator* per element (Eigen 3.4
//// ProductEvaluators.h, diagonal_product_evaluator_base). Forward: that same expression on the numbers, chunk by
//// chunk, into the result's values in the store of the evaluation made once; the result is held over its values and
//// adjoints (hold_the_result_over_two_stores, functions/gather_of_a_container_run_by_chunks.hpp:187). One node on the
//// main tape, made before the result is held (so its reverse runs after every reader). Its reverse, chunk by chunk
//// from the last, holding inside_the_engine (operations_piece_00.hpp:2271): the chunk's own vars of v(i), x(i, j) and
//// v(j) made in a nested_rev_autodiff, Stan's own two products on them through chunked_var::stans_own_body, each
//// product seeded with its element's adjoint, Stan's grad() on the nested tape, then each var's adj added into its
//// operand; the nested tape is freed before the next chunk (as functions/poisson_binomial_log_probs.hpp:94-140). No
//// partial is written by hand and no vari of a chunk stays on the main tape. The chunk's vars sit in one piece of the
//// store of the evaluation taken once for the call (4 vars an element of a chunk).
template <bool m_has_vars, bool v_has_vars>
class node_of_quad_form_diag_by_stans_own_body final : public stan::math::vari {

public:
      //// (cut NE2: the two operand records in the store of the evaluation made once, as node_of_a_function_run_by_chunks
      ////  keeps its K (operands_of_a_function_run_by_chunks.hpp:911-947), m_ and v_ the records themselves; held by
      ////  value they made the node more than min(50, chunk_size) numbers on Stan's arena, which the container rule stops)
      static constexpr long numbers_of_a_record = static_cast<long>((sizeof(operand_run_by_chunks) + sizeof(double) - 1)
                                                                    / sizeof(double));
      operand_run_by_chunks* const operands_;
      operand_run_by_chunks& m_;
      operand_run_by_chunks& v_;
      const double* result_adjoints_;
      stan::math::var* vars_of_a_chunk_;
      //// (cut QFD3: the K leaves of v, one an index a chunk reads, and the chunk that made each; rooms of the setup)
      stan::math::var* leaves_of_v_;
      long* chunk_of_the_leaf_;
      const long K_;
      const long rows_of_a_chunk_;

      node_of_quad_form_diag_by_stans_own_body(const operand_run_by_chunks& m,
                                               const operand_run_by_chunks& v,
                                               const double* result_adjoints,
                                               stan::math::var* vars_of_a_chunk,
                                               stan::math::var* leaves_of_v,
                                               long* chunk_of_the_leaf,
                                               const long K,
                                               const long rows_of_a_chunk)
          : stan::math::vari(0.0),
            operands_(reinterpret_cast<operand_run_by_chunks*>(::nico::auto_chunking::numbers_of_the_evaluation(2 * numbers_of_a_record))),
            m_(*::new (static_cast<void*>(operands_)) operand_run_by_chunks(m)),
            v_(*::new (static_cast<void*>(operands_ + 1)) operand_run_by_chunks(v)),
            result_adjoints_(result_adjoints),
            vars_of_a_chunk_(vars_of_a_chunk),
            leaves_of_v_(leaves_of_v),
            chunk_of_the_leaf_(chunk_of_the_leaf),
            K_(K),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            using V = stan::math::var;
            const long n = K_ * K_;
            const long c = rows_of_a_chunk_;
            const long chunks = (n + c - 1) / c;
            //// (cut QFD3: v's leaves in their own K room, one an index a chunk reads; before, two new leaves an element, kept:)
            // V* const v_i = vars_of_a_chunk_;
            V* const x_ij = vars_of_a_chunk_ + c;
            // V* const v_j = vars_of_a_chunk_ + 2 * c;
            V* const out = vars_of_a_chunk_ + 3 * c;
            V* const leaf = leaves_of_v_;
            long* const made_by = chunk_of_the_leaf_;
            if constexpr (v_has_vars) {
                  for (long i = 0; i < K_; i++) made_by[i] = -1;
            }
            //// (cut QDF1, QF1's pattern: each operand's place of its adds taken once, in add_to_the_adjoint's own order (a
            ////  function of an operand: none; a replay: replay_adjoints; a block read at stride 1: block_gradient, zeroed
            ////  where first written once, with its flag); nullptr keeps add_to_the_adjoint, its tests, an element)
            const auto adds_of = [](operand_run_by_chunks& o) -> double* {
                  if (!o.has_vars || !o.is_a_column || o.of_operand != nullptr) return nullptr;
                  if (o.replayed_operation >= 0) return o.replay_adjoints;
                  if (o.reads_the_block && o.stride == 1) {
                        if (!o.gradient_zeroed_where_first_written) {
                              o.zero_the_gradient_of_the_rows_where_first_written(0, o.rows_of_the_read);
                              o.gradient_zeroed_where_first_written = true;
                        }
                        return o.block_gradient;
                  }
                  return nullptr;
            };
            //// (cut QFD2, 3010afb6's design: the vector's whole read zeroed and recorded first, as today; the matrix, a
            ////  stride-1 block read, takes its adds' place with no zeroing, and each chunk asks the engine whether its
            ////  rows are first written, so the one write of each k assigns then, else adds; every other kind as today)
            double* const v_adds = adds_of(v_);
            double* m_adds = nullptr;
            bool the_chunks_decide = false;
            //// (the vector on add_to_the_adjoint zeroes its read at its first add, inside a chunk, so then the matrix
            ////  keeps adds_of, today's path: LOOP-QC's form of cdb946f3's aliasing FIX)
            if (m_.has_vars && m_.is_a_column && m_.of_operand == nullptr && m_.replayed_operation < 0 && m_.reads_the_block
                && m_.stride == 1 && (v_adds != nullptr || v_.has_vars == false)) {
                  m_adds = m_.block_gradient;
                  the_chunks_decide = m_.gradient_zeroed_where_first_written == false;
            } else {
                  m_adds = adds_of(m_);
            }
            auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            for (long q = chunks - 1; q >= 0; q--) {
                  const long s = q * c;
                  const long m = std::min(n - s, c);
                  const bool assigned = the_chunks_decide
                                        && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, m_adds + s, m);
                  //// (cut QFD4: the chunk's nested tape below on numbers. Every node of it has one consumer (the leaves of v
                  ////  excepted, read in creation order), so its grad() is Stan's own callbacks in reverse creation order:
                  ////  multiply_vv_vari::chain (rev/core/operator_multiplication.hpp:26-29), and for a number operand
                  ////  multiply_vd_vari (avi->adj += adj * bd) or the operand itself when that number is 1.0 (:103-117,
                  ////  :133-147), the same numbers. The leaf room and the x_ij piece are read as numbers, no node made)
                  double* const leaf_adjoints = reinterpret_cast<double*>(leaf);
                  double* const x_adjoints = reinterpret_cast<double*>(x_ij);
                  {
                        //// (the chunk's leaves of v, marked in creation order as before, each new one from 0)
                        if constexpr (v_has_vars) {
                              long i_next = s % K_;
                              long j_next = s / K_;
                              for (long t = 0; t < m; t++) {
                                    if (made_by[i_next] != q) {
                                          leaf_adjoints[i_next] = 0.0;
                                          made_by[i_next] = q;
                                    }
                                    if (made_by[j_next] != q) {
                                          leaf_adjoints[j_next] = 0.0;
                                          made_by[j_next] = q;
                                    }
                                    if (++i_next == K_) {
                                          i_next = 0;
                                          j_next++;
                                    }
                              }
                        }
                        //// (the grad(): from the chunk's last element back, each element's out node, then its t = v_i x_ij)
                        long i_back = (s + m - 1) % K_;
                        long j_back = (s + m - 1) / K_;
                        for (long t = m - 1; t >= 0; t--) {
                              const long k = s + t;
                              const double A = result_adjoints_[k];
                              const double v_i = v_.value(i_back);
                              const double v_j = v_.value(j_back);
                              const double x = m_.value(k);
                              if constexpr (v_has_vars && m_has_vars) {
                                    const double t_value = v_i * x;
                                    const double adjoint_of_t = v_j * A;
                                    leaf_adjoints[j_back] += t_value * A;
                                    leaf_adjoints[i_back] += x * adjoint_of_t;
                                    x_adjoints[t] = v_i * adjoint_of_t;
                              } else if constexpr (v_has_vars) {
                                    const double adjoint_of_t = v_j * A;
                                    leaf_adjoints[j_back] += (v_i * x) * A;
                                    leaf_adjoints[i_back] += adjoint_of_t * x;
                              } else {
                                    x_adjoints[t] = (A * v_j) * v_i;
                              }
                              if (i_back == 0) {
                                    i_back = K_ - 1;
                                    j_back--;
                              } else {
                                    i_back--;
                              }
                        }
                  }
#if 0
                  //// (the chunk's nested tape of before QFD4, kept, never compiled)
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  ::nico::chunked_var::stans_own_body([&]() -> double {
                        //// (cut DIV5: (i, j) of the chunk's first element found once, then stepped with t, instead of
                        ////  two integer divisions an element)
                        long i_next = s % K_;
                        long j_next = s / K_;
                        for (long t = 0; t < m; t++) {
                              const long k = s + t;
                              const long i = i_next;
                              const long j = j_next;
                              if (++i_next == K_) {
                                    i_next = 0;
                                    j_next++;
                              }
                              if constexpr (v_has_vars) {
                                    // new (&v_i[t]) V(v_.value(i));
                                    // new (&v_j[t]) V(v_.value(j));
                                    if (made_by[i] != q) {
                                          new (&leaf[i]) V(v_.value(i));
                                          made_by[i] = q;
                                    }
                                    if (made_by[j] != q) {
                                          new (&leaf[j]) V(v_.value(j));
                                          made_by[j] = q;
                                    }
                              }
                              if constexpr (m_has_vars) {
                                    new (&x_ij[t]) V(m_.value(k));
                              }
                              //// (stock, element (i, j): (v(i) * x(i, j)) * v(j))
                              if constexpr (v_has_vars && m_has_vars) {
                                    // new (&out[t]) V((v_i[t] * x_ij[t]) * v_j[t]);
                                    new (&out[t]) V((leaf[i] * x_ij[t]) * leaf[j]);
                              } else if constexpr (v_has_vars) {
                                    // new (&out[t]) V((v_i[t] * m_.value(k)) * v_j[t]);
                                    new (&out[t]) V((leaf[i] * m_.value(k)) * leaf[j]);
                              } else {
                                    new (&out[t]) V((v_.value(i) * x_ij[t]) * v_.value(j));
                              }
                              out[t].vi_->adj_ = result_adjoints_[k];
                        }
                        stan::math::grad();
                        return 0.0;
                  });
#endif
                  //// (cut DIV5: the same (i, j) stepping for the chunk's adjoints)
                  long i_of_the_adjoint = s % K_;
                  long j_of_the_adjoint = s / K_;
                  for (long t = 0; t < m; t++) {
                        const long k = s + t;
                        if constexpr (m_has_vars) {
                              if (m_adds != nullptr) {
                                    if (assigned) m_adds[k] = x_adjoints[t]; else m_adds[k] += x_adjoints[t];
                              } else {
                                    m_.add_to_the_adjoint(k, x_adjoints[t]);
                              }
                        }
                        if constexpr (v_has_vars) {
                              // if (v_adds != nullptr) {
                              //       v_adds[i_of_the_adjoint] += v_i[t].adj();
                              //       v_adds[j_of_the_adjoint] += v_j[t].adj();
                              // } else {
                              //       v_.add_to_the_adjoint(i_of_the_adjoint, v_i[t].adj());
                              //       v_.add_to_the_adjoint(j_of_the_adjoint, v_j[t].adj());
                              // }
                              //// (cut QFD3: each leaf's adjoint added once a chunk, at its first element; marked done
                              ////  with -2 - q, which no chunk number equals)
                              if (made_by[i_of_the_adjoint] == q) {
                                    made_by[i_of_the_adjoint] = -2 - q;
                                    if (v_adds != nullptr) {
                                          v_adds[i_of_the_adjoint] += leaf_adjoints[i_of_the_adjoint];
                                    } else {
                                          v_.add_to_the_adjoint(i_of_the_adjoint, leaf_adjoints[i_of_the_adjoint]);
                                    }
                              }
                              if (made_by[j_of_the_adjoint] == q) {
                                    made_by[j_of_the_adjoint] = -2 - q;
                                    if (v_adds != nullptr) {
                                          v_adds[j_of_the_adjoint] += leaf_adjoints[j_of_the_adjoint];
                                    } else {
                                          v_.add_to_the_adjoint(j_of_the_adjoint, leaf_adjoints[j_of_the_adjoint]);
                                    }
                              }
                        }
                        if (++i_of_the_adjoint == K_) {
                              i_of_the_adjoint = 0;
                              j_of_the_adjoint++;
                        }
                  }
            }
            //// (cut QFD2: every chunk's rows of the matrix now zeroed where first written or assigned, so its flag once here)
            if (the_chunks_decide) m_.gradient_zeroed_where_first_written = true;

      }

};

template <typename R, typename M, typename V>
inline void quad_form_diag_by_chunks(R& result,
                                     const M& m,
                                     const V& v) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_square("quad_form_diag", "mat", m);
      stan::math::check_size_match("quad_form_diag", "rows of mat", m.rows(), "size of vec", v.size());
      const long K = static_cast<long>(m.rows());
      const long n = K * K;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(n, 16);
      operand_run_by_chunks m_o = source_of_a_gather(m, n);
      operand_run_by_chunks v_o = source_of_a_gather(v, K);
      fill_the_nodes_of_a_source(m_o, m, n);
      fill_the_nodes_of_a_source(v_o, v, K);
      double* const values = ac::numbers_of_the_evaluation(n);
      double* const adjoints = ac::numbers_of_the_evaluation(n);
      //// (forward: stock's (v(i) * x(i, j)) * v(j) on the numbers, chunk by chunk)
      //// (cut DIV5: i = k % K and j = k / K stepped with k instead of two integer divisions an element)
      long i_next = 0;
      long j_next = 0;
      for (long s = 0; s < n; s += rows_of_a_chunk) {
            const long e = std::min(n, s + rows_of_a_chunk);
            for (long k = s; k < e; k++) {
                  values[k] = (v_o.value(i_next) * m_o.value(k)) * v_o.value(j_next);
                  adjoints[k] = 0.0;
                  if (++i_next == K) {
                        i_next = 0;
                        j_next++;
                  }
            }
      }
      static_assert(sizeof(stan::math::var) == sizeof(double), "a var is one node's pointer, one number");
      stan::math::var* const vars_of_a_chunk
          = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(4 * rows_of_a_chunk));
      constexpr bool m_has_vars = !stan::is_constant_all<M>::value;
      constexpr bool v_has_vars = !stan::is_constant_all<V>::value;
      //// (cut QFD3: v's K leaves and the chunk that made each, one room of the store each, taken once)
      stan::math::var* const leaves_of_v = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(K));
      static_assert(sizeof(long) == sizeof(double), "a long fits in one number");
      long* const chunk_of_the_leaf = reinterpret_cast<long*>(ac::numbers_of_the_evaluation(K));
      // (void)(new node_of_quad_form_diag_by_stans_own_body<m_has_vars, v_has_vars>(m_o, v_o, adjoints, vars_of_a_chunk,
      //                                                                             K, rows_of_a_chunk));
      (void)(new node_of_quad_form_diag_by_stans_own_body<m_has_vars, v_has_vars>(m_o, v_o, adjoints, vars_of_a_chunk,
                                                                                  leaves_of_v, chunk_of_the_leaf, K,
                                                                                  rows_of_a_chunk));
      hold_the_result_over_two_stores(result, values, adjoints, K, K);

}

#ifdef NICOSTAN_THE_MAIN_TAPE_VERSION_OF_AGENT_099_OF_BEFORE_ENZOS_RULING_OF_22_1X
//// (agent 099's 22:0x version, kept, never compiled: it ran Stan's products on the main tape, two varis an element)
//// A1 (#2's ruling 21:44, #3's QC 21:5x; agent 099, 25 Nov; the text at the top is of before it): stock's
//// quad_form_diag has no partials of its own (prim/fun only); its body is v.asDiagonal() * x * v.asDiagonal(), which
//// Eigen evaluates into the plain result coefficient by coefficient in column-major order, element (i, j) =
//// (v(i) * x(i, j)) * v(j) (Eigen 3.4 ProductEvaluators.h, diagonal_product_evaluator_base: the left diagonal's
//// coeff(row) * the matrix's coeff, then that * the right diagonal's coeff(col)): two of Stan's own operator* per
//// element. So each chunk now runs those two Stan calls on its elements, in that order, under the engine's
//// inside_the_engine guard; their vars are Stan's own, and no partial is written here. The result's vars sit in the
//// store of the evaluation made once (numbers_of_the_evaluation, as functions/ordered_free.hpp:137-138), read in place
//// by the engine's own read of vars (read_of_the_parameters, operations_piece_02.hpp:164-192). m and v are plain
//// and not held by the engine (quad_form_diag_runs_by_chunks above), so their own elements are read where they are.
template <typename R, typename M, typename V>
inline void quad_form_diag_by_chunks(R& result,
                                     const M& m,
                                     const V& v) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_square("quad_form_diag", "mat", m);
      stan::math::check_size_match("quad_form_diag", "rows of mat", m.rows(), "size of vec", v.size());
      const long K = static_cast<long>(m.rows());
      const long n = K * K;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(n, 16);
      static_assert(sizeof(stan::math::var) == sizeof(double), "a var is one node's pointer, one number");
      stan::math::var* const x = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(n));
      const auto* const m_elements = m.data();
      const auto* const v_elements = v.data();
      //// (cut DIV5: i = k % K and j = k / K stepped with k instead of two integer divisions an element)
      long i_next = 0;
      long j_next = 0;
      for (long s = 0; s < n; s += rows_of_a_chunk) {
            const long e = std::min(n, s + rows_of_a_chunk);
            ac::inside_the_engine in_a_chunk;
            for (long k = s; k < e; k++) {
                  //// (stock, element (i, j) at k = i + j K: (v(i) * x(i, j)) * v(j))
                  new (&x[k]) stan::math::var((v_elements[i_next] * m_elements[k]) * v_elements[j_next]);
                  if (++i_next == K) {
                        i_next = 0;
                        j_next++;
                  }
            }
      }
      ac::read_of_the_parameters(result, x, K, K);

}
#endif

#ifdef NICOSTAN_THE_HAND_ADJOINTS_OF_BEFORE_THE_A1_RULING_OF_21_44
//// (the hand-adjoint body of before #2's A1 ruling of 21:44, kept, never compiled)
template <typename R, typename M, typename V>
inline void quad_form_diag_by_chunks(R& result,
                                     const M& m,
                                     const V& v) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_square("quad_form_diag", "mat", m);
      stan::math::check_size_match("quad_form_diag", "rows of mat", m.rows(), "size of vec", v.size());
      const long K = static_cast<long>(m.rows());
      const long n = K * K;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(n, 16);
      operand_run_by_chunks m_o = source_of_a_gather(m, n);
      operand_run_by_chunks v_o = source_of_a_gather(v, K);
      fill_the_nodes_of_a_source(m_o, m, n);
      fill_the_nodes_of_a_source(v_o, v, K);
      double* const values = ac::numbers_of_the_evaluation(n);
      double* const adjoints = ac::numbers_of_the_evaluation(n);
      //// (cut DIV5: i = k % K and j = k / K stepped with k instead of two integer divisions an element)
      long i_next = 0;
      long j_next = 0;
      for (long s = 0; s < n; s += rows_of_a_chunk) {
            const long e = std::min(n, s + rows_of_a_chunk);
            for (long k = s; k < e; k++) {
                  values[k] = (v_o.value(i_next) * m_o.value(k)) * v_o.value(j_next);
                  adjoints[k] = 0.0;
                  if (++i_next == K) {
                        i_next = 0;
                        j_next++;
                  }
            }
      }
      (void)(new node_of_quad_form_diag_run_by_chunks(m_o, v_o, adjoints, K, rows_of_a_chunk));
      hold_the_result_over_two_stores(result, values, adjoints, K, K);

}
#endif

}  // namespace chunked_functions
}  // namespace nico
