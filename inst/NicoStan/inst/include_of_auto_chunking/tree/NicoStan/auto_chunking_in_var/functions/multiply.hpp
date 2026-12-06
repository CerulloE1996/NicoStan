#pragma once
//// multiply of var_value matrices (Stan's var<Matrix>), chunk by chunk (his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own product of rev/fun/multiply.hpp, value A B, reverse
//// A.adj += res.adj B^T and B.adj += A^T res.adj, run over the rows of the result (or its columns when it has more
//// columns than rows) at the chunk size of the one calculator (for_each_chunk, chunk_size_of). The result's values and
//// adjoints sit in the store of the evaluation made once (var_matrix_in_the_store_of_the_evaluation); a matrix of
//// numbers is copied into that store chunk by chunk, as Stan's own body copies it to the arena, because the reverse
//// reads it after the caller's matrix may be gone. In place of the old route of rev/fun/multiply.hpp with a fixed
//// width of 32 rows and whole arena results made in the call (removed 25 Nov). A number or a var times a var_value
//// matrix runs through the elementwise route of a pair with the struct below.
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multiply_declared.hpp>
//// (agent 087, 25 Nov: for tcrossprod below, the operand of a plain matrix of vars, the result held over the two
////  stores, and the storage made once of a result of numbers)
#include <NicoStan/auto_chunking_in_var/functions/rearrangement_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <cstring>

namespace nico {
namespace chunked_functions {

//// (Stan's own scalar product: a b, its partials b and a)
struct multiply_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {
            return a * b;
      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {
            (void)a;
            (void)value;
            return b;
      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {
            (void)b;
            (void)value;
            return a;
      }
      static inline void value_chunk_vv(const double* const a,
                                        const double* const b,
                                        double* const out,
                                        const long n) {
            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = Eigen::Map<const Eigen::Array<double, -1, 1>>(a, n)
                  * Eigen::Map<const Eigen::Array<double, -1, 1>>(b, n);
      }
      static inline void value_chunk_vs(const double* const a,
                                        const double b,
                                        double* const out,
                                        const long n) {
            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = Eigen::Map<const Eigen::Array<double, -1, 1>>(a, n) * b;
      }
      static inline void value_chunk_sv(const double a,
                                        const double* const b,
                                        double* const out,
                                        const long n) {
            Eigen::Map<Eigen::Array<double, -1, 1>>(out, n)
                = a * Eigen::Map<const Eigen::Array<double, -1, 1>>(b, n);
      }
      static inline void adjoint_pair_chunk_vv(const double* const adj,
                                               const double* const a,
                                               const double* const b,
                                               const double* const v,
                                               double* const out_a,
                                               double* const out_b,
                                               const long n,
                                               const bool assign_a,
                                               const bool assign_b) {
            (void)v;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> adj_arr(adj, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(a, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> b_arr(b, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> da(out_a, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> db(out_b, n);
            if (assign_a) {
                  da = adj_arr * b_arr;
            } else {
                  da += adj_arr * b_arr;
            }
            if (assign_b) {
                  db = adj_arr * a_arr;
            } else {
                  db += adj_arr * a_arr;
            }
      }
      static inline void adjoint_a_chunk_vv(const double* const adj,
                                            const double* const a,
                                            const double* const b,
                                            const double* const v,
                                            double* const out,
                                            const long n,
                                            const bool assign) {
            (void)a;
            (void)v;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> adj_arr(adj, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> b_arr(b, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> dst(out, n);
            if (assign) {
                  dst = adj_arr * b_arr;
            } else {
                  dst += adj_arr * b_arr;
            }
      }
      static inline void adjoint_b_chunk_vv(const double* const adj,
                                            const double* const a,
                                            const double* const b,
                                            const double* const v,
                                            double* const out,
                                            const long n,
                                            const bool assign) {
            (void)b;
            (void)v;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> adj_arr(adj, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(a, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> dst(out, n);
            if (assign) {
                  dst = adj_arr * a_arr;
            } else {
                  dst += adj_arr * a_arr;
            }
      }
      static inline void adjoint_a_chunk_vs(const double* const adj,
                                            const double* const a,
                                            const double b,
                                            const double* const v,
                                            double* const out,
                                            const long n,
                                            const bool assign) {
            (void)a;
            (void)v;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> adj_arr(adj, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> dst(out, n);
            if (assign) {
                  dst = adj_arr * b;
            } else {
                  dst += adj_arr * b;
            }
      }
      static inline void adjoint_b_chunk_sv(const double* const adj,
                                            const double a,
                                            const double* const b,
                                            const double* const v,
                                            double* const out,
                                            const long n,
                                            const bool assign) {
            (void)b;
            (void)v;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> adj_arr(adj, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> dst(out, n);
            if (assign) {
                  dst = adj_arr * a;
            } else {
                  dst += adj_arr * a;
            }
      }
      static inline double adjoint_scalar_a_chunk_sv(const double* const adj,
                                                     const double a,
                                                     const double* const b,
                                                     const double* const v,
                                                     const long n) {
            (void)a;
            (void)v;
            return (Eigen::Map<const Eigen::Array<double, -1, 1>>(adj, n)
                    * Eigen::Map<const Eigen::Array<double, -1, 1>>(b, n))
                .sum();
      }
      static inline double adjoint_scalar_b_chunk_vs(const double* const adj,
                                                     const double* const a,
                                                     const double b,
                                                     const double* const v,
                                                     const long n) {
            (void)b;
            (void)v;
            return (Eigen::Map<const Eigen::Array<double, -1, 1>>(adj, n)
                    * Eigen::Map<const Eigen::Array<double, -1, 1>>(a, n))
                .sum();
      }

};

//// (one matrix operand of a product: its values where they are and a var_value's adjoints, or a matrix of numbers
////  copied into the store of the evaluation chunk by chunk)
template <typename X>
inline double* values_of_an_operand_of_a_product(const X& x,
                                                 double*& adjoints) {

      namespace ac = ::nico::auto_chunking;
      using D = std::decay_t<X>;
      if constexpr (stan::is_var_matrix<D>::value) {
            adjoints = x.adj().data();
            return const_cast<double*>(x.val().data());
      } else {
            adjoints = nullptr;
            const long n = static_cast<long>(x.size());
            double* const store = ac::numbers_of_the_evaluation(n);
            const double* const first = x.data();
            ac::for_each_chunk(n, [store, first](const long b, const long len) {
                  if (len > 0) std::memcpy(store + b, first + b, static_cast<std::size_t>(len) * sizeof(double));
            });
            return store;
      }

}

template <typename A, typename B>
bool product_runs_by_chunks(const A& a,
                            const B& b) {

      long most = static_cast<long>(a.size());
      if (static_cast<long>(b.size()) > most) most = static_cast<long>(b.size());
      if (static_cast<long>(a.rows()) * static_cast<long>(b.cols()) > most) {
            most = static_cast<long>(a.rows()) * static_cast<long>(b.cols());
      }
      if (!runs_by_chunks(most)) return false;
      if constexpr (is_an_operand_of_a_product<A>() && is_an_operand_of_a_product<B>()) {
            return true;
      } else {
            //// (a view of a var_value matrix or an expression of numbers: no Stan's whole-size body during sampling,
            ////  his rules B03 / G04)
            throw std::domain_error(
                "auto-chunking: multiply of a view of a var_value matrix or an expression bigger than min(50, "
                "chunk_size) cannot run by chunks yet");
      }

}

template <typename A, typename B>
stan::math::var_value<values_of_a_product_t<A, B>> product_by_chunks(const A& a,
                                                                       const B& b) {

      namespace ac = ::nico::auto_chunking;
      using M = values_of_a_product_t<A, B>;
      using map_t = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
      const long R = static_cast<long>(a.rows());
      const long K = static_cast<long>(a.cols());
      const long C = static_cast<long>(b.cols());
      double* a_adjoints = nullptr;
      double* b_adjoints = nullptr;
      double* const a_values = values_of_an_operand_of_a_product(a, a_adjoints);
      double* const b_values = values_of_an_operand_of_a_product(b, b_adjoints);
      double* result_values = nullptr;
      double* result_adjoints = nullptr;
      stan::math::var_value<M> result
          = var_matrix_in_the_store_of_the_evaluation<M>(R, C, result_values, result_adjoints);
      const map_t va(a_values, R, K);
      const map_t vb(b_values, K, C);
      map_t vr(result_values, R, C);
      const bool by_rows = R >= C;
      //// (cut MP2 b: a chunk of a GEMM's rows a multiple of Eigen's gebp_traits<double, double>::mr, of its columns a
      ////  multiple of nr, so each piece takes stock's own kernel groups: the calculator's chunk taken down to them (never
      ////  below one group), so each piece stays within his calculator's chunk, for the forward and the reverse; before,
      ////  for_each_chunk(R or C), kept)
      constexpr long mr_of_eigen = static_cast<long>(Eigen::internal::gebp_traits<double, double>::mr);
      constexpr long nr_of_eigen = static_cast<long>(Eigen::internal::gebp_traits<double, double>::nr);
      const long group_of_the_cut = by_rows ? mr_of_eigen : nr_of_eigen;
      const long chunk_of_the_calculator = ac::chunk_size_of(by_rows ? R : C);
      const long cut = std::max(group_of_the_cut, (chunk_of_the_calculator / group_of_the_cut) * group_of_the_cut);
      if (by_rows) {
            // ac::for_each_chunk(R, [&](const long s, const long len) {
            ac::for_each_chunk_of(R, cut, [&](const long s, const long len) {
                  vr.middleRows(s, len).noalias() = va.middleRows(s, len) * vb;
            });
      } else {
            // ac::for_each_chunk(C, [&](const long s, const long len) {
            ac::for_each_chunk_of(C, cut, [&](const long s, const long len) {
                  vr.middleCols(s, len).noalias() = va * vb.middleCols(s, len);
            });
      }
      stan::math::reverse_pass_callback(
          [a_values, b_values, a_adjoints, b_adjoints, result_adjoints, R, K, C, by_rows, cut]() mutable {
                const map_t va_r(a_values, R, K);
                const map_t vb_r(b_values, K, C);
                const map_t g(result_adjoints, R, C);
                if (by_rows) {
                      // ac::for_each_chunk(R, [&](const long s, const long len) {
                      ac::for_each_chunk_of(R, cut, [&](const long s, const long len) {
                            if (a_adjoints != nullptr) {
                                  map_t(a_adjoints, R, K).middleRows(s, len).noalias()
                                      += g.middleRows(s, len) * vb_r.transpose();
                            }
                            if (b_adjoints != nullptr) {
                                  map_t(b_adjoints, K, C).noalias()
                                      += va_r.middleRows(s, len).transpose() * g.middleRows(s, len);
                            }
                      });
                } else {
                      // ac::for_each_chunk(C, [&](const long s, const long len) {
                      ac::for_each_chunk_of(C, cut, [&](const long s, const long len) {
                            if (a_adjoints != nullptr) {
                                  map_t(a_adjoints, R, K).noalias()
                                      += g.middleCols(s, len) * vb_r.middleCols(s, len).transpose();
                            }
                            if (b_adjoints != nullptr) {
                                  map_t(b_adjoints, K, C).middleCols(s, len).noalias()
                                      += va_r.transpose() * g.middleCols(s, len);
                            }
                      });
                }
          });
      return result;

}

//// (a row vector times a column vector, one of them a var_value: Stan's own dot product, the sum of a_i b_i over the
////  chunks; its reverse a.adj += res.adj b and b.adj += res.adj a, chunk by chunk)
template <typename A, typename B>
stan::math::var var_matrix_dot_product_by_chunks(const A& a,
                                      const B& b) {

      namespace ac = ::nico::auto_chunking;
      const long n = static_cast<long>(a.size());
      double* a_adjoints = nullptr;
      double* b_adjoints = nullptr;
      double* const a_values = values_of_an_operand_of_a_product(a, a_adjoints);
      double* const b_values = values_of_an_operand_of_a_product(b, b_adjoints);
      using array_map_t = Eigen::Map<Eigen::Array<double, -1, 1>>;
      double total = 0.0;
      ac::for_each_chunk(n, [&](const long s, const long len) {
            total += (array_map_t(a_values + s, len) * array_map_t(b_values + s, len)).sum();
      });
      return stan::math::make_callback_var(total, [a_values, b_values, a_adjoints, b_adjoints, n](auto& vi) mutable {
            const double g = vi.adj();
            ac::for_each_chunk(n, [&](const long s, const long len) {
                  if (a_adjoints != nullptr) array_map_t(a_adjoints + s, len) += g * array_map_t(b_values + s, len);
                  if (b_adjoints != nullptr) array_map_t(b_adjoints + s, len) += g * array_map_t(a_values + s, len);
            });
      });

}

//// (agent 087, 25 Nov, #2's order, the gap agent 090 found) A product with a plain matrix of vars on either side and a
//// plain matrix of vars or of numbers on the other: Stan's own product of rev/fun/multiply.hpp, value A.val B.val, and
//// its own reverse for plain matrices (res_adj = res.adj(); A.adj += res_adj B.val^T; B.adj += A.val^T res_adj),
//// run over the rows (or columns) of the result at the calculator's chunk size (for_each_chunk), as product_by_chunks
//// above runs it. A plain matrix of vars has its values and the places of its adjoints put into the store of the
//// evaluation in the forward (as Stan's own body keeps them in its arena copy); the reverse sums its adjoints into
//// another block of the store, then adds each sum into its place. A matrix of numbers is copied into the store chunk
//// by chunk (values_of_an_operand_of_a_product). The result, stock's plain matrix of vars, is held over the two stores
//// of the evaluation (result_held_over_the_two_stores); nothing bigger than min(50, chunk_size) is made.
struct operand_of_a_product_of_plain_matrices {

      double* values = nullptr;
      double* adjoints = nullptr;
      double** places = nullptr;
      long n = 0;
      //// (cut RA2: over a read of the nuisance block, no places; element k's sum goes to block_adds[k stride], what
      ////  place_of_the_adjoint(k) gives that operand)
      double* block_adds = nullptr;
      long stride = 1;

};
template <typename X>
inline operand_of_a_product_of_plain_matrices operand_of_a_product_of_plain_matrices_of(const X& x,
                                                                                       const long elements_of_the_adjoints) {

      namespace ac = ::nico::auto_chunking;
      operand_of_a_product_of_plain_matrices o;
      o.n = static_cast<long>(x.size());
      if constexpr (is_a_plain_matrix_of_vars_of_a_product<X>()) {
            bool read = false;
            const operand_of_a_rearrangement r = operand_of_a_rearrangement_of(x, read);
            if (r.is_a_scalar == false && r.vars == nullptr && r.adjoints != nullptr && r.has_vars) {
                  o.block_adds = r.adjoints;
                  o.stride = r.stride;
                  if (r.stride == 1 && r.values != nullptr) {
                        o.values = const_cast<double*>(r.values);
                        o.adjoints = nullptr;
                  } else {
                        double* const values = ac::numbers_of_the_evaluation(o.n);
                        ac::for_each_chunk(o.n, [&](const long s, const long len) {
                              for (long k = s; k < s + len; k += 1L) values[k] = r.value(k);
                        });
                        o.values = values;
                        o.adjoints = ac::numbers_of_the_evaluation(elements_of_the_adjoints);
                  }
            } else {
                  double* const values = ac::numbers_of_the_evaluation(o.n);
                  double** const places = reinterpret_cast<double**>(ac::numbers_of_the_evaluation(o.n));
                  ac::for_each_chunk(o.n, [&](const long s, const long len) {
                        for (long k = s; k < s + len; k += 1L) {
                              values[k] = r.value(k);
                              places[k] = r.place_of_the_adjoint(k);
                        }
                  });
                  o.places = places;
                  o.values = values;
                  o.adjoints = ac::numbers_of_the_evaluation(elements_of_the_adjoints);
            }
      } else {
            double* no_adjoints = nullptr;
            o.values = values_of_an_operand_of_a_product(x, no_adjoints);
      }
      return o;

}
template <typename A, typename B>
bool product_of_plain_matrices_of_vars_runs_by_chunks(const A& a,
                                                      const B& b) {

      if constexpr (::nico::chunked_var::every_call_may_be_taken<
                        stan::plain_type_t<decltype(std::declval<const A&>() * std::declval<const B&>())>,
                        const A&, const B&>::value
                    || ::nico::chunked_var::every_call_makes_a_row_product<
                        stan::plain_type_t<decltype(std::declval<const A&>() * std::declval<const B&>())>>::value) {
            if (a.cols() == b.rows()
                && ::nico::chunked_var::every_call_is_taken_by_its_route<
                    ::nico::chunked_var::plain_result_of_every_call_t<
                        stan::plain_type_t<decltype(std::declval<const A&>() * std::declval<const B&>())>>,
                    ::nico::chunked_var::call::of_multiply>(a, b)) {
                  return false;
            }
      }
      long most = static_cast<long>(a.size());
      if (static_cast<long>(b.size()) > most) most = static_cast<long>(b.size());
      if (static_cast<long>(a.rows()) * static_cast<long>(b.cols()) > most) {
            most = static_cast<long>(a.rows()) * static_cast<long>(b.cols());
      }
      if (!runs_by_chunks(most)) return false;
      bool read = true;
      if constexpr (is_a_plain_matrix_of_vars_of_a_product<A>()) read = read && a_rearrangement_reads_by_chunks(a);
      if constexpr (is_a_plain_matrix_of_vars_of_a_product<B>()) read = read && a_rearrangement_reads_by_chunks(b);
      return read;

}
template <typename A, typename B>
stan::plain_type_t<decltype(std::declval<const A&>() * std::declval<const B&>())>
product_of_plain_matrices_of_vars_by_chunks(const A& a,
                                            const B& b) {

      namespace ac = ::nico::auto_chunking;
      //// (stock's result type, a plain matrix of vars of A's rows and B's columns: a type, nothing made)
      using result_t = stan::plain_type_t<decltype(std::declval<const A&>() * std::declval<const B&>())>;
      using map_t = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
      const long R = static_cast<long>(a.rows());
      const long K = static_cast<long>(a.cols());
      const long C = static_cast<long>(b.cols());
      //// (cut MU2: the operand a chunk gives in full, A by rows or B by columns, needs its adjoints a chunk at a time
      ////  only, so its room is one chunk of the largest for_each_chunk cuts; the operand summed over the chunks keeps n)
      const bool by_rows = R >= C;
      const long rows_of_the_room_of_a = std::min(R, ::nico::auto_chunking::chunk_size_of(R));
      const long columns_of_the_room_of_b = std::min(C, ::nico::auto_chunking::chunk_size_of(C));
      const operand_of_a_product_of_plain_matrices a_o
          = operand_of_a_product_of_plain_matrices_of(a, by_rows ? rows_of_the_room_of_a * K : R * K);
      const operand_of_a_product_of_plain_matrices b_o
          = operand_of_a_product_of_plain_matrices_of(b, by_rows ? K * C : K * columns_of_the_room_of_b);
      double* const result_values = ac::numbers_of_the_evaluation(R * C);
      double* const result_adjoints = ac::numbers_of_the_evaluation(R * C);
      ac::for_each_chunk(R * C, [result_adjoints](const long s, const long len) {
            if (len > 0) {
                  std::memset(result_adjoints + s, 0, static_cast<std::size_t>(len) * sizeof(double));
            }
      });
      const map_t va(a_o.values, R, K);
      const map_t vb(b_o.values, K, C);
      map_t vr(result_values, R, C);
      const bool k_chunk_direct = by_rows && R > 0 && K > 0 && C > 0 && (R * C <= 32768)
                                  && a_o.values != nullptr && b_o.values != nullptr
                                  && (a_o.places == nullptr && (a_o.block_adds == nullptr || a_o.stride == 1))
                                  && (b_o.places == nullptr && (b_o.block_adds == nullptr || b_o.stride == 1));
      if (k_chunk_direct) {
            std::memset(result_values, 0, static_cast<std::size_t>(R * C) * sizeof(double));
            ac::for_each_chunk(K, [&](const long s, const long len) {
                  if (len > 0) {
                        vr.noalias() += va.middleCols(s, len) * vb.middleRows(s, len);
                  }
            });
      } else if (R > 0 && K > 0 && C > 0) {
            if (by_rows) {
                  ac::for_each_chunk(R, [&](const long s, const long len) {
                        if (len > 0) {
                              vr.middleRows(s, len).noalias() = va.middleRows(s, len) * vb;
                        }
                  });
            } else {
                  ac::for_each_chunk(C, [&](const long s, const long len) {
                        if (len > 0) {
                              vr.middleCols(s, len).noalias() = va * vb.middleCols(s, len);
                        }
                  });
            }
      } else if (R > 0 && C > 0) {
            std::memset(result_values, 0, static_cast<std::size_t>(R * C) * sizeof(double));
      }
      stan::math::reverse_pass_callback([a_o, b_o, result_adjoints, R, K, C, by_rows, k_chunk_direct]() mutable {
            if (R <= 0 || K <= 0 || C <= 0) return;
            const map_t va_r(a_o.values, R, K);
            const map_t vb_r(b_o.values, K, C);
            const map_t g(result_adjoints, R, C);
            if (k_chunk_direct) {
                  ac::for_each_chunk(K, [&](const long s, const long len) {
                        if (len <= 0) return;
                        if (a_o.block_adds != nullptr) {
                              map_t(a_o.block_adds, R, K).middleCols(s, len).noalias()
                                  += g * vb_r.middleRows(s, len).transpose();
                        }
                        if (b_o.block_adds != nullptr) {
                              map_t(b_o.block_adds, K, C).middleRows(s, len).noalias()
                                  += va_r.middleCols(s, len).transpose() * g;
                        }
                  });
                  return;
            }
            const operand_of_a_product_of_plain_matrices* const summed_over_the_chunks = by_rows ? &b_o : &a_o;
            if (summed_over_the_chunks->adjoints != nullptr
                && (summed_over_the_chunks->places != nullptr || summed_over_the_chunks->block_adds != nullptr)) {
                  double* const sums = summed_over_the_chunks->adjoints;
                  ac::for_each_chunk(summed_over_the_chunks->n, [sums](const long s, const long len) {
                        if (len > 0) {
                              std::memset(sums + s, 0, static_cast<std::size_t>(len) * sizeof(double));
                        }
                  });
            }
            if (by_rows) {
                  ac::for_each_chunk(R, [&](const long s, const long len) {
                        if (len <= 0) return;
                        if (a_o.places == nullptr && a_o.block_adds != nullptr && a_o.stride == 1) {
                              map_t(a_o.block_adds, R, K).middleRows(s, len).noalias()
                                  += g.middleRows(s, len) * vb_r.transpose();
                        } else if (a_o.adjoints != nullptr) {
                              map_t(a_o.adjoints, len, K).noalias() = g.middleRows(s, len) * vb_r.transpose();
                              for (long j = 0; j < K; j += 1L) {
                                    for (long i = 0; i < len; i += 1L) {
                                          const long k = s + i + j * R;
                                          const double d = a_o.adjoints[i + j * len];
                                          if (a_o.places != nullptr) {
                                                if (a_o.places[k] != nullptr) *a_o.places[k] += d;
                                          } else if (a_o.block_adds != nullptr) {
                                                a_o.block_adds[k * a_o.stride] += d;
                                          }
                                    }
                              }
                        }
                        if (b_o.places == nullptr && b_o.block_adds != nullptr && b_o.stride == 1) {
                              map_t(b_o.block_adds, K, C).noalias()
                                  += va_r.middleRows(s, len).transpose() * g.middleRows(s, len);
                        } else if (b_o.adjoints != nullptr) {
                              map_t(b_o.adjoints, K, C).noalias()
                                  += va_r.middleRows(s, len).transpose() * g.middleRows(s, len);
                        }
                  });
            } else {
                  ac::for_each_chunk(C, [&](const long s, const long len) {
                        if (len <= 0) return;
                        if (a_o.places == nullptr && a_o.block_adds != nullptr && a_o.stride == 1) {
                              map_t(a_o.block_adds, R, K).noalias()
                                  += g.middleCols(s, len) * vb_r.middleCols(s, len).transpose();
                        } else if (a_o.adjoints != nullptr) {
                              map_t(a_o.adjoints, R, K).noalias()
                                  += g.middleCols(s, len) * vb_r.middleCols(s, len).transpose();
                        }
                        if (b_o.places == nullptr && b_o.block_adds != nullptr && b_o.stride == 1) {
                              map_t(b_o.block_adds, K, C).middleCols(s, len).noalias()
                                  += va_r.transpose() * g.middleCols(s, len);
                        } else if (b_o.adjoints != nullptr) {
                              map_t(b_o.adjoints, K, len).noalias() = va_r.transpose() * g.middleCols(s, len);
                              for (long m = 0; m < len * K; m += 1L) {
                                    const long k = s * K + m;
                                    const double d = b_o.adjoints[m];
                                    if (b_o.places != nullptr) {
                                          if (b_o.places[k] != nullptr) *b_o.places[k] += d;
                                    } else if (b_o.block_adds != nullptr) {
                                          b_o.block_adds[k * b_o.stride] += d;
                                    }
                              }
                        }
                  });
            }
            for (const operand_of_a_product_of_plain_matrices* o : {summed_over_the_chunks}) {
                  if (o->adjoints == nullptr) continue;
                  if (o->places == nullptr && o->block_adds != nullptr) {
                        double* const sums_of_the_block = o->adjoints;
                        double* const block_adds = o->block_adds;
                        const long stride = o->stride;
                        ac::for_each_chunk(o->n, [sums_of_the_block, block_adds, stride](const long s, const long len) {
                              for (long k = s; k < s + len; k += 1L) block_adds[k * stride] += sums_of_the_block[k];
                        });
                        continue;
                  }
                  if (o->places == nullptr) continue;
                  double* const sums = o->adjoints;
                  double* const* const places = o->places;
                  ac::for_each_chunk(o->n, [sums, places](const long s, const long len) {
                        for (long k = s; k < s + len; k += 1L) {
                              if (places[k] != nullptr) *places[k] += sums[k];
                        }
                  });
            }
      });
      return result_held_over_the_two_stores<result_t>(result_values, result_adjoints, R, C);

}

//// (agent 087, 25 Nov, #2's ruling 4: tcrossprod moved to its own file, functions/tcrossprod.hpp; the copy here is
////  dead code under a macro that is never defined, so there is one live copy)
#ifdef NICOSTAN_TCROSSPROD_OF_BEFORE_ITS_OWN_FILE_OF_25_NOV
//// (agent 087, 25 Nov) tcrossprod(M) = M M^T, a product of M with its own transpose, chunk by chunk over the K
//// columns of the K x K result (for_each_chunk, chunk_size_of: the one calculator). Stan's own maths: of numbers,
//// stan/math/prim/fun/tcrossprod.hpp (the upper triangle of M M^T, selfadjointView<Upper>().rankUpdate(M), then the
//// lower triangle the same numbers as the upper); of vars, stan/math/rev/fun/tcrossprod.hpp (value M.val M.val^T,
//// reverse M.adj += (res.adj + res.adj^T) M.val, here summed over the column chunks c of res.adj:
//// res.adj(:, c) M.val(c, :) + res.adj(c, :)^T M.val(c, :)). Every K x K and K x J block (the result's values and
//// adjoints, a plain matrix of vars' values, the places of its adjoints and their sums) sits in the store of the
//// evaluation made once; a result of numbers in the storage made once (eigen_of_draws_in_storage_made_once). Eigen's
//// own products keep their own cache-sized blocking buffers, as functions/square_matrix_of_vars_run_by_columns.hpp
//// says. Nothing about a model.
template <typename T>
constexpr bool tcrossprod_takes() {

      using D = std::decay_t<T>;
      if constexpr (stan::is_var_matrix<D>::value) {
            return std::is_same<D, stan::math::var_value<Eigen::Matrix<double, -1, -1>>>::value;
      } else if constexpr (stan::is_eigen<D>::value) {
            using S = stan::value_type_t<D>;
            if constexpr (std::is_same<S, double>::value) {
                  return (static_cast<unsigned int>(D::Flags) & Eigen::DirectAccessBit) != 0;
            } else {
                  return std::is_same<D, Eigen::Matrix<stan::math::var, -1, -1>>::value;
            }
      } else {
            return false;
      }

}
//// (the upper triangle of columns [s, s + len) of M M^T, rows 0 to s + len - 1: Stan's own rankUpdate of the upper
////  triangle, a column chunk at a time; then the lower triangle, the upper one's numbers, a column chunk at a time)
template <typename X>
inline void upper_then_lower_of_tcrossprod_by_chunks(const X& x,
                                                    Eigen::Map<Eigen::Matrix<double, -1, -1>>& result) {

      namespace ac = ::nico::auto_chunking;
      const long K = static_cast<long>(x.rows());
      ac::for_each_chunk(K, [&](const long s, const long len) {
            result.block(0, s, s + len, len).noalias() = x.topRows(s + len) * x.middleRows(s, len).transpose();
      });
      ac::for_each_chunk(K, [&](const long s, const long len) {
            for (long j = s; j < s + len; j++) {
                  for (long i = j + 1; i < K; i++) result(i, j) = result(j, i);
            }
      });

}
template <typename M, typename T>
Eigen::Map<M> tcrossprod_of_numbers_by_chunks(const T& x) {

      const long K = static_cast<long>(x.rows());
      Eigen::Map<M> result = eigen_of_draws_in_storage_made_once<M>(K, K);
      if (K == 0) return result;
      Eigen::Map<Eigen::Matrix<double, -1, -1>> whole(result.data(), K, K);
      upper_then_lower_of_tcrossprod_by_chunks(x, whole);
      return result;

}
template <typename T>
auto tcrossprod_of_vars_by_chunks(const T& x) {

      namespace ac = ::nico::auto_chunking;
      using D = std::decay_t<T>;
      using map_t = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
      const long K = static_cast<long>(x.rows());
      const long J = static_cast<long>(x.cols());
      double* x_adjoints = nullptr;
      double* x_values = nullptr;
      double** places = nullptr;
      if constexpr (stan::is_var_matrix<D>::value) {
            x_values = values_of_an_operand_of_a_product(x, x_adjoints);
      } else {
            //// (a plain matrix of vars: its values and the places of its adjoints into the store in the forward, as
            ////  Stan's own body keeps them in its arena copy; the reverse sums into x_adjoints, then adds each sum
            ////  into its place)
            bool read = false;
            const operand_of_a_rearrangement o = operand_of_a_rearrangement_of(x, read);
            x_values = ac::numbers_of_the_evaluation(K * J);
            x_adjoints = ac::numbers_of_the_evaluation(K * J);
            places = reinterpret_cast<double**>(ac::numbers_of_the_evaluation(K * J));
            ac::for_each_chunk(K * J, [&](const long s, const long len) {
                  for (long k = s; k < s + len; k++) {
                        x_values[k] = o.value(k);
                        places[k] = o.place_of_the_adjoint(k);
                  }
            });
      }
      double* result_values = nullptr;
      double* result_adjoints = nullptr;
      stan::math::var_value<Eigen::Matrix<double, -1, -1>> result_of_a_var_value;
      if constexpr (stan::is_var_matrix<D>::value) {
            result_of_a_var_value = var_matrix_in_the_store_of_the_evaluation<Eigen::Matrix<double, -1, -1>>(
                K, K, result_values, result_adjoints);
      } else {
            result_values = ac::numbers_of_the_evaluation(K * K);
            result_adjoints = ac::numbers_of_the_evaluation(K * K);
            ac::for_each_chunk(K * K, [&](const long s, const long len) {
                  for (long k = s; k < s + len; k++) result_adjoints[k] = 0.0;
            });
      }
      const map_t va(x_values, K, J);
      map_t vr(result_values, K, K);
      upper_then_lower_of_tcrossprod_by_chunks(va, vr);
      stan::math::reverse_pass_callback([x_values, x_adjoints, places, result_adjoints, K, J]() mutable {
            const map_t va_r(x_values, K, J);
            const map_t g(result_adjoints, K, K);
            map_t x_adj(x_adjoints, K, J);
            if (places != nullptr) {
                  ac::for_each_chunk(K * J, [&](const long s, const long len) {
                        for (long k = s; k < s + len; k++) x_adjoints[k] = 0.0;
                  });
            }
            ac::for_each_chunk(K, [&](const long s, const long len) {
                  x_adj.noalias() += g.middleCols(s, len) * va_r.middleRows(s, len);
                  x_adj.noalias() += g.middleRows(s, len).transpose() * va_r.middleRows(s, len);
            });
            if (places != nullptr) {
                  ac::for_each_chunk(K * J, [&](const long s, const long len) {
                        for (long k = s; k < s + len; k++) {
                              if (places[k] != nullptr) *places[k] += x_adjoints[k];
                        }
                  });
            }
      });
      if constexpr (stan::is_var_matrix<D>::value) {
            return result_of_a_var_value;
      } else {
            return result_held_over_the_two_stores<Eigen::Matrix<stan::math::var, -1, -1>>(result_values,
                                                                                            result_adjoints, K, K);
      }

}
#endif

}  // namespace chunked_functions
}  // namespace nico
