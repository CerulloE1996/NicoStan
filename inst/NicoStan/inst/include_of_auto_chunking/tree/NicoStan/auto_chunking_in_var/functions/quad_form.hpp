#pragma once
//// quad_form(A, B) of a K x K matrix A and a column B of K, either of vars, a scalar, chunk by chunk (the one design,
//// his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/rev/fun/quad_form.hpp
//// (quad_form_vari, C = B^T A B; for a column B the symmetric form 0.5 (C + C^T) is the same number), run over the
//// K K elements of A in column-major order, chunk by chunk at the chunk size of the one calculator: element (i, j)
//// adds B_i A_ij B_j. Its reverse is quad_form_vari's own (A's adjoint += a B B^T, B's += a (A + A^T) B), element by
//// element in the same chunks: A_ij's adjoint += a B_i B_j, B_i's += a A_ij B_j, B_j's += a B_i A_ij, a the
//// adjoint of the result. A and B are read as the gather route reads a source
//// (functions/gather_of_a_container_run_by_chunks.hpp), the same as functions/quad_form_diag.hpp. One node.
//// The decision is Rule 0's: the K K elements of A against min(50, chunk_size), never K alone.
#include <NicoStan/auto_chunking_in_var/functions/gather_of_a_container_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/quad_form_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gaussian_dlm_obs_lpdf_declared.hpp>
#include <stan/math/prim/err.hpp>
#include <algorithm>
#include <cstring>

namespace nico {
namespace chunked_functions {

class node_of_quad_form_of_a_column_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks A_;
      operand_run_by_chunks B_;
      const long K_;
      const long rows_of_a_chunk_;
      //// (cut QF3: A's and B's values, t = B^T A from the forward, and u = A B for the reverse, in the store of the
      ////  evaluation)
      const double* A_values_;
      const double* B_values_;
      const double* t_values_;
      double* u_values_;

      node_of_quad_form_of_a_column_run_by_chunks(const double value,
                                                  const operand_run_by_chunks& A,
                                                  const operand_run_by_chunks& B,
                                                  const long K,
                                                  const long rows_of_a_chunk,
                                                  const double* A_values,
                                                  const double* B_values,
                                                  const double* t_values,
                                                  double* u_values)
          : stan::math::vari(value),
            A_(A),
            B_(B),
            K_(K),
            rows_of_a_chunk_(rows_of_a_chunk),
            A_values_(A_values),
            B_values_(B_values),
            t_values_(t_values),
            u_values_(u_values) {}

      void chain() final {

            const double a = this->adj_;
            const long n = K_ * K_;
            //// (cut QF1, GA1's pattern: each operand's place of its adds taken once, in add_to_the_adjoint's own order (a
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
            //// (cut QF2, 3010afb6's design: the vector's whole read zeroed and recorded first, as today; the matrix, a
            ////  stride-1 block read, takes its adds' place with no zeroing, and each chunk asks the engine whether its
            ////  rows are first written, so the one write of each k assigns then, else adds; every other kind as today)
            double* const B_adds = adds_of(B_);
            double* A_adds = nullptr;
            bool the_chunks_decide = false;
            //// (the vector on add_to_the_adjoint zeroes its read at its first add, inside a chunk, so then the matrix
            ////  keeps adds_of, today's path: LOOP-QC's form of cdb946f3's aliasing FIX)
            if (A_.has_vars && A_.is_a_column && A_.of_operand == nullptr && A_.replayed_operation < 0 && A_.reads_the_block
                && A_.stride == 1 && (B_adds != nullptr || B_.has_vars == false)) {
                  A_adds = A_.block_gradient;
                  the_chunks_decide = A_.gradient_zeroed_where_first_written == false;
            } else {
                  A_adds = adds_of(A_);
            }
            auto* const block = the_chunks_decide ? stan::math::internal::nicostan_nuisance_block_of_this_chain() : nullptr;
            if (A_.has_vars) {
                  if (A_adds != nullptr) {
                        for (long s = 0; s < n; s += rows_of_a_chunk_) {
                              const long e = std::min(n, s + rows_of_a_chunk_);
                              const bool assigned = the_chunks_decide && (e > s)
                                                    && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, A_adds + s, e - s);
                              long k = s;
                              long i = s % K_;
                              long j = s / K_;
                              while (k < e) {
                                    const long col_end = std::min(e, (j + 1) * K_);
                                    const long run_len = col_end - k;
                                    if (run_len > 0) {
                                          const double scale = a * B_values_[j];
                                          if (assigned) {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(A_adds + k, run_len)
                                                    = scale * Eigen::Map<const Eigen::Array<double, -1, 1>>(B_values_ + i, run_len);
                                          } else {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(A_adds + k, run_len)
                                                    += scale * Eigen::Map<const Eigen::Array<double, -1, 1>>(B_values_ + i, run_len);
                                          }
                                    }
                                    k = col_end;
                                    i = 0;
                                    j += 1L;
                              }
                        }
                        if (the_chunks_decide) A_.gradient_zeroed_where_first_written = true;
                  } else {
                        long i_next = 0;
                        long j_next = 0;
                        for (long s = 0; s < n; s += rows_of_a_chunk_) {
                              const long e = std::min(n, s + rows_of_a_chunk_);
                              for (long k = s; k < e; k += 1L) {
                                    const long i = i_next;
                                    const long j = j_next;
                                    i_next += 1L;
                                    if (i_next == K_) {
                                          i_next = 0;
                                          j_next += 1L;
                                    }
                                    A_.add_to_the_adjoint(k, a * B_values_[i] * B_values_[j]);
                              }
                        }
                  }
            }
            if (B_.has_vars) {
                  const Eigen::Map<const Eigen::Matrix<double, -1, -1>> A_map(A_values_, K_, K_);
                  const Eigen::Map<const Eigen::Matrix<double, -1, 1>> B_map(B_values_, K_);
                  Eigen::Map<Eigen::Matrix<double, -1, 1>> u(u_values_, K_);
                  u.noalias() = A_map * B_map;
                  if (B_adds != nullptr) {
                        for (long s = 0; s < K_; s += rows_of_a_chunk_) {
                              const long e = std::min(K_, s + rows_of_a_chunk_);
                              if (e > s) {
                                    Eigen::Map<Eigen::Array<double, -1, 1>>(B_adds + s, e - s)
                                        += a * Eigen::Map<const Eigen::Array<double, -1, 1>>(u_values_ + s, e - s)
                                           + a * Eigen::Map<const Eigen::Array<double, -1, 1>>(t_values_ + s, e - s);
                              }
                        }
                  } else {
                        for (long s = 0; s < K_; s += rows_of_a_chunk_) {
                              const long e = std::min(K_, s + rows_of_a_chunk_);
                              for (long i = s; i < e; i += 1L) {
                                    B_.add_to_the_adjoint(i, a * u_values_[i] + a * t_values_[i]);
                              }
                        }
                  }
            }

      }

};

template <typename M, typename V>
inline bool quad_form_of_a_column_runs_by_chunks(const M& A,
                                                 const V& B) {

      //// (cut QFV1: A also a var_value of a dynamic matrix of numbers and B also a var_value of a column of numbers, read
      ////  in place as a gather reads a source, its adjoints added into, never assigned)
      constexpr bool a_matrix = stan::is_eigen_matrix_dynamic<std::decay_t<M>>::value
                                || std::is_same<std::decay_t<M>, stan::math::var_value<Eigen::Matrix<double, -1, -1>>>::value;
      constexpr bool a_column = stan::is_eigen_col_vector<std::decay_t<V>>::value
                                || std::is_same<std::decay_t<V>, stan::math::var_value<Eigen::Matrix<double, -1, 1>>>::value;
      if constexpr (is_a_source_of_a_gather<M>::value && is_a_source_of_a_gather<V>::value && a_matrix && a_column
                    && !stan::is_constant_all<M, V>::value) {
            const long n = static_cast<long>(A.size());
            return n > 0 && runs_by_chunks_at_or_above_min_of_50_and_chunk_size(n)
                   && source_of_a_gather_is_read_by_chunks(A) && source_of_a_gather_is_read_by_chunks(B);
      } else {
            return false;
      }

}

template <typename M, typename V>
inline stan::math::var quad_form_of_a_column_by_chunks(const M& A,
                                                       const V& B) {

      stan::math::check_square("quad_form", "A", A);
      stan::math::check_multiplicable("quad_form", "A", A, "B", B);
      const long K = static_cast<long>(A.rows());
      const long n = K * K;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(n, 16);
      operand_run_by_chunks A_o = source_of_a_gather(A, n);
      operand_run_by_chunks B_o = source_of_a_gather(B, K);
      fill_the_nodes_of_a_source(A_o, A, n);
      fill_the_nodes_of_a_source(B_o, B, K);
      //// (cut QF3: stock's compute(), Cd = B^T A B: A's and B's values into the store chunk by chunk, t = B^T A one Eigen
      ////  GEMV over the Maps, then Cd = t B, Eigen's inner product, into one number of the store; the running sum
      ////  before, kept)
      // double value = 0.0;
      // long i_next = 0;
      // long j_next = 0;
      // for (long s = 0; s < n; s += rows_of_a_chunk) {
      //       const long e = std::min(n, s + rows_of_a_chunk);
      //       for (long k = s; k < e; k++) {
      //             value += B_o.value(i_next) * A_o.value(k) * B_o.value(j_next);
      //             if (++i_next == K) {
      //                   i_next = 0;
      //                   j_next++;
      //             }
      //       }
      // }
      double* const A_values = ::nico::auto_chunking::numbers_of_the_evaluation(n);
      double* const B_values = ::nico::auto_chunking::numbers_of_the_evaluation(K);
      double* const t_values = ::nico::auto_chunking::numbers_of_the_evaluation(K);
      double* const u_values = ::nico::auto_chunking::numbers_of_the_evaluation(K);
      double* const Cd_value = ::nico::auto_chunking::numbers_of_the_evaluation(1);
      const auto contig_vals = [](const operand_run_by_chunks& o) -> const double* {
            if (o.plain_values != nullptr) return o.plain_values;
            if (o.is_a_column == false || o.of_operand != nullptr) return nullptr;
            if (o.replayed_operation >= 0) return o.replay_values;
            if (o.reads_the_block) return o.stride == 1 ? o.block_values : nullptr;
            if (o.vars != nullptr || o.has_vars) return nullptr;
            return o.numbers;
      };
      const double* const A_src = contig_vals(A_o);
      if (A_src != nullptr) {
            for (long s = 0; s < n; s += rows_of_a_chunk) {
                  const long e = std::min(n, s + rows_of_a_chunk);
                  if (e > s) {
                        std::memcpy(A_values + s, A_src + s, static_cast<std::size_t>(e - s) * sizeof(double));
                  }
            }
      } else {
            for (long s = 0; s < n; s += rows_of_a_chunk) {
                  const long e = std::min(n, s + rows_of_a_chunk);
                  for (long k = s; k < e; k += 1L) A_values[k] = A_o.value(k);
            }
      }
      const double* const B_src = contig_vals(B_o);
      if (B_src != nullptr) {
            for (long s = 0; s < K; s += rows_of_a_chunk) {
                  const long e = std::min(K, s + rows_of_a_chunk);
                  if (e > s) {
                        std::memcpy(B_values + s, B_src + s, static_cast<std::size_t>(e - s) * sizeof(double));
                  }
            }
      } else {
            for (long s = 0; s < K; s += rows_of_a_chunk) {
                  const long e = std::min(K, s + rows_of_a_chunk);
                  for (long i = s; i < e; i += 1L) B_values[i] = B_o.value(i);
            }
      }
      const Eigen::Map<const Eigen::Matrix<double, -1, -1>> A_map(A_values, K, K);
      const Eigen::Map<const Eigen::Matrix<double, -1, 1>> B_map(B_values, K);
      Eigen::Map<Eigen::Matrix<double, 1, -1>> t(t_values, K);
      t.noalias() = B_map.transpose() * A_map;
      Eigen::Map<Eigen::Matrix<double, 1, 1>> Cd(Cd_value);
      Cd.noalias() = t * B_map;
      const double value = Cd_value[0];
      return stan::math::var(new node_of_quad_form_of_a_column_run_by_chunks(value, A_o, B_o, K, rows_of_a_chunk, A_values,
                                                                              B_values, t_values, u_values));

}

//// (cut QFM1: quad_form(A, B) with B a K x m matrix, Stan's own body of rev/fun/quad_form.hpp quad_form_vari:
////  C = (B' A) B, symmetric as 0.5 (C + C'); its reverse A.adj += (B C.adj) B' and B.adj += (A B) C.adj' + (A' B) C.adj,
////  in stock's groupings; the products a chunk of columns at a time; every room from the store of the evaluation, taken
////  once in the setup. An operand of numbers is read in place from its own buffer)
class node_of_quad_form_of_a_matrix_run_by_chunks final : public stan::math::vari {

public:
      static constexpr long numbers_of_a_record = static_cast<long>((sizeof(operand_run_by_chunks) + sizeof(double) - 1)
                                                                    / sizeof(double));
      operand_run_by_chunks* const operands_;
      operand_run_by_chunks& A_;
      operand_run_by_chunks& B_;
      const long K_;
      const long m_;
      const long columns_of_a_chunk_;
      const double* A_values_;
      const double* B_values_;
      const double* C_adjoints_;
      double* W_;
      double* AB_;
      double* AtB_;
      double* T_;
      double* T2_;

      node_of_quad_form_of_a_matrix_run_by_chunks(const operand_run_by_chunks& A,
                                                  const operand_run_by_chunks& B,
                                                  const long K,
                                                  const long m,
                                                  const long columns_of_a_chunk,
                                                  const double* A_values,
                                                  const double* B_values,
                                                  const double* C_adjoints,
                                                  double* W,
                                                  double* AB,
                                                  double* AtB,
                                                  double* T,
                                                  double* T2)
          : stan::math::vari(0.0),
            operands_(reinterpret_cast<operand_run_by_chunks*>(::nico::auto_chunking::numbers_of_the_evaluation(2 * numbers_of_a_record))),
            A_(*::new (static_cast<void*>(operands_)) operand_run_by_chunks(A)),
            B_(*::new (static_cast<void*>(operands_ + 1)) operand_run_by_chunks(B)),
            K_(K),
            m_(m),
            columns_of_a_chunk_(columns_of_a_chunk),
            A_values_(A_values),
            B_values_(B_values),
            C_adjoints_(C_adjoints),
            W_(W),
            AB_(AB),
            AtB_(AtB),
            T_(T),
            T2_(T2) {}

      void chain() final {

            const long K = K_;
            const long m = m_;
            const long c = columns_of_a_chunk_;
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> Ad(A_values_, K, K);
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> Bd(B_values_, K, m);
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> adjC(C_adjoints_, m, m);
            const auto adds_of = [](operand_run_by_chunks& o) -> double* {
                  if (o.has_vars == false || o.is_a_column == false || o.of_operand != nullptr) return nullptr;
                  if (o.replayed_operation >= 0) return o.replay_adjoints;
                  if (o.reads_the_block && o.stride == 1) {
                        if (o.gradient_zeroed_where_first_written == false) {
                              o.zero_the_gradient_of_the_rows_where_first_written(0, o.rows_of_the_read);
                              o.gradient_zeroed_where_first_written = true;
                        }
                        return o.block_gradient;
                  }
                  return nullptr;
            };
            double* const A_adds = adds_of(A_);
            double* const B_adds = adds_of(B_);
            if (A_.has_vars) {
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> W(W_, K, m);
                  W.noalias() = Bd * adjC;
                  for (long c0 = 0; c0 < K; c0 += c) {
                        const long n = std::min(c, K - c0);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> T(T_, K, n);
                        T.noalias() = W * Bd.middleRows(c0, n).transpose();
                        if (A_adds != nullptr) {
                              if (n * K > 0) {
                                    Eigen::Map<Eigen::Array<double, -1, 1>>(A_adds + c0 * K, n * K)
                                        += Eigen::Map<const Eigen::Array<double, -1, 1>>(T_, n * K);
                              }
                        } else {
                              for (long jj = 0; jj < n; jj += 1L) {
                                    for (long i = 0; i < K; i += 1L) A_.add_to_the_adjoint(i + (c0 + jj) * K, T.coeff(i, jj));
                              }
                        }
                  }
            }
            if (B_.has_vars) {
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> AB(AB_, K, m);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> AtB(AtB_, K, m);
                  AB.noalias() = Ad * Bd;
                  AtB.noalias() = Ad.transpose() * Bd;
                  for (long c0 = 0; c0 < m; c0 += c) {
                        const long n = std::min(c, m - c0);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> T(T_, K, n);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> T2(T2_, K, n);
                        T.noalias() = AB * adjC.middleRows(c0, n).transpose();
                        T2.noalias() = AtB * adjC.middleCols(c0, n);
                        if (B_adds != nullptr) {
                              if (n * K > 0) {
                                    Eigen::Map<Eigen::Array<double, -1, 1>>(B_adds + c0 * K, n * K)
                                        += Eigen::Map<const Eigen::Array<double, -1, 1>>(T_, n * K)
                                           + Eigen::Map<const Eigen::Array<double, -1, 1>>(T2_, n * K);
                              }
                        } else {
                              for (long jj = 0; jj < n; jj += 1L) {
                                    for (long i = 0; i < K; i += 1L) {
                                          B_.add_to_the_adjoint(i + (c0 + jj) * K, T.coeff(i, jj) + T2.coeff(i, jj));
                                    }
                              }
                        }
                  }
            }

      }

};

template <typename M, typename B>
inline bool quad_form_of_a_matrix_runs_by_chunks(const M& A,
                                                 const B& Bm) {

      constexpr bool A_has_vars = !stan::is_constant_all<M>::value;
      constexpr bool B_has_vars = !stan::is_constant_all<B>::value;
      //// (cut QFV2: A and B also a var_value of a dynamic matrix of numbers, read in place as a gather reads a source)
      constexpr bool A_is_read = the_dlm_reads_a_plain_matrix<M>()
                                 || std::is_same<std::decay_t<M>, stan::math::var_value<Eigen::Matrix<double, -1, -1>>>::value;
      constexpr bool B_is_read = the_dlm_reads_a_plain_matrix<B>()
                                 || std::is_same<std::decay_t<B>, stan::math::var_value<Eigen::Matrix<double, -1, -1>>>::value;
      if constexpr (A_is_read && B_is_read && (A_has_vars || B_has_vars)) {
            if (!(A.rows() == A.cols() && A.cols() == Bm.rows() && A.size() > 0 && Bm.cols() > 0)) return false;
            //// (the total count of elements alone decides whether it runs by chunks, for every matrix B; cut QFM1 b:
            ////  before, a test that B had more than min(48, chunk_size - 1) columns kept few columns on the older route,
            ////  which takes no Map)
            const long n = std::max(static_cast<long>(A.size()), static_cast<long>(Bm.size()));
            if (!runs_by_chunks_at_or_above_min_of_50_and_chunk_size(n)) return false;
            if constexpr (A_has_vars) {
                  if (!source_of_a_gather_is_read_by_chunks(A)) return false;
            }
            if constexpr (B_has_vars) {
                  if (!source_of_a_gather_is_read_by_chunks(Bm)) return false;
            }
            return true;
      } else {
            return false;
      }

}

template <typename R, typename M, typename B>
inline void quad_form_of_a_matrix_by_chunks(R& result,
                                            const M& A,
                                            const B& Bm,
                                            const bool symmetric) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_square("quad_form", "A", A);
      stan::math::check_multiplicable("quad_form", "A", A, "B", Bm);
      constexpr bool A_has_vars = !stan::is_constant_all<M>::value;
      constexpr bool B_has_vars = !stan::is_constant_all<B>::value;
      const long K = static_cast<long>(A.rows());
      const long m = static_cast<long>(Bm.cols());
      const long nA = K * K;
      const long nB = K * m;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(std::max(nA, nB), 16);
      const long columns_of_a_chunk = std::max(1L, std::min(std::max(K, m), rows_of_a_chunk / std::max(1L, K)));
      //// (each operand: of vars, its nodes through the gather and its values into a room, chunk by chunk; of numbers,
      ////  its own column-major buffer read in place, no copy)
      operand_run_by_chunks A_o{};
      operand_run_by_chunks B_o{};
      const double* A_values = nullptr;
      const double* B_values = nullptr;
      if constexpr (A_has_vars) {
            A_o = source_of_a_gather(A, nA);
            fill_the_nodes_of_a_source(A_o, A, nA);
            double* const room = ac::numbers_of_the_evaluation(nA);
            for (long s = 0; s < nA; s += rows_of_a_chunk) {
                  const long e = std::min(nA, s + rows_of_a_chunk);
                  for (long k = s; k < e; k++) room[k] = A_o.value(k);
            }
            A_values = room;
      } else {
            A_values = A.data();
      }
      if constexpr (B_has_vars) {
            B_o = source_of_a_gather(Bm, nB);
            fill_the_nodes_of_a_source(B_o, Bm, nB);
            double* const room = ac::numbers_of_the_evaluation(nB);
            for (long s = 0; s < nB; s += rows_of_a_chunk) {
                  const long e = std::min(nB, s + rows_of_a_chunk);
                  for (long k = s; k < e; k++) room[k] = B_o.value(k);
            }
            B_values = room;
      } else {
            B_values = Bm.data();
      }
      const Eigen::Map<const Eigen::Matrix<double, -1, -1>> Ad(A_values, K, K);
      const Eigen::Map<const Eigen::Matrix<double, -1, -1>> Bd(B_values, K, m);
      //// (stock: Cd = B.transpose() * A * B, grouped (B' A) B; P = B' A once, then C a chunk of columns at a time)
      Eigen::Map<Eigen::Matrix<double, -1, -1>> P(ac::numbers_of_the_evaluation(m * K), m, K);
      P.noalias() = Bd.transpose() * Ad;
      double* const C_values = ac::numbers_of_the_evaluation(m * m);
      double* const C_adjoints = ac::numbers_of_the_evaluation(m * m);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> C(C_values, m, m);
      for (long c0 = 0; c0 < m; c0 += columns_of_a_chunk) {
            const long n = std::min(columns_of_a_chunk, m - c0);
            C.middleCols(c0, n).noalias() = P * Bd.middleCols(c0, n);
      }
      //// (stock: if symmetric, M = 0.5 * (Cd + Cd'), Cd = M: each pair (i, j), (j, i) takes 0.5 (C(i, j) + C(j, i)),
      ////  the same number both ways; the diagonal is unchanged)
      if (symmetric) {
            for (long j = 0; j < m; j++) {
                  for (long i = j + 1; i < m; i++) {
                        const double v = 0.5 * (C.coeff(i, j) + C.coeff(j, i));
                        C.coeffRef(i, j) = v;
                        C.coeffRef(j, i) = v;
                  }
            }
      }
      for (long s = 0; s < m * m; s += rows_of_a_chunk) {
            const long e = std::min(m * m, s + rows_of_a_chunk);
            for (long k = s; k < e; k++) C_adjoints[k] = 0.0;
      }
      double* const W = A_has_vars ? ac::numbers_of_the_evaluation(nB) : nullptr;
      double* const AB = B_has_vars ? ac::numbers_of_the_evaluation(nB) : nullptr;
      double* const AtB = B_has_vars ? ac::numbers_of_the_evaluation(nB) : nullptr;
      double* const T = ac::numbers_of_the_evaluation(K * columns_of_a_chunk);
      double* const T2 = B_has_vars ? ac::numbers_of_the_evaluation(K * columns_of_a_chunk) : nullptr;
      (void)(new node_of_quad_form_of_a_matrix_run_by_chunks(A_o, B_o, K, m, columns_of_a_chunk, A_values, B_values,
                                                             C_adjoints, W, AB, AtB, T, T2));
      //// (cut QFV2: a var_value result, made over C's two stores as MLT5 / MSV1 make one, a view, nothing copied; made
      ////  after the node, so the node reads C_adjoints after the result's reverse)
      if constexpr (stan::is_var_matrix<R>::value) {
            const Eigen::Map<typename R::value_type> values_of_the_result(C_values, m, m);
            const Eigen::Map<typename R::value_type> adjoints_of_the_result(C_adjoints, m, m);
            result = R(new stan::math::vari_value<typename R::value_type>(values_of_the_result, adjoints_of_the_result));
      } else {
            hold_the_result_over_two_stores(result, C_values, C_adjoints, m, m);
      }

}

}  // namespace chunked_functions
}  // namespace nico
