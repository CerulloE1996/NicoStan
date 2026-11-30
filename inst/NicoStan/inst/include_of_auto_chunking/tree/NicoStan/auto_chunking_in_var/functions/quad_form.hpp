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
#include <stan/math/prim/err.hpp>
#include <algorithm>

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
            auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            //// (cut DIV5: i = k % K_ and j = k / K_ stepped with k instead of two integer divisions an element)
            long i_next = 0;
            long j_next = 0;
            for (long s = 0; s < n; s += rows_of_a_chunk_) {
                  const long e = std::min(n, s + rows_of_a_chunk_);
                  const bool assigned = the_chunks_decide
                                        && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, A_adds + s, e - s);
                  for (long k = s; k < e; k++) {
                        const long i = i_next;
                        const long j = j_next;
                        if (++i_next == K_) {
                              i_next = 0;
                              j_next++;
                        }
                        const double B_i = B_.value(i);
                        const double B_j = B_.value(j);
                        if (A_adds != nullptr) {
                              if (assigned) A_adds[k] = a * B_i * B_j; else A_adds[k] += a * B_i * B_j;
                        } else if (A_.has_vars) {
                              A_.add_to_the_adjoint(k, a * B_i * B_j);
                        }
                        //// (cut QF3: B's adds no longer element by element here; stock's chainB below. Before, kept)
                        // if (B_adds != nullptr) {
                        //       B_adds[i] += a * A_ij * B_j;
                        //       B_adds[j] += a * B_i * A_ij;
                        // } else if (B_.has_vars) {
                        //       B_.add_to_the_adjoint(i, a * A_ij * B_j);
                        //       B_.add_to_the_adjoint(j, a * B_i * A_ij);
                        // }
                  }
            }
            //// (cut QF2: every chunk's rows of the matrix now zeroed where first written or assigned, so its flag once here)
            if (the_chunks_decide) A_.gradient_zeroed_where_first_written = true;
            //// (cut QF3: stock's chainB, B.adj += (A B) a + (A^T B) a: u = A B one Eigen GEMV over the Maps of the store,
            ////  A^T B the forward's t (Eigen runs B^T A as that transposed GEMV), then each B_i's one add)
            if (B_.has_vars) {
                  const Eigen::Map<const Eigen::Matrix<double, -1, -1>> A_map(A_values_, K_, K_);
                  const Eigen::Map<const Eigen::Matrix<double, -1, 1>> B_map(B_values_, K_);
                  Eigen::Map<Eigen::Matrix<double, -1, 1>> u(u_values_, K_);
                  u.noalias() = A_map * B_map;
                  for (long s = 0; s < K_; s += rows_of_a_chunk_) {
                        const long e = std::min(K_, s + rows_of_a_chunk_);
                        for (long i = s; i < e; i++) {
                              const double add_of_B_i = a * u_values_[i] + a * t_values_[i];
                              if (B_adds != nullptr) {
                                    B_adds[i] += add_of_B_i;
                              } else {
                                    B_.add_to_the_adjoint(i, add_of_B_i);
                              }
                        }
                  }
            }

      }

};

template <typename M, typename V>
inline bool quad_form_of_a_column_runs_by_chunks(const M& A,
                                                 const V& B) {

      if constexpr (is_a_source_of_a_gather<M>::value && is_a_source_of_a_gather<V>::value
                    && stan::is_eigen_matrix_dynamic<std::decay_t<M>>::value
                    && stan::is_eigen_col_vector<std::decay_t<V>>::value && !stan::is_constant_all<M, V>::value) {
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
      for (long s = 0; s < n; s += rows_of_a_chunk) {
            const long e = std::min(n, s + rows_of_a_chunk);
            for (long k = s; k < e; k++) A_values[k] = A_o.value(k);
      }
      for (long s = 0; s < K; s += rows_of_a_chunk) {
            const long e = std::min(K, s + rows_of_a_chunk);
            for (long i = s; i < e; i++) B_values[i] = B_o.value(i);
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

}  // namespace chunked_functions
}  // namespace nico
