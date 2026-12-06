#pragma once
//// corr_matrix_constrain of (K (K - 1)) / 2 free values y into a K x K correlation matrix x, chunk by chunk (the one
//// design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of
//// stan/math/prim/constraint/corr_matrix_constrain.hpp (its body for a column of vars), in its order:
//// read_corr_matrix(corr_constrain(y, lp), K, lp), that is z = tanh(y) with lp += sum(log1m(square(z))); then
//// stan/math/prim/fun/read_corr_L.hpp with its log_prob, lp += 0.5 (the sum over the CPCs of the columns 0 to K - 3
//// of (K - c - 2) log1m(square(z)), c the column), and L: L(0, 0) = 1, column 0 below the diagonal z, acc of each row
//// 1 - z z, then for each column c = 1 to K - 2 L(c, c) = sqrt(acc of row c), L(r, c) = z sqrt(acc of row r) and
//// acc of row r *= 1 - z z for each row r > c, and last L(K - 1, K - 1) = sqrt(acc of row K - 1); x =
//// multiply_lower_tri_self_transpose(L) (functions/cov_matrix_constrain.hpp's two functions). The z's (Stan's CPCs)
//// are in Stan's order, column by column below the diagonal; run chunk by chunk over them, the row, the column and
//// each row's acc carried from chunk to chunk. Its reverse is the reverse of those same operations as Stan's autodiff
//// runs them on a column of vars (sqrt: a.adj += adj / (2 val); a var times a var; 1 - q; square through z z; log1m:
//// a.adj += adj / (a - 1); tanh: a.adj += adj / cosh^2), the last z first, each row's acc adjoint carried back from
//// chunk to chunk; the acc of each z before its column's update is kept from the forward (one number a z), as Stan's
//// autodiff keeps it in its node. The one place Stan's order is not kept is the product's sums (see
//// functions/cov_matrix_constrain.hpp). Every store (L, its adjoints, x's values and adjoints, the acc's) is in the
//// store of the evaluation made once (numbers_of_the_evaluation); x is the caller's matrix, filled in by reference with
//// handles onto x's two stores (hold_a_matrix_over_two_stores_of_the_evaluation, functions/stochastic_column_constrain
//// .hpp, agent 14's, used as it is). One node, made before x is filled in (so its reverse runs after every reader).
#include <NicoStan/auto_chunking_in_var/functions/cov_matrix_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/corr_matrix_constrain_declared.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (read_corr_L's forward for one CPC z, at row r and column c of L (K x K, column-major): Stan's own maths of
////  stan/math/prim/fun/read_corr_L.hpp, its body without log_prob; acc_of_each_row indexed by L's row; the acc of the
////  row before the column's update kept in acc_before[p])
inline void read_corr_L_forward_of_a_CPC(const double z,
                                         const long r,
                                         const long c,
                                         const long p,
                                         const long K,
                                         double* L,
                                         double* acc_of_each_row,
                                         double* acc_before) {

      if (c == 0) {
            L[r] = z;
            acc_of_each_row[r] = 1.0 - z * z;
            acc_before[p] = 1.0;
            return;
      }
      if (r == c + 1) {
            L[c * K + c] = std::sqrt(acc_of_each_row[c]);
      }
      acc_before[p] = acc_of_each_row[r];
      L[c * K + r] = z * std::sqrt(acc_of_each_row[r]);
      acc_of_each_row[r] = acc_of_each_row[r] * (1.0 - z * z);

}
//// (its reverse for that CPC, the adjoint z takes from L's adjoints (Stan's tape order: the acc update, then
////  L(r, c) = z s, then s = sqrt(acc)); adjoint_of_each_row holds each row's acc adjoint, carried back, its start
////  L(r, r).adj / (2 L(r, r)) at the row's last column c = r - 1)
inline double read_corr_L_reverse_of_a_CPC(const double z,
                                           const long r,
                                           const long c,
                                           const long p,
                                           const long K,
                                           const double* L,
                                           const double* L_adjoints,
                                           const double* acc_before,
                                           double* adjoint_of_each_row) {

      if (c == r - 1) {
            adjoint_of_each_row[r] = L_adjoints[r * K + r] / (2.0 * L[r * K + r]);
      }
      const double g = adjoint_of_each_row[r];
      if (c >= 1) {
            const double acc = acc_before[p];
            const double w = 1.0 - z * z;
            const double s = std::sqrt(acc);
            //// (acc after = acc w)
            double acc_adj = g * w;
            const double w_adj = g * acc;
            //// (w = 1 - q, q = z z)
            const double q_adj = 0.0 - w_adj;
            double z_adj = q_adj * z;
            z_adj += q_adj * z;
            //// (L(r, c) = z s)
            const double L_adj = L_adjoints[c * K + r];
            z_adj += L_adj * s;
            const double s_adj = L_adj * z;
            //// (s = sqrt(acc))
            acc_adj += s_adj / (2.0 * s);
            adjoint_of_each_row[r] = acc_adj;
            return z_adj;
      }
      //// (L(r, 0) is z itself; acc = 1 - q, q = z z)
      double z_adj = L_adjoints[r];
      const double q_adj = 0.0 - g;
      z_adj += q_adj * z;
      z_adj += q_adj * z;
      return z_adj;

}

template <bool Jacobian>
class node_of_a_corr_matrix_constrain_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks y_;
      const double* L_;
      double* L_adjoints_;
      const double* x_adjoints_;
      const double* acc_before_;
      double* adjoint_of_each_row_;
      const long K_;
      const long free_values_;
      const long rows_of_a_chunk_;
      const long elements_of_a_chunk_;
      //// (cut EX2, #3's FASTER WAY: tanh(y_p) of the forward, kept in the store of the evaluation, as stock's tanh vari
      ////  keeps its value)
      const double* z_;

      node_of_a_corr_matrix_constrain_run_by_chunks(const double value,
                                                    const operand_run_by_chunks& y,
                                                    const double* L,
                                                    double* L_adjoints,
                                                    const double* x_adjoints,
                                                    const double* acc_before,
                                                    double* adjoint_of_each_row,
                                                    const long K,
                                                    const long free_values,
                                                    const long rows_of_a_chunk,
                                                    const long elements_of_a_chunk,
                                                    const double* z)
          : stan::math::vari(value),
            y_(y),
            L_(L),
            L_adjoints_(L_adjoints),
            x_adjoints_(x_adjoints),
            acc_before_(acc_before),
            adjoint_of_each_row_(adjoint_of_each_row),
            K_(K),
            free_values_(free_values),
            rows_of_a_chunk_(rows_of_a_chunk),
            elements_of_a_chunk_(elements_of_a_chunk),
            z_(z) {}

      //// (the product's reverse first, as Stan's tape runs it; then, the last z first, chunk by chunk from the last
      ////  chunk: read_corr_L's reverse, then its log_prob terms' and corr_constrain's, then tanh's; this node's adjoint
      ////  is lp's)
      void chain() final {

            const double lp_adj = this->adj_;
            reverse_of_a_lower_triangle_times_its_transpose_by_chunks(L_, x_adjoints_, L_adjoints_, K_,
                                                                      elements_of_a_chunk_);
            long r = K_ - 1;
            long c = K_ - 2;
            //// (cut BC9, UV1's form: a stride-1 block read of vars takes its adds' place once, and in place of the zeroing
            ////  of the whole read at its first add, each chunk asks the engine whether its rows are first written, so the
            ////  one write of each free value p assigns then, else adds; every other kind keeps add_to_the_adjoint)
            double* y_adds = nullptr;
            bool the_chunks_decide = false;
            if (y_.is_a_column && y_.has_vars && y_.of_operand == nullptr && y_.replayed_operation < 0 && y_.reads_the_block
                && y_.stride == 1) {
                  y_adds = y_.block_gradient;
                  the_chunks_decide = y_.gradient_zeroed_where_first_written == false;
            }
            auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            const long last_start = ((free_values_ - 1) / rows_of_a_chunk_) * rows_of_a_chunk_;
            for (long s = last_start; s >= 0L; s -= rows_of_a_chunk_) {
                  const long e = std::min(free_values_, s + rows_of_a_chunk_);
                  const long len = e - s;
                  const bool assigned = the_chunks_decide
                                        && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, y_adds + s, len);
                  if (y_adds != nullptr && assigned && y_.block_values != nullptr) {
                        for (long p = e - 1L; p >= s; p -= 1L) {
                              const double z = z_[p];
                              double z_adj = read_corr_L_reverse_of_a_CPC(z, r, c, p, K_, L_, L_adjoints_, acc_before_,
                                                                          adjoint_of_each_row_);
                              if constexpr (Jacobian) {
                                    if (c <= K_ - 3L) {
                                          const double log1m_adj = (lp_adj * 0.5) * static_cast<double>(K_ - c - 2L);
                                          z_adj += (log1m_adj / (z * z - 1.0)) * 2.0 * z;
                                    }
                              }
                              y_adds[p] = z_adj;
                              if (r > c + 1L) {
                                    r -= 1L;
                              } else {
                                    c -= 1L;
                                    r = K_ - 1L;
                              }
                        }
                        Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(y_adds + s, len);
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> v_arr(y_.block_values + s, len);
                        if constexpr (Jacobian) {
                              const Eigen::Map<const Eigen::Array<double, -1, 1>> z_arr(z_ + s, len);
                              g_arr = g_arr / v_arr.cosh().square() - (2.0 * lp_adj) * z_arr;
                        } else {
                              g_arr /= v_arr.cosh().square();
                        }
                  } else {
                        for (long p = e - 1L; p >= s; p -= 1L) {
                              const double v = y_.value(p);
                              const double z = z_[p];
                              double z_adj = read_corr_L_reverse_of_a_CPC(z, r, c, p, K_, L_, L_adjoints_, acc_before_,
                                                                          adjoint_of_each_row_);
                              if constexpr (Jacobian) {
                                    if (c <= K_ - 3L) {
                                          const double log1m_adj = (lp_adj * 0.5) * static_cast<double>(K_ - c - 2L);
                                          z_adj += (log1m_adj / (z * z - 1.0)) * 2.0 * z;
                                    }
                                    z_adj += (lp_adj / (z * z - 1.0)) * 2.0 * z;
                              }
                              const double a_cosh = std::cosh(v);
                              if (y_adds != nullptr) {
                                    if (assigned) y_adds[p] = z_adj / (a_cosh * a_cosh); else y_adds[p] += z_adj / (a_cosh * a_cosh);
                              } else {
                                    y_.add_to_the_adjoint(p, z_adj / (a_cosh * a_cosh));
                              }
                              if (r > c + 1L) {
                                    r -= 1L;
                              } else {
                                    c -= 1L;
                                    r = K_ - 1L;
                              }
                        }
                  }
            }
            //// (cut BC9: every chunk's rows now zeroed where first written or assigned, so the flag is set once here)
            if (the_chunks_decide) y_.gradient_zeroed_where_first_written = true;

      }

};

//// (the node made, and added into lp when Jacobian, outside the loops of the forward: GCC -O3 otherwise hoists the
////  stack's thread_local address over those loops, which ld cannot relax in an executable, as
////  make_the_node_of_a_unit_vector_constrain in functions/unit_vector_constrain.hpp)
template <bool Jacobian>
__attribute__((noinline)) void make_the_node_of_a_corr_matrix_constrain(const double jacobian,
                                                                         const operand_run_by_chunks& y_o,
                                                                         const double* L,
                                                                         double* L_adjoints,
                                                                         const double* x_adjoints,
                                                                         const double* acc_before,
                                                                         double* adjoint_of_each_row,
                                                                         const long K,
                                                                         const long free_values,
                                                                         const long rows_of_a_chunk,
                                                                         const long elements_of_a_chunk,
                                                                         stan::math::var* lp,
                                                                         const double* z) {

      stan::math::var term(new node_of_a_corr_matrix_constrain_run_by_chunks<Jacobian>(
          jacobian, y_o, L, L_adjoints, x_adjoints, acc_before, adjoint_of_each_row, K, free_values, rows_of_a_chunk,
          elements_of_a_chunk, z));
      if constexpr (Jacobian) {
            *lp += term;
      }

}

template <typename T>
bool corr_matrix_runs_by_chunks(const T& y,
                                const long K) {

      const long elements_of_x = K * K;
      return K >= 2 && static_cast<long>(y.size()) == (K * (K - 1)) / 2 && runs_by_chunks(elements_of_x)
             && ::nico::auto_chunking::rows_are_cut(elements_of_x) && rows_are_read_by_chunks(y);

}

template <bool Jacobian, typename T, typename X>
void corr_matrix_constrain_by_chunks(const T& y,
                                     const long K,
                                     stan::math::var* lp,
                                     X& x) {

      namespace ac = ::nico::auto_chunking;
      const long free_values = static_cast<long>(y.size());
      const long elements_of_x = K * K;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(free_values, bytes_of_a_row_of<T>() + 8);
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements_of_x, 32);
      operand_run_by_chunks y_o = operand_of(y, free_values, 1);
      double* const L = ac::numbers_of_the_evaluation(elements_of_x);
      double* const L_adjoints = ac::numbers_of_the_evaluation(elements_of_x);
      double* const x_values = ac::numbers_of_the_evaluation(elements_of_x);
      double* const x_adjoints = ac::numbers_of_the_evaluation(elements_of_x);
      double* const acc_before = ac::numbers_of_the_evaluation(free_values);
      double* const acc_of_each_row = ac::numbers_of_the_evaluation(K);
      double* const adjoint_of_each_row = ac::numbers_of_the_evaluation(K);
      //// (cut EX2: every z = tanh(y_p) kept for the reverse, as stock's tanh vari keeps its value)
      double* const z_of_the_forward = ac::numbers_of_the_evaluation(free_values);
      //// (Stan's forward, chunk by chunk over the z's in Stan's order, column c by column, rows r = c + 1 to K - 1 in
      ////  each; corr_constrain's Jacobian terms and read_corr_L's, each summed into one number)
      double jacobian_of_corr_constrain = 0.0;
      double jacobian_of_read_corr_L = 0.0;
      long r = 1;
      long c = 0;
      for (long s = 0L; s < free_values; s += rows_of_a_chunk) {
            const long e = std::min(free_values, s + rows_of_a_chunk);
            const long len = e - s;
            fill_the_rows_of(y_o, y, s, len);
            if constexpr (stan::is_stan_scalar<std::decay_t<T>>::value == false) {
                  const auto y_arr = values_of_the_chunk(y_o, y, s, len);
                  Eigen::Map<Eigen::Array<double, -1, 1>> z_arr(z_of_the_forward + s, len);
                  z_arr = y_arr.tanh();
                  if constexpr (Jacobian) {
                        Eigen::Map<Eigen::Array<double, -1, 1>> l1m_arr(acc_before + s, len);
                        l1m_arr = (-z_arr.square()).log1p();
                        jacobian_of_corr_constrain += l1m_arr.sum();
                  }
                  for (long p = s; p < e; p += 1L) {
                        const double z = z_of_the_forward[p];
                        if constexpr (Jacobian) {
                              const double log1m_of_z_squared = acc_before[p];
                              if (c <= K - 3L) {
                                    jacobian_of_read_corr_L += static_cast<double>(K - c - 2L) * log1m_of_z_squared;
                              }
                        }
                        read_corr_L_forward_of_a_CPC(z, r, c, p, K, L, acc_of_each_row, acc_before);
                        if (r < K - 1L) {
                              r += 1L;
                        } else {
                              c += 1L;
                              r = c + 1L;
                        }
                  }
            } else {
                  for (long p = s; p < e; p += 1L) {
                        const double z = std::tanh(y_o.value(p));
                        z_of_the_forward[p] = z;
                        if constexpr (Jacobian) {
                              const double log1m_of_z_squared = stan::math::log1m(z * z);
                              jacobian_of_corr_constrain += log1m_of_z_squared;
                              if (c <= K - 3L) {
                                    jacobian_of_read_corr_L += static_cast<double>(K - c - 2L) * log1m_of_z_squared;
                              }
                        }
                        read_corr_L_forward_of_a_CPC(z, r, c, p, K, L, acc_of_each_row, acc_before);
                        if (r < K - 1L) {
                              r += 1L;
                        } else {
                              c += 1L;
                              r = c + 1L;
                        }
                  }
            }
      }
      L[0] = 1.0;
      L[(K - 1) * K + (K - 1)] = std::sqrt(acc_of_each_row[K - 1]);
      //// (x = multiply_lower_tri_self_transpose(L), chunk by chunk over x's K K elements)
      lower_triangle_times_its_transpose_by_chunks(L, x_values, x_adjoints, K, elements_of_a_chunk);
      make_the_node_of_a_corr_matrix_constrain<Jacobian>(
          jacobian_of_corr_constrain + 0.5 * jacobian_of_read_corr_L, y_o, L, L_adjoints, x_adjoints, acc_before,
          adjoint_of_each_row, K, free_values, rows_of_a_chunk, elements_of_a_chunk, lp, z_of_the_forward);
      //// (x holds no element of its own: handles onto the engine's operations over x_values and x_adjoints)
      hold_a_matrix_over_two_stores_of_the_evaluation(x, x_values, x_adjoints, K, K);

}

template <bool Jacobian, typename T>
auto corr_matrix_constrain_returned_by_chunks(const T& y,
                                              const long K,
                                              stan::math::var* lp) {

      ::nico::auto_chunking::var_matrix x;
      corr_matrix_constrain_by_chunks<Jacobian>(y, K, lp, x);
      return x;

}

}  // namespace chunked_functions
}  // namespace nico
