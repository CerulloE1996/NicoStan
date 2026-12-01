#pragma once
//// mdivide_right_tri_low(b, A), chunk by chunk (agent 101, 25 Nov). Stock's body (prim/fun/mdivide_right_tri_low.hpp):
//// mdivide_right_tri<Eigen::Lower>(b, A), so stock's checks of mdivide_right_tri (check_square, check_multiplicable),
//// then the route of functions/mdivide_right_tri.hpp with TriView Lower: no second copy.
#include <NicoStan/auto_chunking_in_var/functions/mdivide_right_tri.hpp>
#include <NicoStan/auto_chunking_in_var/functions/mdivide_right_tri_low_declared.hpp>
#include <stan/math/prim/err/check_square.hpp>
#include <stan/math/prim/err/check_multiplicable.hpp>
//// (mdivide_left_tri_low of a matrix right-hand side by chunks of its columns, brought in here with the rows routes)
#include <NicoStan/auto_chunking_in_var/functions/mdivide_left_tri_low.hpp>
//// (quad_form_sym of a matrix B by chunks of its columns, brought in here with the same stores)
#include <NicoStan/auto_chunking_in_var/functions/quad_form_sym.hpp>
//// (cut VS1b: the gebp entry of Eigen on stan::math::var arithmetic, sum_of_a_gebp_entry_as_stock_on_vars, and Eigen's
////  blocking of a solve on stan::math::var, defined once there)
#include <NicoStan/auto_chunking_in_var/functions/inverse_spd.hpp>

namespace nico {
namespace chunked_functions {

//// ---- Cut LT1: mdivide_right_tri_low(b, A) with a triangle of vars, stock's own tape on numbers. Stock (prim
//// ---- mdivide_right_tri :38-43) solves A^T (Upper, row-major) against ret_type(b).transpose(); the Solve's PlainObject
//// ---- takes the Options of Transpose<Matrix>, RowMajor, so Eigen's RowMajor-other triangular_solve_matrix runs its
//// ---- OnTheRight kernel (TriangularSolverMatrix.h :186-330) with Mode Lower on A itself (col-major) and b's R x K
//// ---- (cut VS1b, which corrects LT1's reading of the OnTheLeft kernel). For each column j and each block i2 of Eigen's
//// ---- mc, one node inv = RealScalar(1) / A_jj; for each element, the gebp sums and the panel's own subtractions, then
//// ---- x = r * inv. The forward runs those steps on numbers in the store in stan::math::var's arithmetic; the one node's
//// ---- chain() gives each node's own partial in the reverse: x's operator* (r += adj inv, inv += adj r), each subtract
//// ---- (other += adj, the product -= adj), the products, and inv's operator/ (A_jj -= adj 1.0 / (A_jj A_jj)) once a
//// ---- block. The adjoints' order is the folded class.
struct triangle_of_vars_solved_in_the_store {

      long R = 0;
      long K = 0;
      long rows_of_a_chunk = 1;
      //// (cut VS1b: Eigen's mc of the solve, the size of a block of one inv node, and its kc)
      long rows_of_a_block_of_eigen = 1;
      long blocks_of_eigen = 1;
      long kc_of_eigen = 1;
      //// (cut VS1b: the K numbers of the one being solved, in order of A's columns)
      double* one_of_b = nullptr;
      double* A_values = nullptr;
      double* A_adjoints = nullptr;
      double* recip = nullptr;
      double* r_values = nullptr;
      double* b_values = nullptr;
      double* x_values = nullptr;
      //// (cut MRT1: x again, row by row, R x K row-major, for the reverse's reads of a row of x)
      double* x_rows = nullptr;
      double* x_adjoints = nullptr;
      double* G = nullptr;
      double* a_adj_blocks = nullptr;

};

#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
//// (cut VS1b: one of b's R solved as Eigen 3.4's triangular_solve_matrix<OnTheRight, Lower or Upper, ColMajor tri,
////  ColMajor other> (TriangularSolverMatrix.h :186-330) on stan::math::var arithmetic; each of the R is on its own in
////  every number. x holds its K values of b in and its solution out; r_values (at stride r_stride) takes each r before
////  x = r * inv. Lower: kc blocks [k2 - actual_kc, k2) from K down; panels of SmallPanelWidth from the block's last;
////  each panel's gebp first, x(j) -= the sum over the block's columns after the panel; then in the panel j from its
////  last, r(j) -= x(l) A(l, j) for l = j + 1 .. in order, one subtraction each, and x(j) = r(j) inv_j; after the block,
////  the gebp to every column before it. Upper mirrors it from k2 = 0. odd_last: this one is the odd last of its block
////  of Eigen's mc, so a gebp in a group of four columns (j < (cols / 4) 4 of that call) takes two accumulators)
__attribute__((noinline)) inline void one_of_b_solved_on_the_right_as_stock_on_vars(const double* A,
                                                                                   const double* recip,
                                                                                   const long K,
                                                                                   const long kc,
                                                                                   double* x,
                                                                                   double* r_values,
                                                                                   const long r_stride,
                                                                                   const bool lower,
                                                                                   const bool odd_last) {

      constexpr long W = small_panel_width_of_eigen_on_vars;
      if (lower) {
            for (long k2 = K; k2 > 0; k2 -= kc) {
                  const long actual_kc = std::min(k2, kc);
                  const long actual_k2 = k2 - actual_kc;
                  const long first_panel = actual_kc - (((actual_kc % W) != 0) ? (actual_kc % W) : W);
                  for (long j2 = first_panel; j2 >= 0; j2 -= W) {
                        const long width = std::min(actual_kc - j2, W);
                        const long absolute_j2 = actual_k2 + j2;
                        const long panel_offset = j2 + width;
                        const long panel_length = actual_kc - j2 - width;
                        if (panel_length > 0) {
                              const long l0 = actual_k2 + panel_offset;
                              const long in_groups = (width / 4) * 4;
                              for (long t = 0; t < width; t++) {
                                    const long jj = absolute_j2 + t;
                                    x[jj] = x[jj] - sum_of_a_gebp_entry_as_stock_on_vars(x + l0, 1, A + l0 + jj * K, 1, panel_length, odd_last && t < in_groups);
                              }
                        }
                        for (long k = 0; k < width; k++) {
                              const long j = absolute_j2 + width - k - 1;
                              for (long k3 = 0; k3 < k; k3++) {
                                    const long l = j + 1 + k3;
                                    const double p = x[l] * A[l + j * K];
                                    x[j] = x[j] - p;
                              }
                              r_values[j * r_stride] = x[j];
                              x[j] = x[j] * recip[j];
                        }
                  }
                  const long rs = actual_k2;
                  const long in_groups = (rs / 4) * 4;
                  for (long jj = 0; jj < rs; jj++) {
                        x[jj] = x[jj] - sum_of_a_gebp_entry_as_stock_on_vars(x + actual_k2, 1, A + actual_k2 + jj * K, 1, actual_kc, odd_last && jj < in_groups);
                  }
            }
      } else {
            for (long k2 = 0; k2 < K; k2 += kc) {
                  const long actual_kc = std::min(K - k2, kc);
                  const long actual_k2 = k2;
                  const long start_panel = k2 + actual_kc;
                  const long rs = K - k2 - actual_kc;
                  for (long j2 = 0; j2 < actual_kc; j2 += W) {
                        const long width = std::min(actual_kc - j2, W);
                        const long absolute_j2 = actual_k2 + j2;
                        const long panel_length = j2;
                        if (panel_length > 0) {
                              const long in_groups = (width / 4) * 4;
                              for (long t = 0; t < width; t++) {
                                    const long jj = absolute_j2 + t;
                                    x[jj] = x[jj] - sum_of_a_gebp_entry_as_stock_on_vars(x + actual_k2, 1, A + actual_k2 + jj * K, 1, panel_length, odd_last && t < in_groups);
                              }
                        }
                        for (long k = 0; k < width; k++) {
                              const long j = absolute_j2 + k;
                              for (long k3 = 0; k3 < k; k3++) {
                                    const long l = absolute_j2 + k3;
                                    const double p = x[l] * A[l + j * K];
                                    x[j] = x[j] - p;
                              }
                              r_values[j * r_stride] = x[j];
                              x[j] = x[j] * recip[j];
                        }
                  }
                  const long in_groups = (rs / 4) * 4;
                  for (long jj = start_panel; jj < K; jj++) {
                        x[jj] = x[jj] - sum_of_a_gebp_entry_as_stock_on_vars(x + actual_k2, 1, A + actual_k2 + jj * K, 1, actual_kc, odd_last && (jj - start_panel) < in_groups);
                  }
            }
      }

}
#pragma GCC pop_options

//// (cut LT2: TriView Lower, A^T Upper, back substitution; TriView Upper, A^T Lower, forward substitution, the mirror)
template <Eigen::UpLoType TriView>
class node_of_a_triangle_of_vars_solved final : public stan::math::vari {

public:
      triangle_of_vars_solved_in_the_store s_;
      const matrix_operand_run_by_chunks a_;
      const matrix_operand_run_by_chunks b_;

      node_of_a_triangle_of_vars_solved(const triangle_of_vars_solved_in_the_store& s,
                                        const matrix_operand_run_by_chunks& a,
                                        const matrix_operand_run_by_chunks& b)
          : stan::math::vari(0.0), s_(s), a_(a), b_(b) {}

      void chain() final {

            const triangle_of_vars_solved_in_the_store& s = s_;
            const long R = s.R;
            const long K = s.K;
            for (long k = 0; k < K * K; k++) s.A_adjoints[k] = 0.0;
            for (long k = 0; k < K * s.blocks_of_eigen; k++) s.a_adj_blocks[k] = 0.0;
            //// (each row of b from the last; in a row, the columns from the first, the reverse of the forward's order)
            for (long i = R - 1; i >= 0; i--) {
                  const long block = i / s.rows_of_a_block_of_eigen;
                  for (long j = 0; j < K; j++) s.G[j] = s.x_adjoints[i + j * R];
                  constexpr bool lower = (TriView == Eigen::Lower);
                  for (long t = 0; t < K; t++) {
                        //// (Lower: j from 0 up, the forward made j from K - 1 down; Upper: j from K - 1 down)
                        const long j = lower ? t : K - 1 - t;
                        const double g = s.G[j];
                        //// (x = r * a: r.adj += adj * a, a.adj += adj * r)
                        const double r_adj = g * s.recip[j];
                        s.a_adj_blocks[j + block * K] += g * s.r_values[i + j * R];
                        //// (r = other - sum: other.adj += adj; the sum's adj -= adj, so each product A(m, j) x(i, m)
                        ////  takes -r_adj: A(m, j) += (-r_adj) x(i, m), x(i, m) += (-r_adj) A(m, j))
                        b_.add_to_the_adjoint(i + j * R, r_adj);
                        const double minus_r_adj = -r_adj;
                        const long m_begin = lower ? j + 1 : 0;
                        const long m_end = lower ? K : j;
                        for (long m = m_begin; m < m_end; m++) {
                              //// (cut MRT1: x's row i read row-major, one cache line for many m, not stride R)
                              s.A_adjoints[m + j * K] += minus_r_adj * s.x_rows[i * K + m];
                              s.G[m] += minus_r_adj * s.A_values[m + j * K];
                        }
                  }
            }
            //// (a = Scalar(1) / A_ii, one node a block: A_ii.adj -= adj * 1.0 / (A_ii * A_ii), the blocks from the last)
            for (long j = 0; j < K; j++) {
                  const double d = s.A_values[j + j * K];
                  for (long block = s.blocks_of_eigen - 1; block >= 0; block--) {
                        s.A_adjoints[j + j * K] -= s.a_adj_blocks[j + block * K] * 1.0 / (d * d);
                  }
            }
            //// (A's own triangle, the diagonal included, into A's operand; triangularView<TriView> reads no other element)
            for (long q = 0; q < K; q++) {
                  const long p_begin = (TriView == Eigen::Lower) ? q : 0;
                  const long p_end = (TriView == Eigen::Lower) ? K : q + 1;
                  for (long p = p_begin; p < p_end; p++) a_.add_to_the_adjoint(p + q * K, s.A_adjoints[p + q * K]);
            }

      }

};

template <Eigen::UpLoType TriView, typename Plain, typename TB, typename TA>
inline result_of_rows_solved_t<Plain> mdivide_right_tri_of_a_triangle_of_vars(const TB& b,
                                                                            const TA& A) {

      namespace ac = ::nico::auto_chunking;
      triangle_of_vars_solved_in_the_store s;
      s.R = static_cast<long>(b.rows());
      s.K = static_cast<long>(A.rows());
      const long R = s.R;
      const long K = s.K;
      //// (MR1's form: a row of b is K entries)
      s.rows_of_a_chunk = std::max(1L, rows_of_a_chunk_by_the_calculator(R, K * (bytes_of_a_row_of<TB>() + 16)));
      //// (cut VS1b: stock's blocking of the solve, gemm_blocking_space<RowMajor>(K, R, K): m_mc = R, m_nc = K, m_kc = K,
      ////  Eigen's own computeProductBlockingSizes on stan::math::var; the kernel's mc = min(R, blocking.mc()) is a block
      ////  of one inv node)
      long mc = 1;
      blocking_of_a_solve_of_eigen_on_vars(K, R, K, s.kc_of_eigen, mc);
      s.rows_of_a_block_of_eigen = mc;
      s.blocks_of_eigen = (R + mc - 1) / mc;
      s.one_of_b = ac::numbers_of_the_evaluation(K);
      s.A_values = ac::numbers_of_the_evaluation(K * K);
      s.A_adjoints = ac::numbers_of_the_evaluation(K * K);
      s.recip = ac::numbers_of_the_evaluation(K);
      s.r_values = ac::numbers_of_the_evaluation(R * K);
      s.b_values = ac::numbers_of_the_evaluation(R * K);
      s.x_values = ac::numbers_of_the_evaluation(R * K);
      s.x_rows = ac::numbers_of_the_evaluation(R * K);
      s.x_adjoints = zeros_in_the_store(R * K, s.rows_of_a_chunk * K);
      s.G = ac::numbers_of_the_evaluation(K);
      s.a_adj_blocks = ac::numbers_of_the_evaluation(K * s.blocks_of_eigen);
      matrix_operand_run_by_chunks a_o = matrix_operand_of(A);
      values_of_A_into_the_block(a_o, A, s.A_values, K, s.rows_of_a_chunk, "mdivide_right_tri", "A", false);
      matrix_operand_run_by_chunks b_o = matrix_operand_of(b);
      values_into_a_block(b_o, b, s.b_values, R * K, s.rows_of_a_chunk * K);
      //// (inv_rjj = RealScalar(1) / A_jj, the value of each block's node)
      for (long j = 0; j < K; j++) s.recip[j] = 1.0 / s.A_values[j + j * K];
      //// (cut VS1b: each of b's R, a chunk after another, through Eigen's OnTheRight kernel in stan::math::var's
      ////  arithmetic; odd_last is Eigen's peeled_mc2 test of the block of mc it falls in)
      constexpr bool lower = (TriView == Eigen::Lower);
      for (long s0 = 0; s0 < R; s0 += s.rows_of_a_chunk) {
            const long e = std::min(R, s0 + s.rows_of_a_chunk);
            for (long i = s0; i < e; i++) {
                  const long i2 = (i / mc) * mc;
                  const long actual_mc = std::min(mc, R - i2);
                  const bool odd_last = ((actual_mc % 2) == 1) && (i == i2 + actual_mc - 1);
                  for (long j = 0; j < K; j++) s.one_of_b[j] = s.b_values[i + j * R];
                  one_of_b_solved_on_the_right_as_stock_on_vars(s.A_values, s.recip, K, s.kc_of_eigen, s.one_of_b,
                                                                s.r_values + i, R, lower, odd_last);
                  for (long j = 0; j < K; j++) s.x_values[i + j * R] = s.one_of_b[j];
                  for (long j = 0; j < K; j++) s.x_rows[i * K + j] = s.one_of_b[j];
            }
      }
      (void)(new node_of_a_triangle_of_vars_solved<TriView>(s, a_o, b_o));
      return result_of_vars_held_over_the_store<Plain>(s.x_values, s.x_adjoints, R, K);

}

template <typename Plain, typename TB, typename TA>
inline result_of_rows_solved_t<Plain> mdivide_right_tri_low_by_chunks(const TB& b,
                                                                      const TA& A) {

      stan::math::check_square("mdivide_right_tri", "A", A);
      stan::math::check_multiplicable("mdivide_right_tri", "b", b, "A", A);
      //// (cut MT1: with a triangle of vars, stock's tape of Eigen's triangular solve gives A_ii the partial of its
      ////  reciprocal 1 / A_ii; the route's closed form gives -(adjB_i x_i), another expression, so it stops by name until
      ////  a literal route is written. b of vars with A of numbers keeps the route: its terms are stock's)
      //// (cut LT1: a triangle of vars now takes stock's own tape on numbers, above; MT1's stop it replaces, kept)
      if constexpr (!stan::is_constant_all<TA>::value) {
            // stop_when_it_cannot_run_by_chunks_yet("auto-chunking: mdivide_right_tri_low with a triangle of vars: the "
            //                                       "diagonal's partial of stock's reciprocal is not yet written, cannot "
            //                                       "run by chunks yet (cut MT1)",
            //                                       static_cast<long>(A.size()));
            return mdivide_right_tri_of_a_triangle_of_vars<Eigen::Lower, Plain>(b, A);
      } else {
            return mdivide_right_tri_by_chunks<Eigen::Lower, Plain>(b, A);
      }

}

}  // namespace chunked_functions
}  // namespace nico
