#pragma once
//// lkj_corr_lpdf, chunk by chunk (agent 103, 25 Nov; #2's A1 ruling of 21:44 and Enzo's words of 22:0x: inside each
//// chunk Stan's own maths only, no partial written by hand). Stock: stan/math/prim/prob/lkj_corr_lpdf.hpp:53-77:
////   lp = 0; check_positive(eta); check_corr_matrix(y); K == 0 -> 0;
////   lp += do_lkj_constant(eta, K) (when eta is not dropped); eta == 1 and eta a number -> lp;
////   lp += (eta - 1.0) * sum(log(y.ldlt().vectorD())).
//// Here: y's values go into one block of the store chunk by chunk (his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562: the workspace taken once, filled in place); Eigen's own LDLT runs in place on that block (agent 077's
//// ldlt_in_place_of_a_block, functions/inv_wishart_rng.hpp); stock's checks run on the values in place, and stock's own
//// check calls run on the whole operand only when one fails (to throw stock's message). Then ONE nested autodiff under
//// inside_the_engine: eta a var of its own, stock's do_lkj_constant(eta, K) on it, and sum(log(vectorD)) through agent
//// 097's log_determinant_ldlt_held_once (functions/ldlt_and_quad_form_of_a_block_held_once.hpp; its value is
//// sum(log(diagonal of the held LDLT)) = stock's sum(log(vectorD)), its reverse is Stan's rev/fun/log_determinant_ldlt.hpp
//// A.adj += adj A^-1, a chunk of columns of A^-1 at a time), grad(), and eta's adj and y's adjoints copied into the
//// operand store. The one node's reverse adds the adjoint times the partials chunk by chunk.
//// (cut LK1: the held route above is no longer compiled. Now stock's two LDLTs: check_pos_definite's on y's values as
//// doubles, on a copy of the block; then stock's y.ldlt() on the block itself, in stan::math::var's arithmetic when y
//// holds vars (functions/inverse_spd.hpp's steps, none of them made as nodes), its sum(log(vectorD())) one node whose
//// reverse is stock's tape backwards: y(p, q), p >= q, takes the factor's adjoint, the upper part nothing, as stock's
//// LDLT<Lower> reads y's lower triangle alone. The DECISION before, kept: the held route put (y^-1)_ij on both triangles)
////
//// Below that, the few pieces agent 103's six densities share (one copy, here): a K x K matrix's values held once with
//// its LDLT and stock's checks; a block of a chunk's own vars; its adjoints added into the operand store; the value and
//// the nodes of a density whose operands have different lengths (as functions/multi_normal_cholesky_lpdf.hpp:240-258).
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multi_normal_cholesky_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_wishart_rng.hpp>
//// (25 Nov 22:5x, #2's dedupe: the held routes are now in their own files on 089's held_factor_of_a_left_solve:
////  log_determinant_ldlt.hpp, trace_inv_quad_form_ldlt.hpp (with trace_quad_form.hpp and 089's file))
// #include <NicoStan/auto_chunking_in_var/functions/ldlt_and_quad_form_of_a_block_held_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/solve_of_a_column_through_a_factor_held_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/log_determinant_ldlt.hpp>
#include <NicoStan/auto_chunking_in_var/functions/trace_inv_quad_form_ldlt.hpp>
//// (cut LK1: Eigen's LDLT steps in the store and their reverse, VS1a's form on stan::math::var arithmetic)
#include <NicoStan/auto_chunking_in_var/functions/inverse_spd.hpp>
#include <NicoStan/auto_chunking_in_var/functions/lkj_corr_lpdf_declared.hpp>
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/err/constraint_tolerance.hpp>
#include <stan/math/prim/prob/lkj_corr_lpdf.hpp>
#include <algorithm>
#include <cmath>
#include <type_traits>

namespace nico {
namespace chunked_functions {

namespace pieces_of_agent_103 {

//// using new_vars = ::nico::auto_chunking::new_vars_of_a_chunk;

//// (a K x C matrix A of vars or numbers: its nodes into its operand (when it holds vars, partials zeroed) and its values
////  into one block of the store, chunk by chunk of the calculator's chunk length; nothing else is made)
template <typename T>
inline double* values_and_nodes_of_a_matrix(const T& A,
                                            operand_run_by_chunks& A_o,
                                            const long rows_of_a_chunk) {

      constexpr bool has_vars = !stan::is_constant_all<T>::value;
      const long K = static_cast<long>(A.rows());
      const long R = K * static_cast<long>(A.cols());
      double* const values = ::nico::auto_chunking::numbers_of_the_evaluation(R);
      //// (design (B), #2 16:44: a matrix the engine holds in columns or rows, read once as its own operand in block mode
      ////  (a_held_matrix_read_as_its_own_operand, functions/multi_normal_cholesky_lpdf.hpp), never made whole: its
      ////  values from that operand's store into the block, its partials zeroed, chunk by chunk)
      if constexpr (has_vars) {
            if (a_held_matrix_read_as_its_own_operand(A, A_o)) {
                  for (long s = 0; s < R; s += rows_of_a_chunk) {
                        const long n = std::min(R - s, rows_of_a_chunk);
                        for (long e = s; e < s + n; e++) {
                              values[e] = A_o.block_values[e];
                              A_o.partials[e] = 0.0;
                        }
                  }
                  return values;
            }
      }
      //// (cut DIV5: i = e % K and j = e / K stepped with e instead of two integer divisions an element)
      long i_next = 0;
      long j_next = 0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            for (long e = s; e < s + n; e++) {
                  const long i = i_next;
                  const long j = j_next;
                  if (++i_next == K) {
                        i_next = 0;
                        j_next++;
                  }
                  values[e] = stan::math::value_of(A.coeff(i, j));
                  if constexpr (has_vars) {
                        A_o.nodes[e] = A.coeff(i, j).vi_;
                        A_o.partials[e] = 0.0;
                  }
            }
      }
      return values;

}

//// (stock's check_symmetric test on values held in a block, prim/err/check_symmetric.hpp: |A(m, n) - A(n, m)| <=
////  CONSTRAINT_TOLERANCE for every n > m)
inline bool values_are_symmetric(const double* values,
                                 const long K) {

      for (long n = 0; n < K; n++) {
            for (long m = 0; m < n; m++) {
                  if (!(std::fabs(values[m + n * K] - values[n + m * K]) <= stan::math::CONSTRAINT_TOLERANCE)) return false;
            }
      }
      return true;

}

inline bool values_are_finite(const double* values,
                              const long R) {

      for (long e = 0; e < R; e++) {
            if (!std::isfinite(values[e])) return false;
      }
      return true;

}

//// (Eigen's own LDLT in place on the block of values (agent 077, functions/inv_wishart_rng.hpp:46-66; the values are
////  overwritten by the factor), and stock's check_ldlt_factor test and message, prim/err/check_ldlt_factor.hpp:27-33:
////  info() == Success, isPositive(), vectorD > 0, else "is not positive definite.  last conditional variance is")
////  (the factor is 089's held_factor_of_a_left_solve, kind ldlt; the callers' work blocks are their own, from the
////   store of the evaluation)
inline held_factor_of_a_left_solve held_ldlt_of_the_values(const char* function,
                                                           const char* name,
                                                           double* values,
                                                           const long K,
                                                           const long rows_of_a_chunk) {

      held_factor_of_a_left_solve h;
      h.kind = static_cast<int>(factor_of_a_left_solve::ldlt);
      h.factor = values;
      h.K = K;
      h.rows_of_a_chunk = std::max(1L, rows_of_a_chunk);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> factor(values, K, K);
      bool factor_is_positive = false;
      const bool succeeded = ldlt_in_place_of_a_block(factor, h.transpositions, factor_is_positive);
      if (!(succeeded && factor_is_positive && (factor.diagonal().array() > 0).all())) {
            const double too_small = K > 0 ? factor(K - 1, K - 1) : 0.0;
            stan::math::throw_domain_error(function, name, too_small,
                                           "is not positive definite.  last conditional variance is ", ".");
      }
      return h;

}

//// (a r x c block of a matrix, rows [i0, i0 + r), columns [j0, j0 + c): new vars of the chunk's nested tape when S is a
////  var (the engine's new_vars_of_a_chunk), else its numbers in the room given (one block of the store, reused))
template <typename S, typename T>
inline Eigen::Map<Eigen::Matrix<S, -1, -1>> own_block_of_the_chunk(const T& x,
                                                                   const long i0,
                                                                   const long j0,
                                                                   const long r,
                                                                   const long c,
                                                                   double* room) {

      if constexpr (std::is_same<S, stan::math::var>::value) {
            //// (void)room;
            //// new_vars v(r * c);
            //// (the block's new vars made in the room the caller took once before its loop, r c numbers, each the size of
            ////  one number, as categorical_logit_lpmf.hpp:134-135; no room is a fault of the caller, stopped by name)
            if (room == nullptr) {
                  throw std::domain_error("auto-chunking: own_block_of_the_chunk of vars was given no room of the store");
            }
            stan::math::var* const v = reinterpret_cast<stan::math::var*>(room);
            for (long j = 0; j < c; j++) {
                  for (long i = 0; i < r; i++) {
                        //// new (&v.coeffRef(i + j * r)) stan::math::var(stan::math::value_of(x.coeff(i0 + i, j0 + j)));
                        new (v + i + j * r) stan::math::var(stan::math::value_of(x.coeff(i0 + i, j0 + j)));
                  }
            }
            //// return Eigen::Map<Eigen::Matrix<S, -1, -1>>(v.data(), r, c);
            return Eigen::Map<Eigen::Matrix<S, -1, -1>>(v, r, c);
      } else {
            for (long j = 0; j < c; j++) {
                  for (long i = 0; i < r; i++) room[i + j * r] = stan::math::value_of(x.coeff(i0 + i, j0 + j));
            }
            return Eigen::Map<Eigen::Matrix<S, -1, -1>>(room, r, c);
      }

}
//// (the same block of a gated matrix x whose operand x_o may read it in block mode (design (B): a matrix held in columns
////  or rows, values_and_nodes_of_a_matrix above): read from the store that operand reads, element (i, j) at i + j rows,
////  never x's own coefficients, which would make a held matrix whole; any other x as above)
template <typename S, typename T>
inline Eigen::Map<Eigen::Matrix<S, -1, -1>> own_block_of_the_chunk(const T& x,
                                                                   const operand_run_by_chunks& x_o,
                                                                   const long i0,
                                                                   const long j0,
                                                                   const long r,
                                                                   const long c,
                                                                   double* room) {

      if (x_o.reads_the_block) {
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> held(x_o.block_values, x.rows(), x.cols());
            return own_block_of_the_chunk<S>(held, i0, j0, r, c, room);
      }
      return own_block_of_the_chunk<S>(x, i0, j0, r, c, room);

}

//// (the adjoints of a block of the chunk's own vars added into the operand store, element (i, j) of the whole matrix at
////  i + j rows_of_the_matrix)
template <typename M>
inline void add_the_adjoints_of_the_block(const M& block,
                                          operand_run_by_chunks& o,
                                          const long rows_of_the_matrix,
                                          const long i0,
                                          const long j0) {

      if constexpr (std::is_same<typename M::Scalar, stan::math::var>::value) {
            for (long j = 0; j < static_cast<long>(block.cols()); j++) {
                  for (long i = 0; i < static_cast<long>(block.rows()); i++) {
                        o.partials[(i0 + i) + (j0 + j) * rows_of_the_matrix] += block.coeff(i, j).adj();
                  }
            }
      }

}

//// (the value and the nodes of a density whose operands have different lengths: one node a length, summed, as
////  functions/multi_normal_cholesky_lpdf.hpp:240-258 sums its nodes; an operand without vars gives no node)
inline stan::math::var value_and_nodes_of_the_density(const double lp,
                                                      const operand_run_by_chunks* o,
                                                      const long* rows,
                                                      const int count) {

      stan::math::var result(lp);
      bool first = true;
      for (int k = 0; k < count; k++) {
            if (!o[k].has_vars) continue;
            const long r = std::max(1L, rows[k]);
            stan::math::var node(new node_of_a_function_run_by_chunks<1>(first ? lp : 0.0, &o[k], r,
                                                                         ::nico::auto_chunking::chunk_size_of(r)));
            result = first ? node : result + node;
            first = false;
      }
      return result;

}

}  // namespace pieces_of_agent_103

//// (cut LK1: stock's sum(log(y.ldlt().vectorD())) on a matrix of vars (prim/prob/lkj_corr_lpdf.hpp :74), one node: its
////  value the sum of log(D_k) in k order (rev sum's sum of the values, a sequential redux), its chain() stock's tape
////  backwards: rev sum gives each log(D_k) the adjoint a, rev log gives D_k a / D_k (k from K - 1 down), then Eigen's
////  LDLT steps on stan::math::var backwards (reverse_of_the_ldlt_steps_in_the_store, functions/inverse_spd.hpp), then
////  y(p, q), p >= q, takes the factor's adjoint at (p, q), as LDLT<Lower> reads y's lower part alone)
class sum_of_the_log_of_the_ldlt_diagonal_of_vars final : public stan::math::vari {

 public:
      sum_of_the_log_of_the_ldlt_diagonal_of_vars(const double value,
                                                   double* factor,
                                                   const double* before_the_division,
                                                   double* factor_adjoints,
                                                   double* temp,
                                                   double* temp_adjoints,
                                                   const int* transpositions,
                                                   const long K,
                                                   double* y_partials)
          : stan::math::vari(value),
            factor_(factor),
            before_the_division_(before_the_division),
            factor_adjoints_(factor_adjoints),
            temp_(temp),
            temp_adjoints_(temp_adjoints),
            transpositions_(transpositions),
            K_(K),
            y_partials_(y_partials) {}

      void chain() final {

            const double a = this->adj_;
            const long R = K_ * K_;
            for (long e = 0; e < R; e++) factor_adjoints_[e] = 0.0;
            for (long k = K_ - 1; k >= 0; k--) factor_adjoints_[k + k * K_] += a / factor_[k + k * K_];
            reverse_of_the_ldlt_steps_in_the_store(factor_, before_the_division_, factor_adjoints_, temp_, temp_adjoints_,
                                                   transpositions_, K_);
            for (long q = 0; q < K_; q++) {
                  for (long p = q; p < K_; p++) y_partials_[p + q * K_] += factor_adjoints_[p + q * K_];
            }

      }

 private:
      double* factor_;
      const double* before_the_division_;
      double* factor_adjoints_;
      double* temp_;
      double* temp_adjoints_;
      const int* transpositions_;
      long K_;
      double* y_partials_;

};

template <bool propto, typename T_y, typename T_shape>
stan::return_type_t<T_y, T_shape> lkj_corr_lpdf_by_chunks(const T_y& y,
                                                          const T_shape& eta) {

      namespace p103 = pieces_of_agent_103;
      using stan::math::include_summand;
      static constexpr const char* function = "lkj_corr_lpdf";
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool eta_has_vars = !stan::is_constant_all<T_shape>::value;
      using eta_t = std::conditional_t<eta_has_vars, stan::math::var, double>;
      //// (stock's order: check_positive(eta), then check_corr_matrix(y): square, size, diagonal near 1, positive definite)
      stan::math::check_positive(function, "Shape parameter", eta);
      stan::math::check_square(function, "Correlation matrix", y);
      const long K = static_cast<long>(y.rows());
      if (K == 0) return 0.0;
      const long R = K * K;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>());
      const long columns_of_a_chunk = std::max(1L, rows_of_a_chunk / K);
      operand_run_by_chunks o[2] = {y_has_vars ? one_operand_of_the_vars(R) : operand_run_by_chunks{},
                                    operand_of(eta, 1)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& eta_o = o[1];
      double* const values = p103::values_and_nodes_of_a_matrix(y, y_o, rows_of_a_chunk);
      bool diagonal_is_near_one = true;
      for (long k = 0; k < K; k++) {
            if (!(std::fabs(values[k + k * K] - 1.0) <= stan::math::CONSTRAINT_TOLERANCE)) diagonal_is_near_one = false;
      }
      if (!diagonal_is_near_one || !p103::values_are_symmetric(values, K) || !p103::values_are_finite(values, R)) {
            //// (stock's own check, in stock's order, throws stock's message; on y's values in the block (the same numbers,
            ////  before the LDLT overwrites them), so a held y is never made whole, design (B))
            stan::math::check_corr_matrix(function, "Correlation matrix",
                                          Eigen::Map<const Eigen::Matrix<double, -1, -1>>(values, K, K));
      }
      //// (cut LK1: in place of one held LDLT and the closed form A.adj += adj A^-1, kept below, stock's two LDLTs. First
      ////  check_pos_definite's (prim/err/check_pos_definite.hpp :41-49): the K == 1 test, then Eigen's LDLT on y's values
      ////  as doubles, on a copy of the block, and its message. Then stock's y_ref.ldlt() (prim/prob/lkj_corr_lpdf.hpp
      ////  :74) on the block itself: in stan::math::var's arithmetic when y holds vars, its A21 before each division kept
      ////  for the reverse, else on doubles; sum(log(vectorD())) the sum of log(D_k) in k order)
      // const held_factor_of_a_left_solve h
      //     = p103::held_ldlt_of_the_values(function, "Correlation matrix", values, K, rows_of_a_chunk);
      // const long columns_of_the_inverse = std::min(K, columns_of_a_chunk);
      // double* const work = ::nico::auto_chunking::numbers_of_the_evaluation(K * columns_of_the_inverse);
      (void)columns_of_a_chunk;
      double* const values_of_the_test = ::nico::auto_chunking::numbers_of_the_evaluation(R);
      for (long e = 0; e < R; e++) values_of_the_test[e] = values[e];
      double* const temp = ::nico::auto_chunking::numbers_of_the_evaluation(K);
      double* const temp_adjoints = ::nico::auto_chunking::numbers_of_the_evaluation(K);
      void* place_of_the_view = nullptr;
      int* const transpositions = ::nico::auto_chunking::integers_in_storage_made_once(static_cast<std::size_t>(K), place_of_the_view);
      if (K == 1 && !(values_of_the_test[0] > stan::math::CONSTRAINT_TOLERANCE)) {
            stan::math::throw_domain_error(function, "Correlation matrix", "is not positive definite.", "");
      }
      Eigen::internal::SignMatrix sign_of_the_test = Eigen::internal::ZeroSign;
      const bool ret_of_the_test = ldlt_steps_in_the_store(values_of_the_test, nullptr, temp, transpositions, K, sign_of_the_test);
      bool a_d_of_the_test_is_not_positive = false;
      for (long k = 0; k < K; k++) {
            a_d_of_the_test_is_not_positive = a_d_of_the_test_is_not_positive || values_of_the_test[k + k * K] <= 0.0;
      }
      if (!ret_of_the_test
          || !(sign_of_the_test == Eigen::internal::PositiveSemiDef || sign_of_the_test == Eigen::internal::ZeroSign)
          || a_d_of_the_test_is_not_positive) {
            stan::math::throw_domain_error(function, "Correlation matrix", "is not positive definite.", "");
      }
      //// (stock reaches its y_ref.ldlt() only past its two returns, eta == 1 of a number and no summand of y or eta)
      const bool stock_takes_the_sum = include_summand<propto, T_y, T_shape>::value
                                       && !(stan::math::value_of(eta) == 1.0
                                            && stan::is_constant_all<stan::scalar_type_t<T_shape>>::value);
      double* const before_the_division
          = (y_has_vars && stock_takes_the_sum) ? ::nico::auto_chunking::numbers_of_the_evaluation(R) : nullptr;
      double* const factor_adjoints
          = (y_has_vars && stock_takes_the_sum) ? ::nico::auto_chunking::numbers_of_the_evaluation(R) : nullptr;
      double sum_of_the_log_of_d = 0.0;
      if (stock_takes_the_sum) {
            Eigen::internal::SignMatrix sign_of_the_sum = Eigen::internal::ZeroSign;
            if constexpr (y_has_vars) {
                  (void)ldlt_steps_in_the_store_as_stock_on_vars(values, before_the_division, temp, transpositions, K, sign_of_the_sum);
            } else {
                  (void)ldlt_steps_in_the_store(values, nullptr, temp, transpositions, K, sign_of_the_sum);
            }
            sum_of_the_log_of_d = std::log(values[0]);
            for (long k = 1; k < K; k++) sum_of_the_log_of_d += std::log(values[k + k * K]);
      }
      const double eta_val = stan::math::value_of(eta);
      double lp = 0.0;
      {
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            eta_t eta_v = eta_val;
            stan::math::var lp_v = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                  stan::math::var lp_once = 0.0;
                  if constexpr (include_summand<propto, T_shape>::value) {
                        lp_once += stan::math::do_lkj_constant(eta_v, static_cast<unsigned int>(K));
                  }
                  if (eta_val == 1.0 && stan::is_constant_all<stan::scalar_type_t<T_shape>>::value) return lp_once;
                  if constexpr (!include_summand<propto, T_y, T_shape>::value) {
                        return lp_once;
                  } else {
                        //// (cut LK1: stock's sum(log(y_ref.ldlt().vectorD())), the node above when y holds vars, else the
                        ////  number; before, log_determinant_ldlt_of_the_held_factor(h, y_o.partials, work,
                        ////  columns_of_the_inverse), kept)
                        if constexpr (y_has_vars) {
                              stan::math::var sum_values(new sum_of_the_log_of_the_ldlt_diagonal_of_vars(sum_of_the_log_of_d, values, before_the_division,
                                                                                                          factor_adjoints, temp, temp_adjoints,
                                                                                                          transpositions, K, y_o.partials));
                              lp_once += (eta_v - 1.0) * sum_values;
                        } else {
                              const double sum_values = sum_of_the_log_of_d;
                              lp_once += (eta_v - 1.0) * sum_values;
                        }
                        return lp_once;
                  }
            });
            lp = lp_v.val();
            lp_v.grad();
            if constexpr (eta_has_vars) eta_o.take_the_partial(0, eta_v.adj());
      }
      const long rows[2] = {R, 1};
      return p103::value_and_nodes_of_the_density(lp, o, rows, 2);

}

}  // namespace chunked_functions
}  // namespace nico
