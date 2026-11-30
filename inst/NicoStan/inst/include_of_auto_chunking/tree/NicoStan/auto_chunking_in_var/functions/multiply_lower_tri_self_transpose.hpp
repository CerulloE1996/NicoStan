#pragma once
//// multiply_lower_tri_self_transpose(L) of a plain K x J matrix of vars, chunk by chunk over the K K elements of the
//// result (agent 102, 25 Nov; his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562). Stan's own body,
//// stan/math/rev/fun/multiply_lower_tri_self_transpose.hpp: arena_L_val = tril(L.val()), res = tril(L) tril(L)^T, and
//// its reverse arena_L.adj() += ((res.adj()^T + res.adj()) tril(L)) on the lower part. tril(L) sits once in a K x K
//// block of the store (L's element (a, k) for k <= a and k < J, else 0; the columns k >= K of a wide L never enter
//// tril(L) L^T); the product and its reverse are the two functions functions/cov_matrix_constrain.hpp already has,
//// lower_triangle_times_its_transpose_by_chunks and reverse_of_a_lower_triangle_times_its_transpose_by_chunks (stock's
//// element formulas, chunk by chunk over the K K elements), called here, never a second copy. The result holds no
//// element of its own: hold_a_matrix_over_two_stores_of_the_evaluation (functions/stochastic_column_constrain.hpp)
//// gives it handles onto its values and adjoints in the store; the one node adds L's adjoints, chunk by chunk.
//// A var_value L and a matrix of numbers are left to the named stop.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stochastic_column_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/cov_matrix_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multiply_lower_tri_self_transpose_declared.hpp>
#include <algorithm>
#include <type_traits>

namespace nico {
namespace chunked_functions {

class node_of_multiply_lower_tri_self_transpose_run_by_chunks final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks l_;
      const double* L_lower_;
      double* L_adjoints_;
      const double* x_adjoints_;
      const long K_;
      const long J_;
      const long elements_of_a_chunk_;

      node_of_multiply_lower_tri_self_transpose_run_by_chunks(const matrix_operand_run_by_chunks& l,
                                                              const double* L_lower,
                                                              double* L_adjoints,
                                                              const double* x_adjoints,
                                                              const long K,
                                                              const long J,
                                                              const long elements_of_a_chunk)
          : stan::math::vari(0.0),
            l_(l),
            L_lower_(L_lower),
            L_adjoints_(L_adjoints),
            x_adjoints_(x_adjoints),
            K_(K),
            J_(J),
            elements_of_a_chunk_(elements_of_a_chunk) {}

      void chain() final {

            //// (stock: arena_L.adj() += ((res.adj().transpose() + res.adj()) * tril(arena_L_val)).triangularView<Lower>())
            reverse_of_a_lower_triangle_times_its_transpose_by_chunks(L_lower_, x_adjoints_, L_adjoints_, K_,
                                                                      elements_of_a_chunk_);
            const long elements_of_L = K_ * J_;
            //// (cut DIV5: a = q % K_ and k = q / K_ stepped with q instead of two integer divisions an element)
            long a_next = 0;
            long k_next = 0;
            for (long s = 0; s < elements_of_L; s += elements_of_a_chunk_) {
                  const long e = std::min(elements_of_L, s + elements_of_a_chunk_);
                  for (long q = s; q < e; q++) {
                        const long a = a_next;
                        const long k = k_next;
                        if (++a_next == K_) {
                              a_next = 0;
                              k_next++;
                        }
                        if (a >= k) l_.add_to_the_adjoint(q, L_adjoints_[k * K_ + a]);
                  }
            }

      }

};

template <typename T>
inline bool multiply_lower_tri_self_transpose_runs_by_chunks(const T& L) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (std::is_same<std::decay_t<T>, ac::var_matrix>::value) {
            const long K = static_cast<long>(L.rows());
            const long elements = std::max(K * K, static_cast<long>(L.size()));
            return L.size() > 0 && runs_by_chunks(elements) && free_values_are_read_by_chunks(L);
      } else {
            return false;
      }

}

template <typename Result, typename T>
inline Result multiply_lower_tri_self_transpose_by_chunks(const T& L) {

      namespace ac = ::nico::auto_chunking;
      const long K = static_cast<long>(L.rows());
      const long J = static_cast<long>(L.cols());
      const long elements_of_x = K * K;
      const long elements_of_L = K * J;
      //// (the bytes of one element: L's node, 24, and the result's value and adjoint, 16, as diag_matrix.hpp)
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements_of_x, bytes_of_a_row_of<T>() + 16);
      matrix_operand_run_by_chunks l_o = matrix_operand_of(L);
      double* const L_lower = ac::numbers_of_the_evaluation(elements_of_x);
      double* const L_adjoints = ac::numbers_of_the_evaluation(elements_of_x);
      double* const x_values = ac::numbers_of_the_evaluation(elements_of_x);
      double* const x_adjoints = ac::numbers_of_the_evaluation(elements_of_x);
      for (long s = 0; s < elements_of_L; s += elements_of_a_chunk) {
            fill_the_elements_of(l_o, L, s, std::min(elements_of_L, s + elements_of_a_chunk) - s);
      }
      //// (Stan's arena_L_val = L.val().triangularView<Lower>(), K x K: (a, k) for k <= a and k < J, else 0)
      //// (cut DIV5: a = q % K and k = q / K stepped with q instead of two integer divisions an element)
      long a_next = 0;
      long k_next = 0;
      for (long s = 0; s < elements_of_x; s += elements_of_a_chunk) {
            const long e = std::min(elements_of_x, s + elements_of_a_chunk);
            for (long q = s; q < e; q++) {
                  const long a = a_next;
                  const long k = k_next;
                  if (++a_next == K) {
                        a_next = 0;
                        k_next++;
                  }
                  L_lower[q] = (k <= a && k < J) ? l_o.value(k * K + a) : 0.0;
            }
      }
      //// (Stan's res = tril(L) tril(L)^T, chunk by chunk over the K K elements; every adjoint of res 0)
      lower_triangle_times_its_transpose_by_chunks(L_lower, x_values, x_adjoints, K, elements_of_a_chunk);
      (void)(new node_of_multiply_lower_tri_self_transpose_run_by_chunks(l_o, L_lower, L_adjoints, x_adjoints, K, J,
                                                                         elements_of_a_chunk));
      Result x;
      hold_a_matrix_over_two_stores_of_the_evaluation(x, x_values, x_adjoints, K, K);
      return x;

}

}  // namespace chunked_functions
}  // namespace nico
