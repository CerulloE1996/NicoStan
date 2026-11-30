#pragma once
//// The small operands of a GLM run chunk by chunk (his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): the
//// weights (and the intercepts of categorical_logit_glm_lpmf) are vars of no more than min(50, chunk_size) elements,
//// each with the sum of its rows' partials, made in the forward chunk by chunk, as a scalar's. The one node of the
//// shared helper holds 8 operands; when there are more, nodes of the same class with value 0 hold the rest, each
//// one an operand of the node made after it with the partial 1, so the adjoint of the result reaches each of them
//// in the reverse pass. Only the shared helper's node; nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (one var and the sum of its rows' partials: an operand of one var, as a scalar's)
inline operand_run_by_chunks a_var_with_the_sum_of_its_partials(stan::math::vari* const node,
                                                                 const double sum_of_its_partials) {

      operand_run_by_chunks o;
      o.has_vars = true;
      o.node = node;
      o.number = node->val_;
      o.partial_of_the_scalar = sum_of_its_partials;
      return o;

}
//// (the result: the shared helper's node with the operands of the rows (n_first, at most 7) and the small operands
////  small(0 .. n_small - 1); the small operands that do not fit go to nodes made before it, 7 and a link each, the
////  last up to 8, value 0 and no rows)
template <typename Small>
stan::math::var the_node_with_its_small_operands(const double value,
                                                 const operand_run_by_chunks* first,
                                                 const long n_first,
                                                 const long n_small,
                                                 Small&& small,
                                                 const long rows,
                                                 const long rows_of_a_chunk) {

      const long free_in_the_node = 8 - n_first;
      const long in_the_node = (n_small <= free_in_the_node) ? n_small : free_in_the_node - 1;
      stan::math::vari* link = nullptr;
      if (n_small > in_the_node) {
            const long rest = n_small - in_the_node;
            const long n_linked = (rest <= 8) ? 1 : 1 + (rest - 8 + 6) / 7;
            for (long j = n_linked - 1; j >= 0; j--) {
                  const long start = in_the_node + 7 * j;
                  const long count = (j == n_linked - 1) ? rest - 7 * j : 7;
                  operand_run_by_chunks o[8];
                  for (long k = 0; k < count; k++) o[k] = small(start + k);
                  if (link != nullptr) o[count] = a_var_with_the_sum_of_its_partials(link, 1.0);
                  link = new node_of_a_function_run_by_chunks<8>(0.0, o, 0, 1);
            }
      }
      operand_run_by_chunks o[8];
      for (long k = 0; k < n_first; k++) o[k] = first[k];
      for (long k = 0; k < in_the_node; k++) o[n_first + k] = small(k);
      if (link != nullptr) o[n_first + in_the_node] = a_var_with_the_sum_of_its_partials(link, 1.0);
      return stan::math::var(new node_of_a_function_run_by_chunks<8>(value, o, rows, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
