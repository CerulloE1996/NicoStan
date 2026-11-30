#pragma once
//// softmax of a column of vars, or of a var_value column, chunk by chunk (the one design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/rev/fun/softmax.hpp and
//// stan/math/prim/fun/softmax.hpp. The forward: theta = (v - v.maxCoeff()).exp(), the result theta / theta.sum(); here
//// three passes over the chunks, the maximum, then each chunk's exp (Eigen's own .exp() of the chunk's array) and its
//// sum, then each chunk divided by the sum. The reverse: alpha.adj += -res_val * res_adj.dot(res_val)
//// + res_val.cwiseProduct(res_adj); here two passes over the chunks, the dot product, then each element's adjoint
//// added into its place (the operand's vari, its var_value adjoint, or the nuisance block's / a store's gradient). The
//// result's values and adjoints and the places sit in the store of the evaluation made once
//// (numbers_of_the_evaluation); the result holds no element of its own, a handle onto the two stores. One node.
//// (The installed tree of 24 Nov had the old route of a fixed width of 32 with whole arena results, removed 25 Nov;
//// nothing of it is used here.)
#include <NicoStan/auto_chunking_in_var/functions/rearrangement_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <algorithm>
#include <limits>

namespace nico {
namespace chunked_functions {

class node_of_softmax_run_by_chunks final : public stan::math::vari {

public:
      double* const* places_;
      const double* result_values_;
      const double* result_adjoints_;
      const long n_;
      const long elements_of_a_chunk_;
      //// (cut RA2, dba69e16's design read GO 03:2x: an operand read from a block (the nuisance block, an engine read
      ////  of it, or a var_value's adjoints) has its place k at block_adds_ + k stride_, so no places are kept; nullptr
      ////  for an operand of vars, whose places_ stay)
      double* const block_adds_;
      const long stride_;

      node_of_softmax_run_by_chunks(double* const* places,
                                    const double* result_values,
                                    const double* result_adjoints,
                                    const long n,
                                    const long elements_of_a_chunk,
                                    double* const block_adds,
                                    const long stride)
          : stan::math::vari(0.0),
            places_(places),
            result_values_(result_values),
            result_adjoints_(result_adjoints),
            n_(n),
            elements_of_a_chunk_(elements_of_a_chunk),
            block_adds_(block_adds),
            stride_(stride) {}

      void chain() final {

            double dot = 0.0;
            for (long s = 0; s < n_; s += elements_of_a_chunk_) {
                  const long len = std::min(n_ - s, elements_of_a_chunk_);
                  dot += array_of_a_chunk(result_adjoints_ + s, len).matrix().dot(
                      array_of_a_chunk(result_values_ + s, len).matrix());
            }
            if (block_adds_ != nullptr) {
                  //// (cut SM1, EF1's form: rows at stride 1 are zeroed where first written by the engine's call, one a
                  ////  chunk, or recorded for this node to assign; a span outside the block, or one already recorded,
                  ////  gives false and is added into, as stock's alpha.adj() +=)
                  auto* const block = stride_ == 1 ? stan::math::internal::nicostan_nuisance_block_of_this_chain() : nullptr;
                  for (long s = 0; s < n_; s += elements_of_a_chunk_) {
                        const long e = std::min(n_, s + elements_of_a_chunk_);
                        if (stride_ == 1
                            && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, block_adds_ + s, e - s)) {
                              for (long k = s; k < e; k++) {
                                    block_adds_[k] = -result_values_[k] * dot + result_values_[k] * result_adjoints_[k];
                              }
                        } else {
                              for (long k = s; k < e; k++) {
                                    block_adds_[k * stride_] += -result_values_[k] * dot + result_values_[k] * result_adjoints_[k];
                              }
                        }
                  }
                  return;
            }
            for (long s = 0; s < n_; s += elements_of_a_chunk_) {
                  const long e = std::min(n_, s + elements_of_a_chunk_);
                  for (long k = s; k < e; k++) {
                        double* const p = places_[k];
                        if (p != nullptr) {
                              *p += -result_values_[k] * dot + result_values_[k] * result_adjoints_[k];
                        }
                  }
            }

      }

};

template <typename T>
bool softmax_runs_by_chunks(const T& alpha) {

      return rearrangement_runs_by_chunks(static_cast<long>(alpha.size()), alpha);

}
template <typename R, typename T>
R softmax_by_chunks(const T& alpha) {

      namespace ac = ::nico::auto_chunking;
      bool read = false;
      //// (cut SM1 2b: the read without its zeroing, rearrangement_run_by_chunks.hpp's own first step)
      const operand_of_a_rearrangement o = operand_of_a_rearrangement_unzeroed_of(alpha, read);
      const long n = static_cast<long>(alpha.size());
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(n, 24);
      double* const values = ac::numbers_of_the_evaluation(n);
      double* const adjoints = ac::numbers_of_the_evaluation(n);
      static_assert(sizeof(double*) == sizeof(double), "a place fits in one number");
      // double** const places = reinterpret_cast<double**>(ac::numbers_of_the_evaluation(n));
      //// (cut RA2: a block read's place k is o.adjoints + k o.stride, place_of_the_adjoint's own sum, so it keeps none)
      double* const block_adds = (o.has_vars && !o.is_a_scalar && o.vars == nullptr) ? o.adjoints : nullptr;
      //// (cut SM1 2b: the read's own zeroing line, word for word, for every read but a block read at stride 1, whose
      ////  rows the node's reverse zeroes where first written or assigns, chunk by chunk)
      if (read && o.adjoints != nullptr && n > 0 && !(block_adds != nullptr && o.stride == 1)) {
            ac::zero_the_nuisance_gradient_first_written(o.adjoints, (n - 1) * o.stride + 1);
      }
      double** const places
          = block_adds == nullptr ? reinterpret_cast<double**>(ac::numbers_of_the_evaluation(n)) : nullptr;
      //// (pass 1: the values into the result's store, the places of their adjoints, and the maximum, v_ref.maxCoeff())
      double maximum = -std::numeric_limits<double>::infinity();
      for (long s = 0; s < n; s += elements_of_a_chunk) {
            const long e = std::min(n, s + elements_of_a_chunk);
            for (long k = s; k < e; k++) {
                  values[k] = o.value(k);
                  adjoints[k] = 0.0;
                  if (places != nullptr) places[k] = o.place_of_the_adjoint(k);
            }
            maximum = std::max(maximum, array_of_a_chunk(values + s, e - s).maxCoeff());
      }
      //// (pass 2: theta = (v - max).exp() on each chunk, and theta.sum())
      double sum = 0.0;
      for (long s = 0; s < n; s += elements_of_a_chunk) {
            const long len = std::min(n - s, elements_of_a_chunk);
            partials_of_a_chunk theta(values + s, len);
            theta = (theta - maximum).exp();
            sum += theta.sum();
      }
      //// (pass 3: theta.array() / theta.sum())
      for (long s = 0; s < n; s += elements_of_a_chunk) {
            const long len = std::min(n - s, elements_of_a_chunk);
            partials_of_a_chunk theta(values + s, len);
            theta = theta / sum;
      }
      (void)(new node_of_softmax_run_by_chunks(places, values, adjoints, n, elements_of_a_chunk, block_adds, o.stride));
      if constexpr (stan::is_var_matrix<std::decay_t<R>>::value) {
            return var_matrix_over_two_stores_of_the_evaluation<typename std::decay_t<R>::value_type>(values, adjoints,
                                                                                                    n, 1);
      } else {
            return result_held_over_the_two_stores<R>(values, adjoints, n, 1);
      }

}

}  // namespace chunked_functions
}  // namespace nico
