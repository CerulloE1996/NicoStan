#pragma once
//// log_mix(theta, lambda) of two vectors (or a vector and a scalar), chunk by chunk (the one design, his BayesMVP
//// pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/fun/log_mix.hpp lines 75-110:
//// logp = log_sum_exp(log(theta) + lambda) (stan/math/prim/fun/log_sum_exp.hpp: the max first; a max that is not
//// finite is the value; else max + log(sum of exp(term_i - max))); theta_deriv_i = exp(lambda_i - logp); lambda's
//// partial theta_deriv_i theta_i, theta's partial theta_deriv_i (a scalar's: their sum, as broadcast_array sums them).
//// Pass 1, chunk by chunk: the max of log(theta_i) + lambda_i. Pass 2: the sum of exp(term_i - max). Pass 3: each row's
//// partials into the store of the evaluation made once (the helper's operand_of). One node, its two operands held as
//// members, adds the adjoint times the partials chunk by chunk in the reverse, as the helper's
//// node_of_a_function_run_by_chunks does. Stan's own checks (check_consistent_sizes, check_bounded, check_finite) run
//// first, as stock runs them. Nothing about a model.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gather_of_a_container_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_0.hpp>
#include <stan/math/prim/err.hpp>
#include <algorithm>
#include <cmath>
#include <limits>

namespace nico {
namespace chunked_functions {

class node_of_log_mix_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks& theta_;
      operand_run_by_chunks& lambda_;
      const long rows_;
      const long rows_of_a_chunk_;
      //// (cut LM2: the partials worked out here, chunk by chunk, from the operands and the value, kind 3)
      const bool partials_worked_out_here_;
      //// (cut KL1lm b: the forward's terms, numbers_of_the_evaluation(R) of this evaluation, held through the reverse;
      ////  the chain's chunk of lambda_i - logp goes into its piece, then Eigen's packet exp in place, as stock's prim)
      double* const terms_;

      node_of_log_mix_run_by_chunks(const double value,
                                    const operand_run_by_chunks& theta,
                                    const operand_run_by_chunks& lambda,
                                    const long rows,
                                    const long rows_of_a_chunk,
                                    const bool partials_worked_out_here,
                                    double* const terms)
          : stan::math::vari(value),
            theta_(a_record_in_the_store_of_the_evaluation(theta)),
            lambda_(a_record_in_the_store_of_the_evaluation(lambda)),
            rows_(rows),
            rows_of_a_chunk_(rows_of_a_chunk),
            partials_worked_out_here_(partials_worked_out_here),
            terms_(terms) {}

      void add_the_partials_of(const operand_run_by_chunks& o,
                               const double a_of_the_node) const {

            if (!o.has_vars) return;
            if (!o.is_a_column) {
                  o.node->adj_ += a_of_the_node * o.partial_of_the_scalar;
                  return;
            }
            const double a = a_of_the_node * o.factor_of_the_partials;
            //// (cut LM3, UN2's: a plain column of nodes, add_to_the_adjoint's own last case, its place chosen once)
            stan::math::vari* const* nodes = nullptr;
            if (o.of_operand == nullptr && o.replayed_operation < 0 && !o.reads_the_block && o.vars == nullptr
                && o.plain_adds == nullptr && o.nodes != nullptr) {
                  nodes = o.nodes;
            }
            for (long s = 0; s < rows_; s += rows_of_a_chunk_) {
                  const long e = std::min(rows_, s + rows_of_a_chunk_);
                  if (nodes != nullptr) {
                        for (long i = s; i < e; i++) nodes[i]->adj_ += a * o.partials[i];
                  } else {
                        for (long i = s; i < e; i++) o.add_to_the_adjoint(i, a * o.partials[i]);
                  }
            }

      }

      void chain() final {

            if (partials_worked_out_here_) {
                  //// (stock's pass 3, prim/fun/log_mix.hpp: theta_deriv_i = exp(lambda_i - logp); theta's partial
                  ////  theta_deriv_i, lambda's theta_deriv_i theta_i; both operands are columns here)
                  const double logp = this->val_;
                  //// (cut LMF: a column whose partials the forward already put into the block's gradient at its factor
                  ////  (multiple_of_the_partials_in_the_gradient, 0 everywhere else) takes only the rest here, factor
                  ////  (adj - 1); when every column of vars has nothing more to take (a term of target, adj 1) the node
                  ////  returns at once. Before LMF, kept:)
                  // const double a_of_theta = this->adj_ * theta_.factor_of_the_partials;
                  // const double a_of_lambda = this->adj_ * lambda_.factor_of_the_partials;
                  const double a_of_theta
                      = this->adj_ * theta_.factor_of_the_partials - theta_.multiple_of_the_partials_in_the_gradient;
                  const double a_of_lambda
                      = this->adj_ * lambda_.factor_of_the_partials - lambda_.multiple_of_the_partials_in_the_gradient;
                  if ((theta_.multiple_of_the_partials_in_the_gradient != 0.0
                       || lambda_.multiple_of_the_partials_in_the_gradient != 0.0)
                      && (!theta_.has_vars || a_of_theta == 0.0) && (!lambda_.has_vars || a_of_lambda == 0.0)) {
                        return;
                  }
                  //// (cut LM2, UN2's: a plain column of nodes, value()'s and add_to_the_adjoint()'s own last case (operands
                  ////  :155-205), read and added through its node pointers, chosen once before the chunks)
                  const auto nodes_of = [](const operand_run_by_chunks& o) -> stan::math::vari* const* {
                        if (!o.is_a_column || !o.has_vars || o.of_operand != nullptr || o.replayed_operation >= 0) return nullptr;
                        if (o.reads_the_block || o.vars != nullptr || o.plain_values != nullptr || o.plain_adds != nullptr) return nullptr;
                        return o.nodes;
                  };
                  stan::math::vari* const* const theta_nodes = nodes_of(theta_);
                  stan::math::vari* const* const lambda_nodes = nodes_of(lambda_);
                  for (long s = 0; s < rows_; s += rows_of_a_chunk_) {
                        const long e = std::min(rows_, s + rows_of_a_chunk_);
                        //// (cut KL1lm b: the chunk's theta_deriv by Eigen's packet exp in its piece of terms_)
                        for (long i = s; i < e; i++) {
                              const double lambda_value = lambda_nodes != nullptr ? lambda_nodes[i]->val_ : lambda_.value(i);
                              terms_[i] = lambda_value - logp;
                        }
                        Eigen::Map<Eigen::Array<double, -1, 1>> theta_deriv_of_the_chunk(terms_ + s, e - s);
                        theta_deriv_of_the_chunk = theta_deriv_of_the_chunk.exp();
                        for (long i = s; i < e; i++) {
                              // const double lambda_value = lambda_nodes != nullptr ? lambda_nodes[i]->val_ : lambda_.value(i);
                              // const double theta_deriv = std::exp(lambda_value - logp);
                              const double theta_deriv = terms_[i];
                              if (theta_nodes != nullptr) {
                                    theta_nodes[i]->adj_ += a_of_theta * theta_deriv;
                              } else if (theta_.has_vars) {
                                    theta_.add_to_the_adjoint(i, a_of_theta * theta_deriv);
                              }
                              if (lambda_.has_vars) {
                                    const double theta_value = theta_nodes != nullptr ? theta_nodes[i]->val_ : theta_.value(i);
                                    if (lambda_nodes != nullptr) {
                                          lambda_nodes[i]->adj_ += a_of_lambda * (theta_deriv * theta_value);
                                    } else {
                                          lambda_.add_to_the_adjoint(i, a_of_lambda * (theta_deriv * theta_value));
                                    }
                              }
                        }
                  }
                  return;
            }
            add_the_partials_of(theta_, this->adj_);
            add_the_partials_of(lambda_, this->adj_);

      }

};

template <typename T_theta, typename T_lam>
inline bool log_mix_runs_by_chunks(const T_theta& theta,
                                   const T_lam& lambda) {

      if constexpr (log_mix_has_a_chunked_route<T_theta, T_lam>::value) {
            const long R = static_cast<long>(stan::math::max_size(theta, lambda));
            return R > 0 && runs_by_chunks_at_or_above_min_of_50_and_chunk_size(R) && rows_are_read_by_chunks(theta)
                   && rows_are_read_by_chunks(lambda);
      } else {
            return false;
      }

}

template <typename T_theta, typename T_lam>
inline stan::math::var log_mix_by_chunks(const T_theta& theta,
                                         const T_lam& lambda) {

      static constexpr const char* function = "log_mix";
      stan::math::check_consistent_sizes(function, "theta", theta, "lambda", lambda);
      //// (kept as comments, 25 Nov: Stan's whole-container checks read a read of the nuisance block whole, which the
      ////  engine stops (B03/G04, seen on log_mix_vector_read); the same checks run below on each element, chunk by
      ////  chunk, with Stan's own scalar check functions and names)
      // stan::math::check_bounded(function, "theta", theta, 0, 1);
      // stan::math::check_finite(function, "lambda", lambda);
      const long R = static_cast<long>(stan::math::max_size(theta, lambda));
      //// (cut MW2: a row's bytes are its two operands', the calculator's chunk length from them)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_theta>() + bytes_of_a_row_of<T_lam>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (cut LM2: with no scalar operand of vars, the reverse works the partials out from the operands, kind 3, so
      ////  no store of partials is made and pass 3 below is not run; a scalar operand of vars keeps kind 0)
      constexpr bool partials_worked_out_in_the_reverse
          = !(stan::is_stan_scalar<std::decay_t<T_theta>>::value && !stan::is_constant_all<T_theta>::value)
            && !(stan::is_stan_scalar<std::decay_t<T_lam>>::value && !stan::is_constant_all<T_lam>::value);
      constexpr int kind_of_the_partials = partials_worked_out_in_the_reverse ? 3 : 0;
      operand_run_by_chunks theta_o = operand_of(theta, R, kind_of_the_partials);
      operand_run_by_chunks lambda_o = operand_of(lambda, R, kind_of_the_partials);
      //// (cut LM1, dba69e16's read PASS 23:3x: each term kept in the store of the evaluation, as stock's log_sum_exp
      ////  takes to_ref of log(theta) + lambda once; pass 2 reads it, so one log an element, as stock)
      double* const terms = ::nico::auto_chunking::numbers_of_the_evaluation(R);
      //// (pass 1: the max of log(theta_i) + lambda_i, the terms of Stan's log_sum_exp)
      double max = -std::numeric_limits<double>::infinity();
      //// (cut LM5: a failed element of theta or of lambda, as stock's check_bounded / check_finite read it)
      bool theta_failed_the_check = false;
      bool lambda_failed_the_check = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            fill_the_rows_of(theta_o, theta, s, e - s);
            fill_the_rows_of(lambda_o, lambda, s, e - s);
            //// (cut LM4: each operand's chunk read once through values_of_the_chunk, its case chosen once a chunk, the
            ////  same values value(i) reads; a scalar is its one number)
            const auto theta_of_the_chunk = values_of_the_chunk(theta_o, theta, s, e - s);
            const auto lambda_of_the_chunk = values_of_the_chunk(lambda_o, lambda, s, e - s);
            const auto at = [](const auto& chunk, const long k) -> double {
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(chunk)>>::value) {
                        (void)k;
                        return chunk;
                  } else {
                        return chunk[k];
                  }
            };
            for (long i = s; i < e; i++) {
                  const double theta_i = at(theta_of_the_chunk, i - s);
                  const double lambda_i = at(lambda_of_the_chunk, i - s);
                  //// (cut LM5: Stan's checks of log_mix.hpp lines 89-90 read element by element into two flags, their
                  ////  own tests; the per-element calls they replace, kept as comments)
                  // stan::math::check_bounded(function, "theta", theta_i, 0, 1);
                  // stan::math::check_finite(function, "lambda", lambda_i);
                  if (!(0 <= theta_i && theta_i <= 1)) theta_failed_the_check = true;
                  if (!std::isfinite(lambda_i)) lambda_failed_the_check = true;
                  const double term = std::log(theta_i) + lambda_i;
                  terms[i] = term;
                  if (term > max || std::isnan(term)) max = term;
            }
      }
      //// (cut LM5: stock's own checks on the whole operands, in stock's order, so its message names the index)
      if (theta_failed_the_check) stan::math::check_bounded(function, "theta", theta, 0, 1);
      if (lambda_failed_the_check) stan::math::check_finite(function, "lambda", lambda);
      //// (pass 2: Stan's log_sum_exp value)
      double logp = max;
      if (std::isfinite(max)) {
            double sum = 0.0;
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long e = std::min(R, s + rows_of_a_chunk);
                  // for (long i = s; i < e; i++) sum += std::exp(std::log(theta_o.value(i)) + lambda_o.value(i) - max);
                  //// (cut KL1lm, cdb946f3 07:5x: stock's log_sum_exp takes (v - max).exp() with Eigen's packet exp; the
                  ////  chunk's piece of the terms read in place by a Map, the same array expression; the row form, kept)
                  // for (long i = s; i < e; i++) sum += std::exp(terms[i] - max);
                  sum += (Eigen::Map<const Eigen::Array<double, -1, 1>>(terms + s, e - s) - max).exp().sum();
            }
            logp = max + std::log(sum);
      }
      //// (cut LMF, FWP1-FW in frechet_lcdf.hpp's element form: with the partials worked out in the reverse (kind 3) and
      ////  exactly one of theta / lambda of vars, that column, when the operand's own test lets it, has Stan's partials
      ////  (theta_deriv = exp(lambda_i - logp) for theta, theta_deriv theta_i for lambda, the chain's own lines) times its
      ////  factor put into the block's gradient here, the chunk's rows assigned where first written, else added; its
      ////  multiple the factor, so the node's chain adds only factor (adj - 1) and at adj 1 returns at once)
      constexpr int columns_of_vars_of_log_mix
          = static_cast<int>(!stan::is_constant_all<T_theta>::value) + static_cast<int>(!stan::is_constant_all<T_lam>::value);
      if constexpr (partials_worked_out_in_the_reverse && columns_of_vars_of_log_mix == 1) {
            constexpr bool theta_is_the_column = !stan::is_constant_all<T_theta>::value;
            operand_run_by_chunks& c = theta_is_the_column ? theta_o : lambda_o;
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  c.multiple_of_the_partials_in_the_gradient = c.factor_of_the_partials;
                  const double factor = c.factor_of_the_partials;
                  double* const gradient_of_the_column = c.block_gradient;
                  for (long s = 0; s < R; s += rows_of_a_chunk) {
                        const long e = std::min(R, s + rows_of_a_chunk);
                        const bool the_rows_are_assigned = stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(stan::math::internal::nicostan_nuisance_block_of_this_chain(), gradient_of_the_column + s, e - s);
                        //// (cut KL1lm: stock's theta_deriv = (lam - logp).exp() with Eigen's packet exp; the chunk's
                        ////  lambda_i - logp into its piece of terms, then exp'd there in place)
                        for (long i = s; i < e; i++) terms[i] = lambda_o.value(i) - logp;
                        Eigen::Map<Eigen::Array<double, -1, 1>> theta_deriv_of_the_chunk(terms + s, e - s);
                        theta_deriv_of_the_chunk = theta_deriv_of_the_chunk.exp();
                        for (long i = s; i < e; i++) {
                              // const double theta_deriv = std::exp(lambda_o.value(i) - logp);
                              const double theta_deriv = terms[i];
                              const double partial_of_the_row
                                  = factor * (theta_is_the_column ? theta_deriv : theta_deriv * theta_o.value(i));
                              if (the_rows_are_assigned) gradient_of_the_column[i] = partial_of_the_row; else gradient_of_the_column[i] += partial_of_the_row;
                        }
                  }
            }
      }
      //// (pass 3: theta_deriv_i = exp(lambda_i - logp); lambda's partial theta_deriv_i theta_i, theta's theta_deriv_i)
      if constexpr (!partials_worked_out_in_the_reverse) {
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long e = std::min(R, s + rows_of_a_chunk);
                  //// (cut KL1lm: the chunk's theta_deriv by Eigen's packet exp in its piece of terms, as at LMF above)
                  for (long i = s; i < e; i++) terms[i] = lambda_o.value(i) - logp;
                  Eigen::Map<Eigen::Array<double, -1, 1>> theta_deriv_of_the_chunk(terms + s, e - s);
                  theta_deriv_of_the_chunk = theta_deriv_of_the_chunk.exp();
                  for (long i = s; i < e; i++) {
                        // const double theta_deriv = std::exp(lambda_o.value(i) - logp);
                        const double theta_deriv = terms[i];
                        if (lambda_o.has_vars) lambda_o.take_the_partial(i, theta_deriv * theta_o.value(i));
                        if (theta_o.has_vars) theta_o.take_the_partial(i, theta_deriv);
                  }
            }
      }
      return stan::math::var(new node_of_log_mix_run_by_chunks(logp, theta_o, lambda_o, R, rows_of_a_chunk,
                                                               partials_worked_out_in_the_reverse, terms));

}

}  // namespace chunked_functions
}  // namespace nico
