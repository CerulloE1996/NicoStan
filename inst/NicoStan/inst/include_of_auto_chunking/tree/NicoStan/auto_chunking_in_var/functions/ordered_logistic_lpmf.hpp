#pragma once
//// ordered_logistic_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/ordered_logistic_lpmf.hpp, term for term (per row the cut above
//// and below its category, cut1 = lambda - cuts_y1, cut2 = lambda - cuts_y2; -log1p_exp(cut1), -log1p_exp(-cut2) and
//// log1m_exp(cut1 - cut2) as Stan writes them; the partials d1 and d2, lambda's d1 - d2, the cut above taking d2 and
//// the cut below minus d1), written into the store of the evaluation made once instead of the N-long arrays Stan
//// makes. Its rows are the N locations; the cutpoints are one vector of K - 1 (every row reads it, its partials added
//// across the chunks) or an array of N of them (row i reads its own), held as an operand of the helper of
//// C_l (K - 1) rows. The categories y are read in place as data. The forward runs the value and each row's partials
//// chunk by chunk (the calculator's chunk length); the reverse adds the adjoint times the partials chunk by chunk. A
//// column of locations and a vector of cutpoints of vars, two lengths, are the helper's two nodes, their values added
//// (as poisson_log_glm_lpmf does); otherwise one node. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stans_checks_on_the_rows_of_an_operand.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/log1m_exp.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size_mvt.hpp>
#include <stan/math/prim/fun/vector_seq_view.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (a value of two operands of different lengths that run by chunks, each a column of rows_a or rows_b: the helper's
////  node over each length, their values added, when both are columns of vars; else one node over the column's length)
inline stan::math::var one_value_of_two_lengths(const double value,
                                                const operand_run_by_chunks& a,
                                                const long rows_a,
                                                const operand_run_by_chunks& b,
                                                const long rows_b) {

      const bool a_is_a_column_of_vars = a.has_vars && a.is_a_column;
      const bool b_is_a_column_of_vars = b.has_vars && b.is_a_column;
      if (a_is_a_column_of_vars && b_is_a_column_of_vars) {
            return stan::math::var(new node_of_a_function_run_by_chunks<1>(
                       value, &a, rows_a, ::nico::auto_chunking::chunk_size_of(rows_a)))
                   + stan::math::var(new node_of_a_function_run_by_chunks<1>(
                       0.0, &b, rows_b, ::nico::auto_chunking::chunk_size_of(rows_b)));
      }
      const operand_run_by_chunks two[2] = {a, b};
      if (a_is_a_column_of_vars) {
            return stan::math::var(new node_of_a_function_run_by_chunks<2>(
                value, two, rows_a, ::nico::auto_chunking::chunk_size_of(rows_a)));
      }
      if (b_is_a_column_of_vars) {
            return stan::math::var(new node_of_a_function_run_by_chunks<2>(
                value, two, rows_b, ::nico::auto_chunking::chunk_size_of(rows_b)));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(value, two, 0, 1));

}
//// (every vector of an array of cutpoint vectors is a plain buffer of vars or of numbers: no read of the nuisance
////  block, no vector waiting, no vector the engine holds for an operation)
template <typename T_cut>
inline bool every_vector_is_a_plain_buffer(const T_cut& c) {

      using D = std::decay_t<T_cut>;
      if constexpr (stan::is_std_vector<D>::value) {
            using E = std::decay_t<typename D::value_type>;
            if constexpr (std::is_same<E, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
                  namespace ac = ::nico::auto_chunking;
                  for (const E& v : c) {
                        const auto& s = ac::storage_of(const_cast<E&>(v));
                        if (s.nico_is_a_nuisance() || s.nico_waits() || s.nico_holds_an_operation()) return false;
                  }
            }
            return true;
      } else {
            return rows_are_read_by_chunks(c);
      }

}
//// (the operand of the cutpoints, C_l (K - 1) rows: one vector through the helper; an array of vectors of vars with
////  its nodes laid row after row in the store of the evaluation, filled once; an array of numbers read in place)
template <typename T_cut>
inline operand_run_by_chunks operand_of_the_cutpoints(const T_cut& c,
                                                      const long C_l,
                                                      const long K) {

      using D = std::decay_t<T_cut>;
      constexpr bool has_vars = !stan::is_constant_all<T_cut>::value;
      operand_run_by_chunks o;
      if constexpr (has_vars) {
            const long rows = C_l * (K - 1);
            if constexpr (stan::is_std_vector<D>::value) {
                  o = operand_of(c, rows);
                  for (long j = 0; j < C_l; j++) {
                        for (long k = 0; k < K - 1; k++) o.nodes[j * (K - 1) + k] = c[j].coeff(k).vi_;
                  }
            } else {
                  o = operand_of(c, rows);
                  fill_the_rows_of(o, c, 0, rows);
            }
            for (long r = 0; r < rows; r++) o.partials[r] = 0.0;
      }
      return o;

}

template <bool propto, typename T_y, typename T_loc, typename T_cut>
stan::return_type_t<T_loc, T_cut> ordered_logistic_lpmf_by_chunks(const T_y& y,
                                                                  const T_loc& lambda,
                                                                  const T_cut& c) {

      using stan::math::include_summand;
      static constexpr const char* function = "ordered_logistic";
      stan::vector_seq_view<T_cut> c_vec(c);
      const long N = static_cast<long>(stan::math::size(lambda));
      const long C_l = static_cast<long>(stan::math::size_mvt(c));
      stan::math::check_consistent_sizes(function, "Integers", y, "Locations", lambda);
      if (C_l > 1) {
            stan::math::check_size_match(function, "Length of location variables ", N, "Number of cutpoint vectors ",
                                         C_l);
      }
      stan::scalar_seq_view<T_y> y_seq(y);
      const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(N);
      constexpr bool lambda_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool cut_has_vars = !stan::is_constant_all<T_cut>::value;
      //// (operand 0: lambda, N rows)
      operand_run_by_chunks lambda_o = operand_of(lambda, N);
      //// (the first pass: lambda's rows filled and Stan's check of them, finite)
      bool every_row_checks = true;
      for (long s = 0; s < N; s += rows_of_a_chunk) {
            const long n = std::min(N - s, rows_of_a_chunk);
            fill_the_rows_of(lambda_o, lambda, s, n);
            for (long i = s; i < s + n; i++) every_row_checks = every_row_checks && std::isfinite(lambda_o.value(i));
      }
      if (!every_row_checks) {
            stans_check_on_the_rows(function, "Location parameter", lambda_o, N, stans_check_of_a_row::finite);
      }
      if (C_l == 0 || N == 0) {
            return stan::math::var(0.0);
      }
      const long K = static_cast<long>(c_vec[0].size()) + 1;
      stan::math::check_bounded(function, "Random variable", y, 1, K);
      //// (operand 1: the cutpoints, C_l (K - 1) rows)
      for (long j = 0; j < C_l; j++) {
            stan::math::check_size_match(function, "One cutpoint set", c_vec[j].size(), "First cutpoint set", K - 1);
      }
      operand_run_by_chunks cut_o = operand_of_the_cutpoints(c, C_l, K);
      auto cut_of = [&](const long j, const long k) -> double {
            if constexpr (cut_has_vars) {
                  return cut_o.value(j * (K - 1) + k);
            } else {
                  return static_cast<double>(c_vec[j].coeff(k));
            }
      };
      //// (Stan's checks of each cutpoint set: ordered, the last and the first finite; its own check throws its message)
      for (long j = 0; j < C_l; j++) {
            bool this_set_checks = true;
            for (long k = 1; k < K - 1; k++) this_set_checks = this_set_checks && cut_of(j, k) > cut_of(j, k - 1);
            if (K > 1) {
                  if (K > 2) this_set_checks = this_set_checks && std::isfinite(cut_of(j, K - 2));
                  this_set_checks = this_set_checks && std::isfinite(cut_of(j, 0));
            }
            if (!this_set_checks) {
                  stan::math::check_ordered(function, "Cut-points", stan::math::value_of(c_vec[j]));
                  if (K > 1) {
                        if (K > 2) stan::math::check_finite(function, "Final cut-point", cut_of(j, K - 2));
                        stan::math::check_finite(function, "First cut-point", cut_of(j, 0));
                  }
            }
      }
      if (!include_summand<propto, T_loc, T_cut>::value) {
            return stan::math::var(0.0);
      }
      //// (the second pass: Stan's rows)
      double logp = 0.0;
      for (long s = 0; s < N; s += rows_of_a_chunk) {
            const long e = std::min(N, s + rows_of_a_chunk);
            for (long i = s; i < e; i++) {
                  const long y_i = y_seq[i];
                  const long j = C_l > 1 ? i : 0;
                  const double cuts_y1 = y_i != K ? cut_of(j, y_i - 1) : INFINITY;
                  const double cuts_y2 = y_i != 1 ? cut_of(j, y_i - 2) : -INFINITY;
                  const double lambda_i = lambda_o.value(i);
                  const double cut2 = lambda_i - cuts_y2;
                  const double cut1 = lambda_i - cuts_y1;
                  const double m_log_1p_exp_cut1 = (cut1 > 0.0 ? -cut1 : 0.0) - std::log1p(std::exp(-std::fabs(cut1)));
                  const double m_log_1p_exp_m_cut2
                      = (cut2 <= 0.0 ? cut2 : 0.0) - std::log1p(std::exp(-std::fabs(cut2)));
                  if (y_i == 1) {
                        logp += m_log_1p_exp_cut1;
                  } else if (y_i == K) {
                        logp += m_log_1p_exp_m_cut2;
                  } else {
                        logp += m_log_1p_exp_m_cut2 + stan::math::log1m_exp(cut1 - cut2) + m_log_1p_exp_cut1;
                  }
                  if constexpr (lambda_has_vars || cut_has_vars) {
                        const double exp_m_cut1 = std::exp(-cut1);
                        const double exp_m_cut2 = std::exp(-cut2);
                        const double exp_cuts_diff = std::exp(cuts_y2 - cuts_y1);
                        const double d1 = (cut2 > 0 ? exp_m_cut2 / (1 + exp_m_cut2) : 1 / (1 + std::exp(cut2)))
                                          - exp_cuts_diff / (exp_cuts_diff - 1);
                        const double d2 = 1 / (1 - exp_cuts_diff)
                                          - (cut1 > 0 ? exp_m_cut1 / (1 + exp_m_cut1) : 1 / (1 + std::exp(cut1)));
                        if constexpr (lambda_has_vars) {
                              lambda_o.take_the_partial(i, d1 - d2);
                        }
                        if constexpr (cut_has_vars) {
                              if (y_i != K) cut_o.partials[j * (K - 1) + y_i - 1] += d2;
                              if (y_i != 1) cut_o.partials[j * (K - 1) + y_i - 2] -= d1;
                        }
                  }
            }
      }
      return one_value_of_two_lengths(logp, lambda_o, N, cut_o, C_l * (K - 1));

}

}  // namespace chunked_functions
}  // namespace nico
