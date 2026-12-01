#pragma once
//// uniform_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/uniform_lpdf.hpp, term for term and in its order (-log(beta - alpha) and
//// the partials 1 / (beta - alpha) of alpha and -1 / (beta - alpha) of beta, none of y), written into the store of the
//// evaluation made once instead of the containers Stan makes; Stan's LOG_ZERO when a y lies outside [alpha, beta]. Each
//// chunk runs Stan's own Eigen expressions on the chunk's view of the operands (values_of_the_chunk), its to_ref
//// intermediate held in the one workspace of the chunks, taken once and reused for every chunk; a scalar alpha and beta
//// are numbers in them, their terms one number a chunk, never one a row. A scalar's partial is the sum of its rows,
//// which is Stan's times size(y) for a vector y. The forward runs chunk by chunk, the chunk the calculator's
//// (chunk_size_of); the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (cut SD12: streaming vari node for uniform_lpdf(y_const, alpha, beta) with either alpha or beta held as a
////  pure-numbers DAG, Task 20b: 9 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_uniform_lpdf_bound final : public stan::math::vari {

public:
      const long held_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double other_val_;
      stan::math::vari* const other_vi_;
      const double d_other_;
      const bool held_is_upper_;

      node_of_streamed_uniform_lpdf_bound(const double value,
                                          const long held_place,
                                          const long R,
                                          const long rows_of_a_chunk,
                                          const double other_val,
                                          stan::math::vari* const other_vi,
                                          const double d_other,
                                          const bool held_is_upper)
          : stan::math::vari(value),
            held_place_(held_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            other_val_(other_val),
            other_vi_(other_vi),
            d_other_(d_other),
            held_is_upper_(held_is_upper) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (other_vi_ != nullptr) {
                  other_vi_->adj_ += seed * d_other_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double other_v = other_val_;
            const bool is_upper = held_is_upper_;
            stream_pure_numbers_held_reverse(held_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> held_v(vals, m);
                                                   if (is_upper) {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (-(held_v - other_v).inverse());
                                                   } else {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * ((other_v - held_v).inverse());
                                                   }
                                             });

      }

};

//// (cut SD28: TH2 streaming vari node for uniform_lpdf(y_const, alpha_held, beta_held) over two pure-numbers held DAGs,
////  zero chain scratch, zero O(R) stores)
class node_of_streamed_uniform_lpdf_alpha_beta final : public stan::math::vari {

public:
      const long alpha_place_;
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;

      node_of_streamed_uniform_lpdf_alpha_beta(const double value,
                                               const long alpha_place,
                                               const long beta_place,
                                               const long R,
                                               const long rows_of_a_chunk)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            beta_place_(beta_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            const auto on_chunk = [seed](const long,
                                         const long m,
                                         const double* const alpha_vals,
                                         double* const alpha_adjs,
                                         const double* const beta_vals,
                                         double* const beta_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double inv_diff = 1.0 / (beta_vals[k] - alpha_vals[k]);
                        alpha_adjs[k] = seed * inv_diff;
                        beta_adjs[k] = seed * (-inv_diff);
                  }
            };
            stream_pure_numbers_two_held_reverse(alpha_place_, beta_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_y, typename T_low, typename T_high>
stan::return_type_t<T_y, T_low, T_high> uniform_lpdf_by_chunks(const T_y& y,
                                                               const T_low& alpha,
                                                               const T_high& beta) {

      using stan::math::include_summand;
      static constexpr const char* function = "uniform_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Lower bound parameter", alpha,
                                         "Upper bound parameter", beta);
      const long R = static_cast<long>(stan::math::max_size(y, alpha, beta));
      //// (cut SD12: Task 20b O(chunk_size) streaming path for uniform_lpdf with either beta or alpha held)
      constexpr bool sd12_y_is_scalar = stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value;
      constexpr bool sd12_y_is_contig_double
          = std::is_same<std::decay_t<T_y>, std::vector<double>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, 1, -1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      constexpr bool sd12_beta_held
          = (sd12_y_is_scalar || sd12_y_is_contig_double)
            && stan::is_stan_scalar<std::decay_t<T_low>>::value
            && !stan::is_constant_all<T_high>::value && !stan::is_stan_scalar<std::decay_t<T_high>>::value;
      constexpr bool sd12_alpha_held
          = (sd12_y_is_scalar || sd12_y_is_contig_double)
            && !stan::is_constant_all<T_low>::value && !stan::is_stan_scalar<std::decay_t<T_low>>::value
            && stan::is_stan_scalar<std::decay_t<T_high>>::value;
      if constexpr (sd12_beta_held || sd12_alpha_held) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd12_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            const bool can_stream = [&]() -> bool {
                  if constexpr (sd12_beta_held) {
                        return R > 0 && y_persists && can_stream_pure_numbers_held_operand(beta, R, held_place);
                  } else {
                        return R > 0 && y_persists && can_stream_pure_numbers_held_operand(alpha, R, held_place);
                  }
            }();
            if (can_stream) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd12_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd12_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd12_other_has_vars
                      = sd12_beta_held ? !stan::is_constant_all<T_low>::value : !stan::is_constant_all<T_high>::value;
                  const double other_val = [&]() -> double {
                        if constexpr (sd12_beta_held) {
                              return static_cast<double>(stan::math::value_of(alpha));
                        } else {
                              return static_cast<double>(stan::math::value_of(beta));
                        }
                  }();
                  stan::math::vari* const other_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd12_other_has_vars) {
                              if constexpr (sd12_beta_held) {
                                    return alpha.vi_;
                              } else {
                                    return beta.vi_;
                              }
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd12_other_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), other_vi);
                        }
                  }
                  const bool other_ok = std::isfinite(other_val);
                  constexpr bool sd12_ab_summand = include_summand<propto, T_low, T_high>::value;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_log_diff = 0.0;
                  double d_other = 0.0;
                  bool every_row_checks = other_ok;
                  bool a_y_is_outside = false;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_held_fin = false;
                  double first_bad_held_fin = 0.0;
                  bool has_bad_order = false;
                  double first_bad_order_alpha = 0.0;
                  double first_bad_order_beta = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> held_v(vals, m);
                                                             const bool held_fin = ((held_v > -inf) && (held_v < inf)).all();
                                                             if (!held_fin && !has_bad_held_fin) {
                                                                   for (long k = 0; k < m; k++) {
                                                                         if (!std::isfinite(vals[k])) {
                                                                               has_bad_held_fin = true;
                                                                               first_bad_held_fin = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             const bool order_ok = sd12_beta_held ? (held_v > other_val).all() : (other_val > held_v).all();
                                                             if (!order_ok && !has_bad_order) {
                                                                   for (long k = 0; k < m; k++) {
                                                                         const double a_k = sd12_beta_held ? other_val : vals[k];
                                                                         const double b_k = sd12_beta_held ? vals[k] : other_val;
                                                                         if (!(b_k > a_k)) {
                                                                               has_bad_order = true;
                                                                               first_bad_order_alpha = a_k;
                                                                               first_bad_order_beta = b_k;
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             bool y_ok = true;
                                                             bool chunk_outside = false;
                                                             if constexpr (sd12_y_is_scalar) {
                                                                   y_ok = (y_sc == y_sc);
                                                                   if (!y_ok && !has_bad_y) {
                                                                         has_bad_y = true;
                                                                         first_bad_y = y_sc;
                                                                   }
                                                                   if constexpr (sd12_beta_held) {
                                                                         chunk_outside = (y_sc < other_val) || (held_v < y_sc).any();
                                                                   } else {
                                                                         chunk_outside = (y_sc < held_v).any() || (other_val < y_sc);
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   y_ok = (y_v == y_v).all();
                                                                   if (!y_ok && !has_bad_y) {
                                                                         for (long k = 0; k < m; k++) {
                                                                               if (std::isnan(y_ptr[b + k])) {
                                                                                     has_bad_y = true;
                                                                                     first_bad_y = y_ptr[b + k];
                                                                                     break;
                                                                               }
                                                                         }
                                                                   }
                                                                   if constexpr (sd12_beta_held) {
                                                                         chunk_outside = (y_v < other_val).any() || (held_v < y_v).any();
                                                                   } else {
                                                                         chunk_outside = (y_v < held_v).any() || (other_val < y_v).any();
                                                                   }
                                                             }
                                                             if (chunk_outside) {
                                                                   a_y_is_outside = true;
                                                             }
                                                             if (!y_ok || !other_ok || !held_fin || !order_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             if (chunk_outside || a_y_is_outside) {
                                                                   return;
                                                             }
                                                             if constexpr (sd12_beta_held) {
                                                                   if constexpr (sd12_ab_summand) {
                                                                         sum_log_diff += (held_v - other_val).log().sum();
                                                                   }
                                                                   if constexpr (sd12_other_has_vars) {
                                                                         d_other += (held_v - other_val).inverse().sum();
                                                                   }
                                                             } else {
                                                                   if constexpr (sd12_ab_summand) {
                                                                         sum_log_diff += (other_val - held_v).log().sum();
                                                                   }
                                                                   if constexpr (sd12_other_has_vars) {
                                                                         d_other -= (other_val - held_v).inverse().sum();
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if constexpr (sd12_beta_held) {
                                    if (!other_ok) {
                                          stan::math::check_finite(function, "Lower bound parameter", other_val);
                                    }
                                    if (has_bad_held_fin) {
                                          stan::math::check_finite(function, "Upper bound parameter", first_bad_held_fin);
                                    }
                              } else {
                                    if (has_bad_held_fin) {
                                          stan::math::check_finite(function, "Lower bound parameter", first_bad_held_fin);
                                    }
                                    if (!other_ok) {
                                          stan::math::check_finite(function, "Upper bound parameter", other_val);
                                    }
                              }
                              if (has_bad_order) {
                                    stan::math::check_greater(function, "Upper bound parameter", first_bad_order_beta, first_bad_order_alpha);
                              }
                        }
                        if (a_y_is_outside) {
                              return stan::math::var(stan::math::LOG_ZERO);
                        }
                        double logp = 0.0;
                        if constexpr (sd12_ab_summand) {
                              logp = -sum_log_diff;
                        }
                        return stan::math::var(new node_of_streamed_uniform_lpdf_bound(logp,
                                                                                       held_place,
                                                                                       R,
                                                                                       stream_chunk,
                                                                                       other_val,
                                                                                       other_vi,
                                                                                       d_other,
                                                                                       sd12_beta_held));
                  }
            }
      } else if constexpr ((sd12_y_is_scalar || sd12_y_is_contig_double)
                           && !stan::is_constant_all<T_low>::value && !stan::is_stan_scalar<std::decay_t<T_low>>::value
                           && !stan::is_constant_all<T_high>::value && !stan::is_stan_scalar<std::decay_t<T_high>>::value) {
            //// (cut SD28: TH2 O(chunk_size) zero-scratch streaming path for uniform_lpdf(y_const, alpha_held, beta_held))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd12_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long alpha_place = -1;
            long beta_place = -1;
            if (R > 0 && y_persists
                && can_stream_pure_numbers_held_operand(alpha, R, alpha_place)
                && can_stream_pure_numbers_held_operand(beta, R, beta_place)
                && alpha_place != beta_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd12_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd12_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd28_ab_summand = include_summand<propto, T_low, T_high>::value;
                  double sum_log_diff = 0.0;
                  bool every_row_checks = true;
                  bool has_edge_y = false;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  bool has_bad_beta = false;
                  double first_bad_beta = 0.0;
                  bool has_bad_order = false;
                  double first_bad_order_alpha = 0.0;
                  double first_bad_order_beta = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const alpha_vals,
                                            const double* const beta_vals) {
                        bool chunk_ok = true;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd12_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double a_k = alpha_vals[k];
                              const double b_k = beta_vals[k];
                              if (std::isnan(y_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_y) {
                                          has_bad_y = true;
                                          first_bad_y = y_k;
                                    }
                              }
                              if (!std::isfinite(a_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_alpha) {
                                          has_bad_alpha = true;
                                          first_bad_alpha = a_k;
                                    }
                              }
                              if (!std::isfinite(b_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_beta) {
                                          has_bad_beta = true;
                                          first_bad_beta = b_k;
                                    }
                              }
                              if (std::isfinite(a_k) && std::isfinite(b_k) && !(b_k > a_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_order) {
                                          has_bad_order = true;
                                          first_bad_order_alpha = a_k;
                                          first_bad_order_beta = b_k;
                                    }
                              }
                              if (!std::isnan(y_k) && (y_k < a_k || y_k > b_k || !std::isfinite(y_k))) {
                                    chunk_ok = false;
                                    has_edge_y = true;
                              }
                        }
                        if (!chunk_ok) {
                              if (has_bad_y || has_bad_alpha || has_bad_beta || has_bad_order) every_row_checks = false;
                              return;
                        }
                        if constexpr (sd28_ab_summand) {
                              for (long k = 0; k < m; k++) {
                                    sum_log_diff += std::log(beta_vals[k] - alpha_vals[k]);
                              }
                        }
                  };
                  if (stream_pure_numbers_two_held_forward(alpha_place, beta_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_finite(function, "Lower bound parameter", first_bad_alpha);
                              }
                              if (has_bad_beta) {
                                    stan::math::check_finite(function, "Upper bound parameter", first_bad_beta);
                              }
                              if (has_bad_order) {
                                    stan::math::check_greater(function, "Upper bound parameter", first_bad_order_beta, first_bad_order_alpha);
                              }
                        }
                        if (!has_edge_y) {
                              if constexpr (!include_summand<propto, T_low, T_high>::value) {
                                    return 0.0;
                              }
                              double logp = 0.0;
                              if constexpr (sd28_ab_summand) {
                                    logp = -sum_log_diff;
                              }
                              return stan::math::var(new node_of_streamed_uniform_lpdf_alpha_beta(logp,
                                                                                                  alpha_place,
                                                                                                  beta_place,
                                                                                                  R,
                                                                                                  stream_chunk));
                        }
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_low>() + bytes_of_a_row_of<T_high>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_low>() + bytes_of_a_row_of<T_high>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_low>>::value && !stan::is_constant_all<T_low>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_high>>::value && !stan::is_constant_all<T_high>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_low>()
                                         + number_column_copied_under_kind_3<T_high>();
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2: y, alpha, beta)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(alpha, R, kind_of_the_partials), operand_of(beta, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      operand_run_by_chunks& beta_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_low>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_high>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool alpha_takes_it_here = alpha_has_vars && !(alpha_o.is_a_column && alpha_o.kind_of_the_partial == 3);
      const bool beta_takes_it_here = beta_has_vars && !(beta_o.is_a_column && beta_o.kind_of_the_partial == 3);
      constexpr bool alpha_beta_summand = include_summand<propto, T_low, T_high>::value;
      double sum_log_beta_minus_alpha = 0.0;
      bool every_row_checks = true;
      bool a_y_is_outside = false;
      //// (cut FWP1-FW, normal_lpdf.hpp's form: one column of vars that can take its partials in the forward (the
      ////  operand's own test): they go into the block's gradient in the forward, chunk by chunk, assigned where first
      ////  written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(alpha_has_vars) + static_cast<int>(beta_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (alpha_has_vars ? alpha_o : beta_o);
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_inv_beta_minus_alpha;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(alpha_o, alpha, s, m);
            fill_the_rows_of(beta_o, beta, s, m);
            const auto y_val = values_of_the_chunk(y_o, y, s, m);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, m);
            const auto beta_val = values_of_the_chunk(beta_o, beta, s, m);
            //// (Stan's checks: y not nan, alpha finite, beta finite, beta greater than alpha; Stan's own checks throw
            ////  after the chunks)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((alpha_val > -infinity) && (alpha_val < infinity))
                               && every_one_of((beta_val > -infinity) && (beta_val < infinity))
                               && every_one_of(beta_val > alpha_val);
            //// (Stan's LOG_ZERO for a y outside [alpha, beta])
            a_y_is_outside = a_y_is_outside || any_one_of(y_val < alpha_val) || any_one_of(beta_val < y_val);
            if constexpr (alpha_beta_summand) {
                  sum_log_beta_minus_alpha += sum_of_the_chunk(log_of(beta_val - alpha_val), m);
            }
            //// (Stan's partials: alpha 1 / (beta - alpha), beta -1 / (beta - alpha); y none, its zero; only for an
            ////  operand that takes its partial here: a column of kind 3 takes them in the reverse, from the lines below)
            if (y_takes_it_here) {
                  take_the_partials_of_the_chunk(y_o, s, m, 0.0);
            }
            //// (cut SQ1h: alpha and beta both numbers take stock's one product inv_beta_minus_alpha * size(y) after the
            ////  chunks, below, not a chunk's d * m)
            if ((alpha_takes_it_here || beta_takes_it_here) && (alpha_o.is_a_column || beta_o.is_a_column)) {
                  const auto inv_beta_minus_alpha = w_inv_beta_minus_alpha.hold(1.0 / (beta_val - alpha_val), m);
                  if (beta_takes_it_here) {
                        take_the_partials_of_the_chunk(beta_o, s, m, -inv_beta_minus_alpha);
                  }
                  if (alpha_takes_it_here) {
                        take_the_partials_of_the_chunk(alpha_o, s, m, inv_beta_minus_alpha);
                  }
            }
            //// (cut FWP1-FW: the one column's own partials of the chunk into the block's gradient, Stan's 0 for y,
            ////  1 / (beta - alpha) for alpha and -1 / (beta - alpha) for beta)
            if (column_added_in_the_forward == &y_o) {
                  y_o.add_the_partials_of_the_rows(s, m, 0.0);
            } else if (column_added_in_the_forward != nullptr) {
                  const auto inv_beta_minus_alpha = w_inv_beta_minus_alpha.hold(1.0 / (beta_val - alpha_val), m);
                  if (column_added_in_the_forward == &beta_o) {
                        beta_o.add_the_partials_of_the_rows(s, m, -inv_beta_minus_alpha);
                  } else {
                        alpha_o.add_the_partials_of_the_rows(s, m, inv_beta_minus_alpha);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long m = std::min(R - s, rows_of_a_chunk);
      //       fill_the_rows_of(y_o, y, s, m);
      //       fill_the_rows_of(alpha_o, alpha, s, m);
      //       fill_the_rows_of(beta_o, beta, s, m);
      //       for (long n = s; n < s + m; n++) {
      //             const double y_val = y_o.value(n);
      //             const double alpha_val = alpha_o.value(n);
      //             const double beta_val = beta_o.value(n);
      //             if (std::isnan(y_val) || !std::isfinite(alpha_val) || !std::isfinite(beta_val)
      //                 || !(beta_val > alpha_val)) {
      //                   every_row_checks = false;
      //                   continue;
      //             }
      //             if (y_val < alpha_val || beta_val < y_val) {
      //                   a_y_is_outside = true;
      //             }
      //             const double beta_minus_alpha = beta_val - alpha_val;
      //             if constexpr (alpha_beta_summand) {
      //                   sum_log_beta_minus_alpha += std::log(beta_minus_alpha);
      //             }
      //             const double inv_beta_minus_alpha = 1.0 / beta_minus_alpha;
      //             if constexpr (y_has_vars) {
      //                   y_o.take_the_partial(n, 0.0);
      //             }
      //             if constexpr (beta_has_vars) {
      //                   beta_o.take_the_partial(n, -inv_beta_minus_alpha);
      //             }
      //             if constexpr (alpha_has_vars) {
      //                   alpha_o.take_the_partial(n, inv_beta_minus_alpha);
      //             }
      //       }
      // }
      //// (cut SQ1h: alpha and beta both numbers, stock's one product (:88-100): -inv_beta_minus_alpha * size(y) for beta,
      ////  inv_beta_minus_alpha * size(y) for alpha; size(y) is 1 for a y number, stock's other branch then)
      if ((alpha_takes_it_here || beta_takes_it_here) && !alpha_o.is_a_column && !beta_o.is_a_column) {
            const double inv_beta_minus_alpha = 1.0 / (beta_o.value(0) - alpha_o.value(0));
            const double size_of_y = static_cast<double>(stan::math::size(y));
            if (beta_takes_it_here) beta_o.partial_of_the_scalar += -inv_beta_minus_alpha * size_of_y;
            if (alpha_takes_it_here) alpha_o.partial_of_the_scalar += inv_beta_minus_alpha * size_of_y;
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Lower bound parameter", stan::math::value_of(alpha));
            stan::math::check_finite(function, "Upper bound parameter", stan::math::value_of(beta));
            stan::math::check_greater(function, "Upper bound parameter", stan::math::value_of(beta),
                                      stan::math::value_of(alpha));
      }
      if (a_y_is_outside) {
            //// (cut FWP1-FW: the LOG_ZERO return makes no node, so a column alpha's or beta's partials the forward put
            ////  into the block's gradient are taken back, chunk by chunk, as lognormal_lpdf.hpp's take-back: worked out
            ////  again as the forward did and subtracted; y's partials are 0, so nothing to take back. An assigned row
            ////  goes back to 0, a row another writer had added into may differ in its last bit, harmless as a LOG_ZERO
            ////  proposal is rejected)
            if (column_added_in_the_forward == &alpha_o || column_added_in_the_forward == &beta_o) {
                  operand_run_by_chunks& c = *column_added_in_the_forward;
                  for (long s = 0; s < R; s += rows_of_a_chunk) {
                        const long m = std::min(R - s, rows_of_a_chunk);
                        fill_the_rows_of(alpha_o, alpha, s, m);
                        fill_the_rows_of(beta_o, beta, s, m);
                        const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, m);
                        const auto beta_val = values_of_the_chunk(beta_o, beta, s, m);
                        const auto inv_beta_minus_alpha = w_inv_beta_minus_alpha.hold(1.0 / (beta_val - alpha_val), m);
                        Eigen::Map<Eigen::Array<double, -1, 1>> gradient_of_the_chunk(c.block_gradient + s, m);
                        if (&c == &beta_o) {
                              gradient_of_the_chunk += inv_beta_minus_alpha;
                        } else {
                              gradient_of_the_chunk -= inv_beta_minus_alpha;
                        }
                  }
            }
            //// (Stan's explicit result: LOG_ZERO, no gradient)
            return stan::math::var(stan::math::LOG_ZERO);
      }
      double logp = 0;
      if constexpr (alpha_beta_summand) {
            //// (cut SN1u, cdb946f3's 20:0x: stock's sum(log(beta - alpha)) * N / max_size(alpha, beta) (:83-85), left
            ////  to right; a one-number alpha and beta give stock's one log, size 1; the term before, kept)
            // logp -= sum_log_beta_minus_alpha;
            const double S = (alpha_o.is_a_column || beta_o.is_a_column) ? sum_log_beta_minus_alpha
                                                                          : std::log(beta_o.number - alpha_o.number);
            logp -= S * static_cast<double>(R) / static_cast<double>(stan::math::max_size(alpha, beta));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of uniform_lpdf, as the chunk loop above takes them (prim/prob/uniform_lpdf.hpp :91-107):
            ////  inv_beta_minus_alpha = 1 / (beta - alpha): 0 for y, inv_beta_minus_alpha for alpha, its negative for
            ////  beta; the operands' values from their own records, nothing captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& alpha_r = operands[1];
                  const operand_run_by_chunks& beta_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const alpha_room = rooms[1];
                  double* const beta_room = rooms[2];
                  //// (cut EX5h, LG1's form: alpha and beta once a chunk, a number or a Map of plain values + s, then stock's
                  ////  inv(beta_val - alpha_val) and its negation (prim/prob/uniform_lpdf.hpp :86-101), y's 0. A column with
                  ////  no plain values keeps the loop below)
                  bool the_chunk_is_done = false;
                  const auto view_of = [s, m](const operand_run_by_chunks& r, const auto& f) {
                        if (!r.is_a_column) {
                              f(r.value(s));
                              return;
                        }
                        (void)r.value(s);
                        if (r.plain_values != nullptr) f(Eigen::Map<const Eigen::Array<double, -1, 1>>(r.plain_values + s, m));
                  };
                  if (m > 0) {
                        view_of(alpha_r, [&](const auto& alpha_v) {
                              view_of(beta_r, [&](const auto& beta_v) {
                                    if (y_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m).setZero();
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(beta_v - alpha_v)>>::value) {
                                          const double inv_beta_minus_alpha = 1.0 / (beta_v - alpha_v);
                                          if (alpha_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m).setConstant(inv_beta_minus_alpha);
                                          if (beta_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(beta_room, m).setConstant(-inv_beta_minus_alpha);
                                    } else {
                                          const auto inv_beta_minus_alpha = (beta_v - alpha_v).inverse();
                                          if (alpha_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m) = inv_beta_minus_alpha;
                                          if (beta_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(beta_room, m) = -inv_beta_minus_alpha;
                                    }
                                    the_chunk_is_done = true;
                              });
                        });
                  }
                  if (the_chunk_is_done) return;
                  for (long n = s; n < s + m; n++) {
                        const double inv_beta_minus_alpha = 1.0 / (beta_r.value(n) - alpha_r.value(n));
                        if (y_room != nullptr) y_room[n - s] = 0.0;
                        if (alpha_room != nullptr) alpha_room[n - s] = inv_beta_minus_alpha;
                        if (beta_room != nullptr) beta_room[n - s] = -inv_beta_minus_alpha;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
