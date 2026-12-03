#pragma once
//// -------------------------------------------------------------------------------------
//// Fast predicate checking whether any argument of a Stan call is deferred or chunk-eligible
template <typename Arg>
__attribute__((always_inline)) inline bool every_call_arg_needs_chunk_check(const Arg& arg) {

      if constexpr (std::is_same<std::decay_t<Arg>, stan::math::var_value<double>>::value) {
            return (arg.vi_.raw() & 1u) != 0u;
      } else if constexpr (std::is_same<std::decay_t<Arg>,
                                        Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
            const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>& st
                = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(arg);
            if (st.nico_holds_an_operation() || st.nico_waits() || st.nico_is_a_nuisance()) {
                  return true;
            }
            return ::nico::auto_chunking::rows_can_wait(static_cast<long>(arg.size()));
      } else if constexpr (std::is_same<std::decay_t<Arg>,
                                        Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>& st
                = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(arg);
            if (st.nico_holds_an_operation() || st.nico_waits() || st.nico_is_a_nuisance_row()) {
                  return true;
            }
            return ::nico::auto_chunking::rows_can_wait(static_cast<long>(arg.size()));
      } else if constexpr (std::is_same<std::decay_t<Arg>,
                                        Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
            const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& st
                = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(arg);
            if (st.nico_in_columns() || st.nico_in_rows()) {
                  return true;
            }
            return ::nico::auto_chunking::rows_can_wait(static_cast<long>(arg.rows()))
                   || ::nico::auto_chunking::rows_can_wait(static_cast<long>(arg.cols()));
      } else if constexpr (std::is_same<std::decay_t<Arg>, std::vector<stan::math::var_value<double>>>::value) {
            if (::nico::auto_chunking::is_a_held_array(arg)
                || ::nico::auto_chunking::is_a_nuisance_array(arg)) {
                  return true;
            }
            return ::nico::auto_chunking::rows_can_wait(static_cast<long>(arg.size()));
      } else if constexpr (std::is_same<std::decay_t<Arg>, Eigen::Matrix<double, -1, 1>>::value
                           || std::is_same<std::decay_t<Arg>, Eigen::Matrix<double, 1, -1>>::value) {
            return ::nico::auto_chunking::rows_can_wait(static_cast<long>(arg.size()));
      } else if constexpr (std::is_same<std::decay_t<Arg>, Eigen::Matrix<double, -1, -1>>::value) {
            return ::nico::auto_chunking::rows_can_wait(static_cast<long>(arg.rows()))
                   || ::nico::auto_chunking::rows_can_wait(static_cast<long>(arg.cols()));
      } else if constexpr (std::is_same<std::decay_t<Arg>, std::vector<double>>::value
                           || std::is_same<std::decay_t<Arg>, std::vector<int>>::value) {
            return ::nico::auto_chunking::rows_can_wait(static_cast<long>(arg.size()));
      } else if constexpr (::nico::chunked_var::every_call_is_a_var_matrix<std::decay_t<Arg>>::value) {
            return ::nico::auto_chunking::rows_can_wait(static_cast<long>(arg.rows()))
                   || ::nico::auto_chunking::rows_can_wait(static_cast<long>(arg.cols()));
      } else if constexpr (std::is_floating_point<std::decay_t<Arg>>::value) {
            return false;
      } else {
            return true;
      }

}

template <typename Plain, ::nico::chunked_var::call name, typename... P>
inline bool every_call_is_taken_by_its_route(const P&... p) {

      namespace ac = ::nico::auto_chunking;
      //// (the N x N family of a GP: also for a Stan call of an A1 build once its rows are cut, as at the call)
      if (ac::is_nico_origin_call<name>() || !ac::stan_calls_chunking_only() || ac::chunking_is_on()) {
            if constexpr (call_is_gp_exp_quad_cov<Plain, name, P...>::value) {
                  if (gp_cov_call_is_taken(p...)) return true;
            }
            if constexpr (call_is_gp_add_diag<Plain, name, P...>::value) {
                  if (gp_add_diag_is_taken(p...)) return true;
            }
            if constexpr (call_is_gp_cholesky<Plain, name, P...>::value) {
                  if (gp_chol_call_is_taken(p...)) return true;
            }
            if constexpr (call_is_gp_multiply_vec<Plain, name, P...>::value) {
                  if (gp_multiply_vec_is_taken(p...)) return true;
            }
            if constexpr (call_is_gp_multiply_mat<Plain, name, P...>::value) {
                  if (gp_multiply_mat_is_taken(p...)) return true;
            }
            if constexpr (call_is_gp_mdivide_vec<Plain, name, P...>::value) {
                  if (gp_mdivide_vec_is_taken(p...)) return true;
            }
            if constexpr (call_is_gp_mdivide_mat<Plain, name, P...>::value) {
                  if (gp_mdivide_mat_is_taken(p...)) return true;
            }
            if constexpr (call_is_gp_diagonal<Plain, name, P...>::value) {
                  if (gp_diagonal_is_taken(p...)) return true;
            }
            if constexpr (call_is_gp_mnc<Plain, name, P...>::value) {
                  if (gp_mnc_is_taken(p...)) return true;
            }
            if constexpr (call_is_gp_mn<Plain, name, P...>::value) {
                  if (gp_mn_is_taken(p...)) return true;
            }
      }
#ifdef NICOSTAN_A4_FUSED
      if (ac::is_nico_origin_call<name>() || !ac::stan_calls_chunking_only()) {
            if constexpr (call_is_gp_glm<Plain, name, P...>::value) {
                  if (gp_glm_is_taken(p...) && gp_glm_args_ok<name>(p...)) return true;
            }
      }
#endif
      //// (with auto_chunking = FALSE no call is taken: Stan's own body runs on its own arguments)
      if (!ac::chunking_is_on()) return false;
      if constexpr (name != ::nico::chunked_var::call::of_append_row
                    && name != ::nico::chunked_var::call::of_append_col
                    && name != ::nico::chunked_var::call::of_append_array
                    && name != ::nico::chunked_var::call::of_to_vector
                    && name != ::nico::chunked_var::call::of_to_row_vector
                    && name != ::nico::chunked_var::call::of_to_array_1d) {
            if (!(every_call_arg_needs_chunk_check(p) || ...)) {
                  return false;
            }
      }
      if constexpr (call_is_array_of_vectors_density<Plain, name, P...>::value) {
            if (array_of_vectors_density_is_taken<name>(p...)) return true;
      }
      if constexpr (call_is_categorical_logit_glm<Plain, name, P...>::value) {
            if (categorical_logit_glm_is_taken(p...)) return true;
      }
      if constexpr (call_is_cut_multinomial_family<Plain, name, P...>::value) {
            if (cut_multinomial_family_is_taken<name>(p...)) return true;
      }
      if constexpr (call_is_cut_lkj_corr_cholesky<Plain, name, P...>::value) {
            if (cut_lkj_corr_cholesky_is_taken(p...)) return true;
      }
      if constexpr (call_is_ordered_aov_density<Plain, name, P...>::value) {
            if (ordered_aov_density_is_taken<name>(p...)) return true;
      }
      if constexpr (call_is_multi_gp_density<Plain, name, P...>::value) {
            if (multi_gp_density_is_taken<name>(p...)) return true;
      }
      if constexpr (call_is_held_matrix_density<Plain, name, P...>::value) {
            if (held_matrix_density_is_taken<name>(p...)) return true;
      }
      if constexpr (sizeof...(P) == 1 && std::is_same<Plain, stan::math::var>::value
                    && (name == ::nico::chunked_var::call::of_max || name == ::nico::chunked_var::call::of_min || name == ::nico::chunked_var::call::of_sum
                        || name == ::nico::chunked_var::call::of_mean || name == ::nico::chunked_var::call::of_log_sum_exp)
                    && ((std::is_same<std::decay_t<P>,
                                      Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                         || std::is_same<std::decay_t<P>,
                                         Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) && ...)) {
            if (ac::state_of_this_thread().inside == 0
                && ac::evaluation_runs() && ac::tail_row_fold_of_this_thread != nullptr) {
                  const auto& aux = *ac::tail_row_fold_of_this_thread;
                  if (aux.active_row_slice_slot >= 0) {
                        using arg_t = std::decay_t<decltype((p, ...))>;
                        using arg_storage = std::conditional_t<
                            std::is_same<arg_t,
                                         Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value,
                            Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>,
                            ac::var_vector_storage>;
                        const auto& arg_st = (reinterpret_cast<const arg_storage&>(p), ...);
                        const auto& rs = aux.row_slices[static_cast<std::size_t>(aux.active_row_slice_slot)];
                        if (rs.evaluation == ac::state_of_this_thread().evaluations
                            && arg_st.nico_holds_an_operation()
                            && rs.view_op >= 0
                            && arg_st.nico_operation() == static_cast<std::uintptr_t>(rs.view_op + 1)
                            && rs.cols >= 1) {
                              return true;
                        }
                  }
            }
      }
      (made_a_var_if_a_handle(p), ...);
      ac::state_of_this_thread().reader = -1;
      if constexpr (call_is_a_vector_of_a_held_array<Plain, name, P...>::value) {
            if (ac::state_of_this_thread().inside == 0 && ac::evaluation_runs() && (ac::is_a_held_array(p)
            && ...)) return true;
      }
      if constexpr (name == ::nico::chunked_var::call::of_binomial_lpmf || name == ::nico::chunked_var::call::of_nico_binomial_lpmf) {
            if (ac::state_of_this_thread().inside == 0 && ac::evaluation_runs()) check_binomial_sizes(p...);
      }
      if constexpr (name == ::nico::chunked_var::call::of_fmin || name == ::nico::chunked_var::call::of_fmax || name == ::nico::chunked_var::call::of_add
                    || name == ::nico::chunked_var::call::of_subtract || name == ::nico::chunked_var::call::of_elt_multiply || name == ::nico::chunked_var::call::of_elt_divide
                    || ((name == ::nico::chunked_var::call::of_log_sum_exp || name == ::nico::chunked_var::call::of_nico_log_sum_exp)
                        && sizeof...(P) == 2)) {
            if (ac::state_of_this_thread().inside == 0 && ac::evaluation_runs()) check_binary_dimensions(p...);
      } else if constexpr (name == ::nico::chunked_var::call::of_squared_distance || name == ::nico::chunked_var::call::of_distance) {
            if (ac::state_of_this_thread().inside == 0 && ac::evaluation_runs()) {
                  if constexpr (sizeof...(P) == 2 && (stan::is_eigen_vector<std::decay_t<P>>::value && ...)) {
                        const auto check_vec_sizes = [](const auto& a, const auto& b) {
                              stan::math::check_matching_sizes("squared_distance", "x", a, "y", b);
                        };
                        check_vec_sizes(p...);
                  } else {
                        check_binary_dimensions(p...);
                  }
            }
      }
      if constexpr (call_is_an_array_of_a_held_operation<Plain, name, P...>::value) {
            return ac::state_of_this_thread().inside == 0 && ac::evaluation_runs()
                   && (array_source_is_held(p) && ...);
      } else if constexpr (name == ::nico::chunked_var::call::of_row && sizeof...(P) == 2
                    && std::is_same<Plain, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            return column_call_is_taken(p...);
      } else if constexpr (call_is_a_diagonal_product<Plain, name, P...>::value) {
            return diagonal_product_is_taken(p...);
      } else if constexpr (call_is_a_diag_pre_multiply<Plain, name, P...>::value) {
            return diag_pre_multiply_is_taken(p...);
      } else if constexpr (call_is_rows_dot_self<Plain, name, P...>::value) {
            return rows_dot_self_is_taken(p...);
      } else if constexpr (call_is_columns_dot_self<Plain, name, P...>::value) {
            return columns_dot_self_is_taken(p...);
      } else if constexpr (call_is_columns_dot_product<Plain, name, P...>::value) {
            return columns_dot_product_is_taken(p...);
      } else if constexpr (call_is_crossprod_like<Plain, name, P...>::value) {
            if (crossprod_like_is_taken<name>(p...)) return true;
            if constexpr (call_is_held_matrix_linalg<Plain, name, P...>::value) {
                  return held_matrix_linalg_is_taken<name>(p...);
            }
            return false;
      } else if constexpr (call_is_rep_scalar<Plain, name, P...>::value) {
            return rep_scalar_is_taken(p...);
      } else if constexpr (call_is_rep_scalar_2d<Plain, name, P...>::value) {
            return rep_scalar_2d_is_taken(p...);
      } else if constexpr (call_is_rep_small_vec<Plain, name, P...>::value) {
            return rep_small_vec_is_taken(p...);
      } else if constexpr (call_is_held_composed_1d<Plain, name, P...>::value) {
            return held_composed_1d_is_taken<name>(p...);
      } else if constexpr (call_is_held_reverse<Plain, name, P...>::value) {
            return held_reverse_is_taken(p...);
      } else if constexpr (call_is_held_sort<Plain, name, P...>::value) {
            return held_sort_is_taken(p...);
      } else if constexpr (call_is_held_sub_col_row<Plain, name, P...>::value) {
            return held_sub_col_row_is_taken<name>(p...);
      } else if constexpr (call_is_held_to_array_2d<Plain, name, P...>::value) {
            return held_to_array_2d_is_taken(p...);
      } else if constexpr (call_is_held_flatten_matrix<Plain, name, P...>::value) {
            return held_flatten_matrix_is_taken(p...);
      } else if constexpr (call_is_held_matrix_reduction<Plain, name, P...>::value) {
            return held_matrix_reduction_is_taken<name>(p...);
      } else if constexpr (call_is_held_softmax<Plain, name, P...>::value) {
            return held_softmax_is_taken(p...);
      } else if constexpr (call_is_held_matrix_prod<Plain, name, P...>::value) {
            return held_matrix_prod_is_taken(p...);
      } else if constexpr (call_is_held_matrix_pair_reduction<Plain, name, P...>::value) {
            return held_matrix_pair_reduction_is_taken(p...);
      } else if constexpr (call_is_held_rep_matrix_scalar<Plain, name, P...>::value) {
            return held_rep_matrix_scalar_is_taken(p...);
      } else if constexpr (call_is_held_diagonal<Plain, name, P...>::value) {
            return held_diagonal_is_taken(p...);
      } else if constexpr (call_is_held_add_diag<Plain, name, P...>::value) {
            return held_add_diag_is_taken(p...);
      } else if constexpr (call_is_held_unary_plus<Plain, name, P...>::value) {
            return held_unary_plus_is_taken(p...);
      } else if constexpr (call_is_held_trace<Plain, name, P...>::value) {
            return held_trace_is_taken(p...);
      } else if constexpr (call_is_held_quantile<Plain, name, P...>::value) {
            return held_quantile_is_taken(p...);
      } else if constexpr (call_is_held_mdivide_right_tri_low<Plain, name, P...>::value) {
            return held_mdivide_right_tri_low_is_taken(p...);
      } else if constexpr (call_is_held_mdivide_left_tri_low_wide<Plain, name, P...>::value) {
            return held_mdivide_left_tri_low_wide_is_taken(p...);
      } else if constexpr (call_is_a_vector_transpose<Plain, name, P...>::value) {
            return ac::state_of_this_thread().inside == 0 && ac::evaluation_runs() && ac::chunking_is_on()
                   && (ac::vector_has_a_connection(p) && ...);
      } else if constexpr (row_binary_name<name, P...>::value
                           && std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            return row_binary_is_taken(p...);
      } else if constexpr (call_is_a_scaled_vector<Plain, name, P...>::value) {
            return scaled_vector_is_taken(p...);
      } else if constexpr (call_is_a_vector_slice<Plain, name, P...>::value) {
            return vector_slice_is_taken(p...);
      } else if constexpr (call_is_a_vector_reshape<Plain, name, P...>::value) {
            return vector_reshape_is_taken(p...);
      } else if constexpr (call_is_a_vector_append<Plain, name, P...>::value) {
            return vector_append_is_taken(p...);
      } else if constexpr (call_is_a_2d_array_append<Plain, name, P...>::value) {
            return array_2d_append_is_taken(p...);
#ifdef NICOSTAN_A4_FUSED
      } else if constexpr (call_is_rows_of_mean_plus_random_effects<Plain, name, P...>::value) {
            return !ac::stan_calls_chunking_only() && rows_of_mean_plus_random_effects_are_taken(p...);
      } else if constexpr (call_is_two_compartment_exponents_and_coefficients<Plain, name, P...>::value) {
            return !ac::stan_calls_chunking_only() && two_compartment_exponents_and_coefficients_are_taken(p...);
      } else if constexpr (call_is_sum_of_exponentials_by_group<Plain, name, P...>::value) {
            return !ac::stan_calls_chunking_only() && sum_of_exponentials_by_group_are_taken(p...);
#endif
      } else if constexpr (call_is_a_matrix_times_numbers<Plain, name, P...>::value) {
            if (matrix_times_numbers_is_taken(p...)) return true;
            if (held_small_left_wide_right_is_taken<Plain>(p...)) return true;
            return held_contracted_is_taken<Plain>(p...);
      } else if constexpr (call_is_numbers_times_a_small_matrix<Plain, name, P...>::value) {
            if (numbers_times_a_small_matrix_is_taken(p...)) return true;
            if (held_small_left_wide_right_is_taken<Plain>(p...)) return true;
            if (held_contracted_is_taken<Plain>(p...)) return true;
            report_a_product_not_taken(p...);
            return false;
      } else if constexpr (call_is_a_matrix_product<Plain, name, P...>::value) {
            if (product_by_stretches_is_taken<Plain>(p...)) return true;
            if (matrix_product_is_taken(p...)) return true;
            if (held_small_left_wide_right_is_taken<Plain>(p...)) return true;
            if (held_contracted_is_taken<Plain>(p...)) return true;
            return held_outer_product_is_taken<Plain>(p...);
      } else if constexpr (call_is_held_mixed_product<Plain, name, P...>::value) {
            if (held_small_left_wide_right_is_taken<Plain>(p...)) return true;
            if (held_contracted_is_taken<Plain>(p...)) return true;
            if (held_outer_product_is_taken<Plain>(p...)) return true;
            return held_tall_double_expr_times_var_is_taken<Plain>(p...);
      } else if constexpr (call_is_held_trace_quad_form<Plain, name, P...>::value) {
            return held_trace_quad_form_is_taken(p...);
      } else if constexpr (call_is_rows_dot_product<Plain, name, P...>::value) {
            return rows_dot_product_is_taken(p...);
      } else if constexpr (every_call_makes_a_row_product<Plain>::value
                           && (name == ::nico::chunked_var::call::of_multiply || name == ::nico::chunked_var::call::of_nico_multiply
                               || name == ::nico::chunked_var::call::of_mdivide_right || name == ::nico::chunked_var::call::of_mdivide_right_spd
                               || name == ::nico::chunked_var::call::of_mdivide_right_tri_low)) {
            if constexpr (call_is_held_matrix_linalg<Plain, name, P...>::value) {
                  if (held_matrix_linalg_is_taken<name>(p...)) return true;
            }
            return false;
      } else if constexpr (name == ::nico::chunked_var::call::of_col && sizeof...(P) == 2
                    && std::is_same<Plain, ac::var_vector>::value) {
            return column_call_is_taken(p...);
      } else if constexpr (std::is_same<Plain, ac::var_matrix>::value) {
            bool taken = false;
            if constexpr (matrix_call_is_a_replication<name, P...>::value) {
                  taken = replication_is_taken(p...);
            } else if constexpr (matrix_call_is_a_transpose<name, P...>::value) {
                  taken = transpose_is_taken(p...);
            } else if constexpr (matrix_call_is_a_block<name, P...>::value) {
                  taken = block_is_taken(p...);
            } else if constexpr (matrix_call_is_an_append_of_columns<name, P...>::value) {
                  taken = append_of_columns_is_taken(p...);
            } else if constexpr (matrix_call_is_an_append_of_rows<name, P...>::value) {
                  taken = append_of_rows_is_taken(p...);
            } else if constexpr (matrix_call_has_column_operands<name, P...>::value) {
                  taken = matrix_call_is_taken<name>(p...);
            } else if constexpr (matrix_call_is_pointwise_of_one<name, P...>::value) {
                  taken = pointwise_matrix_call_is_taken(p...);
            }
            if (!taken) {
                  if constexpr (call_is_held_matrix_linalg<Plain, name, P...>::value) {
                        taken = held_matrix_linalg_is_taken<name>(p...);
                  }
            }
            if (!taken && ac::reports() && ac::state_of_this_thread().inside == 0 && ac::evaluation_runs()) {
                  std::fprintf(stderr, "MATRIX CALL NOT TAKEN %s:",
                               ::nico::chunked_var::names_of_the_calls[static_cast<int>(name)]);
                  (report_a_matrix_operand(p), ...);
                  std::fprintf(stderr, "\n");
            }
            return taken;
      } else if constexpr (!ac::kernel_of<name>::exists) {
            if constexpr (call_is_held_matrix_linalg<Plain, name, P...>::value) {
                  if (held_matrix_linalg_is_taken<name>(p...)) return true;
            }
            //// (a call with no operation reading a held vector: named in the report)
            if (ac::reports() && ac::state_of_this_thread().inside == 0
                && ((ac::is_a_held_vector(p)) || ...)) ac::state_of_this_thread().reader = static_cast<int>(name);
            return false;
      } else {
#ifdef NICOSTAN_A4_FUSED
            if constexpr (name == ::nico::chunked_var::call::of_ordered_logistic_lpmf && sizeof...(P) == 3
                          && std::is_same<Plain, stan::math::var>::value) {
                  if (!ac::stan_calls_chunking_only() && ac::state_of_this_thread().inside == 0
                      && ac::evaluation_runs()) {
                        ac::operand o_ol[3];
                        int j_ol = 0;
                        bool bound_ol = true;
                        ((bound_ol = ac::bind_the_call_operand_with_mode<name>(
                              o_ol[j_ol],
                              p,
                              j_ol,
                              true) && bound_ol, j_ol++), ...);
                        if (bound_ol) {
                              const long R_ol = ac::rows_of_the_cut(o_ol, 3);
                              ac::operand x_op;
                              ac::operand a_op;
                              ac::operand b_op;
                              if (ac::rows_are_cut(R_ol)
                                  && ac::unpack_glm_predictor(o_ol[1], R_ol, x_op, a_op, b_op, false)
                                  && ac::is_one(a_op)
                                  && o_ol[2].rows >= 1 && (ac::is_one(o_ol[0]) || o_ol[0].rows == R_ol)) {
                                    ac::operand g_ol[4] = {o_ol[0], x_op, b_op, o_ol[2]};
                                    if (ac::kernel_of<::nico::chunked_var::call::of_ordered_logistic_glm_lpmf>::template takes<Plain>(g_ol, 4)) {
                                          return true;
                                    }
                              }
                        }
                  }
            }
#endif
            //// (a density run by Stan's own function chunk by chunk: its result a var, its arguments of the
            ////  kinds that function is given on the rows of a chunk)
            if constexpr (ac::kernel_runs_stans_own_body<name>::value) {
                  if constexpr (ac::stan_glm_falls_back_to_own_body<name>::value) {
                        if constexpr (!std::is_same<Plain, stan::math::var>::value) return false;
                  } else if constexpr (std::is_base_of<ac::kernel_of_a_density_by_stans_own_body,
                                                       ac::kernel_of<name>>::value
                                       || ac::broadcast_vector_operand_index(name) >= 0) {
                        if constexpr (!(std::is_same<Plain, stan::math::var>::value
                                        && (ac::argument_of_stans_own_call_is_known<std::decay_t<P>>::value
                                            && ...))) {
                              return false;
                        }
                  } else {
                        if constexpr (!(ac::is_a_1d_var_container<Plain>::value
                                        && (ac::argument_of_a_pointwise_call_is_known<std::decay_t<P>>::value
                                            && ...))) {
                              return false;
                        }
                  }
            } else if constexpr (ac::stan_density_falls_back_to_own_body<name>::value) {
                  if (ac::stan_formulas_fall_back_to_own_body()) {
                        if constexpr (!(std::is_same<Plain, stan::math::var>::value
                                        && (ac::argument_of_stans_own_call_is_known<std::decay_t<P>>::value
                                            && ...))) {
                              return false;
                        }
                  }
            } else if constexpr (ac::stan_pointwise_falls_back_to_own_body<name>::value) {
                  if (ac::stan_formulas_fall_back_to_own_body()) {
                        if constexpr (!(ac::is_a_1d_var_container<Plain>::value
                                        && (ac::argument_of_a_pointwise_call_is_known<std::decay_t<P>>::value
                                            && ...))) {
                              return false;
                        }
                  }
            }
            if (ac::state_of_this_thread().inside > 0 || !ac::evaluation_runs()) {
                  if (ac::reports() && ((ac::is_a_held_vector(p)) || ...)) {
                        std::fprintf(stderr, "NOT TAKEN %s: inside %d, evaluation runs %d\n",
                                     names_of_the_calls[static_cast<int>(name)],
            ac::state_of_this_thread().inside,
                                     static_cast<int>(ac::evaluation_runs()));
                  }
                  return false;
            }
            ac::operand o[sizeof...(P)];
            int j = 0;
            bool bound = true;
            ((bound = ac::bind_the_call_operand_with_mode<name>(
                  o[j],
                  p,
                  j,
                  true) && bound, j++), ...);
            if constexpr ((name == ::nico::chunked_var::call::of_multiply || name == ::nico::chunked_var::call::of_nico_multiply) && sizeof...(P) == 2) {
                  if (bound) ac::read_the_vector_of_a_product_whole(o, false);
#ifdef NICOSTAN_A4_FUSED
            } else if constexpr (
                name == ::nico::chunked_var::call::of_nico_proportional_hazards_log_likelihood_with_a_piecewise_linear_baseline_hazard_on_a_grid
                && sizeof...(P) == 7) {
                  if (bound) ac::read_the_vectors_of_proportional_hazards_whole(o, false);
            } else if constexpr (
                (name == ::nico::chunked_var::call::of_nico_bernoulli_logit_glm_with_a_tensor_product_basis_lpmf
                 || name == ::nico::chunked_var::call::of_nico_bernoulli_probit_glm_with_a_tensor_product_basis_lpmf)
                && sizeof...(P) == 7) {
                  if (bound) ac::read_the_small_tensor_product_operands_whole(o, false);
            } else if constexpr (
                name == ::nico::chunked_var::call::of_nico_dot_product_exp_of_affine_predictor_by_column && sizeof...(P) == 6) {
                  if (bound) ac::read_the_small_dot_exp_operands_whole<false>(o, false);
            } else if constexpr (
                name == ::nico::chunked_var::call::of_nico_dot_product_exp_of_affine_predictor_at_quadrature_nodes_by_column
                && sizeof...(P) == 8) {
                  if (bound) ac::read_the_small_dot_exp_operands_whole<true>(o, false);
#endif
            } else if constexpr (name == ::nico::chunked_var::call::of_nico_ordered_logistic_lpmf && sizeof...(P) == 3) {
                  if (bound) ac::read_the_small_ordered_logistic_cuts_whole(o, false);
            } else if constexpr (ac::broadcast_vector_operand_index(name) >= 0) {
                  constexpr int bidx = ac::broadcast_vector_operand_index(name);
                  if (bound && bidx < static_cast<int>(sizeof...(P))) {
                        ac::small_vector_unwrap(o[bidx], false);
                  }
            } else if constexpr (ac::stan_glm_falls_back_to_own_body<name>::value) {
                  if (bound && (ac::stan_formulas_fall_back_to_own_body()
                                || name == ::nico::chunked_var::call::of_neg_binomial_2_log_glm_lpmf
                                || name == ::nico::chunked_var::call::of_binomial_logit_glm_lpmf)) {
                        if constexpr (name == ::nico::chunked_var::call::of_ordered_logistic_glm_lpmf) {
                              if constexpr (sizeof...(P) == 4) {
                                    ac::small_vector_unwrap(o[2], false);
                                    ac::small_vector_unwrap(o[3], false);
                              }
                        } else if constexpr (name == ::nico::chunked_var::call::of_binomial_logit_glm_lpmf) {
                              if constexpr (sizeof...(P) == 5) {
                                    ac::small_vector_unwrap(o[4], false);
                              }
                        } else if constexpr (sizeof...(P) >= 4) {
                              ac::small_vector_unwrap(o[3], false);
                        }
                  }
            }
            long R = bound ? ac::rows_of_the_call<name>(o, static_cast<int>(sizeof...(P))) : 0;
            if (R > 0 && !ac::bigger_than_min_of_50_and_chunk_size(R)) {
                  bool any_held_op = false;
                  for (int q = 0; q < static_cast<int>(sizeof...(P)); q++) {
                        if (o[q].kind == ac::held_operation || o[q].kind == ac::cut_numbers_with_adjoints) {
                              any_held_op = true;
                              break;
                        }
                  }
                  if (!any_held_op) return false;
            }
            if (R != 0) {
                  ac::small_columns_of_the_rows_of_the_call<name>(o, static_cast<int>(sizeof...(P)), R);
            }
            if constexpr (std::is_same<Plain, stan::math::var>::value
                          && name != ::nico::chunked_var::call::of_nico_student_t_id_glm_lpdf
                          && name != ::nico::chunked_var::call::of_nico_normal_id_glm_lpdf
                          && name != ::nico::chunked_var::call::of_nico_weibull_log_glm_lpdf
                          && name != ::nico::chunked_var::call::of_nico_weibull_log_glm_lccdf
                          && name != ::nico::chunked_var::call::of_ordered_logistic_glm_lpmf
                          && name != ::nico::chunked_var::call::of_nico_ordered_logistic_glm_lpmf
                          && name != ::nico::chunked_var::call::of_poisson_log_glm_lpmf
                          && name != ::nico::chunked_var::call::of_bernoulli_logit_glm_lpmf
                          && name != ::nico::chunked_var::call::of_nico_poisson_log_glm_lpmf
                          && name != ::nico::chunked_var::call::of_nico_bernoulli_logit_glm_lpmf
                          && name != ::nico::chunked_var::call::of_normal_id_glm_lpdf
                          && name != ::nico::chunked_var::call::of_neg_binomial_2_log_glm_lpmf
                          && name != ::nico::chunked_var::call::of_binomial_logit_glm_lpmf
                          && name != ::nico::chunked_var::call::of_categorical_lpmf
                          && name != ::nico::chunked_var::call::of_categorical_logit_lpmf
                          && name != ::nico::chunked_var::call::of_ordered_logistic_lpmf
                          && name != ::nico::chunked_var::call::of_ordered_probit_lpmf
                          && name != ::nico::chunked_var::call::of_nico_bernoulli_logit_glm_with_coefficients_by_group_lpmf
#ifdef NICOSTAN_A4_FUSED
                          && name != ::nico::chunked_var::call::of_nico_proportional_hazards_log_likelihood_with_a_piecewise_linear_baseline_hazard_on_a_grid
                          && name != ::nico::chunked_var::call::of_nico_bernoulli_logit_glm_with_a_tensor_product_basis_lpmf
                          && name != ::nico::chunked_var::call::of_nico_bernoulli_probit_glm_with_a_tensor_product_basis_lpmf
                          && name != ::nico::chunked_var::call::of_nico_dot_product_exp_of_affine_predictor_by_column
                          && name != ::nico::chunked_var::call::of_nico_dot_product_exp_of_affine_predictor_at_quadrature_nodes_by_column
#endif
                          && name != ::nico::chunked_var::call::of_nico_ordered_logistic_lpmf) {
                  if (bound && R == 0
                      && (!ac::stan_formulas_fall_back_to_own_body()
                          || !ac::stan_density_falls_back_to_own_body<name>::value)
                      && ac::columns_of_one_piece_can_wait(
                          o,
                          static_cast<int>(sizeof...(P)))) {
                        bool any_held_one_piece = false;
                        for (int q = 0; q < static_cast<int>(sizeof...(P)); q++) {
                              if (o[q].kind == ac::held_operation
                                  || o[q].kind == ac::cut_numbers_with_adjoints) {
                                    any_held_one_piece = true;
                                    break;
                              }
                        }
                        if (any_held_one_piece) {
                              R = ac::rows_of_one_piece(
                                  o,
                                  static_cast<int>(sizeof...(P)));
                        }
                  }
            }
            if (R != 0) {
                  if constexpr (ac::stan_density_falls_back_to_own_body<name>::value) {
                        if (!ac::stan_formulas_fall_back_to_own_body()
                            && ac::kernel_of<name>::template takes<Plain>(
                                o,
                                static_cast<int>(sizeof...(P)))) {
                              return true;
                        }
                        if constexpr (std::is_same<Plain, stan::math::var>::value
                                      && (ac::argument_of_stans_own_call_is_known<std::decay_t<P>>::value
                                          && ...)) {
                              if (ac::kernel_of_a_density_by_stans_own_body::template takes<Plain>(
                                      o,
                                      static_cast<int>(sizeof...(P)))) {
                                    return true;
                              }
                        }
                  } else if constexpr (ac::stan_glm_falls_back_to_own_body<name>::value) {
                        if (!ac::stan_formulas_fall_back_to_own_body()
                            && name != ::nico::chunked_var::call::of_neg_binomial_2_log_glm_lpmf
                            && name != ::nico::chunked_var::call::of_binomial_logit_glm_lpmf
                            && ac::kernel_of<name>::template takes<Plain>(
                                o,
                                static_cast<int>(sizeof...(P)))) {
                              return true;
                        }
                        if (ac::closing_glm_by_stans_own_body_takes<Plain, name, P...>(
                                o,
                                static_cast<int>(sizeof...(P)))) {
                              return true;
                        }
                  } else if constexpr (ac::stan_pointwise_falls_back_to_own_body<name>::value) {
                        if (ac::stan_calls_chunking_only()) {
                              if (ac::kernel_of_a_pointwise_function_by_stans_own_body::template takes<Plain>(
                                      o, static_cast<int>(sizeof...(P)))) {
                                    return true;
                              }
                        } else if (ac::kernel_of<name>::template takes<Plain>(
                                       o, static_cast<int>(sizeof...(P)))) {
                              return true;
                        }
                  } else if (ac::kernel_of<name>::template takes<Plain>(o, static_cast<int>(sizeof...(P)))) {
                        return true;
                  }
            }
            if (bound) report_a_call_not_taken<name>(o, static_cast<int>(sizeof...(P)));
            if (ac::reports() && ((ac::is_a_held_vector(p))
            || ...)) ac::state_of_this_thread().reader = static_cast<int>(name);
            return false;
      }

}

//// (a call whose every row is Stan's own call on that row of its column operands: made at the rows read only)
template <typename T>
using argument_is_a_column_or_one = ::nico::auto_chunking::argument_is_a_column_or_one<std::decay_t<T>>;
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_made_at_rows
    : std::integral_constant<bool, ::nico::auto_chunking::is_a_column_of_var<Plain>::value
                                       && (argument_is_a_column_or_one<P>::value && ...)
                                       && ((sizeof...(P) == 1 && kernel_is_pointwise_of_one<name>::value)
                                           || (sizeof...(P) == 2
                                               && (name == ::nico::chunked_var::call::of_add || name == ::nico::chunked_var::call::of_subtract
                                                   || name == ::nico::chunked_var::call::of_elt_multiply || name == ::nico::chunked_var::call::of_multiply
                                                   || name == ::nico::chunked_var::call::of_nico_multiply || name == ::nico::chunked_var::call::of_elt_divide
                                                   || name == ::nico::chunked_var::call::of_divide || name == ::nico::chunked_var::call::of_fmin
                                                   || name == ::nico::chunked_var::call::of_fmax || name == ::nico::chunked_var::call::of_log_sum_exp
                                                   || name == ::nico::chunked_var::call::of_nico_log_sum_exp)))> {};

#ifdef NICOSTAN_A4_FUSED
template <typename Plain, ::nico::chunked_var::call fused_name, bool propto>
inline stan::math::var take_autofused_glm_closing(const ::nico::auto_chunking::operand* glm_ops,
                                                  const int n_ops) {

      namespace ac = ::nico::auto_chunking;
      const long k = ac::next_operation();
      ac::operation& op = ac::state_of_this_thread().pool[k];
      op.name = static_cast<int>(fused_name);
      op.propto = propto;
      op.reads_the_nuisance_block = false;
      op.gathers = false;
      op.source = 0;
      op.source_rows_of = nullptr;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.n_operands = n_ops;
      for (int j = 0; j < n_ops; j++) op.operands[j] = glm_ops[j];
      op.R = ac::rows_of_the_call<fused_name>(op.operands, n_ops);
      op.one_piece = op.R == 0 || !ac::rows_are_cut(op.R);
      if (op.R == 0) op.R = ac::rows_of_one_piece(op.operands, n_ops);
      op.whole = nullptr;
      op.part = nullptr;
      const long small_rows = ac::kernel_of<fused_name>::choose(op);
#ifdef NICOSTAN_A4_FUSED
      constexpr bool a_fused_glm_of_the_a4_cell = fused_name == ::nico::chunked_var::call::of_nico_student_t_id_glm_lpdf
          || fused_name == ::nico::chunked_var::call::of_nico_weibull_log_glm_lpdf
          || fused_name == ::nico::chunked_var::call::of_nico_weibull_log_glm_lccdf;
#else
      constexpr bool a_fused_glm_of_the_a4_cell = false;
#endif
      long numeric_work_rows = 0;
#ifdef NICOSTAN_A4_FUSED
      if constexpr (a_fused_glm_of_the_a4_cell) {
            const long numeric_block
                = ::nico::chunked_var::kernel_nico_fused_glm<true, false>::workspace_rows();
            const long rows = std::max(
                std::max(ac::chunk_size_of(op.R), ac::most_rows_of_a_chunk_of_any_length()),
                numeric_block);
            numeric_work_rows = ((rows + 7) / 8) * 8;
      }
#endif
      ac::size_the_workspace(op, small_rows, numeric_work_rows);
      if constexpr (a_fused_glm_of_the_a4_cell || fused_name == ::nico::chunked_var::call::of_ordered_logistic_glm_lpmf) {
            ac::kernel_of<fused_name>::prepare(op);
      }
      //// (a Poisson closing made here is made of Stan's poisson_log_lpmf over alpha + X * beta: for a y of one
      ////  number that function takes lgamma(y + 1) off once a ROW, Stan's poisson_log_glm_lpmf once in all. The
      ////  kernel serves both and tells them apart by count, which no closing of a GLM uses otherwise and a new
      ////  operation has at 0: 1 = made of the density)
      if constexpr (fused_name == ::nico::chunked_var::call::of_poisson_log_glm_lpmf) op.count = 1;
      const double seed = ::nico::auto_chunking::seed_of_the_last_gradient(op);
      return ac::value_of_a_closing(k, seed);

}
#endif
#ifdef NICOSTAN_A4_FUSED
template <typename Plain, typename Kernel, ::nico::chunked_var::call call_name, bool propto>
inline stan::math::var take_autofused_glm_struct(const ::nico::auto_chunking::operand* glm_ops,
                                                  const int n_ops) {

      namespace ac = ::nico::auto_chunking;
      const long k = ac::next_operation();
      ac::operation& op = ac::state_of_this_thread().pool[k];
      op.name = static_cast<int>(call_name);
      op.propto = propto;
      op.reads_the_nuisance_block = false;
      op.gathers = false;
      op.source = 0;
      op.source_rows_of = nullptr;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.n_operands = n_ops;
      for (int j = 0; j < n_ops; j++) op.operands[j] = glm_ops[j];
      op.R = ac::rows_are_cut(op.operands[1].rows) ? op.operands[1].rows : 0;
      op.one_piece = op.R == 0 || !ac::rows_are_cut(op.R);
      if (op.R == 0) op.R = ac::rows_of_one_piece(op.operands, n_ops);
      op.whole = nullptr;
      op.part = nullptr;
      const long small_rows = Kernel::choose(op);
      ac::size_the_workspace(op, small_rows, 0);
      Kernel::prepare(op);
      const double seed = ::nico::auto_chunking::seed_of_the_last_gradient(op);
      return ac::value_of_a_closing(k, seed);

}
#endif
template <bool maximum>
struct row_slice_std_extremum {

      static void forward(::nico::auto_chunking::operation& op,
                          const long b,
                          const long n) {

            namespace ac = ::nico::auto_chunking;
            ac::with_the_operands<2>(op, b, n, true, [&](const auto& x, const auto& z) {
                  for (long i = 0; i < n; i++) {
                        const double xi = x.coeff(i);
                        const double zi = z.coeff(i);
                        op.values.coeffRef(i) = (maximum ? (xi < zi) : (zi < xi)) ? zi : xi;
                  }
            });

      }
      static void reverse(::nico::auto_chunking::operation& op,
                          const long b,
                          const long n) {

            namespace ac = ::nico::auto_chunking;
            const bool first = ac::adjoints_go_to(op, 0);
            const bool second = ac::adjoints_go_to(op, 1);
            if (!first && !second) return;
            ac::with_the_operands<2>(op, b, n, false, [&](const auto& x, const auto& z) {
                  for (long i = 0; i < n; i++) {
                        const double a = op.adjoints.coeff(i);
                        const double xi = x.coeff(i);
                        const double zi = z.coeff(i);
                        const bool take_second = maximum ? (xi < zi) : (zi < xi);
                        op.scratch.coeffRef(i, 0) = take_second ? 0.0 : a;
                        op.scratch.coeffRef(i, 1) = take_second ? a : 0.0;
                  }
                  if (first) {
                        ac::add_into_the_operand(op, 0, b, n, ac::column_t(op.scratch.col(0).data(), n));
                  }
                  if (second) {
                        ac::add_into_the_operand(op, 1, b, n, ac::column_t(op.scratch.col(1).data(), n));
                  }
            });

      }
      static const stan::math::var* replay_at_rows(::nico::auto_chunking::operation& op,
                                                   const long* rows,
                                                   const long n) {

            namespace ac = ::nico::auto_chunking;
            ac::inside_the_engine inside;
            const stan::math::var* v[2] = {nullptr, nullptr};
            stan::math::var one[2];
            for (int j = 0; j < 2; j++) {
                  if (ac::is_one(op.operands[j])) {
                        one[j] = ac::var_of_the_replay(op.operands[j], nullptr, 0);
                  } else {
                        v[j] = ac::vars_at_rows(op.operands[j], rows, n);
                  }
            }
            stan::math::var* out = ac::vars_kept_for_a_read(n);
            for (long i = 0; i < n; i++) {
                  const stan::math::var va = v[0] == nullptr ? one[0] : v[0][i];
                  const stan::math::var vz = v[1] == nullptr ? one[1] : v[1][i];
                  out[i] = (maximum ? (va < vz) : (vz < va)) ? vz : va;
            }
            return out;

      }
      static const stan::math::var* replay(::nico::auto_chunking::operation& op) {

            return replay_at_rows(op, nullptr, op.R);

      }
      static ::nico::auto_chunking::var_vector apply(const ::nico::auto_chunking::var_vector& a,
                                                     const ::nico::auto_chunking::var_vector& b) {

            namespace ac = ::nico::auto_chunking;
            ac::operand left;
            ac::operand right;
            (void)bind_a_row_operand(left, a);
            (void)bind_a_row_operand(right, b);
            const long rows = ac::is_one(left) ? right.rows : left.rows;
            const long k = ac::connect_two_operands(left, right, rows, false);
            ac::operation& op = ac::state_of_this_thread().pool[k];
            op.name = static_cast<int>(maximum ? ::nico::chunked_var::call::of_max : ::nico::chunked_var::call::of_min);
            op.forward = &forward;
            op.reverse = &reverse;
            op.replay = &replay;
            op.replay_at_rows = &replay_at_rows;
            op.replay_at_rows_of = &replay;
            ac::operand source;
            source.kind = ac::held_operation;
            source.rows = rows;
            source.operation = k;
            ac::var_vector result;
            ac::hold_a_vector(result, source, rows);
            return result;

      }

};
//// (the var elements of an operand, whatever its shape: a var matrix, an Eigen matrix or expression of vars, a
////  std::vector of any of them, nested; 0 for an operand that holds no var)
template <typename Arg>
inline long b03_cut_length_of_arg(const Arg& a) {
      using D = std::decay_t<Arg>;
      if constexpr (!std::is_same<stan::scalar_type_t<D>, stan::math::var>::value) {
            return 0;
      } else if constexpr (::nico::chunked_var::every_call_is_a_var_matrix<D>::value || stan::is_eigen<D>::value) {
            return static_cast<long>(a.rows()) * static_cast<long>(a.cols());
      } else if constexpr (stan::is_std_vector<D>::value) {
            if constexpr (std::is_same<D, std::vector<stan::math::var>>::value) {
                  return static_cast<long>(a.size());
            } else {
                  long elements = 0;
                  for (const auto& element : a) {
                        elements += b03_cut_length_of_arg(element);
                  }
                  return elements;
            }
      } else {
            return 1;
      }
}
//// (the elements of an operand of any scalar type: 1 for a number or a var)
template <typename Arg>
inline long b03_elements_of_any_arg(const Arg& a) {
      using D = std::decay_t<Arg>;
      if constexpr (::nico::chunked_var::every_call_is_a_var_matrix<D>::value || stan::is_eigen<D>::value) {
            return static_cast<long>(a.rows()) * static_cast<long>(a.cols());
      } else if constexpr (stan::is_std_vector<D>::value) {
            long elements = 0;
            for (const auto& element : a) {
                  elements += b03_elements_of_any_arg(element);
            }
            return elements;
      } else {
            return 1;
      }
}
//// (an integer operand of a call: its value, the length it asks for; 0 for any other operand)
template <typename Arg>
inline long b03_length_asked_by_arg(const Arg& a) {
      if constexpr (std::is_integral<std::decay_t<Arg>>::value) {
            return static_cast<long>(a);
      } else {
            return 0;
      }
}
//// (the product of the integer operands after the first: the lengths rep_array asks for)
template <typename Tuple, std::size_t... J>
inline long b03_product_of_the_lengths_asked(const Tuple& operands,
                                             const std::index_sequence<J...>&) {
      long product = 1;
      ((product *= b03_length_asked_by_arg(std::get<J + 1>(operands))), ...);
      return product;
}
//// (the elements of the result where the call's own shape gives them before its body runs: rep_*, append_*,
////  diag_matrix and the products; 0 where it does not)
template <::nico::chunked_var::call name, typename... P>
inline long b03_elements_of_the_result(const P&... p) {
      namespace cv = ::nico::chunked_var;
      const auto operands = std::forward_as_tuple(p...);
      constexpr std::size_t count = sizeof...(P);
      if constexpr ((name == cv::call::of_rep_vector || name == cv::call::of_rep_row_vector) && count == 2) {
            return b03_length_asked_by_arg(std::get<1>(operands));
      } else if constexpr (name == cv::call::of_rep_matrix && count == 3) {
            return b03_length_asked_by_arg(std::get<1>(operands)) * b03_length_asked_by_arg(std::get<2>(operands));
      } else if constexpr (name == cv::call::of_rep_matrix && count == 2) {
            return b03_elements_of_any_arg(std::get<0>(operands)) * b03_length_asked_by_arg(std::get<1>(operands));
      } else if constexpr (name == cv::call::of_rep_array && count >= 2) {
            return b03_elements_of_any_arg(std::get<0>(operands))
                   * b03_product_of_the_lengths_asked(operands, std::make_index_sequence<count - 1>());
      } else if constexpr ((name == cv::call::of_append_row || name == cv::call::of_append_col
                            || name == cv::call::of_append_array) && count == 2) {
            return b03_elements_of_any_arg(std::get<0>(operands)) + b03_elements_of_any_arg(std::get<1>(operands));
      } else if constexpr (name == cv::call::of_diag_matrix && count == 1) {
            const long n = b03_elements_of_any_arg(std::get<0>(operands));
            return n * n;
      } else if constexpr (name == cv::call::of_multiply && count == 2) {
            using A = std::decay_t<std::tuple_element_t<0, std::tuple<P...>>>;
            using B = std::decay_t<std::tuple_element_t<1, std::tuple<P...>>>;
            if constexpr ((stan::is_eigen<A>::value || cv::every_call_is_a_var_matrix<A>::value)
                          && (stan::is_eigen<B>::value || cv::every_call_is_a_var_matrix<B>::value)) {
                  return static_cast<long>(std::get<0>(operands).rows()) * static_cast<long>(std::get<1>(operands).cols());
            } else {
                  return 0;
            }
      } else if constexpr (name == cv::call::of_tcrossprod && count == 1) {
            const long r = static_cast<long>(std::get<0>(operands).rows());
            return r * r;
      } else if constexpr (name == cv::call::of_crossprod && count == 1) {
            const long c = static_cast<long>(std::get<0>(operands).cols());
            return c * c;
      } else {
            return 0;
      }
}
template <::nico::chunked_var::call name, typename... P>
inline void b03_reject_unchunked_call_if_cut(const P&... p) {
      namespace ac = ::nico::auto_chunking;
      if (!ac::chunking_is_on() || !ac::evaluation_runs() || ac::state_of_this_thread().inside != 0) return;
      long most_elements = b03_elements_of_the_result<name>(p...);
      (([&](const long elements) { if (elements > most_elements) most_elements = elements; }(b03_cut_length_of_arg(p))), ...);
      if (ac::bigger_than_min_of_50_and_chunk_size(most_elements)) {
            ac::never_run_unchunked(::nico::chunked_var::names_of_the_calls[static_cast<int>(name)], most_elements);
      }
}

//// -------------------------------------------------------------------------------------
//// A reduction of vars already on the tape (an array or a vector of vars filled before the call, no operation held
//// in it): stock's rev sum or rev log_sum_exp on the whole block, its copies in the store of the evaluation made
//// once and ONE node, whose reverse is stock's one line (sum_of_a_block_of_vars, log_sum_exp_of_a_block_of_vars)
template <typename V>
inline V sum_of_a_block_of_vars(const V* const vars,
                                const long elements);
template <typename V>
inline V log_sum_exp_of_a_block_of_vars(const V* const row,
                                        const long elements);
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct a_reduction_joins_its_chunks : std::false_type {};
template <::nico::chunked_var::call name, typename X>
struct a_reduction_joins_its_chunks<stan::math::var, name, X>
    : std::integral_constant<bool, (name == ::nico::chunked_var::call::of_sum
                                    || name == ::nico::chunked_var::call::of_log_sum_exp)
                                   && (std::is_same<std::decay_t<X>, std::vector<stan::math::var>>::value
                                       || std::is_same<std::decay_t<X>,
                                                       Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                                       || std::is_same<std::decay_t<X>,
                                                       Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value)> {};
template <typename X>
inline bool reduction_of_vars_on_the_tape_is_taken(const X& x) {

      namespace ac = ::nico::auto_chunking;
      using D = std::decay_t<X>;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) {
            return false;
      }
      const long elements = static_cast<long>(x.size());
      if (!ac::bigger_than_min_of_50_and_chunk_size(elements)) {
            return false;
      }
      if constexpr (std::is_same<D, std::vector<stan::math::var>>::value) {
            if (ac::is_a_held_array(x) || ac::is_a_nuisance_array(x)) {
                  return false;
            }
      } else if constexpr (std::is_same<D, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
            const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>& st
                = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(x);
            if (st.nico_holds_an_operation() || st.nico_waits() || st.nico_is_a_nuisance()) {
                  return false;
            }
      } else {
            const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>& st
                = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(x);
            if (st.nico_holds_an_operation() || st.nico_waits() || st.nico_is_a_nuisance_row()) {
                  return false;
            }
      }
      const stan::math::var* const first = x.data();
      if (ac::vec_collapse_has_probe_for(first, elements)) {
            return false;
      }
      for (long i = 0; i < elements; i++) {
            if ((first[i].vi_.raw() & ac::bit_of_a_handle) != 0) {
                  return false;
            }
      }
      return true;

}
template <::nico::chunked_var::call name, typename X>
inline stan::math::var reduction_of_vars_on_the_tape_taken(const X& x) {

      namespace ac = ::nico::auto_chunking;
      const long elements = static_cast<long>(x.size());
      const stan::math::var* const first = x.data();
      //// (stock's rev sum / rev log_sum_exp on one block of the storage made once)
      if constexpr (name == ::nico::chunked_var::call::of_sum) {
            return sum_of_a_block_of_vars(first, elements);
      } else {
            return log_sum_exp_of_a_block_of_vars(first, elements);
      }

}

//// -------------------------------------------------------------------------------------
//// poisson_binomial_lpmf / _lcdf / _lccdf, its theta of min(49, chunk_size) elements or more: stock's own
//// recurrence row (prim/fun/poisson_binomial_log_probs.hpp 34-49) carried across the chunks of theta, each chunk
//// at most 48 trials (a multiple of 4 under chunk_size), i the index of the trial over the whole theta; every value is stock's
//// expression made in stock's order
template <typename T>
struct poisson_binomial_theta_is_a_vector_of_vars
    : std::integral_constant<bool, std::is_same<std::decay_t<T>,
                                                Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                                   || std::is_same<std::decay_t<T>,
                                                   Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value> {};
template <typename T>
struct poisson_binomial_theta_of_the_call : poisson_binomial_theta_is_a_vector_of_vars<T> {};
template <typename T>
struct poisson_binomial_theta_of_the_call<std::vector<T>> : poisson_binomial_theta_is_a_vector_of_vars<T> {};
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct a_poisson_binomial_carries_its_row : std::false_type {};
template <::nico::chunked_var::call name, typename Y, typename Theta>
struct a_poisson_binomial_carries_its_row<stan::math::var, name, Y, Theta>
    : std::integral_constant<bool, (name == ::nico::chunked_var::call::of_poisson_binomial_lpmf
                                    || name == ::nico::chunked_var::call::of_poisson_binomial_lcdf
                                    || name == ::nico::chunked_var::call::of_poisson_binomial_lccdf)
                                   && (std::is_same<std::decay_t<Y>, int>::value
                                       || std::is_same<std::decay_t<Y>, std::vector<int>>::value)
                                   && poisson_binomial_theta_of_the_call<std::decay_t<Theta>>::value> {};
template <typename Y, typename Theta>
inline bool poisson_binomial_row_is_carried(const Y&,
                                            const Theta& theta) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) {
            return false;
      }
      return ac::bigger_than_min_of_50_and_chunk_size(b03_cut_length_of_arg(theta));

}
//// (the row of one theta after all its trials: stock's three lines for each trial, chunk by chunk; the row of the
////  last trial is left in row_of_trial_i)
template <typename V>
inline void poisson_binomial_row_carried(const char* const function,
                                         const int y,
                                         const V& theta,
                                         stan::math::var*& row_of_trial_i,
                                         stan::math::var*& row_of_trial_i_plus_1,
                                         const long trials_of_a_chunk,
                                         stan::math::var* const theta_of_the_chunk,
                                         double* const values_of_the_chunk,
                                         stan::math::var* const log_theta,
                                         stan::math::var* const log1m_theta) {

      namespace ac = ::nico::auto_chunking;
      const long size_theta = static_cast<long>(theta.size());
      //// (the four rooms of trials_of_a_chunk numbers, taken once by the caller from the storage made once)
      //// (alpha[i, j] = log prob of j successes in first i trials)
      row_of_trial_i[0] = 0.0;
      for (long b = 0; b < size_theta; b += trials_of_a_chunk) {
            const long trials_of_this_chunk = std::min(trials_of_a_chunk, size_theta - b);
            for (long k = 0; k < trials_of_this_chunk; k++) {
                  new (&theta_of_the_chunk[k]) stan::math::var(ac::element_of_a_held_vector(theta,
                                                                                            static_cast<Eigen::Index>(b + k)));
            }
            for (long k = 0; k < trials_of_this_chunk; k++) {
                  values_of_the_chunk[k] = theta_of_the_chunk[k].val();
            }
            const Eigen::Map<const Eigen::Matrix<double, -1, 1>> values_of_theta(values_of_the_chunk,
                                                                                 trials_of_this_chunk);
            const ac::inside_the_engine inside;
            //// (stock's checks of the values, on the chunk's values)
            stan::math::check_finite(function, "Probability parameters", values_of_theta);
            stan::math::check_bounded(function, "Probability parameters", values_of_theta, 0.0, 1.0);
            //// (stock's log(theta) and log1m(theta), element by element as Stan's vectorised forms apply them, all
            ////  the chunk's log before its log1m)
            for (long k = 0; k < trials_of_this_chunk; k++) {
                  new (&log_theta[k]) stan::math::var(stan::math::log(theta_of_the_chunk[k]));
            }
            for (long k = 0; k < trials_of_this_chunk; k++) {
                  new (&log1m_theta[k]) stan::math::var(stan::math::log1m(theta_of_the_chunk[k]));
            }
            for (long k = 0; k < trials_of_this_chunk; k++) {
                  const int i = static_cast<int>(b + k);
                  //// (no success in i trials)
                  row_of_trial_i_plus_1[0] = row_of_trial_i[0] + log1m_theta[k];
                  //// (0 < j < i successes in i trials)
                  for (int j = 0; j < std::min(y, i); j++) {
                        row_of_trial_i_plus_1[j + 1] = stan::math::log_sum_exp(row_of_trial_i[j] + log_theta[k],
                                                                               row_of_trial_i[j + 1] + log1m_theta[k]);
                  }
                  //// (i successes in i trials)
                  if (i < y) {
                        row_of_trial_i_plus_1[i + 1] = row_of_trial_i[i] + log_theta[k];
                  }
                  std::swap(row_of_trial_i, row_of_trial_i_plus_1);
            }
      }

}
//// (a var with its own node: a handle (a row of an operation, or a value of the ring) made a var first, as the
////  engine's own calls make it before Stan's adjoint lines touch it; any other var as it is)
inline stan::math::var a_var_with_its_own_node(const stan::math::var& x) {

      const std::uintptr_t bits = x.vi_.raw();
      if ((bits & ::nico::auto_chunking::bit_of_a_handle) != 0) {
            return stan::math::var(::nico::auto_chunking::vari_of_the_bits(bits));
      }
      return x;

}
//// (stock's rev log_sum_exp of a vector of vars (rev/fun/log_sum_exp.hpp), its copies of the vars and of their values
////  in blocks of the storage made once: the value Stan's own log_sum_exp of the values, and in the reverse pass
////  stock's own line, each var's adjoint plus the result's adjoint times exp(its value minus the result))
template <typename V>
struct log_sum_exp_of_vars_in_the_storage_made_once final : public stan::math::vari {

      V* vars_of_the_row;
      const double* values_of_the_row;
      long elements;
      log_sum_exp_of_vars_in_the_storage_made_once(const double value,
                                                   V* vars,
                                                   const double* values,
                                                   const long n)
          : stan::math::vari(value), vars_of_the_row(vars), values_of_the_row(values), elements(n) {}
      void chain() final {

            Eigen::Map<Eigen::Matrix<V, -1, 1>> arena_v(vars_of_the_row, elements);
            const Eigen::Map<const Eigen::Matrix<double, -1, 1>> arena_v_val(values_of_the_row, elements);
            arena_v.adj() += this->adj_ * (arena_v_val.array() - this->val_).exp().matrix();

      }

};
//// (log_sum_exp of a block of vars: Stan's own log_sum_exp on it at fewer than min(49, chunk_size) elements, else stock's
////  rev log_sum_exp with its copies in the storage made once)
template <typename V>
inline V log_sum_exp_of_a_block_of_vars(const V* const row,
                                        const long elements) {

      namespace ac = ::nico::auto_chunking;
      if (!ac::bigger_than_min_of_50_and_chunk_size(elements)) {
            const Eigen::Map<const Eigen::Matrix<V, -1, 1>> last_row(row, elements);
            const ac::inside_the_engine inside;
            return stan::math::log_sum_exp(last_row);
      }
      //// (cut PB1: read only by the node made in this call, so a number of the evaluation,
      ////  given back with a loop chunk's window, not the engine holder's, which grows with the iterations)
      V* const arena_v = reinterpret_cast<V*>(ac::numbers_of_the_evaluation(elements));
      //// (cut PB1: read only by the node made in this call, so a number of the evaluation)
      double* const arena_v_val = ac::numbers_of_the_evaluation(elements);
      for (long j = 0; j < elements; j++) {
            new (&arena_v[j]) V(a_var_with_its_own_node(row[j]));
            arena_v_val[j] = row[j].val();
      }
      const double value = stan::math::log_sum_exp(Eigen::Map<const Eigen::Matrix<double, -1, 1>>(arena_v_val, elements));
      return V(new log_sum_exp_of_vars_in_the_storage_made_once<V>(value, arena_v, arena_v_val, elements));

}
//// (log_sum_exp of the last row of poisson_binomial, y + 1 vars)
template <typename V>
inline V poisson_binomial_log_sum_exp_of_the_row(const V* const row,
                                                 const int y) {

      return log_sum_exp_of_a_block_of_vars(row, static_cast<long>(y) + 1);

}
//// (stock's scalar_seq_view of y and vector_seq_view of theta: element i of an array, else the one value)
template <typename Y>
inline int poisson_binomial_y_of(const Y& y,
                                 const size_t i) {

      if constexpr (std::is_same<std::decay_t<Y>, std::vector<int>>::value) {
            return y[i];
      } else {
            return y;
      }

}
template <typename Theta>
inline const auto& poisson_binomial_theta_of(const Theta& theta,
                                             const size_t i) {

      if constexpr (stan::is_std_vector<std::decay_t<Theta>>::value) {
            return theta[i];
      } else {
            return theta;
      }

}
template <::nico::chunked_var::call name, typename Y, typename Theta>
inline stan::math::var poisson_binomial_row_carried_taken(const Y& y,
                                                          const Theta& theta) {

      namespace ac = ::nico::auto_chunking;
      namespace cv = ::nico::chunked_var;
      using stan::math::check_bounded;
      using stan::math::check_consistent_sizes;
      const char* const function = name == cv::call::of_poisson_binomial_lpmf  ? "poisson_binomial_lpmf"
                                   : name == cv::call::of_poisson_binomial_lcdf ? "poisson_binomial_lcdf"
                                                                                : "poisson_binomial_lccdf";
      //// (stock's checks of the sizes, before any value)
      const auto size_theta = stan::math::size_mvt(theta);
      if (size_theta > 1) {
            check_consistent_sizes(function, "Successes variables", y, "Probability parameters", theta);
      }
      const auto max_sz = std::max(stan::math::size(y), size_theta);
      for (size_t i = 0; i < max_sz; i++) {
            check_bounded(function,
                          "Successes variable",
                          poisson_binomial_y_of(y, i),
                          0,
                          poisson_binomial_theta_of(theta, i).size());
      }
      //// (the two rows, of the largest y + 1 of the call: two blocks of the storage made once at every size; the same
      ////  two rows for every theta of the call)
      static_assert(sizeof(stan::math::var) == sizeof(double), "a var fits in one number of the storage made once");
      long elements_of_a_row = 0;
      for (size_t i = 0; i < max_sz; i++) {
            elements_of_a_row = std::max(elements_of_a_row, static_cast<long>(poisson_binomial_y_of(y, i)) + 1);
      }
      stan::math::var* const first_row = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(elements_of_a_row));
      stan::math::var* const second_row = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(elements_of_a_row));
      for (long j = 0; j < elements_of_a_row; j++) {
            new (&first_row[j]) stan::math::var();
            new (&second_row[j]) stan::math::var();
      }
      //// (the four rooms of a chunk of trials, at most 48 trials a multiple of 4 under chunk_size, from the storage made
      ////  once, the same four for every theta of the call)
      const long trials_of_a_chunk = std::max(1L, std::min(48L, 4L * ((ac::chunk_size_of_the_model() - 1L) / 4L)));
      stan::math::var* const theta_of_the_chunk = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(trials_of_a_chunk));
      double* const values_of_the_chunk = ac::numbers_of_the_evaluation(trials_of_a_chunk);
      stan::math::var* const log_theta = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(trials_of_a_chunk));
      stan::math::var* const log1m_theta = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(trials_of_a_chunk));
      stan::math::var total = 0.0;
      for (size_t i = 0; i < max_sz; i++) {
            const int y_i = poisson_binomial_y_of(y, i);
            const auto& theta_i = poisson_binomial_theta_of(theta, i);
            if (name == cv::call::of_poisson_binomial_lccdf && stan::math::size(theta_i) == 1) {
                  const stan::math::var theta_of_the_one_trial = ac::element_of_a_held_vector(theta_i, 0);
                  const double value_of_the_one_trial = theta_of_the_one_trial.val();
                  const Eigen::Map<const Eigen::Matrix<double, -1, 1>> values_of_theta(&value_of_the_one_trial, 1);
                  const ac::inside_the_engine inside;
                  //// (stock's checks of the value)
                  stan::math::check_finite(function, "Probability parameters", values_of_theta);
                  stan::math::check_bounded(function, "Probability parameters", values_of_theta, 0.0, 1.0);
                  if (y_i == 0) {
                        total += stan::math::log(theta_of_the_one_trial);
                  } else {
                        total -= stan::math::INFTY;
                  }
                  continue;
            }
            stan::math::var* row_of_trial_i = first_row;
            stan::math::var* row_of_trial_i_plus_1 = second_row;
            poisson_binomial_row_carried(function, y_i, theta_i, row_of_trial_i, row_of_trial_i_plus_1, trials_of_a_chunk,
                                         theta_of_the_chunk, values_of_the_chunk, log_theta, log1m_theta);
            if constexpr (name == cv::call::of_poisson_binomial_lpmf) {
                  total += row_of_trial_i[y_i];
            } else if constexpr (name == cv::call::of_poisson_binomial_lcdf) {
                  total += poisson_binomial_log_sum_exp_of_the_row(row_of_trial_i, y_i);
            } else {
                  const stan::math::var log_sum_exp_of_the_row
                      = poisson_binomial_log_sum_exp_of_the_row(row_of_trial_i, y_i);
                  const ac::inside_the_engine inside;
                  total += stan::math::log1m_exp(log_sum_exp_of_the_row);
            }
      }
      return total;

}

//// -------------------------------------------------------------------------------------
//// Blocks of the storage made once on a 64-byte line, so Eigen runs its packets over them from their first number as
//// over a vector of its own
inline double* numbers_on_a_line_in_storage_made_once(const long n) {

      //// (cut PB1: read in this call and by the node made in it, so a number of the evaluation)
      double* const numbers = ::nico::auto_chunking::numbers_of_the_evaluation(n + 8);
      return reinterpret_cast<double*>((reinterpret_cast<std::uintptr_t>(numbers) + 63) & ~static_cast<std::uintptr_t>(63));

}
//// (stock's rev sum of a vector of vars (rev/fun/sum.hpp): its value Stan's own sum of the vars' values, and in the
////  reverse pass stock's own line, each var's adjoint plus the result's adjoint)
template <typename V>
struct sum_of_vars_in_the_storage_made_once final : public stan::math::vari {

      V* vars_of_the_block;
      long elements;
      sum_of_vars_in_the_storage_made_once(const double value,
                                           V* vars,
                                           const long n)
          : stan::math::vari(value), vars_of_the_block(vars), elements(n) {}
      void chain() final {

            Eigen::Map<Eigen::Matrix<V, -1, 1>> x_arena(vars_of_the_block, elements);
            x_arena.adj().array() += this->adj_;

      }

};
//// (sum of a block of vars: Stan's own sum on it at fewer than min(49, chunk_size) elements, else stock's rev sum with its
////  copy in the storage made once)
template <typename V>
inline V sum_of_a_block_of_vars(const V* const vars,
                                const long elements) {

      namespace ac = ::nico::auto_chunking;
      if (!ac::bigger_than_min_of_50_and_chunk_size(elements)) {
            const Eigen::Map<const Eigen::Matrix<V, -1, 1>> block(vars, elements);
            const ac::inside_the_engine inside;
            return stan::math::sum(block);
      }
      //// (cut PB1: read only by the node made in this call, so a number of the evaluation)
      V* const x_arena = reinterpret_cast<V*>(ac::numbers_of_the_evaluation(elements));
      for (long j = 0; j < elements; j++) {
            new (&x_arena[j]) V(a_var_with_its_own_node(vars[j]));
      }
      const Eigen::Map<Eigen::Matrix<V, -1, 1>> x_arena_map(x_arena, elements);
      const double value = stan::math::sum(x_arena_map.val());
      return V(new sum_of_vars_in_the_storage_made_once<V>(value, x_arena, elements));

}
//// (element k of a vector operand: a var of a vector of vars, read as every held vector's; a number of a vector of
////  numbers)
template <typename X>
inline auto element_of_a_vector_operand(const X& x,
                                        const long k) {

      if constexpr (std::is_same<stan::scalar_type_t<std::decay_t<X>>, stan::math::var>::value) {
            if constexpr (::nico::auto_chunking::is_a_column_of_var<std::decay_t<X>>::value) {
                  if (a_column_of_vars_on_the_tape(x)) {
                        return a_var_with_its_own_node(x.coeff(static_cast<Eigen::Index>(k)));
                  }
            }
            return a_var_with_its_own_node(
                ::nico::auto_chunking::element_of_a_held_vector(x, static_cast<Eigen::Index>(k)));
      } else if constexpr (std::is_same<std::decay_t<X>, std::vector<double>>::value) {
            return x[static_cast<std::size_t>(k)];
      } else {
            return static_cast<double>(x.coeff(static_cast<Eigen::Index>(k)));
      }

}

//// -------------------------------------------------------------------------------------
//// categorical_logit_lpmf(n, beta) and (ns, beta), beta a vector of min(49, chunk_size) vars or more: stock's
//// lines (prim/prob/categorical_logit_lpmf.hpp): one outcome beta[n - 1] - log_sum_exp(beta); an array of outcomes
//// log_softmax(beta) and the sum of its picked entries
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct a_categorical_logit_reads_its_beta : std::false_type {};
template <::nico::chunked_var::call name, typename N, typename Beta>
struct a_categorical_logit_reads_its_beta<stan::math::var, name, N, Beta>
    : std::integral_constant<bool, name == ::nico::chunked_var::call::of_categorical_logit_lpmf
                                   && (std::is_same<std::decay_t<N>, int>::value
                                       || std::is_same<std::decay_t<N>, std::vector<int>>::value)
                                   && std::is_same<std::decay_t<Beta>,
                                                   Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value> {};
template <typename N, typename Beta>
inline bool categorical_logit_beta_is_read(const N&,
                                           const Beta& beta) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) {
            return false;
      }
      return ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(beta.size()));

}
template <typename N, typename Beta>
inline stan::math::var categorical_logit_beta_read(const N& n,
                                                   const Beta& beta) {

      namespace ac = ::nico::auto_chunking;
      static constexpr const char* function = "categorical_logit_lpmf";
      stan::math::check_bounded(function, "categorical outcome out of support", n, 1, beta.size());
      //// (stock's check_finite of beta (prim/prob/categorical_logit_lpmf.hpp:34) without a var made per element: the
      ////  chunked log_sum_exp(beta) is finite only when no entry is +Inf or NaN, the chunked min(beta) only when no
      ////  entry is -Inf; stock's own check runs only when one is not finite, so its error is stock's)
      const stan::math::var log_sum_exp_of_beta = stan::math::log_sum_exp(beta);
      const stan::math::var smallest_of_beta = stan::math::min(beta);
      if (!std::isfinite(log_sum_exp_of_beta.val()) || !std::isfinite(smallest_of_beta.val())) {
            stan::math::check_finite(function, "log odds parameter", beta);
      }
      if constexpr (std::is_same<std::decay_t<N>, int>::value) {
            const stan::math::var picked = element_of_a_vector_operand(beta, static_cast<long>(n) - 1);
            const ac::inside_the_engine inside;
            return picked - log_sum_exp_of_beta;
      } else {
            if (n.empty()) {
                  return 0.0;
            }
            //// (log_softmax(beta) by its own route, then the picked entries and their sum as stock's)
            const auto log_softmax_beta = stan::math::log_softmax(beta);
            const long picked = static_cast<long>(n.size());
            //// (the picked entries in a room of the storage made once at every size)
            stan::math::var* const results = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(picked));
            for (long i = 0; i < picked; i++) {
                  new (&results[i]) stan::math::var(
                      ac::element_of_a_held_vector(log_softmax_beta, static_cast<Eigen::Index>(n[i] - 1)));
            }
            return sum_of_a_block_of_vars(results, picked);
      }

}

//// -------------------------------------------------------------------------------------
//// (the result held over two stores of the evaluation and the node that adds its adjoints back, both of
////  functions/rearrangement_run_by_chunks.hpp, which operations.hpp includes after this piece)
}  // namespace chunked_var
namespace chunked_functions {
template <typename R>
inline R result_held_over_the_two_stores(double* values,
                                         double* adjoints,
                                         const long rows,
                                         const long cols);
class node_of_a_rearrangement_run_by_chunks;
}  // namespace chunked_functions
namespace chunked_var {
//// Reductions over a matrix of vars on the tape: no operation held in its columns or rows, its vars column-major
//// where they are
template <typename M>
inline bool a_matrix_of_vars_on_the_tape(const M& x) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) {
            return false;
      }
      using matrix_storage = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
      const matrix_storage& st = reinterpret_cast<const matrix_storage&>(x);
      return !st.nico_in_columns() && !st.nico_in_rows();

}
//// (stock's rev dot_self of a vector of vars (rev/fun/dot_self.hpp): its arena_v a block of the storage made once,
////  res_val += v * v in its order, and in the reverse pass its line arena_v.adj() += 2.0 * res.adj() * arena_v.val())
template <typename V>
struct dot_self_of_vars_in_the_storage_made_once final : public stan::math::vari {

      V* arena_v;
      long elements;
      dot_self_of_vars_in_the_storage_made_once(const double value,
                                                V* vars,
                                                const long n)
          : stan::math::vari(value), arena_v(vars), elements(n) {}
      void chain() final {

            Eigen::Map<Eigen::Matrix<V, -1, 1>> arena_v_map(arena_v, elements);
            arena_v_map.adj() += 2.0 * this->adj_ * arena_v_map.val();

      }

};
//// (dot_self of the vars at first, first + stride, ...: stock's rev dot_self with its arena_v in the storage made once,
////  at every size, so no copy is made on the arena)
template <typename V>
inline V dot_self_of_a_block_of_vars(const V* const first,
                                     const long elements,
                                     const long stride) {

      namespace ac = ::nico::auto_chunking;
      //// (cut PB1: read only by the node made in this call, so a number of the evaluation,
      ////  given back with a loop chunk's window, not the engine holder's, which grows with the iterations)
      V* const arena_v = reinterpret_cast<V*>(ac::numbers_of_the_evaluation(elements));
      double res_val = 0;
      for (long i = 0; i < elements; i++) {
            new (&arena_v[i]) V(a_var_with_its_own_node(first[i * stride]));
            res_val += arena_v[i].val() * arena_v[i].val();
      }
      return V(new dot_self_of_vars_in_the_storage_made_once<V>(res_val, arena_v, elements));

}
template <typename V>
struct dot_product_of_vars_in_the_storage_made_once final : public stan::math::vari {

      V* arena_a;
      V* arena_b;
      long elements;
      dot_product_of_vars_in_the_storage_made_once(const double value,
                                                   V* a,
                                                   V* b,
                                                   const long n)
          : stan::math::vari(value), arena_a(a), arena_b(b), elements(n) {}
      void chain() final {

            Eigen::Map<Eigen::Matrix<V, -1, 1>> a_map(arena_a, elements);
            Eigen::Map<Eigen::Matrix<V, -1, 1>> b_map(arena_b, elements);
            a_map.adj() += this->adj_ * b_map.val();
            b_map.adj() += this->adj_ * a_map.val();

      }

};
template <typename V>
struct dot_product_var_dbl_in_the_storage_made_once final : public stan::math::vari {

      V* arena_a;
      const double* arena_b;
      long elements;
      dot_product_var_dbl_in_the_storage_made_once(const double value,
                                                   V* a,
                                                   const double* b,
                                                   const long n)
          : stan::math::vari(value), arena_a(a), arena_b(b), elements(n) {}
      void chain() final {

            Eigen::Map<Eigen::Matrix<V, -1, 1>> a_map(arena_a, elements);
            const Eigen::Map<const Eigen::Matrix<double, -1, 1>> b_map(arena_b, elements);
            a_map.adj() += this->adj_ * b_map;

      }

};
template <typename V>
inline V dot_product_of_a_block_of_vars(const V* const a_first,
                                        const long a_stride,
                                        const V* const b_first,
                                        const long b_stride,
                                        const long elements) {

      namespace ac = ::nico::auto_chunking;
      //// (stock's rev dot_product with its two copies in the storage made once, at every size)
      //// (cut PB1: read only by the node made in this call, so a number of the evaluation)
      V* const arena_a = reinterpret_cast<V*>(ac::numbers_of_the_evaluation(elements));
      //// (cut PB1: read only by the node made in this call, so a number of the evaluation)
      V* const arena_b = reinterpret_cast<V*>(ac::numbers_of_the_evaluation(elements));
      for (long i = 0; i < elements; i++) {
            new (&arena_a[i]) V(a_var_with_its_own_node(a_first[i * a_stride]));
            new (&arena_b[i]) V(a_var_with_its_own_node(b_first[i * b_stride]));
      }
      const Eigen::Map<const Eigen::Matrix<V, -1, 1>> a_map(arena_a, elements);
      const Eigen::Map<const Eigen::Matrix<V, -1, 1>> b_map(arena_b, elements);
      const double res_val = a_map.val().dot(b_map.val());
      return V(new dot_product_of_vars_in_the_storage_made_once<V>(res_val, arena_a, arena_b, elements));

}
template <typename V>
inline V dot_product_of_a_block_var_dbl(const V* const a_first,
                                        const long a_stride,
                                        const double* const b_first,
                                        const long b_stride,
                                        const long elements) {

      namespace ac = ::nico::auto_chunking;
      //// (stock's rev dot_product of vars and numbers with its two copies in the storage made once, at every size)
      //// (cut PB1: read only by the node made in this call, so a number of the evaluation)
      V* const arena_a = reinterpret_cast<V*>(ac::numbers_of_the_evaluation(elements));
      //// (cut PB1: read only by the node made in this call, so a number of the evaluation)
      double* const arena_b = ac::numbers_of_the_evaluation(elements);
      for (long i = 0; i < elements; i++) {
            new (&arena_a[i]) V(a_var_with_its_own_node(a_first[i * a_stride]));
            arena_b[i] = b_first[i * b_stride];
      }
      const Eigen::Map<const Eigen::Matrix<V, -1, 1>> a_map(arena_a, elements);
      const Eigen::Map<const Eigen::Matrix<double, -1, 1>> b_map(arena_b, elements);
      const double res_val = a_map.val().dot(b_map);
      return V(new dot_product_var_dbl_in_the_storage_made_once<V>(res_val, arena_a, arena_b, elements));

}
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct a_matrix_reduction_reads_its_vars : std::false_type {};
template <typename V>
struct partials_of_vars_in_the_storage_made_once final : public stan::math::vari {

      V* x_arena;
      const double* partials;
      long elements;
      partials_of_vars_in_the_storage_made_once(const double value,
                                                V* vars,
                                                const double* partial_values,
                                                const long n)
          : stan::math::vari(value), x_arena(vars), partials(partial_values), elements(n) {}
      void chain() final {

            Eigen::Map<Eigen::Matrix<V, -1, 1>> x_map(x_arena, elements);
            const Eigen::Map<const Eigen::Matrix<double, -1, 1>> p_map(partials, elements);
            x_map.adj() += this->adj_ * p_map;

      }

};
template <::nico::chunked_var::call name, typename M>
struct a_matrix_reduction_reads_its_vars<stan::math::var, name, M>
    : std::integral_constant<bool, (name == ::nico::chunked_var::call::of_sum
                                    || name == ::nico::chunked_var::call::of_log_sum_exp
                                    || name == ::nico::chunked_var::call::of_trace
                                    || name == ::nico::chunked_var::call::of_mean
                                    || name == ::nico::chunked_var::call::of_variance
                                    || name == ::nico::chunked_var::call::of_sd)
                                   && std::is_same<std::decay_t<M>,
                                                   Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value> {};
template <::nico::chunked_var::call name, typename M>
struct a_matrix_reduction_reads_its_vars<Eigen::Matrix<stan::math::var_value<double>, 1, -1>, name, M>
    : std::integral_constant<bool, ((name == ::nico::chunked_var::call::of_columns_dot_self
                                     || name == ::nico::chunked_var::call::of_to_row_vector)
                                    && std::is_same<std::decay_t<M>,
                                                    Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value)
                                   || ((name == ::nico::chunked_var::call::of_to_row_vector
                                        || name == ::nico::chunked_var::call::of_transpose)
                                       && std::is_same<std::decay_t<M>,
                                                       Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value)> {};
template <::nico::chunked_var::call name, typename M>
struct a_matrix_reduction_reads_its_vars<std::vector<stan::math::var>, name, M>
    : std::integral_constant<bool, name == ::nico::chunked_var::call::of_to_array_1d
                                   && (std::is_same<std::decay_t<M>,
                                                    Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                                       || std::is_same<std::decay_t<M>,
                                                       Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                                       || std::is_same<std::decay_t<M>,
                                                       Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value)> {};
template <::nico::chunked_var::call name, typename M>
struct a_matrix_reduction_reads_its_vars<Eigen::Matrix<stan::math::var_value<double>, -1, 1>, name, M>
    : std::integral_constant<bool, ((name == ::nico::chunked_var::call::of_rows_dot_self
                                     || name == ::nico::chunked_var::call::of_diagonal
                                     || name == ::nico::chunked_var::call::of_to_vector)
                                    && std::is_same<std::decay_t<M>,
                                                    Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value)
                                   || ((name == ::nico::chunked_var::call::of_to_vector
                                        || name == ::nico::chunked_var::call::of_transpose)
                                       && std::is_same<std::decay_t<M>,
                                                       Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value)> {};
template <::nico::chunked_var::call name, typename M1, typename M2>
struct a_matrix_reduction_reads_its_vars<Eigen::Matrix<stan::math::var_value<double>, -1, 1>, name, M1, M2>
    : std::integral_constant<bool, (name == ::nico::chunked_var::call::of_col
                                    && std::is_same<std::decay_t<M1>,
                                                    Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                                    && std::is_integral<std::decay_t<M2>>::value)
                                   || (name == ::nico::chunked_var::call::of_rows_dot_product
                                       && (std::is_same<std::decay_t<M1>,
                                                        Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                                           || std::is_same<std::decay_t<M1>, Eigen::Matrix<double, -1, -1>>::value)
                                       && (std::is_same<std::decay_t<M2>,
                                                        Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                                           || std::is_same<std::decay_t<M2>, Eigen::Matrix<double, -1, -1>>::value))> {};
template <::nico::chunked_var::call name, typename M, typename I, typename J, typename N>
struct a_matrix_reduction_reads_its_vars<Eigen::Matrix<stan::math::var_value<double>, -1, 1>, name, M, I, J, N>
    : std::integral_constant<bool, name == ::nico::chunked_var::call::of_sub_col
                                   && std::is_same<std::decay_t<M>,
                                                   Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                                   && std::is_integral<std::decay_t<I>>::value
                                   && std::is_integral<std::decay_t<J>>::value
                                   && std::is_integral<std::decay_t<N>>::value> {};
template <::nico::chunked_var::call name, typename M, typename I, typename J, typename N>
struct a_matrix_reduction_reads_its_vars<Eigen::Matrix<stan::math::var_value<double>, 1, -1>, name, M, I, J, N>
    : std::integral_constant<bool, name == ::nico::chunked_var::call::of_sub_row
                                   && std::is_same<std::decay_t<M>,
                                                   Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                                   && std::is_integral<std::decay_t<I>>::value
                                   && std::is_integral<std::decay_t<J>>::value
                                   && std::is_integral<std::decay_t<N>>::value> {};
template <::nico::chunked_var::call name, typename M, typename I, typename J, typename NR, typename NC>
struct a_matrix_reduction_reads_its_vars<Eigen::Matrix<stan::math::var_value<double>, -1, -1>, name, M, I, J, NR, NC>
    : std::integral_constant<bool, name == ::nico::chunked_var::call::of_block
                                   && std::is_same<std::decay_t<M>,
                                                   Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                                   && std::is_integral<std::decay_t<I>>::value
                                   && std::is_integral<std::decay_t<J>>::value
                                   && std::is_integral<std::decay_t<NR>>::value
                                   && std::is_integral<std::decay_t<NC>>::value> {};
//// (cut MR2: crossprod and tcrossprod are no reduction of the engine's: stock's rev tcrossprod is one product and one
////  callback, M.adj() += (res.adj() + res.adj()^T) M.val(), so a small call runs Stan's own body through its tree file,
////  and a larger one functions/tcrossprod.hpp, stock's reverse by column chunks; the dot nodes below are kept under #if 0)
template <::nico::chunked_var::call name, typename M>
struct a_matrix_reduction_reads_its_vars<Eigen::Matrix<stan::math::var_value<double>, -1, -1>, name, M>
    : std::false_type {};
#if 0
template <::nico::chunked_var::call name, typename M>
struct a_matrix_reduction_reads_its_vars<Eigen::Matrix<stan::math::var_value<double>, -1, -1>, name, M>
    : std::integral_constant<bool, (name == ::nico::chunked_var::call::of_crossprod
                                    || name == ::nico::chunked_var::call::of_tcrossprod)
                                   && std::is_same<std::decay_t<M>,
                                                   Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value> {};
#endif
template <::nico::chunked_var::call name, typename M1, typename M2>
struct a_matrix_reduction_reads_its_vars<Eigen::Matrix<stan::math::var_value<double>, 1, -1>, name, M1, M2>
    : std::integral_constant<bool, (name == ::nico::chunked_var::call::of_columns_dot_product
                                    && (std::is_same<std::decay_t<M1>,
                                                     Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                                        || std::is_same<std::decay_t<M1>, Eigen::Matrix<double, -1, -1>>::value)
                                    && (std::is_same<std::decay_t<M2>,
                                                     Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                                        || std::is_same<std::decay_t<M2>, Eigen::Matrix<double, -1, -1>>::value))
                                   || (name == ::nico::chunked_var::call::of_row
                                       && std::is_same<std::decay_t<M1>,
                                                       Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                                       && std::is_integral<std::decay_t<M2>>::value)> {};
template <::nico::chunked_var::call name, typename M>
inline bool matrix_reduction_is_taken(const M& x) {

      namespace ac = ::nico::auto_chunking;
      if (!ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size()))) {
            return false;
      }
      if constexpr (std::is_same<std::decay_t<M>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) {
                  return false;
            }
            const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>& st
                = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(x);
            if (st.nico_holds_an_operation() || st.nico_waits() || st.nico_is_a_nuisance_row()) {
                  return false;
            }
            return true;
      }
      if constexpr (std::is_same<std::decay_t<M>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
            if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) {
                  return false;
            }
            const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>& st
                = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(x);
            if (st.nico_holds_an_operation() || st.nico_waits() || st.nico_is_a_nuisance()) {
                  return false;
            }
            return true;
      }
      if (!a_matrix_of_vars_on_the_tape(x)) {
            return false;
      }
      //// (a result of min(49, chunk_size) entries or more is not made here)
      if constexpr (name == ::nico::chunked_var::call::of_columns_dot_self) {
            return !ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.cols()));
      } else if constexpr (name == ::nico::chunked_var::call::of_rows_dot_self) {
            return !ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.rows()));
      } else if constexpr (name == ::nico::chunked_var::call::of_diagonal) {
            const long diag_len = std::min(static_cast<long>(x.rows()), static_cast<long>(x.cols()));
            return !ac::bigger_than_min_of_50_and_chunk_size(diag_len);
      } else if constexpr (name == ::nico::chunked_var::call::of_crossprod) {
            const long cols = static_cast<long>(x.cols());
            return !ac::bigger_than_min_of_50_and_chunk_size(cols * cols);
      } else if constexpr (name == ::nico::chunked_var::call::of_tcrossprod) {
            const long rows = static_cast<long>(x.rows());
            return !ac::bigger_than_min_of_50_and_chunk_size(rows * rows);
      } else {
            return true;
      }

}
template <::nico::chunked_var::call name, typename M1, typename M2,
          std::enable_if_t<!std::is_integral<std::decay_t<M2>>::value, int> = 0>
inline bool matrix_reduction_is_taken(const M1& x,
                                      const M2& y) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) {
            return false;
      }
      if (!ac::bigger_than_min_of_50_and_chunk_size(
              std::max(static_cast<long>(x.size()), static_cast<long>(y.size())))) {
            return false;
      }
      if constexpr (std::is_same<std::decay_t<M1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
            if (!a_matrix_of_vars_on_the_tape(x)) {
                  return false;
            }
      }
      if constexpr (std::is_same<std::decay_t<M2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
            if (!a_matrix_of_vars_on_the_tape(y)) {
                  return false;
            }
      }
      if constexpr (name == ::nico::chunked_var::call::of_rows_dot_product) {
            return !ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.rows()));
      } else {
            return !ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.cols()));
      }

}
template <::nico::chunked_var::call name, typename M, typename Idx,
          std::enable_if_t<std::is_integral<std::decay_t<Idx>>::value, int> = 0>
inline bool matrix_reduction_is_taken(const M& x,
                                      const Idx&) {

      namespace ac = ::nico::auto_chunking;
      if (!ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size())) || !a_matrix_of_vars_on_the_tape(x)) {
            return false;
      }
      if constexpr (name == ::nico::chunked_var::call::of_col) {
            return !ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.rows()));
      } else {
            return !ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.cols()));
      }

}
template <::nico::chunked_var::call name, typename M, typename I, typename J, typename N>
inline bool matrix_reduction_is_taken(const M& x,
                                      const I&,
                                      const J&,
                                      const N& n) {

      namespace ac = ::nico::auto_chunking;
      if (!ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size())) || !a_matrix_of_vars_on_the_tape(x)) {
            return false;
      }
      return !ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n));

}
template <::nico::chunked_var::call name, typename M, typename I, typename J, typename NR, typename NC>
inline bool matrix_reduction_is_taken(const M& x,
                                      const I&,
                                      const J&,
                                      const NR& nr,
                                      const NC& nc) {

      namespace ac = ::nico::auto_chunking;
      if (!ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size())) || !a_matrix_of_vars_on_the_tape(x)) {
            return false;
      }
      return !ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(nr) * static_cast<long>(nc));

}
template <::nico::chunked_var::call name, typename M>
inline auto matrix_reduction_taken(const M& x) {

      const stan::math::var* const vars = x.data();
      const long rows = static_cast<long>(x.rows());
      const long cols = static_cast<long>(x.cols());
      if constexpr (name == ::nico::chunked_var::call::of_sum) {
            return sum_of_a_block_of_vars(vars, rows * cols);
      } else if constexpr (name == ::nico::chunked_var::call::of_log_sum_exp) {
            return log_sum_exp_of_a_block_of_vars(vars, rows * cols);
      } else if constexpr (name == ::nico::chunked_var::call::of_trace) {
            const long diag_len = std::min(rows, cols);
            if (diag_len <= 0) {
                  return stan::math::var(0.0);
            }
            stan::math::var* const diag_vars = ::nico::auto_chunking::vars_kept_for_a_read(diag_len);
            for (long i = 0; i < diag_len; i++) {
                  new (&diag_vars[i]) stan::math::var(vars[i * rows + i]);
            }
            return sum_of_a_block_of_vars(diag_vars, diag_len);
      } else if constexpr (name == ::nico::chunked_var::call::of_mean) {
            stan::math::check_nonzero_size("mean", "m", x);
            return sum_of_a_block_of_vars(vars, rows * cols) / static_cast<double>(rows * cols);
      } else if constexpr (name == ::nico::chunked_var::call::of_variance
                           || name == ::nico::chunked_var::call::of_sd) {
            stan::math::check_nonzero_size(
                name == ::nico::chunked_var::call::of_sd ? "sd" : "variance",
                "x",
                x);
            const long elements = rows * cols;
            if (elements == 1) {
                  return stan::math::var(0.0);
            }
            //// (cut PB1: read only by the node made in this call, so a number of the evaluation)
            stan::math::var* const x_arena
                = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(elements));
            double* const vals_buf = numbers_on_a_line_in_storage_made_once(elements);
            double* const partials_buf = numbers_on_a_line_in_storage_made_once(elements);
            for (long i = 0; i < elements; i++) {
                  new (&x_arena[i]) stan::math::var(a_var_with_its_own_node(vars[i]));
                  vals_buf[i] = x_arena[i].val();
            }
            const Eigen::Map<const Eigen::Matrix<double, -1, 1>> vals_map(vals_buf, elements);
            Eigen::Map<Eigen::Matrix<double, -1, 1>> partials_map(partials_buf, elements);
            const double mean_val = vals_map.mean();
            partials_map = vals_map.array() - mean_val;
            const double sum_sq = partials_map.squaredNorm();
            const double size_m1 = static_cast<double>(elements - 1);
            if constexpr (name == ::nico::chunked_var::call::of_variance) {
                  const double var_val = sum_sq / size_m1;
                  partials_map = 2.0 * partials_map.array() / size_m1;
                  return stan::math::var(
                      new partials_of_vars_in_the_storage_made_once<stan::math::var>(
                          var_val,
                          x_arena,
                          partials_buf,
                          elements));
            } else {
                  const double sd_val = std::sqrt(sum_sq / size_m1);
                  if (sum_sq < 1e-20) {
                        partials_map.setConstant(stan::math::inv_sqrt(static_cast<double>(elements)));
                  } else {
                        partials_map /= (sd_val * size_m1);
                  }
                  return stan::math::var(
                      new partials_of_vars_in_the_storage_made_once<stan::math::var>(
                          sd_val,
                          x_arena,
                          partials_buf,
                          elements));
            }
      } else if constexpr (name == ::nico::chunked_var::call::of_columns_dot_self) {
            //// (stock: ret(i) = dot_self(x.col(i)) for each column; ret held over two stores of the evaluation, each
            ////  adjoint added into the node of its column's dot_self in the reverse pass)
            double* const values = ::nico::auto_chunking::numbers_of_the_evaluation(cols);
            double* const adjoints = ::nico::auto_chunking::numbers_of_the_evaluation(cols);
            double** const places = reinterpret_cast<double**>(::nico::auto_chunking::numbers_of_the_evaluation(cols));
            for (long i = 0; i < cols; i++) {
                  const stan::math::var r = a_var_with_its_own_node(dot_self_of_a_block_of_vars(vars + i * rows, rows, 1));
                  values[i] = r.val();
                  adjoints[i] = 0.0;
                  places[i] = &r.vi_->adj_;
            }
            (void)(new ::nico::chunked_functions::node_of_a_rearrangement_run_by_chunks(places, adjoints, cols, x.cols()));
            return ::nico::chunked_functions::result_held_over_the_two_stores<
                Eigen::Matrix<stan::math::var_value<double>, 1, -1>>(values, adjoints, 1, cols);
      } else if constexpr (name == ::nico::chunked_var::call::of_to_row_vector
                           || (name == ::nico::chunked_var::call::of_transpose
                               && std::is_same<std::decay_t<M>,
                                               Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value)) {
            namespace ac = ::nico::auto_chunking;
            const long elements = rows * cols;
            stan::math::var_value<double>* const kept = ac::vars_kept_for_a_read(elements);
            std::memcpy(
                static_cast<void*>(kept),
                static_cast<const void*>(vars),
                static_cast<std::size_t>(elements) * sizeof(stan::math::var_value<double>));
            ac::operand source;
            source.kind = ac::cut_vars;
            source.vars = kept;
            source.rows = elements;
            source.leading = elements;
            source.stride = 1;
            source.cols = 1;
            const ac::operand view = ac::range_of_an_operand(source, 0, elements, 1);
            Eigen::Matrix<stan::math::var_value<double>, 1, -1> out;
            ac::hold_a_vector(out, view, elements);
            return out;
      } else if constexpr (name == ::nico::chunked_var::call::of_to_array_1d) {
            namespace ac = ::nico::auto_chunking;
            const long elements = rows * cols;
            stan::math::var_value<double>* const kept = ac::vars_kept_for_a_read(elements);
            std::memcpy(
                static_cast<void*>(kept),
                static_cast<const void*>(vars),
                static_cast<std::size_t>(elements) * sizeof(stan::math::var_value<double>));
            ac::operand source;
            source.kind = ac::cut_vars;
            source.vars = kept;
            source.rows = elements;
            source.leading = elements;
            source.stride = 1;
            source.cols = 1;
            const ac::operand view = ac::range_of_an_operand(source, 0, elements, 1);
            Eigen::Matrix<stan::math::var_value<double>, -1, 1> tmp;
            ac::storage_of(tmp).nico_hold(static_cast<std::uintptr_t>(view.operation + 1), elements);
            return ac::held_array_of(tmp);
      } else if constexpr (name == ::nico::chunked_var::call::of_to_vector
                           || name == ::nico::chunked_var::call::of_transpose) {
            const long elements = rows * cols;
            stan::math::var_value<double>* const kept = ::nico::auto_chunking::vars_kept_for_a_read(elements);
            std::memcpy(
                static_cast<void*>(kept),
                static_cast<const void*>(vars),
                static_cast<std::size_t>(elements) * sizeof(stan::math::var_value<double>));
            Eigen::Matrix<stan::math::var_value<double>, -1, 1> ret;
            ::nico::auto_chunking::storage_of(ret).nico_view(kept, elements);
            return ret;
      } else if constexpr (name == ::nico::chunked_var::call::of_diagonal) {
            const ::nico::auto_chunking::inside_the_engine inside;
            return stan::math::diagonal(x);
      } else if constexpr (name == ::nico::chunked_var::call::of_rows_dot_self) {
            //// (stock: ret(i) = dot_self(x.row(i)) for each row; ret held over two stores of the evaluation, each
            ////  adjoint added into the node of its row's dot_self in the reverse pass)
            double* const values = ::nico::auto_chunking::numbers_of_the_evaluation(rows);
            double* const adjoints = ::nico::auto_chunking::numbers_of_the_evaluation(rows);
            double** const places = reinterpret_cast<double**>(::nico::auto_chunking::numbers_of_the_evaluation(rows));
            for (long i = 0; i < rows; i++) {
                  const stan::math::var r = a_var_with_its_own_node(dot_self_of_a_block_of_vars(vars + i, cols, rows));
                  values[i] = r.val();
                  adjoints[i] = 0.0;
                  places[i] = &r.vi_->adj_;
            }
            (void)(new ::nico::chunked_functions::node_of_a_rearrangement_run_by_chunks(places, adjoints, rows, x.rows()));
            return ::nico::chunked_functions::result_held_over_the_two_stores<
                Eigen::Matrix<stan::math::var_value<double>, -1, 1>>(values, adjoints, rows, 1);
      }
#if 0
      //// (cut MR2: out of the build, the dot nodes of crossprod and tcrossprod, another chain of stock's one callback)
      else if constexpr (name == ::nico::chunked_var::call::of_tcrossprod) {
            //// (ret, rows x rows column-major, held over two stores of the evaluation; ret(i, j) and ret(j, i) the same
            ////  node, so both adjoints are added into it in the reverse pass)
            const long n = rows * rows;
            double* const values = ::nico::auto_chunking::numbers_of_the_evaluation(n);
            double* const adjoints = ::nico::auto_chunking::numbers_of_the_evaluation(n);
            double** const places = reinterpret_cast<double**>(::nico::auto_chunking::numbers_of_the_evaluation(n));
            //// (each row of x copied once, its cols vars one after the other, rows * cols vars in all; every dot node
            ////  of the result points at these copies)
            stan::math::var* const copies = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows * cols));
            for (long i = 0; i < rows; i++) {
                  for (long k = 0; k < cols; k++) {
                        new (&copies[i * cols + k]) stan::math::var(a_var_with_its_own_node(vars[k * rows + i]));
                  }
            }
            //// (at every cols the dot nodes read the copies where they are: no copy made per pair)
            for (long i = 0; i < rows; i++) {
                  stan::math::var* const row_i = copies + i * cols;
                  const Eigen::Map<const Eigen::Matrix<stan::math::var, -1, 1>> map_i(row_i, cols);
                  double res_val = 0;
                  for (long k = 0; k < cols; k++) {
                        res_val += row_i[k].val() * row_i[k].val();
                  }
                  const stan::math::var d(new dot_self_of_vars_in_the_storage_made_once<stan::math::var>(res_val,
                                                                                                         row_i,
                                                                                                         cols));
                  values[i * rows + i] = d.val();
                  adjoints[i * rows + i] = 0.0;
                  places[i * rows + i] = &d.vi_->adj_;
                  for (long j = 0; j < i; j++) {
                        stan::math::var* const row_j = copies + j * cols;
                        const Eigen::Map<const Eigen::Matrix<stan::math::var, -1, 1>> map_j(row_j, cols);
                        const stan::math::var v(new dot_product_of_vars_in_the_storage_made_once<stan::math::var>(map_i.val().dot(map_j.val()),
                                                                                                                  row_i,
                                                                                                                  row_j,
                                                                                                                  cols));
                        values[j * rows + i] = v.val();
                        adjoints[j * rows + i] = 0.0;
                        places[j * rows + i] = &v.vi_->adj_;
                        values[i * rows + j] = v.val();
                        adjoints[i * rows + j] = 0.0;
                        places[i * rows + j] = &v.vi_->adj_;
                  }
            }
            (void)(new ::nico::chunked_functions::node_of_a_rearrangement_run_by_chunks(places, adjoints, n, x.rows() * x.rows()));
            return ::nico::chunked_functions::result_held_over_the_two_stores<
                Eigen::Matrix<stan::math::var_value<double>, -1, -1>>(values, adjoints, rows, rows);
      } else {
            //// (ret, cols x cols column-major, held over two stores of the evaluation; ret(i, j) and ret(j, i) the same
            ////  node, so both adjoints are added into it in the reverse pass)
            const long n = cols * cols;
            double* const values = ::nico::auto_chunking::numbers_of_the_evaluation(n);
            double* const adjoints = ::nico::auto_chunking::numbers_of_the_evaluation(n);
            double** const places = reinterpret_cast<double**>(::nico::auto_chunking::numbers_of_the_evaluation(n));
            //// (each column of x copied once, rows * cols vars in all; every dot node of the result points at these copies)
            stan::math::var* const copies = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows * cols));
            for (long k = 0; k < rows * cols; k++) {
                  new (&copies[k]) stan::math::var(a_var_with_its_own_node(vars[k]));
            }
            //// (at every rows the dot nodes read the copies where they are: no copy made per pair)
            for (long j = 0; j < cols; j++) {
                  stan::math::var* const col_j = copies + j * rows;
                  const Eigen::Map<const Eigen::Matrix<stan::math::var, -1, 1>> map_j(col_j, rows);
                  double res_val = 0;
                  for (long k = 0; k < rows; k++) {
                        res_val += col_j[k].val() * col_j[k].val();
                  }
                  const stan::math::var d(new dot_self_of_vars_in_the_storage_made_once<stan::math::var>(res_val,
                                                                                                         col_j,
                                                                                                         rows));
                  values[j * cols + j] = d.val();
                  adjoints[j * cols + j] = 0.0;
                  places[j * cols + j] = &d.vi_->adj_;
                  for (long i = 0; i < j; i++) {
                        stan::math::var* const col_i = copies + i * rows;
                        const Eigen::Map<const Eigen::Matrix<stan::math::var, -1, 1>> map_i(col_i, rows);
                        const stan::math::var v(new dot_product_of_vars_in_the_storage_made_once<stan::math::var>(map_i.val().dot(map_j.val()),
                                                                                                                  col_i,
                                                                                                                  col_j,
                                                                                                                  rows));
                        values[j * cols + i] = v.val();
                        adjoints[j * cols + i] = 0.0;
                        places[j * cols + i] = &v.vi_->adj_;
                        values[i * cols + j] = v.val();
                        adjoints[i * cols + j] = 0.0;
                        places[i * cols + j] = &v.vi_->adj_;
                  }
            }
            (void)(new ::nico::chunked_functions::node_of_a_rearrangement_run_by_chunks(places, adjoints, n, x.cols() * x.cols()));
            return ::nico::chunked_functions::result_held_over_the_two_stores<
                Eigen::Matrix<stan::math::var_value<double>, -1, -1>>(values, adjoints, cols, cols);
      }
#endif

}
template <::nico::chunked_var::call name, typename M1, typename M2,
          std::enable_if_t<!std::is_integral<std::decay_t<M2>>::value, int> = 0>
inline auto matrix_reduction_taken(const M1& x,
                                   const M2& y) {

      stan::math::check_matching_sizes("dot_product", "v1", x, "v2", y);
      const long rows = static_cast<long>(x.rows());
      const long cols = static_cast<long>(x.cols());
      constexpr bool x_is_var = std::is_same<std::decay_t<M1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value;
      constexpr bool y_is_var = std::is_same<std::decay_t<M2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value;
      //// (the result, rows entries for rows_dot_product and cols for columns_dot_product, held over two stores of the
      ////  evaluation, each adjoint added into the node of its dot_product in the reverse pass)
      const long n = name == ::nico::chunked_var::call::of_rows_dot_product ? rows : cols;
      double* const values = ::nico::auto_chunking::numbers_of_the_evaluation(n);
      double* const adjoints = ::nico::auto_chunking::numbers_of_the_evaluation(n);
      double** const places = reinterpret_cast<double**>(::nico::auto_chunking::numbers_of_the_evaluation(n));
      for (long i = 0; i < n; i++) {
            const long first = name == ::nico::chunked_var::call::of_rows_dot_product ? i : i * rows;
            const long stride = name == ::nico::chunked_var::call::of_rows_dot_product ? rows : 1;
            const long elements = name == ::nico::chunked_var::call::of_rows_dot_product ? cols : rows;
            stan::math::var r;
            if constexpr (x_is_var && y_is_var) {
                  r = a_var_with_its_own_node(dot_product_of_a_block_of_vars(x.data() + first, stride, y.data() + first, stride, elements));
            } else if constexpr (x_is_var) {
                  r = a_var_with_its_own_node(dot_product_of_a_block_var_dbl(x.data() + first, stride, y.data() + first, stride, elements));
            } else {
                  r = a_var_with_its_own_node(dot_product_of_a_block_var_dbl(y.data() + first, stride, x.data() + first, stride, elements));
            }
            values[i] = r.val();
            adjoints[i] = 0.0;
            places[i] = &r.vi_->adj_;
      }
      (void)(new ::nico::chunked_functions::node_of_a_rearrangement_run_by_chunks(places,
                                                                                  adjoints,
                                                                                  n,
                                                                                  name == ::nico::chunked_var::call::of_rows_dot_product ? x.rows() : x.cols()));
      if constexpr (name == ::nico::chunked_var::call::of_rows_dot_product) {
            return ::nico::chunked_functions::result_held_over_the_two_stores<
                Eigen::Matrix<stan::math::var_value<double>, -1, 1>>(values, adjoints, rows, 1);
      } else {
            return ::nico::chunked_functions::result_held_over_the_two_stores<
                Eigen::Matrix<stan::math::var_value<double>, 1, -1>>(values, adjoints, 1, cols);
      }

}
template <::nico::chunked_var::call name, typename M, typename Idx,
          std::enable_if_t<std::is_integral<std::decay_t<Idx>>::value, int> = 0>
inline auto matrix_reduction_taken(const M& x,
                                   const Idx& idx) {

      const ::nico::auto_chunking::inside_the_engine inside;
      if constexpr (name == ::nico::chunked_var::call::of_col) {
            return stan::math::col(x, idx);
      } else {
            return stan::math::row(x, idx);
      }

}
template <::nico::chunked_var::call name, typename M, typename I, typename J, typename N>
inline auto matrix_reduction_taken(const M& x,
                                   const I& i,
                                   const J& j,
                                   const N& n) {

      const ::nico::auto_chunking::inside_the_engine inside;
      if constexpr (name == ::nico::chunked_var::call::of_sub_col) {
            return stan::math::sub_col(x, i, j, n);
      } else {
            return stan::math::sub_row(x, i, j, n);
      }

}
template <::nico::chunked_var::call name, typename M, typename I, typename J, typename NR, typename NC>
inline auto matrix_reduction_taken(const M& x,
                                   const I& i,
                                   const J& j,
                                   const NR& nr,
                                   const NC& nc) {

      const ::nico::auto_chunking::inside_the_engine inside;
      return stan::math::block(x, i, j, nr, nc);

}

//// -------------------------------------------------------------------------------------
//// Packed (value, 1-based index) sort for sort_indices_asc / sort_indices_desc: L2-resident chunked std::sort +
//// streaming loser-tree k-way merge using chain workspace (exact stock < / > comparator, zero heap, zero stack arrays)
struct value_and_index_for_sort {

      double value;
      int index;

};
static_assert(sizeof(value_and_index_for_sort) == 2 * sizeof(double)
                  && alignof(value_and_index_for_sort) <= alignof(double)
                  && std::is_trivially_copyable<value_and_index_for_sort>::value,
              "value_and_index_for_sort fits in two numbers");
struct run_state_for_sort_merge {

      double value;
      int index;
      const value_and_index_for_sort* cur;
      const value_and_index_for_sort* end;

};
static_assert(sizeof(run_state_for_sort_merge) == 4 * sizeof(double)
                  && alignof(run_state_for_sort_merge) <= alignof(double)
                  && std::is_trivially_copyable<run_state_for_sort_merge>::value,
              "run_state_for_sort_merge fits in four numbers");
static_assert(sizeof(long) == sizeof(double) && sizeof(int) * 2 == sizeof(double),
              "sort_indices merge state sizes match double slots");
struct sort_indices_scratch_of_the_chain {

      ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1, 1> pairs;
      ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1, 1> merge_pairs;
      ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1, 1> merge_state;
      sort_indices_scratch_of_the_chain() {
            pairs.name_of_the_store = "the pairs of sort_indices";
            merge_pairs.name_of_the_store = "the merge pairs of sort_indices";
            merge_state.name_of_the_store = "the merge state of sort_indices";
      }

};
struct the_sort_indices_scratch_of_the_chain {};
template <bool ascending>
inline bool sort_merge_run_better(const run_state_for_sort_merge& a,
                                  const run_state_for_sort_merge& b) noexcept {

      if (a.cur == a.end) {
            return false;
      }
      if (b.cur == b.end) {
            return true;
      }
      if constexpr (ascending) {
            return a.value < b.value;
      } else {
            return a.value > b.value;
      }

}
template <bool ascending, typename Emit>
inline void merge_runs_with_loser_tree(const value_and_index_for_sort* const src,
                                       const long* const run_bounds,
                                       const long n_runs,
                                       run_state_for_sort_merge* const runs,
                                       int* const tree,
                                       const Emit& emit) {

      int P = 1;
      while (P < static_cast<int>(n_runs)) {
            P <<= 1;
      }
      long total = 0;
      for (int r = 0; r < P; r++) {
            if (r < static_cast<int>(n_runs)) {
                  const long lo = run_bounds[r];
                  const long hi = run_bounds[r + 1];
                  runs[r].cur = src + lo;
                  runs[r].end = src + hi;
                  if (lo < hi) {
                        runs[r].value = src[lo].value;
                        runs[r].index = src[lo].index;
                        total += hi - lo;
                  } else {
                        runs[r].value = 0.0;
                        runs[r].index = 0;
                  }
            } else {
                  runs[r].cur = nullptr;
                  runs[r].end = nullptr;
                  runs[r].value = 0.0;
                  runs[r].index = 0;
            }
            tree[r] = -1;
      }
      if (total <= 0) {
            return;
      }
      for (int r = 0; r < P; r++) {
            int winner = r;
            for (int node = (P + r) >> 1; node >= 1; node >>= 1) {
                  if (tree[node] < 0) {
                        tree[node] = winner;
                        winner = -1;
                        break;
                  }
                  if (!sort_merge_run_better<ascending>(runs[winner], runs[tree[node]])) {
                        const int tmp = winner;
                        winner = tree[node];
                        tree[node] = tmp;
                  }
            }
            if (winner >= 0) {
                  tree[0] = winner;
            }
      }
      for (long step = 0; step < total; step++) {
            const int w = tree[0];
            run_state_for_sort_merge& rw = runs[w];
            emit(rw.value, rw.index);
            rw.cur = rw.cur + 1;
            if (rw.cur != rw.end) {
                  rw.value = rw.cur->value;
                  rw.index = rw.cur->index;
            }
            int winner = w;
            for (int node = (P + w) >> 1; node >= 1; node >>= 1) {
                  const int opp = tree[node];
                  if (!sort_merge_run_better<ascending>(runs[winner], runs[opp])) {
                        tree[node] = winner;
                        winner = opp;
                  }
            }
            tree[0] = winner;
      }

}
template <bool ascending>
inline void sort_indices_of_values(const double* const vals,
                                   const long R,
                                   int* const idxs) {

      if (R <= 0) {
            return;
      }
      if (R == 1) {
            idxs[0] = 1;
            return;
      }
      sort_indices_scratch_of_the_chain& sc = ::nico::made_once_per_chain::object_made_once<
          sort_indices_scratch_of_the_chain,
          the_sort_indices_scratch_of_the_chain>();
      if (static_cast<long>(sc.pairs.size()) < 2 * R) {
            sc.pairs.setZero(2 * R);
      }
      value_and_index_for_sort* const pairs = reinterpret_cast<value_and_index_for_sort*>(sc.pairs.data());
      constexpr long block = 8192L;
      constexpr long max_fan = 64L;
      if (R <= block) {
            for (long i = 0; i < R; i++) {
                  pairs[i].value = vals[i];
                  pairs[i].index = static_cast<int>(i + 1);
            }
            std::sort(pairs, pairs + R, [](const value_and_index_for_sort& a, const value_and_index_for_sort& b) {
                  if constexpr (ascending) {
                        return a.value < b.value;
                  } else {
                        return a.value > b.value;
                  }
            });
            for (long i = 0; i < R; i++) {
                  idxs[i] = pairs[i].index;
            }
            return;
      }
      const long n_runs = (R + block - 1) / block;
      const long state_doubles = 4 * max_fan + (max_fan + 1) / 2 + 2 * (n_runs + 1);
      if (static_cast<long>(sc.merge_state.size()) < state_doubles) {
            sc.merge_state.setZero(state_doubles);
      }
      double* const st_ptr = sc.merge_state.data();
      run_state_for_sort_merge* const runs = reinterpret_cast<run_state_for_sort_merge*>(st_ptr);
      int* const tree = reinterpret_cast<int*>(st_ptr + 4 * max_fan);
      long* cur_bounds = reinterpret_cast<long*>(st_ptr + 4 * max_fan + (max_fan + 1) / 2);
      long* next_bounds = cur_bounds + (n_runs + 1);
      for (long b = 0; b < n_runs; b++) {
            const long lo = b * block;
            const long hi = std::min(lo + block, R);
            cur_bounds[b] = lo;
            for (long i = lo; i < hi; i++) {
                  pairs[i].value = vals[i];
                  pairs[i].index = static_cast<int>(i + 1);
            }
            std::sort(pairs + lo, pairs + hi, [](const value_and_index_for_sort& a, const value_and_index_for_sort& b) {
                  if constexpr (ascending) {
                        return a.value < b.value;
                  } else {
                        return a.value > b.value;
                  }
            });
      }
      cur_bounds[n_runs] = R;
      value_and_index_for_sort* src = pairs;
      value_and_index_for_sort* dst = nullptr;
      long cur_runs = n_runs;
      if (cur_runs > max_fan) {
            if (static_cast<long>(sc.merge_pairs.size()) < 2 * R) {
                  sc.merge_pairs.setZero(2 * R);
            }
            dst = reinterpret_cast<value_and_index_for_sort*>(sc.merge_pairs.data());
            while (cur_runs > max_fan) {
                  long new_runs = 0;
                  next_bounds[0] = 0;
                  for (long g = 0; g < cur_runs; g += max_fan) {
                        const long g_runs = std::min(max_fan, cur_runs - g);
                        const long out_lo = cur_bounds[g];
                        const long out_hi = cur_bounds[g + g_runs];
                        if (g_runs == 1) {
                              std::memcpy(dst + out_lo,
                                          src + out_lo,
                                          static_cast<std::size_t>(out_hi - out_lo) * sizeof(value_and_index_for_sort));
                        } else {
                              long out_pos = out_lo;
                              merge_runs_with_loser_tree<ascending>(src,
                                                                    cur_bounds + g,
                                                                    g_runs,
                                                                    runs,
                                                                    tree,
                                                                    [dst, &out_pos](const double val, const int idx) {
                                                                          dst[out_pos].value = val;
                                                                          dst[out_pos].index = idx;
                                                                          out_pos = out_pos + 1;
                                                                    });
                        }
                        new_runs = new_runs + 1;
                        next_bounds[new_runs] = out_hi;
                  }
                  value_and_index_for_sort* const tmp_buf = src;
                  src = dst;
                  dst = tmp_buf;
                  long* const tmp_b = cur_bounds;
                  cur_bounds = next_bounds;
                  next_bounds = tmp_b;
                  cur_runs = new_runs;
            }
      }
      long out_pos = 0;
      merge_runs_with_loser_tree<ascending>(src,
                                            cur_bounds,
                                            cur_runs,
                                            runs,
                                            tree,
                                            [idxs, &out_pos](const double, const int idx) {
                                                  idxs[out_pos] = idx;
                                                  out_pos = out_pos + 1;
                                            });

}

//// -------------------------------------------------------------------------------------
//// A call is taken by its route; else, with an operand of min(49, chunk_size) elements or more, it stops naming
//// the call (G04), never Stan's whole body on it (B03): one place for every function file
template <typename Plain, ::nico::chunked_var::call name, typename... P>
inline bool every_call_is_taken(const P&... p) {

      if (every_call_is_taken_by_its_route<Plain, name>(p...)) {
            return true;
      }
      if constexpr (a_reduction_joins_its_chunks<Plain, name, P...>::value) {
            if (reduction_of_vars_on_the_tape_is_taken(p...)) {
                  return true;
            }
      }
      if constexpr (a_poisson_binomial_carries_its_row<Plain, name, P...>::value) {
            if (poisson_binomial_row_is_carried(p...)) {
                  return true;
            }
      }
      if constexpr (a_categorical_logit_reads_its_beta<Plain, name, P...>::value) {
            if (categorical_logit_beta_is_read(p...)) {
                  return true;
            }
      }
      if constexpr (a_matrix_reduction_reads_its_vars<Plain, name, P...>::value) {
            if (matrix_reduction_is_taken<name>(p...)) {
                  return true;
            }
      }
      b03_reject_unchunked_call_if_cut<name>(p...);
      return false;

}
template <typename Plain, ::nico::chunked_var::call name, bool propto, typename F, typename... P>
inline result_of_every_call_taken<Plain, name> every_call_taken(const F& f,
                                                                const P&... p) {

      namespace ac = ::nico::auto_chunking;
      const auto report_call_path = [](const bool by_own_body, const bool not_by_own_body_special) {
            if (!ac::reports()) return;
            auto& st_rep = ac::state_of_this_thread();
            if constexpr (ac::is_nico_origin_call<name>() || name == ::nico::chunked_var::call::of_a_sum_over_rows) {
                  ++st_rep.reported_nico_calls;
            } else if (not_by_own_body_special) {
                  ++st_rep.reported_stan_calls_not_by_own_body;
            } else if (by_own_body) {
                  ++st_rep.reported_stan_calls_by_own_body;
            } else {
                  ++st_rep.reported_stan_elem_or_scalar_glm;
            }
      };
      //// (the N x N family of a GP: worked as N x N doubles in tiles of ordinary arithmetic, also
      ////  for a Stan call of an A1 build once its rows are cut into chunks; there the expansion and the distances
      ////  kept between evaluations stay off, and the densities and the GLMs below stay on Stan's own body)
      if constexpr (a_reduction_joins_its_chunks<Plain, name, P...>::value) {
            if (reduction_of_vars_on_the_tape_is_taken(p...)) {
                  report_call_path(true, false);
                  return reduction_of_vars_on_the_tape_taken<name>(p...);
            }
      }
      if constexpr (a_poisson_binomial_carries_its_row<Plain, name, P...>::value) {
            if (poisson_binomial_row_is_carried(p...)) {
                  report_call_path(true, false);
                  return poisson_binomial_row_carried_taken<name>(p...);
            }
      }
      if constexpr (a_categorical_logit_reads_its_beta<Plain, name, P...>::value) {
            if (categorical_logit_beta_is_read(p...)) {
                  report_call_path(true, false);
                  return categorical_logit_beta_read(p...);
            }
      }
      if constexpr (a_matrix_reduction_reads_its_vars<Plain, name, P...>::value) {
            if (matrix_reduction_is_taken<name>(p...)) {
                  report_call_path(true, false);
                  return matrix_reduction_taken<name>(p...);
            }
      }
      constexpr bool gp_shortcuts_of_the_call = ac::is_nico_origin_call<name>();
      if (gp_shortcuts_of_the_call || !ac::stan_calls_chunking_only() || ac::chunking_is_on()) {
            if constexpr (call_is_gp_exp_quad_cov<Plain, name, P...>::value) {
                  if (gp_cov_call_is_taken(p...)) {
                        report_call_path(false, true);
                        if (gp_shortcuts_of_the_call || !ac::stan_calls_chunking_only()) {
                              return gp_cov_call_taken<true>(p...);
                        }
                        return gp_cov_call_taken<false>(p...);
                  }
            }
            if constexpr (call_is_gp_add_diag<Plain, name, P...>::value) {
                  if (gp_add_diag_is_taken(p...)) { report_call_path(false, true); return gp_add_diag_taken(p...); }
            }
            if constexpr (call_is_gp_cholesky<Plain, name, P...>::value) {
                  if (gp_chol_call_is_taken(p...)) {
                        report_call_path(false, true);
                        return gp_chol_call_taken<name == ::nico::chunked_var::call::of_nico_cholesky_decompose>(p...);
                  }
            }
            if constexpr (call_is_gp_multiply_vec<Plain, name, P...>::value) {
                  if (gp_multiply_vec_is_taken(p...)) { report_call_path(false, true); return gp_multiply_vec_taken(p...); }
            }
            if constexpr (call_is_gp_multiply_mat<Plain, name, P...>::value) {
                  if (gp_multiply_mat_is_taken(p...)) { report_call_path(false, true); return gp_multiply_mat_taken(p...); }
            }
            if constexpr (call_is_gp_mdivide_vec<Plain, name, P...>::value) {
                  if (gp_mdivide_vec_is_taken(p...)) { report_call_path(false, true); return gp_mdivide_vec_taken(p...); }
            }
            if constexpr (call_is_gp_mdivide_mat<Plain, name, P...>::value) {
                  if (gp_mdivide_mat_is_taken(p...)) { report_call_path(false, true); return gp_mdivide_mat_taken(p...); }
            }
            if constexpr (call_is_gp_diagonal<Plain, name, P...>::value) {
                  if (gp_diagonal_is_taken(p...)) { report_call_path(false, true); return gp_diagonal_taken(p...); }
            }
            if constexpr (call_is_gp_mnc<Plain, name, P...>::value) {
                  if (gp_mnc_is_taken(p...)) { report_call_path(false, true); return gp_mnc_taken<propto>(p...); }
            }
            if constexpr (call_is_gp_mn<Plain, name, P...>::value) {
                  if (gp_mn_is_taken(p...)) { report_call_path(false, true); return gp_mn_taken<propto>(p...); }
            }
      }
#ifdef NICOSTAN_A4_FUSED
      if (ac::is_nico_origin_call<name>() || !ac::stan_calls_chunking_only()) {
            if constexpr (call_is_gp_glm<Plain, name, P...>::value) {
                  if (gp_glm_is_taken(p...) && gp_glm_args_ok<name>(p...)) {
                        report_call_path(false, true);
                        return gp_glm_taken<name, propto>(p...);
                  }
            }
      }
#endif
      if constexpr (call_is_array_of_vectors_density<Plain, name, P...>::value) {
            if (array_of_vectors_density_is_taken<name>(p...)) {
                  report_call_path(true, false);
                  return array_of_vectors_density_taken<Plain, name, propto>(f, p...);
            }
      }
      if constexpr (call_is_categorical_logit_glm<Plain, name, P...>::value) {
            if (categorical_logit_glm_is_taken(p...)) {
                  report_call_path(true, false);
                  return categorical_logit_glm_taken<Plain, name, propto>(f, p...);
            }
      }
      if constexpr (call_is_cut_multinomial_family<Plain, name, P...>::value) {
            if (cut_multinomial_family_is_taken<name>(p...)) {
                  report_call_path(true, false);
                  return cut_multinomial_family_taken<Plain, name, propto>(p...);
            }
      }
      if constexpr (call_is_cut_lkj_corr_cholesky<Plain, name, P...>::value) {
            if (cut_lkj_corr_cholesky_is_taken(p...)) {
                  report_call_path(true, false);
                  return cut_lkj_corr_cholesky_taken<Plain, name, propto>(p...);
            }
      }
      if constexpr (call_is_ordered_aov_density<Plain, name, P...>::value) {
            if (ordered_aov_density_is_taken<name>(p...)) {
                  report_call_path(true, false);
                  return ordered_aov_density_taken<Plain, name, propto>(f, p...);
            }
      }
      if constexpr (call_is_multi_gp_density<Plain, name, P...>::value) {
            if (multi_gp_density_is_taken<name>(p...)) {
                  report_call_path(true, false);
                  return multi_gp_density_taken<Plain, name, propto>(f, p...);
            }
      }
      if constexpr (call_is_held_matrix_density<Plain, name, P...>::value) {
            if (held_matrix_density_is_taken<name>(p...)) {
                  report_call_path(true, false);
                  return held_matrix_density_taken<Plain, name, propto>(f, p...);
            }
      }
      if constexpr (any_plain_var_eigen<P...>()) {
            if (!ac::chunking_is_on()) {
                  if constexpr (std::is_same<Plain, std::vector<int>>::value
                                && (name == ::nico::chunked_var::call::of_sort_indices_asc
                                    || name == ::nico::chunked_var::call::of_sort_indices_desc)) {
                        return indices_of_stans_own_body(f(as_stan_map_if_c1(p)...));
                  } else {
                        return Plain(f(as_stan_map_if_c1(p)...));
                  }
            }
      }
      if constexpr (sizeof...(P) == 1 && std::is_same<Plain, stan::math::var>::value
                    && (name == ::nico::chunked_var::call::of_max || name == ::nico::chunked_var::call::of_min || name == ::nico::chunked_var::call::of_sum
                        || name == ::nico::chunked_var::call::of_mean || name == ::nico::chunked_var::call::of_log_sum_exp)
                    && ((std::is_same<std::decay_t<P>,
                                      Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                         || std::is_same<std::decay_t<P>,
                                         Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) && ...)) {
            if (ac::tail_row_fold_of_this_thread != nullptr) {
                  auto& aux = *ac::tail_row_fold_of_this_thread;
                  if (aux.active_row_slice_slot >= 0) {
                        using arg_t = std::decay_t<decltype((p, ...))>;
                        using arg_storage = std::conditional_t<
                            std::is_same<arg_t,
                                         Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value,
                            Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>,
                            ac::var_vector_storage>;
                        const auto& arg_st = (reinterpret_cast<const arg_storage&>(p), ...);
                        const int slot_idx = aux.active_row_slice_slot;
                        auto& rs = aux.row_slices[static_cast<std::size_t>(slot_idx)];
                        if (rs.evaluation == ac::state_of_this_thread().evaluations
                            && arg_st.nico_holds_an_operation()
                            && rs.view_op >= 0
                            && arg_st.nico_operation() == static_cast<std::uintptr_t>(rs.view_op + 1)
                            && rs.cols >= 1) {
                              const long row_i = rs.current_row;
                              const long R = rs.rows;
                              const long C = rs.cols;
                              if (rs.view_unshared) rs.view_reusable = true;
                              long* cached_slot = nullptr;
                              if constexpr (name == ::nico::chunked_var::call::of_max) cached_slot = &rs.reduced_max_op;
                              else if constexpr (name == ::nico::chunked_var::call::of_min) cached_slot = &rs.reduced_min_op;
                              else if constexpr (name == ::nico::chunked_var::call::of_sum) cached_slot = &rs.reduced_sum_op;
                              else if constexpr (name == ::nico::chunked_var::call::of_mean) cached_slot = &rs.reduced_mean_op;
                              else cached_slot = &rs.reduced_lse_op;
                              if (*cached_slot < 0) {
                                    const int saved_slot = aux.active_row_slice_slot;
                                    aux.active_row_slice_slot = -1;
                                    using dep_vec_t
                                        = std::conditional_t<sizeof...(P) != 0, ac::var_vector, Plain>;
                                    dep_vec_t acc;
                                    ac::storage_of(acc).nico_hold(rs.col_ops[0], R);
                                    if (C == 1) {
                                          // 1-column reduction is identity on column 0
                                    } else if constexpr (name == ::nico::chunked_var::call::of_max) {
                                          for (long j = 1; j < C; j++) {
                                                dep_vec_t cj;
                                                ac::storage_of(cj).nico_hold(rs.col_ops[j], R);
                                                if (ac::stan_calls_chunking_only()) {
                                                      acc = row_slice_std_extremum<true>::apply(acc, cj);
                                                } else {
                                                      acc = stan::math::fmax(acc, cj);
                                                }
                                          }
                                    } else if constexpr (name == ::nico::chunked_var::call::of_min) {
                                          for (long j = 1; j < C; j++) {
                                                dep_vec_t cj;
                                                ac::storage_of(cj).nico_hold(rs.col_ops[j], R);
                                                if (ac::stan_calls_chunking_only()) {
                                                      acc = row_slice_std_extremum<false>::apply(acc, cj);
                                                } else {
                                                      acc = stan::math::fmin(acc, cj);
                                                }
                                          }
                                    } else if constexpr (name == ::nico::chunked_var::call::of_sum || name == ::nico::chunked_var::call::of_mean) {
                                          for (long j = 1; j < C; j++) {
                                                dep_vec_t cj;
                                                ac::storage_of(cj).nico_hold(rs.col_ops[j], R);
                                                acc = stan::math::add(acc, cj);
                                          }
                                          if constexpr (name == ::nico::chunked_var::call::of_mean) {
                                                if (ac::stan_calls_chunking_only()) {
                                                      acc = stan::math::divide(acc, static_cast<double>(C));
                                                } else {
                                                      acc = stan::math::multiply(
                                                          acc, 1.0 / static_cast<double>(C));
                                                }
                                          }
                                    } else if constexpr (name == ::nico::chunked_var::call::of_log_sum_exp) {
                                          if (!ac::stan_calls_chunking_only() && C == 2) {
                                                dep_vec_t c1;
                                                ac::storage_of(c1).nico_hold(rs.col_ops[1], R);
                                                acc = stan::math::log_sum_exp(acc, c1);
                                          } else {
                                                dep_vec_t m_vec = acc;
                                                for (long j = 1; j < C; j++) {
                                                      dep_vec_t cj;
                                                      ac::storage_of(cj).nico_hold(rs.col_ops[j], R);
                                                      m_vec = stan::math::fmax(m_vec, cj);
                                                }
                                                dep_vec_t sum_exp
                                                    = stan::math::exp(stan::math::subtract(acc, m_vec));
                                                for (long j = 1; j < C; j++) {
                                                      dep_vec_t cj;
                                                      ac::storage_of(cj).nico_hold(rs.col_ops[j], R);
                                                      sum_exp = stan::math::add(
                                                          sum_exp,
                                                          stan::math::exp(stan::math::subtract(cj, m_vec)));
                                                }
                                                acc = stan::math::add(m_vec, stan::math::log(sum_exp));
                                          }
                                    }
                                    aux.active_row_slice_slot = saved_slot;
                                    *cached_slot = static_cast<long>(ac::storage_of(acc).nico_operation()) - 1;
                              }
                              report_call_path(false, !ac::stan_calls_chunking_only());
                              return ac::row_of_an_operation(*cached_slot, row_i);
                        }
                  }
            }
      }
      if constexpr (call_is_a_vector_of_a_held_array<Plain, name, P...>::value) {
            if (ac::state_of_this_thread().inside == 0 && ac::evaluation_runs() && (ac::is_a_held_array(p)
            && ...)) {
                  return vector_of_a_held_array<Plain>(p...);
            }
      }
      if constexpr (call_is_an_array_of_a_held_operation<Plain, name, P...>::value) {
            return ac::held_array_of(p...);
      } else if constexpr (name == ::nico::chunked_var::call::of_row && sizeof...(P) == 2
                    && std::is_same<Plain, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            return row_call_taken(p...);
      } else if constexpr (call_is_a_diagonal_product<Plain, name, P...>::value) {
            return diagonal_product_taken(p...);
      } else if constexpr (call_is_a_diag_pre_multiply<Plain, name, P...>::value) {
            return diag_pre_multiply_taken(p...);
      } else if constexpr (call_is_rows_dot_self<Plain, name, P...>::value) {
            return rows_dot_self_taken(p...);
      } else if constexpr (call_is_columns_dot_self<Plain, name, P...>::value) {
            return columns_dot_self_taken(p...);
      } else if constexpr (call_is_columns_dot_product<Plain, name, P...>::value) {
            return columns_dot_product_taken(p...);
      } else if constexpr (call_is_crossprod_like<Plain, name, P...>::value) {
            if (crossprod_like_is_taken<name>(p...)) return crossprod_like_taken<name>(p...);
            if constexpr (call_is_held_matrix_linalg<Plain, name, P...>::value) {
                  if (held_matrix_linalg_is_taken<name>(p...)) {
                        return held_matrix_linalg_taken<Plain, name, propto>(f, p...);
                  }
            }
            b03_reject_unchunked_call_if_cut<name>(p...); return Plain(f(p...));
      } else if constexpr (call_is_rep_scalar<Plain, name, P...>::value) {
            return rep_scalar_taken<Plain, name>(p...);
      } else if constexpr (call_is_rep_scalar_2d<Plain, name, P...>::value) {
            return rep_scalar_2d_taken(p...);
      } else if constexpr (call_is_rep_small_vec<Plain, name, P...>::value) {
            return rep_small_vec_taken(p...);
      } else if constexpr (call_is_held_composed_1d<Plain, name, P...>::value) {
            return held_composed_1d_taken<name>(p...);
      } else if constexpr (call_is_held_reverse<Plain, name, P...>::value) {
            return held_reverse_taken<Plain>(p...);
      } else if constexpr (call_is_held_sort<Plain, name, P...>::value) {
            return held_sort_taken<Plain, name>(p...);
      } else if constexpr (call_is_held_sub_col_row<Plain, name, P...>::value) {
            return held_sub_col_row_taken<Plain, name>(p...);
      } else if constexpr (call_is_held_to_array_2d<Plain, name, P...>::value) {
            return held_to_array_2d_taken(p...);
      } else if constexpr (call_is_held_flatten_matrix<Plain, name, P...>::value) {
            return held_flatten_matrix_taken<Plain>(p...);
      } else if constexpr (call_is_held_matrix_reduction<Plain, name, P...>::value) {
            return held_matrix_reduction_taken<name>(p...);
      } else if constexpr (call_is_held_softmax<Plain, name, P...>::value) {
            return held_softmax_taken<Plain, name>(p...);
      } else if constexpr (call_is_held_matrix_prod<Plain, name, P...>::value) {
            return held_matrix_prod_taken(p...);
      } else if constexpr (call_is_held_matrix_pair_reduction<Plain, name, P...>::value) {
            return held_matrix_pair_reduction_taken<name>(p...);
      } else if constexpr (call_is_held_rep_matrix_scalar<Plain, name, P...>::value) {
            return held_rep_matrix_scalar_taken(p...);
      } else if constexpr (call_is_held_diagonal<Plain, name, P...>::value) {
            return held_diagonal_taken(p...);
      } else if constexpr (call_is_held_add_diag<Plain, name, P...>::value) {
            return held_add_diag_taken(p...);
      } else if constexpr (call_is_held_unary_plus<Plain, name, P...>::value) {
            return held_unary_plus_taken<Plain>(p...);
      } else if constexpr (call_is_held_trace<Plain, name, P...>::value) {
            return held_trace_taken(p...);
      } else if constexpr (call_is_held_quantile<Plain, name, P...>::value) {
            return held_quantile_taken<Plain>(p...);
      } else if constexpr (call_is_held_mdivide_right_tri_low<Plain, name, P...>::value) {
            return held_mdivide_right_tri_low_taken(p...);
      } else if constexpr (call_is_held_mdivide_left_tri_low_wide<Plain, name, P...>::value) {
            return held_mdivide_left_tri_low_wide_taken(p...);
      } else if constexpr (call_is_a_vector_transpose<Plain, name, P...>::value) {
            return vector_transpose_taken<Plain>(p...);
      } else if constexpr (row_binary_name<name, P...>::value
                           && std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            return row_binary_taken<Plain, name>(p...);
      } else if constexpr (call_is_a_scaled_vector<Plain, name, P...>::value) {
            return scaled_vector_taken<Plain>(p...);
      } else if constexpr (call_is_a_vector_slice<Plain, name, P...>::value) {
            return vector_slice_taken<Plain, name>(p...);
      } else if constexpr (call_is_a_vector_reshape<Plain, name, P...>::value) {
            return vector_reshape_taken(p...);
      } else if constexpr (call_is_a_vector_append<Plain, name, P...>::value) {
            return vector_append_taken<Plain>(p...);
      } else if constexpr (call_is_a_2d_array_append<Plain, name, P...>::value) {
            return array_2d_append_taken<Plain>(p...);
#ifdef NICOSTAN_A4_FUSED
      } else if constexpr (call_is_rows_of_mean_plus_random_effects<Plain, name, P...>::value) {
            if (!ac::stan_calls_chunking_only()) return rows_of_mean_plus_random_effects_taken(p...);
            b03_reject_unchunked_call_if_cut<name>(p...);
            return Plain(f(p...));
      } else if constexpr (call_is_two_compartment_exponents_and_coefficients<Plain, name, P...>::value) {
            if (!ac::stan_calls_chunking_only()) return two_compartment_exponents_and_coefficients_taken(p...);
            b03_reject_unchunked_call_if_cut<name>(p...);
            return Plain(f(p...));
      } else if constexpr (call_is_sum_of_exponentials_by_group<Plain, name, P...>::value) {
            if (!ac::stan_calls_chunking_only()) return sum_of_exponentials_by_group_taken(p...);
            b03_reject_unchunked_call_if_cut<name>(p...);
            return Plain(f(p...));
#endif
      } else if constexpr (call_is_a_matrix_times_numbers<Plain, name, P...>::value) {
            if (matrix_times_numbers_is_taken(p...)) return matrix_times_numbers_taken<Plain, name>(p...);
            if (held_small_left_wide_right_is_taken<Plain>(p...)) {
                  return held_small_left_wide_right_taken<Plain>(p...);
            }
            return held_contracted_taken<Plain>(p...);
      } else if constexpr (call_is_numbers_times_a_small_matrix<Plain, name, P...>::value) {
            if (held_small_left_wide_right_is_taken<Plain>(p...)) {
                  return held_small_left_wide_right_taken<Plain>(p...);
            }
            if (numbers_times_a_small_matrix_is_taken(p...)) {
                  return numbers_times_a_small_matrix_taken<Plain, name>(p...);
            }
            return held_contracted_taken<Plain>(p...);
      } else if constexpr (call_is_a_matrix_product<Plain, name, P...>::value) {
            if (product_by_stretches_is_taken<Plain>(p...)) return product_by_stretches_taken<Plain>(p...);
            if (held_small_left_wide_right_is_taken<Plain>(p...)) {
                  return held_small_left_wide_right_taken<Plain>(p...);
            }
            if (matrix_product_is_taken(p...)) return matrix_product_taken<Plain, name>(p...);
            if (held_contracted_is_taken<Plain>(p...)) return held_contracted_taken<Plain>(p...);
            return held_outer_product_taken<Plain, name>(p...);
      } else if constexpr (call_is_held_mixed_product<Plain, name, P...>::value) {
            if (held_small_left_wide_right_is_taken<Plain>(p...)) {
                  return held_small_left_wide_right_taken<Plain>(p...);
            }
            if (held_contracted_is_taken<Plain>(p...)) return held_contracted_taken<Plain>(p...);
            if (held_outer_product_is_taken<Plain>(p...)) {
                  return held_outer_product_taken<Plain, name>(p...);
            }
            return held_tall_double_expr_times_var_taken<Plain>(p...);
      } else if constexpr (call_is_held_trace_quad_form<Plain, name, P...>::value) {
            return held_trace_quad_form_taken(p...);
      } else if constexpr (call_is_rows_dot_product<Plain, name, P...>::value) {
            return rows_dot_product_taken(p...);
      } else if constexpr (every_call_makes_a_row_product<Plain>::value
                           && (name == ::nico::chunked_var::call::of_multiply || name == ::nico::chunked_var::call::of_nico_multiply
                               || name == ::nico::chunked_var::call::of_mdivide_right || name == ::nico::chunked_var::call::of_mdivide_right_spd
                               || name == ::nico::chunked_var::call::of_mdivide_right_tri_low)) {
            if constexpr (call_is_held_matrix_linalg<Plain, name, P...>::value) {
                  if (held_matrix_linalg_is_taken<name>(p...)) {
                        return held_matrix_linalg_taken<Plain, name, propto>(f, p...);
                  }
            }
            b03_reject_unchunked_call_if_cut<name>(p...); return Plain(f(p...));
      } else if constexpr (name == ::nico::chunked_var::call::of_col && sizeof...(P) == 2
                    && std::is_same<Plain, ac::var_vector>::value) {
            return column_call_taken(p...);
      } else if constexpr (std::is_same<Plain, ac::var_matrix>::value) {
            if constexpr (matrix_call_is_a_replication<name, P...>::value) {
                  return replication_taken(p...);
            } else if constexpr (matrix_call_is_a_transpose<name, P...>::value) {
                  return transpose_taken(p...);
            } else if constexpr (matrix_call_is_a_block<name, P...>::value) {
                  return block_taken(p...);
            } else if constexpr (matrix_call_is_an_append_of_columns<name, P...>::value) {
                  return append_of_columns_taken(p...);
            } else if constexpr (matrix_call_is_an_append_of_rows<name, P...>::value) {
                  return append_of_rows_taken(p...);
            } else if constexpr (matrix_call_has_column_operands<name, P...>::value) {
                  return matrix_call_taken<name, propto>(f, p...);
            } else if constexpr (matrix_call_is_pointwise_of_one<name, P...>::value) {
                  return pointwise_matrix_call_taken<name, propto>(f, p...);
            } else if constexpr (call_is_held_matrix_linalg<Plain, name, P...>::value) {
                  if (held_matrix_linalg_is_taken<name>(p...)) {
                        return held_matrix_linalg_taken<Plain, name, propto>(f, p...);
                  }
                  b03_reject_unchunked_call_if_cut<name>(p...); return Plain(f(p...));
            } else {
                  b03_reject_unchunked_call_if_cut<name>(p...); return Plain(f(p...));
            }
      } else if constexpr (!ac::kernel_of<name>::exists) {
            if constexpr (call_is_held_matrix_linalg<Plain, name, P...>::value) {
                  if (held_matrix_linalg_is_taken<name>(p...)) {
                        return held_matrix_linalg_taken<Plain, name, propto>(f, p...);
                  }
            }
#ifdef NICOSTAN_A4_FUSED
            if constexpr (name == ::nico::chunked_var::call::of_ordered_logistic_lpmf && sizeof...(P) == 3
                          && std::is_same<Plain, stan::math::var>::value) {
                  if (!ac::stan_calls_chunking_only()) {
                        ac::operand bo[3];
                        int bi = 0;
                        (((void)ac::bind_the_call_operand<name>(bo[bi], p, bi), ++bi), ...);
                        const long R = ac::rows_of_the_cut(bo, 3);
                        ac::operand x_op;
                        ac::operand a_op;
                        ac::operand b_op;
                        if (ac::rows_are_cut(R)
                            && ac::unpack_glm_predictor(bo[1], R, x_op, a_op, b_op, true)
                            && ac::is_one(a_op)
                            && bo[2].rows >= 1 && (ac::is_one(bo[0]) || bo[0].rows == R)) {
                              if (ac::has_adjoints(a_op) || a_op.number != 0.0) {
                                    const long C = bo[2].rows;
                                    const double a_val = ac::number_of(a_op);
                                    if (!ac::has_adjoints(a_op) && bo[2].kind == ac::small_numbers) {
                                          double* sd = ac::numbers_kept_for_a_read(C);
                                          for (long ci = 0; ci < C; ci++) {
                                                sd[ci] = bo[2].numbers[ci * bo[2].stride] - a_val;
                                          }
                                          bo[2] = ac::operand();
                                          bo[2].kind = ac::small_numbers;
                                          bo[2].numbers = sd;
                                          bo[2].rows = C;
                                          bo[2].stride = 1;
                                    } else {
                                          stan::math::var* sv = ac::vars_kept_for_a_read(C);
                                          const stan::math::var a_v = (a_op.kind == ac::one_var)
                                              ? stan::math::var(a_op.node) : stan::math::var(a_val);
                                          for (long ci = 0; ci < C; ci++) {
                                                const stan::math::var ck = (bo[2].kind == ac::small_vars)
                                                    ? bo[2].vars[ci * bo[2].stride]
                                                    : stan::math::var(
                                                          bo[2].numbers[ci * bo[2].stride]);
                                                sv[ci] = ck - a_v;
                                          }
                                          bo[2] = ac::operand();
                                          bo[2].kind = ac::small_vars;
                                          bo[2].vars = sv;
                                          bo[2].rows = C;
                                          bo[2].stride = 1;
                                    }
                              }
                              ac::operand g[4] = {bo[0], x_op, b_op, bo[2]};
                              if (ac::kernel_of<::nico::chunked_var::call::of_ordered_logistic_glm_lpmf>::template
                                  takes<Plain>(g, 4)) {
                                    report_call_path(false, true);
                                    return take_autofused_glm_closing<
                                        Plain, ::nico::chunked_var::call::of_ordered_logistic_glm_lpmf, propto>(g, 4);
                              }
                        }
                  }
            }
#endif
            //// (never reached: every_call_is_taken is false for a name with no operation)
            b03_reject_unchunked_call_if_cut<name>(p...); return Plain(f(p...));
      } else {
      static_assert(sizeof...(P) <= ac::max_operands, "more operands than an operation holds");
      static_assert(sizeof(F) <= 16 && std::is_trivially_copyable<F>::value, "the call is one empty lambda");
      ac::operand bound_operands[sizeof...(P)];
      int bound_index = 0;
      (((void)ac::bind_the_call_operand<name>(bound_operands[bound_index], p, bound_index), ++bound_index), ...);
#ifdef NICOSTAN_A4_FUSED
      if constexpr (std::is_same<Plain, stan::math::var>::value
                    && (name == ::nico::chunked_var::call::of_bernoulli_logit_lpmf
                        || name == ::nico::chunked_var::call::of_nico_bernoulli_logit_lpmf
                        || name == ::nico::chunked_var::call::of_poisson_log_lpmf
                        || name == ::nico::chunked_var::call::of_normal_lpdf
                        || name == ::nico::chunked_var::call::of_student_t_lpdf
                        || name == ::nico::chunked_var::call::of_weibull_lpdf
                        || name == ::nico::chunked_var::call::of_weibull_lccdf)) {
            const long R = ac::rows_of_the_cut(bound_operands, static_cast<int>(sizeof...(P)));
            if ((!ac::stan_calls_chunking_only() || ac::is_nico_origin_call<name>())
                && ac::rows_are_cut(R)) {
                  ac::operand x_op;
                  ac::operand a_op;
                  ac::operand b_op;
                  if constexpr ((name == ::nico::chunked_var::call::of_bernoulli_logit_lpmf
                                 || name == ::nico::chunked_var::call::of_nico_bernoulli_logit_lpmf)
                                && sizeof...(P) == 2) {
                        constexpr ::nico::chunked_var::call glm_name = name == ::nico::chunked_var::call::of_nico_bernoulli_logit_lpmf
                            ? ::nico::chunked_var::call::of_nico_bernoulli_logit_glm_lpmf
                            : ::nico::chunked_var::call::of_bernoulli_logit_glm_lpmf;
                        if (ac::unpack_glm_predictor(bound_operands[1], R, x_op, a_op, b_op, true)
                            && (ac::is_one(bound_operands[0]) || bound_operands[0].rows == R)) {
                              ac::operand g[4] = {bound_operands[0], x_op, a_op, b_op};
                              if (ac::kernel_of<glm_name>::template takes<Plain>(g, 4)) {
                                    report_call_path(false, true);
                                    return take_autofused_glm_closing<Plain, glm_name, propto>(g, 4);
                              }
                        }
                  } else if constexpr (name == ::nico::chunked_var::call::of_poisson_log_lpmf && sizeof...(P) == 2) {
                        if (ac::unpack_glm_predictor(bound_operands[1], R, x_op, a_op, b_op, true)
                            && (ac::is_one(bound_operands[0]) || bound_operands[0].rows == R)) {
                              ac::operand g[4] = {bound_operands[0], x_op, a_op, b_op};
                              if (ac::kernel_of<::nico::chunked_var::call::of_poisson_log_glm_lpmf>::template
                                  takes<Plain>(g, 4)) {
                                    report_call_path(false, true);
                                    return take_autofused_glm_closing<
                                        Plain, ::nico::chunked_var::call::of_poisson_log_glm_lpmf, propto>(g, 4);
                              }
                        }
                  } else if constexpr (name == ::nico::chunked_var::call::of_normal_lpdf && sizeof...(P) == 3) {
                        if (ac::unpack_glm_predictor(bound_operands[1], R, x_op, a_op, b_op, true)
                            && (ac::is_one(bound_operands[0]) || bound_operands[0].rows == R)
                            && (ac::is_one(bound_operands[2]) || bound_operands[2].rows == R)) {
                              ac::operand g[5] = {bound_operands[0], x_op, a_op, b_op, bound_operands[2]};
                              if (ac::kernel_of<::nico::chunked_var::call::of_normal_id_glm_lpdf>::template
                                  takes<Plain>(g, 5)) {
                                    report_call_path(false, true);
                                    return take_autofused_glm_closing<
                                        Plain, ::nico::chunked_var::call::of_normal_id_glm_lpdf, propto>(g, 5);
                              }
                        }
                  } else if constexpr (name == ::nico::chunked_var::call::of_student_t_lpdf && sizeof...(P) == 4) {
                        if (ac::unpack_glm_predictor(bound_operands[2], R, x_op, a_op, b_op, true)
                            && (ac::is_one(bound_operands[0]) || bound_operands[0].rows == R)) {
                              ac::operand g[6] = {bound_operands[0], x_op, a_op, b_op,
                                                  bound_operands[1], bound_operands[3]};
                              if (ac::closing_student_t_glm::template takes<Plain>(g, 6)) {
                                    report_call_path(false, true);
                                    return take_autofused_glm_struct<
                                        Plain, ac::closing_student_t_glm,
                                        ::nico::chunked_var::call::of_student_t_lpdf, propto>(g, 6);
                              }
                        }
                  } else if constexpr (name == ::nico::chunked_var::call::of_weibull_lpdf && sizeof...(P) == 3) {
                        if (ac::unpack_exp_glm_predictor(bound_operands[2], R, x_op, a_op, b_op)
                            && (ac::is_one(bound_operands[0]) || bound_operands[0].rows == R)) {
                              ac::operand log_y_zero;
                              log_y_zero.number = 0.0;
                              ac::operand g[6] = {bound_operands[0], x_op, a_op, b_op,
                                                  bound_operands[1], log_y_zero};
                              if (ac::closing_weibull_glm<false>::template takes<Plain>(g, 6)) {
                                    report_call_path(false, true);
                                    return take_autofused_glm_struct<
                                        Plain, ac::closing_weibull_glm<false>,
                                        ::nico::chunked_var::call::of_weibull_lpdf, propto>(g, 6);
                              }
                        }
                  } else if constexpr (name == ::nico::chunked_var::call::of_weibull_lccdf && sizeof...(P) == 3) {
                        if (ac::unpack_exp_glm_predictor(bound_operands[2], R, x_op, a_op, b_op)
                            && (ac::is_one(bound_operands[0]) || bound_operands[0].rows == R)) {
                              ac::operand log_y_zero;
                              log_y_zero.number = 0.0;
                              ac::operand g[6] = {bound_operands[0], x_op, a_op, b_op,
                                                  bound_operands[1], log_y_zero};
                              if (ac::closing_weibull_glm<true>::template takes<Plain>(g, 6)) {
                                    report_call_path(false, true);
                                    return take_autofused_glm_struct<
                                        Plain, ac::closing_weibull_glm<true>,
                                        ::nico::chunked_var::call::of_weibull_lccdf, propto>(g, 6);
                              }
                        }
                  }
            }
      }
#endif
      [[maybe_unused]] bool has_bv_bridge = false;
      if constexpr ((name == ::nico::chunked_var::call::of_multiply || name == ::nico::chunked_var::call::of_nico_multiply) && sizeof...(P) == 2) {
            ac::read_the_vector_of_a_product_whole(bound_operands, true);
      }
#ifdef NICOSTAN_A4_FUSED
      if constexpr (name == ::nico::chunked_var::call::of_nico_proportional_hazards_log_likelihood_with_a_piecewise_linear_baseline_hazard_on_a_grid
                    && sizeof...(P) == 7) {
            ac::read_the_vectors_of_proportional_hazards_whole(bound_operands, true);
      } else if constexpr (
          (name == ::nico::chunked_var::call::of_nico_bernoulli_logit_glm_with_a_tensor_product_basis_lpmf
           || name == ::nico::chunked_var::call::of_nico_bernoulli_probit_glm_with_a_tensor_product_basis_lpmf)
          && sizeof...(P) == 7) {
            ac::read_the_small_tensor_product_operands_whole(bound_operands, true);
      } else if constexpr (
          name == ::nico::chunked_var::call::of_nico_dot_product_exp_of_affine_predictor_by_column && sizeof...(P) == 6) {
            ac::read_the_small_dot_exp_operands_whole<false>(bound_operands, true);
      } else if constexpr (
          name == ::nico::chunked_var::call::of_nico_dot_product_exp_of_affine_predictor_at_quadrature_nodes_by_column
          && sizeof...(P) == 8) {
            ac::read_the_small_dot_exp_operands_whole<true>(bound_operands, true);
      } else if constexpr (name == ::nico::chunked_var::call::of_nico_ordered_logistic_lpmf && sizeof...(P) == 3) {
#else
      if constexpr (name == ::nico::chunked_var::call::of_nico_ordered_logistic_lpmf && sizeof...(P) == 3) {
#endif
            ac::read_the_small_ordered_logistic_cuts_whole(bound_operands, true);
      } else if constexpr (ac::broadcast_vector_operand_index(name) >= 0) {
            constexpr int bidx = ac::broadcast_vector_operand_index(name);
            if constexpr (bidx < static_cast<int>(sizeof...(P))) {
                  has_bv_bridge = ac::unwrap_broadcast_held_vector(bound_operands[bidx]);
            }
      } else if constexpr (ac::stan_glm_falls_back_to_own_body<name>::value) {
            if (ac::stan_formulas_fall_back_to_own_body()
                || name == ::nico::chunked_var::call::of_neg_binomial_2_log_glm_lpmf
                || name == ::nico::chunked_var::call::of_binomial_logit_glm_lpmf) {
                  if constexpr (name == ::nico::chunked_var::call::of_ordered_logistic_glm_lpmf) {
                        if constexpr (sizeof...(P) == 4) {
                              has_bv_bridge = ac::unwrap_broadcast_held_vector(bound_operands[2]) || has_bv_bridge;
                              has_bv_bridge = ac::unwrap_broadcast_held_vector(bound_operands[3]) || has_bv_bridge;
                        }
                  } else if constexpr (name == ::nico::chunked_var::call::of_binomial_logit_glm_lpmf) {
                        if constexpr (sizeof...(P) == 5) {
                              has_bv_bridge = ac::unwrap_broadcast_held_vector(bound_operands[4]) || has_bv_bridge;
                        }
                  } else if constexpr (sizeof...(P) >= 4) {
                        has_bv_bridge = ac::unwrap_broadcast_held_vector(bound_operands[3]) || has_bv_bridge;
                  }
            }
      }
      //// (Stan's rank(append_row(x, t), rows(x) + 1), the number of the rows of x below t: read on x itself,
      ////  the appended column never run)
      [[maybe_unused]] bool rank_of_an_appended_value = false;
      [[maybe_unused]] double appended_value = 0.0;
      if constexpr (name == ::nico::chunked_var::call::of_rank && sizeof...(P) == 2) {
            ac::operand& v = bound_operands[0];
            if (!ac::stan_calls_chunking_only() && v.kind == ac::held_operation && v.stride == 1
                && v.positions == nullptr) {
                  const ac::operation& appended = ac::state_of_this_thread().pool[v.operation];
                  if (appended.name == static_cast<int>(::nico::chunked_var::call::of_append_row) && appended.n_operands == 2
                      && appended.source == 0 && ac::is_one(appended.operands[1])
                      && appended.forward == &ac::kernel_of_append_row::forward
                      && static_cast<long>(ac::number_of(bound_operands[1])) == appended.R) {
                        appended_value = ac::number_of(appended.operands[1]);
                        const ac::operand column = appended.operands[0];
                        v = column;
                        rank_of_an_appended_value = true;
                  } else if (appended.name == static_cast<int>(::nico::chunked_var::call::of_to_vector)
                             && appended.concatenates && appended.n_operands == 2
                             && appended.operands[0].leading == 0 && appended.operands[0].rows >= 1
                             && appended.operands[1].rows == 1
                             && static_cast<long>(ac::number_of(bound_operands[1])) == appended.R) {
                        const ac::operand& tail = appended.operands[1];
                        if (ac::is_one(tail)) {
                              appended_value = ac::number_of(tail);
                              v = appended.operands[0];
                              rank_of_an_appended_value = true;
                        } else if (tail.kind == ac::held_operation) {
                              const ac::operation& top = ac::state_of_this_thread().pool[tail.operation];
                              if (top.name == static_cast<int>(::nico::chunked_var::call::of_add) && top.n_operands == 2
                                  && top.R == 1 && ac::is_one(top.operands[0])
                                  && top.operands[1].kind == ac::one_number
                                  && top.operands[1].number == 0.0) {
                                    appended_value = ac::number_of(top.operands[0]);
                                    v = appended.operands[0];
                                    rank_of_an_appended_value = true;
                              }
                        }
                  }
            }
      }
      if constexpr (std::is_same<Plain, int>::value
                    || std::is_same<Plain, std::vector<int>>::value) {
            const ac::operand& o0 = bound_operands[0];
            if (o0.kind == ac::held_operation && o0.stride == 1 && o0.positions == nullptr) {
                  auto& s_th = ac::state_of_this_thread();
                  const ac::operation& h = s_th.pool[o0.operation];
                  const long R = h.R;
                  const long cur_eval = s_th.evaluations;
                  auto& cws = ac::workspace_of_the_chunks();
                  const double* vals_ptr = nullptr;
                  if (h.kept_values != nullptr && h.evaluation_of_the_kept_rows == cur_eval
                      && h.rows_kept == R) {
                        vals_ptr = h.kept_values;
                  }
#ifdef NICOSTAN_A4_FUSED
                  else if (cws.last_evaluated_vec_eval == cur_eval
                             && cws.last_evaluated_vec_rows == R
                             && cws.last_evaluated_vec_op == o0.operation) {
                        vals_ptr = cws.values_of_every_row_of_a_held_vector.data();
                  }
#endif
                  if (vals_ptr != nullptr) {
                        if constexpr (std::is_same<Plain, int>::value) {
                              const long s_idx = rank_of_an_appended_value
                                  ? 1L
                                  : static_cast<long>(ac::number_of(bound_operands[1]));
                              stan::math::check_range(
                                  "rank", "v", static_cast<int>(R), static_cast<int>(s_idx));
                              const double vs = rank_of_an_appended_value
                                  ? appended_value
                                  : vals_ptr[s_idx - 1];
                              const Eigen::Map<const Eigen::Array<double, -1, 1>> v_arr(
                                  vals_ptr, R);
                              Eigen::Index cnt = (v_arr < vs).count();
                              if (!rank_of_an_appended_value && vals_ptr[s_idx - 1] < vs) {
                                    --cnt;
                              }
                              report_call_path(false, rank_of_an_appended_value);
                              return static_cast<int>(cnt);
                        } else {
                              double* const numbers
                                  = ac::numbers_of_the_evaluation(4 + (R + 1) / 2);
                              int* const idxs = reinterpret_cast<int*>(numbers + 4);
                              sort_indices_of_values<name != ::nico::chunked_var::call::of_sort_indices_desc>(vals_ptr, R, idxs);
                              report_call_path(false, false);
                              return *new (numbers) ac::range_of_an_array<int>(idxs, static_cast<std::size_t>(R));
                        }
                  }
            }
      }
      if constexpr (name == ::nico::chunked_var::call::of_ordered_logistic_glm_lpmf
                     || name == ::nico::chunked_var::call::of_nico_ordered_logistic_glm_lpmf
                     || name == ::nico::chunked_var::call::of_poisson_log_glm_lpmf || name == ::nico::chunked_var::call::of_bernoulli_logit_glm_lpmf
                     || name == ::nico::chunked_var::call::of_nico_poisson_log_glm_lpmf
                     || name == ::nico::chunked_var::call::of_nico_bernoulli_logit_glm_lpmf
                     || name == ::nico::chunked_var::call::of_normal_id_glm_lpdf) {
            ac::connect_the_glm_predictor<name>(bound_operands);
      }
      if constexpr (name == ::nico::chunked_var::call::of_nico_bernoulli_logit_glm_with_coefficients_by_group_lpmf) {
            ac::connect_the_grouped_glm_predictor(bound_operands);
      }
      //// (a call of arithmetic of columns whose operands hold arithmetic made for it: one chain of arithmetic, A4 only per S04)
      if (!ac::stan_calls_chunking_only()) {
            if constexpr ((ac::step_of_the_call(name, static_cast<int>(sizeof...(P))) >= 0
                           || (sizeof...(P) == 1 && ac::call_ends_a_chain<name>::value))
                          && ac::is_a_column_of_var<Plain>::value) {
                  constexpr int arithmetic = ac::step_of_the_call(name, static_cast<int>(sizeof...(P)));
                  constexpr int step = arithmetic >= 0 ? arithmetic : ac::chain_function;
                  const long chained = ac::chain_in_one_operation(step, bound_operands, static_cast<int>(sizeof...(P)),
                                                                  &ac::function_of_the_call<name>);
                  if (chained >= 0) {
                        const bool non_scalar_chain = !ac::stan_calls_chunking_only()
                            && (name == ::nico::chunked_var::call::of_exp || name == ::nico::chunked_var::call::of_log || name == ::nico::chunked_var::call::of_Phi
                                || name == ::nico::chunked_var::call::of_erfc || name == ::nico::chunked_var::call::of_logit || name == ::nico::chunked_var::call::of_tanh
                                || name == ::nico::chunked_var::call::of_inv_Phi || name == ::nico::chunked_var::call::of_std_normal_log_qf);
                        report_call_path(false, non_scalar_chain);
                        Plain result;
                        ac::storage_of(result).nico_hold(static_cast<std::uintptr_t>(chained + 1),
                                                         ac::state_of_this_thread().pool[chained].R);
                        return result;
                  }
            }
            //// (a sum of a column and a product of two columns made for it: one operation x * y + z, A4 only per S04)
            if constexpr (name == ::nico::chunked_var::call::of_add && sizeof...(P) == 2 && ac::is_a_column_of_var<Plain>::value) {
                  const long fused = ac::product_added_in_one_operation(bound_operands);
                  if (fused >= 0) {
                        report_call_path(false, false);
                        Plain result;
                        ac::storage_of(result).nico_hold(static_cast<std::uintptr_t>(fused + 1),
                                                         ac::state_of_this_thread().pool[fused].R);
                        return result;
                  }
            }
      }
      const long k = ac::next_operation();
      ac::operation& op = ac::state_of_this_thread().pool[k];
      op.name = static_cast<int>(name);
      op.propto = propto;
      op.reads_the_nuisance_block = false;
      op.gathers = false;
      op.source = 0;
      op.source_rows_of = nullptr;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.n_operands = static_cast<int>(sizeof...(P));
      for (int j = 0; j < op.n_operands; j++) op.operands[j] = bound_operands[j];
      op.R = ac::rows_of_the_call<name>(op.operands, op.n_operands);
      if (op.R != 0) ac::small_columns_of_the_rows_of_the_call<name>(op.operands, op.n_operands, op.R);
      //// (rows fewer than a chunk: one piece)
      op.one_piece = op.R == 0 || !ac::rows_are_cut(op.R);
      if (op.R == 0) op.R = ac::rows_of_one_piece(op.operands, op.n_operands);
      op.whole = nullptr;
      op.part = nullptr;
      new (op.call_object) F(f);
      //// (an elementwise call that reads one index read of a source that is no operation: read in the call)
      if constexpr ((name == ::nico::chunked_var::call::of_elt_multiply || name == ::nico::chunked_var::call::of_add || name == ::nico::chunked_var::call::of_subtract
                     || name == ::nico::chunked_var::call::of_elt_divide || name == ::nico::chunked_var::call::of_divide)
                    && sizeof...(P) == 2 && ac::is_a_column_of_var<Plain>::value) {
            ac::read_a_gather_in_its_reader(op);
      }
      bool density_uses_own_body = false;
      bool glm_uses_own_body = false;
      if constexpr (ac::stan_density_falls_back_to_own_body<name>::value) {
            density_uses_own_body = ac::stan_formulas_fall_back_to_own_body()
                || !ac::kernel_of<name>::template takes<Plain>(
                    op.operands,
                    op.n_operands);
      }
      if constexpr (ac::stan_glm_falls_back_to_own_body<name>::value) {
            glm_uses_own_body = ac::stan_formulas_fall_back_to_own_body()
                || name == ::nico::chunked_var::call::of_neg_binomial_2_log_glm_lpmf
                || name == ::nico::chunked_var::call::of_binomial_logit_glm_lpmf
                || !ac::kernel_of<name>::template takes<Plain>(
                    op.operands,
                    op.n_operands);
      }
      long small_rows = 0;
      if constexpr (ac::stan_glm_falls_back_to_own_body<name>::value) {
            if (glm_uses_own_body) {
                  small_rows = ac::closing_glm_by_stans_own_body<name, F, std::decay_t<P>...>::choose(op);
            } else {
                  small_rows = ac::kernel_of<name>::choose(op);
            }
      } else {
            small_rows = ((ac::stan_density_falls_back_to_own_body<name>::value && density_uses_own_body)
                          || (ac::stan_pointwise_falls_back_to_own_body<name>::value
                              && ac::stan_formulas_fall_back_to_own_body()))
                ? (std::is_same<Plain, stan::math::var>::value
                       ? ac::kernel_of_a_density_by_stans_own_body::choose(op)
                       : ac::kernel_of_a_pointwise_function_by_stans_own_body::choose(op))
                : ac::kernel_of<name>::choose(op);
      }
      if constexpr ((ac::kernel_runs_stans_own_body<name>::value
                     && !ac::stan_glm_falls_back_to_own_body<name>::value)
                    || ac::stan_density_falls_back_to_own_body<name>::value) {
            if constexpr (std::is_same<Plain, stan::math::var>::value) {
                  if (ac::kernel_runs_stans_own_body<name>::value || density_uses_own_body) {
                        if constexpr (ac::broadcast_vector_operand_index(name) >= 0) {
                              constexpr int bidx = ac::broadcast_vector_operand_index(name);
                              op.forward_of_the_closing
                                  = &ac::closing_with_broadcast_vector_by_stans_own_body<
                                        bidx, F, std::decay_t<P>...>::forward;
                              op.reverse_of_the_closing
                                  = &ac::closing_with_broadcast_vector_by_stans_own_body<
                                        bidx, F, std::decay_t<P>...>::reverse;
                        } else if constexpr (ac::density_takes_vector_vars(name)) {
                              op.forward_of_the_closing
                                  = &ac::closing_by_stans_own_body_on_vector_vars<F, std::decay_t<P>...>::forward;
                              op.reverse_of_the_closing
                                  = &ac::closing_by_stans_own_body_on_vector_vars<F, std::decay_t<P>...>::reverse;
                        } else {
                              op.forward_of_the_closing
                                  = &ac::closing_by_stans_own_body<F, std::decay_t<P>...>::forward;
                              op.reverse_of_the_closing
                                  = &ac::closing_by_stans_own_body<F, std::decay_t<P>...>::reverse;
                        }
                  }
            }
      }
      if constexpr (ac::kernel_runs_stans_own_body<name>::value
                    || ac::stan_pointwise_falls_back_to_own_body<name>::value) {
            if constexpr (ac::is_a_1d_var_container<Plain>::value) {
                  if (ac::kernel_runs_stans_own_body<name>::value || ac::stan_formulas_fall_back_to_own_body()) {
                        op.forward = &ac::pointwise_by_stans_own_body<F, std::decay_t<P>...>::forward;
                        op.reverse = &ac::pointwise_by_stans_own_body<F, std::decay_t<P>...>::reverse;
                  }
            }
      }
      constexpr bool took_own_body_density = (ac::kernel_runs_stans_own_body<name>::value
                                              || ac::stan_density_falls_back_to_own_body<name>::value
                                              || ac::stan_glm_falls_back_to_own_body<name>::value)
          && std::is_same<Plain, stan::math::var>::value;
      constexpr bool took_own_body_pointwise = (ac::kernel_runs_stans_own_body<name>::value
                                                || ac::stan_pointwise_falls_back_to_own_body<name>::value)
          && ac::is_a_1d_var_container<Plain>::value;
      const bool ran_own_body = ac::kernel_runs_stans_own_body<name>::value
          ? (std::is_same<Plain, stan::math::var>::value || ac::is_a_1d_var_container<Plain>::value)
          : (density_uses_own_body || glm_uses_own_body
             || (took_own_body_pointwise && ac::stan_formulas_fall_back_to_own_body()));
      const bool ran_special_non_own = !ran_own_body
          && (rank_of_an_appended_value
              || ac::stan_density_falls_back_to_own_body<name>::value
              || ac::stan_glm_falls_back_to_own_body<name>::value
              || ac::stan_pointwise_falls_back_to_own_body<name>::value
              || (!ac::stan_calls_chunking_only()
                  && (name == ::nico::chunked_var::call::of_multiply || name == ::nico::chunked_var::call::of_std_normal_log_qf
                      || name == ::nico::chunked_var::call::of_fma)));
      report_call_path(ran_own_body, ran_special_non_own);
#ifdef NICOSTAN_A4_FUSED
      constexpr bool a_fused_glm_of_the_a4_cell = name == ::nico::chunked_var::call::of_nico_student_t_id_glm_lpdf
          || name == ::nico::chunked_var::call::of_nico_weibull_log_glm_lpdf || name == ::nico::chunked_var::call::of_nico_weibull_log_glm_lccdf;
#else
      constexpr bool a_fused_glm_of_the_a4_cell = false;
#endif
      long numeric_work_rows = 0;
#ifdef NICOSTAN_A4_FUSED
      if constexpr (a_fused_glm_of_the_a4_cell) {
            const long numeric_block = ::nico::chunked_var::kernel_nico_fused_glm<true, false>::workspace_rows();
            const long rows = std::max(std::max(ac::chunk_size_of(op.R), ac::most_rows_of_a_chunk_of_any_length()),
                                       numeric_block);
            numeric_work_rows = ((rows + 7) / 8) * 8;
      }
#endif
      if constexpr (name == ::nico::chunked_var::call::of_nico_ordered_logistic_glm_lpmf
                    || name == ::nico::chunked_var::call::of_nico_ordered_logistic_lpmf
                    || name == of_affine_predictor_with_indexed_effects_and_log_prefix) {
            const long rows = std::max(ac::chunk_size_of(op.R), ac::most_rows_of_a_chunk_of_any_length());
            numeric_work_rows = ((rows + 7) / 8) * 8;
      }
      ac::size_the_workspace(op, small_rows, numeric_work_rows);
      if constexpr (a_fused_glm_of_the_a4_cell || name == ::nico::chunked_var::call::of_nico_ordered_logistic_glm_lpmf
                    || name == ::nico::chunked_var::call::of_ordered_logistic_glm_lpmf || name == ::nico::chunked_var::call::of_nico_normal_id_glm_lpdf
#ifdef NICOSTAN_A4_FUSED
                    || name == ::nico::chunked_var::call::of_nico_proportional_hazards_log_likelihood_with_a_piecewise_linear_baseline_hazard_on_a_grid
                    || name == ::nico::chunked_var::call::of_nico_bernoulli_logit_glm_with_a_tensor_product_basis_lpmf
                    || name == ::nico::chunked_var::call::of_nico_bernoulli_probit_glm_with_a_tensor_product_basis_lpmf
                    || name == ::nico::chunked_var::call::of_nico_dot_product_exp_of_affine_predictor_by_column
                    || name == ::nico::chunked_var::call::of_nico_dot_product_exp_of_affine_predictor_at_quadrature_nodes_by_column
#endif
                    || name == ::nico::chunked_var::call::of_nico_ordered_logistic_lpmf) {
            if (name != ::nico::chunked_var::call::of_ordered_logistic_glm_lpmf || !ac::stan_calls_chunking_only()) {
                  ac::kernel_of<name>::prepare(op);
            }
      }
      if constexpr (std::is_same<Plain, stan::math::var>::value) {
            if (op.selects_one_row) {
                  op.winning_row = -1;
                  op.count = 0;
                  const double value = ac::run_the_closing(k, 0.0, -1);
                  ac::state_of_this_thread().pool[k].count = 1;
                  return stan::math::var(new ac::node_of_one_row(value, k));
            }
            const double seed = has_bv_bridge ? 0.0 : ::nico::auto_chunking::seed_of_the_last_gradient(op);
            //// (held when it can be: run with the other closings over the same rows when first read)
            return ac::value_of_a_closing(k, seed);
      } else if constexpr (std::is_same<Plain, int>::value) {
            //// Stan's rank(v, s): reuse cached evaluation of v when the exact same immutable held_operation
            //// was just evaluated in this evaluation (0 closings), else evaluate v in 1 closing pass into
            //// persistent chunk workspace buffer and count elements below v[s]
            const long R = op.R;
            const long s = rank_of_an_appended_value ? 1 : static_cast<long>(ac::number_of(op.operands[1]));
            stan::math::check_range("rank", "v", static_cast<int>(R), static_cast<int>(s));
            auto& cws = ac::workspace_of_the_chunks();
            const long cur_eval = ac::state_of_this_thread().evaluations;
            const ac::operand& o0 = op.operands[0];
            const bool is_plain_held = o0.kind == ac::held_operation && o0.stride == 1
                && o0.positions == nullptr;
#ifdef NICOSTAN_A4_FUSED
            const bool cached = is_plain_held && cws.last_evaluated_vec_eval == cur_eval
                && cws.last_evaluated_vec_rows == R && cws.last_evaluated_vec_op == o0.operation;
#else
            const bool cached = false;
#endif
            if (!cached) {
                  if (cws.values_of_every_row_of_a_held_vector.size() < R) cws.values_of_every_row_of_a_held_vector.resize(R);
                  op.values_of_every_row = cws.values_of_every_row_of_a_held_vector.data();
                  ac::run_the_closing(k, 0.0, -1);
#ifdef NICOSTAN_A4_FUSED
                  if (is_plain_held) {
                        cws.last_evaluated_vec_eval = cur_eval;
                        cws.last_evaluated_vec_rows = R;
                        cws.last_evaluated_vec_op = o0.operation;
                  } else {
                        //// (another vector's values are in the buffer now: no operation's)
                        cws.last_evaluated_vec_eval = -1;
                  }
#endif
            }
            const double vs = rank_of_an_appended_value ? appended_value
                                                        : cws.values_of_every_row_of_a_held_vector.coeff(s - 1);
            Eigen::Index cnt = (cws.values_of_every_row_of_a_held_vector.head(R).array() < vs).count();
            if (!rank_of_an_appended_value && cws.values_of_every_row_of_a_held_vector.coeff(s - 1) < vs) --cnt;
            return static_cast<int>(cnt);
      } else if constexpr (std::is_same<Plain, std::vector<int>>::value) {
            //// Stan's sort_indices_asc / sort_indices_desc: evaluate v into persistent workspace buffer,
            //// cache held_operation for O(R) rank reuse, and fill indices into pre-allocated evaluation
            //// storage returned by const std::vector<int>& view (zero heap allocations)
            const long R = op.R;
            static_assert(sizeof(ac::range_of_an_array<int>) <= 4 * sizeof(double), "view fits in 4 numbers");
            auto& cws = ac::workspace_of_the_chunks();
            const long cur_eval = ac::state_of_this_thread().evaluations;
            const ac::operand& o0 = op.operands[0];
            const bool is_plain_held = o0.kind == ac::held_operation && o0.stride == 1
                && o0.positions == nullptr;
#ifdef NICOSTAN_A4_FUSED
            const bool cached = is_plain_held && cws.last_evaluated_vec_eval == cur_eval
                && cws.last_evaluated_vec_rows == R && cws.last_evaluated_vec_op == o0.operation;
#else
            const bool cached = false;
#endif
            if (!cached) {
                  if (cws.values_of_every_row_of_a_held_vector.size() < R) cws.values_of_every_row_of_a_held_vector.resize(R);
                  op.values_of_every_row = cws.values_of_every_row_of_a_held_vector.data();
                  ac::run_the_closing(k, 0.0, -1);
#ifdef NICOSTAN_A4_FUSED
                  if (is_plain_held) {
                        cws.last_evaluated_vec_eval = cur_eval;
                        cws.last_evaluated_vec_rows = R;
                        cws.last_evaluated_vec_op = o0.operation;
                  } else {
                        //// (another vector's values are in the buffer now: no operation's)
                        cws.last_evaluated_vec_eval = -1;
                  }
#endif
            }
            const double* v = cws.values_of_every_row_of_a_held_vector.data();
            double* const numbers = ac::numbers_of_the_evaluation(4 + (R + 1) / 2);
            int* const idxs = reinterpret_cast<int*>(numbers + 4);
            sort_indices_of_values<name != ::nico::chunked_var::call::of_sort_indices_desc>(v, R, idxs);
            return *new (numbers) ac::range_of_an_array<int>(idxs, static_cast<std::size_t>(R));
      } else {
            op.replay = &ac::replay_the_call_whole<Plain, F, P...>;
            if constexpr (call_is_made_at_rows<Plain, name, P...>::value) {
                  op.replay_at_rows = &ac::replay_the_call_at_rows<Plain, F, P...>;
                  op.replay_at_rows_of = op.replay;
            }
            ac::let_a_reader_of_a_gather_replay_with_it(op);
            if constexpr (std::is_same<Plain, std::vector<stan::math::var>>::value) {
                  return ac::held_array(static_cast<std::uintptr_t>(k + 1), op.R);
            } else if constexpr (std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
                  Plain result;
                  using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
                  reinterpret_cast<row_storage&>(result).nico_hold(
                      static_cast<std::uintptr_t>(k + 1), op.R);
                  return result;
            } else {
                  Plain result;
                  ac::storage_of(result).nico_hold(static_cast<std::uintptr_t>(k + 1), op.R);
                  return result;
            }
      }
      }

}

inline const std::vector<int>& integers_repeated(const int value,
                                                 const std::size_t n) {

      return ::nico::auto_chunking::view_of_integers_filled_in(n, [value](const std::size_t) { return value; });

}
inline const std::vector<int>& integers_linearly_spaced(const int K,
                                                        const int low,
                                                        const int high) {

      const auto spaced = Eigen::Matrix<int, -1, 1>::LinSpaced(K > 0 ? K : 1, low, high);
      return ::nico::auto_chunking::view_of_integers_filled_in(
          static_cast<std::size_t>(K), [&spaced](const std::size_t i) {

                return spaced.coeff(static_cast<Eigen::Index>(i));

          });

}
inline const std::vector<int>& indices_of_stans_own_body(const std::vector<int>& made) {

      return ::nico::auto_chunking::view_of_integers_filled_in(
          made.size(), [&made](const std::size_t i) { return made[i]; });

}

////
//// ---- A sum over rows handed by a library function -------------------------------------------------------------------------------
////
inline long evaluation_number() {

      return ::nico::auto_chunking::state_of_this_thread().evaluations;

}

//// (the C columns of the M x C matrix: each a held operation, a read of the nuisance block where its rows are, or
//// direct vars)
template <typename M>
inline bool bind_the_columns_of_the_rows(::nico::auto_chunking::operand* o,
                                         const M& m) {

      namespace ac = ::nico::auto_chunking;
      const long rows = m.rows();
      const long C = m.cols();
      if (C < 1 || C + 1 > ac::max_operands) return false;
      if constexpr (std::is_same<M, ac::var_matrix>::value) {
            const auto& storage = reinterpret_cast<const ac::var_matrix_storage&>(m);
            if (ac::is_gp_tagged_storage(storage)) (void)m.data();
            if (storage.nico_in_rows() && rows > 0) {
                  const ac::operand source = ac::connect_rows_of_a_vector(storage, C, 0, rows);
                  for (long j = 0; j < C; j++) {
                        ac::operand index;
                        index.rows = rows;
                        index.number = static_cast<double>(j * rows);
                        const long k = ac::next_operation();
                        (void)ac::gathered_column(source, index, k);
                        ac::state_of_this_thread().pool[k].source_rows_of = &ac::rows_of_an_affine_view;
                        ac::state_of_this_thread().pool[k].replay = &ac::replay_of_an_affine_view;
                        o[j].kind = ac::held_operation;
                        o[j].operation = k;
                        o[j].rows = rows;
                        ac::operation_is_shared(static_cast<std::uintptr_t>(k + 1));
                  }
                  return true;
            }
            if (storage.nico_in_columns() && !::nico::auto_chunking::is_gp_tagged_storage(storage)) {
                  for (long j = 0; j < C; j++) {
                        const std::uintptr_t number = storage.nico_operation_of_the_column(j);
                        if (number == 0) return false;
                        o[j] = ac::operand();
                        o[j].kind = ac::held_operation;
                        o[j].operation = static_cast<long>(number) - 1;
                        o[j].rows = rows;
                        ac::operation_is_shared(number);
                        ac::bind_a_read_of_the_nuisance_block(o[j]);
                  }
                  return true;
            }
      }
      if constexpr (ac::has_direct_access<M>::value && !M::IsRowMajor
                    && (std::is_same<typename M::Scalar, stan::math::var>::value
                        || std::is_same<typename M::Scalar, double>::value)) {
            for (long j = 0; j < C; j++) {
                  o[j] = ac::operand();
                  o[j].rows = rows;
                  o[j].leading = rows;
                  if constexpr (std::is_same<typename M::Scalar, double>::value) {
                        o[j].numbers = rows == 0 ? m.data() : m.data() + j * m.outerStride();
                        o[j].kind = ac::rows_are_cut(rows) ? ac::cut_numbers : ac::small_numbers;
                        ac::keep_slice_numbers_on_arena_if_local(o[j], m);
                  } else {
                        o[j].vars = rows == 0 ? m.data() : m.data() + j * m.outerStride();
                        ::nico::auto_chunking::a_pointer_is_bound(o[j].vars);
                        o[j].kind = ac::rows_are_cut(rows) ? ac::cut_vars : ac::small_vars;
                        ac::keep_slice_vars_on_arena_if_local(o[j]);
                  }
            }
            return true;
      }
      return false;

}

//// (the ragged vector: a read of the nuisance block where its values are, or direct vars; a vector an operation
//// computes has rows of its own, not those of the sum)
template <typename V>
inline bool bind_the_ragged(::nico::auto_chunking::operand& o,
                            const V& v) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (stan::is_col_vector<V>::value && ac::has_direct_access<V>::value
                    && std::is_same<stan::scalar_type_t<V>, double>::value) {
            o = ac::operand();
            o.rows = v.rows();
            o.leading = o.rows;
            o.numbers = v.data();
            o.kind = ac::rows_are_cut(o.rows) ? ac::cut_numbers : ac::small_numbers;
            ac::keep_slice_numbers_on_arena_if_local(o, v);
            return true;
      } else if constexpr (std::is_same<V, ac::var_matrix>::value) {
            const auto& storage = reinterpret_cast<const ac::var_matrix_storage&>(v);
            if (ac::is_gp_tagged_storage(storage)) (void)v.data();
            if (v.size() > 0 && (storage.nico_in_rows() || storage.nico_in_columns())) {
                  o = storage.nico_in_rows()
                      ? ac::connect_rows_of_a_vector(storage, v.cols(), 0, v.rows())
                      : ac::connect_columns_of_a_vector(storage, v.rows(), 0, v.cols());
                  return true;
            }
            o = ac::operand();
            o.rows = v.size();
            o.leading = o.rows;
            o.vars = v.data();
            ::nico::auto_chunking::a_pointer_is_bound(o.vars);
            o.kind = ac::cut_vars;
            ac::keep_slice_vars_on_arena_if_local(o);
            return true;
      } else if constexpr (ac::has_direct_access<V>::value && !V::IsRowMajor
                           && std::is_same<stan::scalar_type_t<V>, double>::value) {
            if (v.cols() > 1 && v.outerStride() != v.rows()) return false;
            o = ac::operand();
            o.rows = v.size();
            o.leading = o.rows;
            o.numbers = v.data();
            o.kind = ac::rows_are_cut(o.rows) ? ac::cut_numbers : ac::small_numbers;
            ac::keep_slice_numbers_on_arena_if_local(o, v);
            return true;
      } else if constexpr (!ac::is_a_column_of_var<V>::value) {
            return false;
      } else {
            o = ac::operand();
            o.rows = v.rows();
            o.leading = o.rows;
            if (ac::storage_of(v).nico_holds_an_operation()) {
                  o.kind = ac::held_operation;
                  o.operation = static_cast<long>(ac::storage_of(v).nico_operation()) - 1;
                  ac::bind_a_read_of_the_nuisance_block(o);
                  ac::operation_is_shared(static_cast<std::uintptr_t>(o.operation + 1));
                  return true;
            }
            o.vars = v.data();
            ::nico::auto_chunking::a_pointer_is_bound(o.vars);
            o.kind = ac::cut_vars;
            if (!ac::storage_of(v).nico_lends_its_buffer()) {
                  ac::keep_slice_vars_on_arena_if_local(o);
            }
            return true;
      }

}

inline const a_sum_over_rows& contract_of(const ::nico::auto_chunking::operation& op) {

      const a_sum_over_rows* contract;
      std::memcpy(&contract, op.call_object, sizeof(contract));
      return *contract;

}

//// (the chunk starting at row b: its first ragged value and their number, from the starts and firsts of the chunks
//// written when the call was taken)
inline long first_ragged_value_of_the_chunk(const ::nico::auto_chunking::operation& op,
                                            const long b,
                                            long& values) {

      const long pieces = (op.small_values.rows() - 2) / 2;
      long low = 0;
      long high = pieces - 1;
      while (low < high) {
            const long middle = (low + high) / 2;
            if (static_cast<long>(op.small_values.coeff(middle)) < b) {
                  low = middle + 1;
            } else {
                  high = middle;
            }
      }
      const long first = static_cast<long>(op.small_values.coeff(pieces + 1 + low));
      values = static_cast<long>(op.small_values.coeff(pieces + 2 + low)) - first;
      return first;

}

inline void rows_of_the_ragged_of_a_sum(::nico::auto_chunking::operation& op,
                                        const long b,
                                        const long) {

      long values = 0;
      const long first = first_ragged_value_of_the_chunk(op, b, values);
      op.counts_of_the_sources[0] = values;
      if (::nico::auto_chunking::rows_as_slices) {
            op.rows_of_the_source = nullptr;
            op.first_of_the_source = first;
            return;
      }
      op.rows_of_the_source = op.list_of_the_source;
      for (long i = 0; i < values; i++) op.rows_of_the_source[i] = first + i;

}

inline double forward_of_a_sum_over_rows(::nico::auto_chunking::operation& op,
                                         const long b,
                                         const long n) {

      namespace ac = ::nico::auto_chunking;
      const a_sum_over_rows& sum = contract_of(op);
      const int C = op.n_operands - 1;
      const double* columns[ac::max_operands];
      for (int j = 0; j < C; j++) columns[j] = ac::column_of(op, j, b, n, true);
      long values = 0;
      const long first = first_ragged_value_of_the_chunk(op, b, values);
      const ac::operand& r = op.operands[C];
      const double* ragged = sum.values_of_the_ragged;
      if (r.stride == 1
          && (r.kind == ac::cut_numbers_with_adjoints || r.kind == ac::cut_numbers
              || r.kind == ac::small_numbers)) {
            if (values != 0) ragged = r.numbers + first;
      } else if (r.kind == ac::cut_numbers_with_adjoints) {
            for (long i = 0; i < values; i++) {
                  sum.values_of_the_ragged[i] = r.numbers[(first + i) * r.stride];
            }
      } else if (r.kind == ac::held_operation || r.kind == ac::held_clone) {
            ragged = ac::column_of(op, C, b, values, true);
      } else {
            for (long i = 0; i < values; i++) sum.values_of_the_ragged[i] = r.vars[first + i].vi_->val_;
      }
      return sum.forward(sum.library, b, n, columns, ragged);

}

inline void reverse_of_a_sum_over_rows(::nico::auto_chunking::operation& op,
                                       const long b,
                                       const long n,
                                       const double seed) {

      namespace ac = ::nico::auto_chunking;
      const a_sum_over_rows& sum = contract_of(op);
      const int C = op.n_operands - 1;
      for (int j = 0; j < C; j++) {
            if (!ac::adjoints_go_to(op, j)) continue;
            Eigen::Map<Eigen::Array<double, -1, 1>> g(sum.derivatives_of_the_columns + j * n, n);
            //// (cut SD1 c: a one-number operand while its pass waits for the seed: its chunk's sum seed-free, in the
            ////  eight running sums of add_into_the_operand's one_var case; this closing's one scratch column (:3597)
            ////  leaves no room for give's evaluated expression, so the columns keep their in-place seed)
            const ac::operand& o = op.operands[j];
            if (op.its_one_numbers_wait_for_the_seed && o.kind == ac::one_var && o.held_in_the_plan == nullptr
                && (j >= ac::operands_in_the_first_lines || op.helds_in_the_plan[j] == nullptr)) {
                  ac::give_a_one_number(op, j, seed, ac::sum_in_a_fixed_order(g.data(), n));
                  continue;
            }
            if (seed != 1.0) g *= seed;
            ac::add_into_the_operand(op, j, b, n, g);
      }
      long values = 0;
      const long first = first_ragged_value_of_the_chunk(op, b, values);
      const ac::operand& r = op.operands[C];
      const double* d = sum.derivatives_of_the_ragged;
      if (r.kind == ac::cut_numbers_with_adjoints && r.stride == 1) {
            double* adjoints = r.adjoints + first;
            for (long i = 0; i < values; i++) adjoints[i] += seed * d[i];
      } else if (r.kind == ac::cut_numbers_with_adjoints) {
            for (long i = 0; i < values; i++) {
                  r.adjoints[(first + i) * r.stride] += seed * d[i];
            }
      } else if (r.kind == ac::held_operation || r.kind == ac::held_clone) {
            Eigen::Map<Eigen::Array<double, -1, 1>> gradient(sum.derivatives_of_the_ragged, values);
            if (seed != 1.0) gradient *= seed;
            ac::add_into_the_operand(op, C, b, values, gradient);
      } else if (ac::has_adjoints(r)) {
            for (long i = 0; i < values; i++) r.vars[first + i].vi_->adj_ += seed * d[i];
      }
      sum.give_the_small_adjoints(sum.library, seed);

}

template <typename M>
inline bool row_columns_are_taken(const M& rows) {

      namespace ac = ::nico::auto_chunking;
      const long C = rows.cols();
      if (C < 1 || C + 1 > ac::max_operands) return false;
      if constexpr (std::is_same<M, ac::var_matrix>::value) {
            const auto& storage = reinterpret_cast<const ac::var_matrix_storage&>(rows);
            if (ac::is_gp_tagged_storage(storage)) (void)rows.data();
            if (storage.nico_in_rows() && rows.rows() > 0) return true;
            if (storage.nico_in_columns()) {
                  for (long j = 0; j < C; j++) {
                        if (storage.nico_operation_of_the_column(j) == 0) return false;
                  }
                  return true;
            }
      }
      if constexpr (ac::has_direct_access<M>::value && !M::IsRowMajor
                    && (std::is_same<typename M::Scalar, stan::math::var>::value
                        || std::is_same<typename M::Scalar, double>::value)) {
            return true;
      }
      return false;

}

template <typename M, typename V>
inline bool sum_over_rows_is_taken(const M& rows,
                                   const V& ragged) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside > 0 || !ac::evaluation_runs()) return false;
      if (!row_columns_are_taken(rows)) return false;
      if constexpr (std::is_same<V, ac::var_matrix>::value) return true;
      ac::operand ragged_operand;
      return bind_the_ragged(ragged_operand, ragged);

}

template <typename M1, typename M2, typename V>
inline bool sum_over_rows_is_taken(const M1& rows1,
                                   const M2& rows2,
                                   const V& ragged) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside > 0 || !ac::evaluation_runs()) return false;
      if (rows1.rows() != rows2.rows()) return false;
      if (rows1.cols() < 1 || rows2.cols() < 1 || rows1.cols() + rows2.cols() + 1 > ac::max_operands) {
            return false;
      }
      if (!row_columns_are_taken(rows1) || !row_columns_are_taken(rows2)) return false;
      if constexpr (std::is_same<V, ac::var_matrix>::value) return true;
      ac::operand ragged_operand;
      return bind_the_ragged(ragged_operand, ragged);

}

inline stan::math::var finish_sum_over_rows_taken(const a_sum_over_rows& sum,
                                                  const ::nico::auto_chunking::operand* bound,
                                                  const int C,
                                                  const long R) {

      namespace ac = ::nico::auto_chunking;
      const long k = ac::next_operation();
      ac::operation& op = ac::state_of_this_thread().pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_a_sum_over_rows);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.gathers = true;
      op.source = C;
      op.source_rows_of = &rows_of_the_ragged_of_a_sum;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.n_operands = C + 1;
      for (int j = 0; j < op.n_operands; j++) op.operands[j] = bound[j];
      op.R = R;
      op.one_piece = op.R == 0 || !ac::rows_are_cut(op.R);
      op.whole = nullptr;
      op.part = nullptr;
      op.replay = nullptr;
      op.scratch_columns = 1;
      const a_sum_over_rows* contract = &sum;
      std::memcpy(op.call_object, &contract, sizeof(contract));
      const long pieces = op.one_piece ? 1 : ac::count_of_the_chunks(op.R);
      ac::size_the_workspace(op, 2 * pieces + 2, 0);
      long p = 0;
      long first = 0;
      long largest_rows = 0;
      long largest_ragged = 0;
      const auto count = [&](const long b, const long n) {

            const long values = sum.ragged_values_of_the_rows(sum.library, b, n);
            op.small_values.coeffRef(p) = static_cast<double>(b);
            op.small_values.coeffRef(pieces + 1 + p) = static_cast<double>(first);
            first += values;
            ++p;
            largest_rows = std::max(largest_rows, n);
            largest_ragged = std::max(largest_ragged, values);

      };
      if (op.one_piece) {
            count(0, op.R);
      } else {
            ac::for_each_chunk(op.R, count);
      }
      op.small_values.coeffRef(pieces) = static_cast<double>(op.R);
      op.small_values.coeffRef(2 * pieces + 1) = static_cast<double>(first);
      stan::math::check_size_match("a sum over rows", "values of the ragged vector", op.operands[C].rows,
                                   "ragged values of its rows", first);
      ac::size_the_workspace(op, 2 * pieces + 2, std::max(largest_rows, largest_ragged));
      sum.prepare(sum.library, largest_rows, largest_ragged);
      op.forward_of_the_closing = &forward_of_a_sum_over_rows;
      op.reverse_of_the_closing = &reverse_of_a_sum_over_rows;
      const double seed = ::nico::auto_chunking::seed_of_the_last_gradient(op);
      const double value = ac::run_the_closing(k, seed, -1);
      return stan::math::var(new ac::closing_node(value, k, seed));

}

//// (the closing of the sum: the chunks' starts and first ragged values counted once per call, the library's
//// buffers made for the largest chunk, then the chunk loop around the connected computation of the rows)
template <typename M, typename V>
inline stan::math::var sum_over_rows_taken(const a_sum_over_rows& sum,
                                           const M& rows,
                                           const V& ragged) {

      namespace ac = ::nico::auto_chunking;
      const int C = static_cast<int>(rows.cols());
      ac::operand bound[ac::max_operands];
      bind_the_columns_of_the_rows(bound, rows);
      bind_the_ragged(bound[C], ragged);
      return finish_sum_over_rows_taken(sum, bound, C, rows.rows());

}

template <typename M1, typename M2, typename V>
inline stan::math::var sum_over_rows_taken(const a_sum_over_rows& sum,
                                           const M1& rows1,
                                           const M2& rows2,
                                           const V& ragged) {

      namespace ac = ::nico::auto_chunking;
      const int C1 = static_cast<int>(rows1.cols());
      const int C2 = static_cast<int>(rows2.cols());
      ac::operand bound[ac::max_operands];
      bind_the_columns_of_the_rows(bound, rows1);
      bind_the_columns_of_the_rows(bound + C1, rows2);
      bind_the_ragged(bound[C1 + C2], ragged);
      return finish_sum_over_rows_taken(sum, bound, C1 + C2, rows1.rows());

}

//// (cut LE1: nico_log_sum_exp_2d is NicoStan's own function, not Stan's, and its closing runs a NicoSIMD kernel, so
////  this route is built only with NICOSTAN_A4_FUSED; nothing in an A1 build calls it)
#ifdef NICOSTAN_A4_FUSED
template <typename M>
inline bool nico_lse2d_bind_slice(::nico::auto_chunking::operand* o,
                                  const M& m,
                                  const long first_col,
                                  const long count) {

      namespace ac = ::nico::auto_chunking;
      const long rows = m.rows();
      const long C = m.cols();
      if (count < 1 || count > ac::max_operands || first_col < 0 || first_col + count > C) return false;
      if constexpr (std::is_same<M, ac::var_matrix>::value) {
            const auto& storage = reinterpret_cast<const ac::var_matrix_storage&>(m);
            if (ac::is_gp_tagged_storage(storage)) (void)m.data();
            if (storage.nico_in_rows() && rows > 0) {
                  const ac::operand source = ac::connect_rows_of_a_vector(storage, C, 0, rows);
                  for (long j = 0; j < count; j++) {
                        ac::operand index;
                        index.rows = rows;
                        index.number = static_cast<double>((first_col + j) * rows);
                        const long k = ac::next_operation();
                        (void)ac::gathered_column(source, index, k);
                        ac::state_of_this_thread().pool[k].source_rows_of = &ac::rows_of_an_affine_view;
                        ac::state_of_this_thread().pool[k].replay = &ac::replay_of_an_affine_view;
                        o[j].kind = ac::held_operation;
                        o[j].operation = k;
                        o[j].rows = rows;
                        ac::operation_is_shared(static_cast<std::uintptr_t>(k + 1));
                  }
                  return true;
            }
            if (storage.nico_in_columns() && !::nico::auto_chunking::is_gp_tagged_storage(storage)) {
                  for (long j = 0; j < count; j++) {
                        const std::uintptr_t num = storage.nico_operation_of_the_column(first_col + j);
                        if (num == 0) return false;
                        o[j] = ac::operand();
                        o[j].kind = ac::held_operation;
                        o[j].operation = static_cast<long>(num) - 1;
                        o[j].rows = rows;
                        ac::operation_is_shared(num);
                        ac::bind_a_read_of_the_nuisance_block(o[j]);
                  }
                  return true;
            }
      }
      if constexpr (ac::has_direct_access<M>::value && !M::IsRowMajor
                    && (std::is_same<typename M::Scalar, stan::math::var>::value
                        || std::is_same<typename M::Scalar, double>::value)) {
            for (long j = 0; j < count; j++) {
                  o[j] = ac::operand();
                  o[j].rows = rows;
                  o[j].leading = rows;
                  const long col = first_col + j;
                  if constexpr (std::is_same<typename M::Scalar, double>::value) {
                        o[j].numbers = rows == 0 ? m.data() : m.data() + col * m.outerStride();
                        o[j].kind = ac::rows_are_cut(rows) ? ac::cut_numbers : ac::small_numbers;
                        ac::keep_slice_numbers_on_arena_if_local(o[j], m);
                  } else {
                        const stan::math::var* src = rows == 0 ? nullptr : m.data() + col * m.outerStride();
                        if (rows > 0 && ac::evaluation_runs()) {
                              stan::math::var* const kept = ac::vars_kept_for_a_read(rows);
                              for (long i = 0; i < rows; i++) new (&kept[i]) stan::math::var(src[i]);
                              o[j].vars = kept;
                        } else {
                              o[j].vars = src;
                              ::nico::auto_chunking::a_pointer_is_bound(o[j].vars);
                        }
                        o[j].kind = ac::rows_are_cut(rows) ? ac::cut_vars : ac::small_vars;
                  }
            }
            return true;
      }
      return false;

}
template <typename M>
inline bool nico_lse2d_columns_bindable(const M& m) {

      namespace ac = ::nico::auto_chunking;
      const long C = m.cols();
      if (m.rows() <= 0 || C < 1) return false;
      if constexpr (std::is_same<M, ac::var_matrix>::value) {
            const auto& storage = reinterpret_cast<const ac::var_matrix_storage&>(m);
            if (ac::is_gp_tagged_storage(storage)) (void)m.data();
            if (storage.nico_in_rows()) return true;
            if (storage.nico_in_columns()) {
                  for (long j = 0; j < C; j++) {
                        if (storage.nico_operation_of_the_column(j) == 0) return false;
                  }
                  return true;
            }
      }
      return ac::has_direct_access<M>::value && !M::IsRowMajor
             && (std::is_same<typename M::Scalar, stan::math::var>::value
                 || std::is_same<typename M::Scalar, double>::value);

}
template <typename K = ::nico::chunked_var::kernel_nico_log_sum_exp_2d>
inline ::nico::auto_chunking::operand nico_lse2d_op_from_operands(
    const ::nico::auto_chunking::operand* bound,
    const int n_ops,
    const long R) {

      namespace ac = ::nico::auto_chunking;
      const long k = ac::next_operation();
      ac::operation& op = ac::state_of_this_thread().pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_nico_log_sum_exp_2d);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.gathers = false;
      op.source = 0;
      op.source_rows_of = nullptr;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.n_operands = n_ops;
      for (int j = 0; j < n_ops; j++) op.operands[j] = bound[j];
      op.R = R;
      op.one_piece = !ac::rows_are_cut(R);
      op.whole = nullptr;
      op.part = nullptr;
      op.replay = nullptr;
      const long small_rows = ac::kernel_of_lse2d_of_NicoSIMD<K>::choose(op);
      ac::size_the_workspace(op, small_rows, 0);
      ac::operand out;
      out.kind = ac::held_operation;
      out.operation = k;
      out.rows = R;
      ac::operation_is_shared(static_cast<std::uintptr_t>(k + 1));
      return out;

}
template <typename M>
inline bool nico_log_sum_exp_2d_is_taken(const M& m) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside > 0 || !ac::evaluation_runs()) return false;
      bool matrix_held = false;
      if constexpr (std::is_same<M, ::nico::auto_chunking::var_matrix>::value) {
            const ::nico::auto_chunking::var_matrix_storage& storage
                = reinterpret_cast<const ::nico::auto_chunking::var_matrix_storage&>(m);
            matrix_held = !::nico::auto_chunking::is_gp_tagged_storage(storage)
                          && (storage.nico_in_rows() || storage.nico_in_columns());
      }
      if (!ac::rows_are_cut(m.rows()) && !matrix_held) return false;
      return nico_lse2d_columns_bindable(m);

}
template <typename M>
inline Eigen::Matrix<stan::math::var, -1, 1> nico_log_sum_exp_2d_taken(const M& m) {

      namespace ac = ::nico::auto_chunking;
      const long R = m.rows();
      const long C = m.cols();
      if (C <= ac::max_operands) {
            ac::operand bound[ac::max_operands];
            nico_lse2d_bind_slice(bound, m, 0, C);
            const ac::operand out = nico_lse2d_op_from_operands(bound, static_cast<int>(C), R);
            Eigen::Matrix<stan::math::var, -1, 1> result;
            ac::storage_of(result).nico_hold(static_cast<std::uintptr_t>(out.operation + 1), R);
            return result;
      }
      const long n_stage0 = (C + ac::max_operands - 1) / ac::max_operands;
      auto* stage_buf = static_cast<ac::operand*>(
          ac::bytes_on_the_arena(static_cast<std::size_t>(n_stage0) * sizeof(ac::operand)));
      long stage_n = 0;
      for (long first = 0; first < C; first += ac::max_operands) {
            const long w = std::min<long>(ac::max_operands, C - first);
            ac::operand bound[ac::max_operands];
            nico_lse2d_bind_slice(bound, m, first, w);
            stage_buf[stage_n++] = nico_lse2d_op_from_operands(bound, static_cast<int>(w), R);
      }
      while (stage_n > 1) {
            long next_n = 0;
            for (long first = 0; first < stage_n; first += ac::max_operands) {
                  const int w = static_cast<int>(std::min<long>(ac::max_operands, stage_n - first));
                  stage_buf[next_n++] = nico_lse2d_op_from_operands(stage_buf + first, w, R);
            }
            stage_n = next_n;
      }
      Eigen::Matrix<stan::math::var, -1, 1> result;
      ac::storage_of(result).nico_hold(static_cast<std::uintptr_t>(stage_buf[0].operation + 1), R);
      return result;

}
#endif

//// The scalar backbone's entries in Stan's own scalar calls
template <typename T>
__attribute__((always_inline)) inline std::uintptr_t bits_of_a_scalar(const T& a) {

      if constexpr (std::is_arithmetic<T>::value) {
            return 0;
      } else {
            return a.vi_.raw();
      }

}
template <typename A>
__attribute__((always_inline)) inline bool scalar_call_reads_a_handle(const A& a) {

      if constexpr (true) {
            if (__builtin_expect((bits_of_a_scalar(a) & ::nico::auto_chunking::bit_of_a_handle) != 0, 1)) return true;
            return __builtin_expect(::nico::auto_chunking::scalar_vec_loop_armed_of_this_chain() != 0, 0);
      } else {
      return __builtin_expect(
          ((bits_of_a_scalar(a)
            | static_cast<std::uintptr_t>(::nico::auto_chunking::scalar_vec_loop_armed_of_this_chain()))
           & ::nico::auto_chunking::bit_of_a_handle) != 0,
          0);
      }

}
template <typename A, typename B>
__attribute__((always_inline)) inline bool scalar_call_reads_a_handle(const A& a,
                                                                      const B& b) {

      if constexpr (true) {
            if (__builtin_expect(((bits_of_a_scalar(a) | bits_of_a_scalar(b)) & ::nico::auto_chunking::bit_of_a_handle) != 0, 1)) {
                  return true;
            }
            return __builtin_expect(::nico::auto_chunking::scalar_vec_loop_armed_of_this_chain() != 0, 0);
      } else {
      //// (s7h: the branch not taken on Stan's own path)
      return __builtin_expect(
          ((bits_of_a_scalar(a)
            | bits_of_a_scalar(b)
            | static_cast<std::uintptr_t>(::nico::auto_chunking::scalar_vec_loop_armed_of_this_chain()))
           & ::nico::auto_chunking::bit_of_a_handle) != 0,
          0);
      }

}
template <typename T>
__attribute__((always_inline)) inline ::nico::auto_chunking::operand_of_a_node
operand_of_a_scalar(const T& a) {

      ::nico::auto_chunking::operand_of_a_node o;
      if constexpr (std::is_arithmetic<T>::value) {
            o.is_a_number = true;
            o.number = static_cast<double>(a);
      } else {
            o.bits = a.vi_.raw();
      }
      return o;

}
template <typename R, ::nico::chunked_var::call name, typename A, typename B>
__attribute__((always_inline)) inline R scalar_call_recorded(const A& a,
                                                             const B& b) {

      if constexpr (true) {
            return ::nico::auto_chunking::node_recorded_of_scalars<static_cast<int>(name)>(a, b);
      } else {
      return ::nico::auto_chunking::node_recorded(static_cast<int>(name), operand_of_a_scalar(a),
                                                  operand_of_a_scalar(b));
      }

}

template <typename R, ::nico::chunked_var::call name, typename A>
__attribute__((always_inline)) inline R scalar_call_recorded(const A& a) {

      return scalar_call_recorded<R, name>(a, 0.0);

}

}  // namespace chunked_var
}  // namespace nico

////
//// ---- The lists of first rows kept, checked, and read from a file or a folder of files --------------------------------
////
namespace nico {
namespace auto_chunking {

//// (the number of lists given so far: each list given has its own, so no kept cut is taken for another)
inline long lists_of_first_rows_given = 0;

//// (a list kept when its rows rise from 0 and every one is below R, and R rows have none yet)
inline bool keep_the_first_rows_of_the_chunks(const long R,
                                              const long count,
                                              const int* first_rows) {

      if (R <= 0 || count <= 0 || count > R || first_rows == nullptr || first_rows[0] != 0) return false;
      for (long i = 1; i < count; i++) {
            if (first_rows[i] <= first_rows[i - 1] || first_rows[i] >= R) return false;
      }
      for (const first_rows_of_the_chunks_of_a_length& list : first_rows_of_the_chunks) {
            if (list.R == R) return false;
      }
      the_vector_of_the_engine_may_grow(first_rows_of_the_chunks, first_rows_of_the_chunks.size() + 1, "the first rows of the chunks");
      first_rows_of_the_chunks_of_a_length list;
      list.R = R;
      list.first_rows.assign(first_rows, first_rows + count);
      for (long i = 0; i < count; i++) {
            const long end = i + 1 < count ? list.first_rows[i + 1] : R;
            list.largest = std::max(list.largest, end - list.first_rows[i]);
      }
      first_rows_of_the_chunks.push_back(std::move(list));
      return true;

}

#if defined(NICOSTAN_A4_FUSED) || defined(NICO_HAND_WRITTEN_SIMD)
//// (lists_of_first_rows_of_a_file and first_rows_from_the_file_or_folder, uncalled, were here: their exact text is in
////  the note lists_of_first_rows_of_a_file_and_first_rows_from_the_file_or_folder_from_operations_piece_12_lines_3860_to_3964.md)
#endif

}  // namespace auto_chunking
}  // namespace nico

////
//// ---- Set from R and read from R ------------------------------------------------------------------------------------
////
extern "C" __attribute__((visibility("default"), weak)) void nico_chunked_var_set(int* N,
                                                                              int* N_chunks) {

      ::nico::auto_chunking::glm_model_instance_epoch().fetch_add(
          1ULL, std::memory_order_acq_rel);
      ::nico::auto_chunking::phase2_model_epoch().fetch_add(
          1ULL, std::memory_order_acq_rel);
      nico::auto_chunking::chunks.N = *N;
      nico::auto_chunking::chunks.N_chunks = *N_chunks > 0 ? *N_chunks : 1;
      //// (cut RZ: his calculator's chunk for chunk_size_of_the_model(), its elements, at more chunks than one with the
      ////  bytes set; the N_chunks setters set it the same way, so whichever runs last decides)
      nico::auto_chunking::chunks.elements_of_his_chunk
          = (nico::auto_chunking::chunks.N_chunks > 1 && nico::auto_chunking::the_bytes_of_one_chunk_are_set())
                ? nico::auto_chunking::rows_of_a_chunk_of_the_bytes()
                : std::numeric_limits<long>::max();
      //// (an auto-chunking library is on whatever its model's N is: the switch is never N)
      nico::auto_chunking::chunks.on = true;
      nico::auto_chunking::first_rows_of_the_chunks.clear();
      nico::auto_chunking::chunks.first_rows_given = 0;
      //// (the workspace of the chunks sized from the rows of a chunk of the bytes of one chunk whenever the bytes are
      ////  set, at every number of chunks; 64 only before they are; the bytes' setter sizes it the same way, so
      ////  whichever setter runs last sizes it, before sampling; never from the model's N)
      const long normal_cs = nico::auto_chunking::the_bytes_of_one_chunk_are_set()
          ? nico::auto_chunking::rows_of_a_chunk_of_the_bytes() : 64L;
      nico::auto_chunking::workspace_of_the_chunks().allocate(
          static_cast<int>(std::max(normal_cs, 64L)), 64, 32, static_cast<int>(std::max(normal_cs, 64L)));

}
//// (the on and off switch of the check of every derivative, 0 = off, 1 = on (R_fn_check_the_value_and_every_
////  derivative_of_an_auto_chunked_library.R :11, :131, :139, :182): N and N_chunks are left as they are; the sampler
////  sets them by nico_chunked_var_set)
extern "C" __attribute__((visibility("default"), weak)) void nicostan_set_auto_chunking(int* on) {

      nico::auto_chunking::chunks.on = *on != 0;

}
//// (the bytes of one chunk from the calculator, M_bytes_per_chain / N_chunks (R_fn_compute_initial_N_chunks.R,
////  bytes_per_chunk_at_N_chunks): the loop engine's chunk; called by R as the check of every derivative calls it)
extern "C" __attribute__((visibility("default"), weak)) void nicostan_set_chunk_budget_bytes(double* bytes) {

      nico::auto_chunking::chunks.bytes_of_one_chunk = (bytes != nullptr && *bytes > 0.0) ? *bytes : 0.0;
      //// (cut RZ: his calculator's chunk for chunk_size_of_the_model(), its elements, at more chunks than one with the
      ////  bytes set; the N_chunks setters set it the same way, so whichever runs last decides)
      nico::auto_chunking::chunks.elements_of_his_chunk
          = (nico::auto_chunking::chunks.N_chunks > 1 && nico::auto_chunking::the_bytes_of_one_chunk_are_set())
                ? nico::auto_chunking::rows_of_a_chunk_of_the_bytes()
                : std::numeric_limits<long>::max();
      //// (the workspace of the chunks sized from the rows of a chunk of these bytes, as nico_chunked_var_set sizes it:
      ////  whichever setter runs last sizes it, before sampling)
      const long normal_cs = nico::auto_chunking::the_bytes_of_one_chunk_are_set()
          ? nico::auto_chunking::rows_of_a_chunk_of_the_bytes() : 64L;
      nico::auto_chunking::workspace_of_the_chunks().allocate(
          static_cast<int>(std::max(normal_cs, 64L)), 64, 32,
          static_cast<int>(std::max(normal_cs, 64L)));

}
extern "C" __attribute__((visibility("default"), weak)) int nicostan_bundled_math_abi_version() {

      return NICOSTAN_BUNDLED_MATH_ABI_VERSION;

}
extern "C" __attribute__((visibility("default"), weak)) void nicostan_bundled_math_abi_version_R(
    int* abi_version_out) {

      if (abi_version_out != nullptr) {
            *abi_version_out = NICOSTAN_BUNDLED_MATH_ABI_VERSION;
      }

}
//// (the chunks of the N rows given by their first rows: n_chunks rows, rising, the first 0, every one below N; N_chunks
////  becomes n_chunks; every list given before is dropped. A list that is not so is refused and equal chunks kept)
extern "C" __attribute__((visibility("default"), weak)) void nico_chunked_var_set_first_rows(int* N,
                                                                                         int* n_chunks,
                                                                                         int* first_rows) {

      ::nico::auto_chunking::glm_model_instance_epoch().fetch_add(
          1ULL, std::memory_order_acq_rel);
      ::nico::auto_chunking::phase2_model_epoch().fetch_add(
          1ULL, std::memory_order_acq_rel);
      nico::auto_chunking::chunks.N = *N;
      nico::auto_chunking::chunks.N_chunks = *n_chunks > 0 ? *n_chunks : 1;
      //// (cut RZ: his calculator's chunk for chunk_size_of_the_model(), as the bytes' setter sets it)
      nico::auto_chunking::chunks.elements_of_his_chunk
          = (nico::auto_chunking::chunks.N_chunks > 1 && nico::auto_chunking::the_bytes_of_one_chunk_are_set())
                ? nico::auto_chunking::rows_of_a_chunk_of_the_bytes()
                : std::numeric_limits<long>::max();
      //// (an auto-chunking library is on whatever its model's N is: the switch is never N)
      nico::auto_chunking::chunks.on = true;
      nico::auto_chunking::first_rows_of_the_chunks.clear();
      nico::auto_chunking::chunks.first_rows_given = 0;
      if (*n_chunks > 1) {
            if (nico::auto_chunking::keep_the_first_rows_of_the_chunks(*N, *n_chunks, first_rows)) {
                  nico::auto_chunking::chunks.first_rows_given = ++nico::auto_chunking::lists_of_first_rows_given;
            } else {
                  std::fprintf(stderr, "nico_chunked_var_set_first_rows: the list of %d first rows of the %d rows is "
                               "not rising from 0 below %d: equal chunks\n", *n_chunks, *N, *N);
            }
      }
      //// (the workspace of the chunks sized from the rows of a chunk of the bytes of one chunk whenever the bytes are
      ////  set, 64 only before they are; the lists' largest chunk is read by chunk_size_of as before)
      const long normal_cs = nico::auto_chunking::the_bytes_of_one_chunk_are_set()
          ? nico::auto_chunking::rows_of_a_chunk_of_the_bytes() : 64L;
      nico::auto_chunking::workspace_of_the_chunks().allocate(
          static_cast<int>(std::max(normal_cs, 64L)), 64, 32, static_cast<int>(std::max(normal_cs, 64L)));

}
//// (the chunks of the vectors of R rows, fewer than N (the subjects who did a test), at the same places: called after
////  nico_chunked_var_set_first_rows, before the first evaluation)
extern "C" __attribute__((visibility("default"), weak)) void nico_chunked_var_set_first_rows_of_fewer_rows(
    int* R,
    int* n_chunks,
    int* first_rows) {

      if (nico::auto_chunking::chunks.first_rows_given == 0) {
            std::fprintf(stderr, "nico_chunked_var_set_first_rows_of_fewer_rows: no list of the N rows given first\n");
            return;
      }
      if (!nico::auto_chunking::keep_the_first_rows_of_the_chunks(*R, *n_chunks, first_rows)) {
            std::fprintf(stderr, "nico_chunked_var_set_first_rows_of_fewer_rows: the list of %d first rows of the %d "
                         "rows is not rising from 0 below %d, or %d rows have one already: equal chunks there\n",
                         *n_chunks, *R, *R, *R);
            return;
      }
      ::nico::auto_chunking::glm_model_instance_epoch().fetch_add(
          1ULL, std::memory_order_acq_rel);
      ::nico::auto_chunking::phase2_model_epoch().fetch_add(
          1ULL, std::memory_order_acq_rel);
      nico::auto_chunking::chunks.first_rows_given = ++nico::auto_chunking::lists_of_first_rows_given;

}
extern "C" __attribute__((visibility("default"), weak)) void nico_auto_chunking_workspace_counts(
    double* bytes,
    double* operations,
    double* made_after_the_first,
    double* rows_made_whole) {

      *bytes = nico::auto_chunking::state_of_this_thread().workspace_bytes
            + nico::auto_chunking::state_of_this_thread().indexed_write_bytes;
      *operations = static_cast<double>(nico::auto_chunking::state_of_this_thread().pool.size());
      *made_after_the_first = nico::auto_chunking::state_of_this_thread().made_after_the_first;
      *rows_made_whole = nico::auto_chunking::state_of_this_thread().rows_made_whole;

}
//// (the loop engine's flushes in the process so far, by the way each went: the pass over the writes (v4), the way
////  below (v2), or given up; read from R by .C after a run; counts only)
extern "C" __attribute__((visibility("default"), weak)) void nico_loop_engine_flush_counts(double* by_v4,
                                                                                          double* by_v2,
                                                                                          double* given_up) {

      *by_v4 = static_cast<double>(::nico::auto_chunking::c09_flushes_by_v4().load(std::memory_order_relaxed));
      *by_v2 = static_cast<double>(::nico::auto_chunking::c09_flushes_by_v2().load(std::memory_order_relaxed));
      *given_up = static_cast<double>(::nico::auto_chunking::c09_chunks_given_up().load(std::memory_order_relaxed));

}
#ifdef STAN_SERVICES_UTIL_CREATE_RNG_HPP
namespace stan {
namespace services {
namespace util {
inline rng_t create_rng(unsigned int seed, int chain) {
      ::nico::auto_chunking::glm_model_instance_epoch().fetch_add(
          1ULL, std::memory_order_acq_rel);
      ::nico::auto_chunking::phase2_model_epoch().fetch_add(
          1ULL, std::memory_order_acq_rel);
      return create_rng(seed, static_cast<unsigned int>(chain));
}
}  // namespace util
}  // namespace services
}  // namespace stan
#endif
