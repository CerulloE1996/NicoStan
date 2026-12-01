#pragma once
#include <NicoStan/auto_chunking_in_var/aov_var_slice_workspace.hpp>
//// (cut SS1: the one calculator of a chunk's rows, functions/operands_of_a_function_run_by_chunks.hpp (MW1's form (ii):
////  the calculator's bytes of one chunk over the bytes of one row), declared here for the sub-steps of Stan's own body
////  below, which were a number of our own)
}  // namespace chunked_var
namespace chunked_functions {
__attribute__((noinline)) inline long rows_of_a_chunk_by_the_calculator(const long rows,
                                                                        const long bytes_of_a_row);
}  // namespace chunked_functions
namespace chunked_var {
//// ---- Chunked array-of-vectors / simplexes densities (dirichlet_lpdf, multi_normal*, multi_student_t*) ----
template <typename T>
struct is_array_of_eigen_vec : std::false_type {};
template <typename S, int R, int C, int Opt, int MR, int MC, typename Alloc>
struct is_array_of_eigen_vec<std::vector<Eigen::Matrix<S, R, C, Opt, MR, MC>, Alloc>>
    : std::integral_constant<bool, (R == 1 || C == 1)
                                       && (std::is_same<S, double>::value
                                           || std::is_same<S, stan::math::var>::value)> {};

template <::nico::chunked_var::call name>
inline constexpr bool is_array_of_vectors_density_call() {

      return name == ::nico::chunked_var::call::of_dirichlet_lpdf
          || name == ::nico::chunked_var::call::of_multi_normal_lpdf
          || name == ::nico::chunked_var::call::of_multi_normal_cholesky_lpdf
          || name == ::nico::chunked_var::call::of_multi_normal_prec_lpdf
          || name == ::nico::chunked_var::call::of_multi_student_t_lpdf
          || name == ::nico::chunked_var::call::of_multi_student_t_cholesky_lpdf;

}
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_array_of_vectors_density
    : std::integral_constant<bool, std::is_same<Plain, stan::math::var>::value
                                       && is_array_of_vectors_density_call<name>()
                                       && (is_array_of_eigen_vec<std::decay_t<P>>::value || ...)> {};

template <typename P>
inline bool aov_is_held_var_eigen(const P& p) noexcept {
      using D = std::decay_t<P>;
      if constexpr (is_plain_var_eigen<D>::value) {
            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1,
                                             D::RowsAtCompileTime, D::ColsAtCompileTime, D::Options>;
            const auto& st = reinterpret_cast<const st_t&>(p);
            if constexpr (D::RowsAtCompileTime == 1 || D::ColsAtCompileTime == 1) {
                  return st.nico_holds_an_operation();
            } else {
                  return !::nico::auto_chunking::is_gp_tagged_storage(st)
                         && (st.nico_in_columns() || st.nico_in_rows());
            }
      } else {
            return false;
      }
}

struct aov_bridge_closing_payload {
      double* vals = nullptr;
      double* adjs = nullptr;
      long R = 0;
      long base_idx = 0;
      int width = 0;
      bool is_row_held = false;
      bool vals_filled = false;
};

struct aov_bridge_closing {
      static double forward(::nico::auto_chunking::operation& op,
                            const long b,
                            const long n) {
            namespace ac = ::nico::auto_chunking;
            aov_bridge_closing_payload* pl = nullptr;
            std::memcpy(&pl, op.call_object, sizeof(pl));
            for (int j = 0; j < pl->width; j++) {
                  const double* col = ac::column_of(op, j, b, n, true);
                  if (!pl->vals_filled) {
                        if (!pl->is_row_held) {
                              std::memcpy(pl->vals + (pl->base_idx + j) * pl->R + b, col,
                                          static_cast<std::size_t>(n) * sizeof(double));
                        } else {
                              for (long t = 0; t < n; t++) {
                                    pl->vals[(b + t) * pl->R + (pl->base_idx + j)] = col[t];
                              }
                        }
                  }
            }
            return 0.0;
      }

      static void reverse(::nico::auto_chunking::operation& op,
                          const long b,
                          const long n,
                          const double seed) {
            namespace ac = ::nico::auto_chunking;
            aov_bridge_closing_payload* pl = nullptr;
            std::memcpy(&pl, op.call_object, sizeof(pl));
            for (int j = 0; j < pl->width; j++) {
                  if (!pl->is_row_held) {
                        ac::give(op, j, b, n, seed,
                                 ac::column_t(pl->adjs + (pl->base_idx + j) * pl->R + b, n));
                  } else {
                        double* tmp = op.scratch.col(0).data();
                        for (long t = 0; t < n; t++) {
                              tmp[t] = pl->adjs[(b + t) * pl->R + (pl->base_idx + j)];
                        }
                        ac::give(op, j, b, n, seed, ac::column_t(tmp, n));
                  }
            }
      }
};

struct aov_held_param_bridge {
      bool active = false;
      long rows = 0;
      long cols = 0;
      double* vals = nullptr;
      double* adjs = nullptr;
      stan::math::vari** close_varis = nullptr;
      int n_batches = 0;
      //// (the room of the param's nested vars, rows x cols, taken once with the bridge (numbers_kept_for_a_read): every
      ////  nested call makes its vars in place here, never an arena matrix per call)
      stan::math::var* vars_room = nullptr;
};

template <typename P>
inline void aov_build_held_bridge(const P& p, aov_held_param_bridge& br) {
      namespace ac = ::nico::auto_chunking;
      using D = std::decay_t<P>;
      if constexpr (is_plain_var_eigen<D>::value) {
            const long R = static_cast<long>(p.rows());
            const long C = static_cast<long>(p.cols());
            const long ne = R * C;
            //// (the room of the param's nested vars, held or not, taken once here, with the bridge; the held test moved below it)
            if (ne > 0) br.vars_room = reinterpret_cast<stan::math::var*>(ac::numbers_kept_for_a_read(ne));
            if (!aov_is_held_var_eigen(p)) return;
            if (ne <= 0) return;
            br.active = true;
            br.rows = R;
            br.cols = C;
            br.vals = ac::numbers_kept_for_a_read(ne);
            br.adjs = ac::numbers_kept_for_a_read(ne);
            std::fill(
                br.adjs,
                br.adjs + ne,
                0.0);
            (void)new ac::arena_adjoints_zero_vari(
                br.adjs,
                ne);

            auto launch_batch = [&](const std::uintptr_t* ops,
                                    const int w,
                                    const long op_R,
                                    const long base_idx,
                                    const bool is_row_held) -> stan::math::vari* {
                  const long k_b = ac::next_operation();
                  ac::operation& op_b = ac::state_of_this_thread().pool[k_b];
                  op_b.name = -1;
                  op_b.propto = false;
                  op_b.reads_the_nuisance_block = false;
                  op_b.gathers = false;
                  op_b.source = 0;
                  op_b.source_rows_of = nullptr;
                  op_b.folds = false;
                  op_b.selects_one_row = false;
                  op_b.scans = false;
                  op_b.multiplies_chunks = false;
                  op_b.rows = nullptr;
                  op_b.R = op_R;
                  op_b.one_piece = false;
                  op_b.whole = nullptr;
                  op_b.part = nullptr;
                  op_b.connected_closing = nullptr;
                  op_b.n_operands = w;
                  for (int j = 0; j < w; j++) {
                        op_b.operands[j] = ac::operand();
                        op_b.operands[j].kind = ac::held_operation;
                        op_b.operands[j].operation = static_cast<long>(ops[j]) - 1;
                        op_b.operands[j].rows = op_R;
                        op_b.operands[j].cols = 1;
                        op_b.operands[j].leading = op_R;
                        ac::operation_is_shared(ops[j]);
                        ac::bind_a_read_of_the_nuisance_block(op_b.operands[j]);
                  }
                  void* pmem = ac::bytes_on_the_arena(sizeof(aov_bridge_closing_payload));
                  auto* pl = new (pmem) aov_bridge_closing_payload{
                      br.vals, br.adjs, R, base_idx, w, is_row_held, false};
                  std::memcpy(op_b.call_object, &pl, sizeof(pl));
                  op_b.scratch_columns = 3;
                  op_b.forward_of_the_closing = &aov_bridge_closing::forward;
                  op_b.reverse_of_the_closing = &aov_bridge_closing::reverse;
                  ac::size_the_workspace(op_b, 0, 0);
                  stan::math::var v_close = ac::value_of_a_closing(k_b, 0.0);
                  pl->vals_filled = true;
                  return v_close.vi_;
            };

            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1,
                                             D::RowsAtCompileTime, D::ColsAtCompileTime, D::Options>;
            if constexpr (D::RowsAtCompileTime == 1 || D::ColsAtCompileTime == 1) {
                  const auto& sv = reinterpret_cast<const st_t&>(p);
                  const std::uintptr_t op_num = sv.nico_operation();
                  br.n_batches = 1;
                  br.close_varis = static_cast<stan::math::vari**>(
                      ac::bytes_on_the_arena(sizeof(stan::math::vari*)));
                  br.close_varis[0] = launch_batch(&op_num, 1, ne, 0, false);
            } else {
                  const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& sm
                      = reinterpret_cast<
                          const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(p);
                  if (sm.nico_in_columns() && !::nico::auto_chunking::is_gp_tagged_storage(sm)) {
                        const int nb = static_cast<int>((C + ac::max_operands - 1) / ac::max_operands);
                        br.n_batches = nb;
                        br.close_varis = static_cast<stan::math::vari**>(
                            ac::bytes_on_the_arena(static_cast<std::size_t>(nb) * sizeof(stan::math::vari*)));
                        int bi = 0;
                        for (long c0 = 0; c0 < C; c0 += ac::max_operands) {
                              const int w = static_cast<int>(std::min<long>(ac::max_operands, C - c0));
                              std::uintptr_t batch_ops[ac::max_operands];
                              for (int j = 0; j < w; j++) batch_ops[j] = sm.nico_operation_of_the_column(c0 + j);
                              br.close_varis[bi++] = launch_batch(batch_ops, w, R, c0, false);
                        }
                  } else {
                        const int nb = static_cast<int>((R + ac::max_operands - 1) / ac::max_operands);
                        br.n_batches = nb;
                        br.close_varis = static_cast<stan::math::vari**>(
                            ac::bytes_on_the_arena(static_cast<std::size_t>(nb) * sizeof(stan::math::vari*)));
                        int bi = 0;
                        for (long r0 = 0; r0 < R; r0 += ac::max_operands) {
                              const int w = static_cast<int>(std::min<long>(ac::max_operands, R - r0));
                              std::uintptr_t batch_ops[ac::max_operands];
                              for (int j = 0; j < w; j++) batch_ops[j] = sm.nico_operation_of_the_row(r0 + j);
                              br.close_varis[bi++] = launch_batch(batch_ops, w, C, r0, true);
                        }
                  }
            }
      } else if constexpr (every_call_is_a_var_matrix<D>::value) {
            //// (a var_value matrix param: the room of its nested vars, taken once here, with the bridge)
            const long ne = static_cast<long>(p.rows()) * static_cast<long>(p.cols());
            if (ne > 0) br.vars_room = reinterpret_cast<stan::math::var*>(ac::numbers_kept_for_a_read(ne));
      }
}

struct aov_small_param_collector {

      static constexpr long max_small_vars = 4096;

      template <typename P>
      static bool param_ok(const P& p, long& small_var_count) {
            using D = std::decay_t<P>;
            if constexpr (is_array_of_eigen_vec<D>::value) {
                  //// (cut AOV1 b: observations whose K is min(49, chunk_size) or more are declined: Stan's body would
                  ////  make K-sized temporaries for each)
                  if (p.size() > 0
                      && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(p[0].size()))) {
                        return false;
                  }
                  return true;
            } else if constexpr (stan::is_stan_scalar<D>::value) {
                  if constexpr (stan::is_var<D>::value) small_var_count += 1;
                  return small_var_count <= max_small_vars;
            } else if constexpr (std::is_same<D, std::vector<int>>::value) {
                  return true;
            } else if constexpr (every_call_is_a_var_matrix<D>::value) {
                  if constexpr (!std::is_same<typename D::value_type::Scalar, double>::value) {
                        return false;
                  } else {
                        if (p.vi_ == nullptr) return false;
                        const long r = static_cast<long>(p.rows());
                        const long c = static_cast<long>(p.cols());
                        if (r <= 0 || c <= 0 || r > max_small_vars || c > max_small_vars) return false;
                        const long ne = r * c;
                        if (ne > max_small_vars) return false;
                        //// (cut AOV1: as for an Eigen operand, the rule's own test on its total r c)
                        if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(ne)) return false;
                        small_var_count += ne;
                        return small_var_count <= max_small_vars;
                  }
            } else if constexpr (stan::is_eigen<D>::value) {
                  if constexpr ((!std::is_same<typename D::Scalar, double>::value
                                 && !std::is_same<typename D::Scalar, stan::math::var_value<double>>::value)
                                || (static_cast<int>(D::Flags) & static_cast<int>(Eigen::DirectAccessBit)) == 0) {
                        return false;
                  } else {
                        const long r = static_cast<long>(p.rows());
                        const long c = static_cast<long>(p.cols());
                        if (r <= 0 || c <= 0 || r > max_small_vars || c > max_small_vars) return false;
                        const long ne = r * c;
                        if (ne > max_small_vars) return false;
                        //// (cut AOV1: an operand of min(49, chunk_size) elements or more, its total r c by the rule's own
                        ////  test, is never a small parameter: each chunk's Stan body would work on it whole, a K x K
                        ////  and its factor in every chunk; declined, so the call goes on to b03 / its file's named stop)
                        if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(ne)) return false;
                        if constexpr (std::is_same<typename D::Scalar, stan::math::var_value<double>>::value) {
                              small_var_count += ne;
                        }
                        return small_var_count <= max_small_vars;
                  }
            } else {
                  return false;
            }
      }

      template <typename P>
      static void collect_adj_dsts(const P& p,
                                   const aov_held_param_bridge& br,
                                   double** dst,
                                   long& idx) {
            using D = std::decay_t<P>;
            if constexpr (!is_array_of_eigen_vec<D>::value) {
                  if constexpr (std::is_same<D, stan::math::var>::value) {
                        dst[idx++] = &p.vi_->adj_;
                  } else if constexpr (every_call_is_a_var_matrix<D>::value) {
                        if constexpr (std::is_same<typename D::value_type::Scalar, double>::value) {
                              auto& adj_ref = p.adj();
                              const long n_rows = static_cast<long>(p.rows());
                              const long n_cols = static_cast<long>(p.cols());
                              for (long col = 0; col < n_cols; col++) {
                                    for (long row = 0; row < n_rows; row++) {
                                          dst[idx++] = &adj_ref.coeffRef(row, col);
                                    }
                              }
                        }
                  } else if constexpr (stan::is_eigen<D>::value) {
                        if constexpr (std::is_same<typename D::Scalar, stan::math::var_value<double>>::value
                                      && (static_cast<int>(D::Flags) & static_cast<int>(Eigen::DirectAccessBit)) != 0) {
                              if (br.active) {
                                    const long n = br.rows * br.cols;
                                    for (long i = 0; i < n; i++) dst[idx++] = &br.adjs[i];
                              } else {
                                    const long n = static_cast<long>(p.size());
                                    const stan::math::var_value<double>* ptr = p.data();
                                    for (long i = 0; i < n; i++) dst[idx++] = &ptr[i].vi_->adj_;
                              }
                        }
                  }
            }
      }

      template <typename D>
      static auto make_nested_param_from_bridge(const aov_held_param_bridge& br) {
            constexpr int R_ct = D::RowsAtCompileTime;
            constexpr int C_ct = D::ColsAtCompileTime;
            //// stan::math::arena_matrix<Eigen::Matrix<stan::math::var, R_ct, C_ct>> m(br.rows, br.cols);
            if (br.vars_room == nullptr) {
                  throw std::domain_error("make_nested_param_from_bridge: the room of the nested vars was never taken");
            }
            Eigen::Map<Eigen::Matrix<stan::math::var, R_ct, C_ct>> m(br.vars_room, br.rows, br.cols);
            const long n = br.rows * br.cols;
            for (long i = 0; i < n; i++) new (br.vars_room + i) stan::math::var(br.vals[i]);
            return m;
      }

      template <typename P>
      static auto make_nested_param(const P& p, const aov_held_param_bridge& br) {
            using D = std::decay_t<P>;
            if constexpr (std::is_same<D, stan::math::var>::value) {
                  return stan::math::var(p.val());
            } else if constexpr (stan::is_stan_scalar<D>::value) {
                  return p;
            } else if constexpr (std::is_same<D, std::vector<int>>::value) {
                  return std::cref(p);
            } else if constexpr (every_call_is_a_var_matrix<D>::value) {
                  constexpr int R_ct = (D::RowsAtCompileTime == 1) ? 1 : -1;
                  constexpr int C_ct = (D::ColsAtCompileTime == 1) ? 1 : -1;
                  const long n_rows = static_cast<long>(p.rows());
                  const long n_cols = static_cast<long>(p.cols());
                  //// stan::math::arena_matrix<Eigen::Matrix<stan::math::var_value<double>, R_ct, C_ct>> m(
                  ////     n_rows,
                  ////     n_cols);
                  if (br.vars_room == nullptr && n_rows * n_cols > 0) {
                        throw std::domain_error("make_nested_param: the room of the nested vars of a var_value matrix was never taken");
                  }
                  Eigen::Map<Eigen::Matrix<stan::math::var_value<double>, R_ct, C_ct>> m(br.vars_room, n_rows, n_cols);
                  const auto& val_ref = p.val();
                  for (long col = 0; col < n_cols; col++) {
                        for (long row = 0; row < n_rows; row++) {
                              new (br.vars_room + col * n_rows + row) stan::math::var_value<double>(val_ref.coeff(row, col));
                        }
                  }
                  return m;
            } else if constexpr (stan::is_eigen<D>::value
                                 && (static_cast<int>(D::Flags) & static_cast<int>(Eigen::DirectAccessBit)) == 0) {
                  //// (an expression param_ok refuses: never run)
                  return p;
            } else if constexpr (stan::is_eigen<D>::value) {
                  constexpr int R_ct = D::RowsAtCompileTime;
                  constexpr int C_ct = D::ColsAtCompileTime;
                  if constexpr (std::is_same<typename D::Scalar, stan::math::var_value<double>>::value) {
                        if (br.active) {
                              return make_nested_param_from_bridge<D>(br);
                        }
                        //// stan::math::arena_matrix<Eigen::Matrix<stan::math::var_value<double>, R_ct, C_ct>> m(p.rows(), p.cols());
                        if (br.vars_room == nullptr && p.size() > 0) {
                              throw std::domain_error("make_nested_param: the room of the nested vars was never taken");
                        }
                        Eigen::Map<Eigen::Matrix<stan::math::var_value<double>, R_ct, C_ct>> m(br.vars_room, p.rows(), p.cols());
                        const long n = static_cast<long>(p.size());
                        const stan::math::var_value<double>* src = p.data();
                        for (long i = 0; i < n; i++) new (br.vars_room + i) stan::math::var_value<double>(src[i].val());
                        return m;
                  } else {
                        return Eigen::Map<const Eigen::Matrix<double, R_ct, C_ct>>(p.data(), p.rows(), p.cols());
                  }
            }
      }

      template <typename P, typename Arg>
      static void add_param_adj(const Arg& arg, double* dst, long& idx) {
            using D = std::decay_t<P>;
            if constexpr (!is_array_of_eigen_vec<D>::value) {
                  if constexpr (std::is_same<D, stan::math::var>::value) {
                        dst[idx++] += arg.adj();
                  } else if constexpr (every_call_is_a_var_matrix<D>::value) {
                        if constexpr (std::is_same<typename D::value_type::Scalar, double>::value) {
                              const long n_rows = static_cast<long>(arg.rows());
                              const long n_cols = static_cast<long>(arg.cols());
                              for (long col = 0; col < n_cols; col++) {
                                    for (long row = 0; row < n_rows; row++) {
                                          dst[idx++] += arg.coeff(row, col).adj();
                                    }
                              }
                        }
                  } else if constexpr (stan::is_eigen<D>::value) {
                        if constexpr (std::is_same<typename D::Scalar, stan::math::var_value<double>>::value) {
                              const long n = static_cast<long>(arg.size());
                              for (long i = 0; i < n; i++) dst[idx++] += arg.coeff(i).adj();
                        }
                  }
            }
      }

      template <typename... P_args, typename Tuple, std::size_t... J>
      static void add_tuple_adjs(const Tuple& arguments,
                                 double* dst,
                                 const std::index_sequence<J...>&) {
            long sidx = 0;
            (add_param_adj<P_args>(std::get<J>(arguments), dst, sidx), ...);
      }

};

struct aov_small_vars_vari final : public stan::math::vari {

      double** adj_dsts_;
      const double* grads_;
      long n_;
      stan::math::vari** close_varis_;
      int n_close_;

      aov_small_vars_vari(const double val,
                          double** adj_dsts,
                          const double* grads,
                          const long n,
                          stan::math::vari** close_varis = nullptr,
                          const int n_close = 0)
          : stan::math::vari(val),
            adj_dsts_(adj_dsts),
            grads_(grads),
            n_(n),
            close_varis_(close_varis),
            n_close_(n_close) {}

      void chain() final {
            const double a = adj_;
            //// (cut ZS4: an adjoint of 0 makes its adds, 0 x grads, and arms the bridges, whose closings give the block the
            ////  adds land in, as stock's tape adds 0 x p; only the probe and the seeded pass, whose marks and stop below
            ////  are for a non-zero adjoint, still return at 0)
            if (a == 0.0
                && (::nico::auto_chunking::off_tls_aux().c09_probe_pass_of_the_evaluation
                        == ::nico::auto_chunking::state_of_this_thread().evaluations
                    || ::nico::auto_chunking::off_tls_aux().c09_seeded_pass_of_the_evaluation
                           == ::nico::auto_chunking::state_of_this_thread().evaluations)) {
                  return;
            }
            //// (cut PR1: in a loop chunk's probe pass it sets closing adjoints to 1, which the undo cannot mirror)
            if (__builtin_expect(::nico::auto_chunking::off_tls_aux().c09_probe_pass_of_the_evaluation
                                     == ::nico::auto_chunking::state_of_this_thread().evaluations, 0)) {
                  ::nico::auto_chunking::off_tls_aux().c09_probe_reached_an_unmirrored_site = true;
            }
            //// (cut SA1: in a loop chunk's seeded pass the adds through adj_dsts_ may land outside the nodes the pass
            ////  sets back, and the closings it sets to 1 would run on the pass)
            if (__builtin_expect(::nico::auto_chunking::off_tls_aux().c09_seeded_pass_of_the_evaluation
                                     == ::nico::auto_chunking::state_of_this_thread().evaluations, 0)) {
                  ::nico::auto_chunking::never_run_unchunked("a loop chunk's seeded pass runs aov_small_vars_vari", n_);
            }
            for (long i = 0; i < n_; i++) {
                  *(adj_dsts_[i]) += a * grads_[i];
            }
            for (int m = 0; m < n_close_; m++) {
                  close_varis_[m]->adj_ = 1.0;
            }
      }

};

struct aov_backed_desc {
      bool active = false;
      bool is_nuis = false;
      const stan::math::var* base_ptr = nullptr;
      std::size_t base_pos = 0;
      long stride = 0;
      int k_cols = 0;
};

template <typename A>
inline bool aov_match_col_hint_flat_param(const A& p,
                                          const stan::math::var*& base_ptr,
                                          Eigen::Index& cols_out,
                                          Eigen::Index& stride_out) {
      namespace ac = ::nico::auto_chunking;
      const auto* ch = ac::find_column_array_hint(p);
      if (ch == nullptr || ch->cols <= 0 || ch->col_ops == nullptr) return false;
      const auto& st = ac::state_of_this_thread();
      const long K = static_cast<long>(ch->cols);
      const long N = static_cast<long>(p.size());
      const long op0_idx = static_cast<long>(ch->col_ops[0]) - 1;
      if (op0_idx < 0 || op0_idx >= st.taken) return false;
      const ac::operation& op0 = st.pool[op0_idx];
      if (op0.forward != &ac::forward_of_a_parameter_column
          || op0.operands[0].vars == nullptr || op0.R != N || op0.operands[0].stride < K) {
            return false;
      }
      const stan::math::var* ptr0 = op0.operands[0].vars;
      const long stride = op0.operands[0].stride;
      for (long c = 1; c < K; c++) {
            const long opc_idx = static_cast<long>(ch->col_ops[c]) - 1;
            if (opc_idx < 0 || opc_idx >= st.taken) return false;
            const ac::operation& opc = st.pool[opc_idx];
            if (opc.forward != &ac::forward_of_a_parameter_column
                || opc.operands[0].vars != ptr0 + c
                || opc.operands[0].stride != stride || opc.R != N) {
                  return false;
            }
      }
      base_ptr = ptr0;
      cols_out = static_cast<Eigen::Index>(K);
      stride_out = static_cast<Eigen::Index>(stride);
      return true;
}

template <typename A>
inline bool aov_match_col_hint_flat_nuis(const A& p,
                                         std::size_t& base_pos_out,
                                         Eigen::Index& cols_out,
                                         std::size_t& stride_out) {
      namespace ac = ::nico::auto_chunking;
      const auto* ch = ac::find_column_array_hint(p);
      if (ch == nullptr || ch->cols <= 0 || ch->col_ops == nullptr) return false;
      const auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
      if (block == nullptr || block->values == nullptr) return false;
      const auto& st = ac::state_of_this_thread();
      const long K = static_cast<long>(ch->cols);
      const long N = static_cast<long>(p.size());
      const long op0_idx = static_cast<long>(ch->col_ops[0]) - 1;
      if (op0_idx < 0 || op0_idx >= st.taken) return false;
      const ac::operation& op0 = st.pool[op0_idx];
      if (!op0.reads_the_nuisance_block || op0.nuisance_values == nullptr
          || op0.R != N || op0.nuisance_stride < K) {
            return false;
      }
      const double* v0 = op0.nuisance_values;
      if (v0 < block->values) return false;
      const std::size_t pos0 = static_cast<std::size_t>(v0 - block->values);
      const long stride = op0.nuisance_stride;
      for (long c = 1; c < K; c++) {
            const long opc_idx = static_cast<long>(ch->col_ops[c]) - 1;
            if (opc_idx < 0 || opc_idx >= st.taken) return false;
            const ac::operation& opc = st.pool[opc_idx];
            if (!opc.reads_the_nuisance_block
                || opc.nuisance_values != v0 + c
                || opc.nuisance_stride != stride || opc.R != N) {
                  return false;
            }
      }
      base_pos_out = pos0;
      cols_out = static_cast<Eigen::Index>(K);
      stride_out = static_cast<std::size_t>(stride);
      return true;
}

template <typename P>
inline bool aov_check_vec_arg(const P& p,
                              long& N_out,
                              long& K_out,
                              bool& any_var_aov,
                              int& var_aov_count,
                              int& total_var_cols,
                              bool& all_var_aov_backed,
                              bool& all_var_aov_flat_backed) {

      namespace ac = ::nico::auto_chunking;
      using D = std::decay_t<P>;
      if constexpr (!is_array_of_eigen_vec<D>::value) {
            return true;
      } else {
            const long N = static_cast<long>(p.size());
            if (N <= 0 || !ac::rows_are_cut(N)) return false;
            if (N_out != 0 && N != N_out) return false;
            N_out = N;
            const long K = static_cast<long>(p[0].size());
            if (K <= 0 || K > aov_small_param_collector::max_small_vars) return false;
            if (K_out != 0 && K != K_out) return false;
            K_out = K;
            if constexpr (std::is_same<typename D::value_type::Scalar, stan::math::var>::value) {
                  any_var_aov = true;
                  ++var_aov_count;
                  total_var_cols += static_cast<int>(K);
                  const stan::math::var* base_ptr = nullptr;
                  Eigen::Index pcols = 0;
                  Eigen::Index pstride = 0;
                  if ((ac::match_parameter_array_layout(p, base_ptr, pcols, pstride)
                       || aov_match_col_hint_flat_param(p, base_ptr, pcols, pstride)) && pcols == K) {
                        return true;
                  }
                  std::size_t npos = 0;
                  Eigen::Index ncols = 0;
                  std::size_t nstride = 0;
                  if ((ac::match_nuisance_array_layout(p, npos, ncols, nstride)
                       || aov_match_col_hint_flat_nuis(p, npos, ncols, nstride)) && ncols == K) {
                        return true;
                  }
                  all_var_aov_flat_backed = false;
                  if (const auto* ch = ac::find_column_array_hint(p)) {
                        if (ch->cols == K) return true;
                  }
                  all_var_aov_backed = false;
                  return false;
            } else {
                  return true;
            }
      }

}

template <typename P>
inline bool held_aov_elem_arg_ok(const P& p,
                                   long& N_raw,
                                   long& K_raw,
                                   bool& any_held,
                                   long& total_vars) {
      //// (every size is held: no cap on the count of vars; the buffers are sized by the count)
      using D = std::decay_t<P>;
      if constexpr (is_array_of_eigen_vec<D>::value) {
            const long N_arg = static_cast<long>(p.size());
            if (N_arg <= 0) return false;
            if (N_raw != 0 && N_arg != N_raw) return false;
            N_raw = N_arg;
            const long K_arg = static_cast<long>(p[0].size());
            if (K_arg <= 0) return false;
            //// (cut AOV1 b: an observation of min(49, chunk_size) elements or more is declined, as the fast path's)
            if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(K_arg)) return false;
            if (K_raw != 0 && K_arg != K_raw) return false;
            K_raw = K_arg;
            for (long i = 0; i < N_arg; i++) {
                  if (static_cast<long>(p[static_cast<std::size_t>(i)].size()) != K_arg) return false;
                  if constexpr (std::is_same<typename D::value_type::Scalar, stan::math::var>::value) {
                        if (aov_is_held_var_eigen(p[static_cast<std::size_t>(i)])) any_held = true;
                  }
            }
            if constexpr (std::is_same<typename D::value_type::Scalar, stan::math::var>::value) {
                  total_vars += N_arg * K_arg;
                  return true;
            }
            return true;
      } else if constexpr (stan::is_stan_scalar<D>::value) {
            if constexpr (stan::is_var<D>::value) total_vars += 1;
            return true;
      } else if constexpr (every_call_is_a_var_matrix<D>::value) {
            if constexpr (!std::is_same<typename D::value_type::Scalar, double>::value) {
                  return false;
            } else {
                  if (p.vi_ == nullptr) return false;
                  const long r = static_cast<long>(p.rows());
                  const long c = static_cast<long>(p.cols());
                  if (r <= 0 || c <= 0) return false;
                  if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(r * c)) return false;
                  total_vars += r * c;
                  return true;
            }
      } else if constexpr (stan::is_eigen<D>::value) {
            if constexpr (!std::is_same<typename D::Scalar, double>::value
                          && !std::is_same<typename D::Scalar, stan::math::var_value<double>>::value) {
                  return false;
            } else {
                  const long r = static_cast<long>(p.rows());
                  const long c = static_cast<long>(p.cols());
                  if (r <= 0 || c <= 0) return false;
                  //// (cut AOV1 b: a matrix operand of min(49, chunk_size) elements or more, its total r c, is declined:
                  ////  each observation's pass would make it again with its factor)
                  if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(r * c)) return false;
                  if constexpr (std::is_same<typename D::Scalar, stan::math::var_value<double>>::value) {
                        if constexpr (is_plain_var_eigen<D>::value && D::RowsAtCompileTime == -1
                                      && D::ColsAtCompileTime == -1) {
                              const auto& st = reinterpret_cast<const ::nico::auto_chunking::var_matrix_storage&>(p);
                              if (::nico::auto_chunking::is_gp_tagged_storage(st)) return false;
                        }
                        if (aov_is_held_var_eigen(p)) any_held = true;
                        total_vars += r * c;
                        return true;
                  }
                  return true;
            }
      } else {
            return false;
      }
}

template <::nico::chunked_var::call name, typename... P>
inline bool array_of_vectors_density_is_taken(const P&... p) {

      namespace ac = ::nico::auto_chunking;
      if (!ac::chunking_is_on() || ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) {
            return false;
      }
      long N = 0;
      long K = 0;
      bool any_var_aov = false;
      int var_aov_count = 0;
      int total_var_cols = 0;
      bool all_var_aov_backed = true;
      bool all_var_aov_flat_backed = true;
      bool ok = (aov_check_vec_arg(p, N, K, any_var_aov, var_aov_count, total_var_cols,
                                   all_var_aov_backed, all_var_aov_flat_backed) && ...);
      if (ok && N > 0 && K > 0) {
            long small_var_count = 0;
            if ((aov_small_param_collector::param_ok(p, small_var_count) && ...)) {
                  if (!any_var_aov) {
                        if (small_var_count > 0) return true;
                  } else if (all_var_aov_backed
                             && (total_var_cols <= ac::max_operands || all_var_aov_flat_backed)) {
                        return true;
                  }
            }
      }
      //// Individually-held array[N] vector[K] / simplex[K] (N uncut or non-flat, K cut/held)
      long N_raw = 0;
      long K_raw = 0;
      bool any_held = false;
      long total_vars = 0;
      if ((held_aov_elem_arg_ok(p, N_raw, K_raw, any_held, total_vars) && ...)
          && N_raw > 0 && K_raw > 0 && any_held && total_vars > 0) {
            return true;
      }
      return false;

}

template <typename F, typename... P>
struct closing_aov_by_stans_own_body {

      static constexpr int max_k = ::nico::auto_chunking::max_operands;
      //// (cut SS2: the sub-step is the calculator's, in run_forward)
      // static constexpr int max_sub = 32;

      struct payload {
            F f;
            int total_cols = 0;
            int n_small_vars = 0;
            int n_close = 0;
            int var_arg_col_off[sizeof...(P)]{};
            int var_arg_k[sizeof...(P)]{};
            const void* arg_ptrs[sizeof...(P)]{};
            aov_held_param_bridge bridges[sizeof...(P)]{};
            double** small_adj_dsts = nullptr;
            stan::math::vari** close_varis = nullptr;
      };

      template <typename PJ>
      static auto make_sub_arg(::nico::auto_chunking::operation& op,
                               const payload& pl,
                               const int j,
                               const long b_chunk,
                               const long sub_off,
                               const long sub_n,
                               const double* const* col_ptrs) {

            namespace ac = ::nico::auto_chunking;
            using D = std::decay_t<PJ>;
            if constexpr (is_array_of_eigen_vec<D>::value) {
                  using Vec = typename D::value_type;
                  using S = typename Vec::Scalar;
                  if constexpr (std::is_same<S, stan::math::var>::value) {
                        const int off_c = pl.var_arg_col_off[j];
                        const int K = pl.var_arg_k[j];
                        std::vector<Vec>& buf = persistent_aov_var_slice_buf<Vec>(j, sub_n, K);
                        for (long i = 0; i < sub_n; i++) {
                              Vec& v = buf[static_cast<std::size_t>(i)];
                              for (int c = 0; c < K; c++) {
                                    v.coeffRef(c) = stan::math::var(col_ptrs[off_c + c][sub_off + i]);
                              }
                        }
                        void* mem = stan::math::ChainableStack::instance_->memalloc_.alloc(
                            sizeof(ac::range_of_an_array<Vec>));
                        const std::vector<Vec>& view
                            = *new (mem) ac::range_of_an_array<Vec>(
                                buf.data(), static_cast<std::size_t>(sub_n));
                        return std::cref(view);
                  } else {
                        const auto* arr_data = static_cast<const Vec*>(pl.arg_ptrs[j]);
                        void* mem = stan::math::ChainableStack::instance_->memalloc_.alloc(
                            sizeof(ac::range_of_an_array<Vec>));
                        const std::vector<Vec>& view
                            = *new (mem) ac::range_of_an_array<Vec>(
                                arr_data + b_chunk + sub_off, static_cast<std::size_t>(sub_n));
                        return std::cref(view);
                  }
            } else if constexpr (every_call_is_a_var_matrix<D>::value) {
                  const auto& param = *static_cast<const D*>(pl.arg_ptrs[j]);
                  return aov_small_param_collector::make_nested_param(param, pl.bridges[j]);
            } else if constexpr (stan::is_eigen<D>::value) {
                  using S = typename D::Scalar;
                  constexpr int R_ct = D::RowsAtCompileTime;
                  constexpr int C_ct = D::ColsAtCompileTime;
                  if constexpr (std::is_same<S, stan::math::var>::value) {
                        if (pl.bridges[j].active) {
                              return aov_small_param_collector::make_nested_param_from_bridge<D>(pl.bridges[j]);
                        }
                  }
                  using ArenaM = stan::math::arena_matrix<Eigen::Matrix<S, R_ct, C_ct>>;
                  const auto& param = *static_cast<const ArenaM*>(pl.arg_ptrs[j]);
                  return aov_small_param_collector::make_nested_param(param, pl.bridges[j]);
            } else {
                  const auto& param = *static_cast<const D*>(pl.arg_ptrs[j]);
                  return aov_small_param_collector::make_nested_param(param, pl.bridges[j]);
            }

      }

      template <typename PJ, typename Arg>
      static void collect_sub_adj(::nico::auto_chunking::operation& op,
                                  const payload& pl,
                                  const int j,
                                  const Arg& arg,
                                  const long sub_off,
                                  const long sub_n,
                                  long& small_idx) {

            using D = std::decay_t<PJ>;
            if constexpr (is_array_of_eigen_vec<D>::value) {
                  if constexpr (std::is_same<typename D::value_type::Scalar, stan::math::var>::value) {
                        const int off_c = pl.var_arg_col_off[j];
                        const int K = pl.var_arg_k[j];
                        for (long i = 0; i < sub_n; i++) {
                              for (int c = 0; c < K; c++) {
                                    op.scratch.coeffRef(sub_off + i, 3 + off_c + c)
                                        = arg[static_cast<std::size_t>(i)].coeff(c).adj();
                              }
                        }
                  }
            } else {
                  aov_small_param_collector::add_param_adj<PJ>(arg, op.small_adjoints.data(), small_idx);
            }

      }

      template <std::size_t... J>
      static double run_forward(::nico::auto_chunking::operation& op,
                                const long b,
                                const long n,
                                const std::index_sequence<J...>&) {

            namespace ac = ::nico::auto_chunking;
            payload* pl = nullptr;
            std::memcpy(&pl, op.call_object, sizeof(pl));
            const int total_c = pl->total_cols;
            //// (stays: one pointer for each column operand, max_k = max_operands = 16 the engine's fixed count of
            ////  operand slots; the columns themselves are in the blocks column_of gives)
            const double* col_ptrs[max_k]{};
            for (int c = 0; c < total_c; c++) {
                  col_ptrs[c] = ac::column_of(op, c, b, n, true);
            }
            if (pl->n_small_vars > 0) {
                  op.small_adjoints.head(pl->n_small_vars).setZero();
            }
            double total_val = 0.0;
            //// (cut SS2: the sub-step from the one calculator, SS1's form as the backed paths take it (the bytes of one
            ////  row of the nested tape, 16 for each of its parameter columns and two more), in place of a fixed 32)
            const long sub_step = ::nico::chunked_functions::rows_of_a_chunk_by_the_calculator(n,
                                                                                                 16L * (static_cast<long>(total_c) + 2L));
            for (long off = 0; off < n; off += sub_step) {
                  const long sub_n = std::min<long>(sub_step, n - off);
                  const stan::math::nested_rev_autodiff nested;
                  auto arguments = std::make_tuple(
                      make_sub_arg<P>(op, *pl, static_cast<int>(J), b, off, sub_n, col_ptrs)...);
                  stan::math::var lp = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                        return ::nico::auto_chunking::nico_apply_unwrapped(pl->f, arguments);
                  });
                  lp.grad();
                  total_val += lp.val();
                  long small_idx = 0;
                  (collect_sub_adj<P>(op, *pl, static_cast<int>(J), std::get<J>(arguments),
                                      off, sub_n, small_idx), ...);
            }
            return total_val;

      }

      static double forward(::nico::auto_chunking::operation& op,
                            const long b,
                            const long n) {

            return run_forward(op, b, n, std::index_sequence_for<P...>());

      }

      static void reverse(::nico::auto_chunking::operation& op,
                          const long b,
                          const long n,
                          const double seed) {

            namespace ac = ::nico::auto_chunking;
            payload* pl = nullptr;
            std::memcpy(&pl, op.call_object, sizeof(pl));
            const int total_c = pl->total_cols;
            for (int c = 0; c < total_c; c++) {
                  ac::give(op, c, b, n, seed, ac::column_t(op.scratch.col(3 + c).data(), n));
            }
            //// (cut AOV2: the small parameters' chunk sums seed-free while the pass waits for the seed, the seed taken
            ////  once after the last chunk by finish_of_the_one_numbers, SD1 b's form)
            // for (int s = 0; s < pl->n_small_vars; s++) {
            //       *(pl->small_adj_dsts[s]) += seed * op.small_adjoints.coeff(s);
            // }
            ac::give_the_closings_own_partials(op, seed, op.small_adjoints.data(), pl->n_small_vars, pl->small_adj_dsts);
            for (int m = 0; m < pl->n_close; m++) {
                  pl->close_varis[m]->adj_ = 1.0;
            }

      }
      //// (cut AOV2: after the last chunk, seed times each small parameter's sum into its adjoint, once)
      static void finish_of_the_one_numbers(::nico::auto_chunking::operation& op,
                                            const double seed) {

            payload* pl = nullptr;
            std::memcpy(&pl, op.call_object, sizeof(pl));
            ::nico::auto_chunking::give_the_closings_own_partials_their_seed(op, seed, pl->n_small_vars,
                                                                            pl->small_adj_dsts);

      }

};

template <typename F, typename... P>
struct aov_backed_payload {
      F f;
      long N = 0;
      long sub_step = 0;
      int n_small_vars = 0;
      int n_close = 0;
      aov_backed_desc descs[sizeof...(P)]{};
      const void* arg_ptrs[sizeof...(P)]{};
      aov_held_param_bridge bridges[sizeof...(P)]{};
      double** small_adj_dsts = nullptr;
      stan::math::vari** close_varis = nullptr;
};

template <typename F, typename... P>
struct aov_backed_var_vari final : public stan::math::vari {

      aov_backed_payload<F, P...>* pl_;

      aov_backed_var_vari(const double val, aov_backed_payload<F, P...>* pl)
          : stan::math::vari(val), pl_(pl) {}

      template <typename PJ>
      static auto make_sub_arg(const aov_backed_payload<F, P...>& pl,
                               const int j,
                               const long row_start,
                               const long sub_n) {

            namespace ac = ::nico::auto_chunking;
            using D = std::decay_t<PJ>;
            if constexpr (is_array_of_eigen_vec<D>::value) {
                  using Vec = typename D::value_type;
                  using S = typename Vec::Scalar;
                  if constexpr (std::is_same<S, stan::math::var>::value) {
                        const aov_backed_desc& d = pl.descs[j];
                        const int K = d.k_cols;
                        const auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
                        std::vector<Vec>& buf = persistent_aov_var_slice_buf<Vec>(j, sub_n, K);
                        for (long i = 0; i < sub_n; i++) {
                              Vec& v = buf[static_cast<std::size_t>(i)];
                              const long row = row_start + i;
                              for (int c = 0; c < K; c++) {
                                    const double val = d.is_nuis
                                        ? block->values[d.base_pos + static_cast<std::size_t>(row * d.stride + c)]
                                        : d.base_ptr[row * d.stride + c].val();
                                    v.coeffRef(c) = stan::math::var(val);
                              }
                        }
                        void* mem = stan::math::ChainableStack::instance_->memalloc_.alloc(
                            sizeof(ac::range_of_an_array<Vec>));
                        const std::vector<Vec>& view
                            = *new (mem) ac::range_of_an_array<Vec>(
                                buf.data(), static_cast<std::size_t>(sub_n));
                        return std::cref(view);
                  } else {
                        const auto* arr_data = static_cast<const Vec*>(pl.arg_ptrs[j]);
                        void* mem = stan::math::ChainableStack::instance_->memalloc_.alloc(
                            sizeof(ac::range_of_an_array<Vec>));
                        const std::vector<Vec>& view
                            = *new (mem) ac::range_of_an_array<Vec>(
                                arr_data + row_start, static_cast<std::size_t>(sub_n));
                        return std::cref(view);
                  }
            } else if constexpr (every_call_is_a_var_matrix<D>::value) {
                  const auto& param = *static_cast<const D*>(pl.arg_ptrs[j]);
                  return aov_small_param_collector::make_nested_param(param, pl.bridges[j]);
            } else if constexpr (stan::is_eigen<D>::value) {
                  using S = typename D::Scalar;
                  constexpr int R_ct = D::RowsAtCompileTime;
                  constexpr int C_ct = D::ColsAtCompileTime;
                  if constexpr (std::is_same<S, stan::math::var>::value) {
                        if (pl.bridges[j].active) {
                              return aov_small_param_collector::make_nested_param_from_bridge<D>(pl.bridges[j]);
                        }
                  }
                  using ArenaM = stan::math::arena_matrix<Eigen::Matrix<S, R_ct, C_ct>>;
                  const auto& param = *static_cast<const ArenaM*>(pl.arg_ptrs[j]);
                  return aov_small_param_collector::make_nested_param(param, pl.bridges[j]);
            } else {
                  const auto& param = *static_cast<const D*>(pl.arg_ptrs[j]);
                  return aov_small_param_collector::make_nested_param(param, pl.bridges[j]);
            }

      }

      template <typename PJ, typename Arg>
      static void scatter_sub_adj(const aov_backed_payload<F, P...>& pl,
                                  const int j,
                                  const Arg& arg,
                                  const long row_start,
                                  const long sub_n,
                                  const double a,
                                  double* const sums_of_the_small_params,
                                  long& small_idx) {

            using D = std::decay_t<PJ>;
            if constexpr (is_array_of_eigen_vec<D>::value) {
                  if constexpr (std::is_same<typename D::value_type::Scalar, stan::math::var>::value) {
                        const aov_backed_desc& d = pl.descs[j];
                        const int K = d.k_cols;
                        auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
                        //// (cut PB2: a block read whose rows' K entries lie back to back (stride K) makes the sub-block one
                        ////  contiguous span, so it is asked once, before the loop, whether it is first written here, in place
                        ////  of one engine call an element; each (i, c) is written once below, assigned then, else added. Any
                        ////  other layout keeps the call an element)
                        const bool one_span = d.is_nuis && d.stride == static_cast<long>(K) && sub_n > 0 && K > 0;
                        const bool assigned = one_span
                                              && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, &block->gradient[d.base_pos + static_cast<std::size_t>(row_start * d.stride)], sub_n * static_cast<long>(K));
                        for (long i = 0; i < sub_n; i++) {
                              const long row = row_start + i;
                              for (int c = 0; c < K; c++) {
                                    const double g = a * arg[static_cast<std::size_t>(i)].coeff(c).adj();
                                    if (d.is_nuis) {
                                          double& place = block->gradient[d.base_pos + static_cast<std::size_t>(row * d.stride + c)];
                                          if (one_span) {
                                                if (assigned) {
                                                      place = g;
                                                } else {
                                                      place += g;
                                                }
                                          } else {
                                                ::nico::auto_chunking::zero_the_nuisance_gradient_first_written(&place, 1);
                                                place += g;
                                          }
                                    } else {
                                          d.base_ptr[row * d.stride + c].vi_->adj_ += g;
                                    }
                              }
                        }
                  }
            } else {
                  //// (cut AV1 a: a small param's seed-1 adjoint of this sub-step added to its sum; run_chain gives a times
                  ////  the sum once, stock's adj * (P_1 + P_2 + ...), as the closing's form)
                  if constexpr (every_call_is_a_var_matrix<D>::value) {
                        if constexpr (std::is_same<typename D::value_type::Scalar, double>::value) {
                              const long n_rows = static_cast<long>(arg.rows());
                              const long n_cols = static_cast<long>(arg.cols());
                              for (long col = 0; col < n_cols; col++) {
                                    for (long row = 0; row < n_rows; row++) {
                                          sums_of_the_small_params[small_idx++] += arg.coeff(row, col).adj();
                                    }
                              }
                        }
                  } else if constexpr (std::is_same<D, stan::math::var_value<double>>::value) {
                        sums_of_the_small_params[small_idx++] += arg.adj();
                  } else if constexpr (stan::is_eigen<D>::value) {
                        if constexpr (std::is_same<typename D::Scalar, stan::math::var_value<double>>::value) {
                              for (Eigen::Index q = 0; q < arg.size(); q++) {
                                    sums_of_the_small_params[small_idx++] += arg.coeff(q).adj();
                              }
                        }
                  }
            }

      }

      template <std::size_t... J>
      static double eval_value(const aov_backed_payload<F, P...>& pl,
                               const std::index_sequence<J...>&) {

            namespace ac = ::nico::auto_chunking;
            const ac::inside_the_engine guard;
            double total_val = 0.0;
            const long step = pl.sub_step;
            ac::for_each_chunk(pl.N, [&](const long b, const long n) {
                  for (long off = 0; off < n; off += step) {
                        const long sub_n = std::min<long>(step, n - off);
                        const stan::math::nested_rev_autodiff nested;
                        auto arguments = std::make_tuple(
                            make_sub_arg<P>(pl, static_cast<int>(J), b + off, sub_n)...);
                        stan::math::var lp = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                              return ::nico::auto_chunking::nico_apply_unwrapped(pl.f, arguments);
                        });
                        total_val += lp.val();
                  }
            });
            return total_val;

      }

      template <std::size_t... J>
      void run_chain(const double a, const std::index_sequence<J...>&) {

            namespace ac = ::nico::auto_chunking;
            const ac::inside_the_engine guard;
            const auto& pl = *pl_;
            const long step = pl.sub_step;
            //// (cut AV1 a: the small params' seed-1 adjoints summed over every sub-step, then a times each sum once)
            double* const sums_of_the_small_params = ac::numbers_of_the_evaluation(std::max(1, pl.n_small_vars));
            std::fill(sums_of_the_small_params, sums_of_the_small_params + std::max(1, pl.n_small_vars), 0.0);
            ac::for_each_chunk(pl.N, [&](const long b, const long n) {
                  for (long off = 0; off < n; off += step) {
                        const long sub_n = std::min<long>(step, n - off);
                        const stan::math::nested_rev_autodiff nested;
                        auto arguments = std::make_tuple(
                            make_sub_arg<P>(pl, static_cast<int>(J), b + off, sub_n)...);
                        stan::math::var lp = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                              return ::nico::auto_chunking::nico_apply_unwrapped(pl.f, arguments);
                        });
                        lp.grad();
                        long small_idx = 0;
                        (scatter_sub_adj<P>(pl, static_cast<int>(J), std::get<J>(arguments),
                                            b + off, sub_n, a, sums_of_the_small_params, small_idx), ...);
                  }
            });
            for (int s = 0; s < pl.n_small_vars; s++) {
                  *(pl.small_adj_dsts[s]) += a * sums_of_the_small_params[s];
            }
            for (int m = 0; m < pl.n_close; m++) {
                  pl.close_varis[m]->adj_ = 1.0;
            }

      }

      void chain() final {
            const double a = adj_;
            //// (cut ZS4: an adjoint of 0 runs the nested reverse at 0, as stock's tape adds 0 x p; only the probe and the
            ////  seeded pass, whose mark and stop below are for a non-zero adjoint, still return at 0)
            if (a == 0.0
                && (::nico::auto_chunking::off_tls_aux().c09_probe_pass_of_the_evaluation
                        == ::nico::auto_chunking::state_of_this_thread().evaluations
                    || ::nico::auto_chunking::off_tls_aux().c09_seeded_pass_of_the_evaluation
                           == ::nico::auto_chunking::state_of_this_thread().evaluations)) {
                  return;
            }
            //// (cut PR1: in a loop chunk's probe pass it sets closing adjoints to 1 and runs a nested reverse, which the
            ////  undo cannot mirror)
            if (__builtin_expect(::nico::auto_chunking::off_tls_aux().c09_probe_pass_of_the_evaluation
                                     == ::nico::auto_chunking::state_of_this_thread().evaluations, 0)) {
                  ::nico::auto_chunking::off_tls_aux().c09_probe_reached_an_unmirrored_site = true;
            }
            //// (cut SA1: in a loop chunk's seeded pass its nested reverse would add outside the nodes the pass sets back,
            ////  and the closings it sets to 1 would run on the pass)
            if (__builtin_expect(::nico::auto_chunking::off_tls_aux().c09_seeded_pass_of_the_evaluation
                                     == ::nico::auto_chunking::state_of_this_thread().evaluations, 0)) {
                  ::nico::auto_chunking::never_run_unchunked("a loop chunk's seeded pass runs aov_backed_var_vari", 0);
            }
            run_chain(a, std::index_sequence_for<P...>{});
      }

};

template <typename P>
inline void aov_fill_backed_desc(const P& p, aov_backed_desc& desc) {

      namespace ac = ::nico::auto_chunking;
      using D = std::decay_t<P>;
      if constexpr (is_array_of_eigen_vec<D>::value) {
            if constexpr (std::is_same<typename D::value_type::Scalar, stan::math::var>::value) {
                  const stan::math::var* base_ptr = nullptr;
                  Eigen::Index pcols = 0;
                  Eigen::Index pstride = 0;
                  if (ac::match_parameter_array_layout(p, base_ptr, pcols, pstride)
                      || aov_match_col_hint_flat_param(p, base_ptr, pcols, pstride)) {
                        desc.active = true;
                        desc.is_nuis = false;
                        desc.base_ptr = base_ptr;
                        desc.stride = static_cast<long>(pstride);
                        desc.k_cols = static_cast<int>(pcols);
                        return;
                  }
                  std::size_t npos = 0;
                  Eigen::Index ncols = 0;
                  std::size_t nstride = 0;
                  if (ac::match_nuisance_array_layout(p, npos, ncols, nstride)
                      || aov_match_col_hint_flat_nuis(p, npos, ncols, nstride)) {
                        desc.active = true;
                        desc.is_nuis = true;
                        //// (cut BC1: the closings of this descriptor write the block's gradient straight in their reverse
                        ////  (:959-966, :2708-2715); marked inside an open loop chunk, piece_07 stops before a reverse
                        ////  seeded at a slot)
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              ::nico::auto_chunking::off_tls_aux().c09_block_column_in_the_open_chunk = true;
                        }
                        desc.base_pos = npos;
                        desc.stride = static_cast<long>(nstride);
                        desc.k_cols = static_cast<int>(ncols);
                        return;
                  }
            }
      }

}

template <typename P>
inline void aov_copy_small_param_for_arena(const P& p,
                                           const aov_held_param_bridge& br,
                                           const void*& out_ptr) {

      namespace ac = ::nico::auto_chunking;
      using D = std::decay_t<P>;
      if constexpr (is_array_of_eigen_vec<D>::value) {
            out_ptr = static_cast<const void*>(p.data());
      } else if constexpr (stan::is_stan_scalar<D>::value || every_call_is_a_var_matrix<D>::value) {
            void* mem = ac::bytes_on_the_arena(sizeof(D));
            out_ptr = new (mem) D(p);
      } else if constexpr (stan::is_eigen<D>::value) {
            if (br.active) {
                  out_ptr = nullptr;
                  return;
            }
            using S = typename D::Scalar;
            constexpr int R_ct = D::RowsAtCompileTime;
            constexpr int C_ct = D::ColsAtCompileTime;
            using ArenaM = stan::math::arena_matrix<Eigen::Matrix<S, R_ct, C_ct>>;
            void* mem = ac::bytes_on_the_arena(sizeof(ArenaM));
            out_ptr = new (mem) ArenaM(p);
      }

}

template <typename P>
inline void aov_bind_var_columns_multi(const P& p,
                                       const int arg_idx,
                                       ::nico::auto_chunking::operation& op,
                                       int& total_cols,
                                       int* arg_col_off,
                                       int* arg_k) {

      namespace ac = ::nico::auto_chunking;
      using D = std::decay_t<P>;
      if constexpr (is_array_of_eigen_vec<D>::value) {
            if constexpr (std::is_same<typename D::value_type::Scalar, stan::math::var>::value) {
            const Eigen::Index m = static_cast<Eigen::Index>(p.size());
            const int base_c = total_cols;
            if (const auto* ch = ac::find_column_array_hint(p)) {
                  const int kc = static_cast<int>(ch->cols);
                  arg_col_off[arg_idx] = base_c;
                  arg_k[arg_idx] = kc;
                  for (int c = 0; c < kc; c++) {
                        op.operands[base_c + c] = ac::operand();
                        op.operands[base_c + c].kind = ac::held_operation;
                        op.operands[base_c + c].operation = static_cast<long>(ch->col_ops[c]) - 1;
                        op.operands[base_c + c].rows = m;
                        op.operands[base_c + c].cols = 1;
                        op.operands[base_c + c].leading = m;
                        ac::operation_is_shared(ch->col_ops[c]);
                        ac::bind_a_read_of_the_nuisance_block(op.operands[base_c + c]);
                  }
                  total_cols += kc;
                  op.n_operands = total_cols;
                  return;
            }
            const stan::math::var* base_ptr = nullptr;
            Eigen::Index pcols = 0;
            Eigen::Index pstride = 0;
            if (ac::match_parameter_array_layout(p, base_ptr, pcols, pstride)) {
                  const int kc = static_cast<int>(pcols);
                  arg_col_off[arg_idx] = base_c;
                  arg_k[arg_idx] = kc;
                  for (int c = 0; c < kc; c++) {
                        const auto op_num = ac::hold_a_read_of_the_parameters(base_ptr + c, m, pstride);
                        op.operands[base_c + c] = ac::operand();
                        op.operands[base_c + c].kind = ac::held_operation;
                        op.operands[base_c + c].operation = static_cast<long>(op_num) - 1;
                        op.operands[base_c + c].rows = m;
                        op.operands[base_c + c].cols = 1;
                        op.operands[base_c + c].leading = m;
                  }
                  total_cols += kc;
                  op.n_operands = total_cols;
                  return;
            }
            std::size_t npos = 0;
            Eigen::Index ncols = 0;
            std::size_t nstride = 0;
            if (ac::match_nuisance_array_layout(p, npos, ncols, nstride)) {
                  const int kc = static_cast<int>(ncols);
                  arg_col_off[arg_idx] = base_c;
                  arg_k[arg_idx] = kc;
                  for (int c = 0; c < kc; c++) {
                        const auto op_num = ac::hold_a_strided_nuisance_column(
                            npos + static_cast<std::size_t>(c), m, static_cast<Eigen::Index>(nstride));
                        op.operands[base_c + c] = ac::operand();
                        op.operands[base_c + c].kind = ac::held_operation;
                        op.operands[base_c + c].operation = static_cast<long>(op_num) - 1;
                        op.operands[base_c + c].rows = m;
                        op.operands[base_c + c].cols = 1;
                        op.operands[base_c + c].leading = m;
                        ac::bind_a_read_of_the_nuisance_block(op.operands[base_c + c]);
                  }
                  total_cols += kc;
                  op.n_operands = total_cols;
                  return;
            }
            }
      }

}

inline int aov_collect_bridge_close_varis(const aov_held_param_bridge* bridges,
                                          const int count,
                                          stan::math::vari**& out_varis) {
      namespace ac = ::nico::auto_chunking;
      int total = 0;
      for (int i = 0; i < count; i++) {
            if (bridges[i].active) total += bridges[i].n_batches;
      }
      if (total == 0) {
            out_varis = nullptr;
            return 0;
      }
      out_varis = static_cast<stan::math::vari**>(
          ac::bytes_on_the_arena(static_cast<std::size_t>(total) * sizeof(stan::math::vari*)));
      int k = 0;
      for (int i = 0; i < count; i++) {
            if (bridges[i].active) {
                  for (int b = 0; b < bridges[i].n_batches; b++) {
                        out_varis[k++] = bridges[i].close_varis[b];
                  }
            }
      }
      return total;
}

template <typename F, typename... P, typename Tuple, std::size_t... J>
inline double aov_eval_data_chunk_impl(const F& f,
                                       ::nico::auto_chunking::operation& op,
                                       const long b,
                                       const long n,
                                       const aov_held_param_bridge* bridges,
                                       const Tuple& p_refs,
                                       const std::index_sequence<J...>&) {
      namespace ac = ::nico::auto_chunking;
      const stan::math::nested_rev_autodiff nested;
      auto make_data_arg = [&](const auto& arg, const std::size_t idx) {
            using D = std::decay_t<decltype(arg)>;
            if constexpr (is_array_of_eigen_vec<D>::value) {
                  using Vec = typename D::value_type;
                  void* mem = stan::math::ChainableStack::instance_->memalloc_.alloc(
                      sizeof(ac::range_of_an_array<Vec>));
                  const std::vector<Vec>& view
                      = *new (mem) ac::range_of_an_array<Vec>(
                          arg.data() + b, static_cast<std::size_t>(n));
                  return std::cref(view);
            } else {
                  return aov_small_param_collector::make_nested_param(arg, bridges[idx]);
            }
      };
      auto arguments = std::make_tuple(make_data_arg(std::get<J>(p_refs), J)...);
      stan::math::var lp = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
            return ::nico::auto_chunking::nico_apply_unwrapped(f, arguments);
      });
      lp.grad();
      aov_small_param_collector::add_tuple_adjs<P...>(
          arguments, op.small_adjoints.data(), std::index_sequence_for<P...>{});
      return lp.val();
}

template <typename P>
inline long held_aov_elem_bridge_slots(const P& p) {
      using D = std::decay_t<P>;
      if constexpr (is_array_of_eigen_vec<D>::value) {
            if constexpr (std::is_same<typename D::value_type::Scalar, stan::math::var>::value) {
                  return static_cast<long>(p.size());
            }
            return 0L;
      } else {
            return 1L;
      }
}

template <typename P>
inline long held_aov_elem_var_slots(const P& p) {
      using D = std::decay_t<P>;
      if constexpr (is_array_of_eigen_vec<D>::value) {
            if constexpr (std::is_same<typename D::value_type::Scalar, stan::math::var>::value) {
                  return static_cast<long>(p.size()) * static_cast<long>(p[0].size());
            }
            return 0L;
      } else if constexpr (std::is_same<D, stan::math::var_value<double>>::value) {
            return 1L;
      } else if constexpr (every_call_is_a_var_matrix<D>::value) {
            if constexpr (std::is_same<typename D::value_type::Scalar, double>::value) {
                  return static_cast<long>(p.size());
            }
            return 0L;
      } else if constexpr (stan::is_eigen<D>::value) {
            if constexpr (std::is_same<typename D::Scalar, stan::math::var>::value) {
                  return static_cast<long>(p.size());
            }
            return 0L;
      } else {
            return 0L;
      }
}

template <typename P>
inline void held_aov_elem_build_bridges(const P& p,
                                          aov_held_param_bridge* bridges,
                                          const long br_off) {
      using D = std::decay_t<P>;
      if constexpr (is_array_of_eigen_vec<D>::value) {
            if constexpr (std::is_same<typename D::value_type::Scalar, stan::math::var>::value) {
                  const long N_arg = static_cast<long>(p.size());
                  for (long i = 0; i < N_arg; i++) {
                        new (&bridges[br_off + i]) aov_held_param_bridge{};
                        aov_build_held_bridge(p[static_cast<std::size_t>(i)], bridges[br_off + i]);
                  }
            }
      } else {
            new (&bridges[br_off]) aov_held_param_bridge{};
            aov_build_held_bridge(p, bridges[br_off]);
      }
}

template <typename P>
inline void held_aov_elem_collect_adjs(const P& p,
                                         const aov_held_param_bridge* bridges,
                                         const long br_off,
                                         double** adj_dsts,
                                         long& vidx) {
      using D = std::decay_t<P>;
      if constexpr (is_array_of_eigen_vec<D>::value) {
            if constexpr (std::is_same<typename D::value_type::Scalar, stan::math::var>::value) {
                  const long N_arg = static_cast<long>(p.size());
                  for (long i = 0; i < N_arg; i++) {
                        aov_small_param_collector::collect_adj_dsts(
                            p[static_cast<std::size_t>(i)], bridges[br_off + i], adj_dsts, vidx);
                  }
            }
      } else {
            aov_small_param_collector::collect_adj_dsts(p, bridges[br_off], adj_dsts, vidx);
      }
}

template <typename P>
inline auto held_aov_elem_make_arg(const P& p,
                                     const aov_held_param_bridge* bridges,
                                     const long br_off,
                                     const long i) {
      using D = std::decay_t<P>;
      if constexpr (is_array_of_eigen_vec<D>::value) {
            const long ei = (p.size() == 1) ? 0L : i;
            const auto& elem = p[static_cast<std::size_t>(ei)];
            if constexpr (std::is_same<typename D::value_type::Scalar, stan::math::var>::value) {
                  return aov_small_param_collector::make_nested_param(elem, bridges[br_off + ei]);
            } else {
                  using Vec = typename D::value_type;
                  return Eigen::Map<const Vec>(elem.data(), elem.rows(), elem.cols());
            }
      } else {
            return aov_small_param_collector::make_nested_param(p, bridges[br_off]);
      }
}

template <typename P, typename Arg>
inline void held_aov_elem_add_adj(const P& p,
                                    const Arg& arg,
                                    const long var_off,
                                    const long K_raw,
                                    const long i,
                                    double* grads) {
      using D = std::decay_t<P>;
      if constexpr (is_array_of_eigen_vec<D>::value) {
            if constexpr (std::is_same<typename D::value_type::Scalar, stan::math::var>::value) {
                  const long ei = (p.size() == 1) ? 0L : i;
                  double* dst = grads + var_off + ei * K_raw;
                  for (long q = 0; q < K_raw; q++) {
                        dst[q] += arg.coeff(q).adj();
                  }
            }
      } else {
            long local_idx = var_off;
            aov_small_param_collector::add_param_adj<P>(arg, grads, local_idx);
      }
}

template <typename F, typename... P, std::size_t... J>
inline stan::math::var held_aov_elem_taken_impl(const F& f,
                                                  const long N_raw,
                                                  const long K_raw,
                                                  const long total_vars,
                                                  const std::index_sequence<J...>&,
                                                  const P&... p) {
      namespace ac = ::nico::auto_chunking;
      long arg_bridge_off[sizeof...(P)]{};
      long arg_var_off[sizeof...(P)]{};
      long n_bridges = 0;
      long var_cursor = 0;
      {
            int idx = 0;
            ((arg_bridge_off[idx] = n_bridges,
              n_bridges += held_aov_elem_bridge_slots(p),
              arg_var_off[idx] = var_cursor,
              var_cursor += held_aov_elem_var_slots(p),
              ++idx), ...);
      }
      aov_held_param_bridge* bridges = static_cast<aov_held_param_bridge*>(
          ac::bytes_on_the_arena(static_cast<std::size_t>(std::max<long>(1L, n_bridges))
                                 * sizeof(aov_held_param_bridge)));
      ((held_aov_elem_build_bridges(p, bridges, arg_bridge_off[J])), ...);
      stan::math::vari** all_close_varis = nullptr;
      const int n_all_close = aov_collect_bridge_close_varis(
          bridges, static_cast<int>(n_bridges), all_close_varis);
      double** adj_dsts = ac::pointers_kept_for_a_read<double*>(total_vars);
      double* grads = ac::numbers_kept_for_a_read(total_vars);
      std::memset(grads, 0, static_cast<std::size_t>(total_vars) * sizeof(double));
      {
            long vidx = 0;
            ((held_aov_elem_collect_adjs(p, bridges, arg_bridge_off[J], adj_dsts, vidx)), ...);
      }
      double total_val = 0.0;
      for (long i = 0; i < N_raw; i++) {
            const stan::math::nested_rev_autodiff nested;
            auto args_i = std::make_tuple(
                held_aov_elem_make_arg(p, bridges, arg_bridge_off[J], i)...);
            stan::math::var term = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                  return ::nico::auto_chunking::nico_apply_unwrapped(f, args_i);
            });
            total_val += term.val();
            term.grad();
            ((held_aov_elem_add_adj<P>(p, std::get<J>(args_i), arg_var_off[J], K_raw, i, grads)), ...);
      }
      return stan::math::var(
          new aov_small_vars_vari(total_val, adj_dsts, grads, total_vars, all_close_varis, n_all_close));
}

template <typename Plain, ::nico::chunked_var::call name, bool propto, typename F, typename... P>
inline stan::math::var array_of_vectors_density_taken(const F& f,
                                                      const P&... p) {

      namespace ac = ::nico::auto_chunking;
      long N = 0;
      long K = 0;
      bool any_var_aov = false;
      int var_aov_count = 0;
      int total_var_cols = 0;
      bool all_var_aov_backed = true;
      bool all_var_aov_flat_backed = true;
      const bool ok = (aov_check_vec_arg(p, N, K, any_var_aov, var_aov_count, total_var_cols,
                                         all_var_aov_backed, all_var_aov_flat_backed) && ...);
      long small_var_count = 0;
      const bool small_ok = (aov_small_param_collector::param_ok(p, small_var_count) && ...);
      const bool use_fast_cut_n = ok && N > 0 && K > 0 && small_ok
          && (!any_var_aov
                  ? (small_var_count > 0)
                  : (all_var_aov_backed && (total_var_cols <= ac::max_operands || all_var_aov_flat_backed)));
      if (!use_fast_cut_n) {
            long N_raw = 0;
            long K_raw = 0;
            bool any_held = false;
            long total_vars = 0;
            (void)(held_aov_elem_arg_ok(p, N_raw, K_raw, any_held, total_vars) && ...);
            return held_aov_elem_taken_impl<F, P...>(
                f, N_raw, K_raw, total_vars, std::index_sequence_for<P...>{}, p...);
      }

      //// Build held-param bridges FIRST so their closing_nodes sit on the tape BEFORE the outer density node
      aov_held_param_bridge bridges[sizeof...(P)]{};
      {
            int bi = 0;
            ((aov_build_held_bridge(p, bridges[bi]), ++bi), ...);
      }
      stan::math::vari** all_close_varis = nullptr;
      const int n_all_close = aov_collect_bridge_close_varis(bridges, static_cast<int>(sizeof...(P)), all_close_varis);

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
      op.R = N;
      op.one_piece = false;
      op.whole = nullptr;
      op.part = nullptr;

      if (!any_var_aov) {
            op.n_operands = 0;
            op.scratch_columns = 3;
            ac::size_the_workspace(op, small_var_count, 0);
            op.small_adjoints.head(small_var_count).setZero();
            double total_val = 0.0;
            auto p_refs = std::forward_as_tuple(p...);
            ac::for_each_chunk(N, [&](const long b, const long n) {
                  total_val += aov_eval_data_chunk_impl<F, P...>(
                      f, op, b, n, bridges, p_refs, std::index_sequence_for<P...>{});
            });
            double** adj_dsts = static_cast<double**>(
                ac::bytes_on_the_arena(static_cast<std::size_t>(small_var_count) * sizeof(double*)));
            double* grads = static_cast<double*>(
                ac::bytes_on_the_arena(static_cast<std::size_t>(small_var_count) * sizeof(double)));
            long vidx = 0;
            int ci = 0;
            ((aov_small_param_collector::collect_adj_dsts(p, bridges[ci], adj_dsts, vidx), ++ci), ...);
            std::memcpy(grads, op.small_adjoints.data(),
                        static_cast<std::size_t>(small_var_count) * sizeof(double));
            return stan::math::var(
                new aov_small_vars_vari(total_val, adj_dsts, grads, small_var_count, all_close_varis, n_all_close));
      }

      if (total_var_cols > ac::max_operands) {
            op.n_operands = 0;
            op.scratch_columns = 3;
            ac::size_the_workspace(op, std::max<long>(small_var_count, 1L), 0);
            using BackedPayload = aov_backed_payload<F, std::decay_t<P>...>;
            using BackedVari = aov_backed_var_vari<F, std::decay_t<P>...>;
            void* bmem = ac::bytes_on_the_arena(sizeof(BackedPayload));
            BackedPayload* bpl = new (bmem) BackedPayload{f};
            bpl->N = N;
            //// (cut SS1: the rows of each run of Stan's own body, from the calculator's bytes over a row's K values and
            ////  its two scalars, 16 bytes a value and its adjoint; the old 32 and 512 were a number of our own)
            bpl->sub_step = ::nico::chunked_functions::rows_of_a_chunk_by_the_calculator(N, 16L * (K + 2L));
            bpl->n_small_vars = static_cast<int>(small_var_count);
            bpl->n_close = n_all_close;
            bpl->close_varis = all_close_varis;
            for (std::size_t bi = 0; bi < sizeof...(P); bi++) bpl->bridges[bi] = bridges[bi];
            if (small_var_count > 0) {
                  bpl->small_adj_dsts = static_cast<double**>(
                      ac::bytes_on_the_arena(static_cast<std::size_t>(small_var_count) * sizeof(double*)));
                  long vidx = 0;
                  int ci = 0;
                  ((aov_small_param_collector::collect_adj_dsts(p, bpl->bridges[ci], bpl->small_adj_dsts, vidx), ++ci), ...);
            }
            int di = 0;
            ((aov_fill_backed_desc(p, bpl->descs[di]),
              aov_copy_small_param_for_arena(p, bpl->bridges[di], bpl->arg_ptrs[di]), ++di), ...);
            const double val = BackedVari::eval_value(*bpl, std::index_sequence_for<P...>{});
            return stan::math::var(new BackedVari(val, bpl));
      }

      using Closing = closing_aov_by_stans_own_body<F, std::decay_t<P>...>;
      using Payload = typename Closing::payload;
      void* pl_mem = ac::bytes_on_the_arena(sizeof(Payload));
      Payload* pl = new (pl_mem) Payload{f};
      int total_c = 0;
      op.n_operands = 0;
      int bind_i = 0;
      ((aov_bind_var_columns_multi(p, bind_i, op, total_c, pl->var_arg_col_off, pl->var_arg_k),
        ++bind_i), ...);
      pl->total_cols = total_c;
      pl->n_small_vars = static_cast<int>(small_var_count);
      pl->n_close = n_all_close;
      pl->close_varis = all_close_varis;
      for (std::size_t bi = 0; bi < sizeof...(P); bi++) pl->bridges[bi] = bridges[bi];
      if (small_var_count > 0) {
            pl->small_adj_dsts = static_cast<double**>(
                ac::bytes_on_the_arena(static_cast<std::size_t>(small_var_count) * sizeof(double*)));
            long vidx = 0;
            int ci = 0;
            ((aov_small_param_collector::collect_adj_dsts(p, pl->bridges[ci], pl->small_adj_dsts, vidx), ++ci), ...);
      }
      int arg_i = 0;
      ((aov_copy_small_param_for_arena(p, pl->bridges[arg_i], pl->arg_ptrs[arg_i]), ++arg_i), ...);
      std::memcpy(op.call_object, &pl, sizeof(pl));
      op.scratch_columns = 3 + total_c;
      op.forward_of_the_closing = &Closing::forward;
      op.reverse_of_the_closing = &Closing::reverse;
      //// (cut AOV2: the small parameters' sums given their seed once after the last chunk)
      op.finish_of_the_one_numbers = &Closing::finish_of_the_one_numbers;
      ac::size_the_workspace(op, small_var_count, 0);
      const double seed = ac::seed_of_the_last_gradient(op);
      return ac::value_of_a_closing(k, seed);

}

//// ---- Chunked categorical_logit_glm_lpmf(y, x, alpha, beta) ----
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_categorical_logit_glm : std::false_type {};
template <typename Ty, typename Tx, typename Ta, typename Tb>
struct call_is_categorical_logit_glm<stan::math::var, ::nico::chunked_var::call::of_categorical_logit_glm_lpmf, Ty, Tx, Ta, Tb>
    : std::integral_constant<bool,
          (std::is_same<std::decay_t<Ty>, int>::value || std::is_same<std::decay_t<Ty>, std::vector<int>>::value)
          && stan::is_eigen<std::decay_t<Tx>>::value
          && std::is_same<typename std::decay_t<Tx>::Scalar, double>::value
          && stan::is_eigen<std::decay_t<Ta>>::value
          && stan::is_eigen<std::decay_t<Tb>>::value> {};

template <typename Ty, typename Tx, typename Ta, typename Tb>
inline bool categorical_logit_glm_is_taken(const Ty& y,
                                           const Tx& x,
                                           const Ta& alpha,
                                           const Tb& beta) {

      namespace ac = ::nico::auto_chunking;
      if (!ac::chunking_is_on() || ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) {
            return false;
      }
      using Dx = std::decay_t<Tx>;
      if constexpr (!ac::has_direct_access<Dx>::value
                    || (Dx::IsRowMajor && !ac::nico_is_eigen_row<Dx>::value)) {
            return false;
      } else {
            const long N = (Dx::RowsAtCompileTime == 1)
                ? static_cast<long>(stan::math::size(y))
                : static_cast<long>(x.rows());
            const long M = static_cast<long>(x.cols());
            const long K = static_cast<long>(beta.cols());
            if (!ac::rows_are_cut(N) || M <= 0 || K <= 1) return false;
            if (static_cast<long>(beta.rows()) != M) return false;
            if (static_cast<long>(alpha.size()) != K && static_cast<long>(alpha.size()) != 1) return false;
            if constexpr (std::is_same<std::decay_t<Ty>, std::vector<int>>::value) {
                  if (static_cast<long>(y.size()) != N) return false;
            }
            return (K + M * K) <= aov_small_param_collector::max_small_vars;
      }

}

template <typename Plain, ::nico::chunked_var::call name, bool propto, typename F, typename Ty, typename Tx, typename Ta, typename Tb>
inline stan::math::var categorical_logit_glm_taken(const F& f,
                                                   const Ty& y,
                                                   const Tx& x,
                                                   const Ta& alpha,
                                                   const Tb& beta) {

      namespace ac = ::nico::auto_chunking;
      using Dx = std::decay_t<Tx>;
      using Da = std::decay_t<Ta>;
      using Db = std::decay_t<Tb>;
      const long N = (Dx::RowsAtCompileTime == 1)
          ? static_cast<long>(stan::math::size(y))
          : static_cast<long>(x.rows());
      const long M = static_cast<long>(x.cols());
      const long K = static_cast<long>(beta.cols());
      const long n_alpha = static_cast<long>(alpha.size());
      const long n_beta = M * K;
      constexpr bool alpha_is_var = stan::is_var<stan::scalar_type_t<Da>>::value;
      constexpr bool beta_is_var = stan::is_var<stan::scalar_type_t<Db>>::value;
      const long total_small_vars = (alpha_is_var ? n_alpha : 0L) + (beta_is_var ? n_beta : 0L);

      //// (stays: one bridge for each of the call's two parameters, alpha and beta; never data of the model)
      aov_held_param_bridge bridges[2]{};
      aov_build_held_bridge(alpha, bridges[0]);
      aov_build_held_bridge(beta, bridges[1]);
      stan::math::vari** all_close_varis = nullptr;
      const int n_all_close = aov_collect_bridge_close_varis(bridges, 2, all_close_varis);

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
      op.multiplies_chunks = false;
      op.rows = nullptr;
      op.n_operands = 0;
      op.R = N;
      op.one_piece = false;
      op.whole = nullptr;
      op.part = nullptr;
      op.scratch_columns = 3;
      ac::size_the_workspace(op, std::max<long>(total_small_vars, 1L), 0);
      if (total_small_vars > 0) op.small_adjoints.head(total_small_vars).setZero();

      const auto& alpha_ref = alpha;
      const auto& beta_ref = beta;
      const long x_ld = (Dx::RowsAtCompileTime == 1) ? 1L : static_cast<long>(x.outerStride());
      const double* const x_ptr = x.data();
      double total_val = 0.0;

      ac::for_each_chunk(N, [&](const long b, const long n) {
            const stan::math::nested_rev_autodiff nested;
            const long x_rows = (Dx::RowsAtCompileTime == 1) ? 1L : n;
            using x_map_t = Eigen::Map<const Eigen::Matrix<double, Dx::RowsAtCompileTime, -1>, 0,
                                       Eigen::OuterStride<>>;
            const x_map_t X_slice(x_ptr + (Dx::RowsAtCompileTime == 1 ? 0L : b), x_rows, M,
                                  Eigen::OuterStride<>(x_ld));
            auto a_arg = aov_small_param_collector::make_nested_param(alpha_ref, bridges[0]);
            auto b_arg = aov_small_param_collector::make_nested_param(beta_ref, bridges[1]);
            stan::math::var lp = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                  if constexpr (std::is_same<std::decay_t<Ty>, int>::value) {
                        return f(y, X_slice, a_arg, b_arg);
                  } else {
                        void* mem = stan::math::ChainableStack::instance_->memalloc_.alloc(
                            sizeof(ac::range_of_an_array<int>));
                        const std::vector<int>& y_slice
                            = *new (mem) ac::range_of_an_array<int>(y.data() + b, static_cast<std::size_t>(n));
                        return f(y_slice, X_slice, a_arg, b_arg);
                  }
            });
            lp.grad();
            total_val += lp.val();
            long sidx = 0;
            if constexpr (alpha_is_var) {
                  for (long i = 0; i < n_alpha; i++) op.small_adjoints.coeffRef(sidx++) += a_arg.coeff(i).adj();
            }
            if constexpr (beta_is_var) {
                  for (long i = 0; i < n_beta; i++) op.small_adjoints.coeffRef(sidx++) += b_arg.coeff(i).adj();
            }
      });

      if (total_small_vars == 0) {
            return stan::math::var(total_val);
      }
      double** adj_dsts = static_cast<double**>(
          ac::bytes_on_the_arena(static_cast<std::size_t>(total_small_vars) * sizeof(double*)));
      double* grads = static_cast<double*>(
          ac::bytes_on_the_arena(static_cast<std::size_t>(total_small_vars) * sizeof(double)));
      long vidx = 0;
      if constexpr (alpha_is_var) {
            aov_small_param_collector::collect_adj_dsts(alpha_ref, bridges[0], adj_dsts, vidx);
      }
      if constexpr (beta_is_var) {
            aov_small_param_collector::collect_adj_dsts(beta_ref, bridges[1], adj_dsts, vidx);
      }
      std::memcpy(grads, op.small_adjoints.data(),
                  static_cast<std::size_t>(total_small_vars) * sizeof(double));
      return stan::math::var(
          new aov_small_vars_vari(total_val, adj_dsts, grads, total_small_vars, all_close_varis, n_all_close));

}

//// Chunked single-vector cut-K multinomial and dirichlet densities
template <typename T>
struct is_single_col_vec_var_or_dbl : std::false_type {};
template <typename S>
struct is_single_col_vec_var_or_dbl<Eigen::Matrix<S, -1, 1>>
    : std::integral_constant<bool, std::is_same<S, double>::value || std::is_same<S, stan::math::var>::value> {};

template <typename T>
struct is_single_col_vec_var : std::false_type {};
template <>
struct is_single_col_vec_var<Eigen::Matrix<stan::math::var, -1, 1>> : std::true_type {};

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_cut_multinomial_family : std::false_type {};
template <typename Tv>
struct call_is_cut_multinomial_family<stan::math::var, ::nico::chunked_var::call::of_multinomial_lpmf, std::vector<int>, Tv>
    : is_single_col_vec_var<std::decay_t<Tv>> {};
template <typename Tv>
struct call_is_cut_multinomial_family<stan::math::var, ::nico::chunked_var::call::of_multinomial_logit_lpmf, std::vector<int>, Tv>
    : is_single_col_vec_var<std::decay_t<Tv>> {};
template <typename Tv>
struct call_is_cut_multinomial_family<stan::math::var, ::nico::chunked_var::call::of_dirichlet_multinomial_lpmf, std::vector<int>, Tv>
    : is_single_col_vec_var<std::decay_t<Tv>> {};
template <typename T1, typename T2>
struct call_is_cut_multinomial_family<stan::math::var, ::nico::chunked_var::call::of_dirichlet_lpdf, T1, T2>
    : std::integral_constant<bool, is_single_col_vec_var_or_dbl<std::decay_t<T1>>::value
                                       && is_single_col_vec_var_or_dbl<std::decay_t<T2>>::value
                                       && (is_single_col_vec_var<std::decay_t<T1>>::value
                                           || is_single_col_vec_var<std::decay_t<T2>>::value)> {};

struct held_multivar_payload {
      const int* ns = nullptr;
      long n_sum = 0;
      double const_term = 0.0;
      double max_v = -std::numeric_limits<double>::infinity();
      double sum_exp = 0.0;
      double lse = 0.0;
      double sum_theta = 0.0;
      bool inc_alpha = false;
      bool inc_both = false;
      bool check_pos_finite = false;
};

struct held_cut_closings {
      static void init_op(::nico::auto_chunking::operation& op,
                          const int call_id,
                          const bool propto,
                          const long K,
                          const int n_ops,
                          const int scratch_cols,
                          held_multivar_payload* pl) {
            op.name = call_id;
            op.propto = propto;
            op.reads_the_nuisance_block = false;
            op.gathers = false;
            op.source = 0;
            op.source_rows_of = nullptr;
            op.folds = false;
            op.selects_one_row = false;
            op.scans = false;
            op.multiplies_chunks = false;
            op.rows = nullptr;
            op.n_operands = n_ops;
            op.R = K;
            op.one_piece = false;
            op.whole = nullptr;
            op.part = nullptr;
            op.connected_closing = nullptr;
            op.scratch_columns = scratch_cols;
            std::memcpy(op.call_object, &pl, sizeof(pl));
      }

      static held_multivar_payload* get_pl(const ::nico::auto_chunking::operation& op) {
            held_multivar_payload* pl = nullptr;
            std::memcpy(&pl, op.call_object, sizeof(pl));
            return pl;
      }

      static double sum_forward(::nico::auto_chunking::operation& op, const long b, const long n) {
            namespace ac = ::nico::auto_chunking;
            held_multivar_payload* pl = get_pl(op);
            const double* const x = ac::column_of(op, 0, b, n, true);
            double s = 0.0;
            for (long i = 0; i < n; i++) {
                  if (pl->check_pos_finite) {
                        stan::math::check_positive_finite("dirichlet_multinomial_lpmf", "Prior size parameter", x[i]);
                  } else {
                        stan::math::check_positive("dirichlet_lpdf", "prior sample sizes", x[i]);
                  }
                  s += x[i];
            }
            return s;
      }

      static void sum_reverse(::nico::auto_chunking::operation& op, const long b, const long n, const double seed) {
            namespace ac = ::nico::auto_chunking;
            if (ac::has_adjoints(op.operands[0])) {
                  op.scratch.col(0).head(n).setConstant(1.0);
                  ac::give(op, 0, b, n, seed, ac::column_t(op.scratch.col(0).data(), n));
            }
      }

      static double max_forward(::nico::auto_chunking::operation& op, const long b, const long n) {
            namespace ac = ::nico::auto_chunking;
            held_multivar_payload* pl = get_pl(op);
            const double* const x = ac::column_of(op, 0, b, n, true);
            for (long i = 0; i < n; i++) {
                  stan::math::check_finite("multinomial_logit_lpmf", "log-probabilities parameter", x[i]);
                  if (x[i] > pl->max_v) pl->max_v = x[i];
            }
            return 0.0;
      }

      static double se_forward(::nico::auto_chunking::operation& op, const long b, const long n) {
            namespace ac = ::nico::auto_chunking;
            held_multivar_payload* pl = get_pl(op);
            const double* const x = ac::column_of(op, 0, b, n, true);
            double s = 0.0;
            for (long i = 0; i < n; i++) s += std::exp(x[i] - pl->max_v);
            pl->sum_exp += s;
            return 0.0;
      }

      static void noop_reverse(::nico::auto_chunking::operation&, const long, const long, const double) {}

      static double multinomial_forward(::nico::auto_chunking::operation& op, const long b, const long n) {
            namespace ac = ::nico::auto_chunking;
            held_multivar_payload* pl = get_pl(op);
            const double* const th = ac::column_of(op, 0, b, n, true);
            if (b == 0) pl->sum_theta = 0.0;
            double chunk_val = (b == 0) ? pl->const_term : 0.0;
            //// (a tile of at most 48 rows, a multiple of 4 under chunk_size)
            const long width_of_a_tile = std::max(1L, std::min(48L, 4L * ((::nico::auto_chunking::chunk_size_of_the_model() - 1L) / 4L)));
            for (long off = 0; off < n; off += width_of_a_tile) {
                  const long m = std::min<long>(width_of_a_tile, n - off);
                  double acc = 0.0;
                  for (long r = 0; r < m; r++) {
                        const int ni = pl->ns[b + off + r];
                        const double ti = th[off + r];
                        stan::math::check_bounded("multinomial_lpmf", "Probabilities parameter", ti, 0.0, 1.0);
                        pl->sum_theta += ti;
                        //// (stock's multiply_log(n, theta) and its adjoint line, adj * n / theta)
                        acc += stan::math::multiply_log(static_cast<double>(ni), ti);
                        op.scratch.coeffRef(off + r, 3) = 1.0 * static_cast<double>(ni) / ti;
                  }
                  chunk_val += acc;
            }
            if (b + n == op.R) {
                  if (!(std::fabs(pl->sum_theta - 1.0) <= stan::math::CONSTRAINT_TOLERANCE)) {
                        stan::math::throw_domain_error("multinomial_lpmf", "Probabilities parameter",
                                                       pl->sum_theta, "is not a valid simplex. sum(theta) = ", "");
                  }
            }
            return chunk_val;
      }

      static void single_op_reverse(::nico::auto_chunking::operation& op, const long b, const long n, const double seed) {
            namespace ac = ::nico::auto_chunking;
            if (ac::has_adjoints(op.operands[0])) {
                  ac::give(op, 0, b, n, seed, ac::column_t(op.scratch.col(3).data(), n));
            }
      }

      static double multinomial_logit_forward(::nico::auto_chunking::operation& op, const long b, const long n) {
            namespace ac = ::nico::auto_chunking;
            held_multivar_payload* pl = get_pl(op);
            const double* const bp = ac::column_of(op, 0, b, n, true);
            double chunk_val = (b == 0) ? pl->const_term : 0.0;
            if (pl->n_sum == 0) {
                  op.scratch.col(3).head(n).setZero();
                  return chunk_val;
            }
            const double n_sum_d = static_cast<double>(pl->n_sum);
            const double lse = pl->lse;
            //// (a tile of at most 48 rows, a multiple of 4 under chunk_size)
            const long width_of_a_tile = std::max(1L, std::min(48L, 4L * ((::nico::auto_chunking::chunk_size_of_the_model() - 1L) / 4L)));
            for (long off = 0; off < n; off += width_of_a_tile) {
                  const long m = std::min<long>(width_of_a_tile, n - off);
                  for (long r = 0; r < m; r++) {
                        const int ni = pl->ns[b + off + r];
                        const double bi = bp[off + r];
                        if (ni != 0) chunk_val += static_cast<double>(ni) * (bi - lse);
                        //// (the adjoint of n * beta - n_sum * exp(beta - lse): exp's line first, then the product's)
                        double adjoint_of_beta = (-1.0 * n_sum_d) * std::exp(bi - lse);
                        adjoint_of_beta += 1.0 * static_cast<double>(ni);
                        op.scratch.coeffRef(off + r, 3) = adjoint_of_beta;
                  }
            }
            return chunk_val;
      }

      static double dirichlet_multinomial_forward(::nico::auto_chunking::operation& op, const long b, const long n) {
            namespace ac = ::nico::auto_chunking;
            held_multivar_payload* pl = get_pl(op);
            const double* const ap = ac::column_of(op, 0, b, n, true);
            double chunk_val = (b == 0) ? pl->const_term : 0.0;
            //// (a tile of at most 48 rows, a multiple of 4 under chunk_size)
            const long width_of_a_tile = std::max(1L, std::min(48L, 4L * ((::nico::auto_chunking::chunk_size_of_the_model() - 1L) / 4L)));
            for (long off = 0; off < n; off += width_of_a_tile) {
                  const long m = std::min<long>(width_of_a_tile, n - off);
                  double acc = 0.0;
                  for (long r = 0; r < m; r++) {
                        const int ni = pl->ns[b + off + r];
                        const double ai = ap[off + r];
                        double adjoint_of_alpha = 0.0;
                        if (ni > 0) {
                              //// (stock's lbeta(alpha, n) and its adjoint line, adj * (digamma(a) - digamma(a + n)))
                              acc -= stan::math::lbeta(ai, static_cast<double>(ni));
                              adjoint_of_alpha
                                  = -1.0 * (stan::math::digamma(ai) - stan::math::digamma(ai + static_cast<double>(ni)));
                        }
                        op.scratch.coeffRef(off + r, 3) = adjoint_of_alpha;
                  }
                  chunk_val += acc;
            }
            return chunk_val;
      }

      static double dirichlet_forward(::nico::auto_chunking::operation& op, const long b, const long n) {
            namespace ac = ::nico::auto_chunking;
            held_multivar_payload* pl = get_pl(op);
            const double* const tp = ac::column_of(op, 0, b, n, true);
            const double* const ap = ac::column_of(op, 1, b, n, true);
            if (b == 0) pl->sum_theta = 0.0;
            double chunk_val = 0.0;
            //// (a tile of at most 48 rows, a multiple of 4 under chunk_size; its vars are the chain's vectors of these two places, made once and
            ////  the same at every chunk, no array on the stack)
            static_assert(sizeof(stan::math::var) == sizeof(double), "a var fits in one number");
            const long width_of_a_tile = std::max(1L, std::min(48L, 4L * ((::nico::auto_chunking::chunk_size_of_the_model() - 1L) / 4L)));
            stan::math::var* const tv = reinterpret_cast<stan::math::var*>(
                ::nico::made_once_per_chain::vector_of_the_chain<
                    double, std::integral_constant<long, 2611240012L>>(width_of_a_tile).data());
            stan::math::var* const av = reinterpret_cast<stan::math::var*>(
                ::nico::made_once_per_chain::vector_of_the_chain<
                    double, std::integral_constant<long, 2611240013L>>(width_of_a_tile).data());
            //// (every var of both tiles starts as Stan's empty var, a null vari, before any is set)
            std::memset(static_cast<void*>(tv), 0, static_cast<std::size_t>(width_of_a_tile) * sizeof(stan::math::var));
            std::memset(static_cast<void*>(av), 0, static_cast<std::size_t>(width_of_a_tile) * sizeof(stan::math::var));
            for (long off = 0; off < n; off += width_of_a_tile) {
                  const long m = std::min<long>(width_of_a_tile, n - off);
                  const stan::math::nested_rev_autodiff nested;
                  stan::math::var acc(0.0);
                  for (long r = 0; r < m; r++) {
                        const double ti = tp[off + r];
                        const double ai = ap[off + r];
                        stan::math::check_positive("dirichlet_lpdf", "prior sample sizes", ai);
                        stan::math::check_bounded("dirichlet_lpdf", "probabilities", ti, 0.0, 1.0);
                        pl->sum_theta += ti;
                        tv[r] = stan::math::var(ti);
                        av[r] = stan::math::var(ai);
                        if (pl->inc_alpha) acc -= stan::math::lgamma(av[r]);
                        if (pl->inc_both) acc += (av[r] - 1.0) * stan::math::log(tv[r]);
                  }
                  acc.grad();
                  chunk_val += acc.val();
                  for (long r = 0; r < m; r++) {
                        op.scratch.coeffRef(off + r, 3) = tv[r].adj();
                        op.scratch.coeffRef(off + r, 4) = av[r].adj();
                  }
            }
            if (b + n == op.R) {
                  if (!(std::fabs(pl->sum_theta - 1.0) <= stan::math::CONSTRAINT_TOLERANCE)) {
                        stan::math::throw_domain_error("dirichlet_lpdf", "probabilities",
                                                       pl->sum_theta, "is not a valid simplex. sum(theta) = ", "");
                  }
            }
            return chunk_val;
      }

      static void dirichlet_reverse(::nico::auto_chunking::operation& op, const long b, const long n, const double seed) {
            namespace ac = ::nico::auto_chunking;
            if (ac::has_adjoints(op.operands[0])) {
                  ac::give(op, 0, b, n, seed, ac::column_t(op.scratch.col(3).data(), n));
            }
            if (ac::has_adjoints(op.operands[1])) {
                  ac::give(op, 1, b, n, seed, ac::column_t(op.scratch.col(4).data(), n));
            }
      }
};

template <::nico::chunked_var::call name, typename P0, typename P1>
inline bool cut_multinomial_family_is_taken(const P0& p0, const P1& p1) {
      namespace ac = ::nico::auto_chunking;
      if (!ac::chunking_is_on() || ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) {
            return false;
      }
      if constexpr (name == ::nico::chunked_var::call::of_dirichlet_lpdf) {
            const long K = static_cast<long>(p0.rows());
            if (K != static_cast<long>(p1.rows()) || !ac::rows_are_cut(K)) return false;
            ac::operand o0;
            ac::operand o1;
            if (!ac::bind_the_call_operand_with_mode<name>(
                    o0,
                    p0,
                    0,
                    true)
                || !ac::bind_the_call_operand_with_mode<name>(
                    o1,
                    p1,
                    1,
                    true)) {
                  return false;
            }
            return ac::is_cut(o0) && o0.cols == 1 && ac::is_cut(o1) && o1.cols == 1;
      } else {
            const long K = static_cast<long>(p1.rows());
            if (static_cast<long>(p0.size()) != K || !ac::rows_are_cut(K)) return false;
            ac::operand o1;
            if (!ac::bind_the_call_operand_with_mode<name>(
                    o1,
                    p1,
                    1,
                    true)) {
                  return false;
            }
            return ac::is_cut(o1) && o1.cols == 1;
      }
}

template <typename Plain, ::nico::chunked_var::call name, bool propto, typename P0, typename P1>
inline stan::math::var cut_multinomial_family_taken(const P0& p0, const P1& p1) {
      namespace ac = ::nico::auto_chunking;
      auto* const pl = new (ac::bytes_on_the_arena(sizeof(held_multivar_payload))) held_multivar_payload();
      if constexpr (name == ::nico::chunked_var::call::of_multinomial_lpmf) {
            const long K = static_cast<long>(p1.rows());
            stan::math::check_size_match("multinomial_lpmf", "Size of number of trials variable",
                                         p0.size(), "rows of probabilities parameter", K);
            stan::math::check_nonnegative("multinomial_lpmf", "Number of trials variable", p0);
            int* ns_copy = ac::integers_kept_for_a_read(K);
            std::memcpy(ns_copy, p0.data(), static_cast<std::size_t>(K) * sizeof(int));
            pl->ns = ns_copy;
            if constexpr (!propto) {
                  double sum_n = 1.0;
                  double ct = 0.0;
                  for (long i = 0; i < K; i++) {
                        sum_n += ns_copy[i];
                        ct -= stan::math::lgamma(ns_copy[i] + 1.0);
                  }
                  ct += stan::math::lgamma(sum_n);
                  pl->const_term = ct;
            }
            ac::operand o_th;
            (void)ac::bind_the_call_operand<name>(o_th, p1, 1);
            const long k = ac::next_operation();
            ac::operation& op = ac::state_of_this_thread().pool[k];
            held_cut_closings::init_op(op, static_cast<int>(name), propto, K, 1, 4, pl);
            op.operands[0] = o_th;
            op.forward_of_the_closing = &held_cut_closings::multinomial_forward;
            op.reverse_of_the_closing = &held_cut_closings::single_op_reverse;
            ac::size_the_workspace(op, 0, 0);
            return ac::value_of_a_closing(k, 0.0);
      } else if constexpr (name == ::nico::chunked_var::call::of_multinomial_logit_lpmf) {
            const long K = static_cast<long>(p1.rows());
            stan::math::check_size_match("multinomial_logit_lpmf", "Size of number of trials variable",
                                         p0.size(), "rows of log-probabilities parameter", K);
            stan::math::check_nonnegative("multinomial_logit_lpmf", "Number of trials variable", p0);
            int* ns_copy = ac::integers_kept_for_a_read(K);
            std::memcpy(ns_copy, p0.data(), static_cast<std::size_t>(K) * sizeof(int));
            pl->ns = ns_copy;
            long n_sum = 0;
            double ct = 0.0;
            for (long i = 0; i < K; i++) {
                  n_sum += ns_copy[i];
                  if constexpr (!propto) ct -= stan::math::lgamma(1.0 + ns_copy[i]);
            }
            if constexpr (!propto) ct += stan::math::lgamma(1.0 + static_cast<double>(n_sum));
            pl->n_sum = n_sum;
            pl->const_term = ct;
            ac::operand o_b;
            (void)ac::bind_the_call_operand<name>(o_b, p1, 1);
            if (o_b.kind == ac::held_operation) {
                  ac::operation_is_shared(static_cast<std::uintptr_t>(o_b.operation + 1));
            }
            const long k_max = ac::next_operation();
            ac::operation& op_max = ac::state_of_this_thread().pool[k_max];
            held_cut_closings::init_op(op_max, static_cast<int>(name), propto, K, 1, 3, pl);
            op_max.operands[0] = o_b;
            op_max.forward_of_the_closing = &held_cut_closings::max_forward;
            op_max.reverse_of_the_closing = &held_cut_closings::noop_reverse;
            ac::size_the_workspace(op_max, 0, 0);
            (void)ac::run_the_closing(k_max, 0.0, -1);

            const long k_se = ac::next_operation();
            ac::operation& op_se = ac::state_of_this_thread().pool[k_se];
            held_cut_closings::init_op(op_se, static_cast<int>(name), propto, K, 1, 3, pl);
            op_se.operands[0] = o_b;
            op_se.forward_of_the_closing = &held_cut_closings::se_forward;
            op_se.reverse_of_the_closing = &held_cut_closings::noop_reverse;
            ac::size_the_workspace(op_se, 0, 0);
            (void)ac::run_the_closing(k_se, 0.0, -1);
            pl->lse = pl->max_v + std::log(pl->sum_exp);

            const long k_ml = ac::next_operation();
            ac::operation& op_ml = ac::state_of_this_thread().pool[k_ml];
            held_cut_closings::init_op(op_ml, static_cast<int>(name), propto, K, 1, 4, pl);
            op_ml.operands[0] = o_b;
            op_ml.forward_of_the_closing = &held_cut_closings::multinomial_logit_forward;
            op_ml.reverse_of_the_closing = &held_cut_closings::single_op_reverse;
            ac::size_the_workspace(op_ml, 0, 0);
            return ac::value_of_a_closing(k_ml, 0.0);
      } else if constexpr (name == ::nico::chunked_var::call::of_dirichlet_multinomial_lpmf) {
            const long K = static_cast<long>(p1.rows());
            stan::math::check_size_match("dirichlet_multinomial_lpmf", "Size of number of trials variable",
                                         p0.size(), "rows of prior size parameter", K);
            stan::math::check_nonnegative("dirichlet_multinomial_lpmf", "Number of trials variable", p0);
            int* ns_copy = ac::integers_kept_for_a_read(K);
            std::memcpy(ns_copy, p0.data(), static_cast<std::size_t>(K) * sizeof(int));
            pl->ns = ns_copy;
            pl->check_pos_finite = true;
            long n_sum = 0;
            for (long i = 0; i < K; i++) n_sum += ns_copy[i];
            pl->n_sum = n_sum;
            if constexpr (!propto) {
                  if (n_sum > 0) {
                        double ct = std::log(static_cast<double>(n_sum));
                        for (long i = 0; i < K; i++) {
                              if (ns_copy[i] > 0) ct -= std::log(static_cast<double>(ns_copy[i]));
                        }
                        pl->const_term = ct;
                  }
            }
            ac::operand o_a;
            (void)ac::bind_the_call_operand<name>(o_a, p1, 1);
            if (o_a.kind == ac::held_operation) {
                  ac::operation_is_shared(static_cast<std::uintptr_t>(o_a.operation + 1));
            }
            const long k_sum = ac::next_operation();
            ac::operation& op_sum = ac::state_of_this_thread().pool[k_sum];
            held_cut_closings::init_op(op_sum, static_cast<int>(::nico::chunked_var::call::of_sum), false, K, 1, 3, pl);
            op_sum.operands[0] = o_a;
            op_sum.forward_of_the_closing = &held_cut_closings::sum_forward;
            op_sum.reverse_of_the_closing = &held_cut_closings::sum_reverse;
            ac::size_the_workspace(op_sum, 0, 0);
            const stan::math::var a_sum = ac::value_of_a_closing(k_sum, 0.0);
            if (n_sum == 0) return stan::math::var(0.0);

            const long k_dm = ac::next_operation();
            ac::operation& op_dm = ac::state_of_this_thread().pool[k_dm];
            held_cut_closings::init_op(op_dm, static_cast<int>(name), propto, K, 1, 4, pl);
            op_dm.operands[0] = o_a;
            op_dm.forward_of_the_closing = &held_cut_closings::dirichlet_multinomial_forward;
            op_dm.reverse_of_the_closing = &held_cut_closings::single_op_reverse;
            ac::size_the_workspace(op_dm, 0, 0);
            const stan::math::var elem_v = ac::value_of_a_closing(k_dm, 0.0);
            return stan::math::lbeta(a_sum, static_cast<double>(n_sum)) + elem_v;
      } else {
            const long K = static_cast<long>(p0.rows());
            constexpr bool alpha_is_var = std::is_same<typename std::decay_t<P1>::Scalar, stan::math::var>::value;
            constexpr bool inc_alpha = stan::math::include_summand<propto, P1>::value;
            constexpr bool inc_both = stan::math::include_summand<propto, P0, P1>::value;
            pl->inc_alpha = inc_alpha;
            pl->inc_both = inc_both;
            pl->check_pos_finite = false;
            ac::operand o_th;
            ac::operand o_al;
            (void)ac::bind_the_call_operand<name>(o_th, p0, 0);
            (void)ac::bind_the_call_operand<name>(o_al, p1, 1);
            if (o_al.kind == ac::held_operation) {
                  ac::operation_is_shared(static_cast<std::uintptr_t>(o_al.operation + 1));
            }
            stan::math::var lgamma_sum(0.0);
            if constexpr (inc_alpha) {
                  if constexpr (alpha_is_var) {
                        const long k_sum = ac::next_operation();
                        ac::operation& op_sum = ac::state_of_this_thread().pool[k_sum];
                        held_cut_closings::init_op(op_sum, static_cast<int>(::nico::chunked_var::call::of_sum), false, K, 1, 3, pl);
                        op_sum.operands[0] = o_al;
                        op_sum.forward_of_the_closing = &held_cut_closings::sum_forward;
                        op_sum.reverse_of_the_closing = &held_cut_closings::sum_reverse;
                        ac::size_the_workspace(op_sum, 0, 0);
                        const stan::math::var a_sum = ac::value_of_a_closing(k_sum, 0.0);
                        lgamma_sum = stan::math::lgamma(a_sum);
                  } else {
                        double a_sum = 0.0;
                        const double* const ap = p1.data();
                        for (long i = 0; i < K; i++) {
                              stan::math::check_positive("dirichlet_lpdf", "prior sample sizes", ap[i]);
                              a_sum += ap[i];
                        }
                        lgamma_sum = stan::math::var(stan::math::lgamma(a_sum));
                  }
            }
            const long k_dir = ac::next_operation();
            ac::operation& op_dir = ac::state_of_this_thread().pool[k_dir];
            held_cut_closings::init_op(op_dir, static_cast<int>(name), propto, K, 2, 5, pl);
            op_dir.operands[0] = o_th;
            op_dir.operands[1] = o_al;
            op_dir.forward_of_the_closing = &held_cut_closings::dirichlet_forward;
            op_dir.reverse_of_the_closing = &held_cut_closings::dirichlet_reverse;
            ac::size_the_workspace(op_dir, 0, 0);
            const stan::math::var elem_v = ac::value_of_a_closing(k_dir, 0.0);
            return lgamma_sum + elem_v;
      }
}

//// (the column routes' matrix reader, functions/operands_of_a_function_run_by_chunks.hpp, declared here for the
////  lower-triangle check of the lkj route below, cut LK1 (2))
}  // namespace chunked_var
namespace chunked_functions {
struct matrix_operand_run_by_chunks;
template <typename T>
inline matrix_operand_run_by_chunks matrix_operand_of(const T& x);
template <typename T>
inline void fill_the_elements_of(matrix_operand_run_by_chunks& o,
                                 const T& x,
                                 const long s,
                                 const long n);
}  // namespace chunked_functions
namespace chunked_var {
//// Chunked lkj_corr_cholesky_lpdf on held/cut KxK var_matrix
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_cut_lkj_corr_cholesky : std::false_type {};
template <typename Teta>
struct call_is_cut_lkj_corr_cholesky<stan::math::var, ::nico::chunked_var::call::of_lkj_corr_cholesky_lpdf,
                                     ::nico::auto_chunking::var_matrix, Teta>
    : std::integral_constant<bool, stan::is_stan_scalar<std::decay_t<Teta>>::value> {};

struct held_lkj_payload {
      double eta_val = 1.0;
      stan::math::vari* eta_node = nullptr;
      bool eta_is_const_one = false;
};

struct held_lkj_closing {
      static double forward(::nico::auto_chunking::operation& op, const long b, const long n) {
            namespace ac = ::nico::auto_chunking;
            held_lkj_payload* pl = nullptr;
            std::memcpy(&pl, op.call_object, sizeof(pl));
            const double* const dp = ac::column_of(op, 0, b, n, true);
            double chunk_val = 0.0;
            double chunk_eta_adj = 0.0;
            //// (a tile of at most 48 rows, a multiple of 4 under chunk_size; its logs are the chain's vector of this place, made once and the
            ////  same at every chunk, no array on the stack)
            const long width_of_a_tile = std::max(1L, std::min(48L, 4L * ((::nico::auto_chunking::chunk_size_of_the_model() - 1L) / 4L)));
            double* const log_of_each_d = ::nico::made_once_per_chain::vector_of_the_chain<
                double, std::integral_constant<long, 2611240014L>>(width_of_a_tile).data();
            for (long off = 0; off < n; off += width_of_a_tile) {
                  const long m = std::min<long>(width_of_a_tile, n - off);
                  double acc = 0.0;
                  double adjoint_of_eta = 0.0;
                  for (long r = 0; r < m; r++) {
                        const long idx = b + off + r;
                        const double di = dp[off + r];
                        stan::math::check_positive("lkj_corr_cholesky_lpdf", "Random variable", di);
                        double adjoint_of_d = 0.0;
                        log_of_each_d[r] = 0.0;
                        if (idx >= 1) {
                              const double c_idx = static_cast<double>(op.R - 1 - idx);
                              const double log_d = stan::math::log(di);
                              log_of_each_d[r] = log_d;
                              //// (cut LK1: stock's own two terms, c * log(d) and, with eta, (2 eta - 2) * log(d), added as
                              ////  stock's values += multiply(2 eta - 2, log_d) adds them; log(d)'s adjoint is (2 eta - 2) + c,
                              ////  the multiply's add first as the tape runs it, then log's line divides by d)
                              if (pl->eta_is_const_one) {
                                    acc += c_idx * log_d;
                                    adjoint_of_d = c_idx / di;
                              } else {
                                    const double v = c_idx * log_d + (2.0 * pl->eta_val - 2.0) * log_d;
                                    acc += v;
                                    adjoint_of_d = ((2.0 * pl->eta_val - 2.0) + c_idx) / di;
                              }
                        }
                        op.scratch.coeffRef(off + r, 3) = adjoint_of_d;
                  }
                  //// (cut LK1: eta's adjoint as stock's multiply of eta's node by the vector makes it, one reverse callback
                  ////  over the rows in order, adding seed x log(d_i); here the sum of log(d_i) in row order, the seed and
                  ////  stock's 2.0 of `2.0 * eta` put on in the reverse)
                  if (!pl->eta_is_const_one) {
                        for (long r = 0; r < m; r++) {
                              if (b + off + r >= 1) adjoint_of_eta += log_of_each_d[r];
                        }
                  }
                  chunk_val += acc;
                  chunk_eta_adj += adjoint_of_eta;
            }
            op.small_adjoints.coeffRef(0) = chunk_eta_adj;
            return chunk_val;
      }

      static void reverse(::nico::auto_chunking::operation& op, const long b, const long n, const double seed) {
            namespace ac = ::nico::auto_chunking;
            held_lkj_payload* pl = nullptr;
            std::memcpy(&pl, op.call_object, sizeof(pl));
            if (ac::has_adjoints(op.operands[0])) {
                  ac::give(op, 0, b, n, seed, ac::column_t(op.scratch.col(3).data(), n));
            }
            if (pl->eta_node != nullptr) {
                  pl->eta_node->adj_ += 2.0 * (seed * op.small_adjoints.coeff(0));
            }
      }
};

template <typename Teta>
inline bool cut_lkj_corr_cholesky_is_taken(const ::nico::auto_chunking::var_matrix& L,
                                           const Teta&) {
      namespace ac = ::nico::auto_chunking;
      if (!ac::chunking_is_on() || ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) {
            return false;
      }
      const long K = static_cast<long>(L.rows());
      if (K <= 0 || K != static_cast<long>(L.cols())) return false;
      const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(L);
      if (ac::is_gp_tagged_storage(st)) return false;
      return st.nico_in_columns() || st.nico_in_rows() || ac::bigger_than_min_of_50_and_chunk_size(K * K);
}

template <typename Plain, ::nico::chunked_var::call name, bool propto, typename Teta>
inline stan::math::var cut_lkj_corr_cholesky_taken(const ::nico::auto_chunking::var_matrix& L,
                                                   const Teta& eta) {
      namespace ac = ::nico::auto_chunking;
      stan::math::check_positive("lkj_corr_cholesky_lpdf", "Shape parameter", eta);
      stan::math::check_square("lkj_corr_cholesky_lpdf", "Random variable", L);
      //// (cut LK1 (2): stock's check_cholesky_factor(function, "Random variable", L) (prim/err/check_cholesky_factor.hpp:
      ////  check_lower_triangular, every value above the diagonal 0, column n then row m < n; then check_positive of the
      ////  diagonal), here on L's values by elements in column order, chunk by chunk, through the column routes' matrix
      ////  reader (functions/cholesky_factor_free.hpp's form); the first failure throws stock's own message lines, the
      ////  lower triangle's before the diagonal's, as stock; nothing is made whole)
      const auto check_the_cholesky_factor = [](const auto& L_of_the_check) {
            static constexpr const char* function = "lkj_corr_cholesky_lpdf";
            static constexpr const char* name_of_L = "Random variable";
            const long K_c = static_cast<long>(L_of_the_check.rows());
            const long elements = K_c * K_c;
            const long elements_of_a_chunk = std::max(1L, ::nico::auto_chunking::chunk_size_of(elements));
            auto L_o = ::nico::chunked_functions::matrix_operand_of(L_of_the_check);
            long first_above_the_diagonal = -1;
            long first_diagonal = -1;
            long m_next = 0;
            long j_next = 0;
            for (long s = 0; s < elements && first_above_the_diagonal < 0; s += elements_of_a_chunk) {
                  const long e = std::min(elements, s + elements_of_a_chunk);
                  ::nico::chunked_functions::fill_the_elements_of(L_o, L_of_the_check, s, e - s);
                  for (long q = s; q < e; q++) {
                        const long m = m_next;
                        const long j = j_next;
                        if (++m_next == K_c) {
                              m_next = 0;
                              j_next++;
                        }
                        const double v = L_o.value(q);
                        if (j > m) {
                              if (v != 0 && first_above_the_diagonal < 0) first_above_the_diagonal = q;
                        } else if (j == m) {
                              if (!(v > 0) && first_diagonal < 0) first_diagonal = q;
                        }
                  }
            }
            if (first_above_the_diagonal >= 0) {
                  //// (stock check_lower_triangular's own lines)
                  const long m = first_above_the_diagonal % K_c;
                  const long n = first_above_the_diagonal / K_c;
                  std::stringstream msg;
                  msg << "is not lower triangular;"
                      << " " << name_of_L << "[" << stan::error_index::value + m << ","
                      << stan::error_index::value + n << "]=";
                  std::string msg_str(msg.str());
                  stan::math::throw_domain_error(function, name_of_L, L_o.value(first_above_the_diagonal), msg_str.c_str());
            }
            if (first_diagonal >= 0) {
                  //// (stock check_positive of the diagonal vector: its element's name with its index)
                  const long k = first_diagonal % K_c;
                  const std::string name_of_the_element
                      = std::string(name_of_L) + "[" + std::to_string(k + stan::error_index::value) + "]";
                  stan::math::check_positive(function, name_of_the_element.c_str(), L_o.value(first_diagonal));
            }
      };
      check_the_cholesky_factor(L);
      const long K = static_cast<long>(L.rows());
      if (K == 0) return stan::math::var(0.0);
      stan::math::var lp_const(0.0);
      if constexpr (stan::math::include_summand<propto, Teta>::value) {
            lp_const = stan::math::do_lkj_constant(eta, static_cast<unsigned int>(K));
      }
      if constexpr (!stan::math::include_summand<propto, ::nico::auto_chunking::var_matrix, Teta>::value) {
            return lp_const;
      }
      const ac::var_vector diag = stan::math::diagonal(L);
      ac::operand o_diag;
      (void)ac::bind_the_call_operand<::nico::chunked_var::call::of_sum>(o_diag, diag, 0);
      auto* const pl = new (ac::bytes_on_the_arena(sizeof(held_lkj_payload))) held_lkj_payload();
      pl->eta_val = stan::math::value_of(eta);
      if constexpr (std::is_same<std::decay_t<Teta>, stan::math::var>::value) {
            pl->eta_node = eta.vi_;
            pl->eta_is_const_one = false;
      } else {
            pl->eta_node = nullptr;
            pl->eta_is_const_one = (pl->eta_val == 1.0);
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
      op.multiplies_chunks = false;
      op.rows = nullptr;
      op.n_operands = 1;
      op.operands[0] = o_diag;
      op.R = K;
      op.one_piece = !ac::rows_are_cut(K);
      op.whole = nullptr;
      op.part = nullptr;
      op.connected_closing = nullptr;
      op.scratch_columns = 4;
      std::memcpy(op.call_object, &pl, sizeof(pl));
      op.forward_of_the_closing = &held_lkj_closing::forward;
      op.reverse_of_the_closing = &held_lkj_closing::reverse;
      ac::size_the_workspace(op, 1, 0);
      return lp_const + ac::value_of_a_closing(k, 0.0);
}

//// Chunked ordered_logistic_lpmf / ordered_probit_lpmf on array[N] ordered[K] cutpoints
template <typename T>
struct is_ordered_aov_lambda : std::false_type {};
template <typename S>
struct is_ordered_aov_lambda<Eigen::Matrix<S, -1, 1>>
    : std::integral_constant<bool, std::is_same<S, double>::value || std::is_same<S, stan::math::var>::value> {};
template <typename S>
struct is_ordered_aov_lambda<Eigen::Matrix<S, 1, -1>>
    : std::integral_constant<bool, std::is_same<S, double>::value || std::is_same<S, stan::math::var>::value> {};

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_ordered_aov_density : std::false_type {};
template <typename Ty, typename Tlam, typename Tc>
struct call_is_ordered_aov_density<stan::math::var, ::nico::chunked_var::call::of_ordered_logistic_lpmf, Ty, Tlam, Tc>
    : std::integral_constant<bool,
          (std::is_same<std::decay_t<Ty>, int>::value || std::is_same<std::decay_t<Ty>, std::vector<int>>::value)
          && is_ordered_aov_lambda<std::decay_t<Tlam>>::value
          && is_array_of_eigen_vec<std::decay_t<Tc>>::value> {};
template <typename Ty, typename Tlam, typename Tc>
struct call_is_ordered_aov_density<stan::math::var, ::nico::chunked_var::call::of_ordered_probit_lpmf, Ty, Tlam, Tc>
    : std::integral_constant<bool,
          (std::is_same<std::decay_t<Ty>, int>::value || std::is_same<std::decay_t<Ty>, std::vector<int>>::value)
          && is_ordered_aov_lambda<std::decay_t<Tlam>>::value
          && is_array_of_eigen_vec<std::decay_t<Tc>>::value> {};

template <typename Tc>
inline bool held_ordered_aov_any_elem_held(const Tc& c) {
      using CVec = typename std::decay_t<Tc>::value_type;
      if constexpr (std::is_same<typename CVec::Scalar, stan::math::var>::value) {
            for (std::size_t i = 0; i < c.size(); i++) {
                  if (aov_is_held_var_eigen(c[i])) return true;
            }
      }
      return false;
}

template <::nico::chunked_var::call name, typename Ty, typename Tlam, typename Tc>
inline bool ordered_aov_density_is_taken(const Ty& y, const Tlam& lam, const Tc& c) {
      namespace ac = ::nico::auto_chunking;
      if (!ac::chunking_is_on() || ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) {
            return false;
      }
      const long N_raw = static_cast<long>(c.size());
      if (N_raw <= 0) return false;
      const long K_raw = static_cast<long>(c[0].size());
      if (K_raw <= 0) return false;
      if constexpr (std::is_same<std::decay_t<Ty>, std::vector<int>>::value) {
            if (static_cast<long>(y.size()) != N_raw) return false;
      }
      if constexpr (stan::is_eigen<std::decay_t<Tlam>>::value) {
            if (static_cast<long>(lam.size()) != N_raw) return false;
      }
      long N = 0;
      long K = 0;
      bool any_var_aov = false;
      int var_aov_count = 0;
      int total_var_cols = 0;
      bool all_var_aov_backed = true;
      bool all_var_aov_flat_backed = true;
      const bool backed_ok = aov_check_vec_arg(
          c, N, K, any_var_aov, var_aov_count, total_var_cols,
          all_var_aov_backed, all_var_aov_flat_backed);
      if (backed_ok && N > 0 && K > 0 && ac::rows_are_cut(N)) {
            int lam_ops = 0;
            bool lam_ok = true;
            if constexpr (stan::is_eigen<std::decay_t<Tlam>>::value) {
                  ac::operand o_lam;
                  if (!ac::bind_the_call_operand_with_mode<name>(
                          o_lam,
                          lam,
                          1,
                          true)
                      || !(ac::is_cut(o_lam) || o_lam.kind == ac::small_vars || o_lam.kind == ac::small_numbers)
                      || o_lam.cols != 1) {
                        lam_ok = false;
                  } else {
                        lam_ops = 1;
                  }
            }
            if (lam_ok) {
                  if (!any_var_aov) {
                        if (stan::is_var<stan::scalar_type_t<std::decay_t<Tlam>>>::value) return true;
                  } else if (all_var_aov_backed && (total_var_cols + lam_ops <= ac::max_operands || all_var_aov_flat_backed)) {
                        return true;
                  }
            }
      }
      //// Individually-held array[N] ordered[K] (e.g. N=16 uncut, K=60 cut)
      if (N_raw > 0 && K_raw > 0
          && (held_ordered_aov_any_elem_held(c) || aov_is_held_var_eigen(lam))) {
            for (long i = 0; i < N_raw; i++) {
                  if (static_cast<long>(c[static_cast<std::size_t>(i)].size()) != K_raw) return false;
            }
            return true;
      }
      return false;
}

template <typename F, typename Ty, typename Tlam, typename Tc>
struct held_ordered_aov_closing {
      static constexpr bool y_is_vec = std::is_same<std::decay_t<Ty>, std::vector<int>>::value;
      static constexpr bool lam_is_eigen = stan::is_eigen<std::decay_t<Tlam>>::value;
      static constexpr bool lam_is_var = stan::is_var<stan::scalar_type_t<std::decay_t<Tlam>>>::value;
      using CVec = typename std::decay_t<Tc>::value_type;
      static constexpr bool c_is_var = std::is_same<typename CVec::Scalar, stan::math::var>::value;

      struct payload {
            F f;
            int y_scalar = 0;
            const int* y_data = nullptr;
            double lam_scalar_val = 0.0;
            stan::math::vari* lam_scalar_node = nullptr;
            int lam_ops = 0;
            //// (the column of the op's scratch, made once before sampling, that holds lam's sub-step vars: -1 when lam
            ////  is no column of vars)
            int lam_vars_column = -1;
            int K = 0;
            long sub_step = 0;
            bool use_flat_backed_c = false;
            aov_backed_desc c_desc{};
            const CVec* c_dbl_data = nullptr;
      };

      template <typename MakeLam, typename MakeC>
      static auto eval_sub(const payload& pl,
                           const long row_start,
                           const long sub_n,
                           MakeLam&& make_lam,
                           MakeC&& make_c) {
            namespace ac = ::nico::auto_chunking;
            auto lam_arg = make_lam();
            auto c_arg = make_c();
            const auto& c_ref = c_arg.get();
            stan::math::var lp = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                  if constexpr (y_is_vec) {
                        void* mem = stan::math::ChainableStack::instance_->memalloc_.alloc(
                            sizeof(ac::range_of_an_array<int>));
                        const std::vector<int>& y_sub
                            = *new (mem) ac::range_of_an_array<int>(
                                pl.y_data + row_start, static_cast<std::size_t>(sub_n));
                        return pl.f(y_sub, lam_arg, c_ref);
                  } else {
                        return pl.f(pl.y_scalar, lam_arg, c_ref);
                  }
            });
            return std::make_tuple(lp, std::move(lam_arg), std::move(c_arg));
      }

      //// (lam_room: the op's scratch column of lam's vars, made once before sampling, rows of the chunk; the sub-step's
      ////  vars are made in place at its rows [off, off + sub_n), never an arena matrix each sub-step)
      static auto make_lam_arg(const payload& pl, const double* lam_ptr, const long off, const long sub_n, stan::math::var* lam_room) {
            if constexpr (!lam_is_eigen) {
                  (void)lam_room;
                  if constexpr (lam_is_var) return stan::math::var(pl.lam_scalar_val);
                  else return pl.lam_scalar_val;
            } else {
                  constexpr int R_ct = std::decay_t<Tlam>::RowsAtCompileTime;
                  constexpr int C_ct = std::decay_t<Tlam>::ColsAtCompileTime;
                  if constexpr (lam_is_var) {
                        //// stan::math::arena_matrix<Eigen::Matrix<stan::math::var, R_ct, C_ct>> lv(
                        ////     R_ct == 1 ? 1 : sub_n, R_ct == 1 ? sub_n : 1);
                        //// for (long i = 0; i < sub_n; i++) {
                        ////       new (&lv.coeffRef(i)) stan::math::var(lam_ptr[off + i]);
                        //// }
                        //// return lv;
                        stan::math::var* const lam_vars = lam_room + off;
                        for (long i = 0; i < sub_n; i++) {
                              new (lam_vars + i) stan::math::var(lam_ptr[off + i]);
                        }
                        return Eigen::Map<Eigen::Matrix<stan::math::var, R_ct, C_ct>>(lam_vars, R_ct == 1 ? 1 : sub_n,
                                                                                     R_ct == 1 ? sub_n : 1);
                  } else {
                        (void)lam_room;
                        //// stan::math::arena_matrix<Eigen::Matrix<double, R_ct, C_ct>> ld(
                        ////     R_ct == 1 ? 1 : sub_n, R_ct == 1 ? sub_n : 1);
                        //// for (long i = 0; i < sub_n; i++) ld.coeffRef(i) = lam_ptr[off + i];
                        //// return ld;
                        return Eigen::Map<const Eigen::Matrix<double, R_ct, C_ct>>(lam_ptr + off, R_ct == 1 ? 1 : sub_n,
                                                                                   R_ct == 1 ? sub_n : 1);
                  }
            }
      }

      static auto make_c_arg_from_cols(const payload& pl,
                                       const double* const* c_ptrs,
                                       const long row_start,
                                       const long off,
                                       const long sub_n) {
            namespace ac = ::nico::auto_chunking;
            if constexpr (c_is_var) {
                  const int K = pl.K;
                  std::vector<CVec>& buf = persistent_aov_var_slice_buf<CVec>(0, sub_n, K);
                  for (long i = 0; i < sub_n; i++) {
                        CVec& v = buf[static_cast<std::size_t>(i)];
                        for (int c = 0; c < K; c++) {
                              v.coeffRef(c) = stan::math::var(c_ptrs[c][off + i]);
                        }
                  }
                  void* mem = stan::math::ChainableStack::instance_->memalloc_.alloc(
                      sizeof(ac::range_of_an_array<CVec>));
                  const std::vector<CVec>& view
                      = *new (mem) ac::range_of_an_array<CVec>(
                          buf.data(), static_cast<std::size_t>(sub_n));
                  return std::cref(view);
            } else {
                  void* mem = stan::math::ChainableStack::instance_->memalloc_.alloc(
                      sizeof(ac::range_of_an_array<CVec>));
                  const std::vector<CVec>& view
                      = *new (mem) ac::range_of_an_array<CVec>(
                          pl.c_dbl_data + row_start, static_cast<std::size_t>(sub_n));
                  return std::cref(view);
            }
      }

      static auto make_c_arg_from_flat(const payload& pl,
                                       const long row_start,
                                       const long sub_n) {
            namespace ac = ::nico::auto_chunking;
            if constexpr (c_is_var) {
                  const int K = pl.K;
                  const aov_backed_desc& d = pl.c_desc;
                  const auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
                  std::vector<CVec>& buf = persistent_aov_var_slice_buf<CVec>(0, sub_n, K);
                  for (long i = 0; i < sub_n; i++) {
                        CVec& v = buf[static_cast<std::size_t>(i)];
                        const long row = row_start + i;
                        for (int c = 0; c < K; c++) {
                              const double val = d.is_nuis
                                  ? block->values[d.base_pos + static_cast<std::size_t>(row * d.stride + c)]
                                  : d.base_ptr[row * d.stride + c].val();
                              v.coeffRef(c) = stan::math::var(val);
                        }
                  }
                  void* mem = stan::math::ChainableStack::instance_->memalloc_.alloc(
                      sizeof(ac::range_of_an_array<CVec>));
                  const std::vector<CVec>& view
                      = *new (mem) ac::range_of_an_array<CVec>(
                          buf.data(), static_cast<std::size_t>(sub_n));
                  return std::cref(view);
            } else {
                  void* mem = stan::math::ChainableStack::instance_->memalloc_.alloc(
                      sizeof(ac::range_of_an_array<CVec>));
                  const std::vector<CVec>& view
                      = *new (mem) ac::range_of_an_array<CVec>(
                          pl.c_dbl_data + row_start, static_cast<std::size_t>(sub_n));
                  return std::cref(view);
            }
      }

      static double forward(::nico::auto_chunking::operation& op, const long b, const long n) {
            namespace ac = ::nico::auto_chunking;
            payload* pl = nullptr;
            std::memcpy(&pl, op.call_object, sizeof(pl));
            const double* lam_ptr = pl->lam_ops > 0 ? ac::column_of(op, 0, b, n, true) : nullptr;
            stan::math::var* const lam_room
                = pl->lam_vars_column >= 0 ? reinterpret_cast<stan::math::var*>(op.scratch.col(pl->lam_vars_column).data()) : nullptr;
            const double* c_ptrs[ac::max_operands]{};
            if constexpr (c_is_var) {
                  if (!pl->use_flat_backed_c) {
                        for (int c = 0; c < pl->K; c++) {
                              c_ptrs[c] = ac::column_of(op, pl->lam_ops + c, b, n, true);
                        }
                  }
            }
            double total_val = 0.0;
            double lam_scalar_adj = 0.0;
            const long step = pl->sub_step;
            for (long off = 0; off < n; off += step) {
                  const long sub_n = std::min<long>(step, n - off);
                  const stan::math::nested_rev_autodiff nested;
                  auto tup = pl->use_flat_backed_c
                      ? eval_sub(*pl, b + off, sub_n,
                                 [&]() { return make_lam_arg(*pl, lam_ptr, off, sub_n, lam_room); },
                                 [&]() { return make_c_arg_from_flat(*pl, b + off, sub_n); })
                      : eval_sub(*pl, b + off, sub_n,
                                 [&]() { return make_lam_arg(*pl, lam_ptr, off, sub_n, lam_room); },
                                 [&]() { return make_c_arg_from_cols(*pl, c_ptrs, b + off, off, sub_n); });
                  auto& lp = std::get<0>(tup);
                  total_val += lp.val();
                  if (!pl->use_flat_backed_c) {
                        lp.grad();
                        if constexpr (lam_is_var) {
                              auto& lam_a = std::get<1>(tup);
                              if constexpr (lam_is_eigen) {
                                    for (long i = 0; i < sub_n; i++) {
                                          op.scratch.coeffRef(off + i, 3) = lam_a.coeff(i).adj();
                                    }
                              } else {
                                    lam_scalar_adj += lam_a.adj();
                              }
                        }
                        if constexpr (c_is_var) {
                              const auto& c_a = std::get<2>(tup);
                              for (long i = 0; i < sub_n; i++) {
                                    for (int c = 0; c < pl->K; c++) {
                                          op.scratch.coeffRef(off + i, 3 + pl->lam_ops + c)
                                              = c_a[static_cast<std::size_t>(i)].coeff(c).adj();
                                    }
                              }
                        }
                  }
            }
            if (!pl->use_flat_backed_c && !lam_is_eigen && lam_is_var) {
                  op.small_adjoints.coeffRef(0) = lam_scalar_adj;
            }
            return total_val;
      }

      static void reverse(::nico::auto_chunking::operation& op, const long b, const long n, const double seed) {
            namespace ac = ::nico::auto_chunking;
            payload* pl = nullptr;
            std::memcpy(&pl, op.call_object, sizeof(pl));
            if (!pl->use_flat_backed_c) {
                  if constexpr (lam_is_var) {
                        if constexpr (lam_is_eigen) {
                              if (ac::has_adjoints(op.operands[0])) {
                                    ac::give(op, 0, b, n, seed, ac::column_t(op.scratch.col(3).data(), n));
                              }
                        } else {
                              if (pl->lam_scalar_node != nullptr) {
                                    pl->lam_scalar_node->adj_ += seed * op.small_adjoints.coeff(0);
                              }
                        }
                  }
                  if constexpr (c_is_var) {
                        for (int c = 0; c < pl->K; c++) {
                              ac::give(op, pl->lam_ops + c, b, n, seed,
                                       ac::column_t(op.scratch.col(3 + pl->lam_ops + c).data(), n));
                        }
                  }
                  return;
            }
            const double* lam_ptr = pl->lam_ops > 0 ? ac::column_of(op, 0, b, n, true) : nullptr;
            stan::math::var* const lam_room
                = pl->lam_vars_column >= 0 ? reinterpret_cast<stan::math::var*>(op.scratch.col(pl->lam_vars_column).data()) : nullptr;
            double lam_scalar_adj = 0.0;
            const long step = pl->sub_step;
            for (long off = 0; off < n; off += step) {
                  const long sub_n = std::min<long>(step, n - off);
                  const stan::math::nested_rev_autodiff nested;
                  auto tup = eval_sub(*pl, b + off, sub_n,
                                      [&]() { return make_lam_arg(*pl, lam_ptr, off, sub_n, lam_room); },
                                      [&]() { return make_c_arg_from_flat(*pl, b + off, sub_n); });
                  std::get<0>(tup).grad();
                  if constexpr (lam_is_var) {
                        auto& lam_a = std::get<1>(tup);
                        if constexpr (lam_is_eigen) {
                              for (long i = 0; i < sub_n; i++) {
                                    op.scratch.coeffRef(off + i, 3) = lam_a.coeff(i).adj();
                              }
                        } else {
                              lam_scalar_adj += lam_a.adj();
                        }
                  }
                  if constexpr (c_is_var) {
                        const auto& c_a = std::get<2>(tup);
                        const aov_backed_desc& d = pl->c_desc;
                        auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
                        //// (cut PB2, as at scatter_sub_adj: a sub-block whose rows lie back to back is asked once, before the
                        ////  loop, in place of one engine call an element)
                        const bool one_span = d.is_nuis && d.stride == static_cast<long>(pl->K) && d.k_cols == pl->K
                                              && sub_n > 0 && pl->K > 0;
                        const bool assigned = one_span
                                              && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, &block->gradient[d.base_pos + static_cast<std::size_t>((b + off) * d.stride)], sub_n * static_cast<long>(pl->K));
                        for (long i = 0; i < sub_n; i++) {
                              const long row = b + off + i;
                              for (int c = 0; c < pl->K; c++) {
                                    const double g = seed * c_a[static_cast<std::size_t>(i)].coeff(c).adj();
                                    if (d.is_nuis) {
                                          double& place = block->gradient[d.base_pos + static_cast<std::size_t>(row * d.stride + c)];
                                          if (one_span) {
                                                if (assigned) {
                                                      place = g;
                                                } else {
                                                      place += g;
                                                }
                                          } else {
                                                ::nico::auto_chunking::zero_the_nuisance_gradient_first_written(&place, 1);
                                                place += g;
                                          }
                                    } else {
                                          d.base_ptr[row * d.stride + c].vi_->adj_ += g;
                                    }
                              }
                        }
                  }
            }
            if constexpr (lam_is_var) {
                  if constexpr (lam_is_eigen) {
                        if (ac::has_adjoints(op.operands[0])) {
                              ac::give(op, 0, b, n, seed, ac::column_t(op.scratch.col(3).data(), n));
                        }
                  } else if (pl->lam_scalar_node != nullptr) {
                        pl->lam_scalar_node->adj_ += seed * lam_scalar_adj;
                  }
            }
      }
};

template <typename Plain, ::nico::chunked_var::call name, bool propto, typename F, typename Ty, typename Tlam, typename Tc>
inline stan::math::var ordered_aov_density_taken(const F& f, const Ty& y, const Tlam& lam, const Tc& c) {
      namespace ac = ::nico::auto_chunking;
      using Closing = held_ordered_aov_closing<F, Ty, Tlam, Tc>;
      using Payload = typename Closing::payload;
      long N_chk = 0;
      long K_chk = 0;
      bool any_var_aov = false;
      int var_aov_count = 0;
      int total_var_cols = 0;
      bool all_var_aov_backed = true;
      bool all_var_aov_flat_backed = true;
      const bool backed_ok = aov_check_vec_arg(
          c, N_chk, K_chk, any_var_aov, var_aov_count, total_var_cols,
          all_var_aov_backed, all_var_aov_flat_backed);
      bool use_row_closing = backed_ok && N_chk > 0 && K_chk > 0 && ac::rows_are_cut(N_chk);
      if (use_row_closing) {
            int lam_ops = 0;
            if constexpr (Closing::lam_is_eigen) {
                  ac::operand o_lam;
                  if (!ac::bind_the_call_operand_with_mode<name>(
                          o_lam,
                          lam,
                          1,
                          true)
                      || !(ac::is_cut(o_lam) || o_lam.kind == ac::small_vars || o_lam.kind == ac::small_numbers)
                      || o_lam.cols != 1) {
                        use_row_closing = false;
                  } else {
                        lam_ops = 1;
                  }
            }
            if (use_row_closing && any_var_aov) {
                  if (!all_var_aov_backed
                      || (total_var_cols + lam_ops > ac::max_operands && !all_var_aov_flat_backed)) {
                        use_row_closing = false;
                  }
            }
      }
      if (!use_row_closing) {
            //// Per-element held bridge path for array[N] ordered[K] (N uncut, K cut)
            const long N = static_cast<long>(c.size());
            const long K = static_cast<long>(c[0].size());
            aov_held_param_bridge* bridges = static_cast<aov_held_param_bridge*>(
                ac::bytes_on_the_arena(static_cast<std::size_t>(N + 1) * sizeof(aov_held_param_bridge)));
            new (&bridges[0]) aov_held_param_bridge{};
            aov_build_held_bridge(lam, bridges[0]);
            for (long i = 0; i < N; i++) {
                  new (&bridges[1 + i]) aov_held_param_bridge{};
                  aov_build_held_bridge(c[static_cast<std::size_t>(i)], bridges[1 + i]);
            }
            stan::math::vari** all_close_varis = nullptr;
            const int n_all_close = aov_collect_bridge_close_varis(
                bridges, static_cast<int>(N + 1), all_close_varis);
            const long n_lam_vars = Closing::lam_is_var ? (Closing::lam_is_eigen ? N : 1L) : 0L;
            const long n_c_vars = Closing::c_is_var ? (N * K) : 0L;
            const long total_vars = n_lam_vars + n_c_vars;
            double** adj_dsts = ac::pointers_kept_for_a_read<double*>(std::max<long>(1L, total_vars));
            double* grads = ac::numbers_kept_for_a_read(std::max<long>(1L, total_vars));
            std::memset(grads, 0, static_cast<std::size_t>(std::max<long>(1L, total_vars)) * sizeof(double));
            long vidx = 0;
            if constexpr (Closing::lam_is_var) {
                  aov_small_param_collector::collect_adj_dsts(lam, bridges[0], adj_dsts, vidx);
            }
            if constexpr (Closing::c_is_var) {
                  for (long i = 0; i < N; i++) {
                        aov_small_param_collector::collect_adj_dsts(
                            c[static_cast<std::size_t>(i)], bridges[1 + i], adj_dsts, vidx);
                  }
            }
            double total_val = 0.0;
            {
            const ac::inside_the_engine guard;
            for (long i = 0; i < N; i++) {
                  const stan::math::nested_rev_autodiff nested;
                  const int yi = [&]() -> int {
                        if constexpr (Closing::y_is_vec) return y[static_cast<std::size_t>(i)];
                        else return y;
                  }();
                  auto lam_i = [&]() {
                        if constexpr (Closing::lam_is_eigen) {
                              const double lv = bridges[0].active
                                  ? bridges[0].vals[i]
                                  : stan::math::value_of(lam.coeff(i));
                              if constexpr (Closing::lam_is_var) return stan::math::var(lv);
                              else return lv;
                        } else if constexpr (Closing::lam_is_var) {
                              return stan::math::var(lam.val());
                        } else {
                              return static_cast<double>(lam);
                        }
                  }();
                  auto c_i = aov_small_param_collector::make_nested_param(
                      c[static_cast<std::size_t>(i)], bridges[1 + i]);
                  stan::math::var term = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                        return f(yi, lam_i, c_i);
                  });
                  total_val += term.val();
                  if (total_vars > 0) {
                        term.grad();
                        if constexpr (Closing::lam_is_var) {
                              if constexpr (Closing::lam_is_eigen) grads[i] += lam_i.adj();
                              else grads[0] += lam_i.adj();
                        }
                        if constexpr (Closing::c_is_var) {
                              const long base_c = n_lam_vars + i * K;
                              for (long q = 0; q < K; q++) {
                                    grads[base_c + q] += c_i.coeff(q).adj();
                              }
                        }
                  }
            }
            }
            if (total_vars == 0) return stan::math::var(total_val);
            return stan::math::var(
                new aov_small_vars_vari(total_val, adj_dsts, grads, total_vars, all_close_varis, n_all_close));
      }
      const long N = static_cast<long>(c.size());
      const long K = static_cast<long>(c[0].size());
      void* pmem = ac::bytes_on_the_arena(sizeof(Payload));
      Payload* pl = new (pmem) Payload{f};
      pl->K = static_cast<int>(K);
      //// (cut SS1: the rows of each run of Stan's own body, from the calculator's bytes over a row's K cut points, its
      ////  lambda and its y, 16 bytes a value and its adjoint; the old 32 and 512 were a number of our own)
      pl->sub_step = ::nico::chunked_functions::rows_of_a_chunk_by_the_calculator(N, 16L * (K + 2L));
      if constexpr (Closing::y_is_vec) {
            int* y_copy = ac::integers_kept_for_a_read(N);
            std::memcpy(y_copy, y.data(), static_cast<std::size_t>(N) * sizeof(int));
            pl->y_data = y_copy;
      } else {
            pl->y_scalar = y;
      }
      if constexpr (!Closing::lam_is_eigen) {
            pl->lam_scalar_val = stan::math::value_of(lam);
            if constexpr (Closing::lam_is_var) pl->lam_scalar_node = lam.vi_;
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
      op.multiplies_chunks = false;
      op.rows = nullptr;
      op.n_operands = 0;
      op.R = N;
      op.one_piece = false;
      op.whole = nullptr;
      op.part = nullptr;
      op.connected_closing = nullptr;
      if constexpr (Closing::lam_is_eigen) {
            (void)ac::bind_the_call_operand<name>(op.operands[0], lam, 1);
            pl->lam_ops = 1;
            op.n_operands = 1;
      }
      if constexpr (Closing::c_is_var) {
            if (static_cast<int>(K) + pl->lam_ops <= ac::max_operands) {
                  int total_c = pl->lam_ops;
                  //// (stay: the one argument's column offset and count, the out-parameters of
                  ////  aov_bind_var_columns_multi; never data of the model)
                  int arg_col_off[1]{};
                  int arg_k[1]{};
                  aov_bind_var_columns_multi(c, 0, op, total_c, arg_col_off, arg_k);
                  pl->use_flat_backed_c = false;
                  op.scratch_columns = 3 + total_c;
            } else {
                  aov_fill_backed_desc(c, pl->c_desc);
                  pl->use_flat_backed_c = true;
                  op.scratch_columns = 3 + pl->lam_ops;
            }
      } else {
            pl->c_dbl_data = c.data();
            pl->use_flat_backed_c = false;
            op.scratch_columns = 3 + pl->lam_ops;
      }
      //// (one more column of the scratch for the vars of lam's sub-steps, each the size of one number, made once before
      ////  sampling with the rest of the op's scratch)
      if constexpr (Closing::lam_is_eigen && Closing::lam_is_var) {
            pl->lam_vars_column = op.scratch_columns;
            op.scratch_columns += 1;
      }
      std::memcpy(op.call_object, &pl, sizeof(pl));
      op.forward_of_the_closing = &Closing::forward;
      op.reverse_of_the_closing = &Closing::reverse;
      ac::size_the_workspace(op, (!Closing::lam_is_eigen && Closing::lam_is_var) ? 1L : 0L, 0);
      return ac::value_of_a_closing(k, 0.0);
}

//// Row-chunked multi_gp_cholesky_lpdf and multi_gp_lpdf
template <typename T>
struct is_plain_dense_mat_var_or_dbl : std::false_type {};
template <typename S>
struct is_plain_dense_mat_var_or_dbl<Eigen::Matrix<S, -1, -1>>
    : std::integral_constant<bool, std::is_same<S, double>::value || std::is_same<S, stan::math::var>::value> {};

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_multi_gp_density : std::false_type {};
template <typename Ty, typename Tk, typename Tw>
struct call_is_multi_gp_density<stan::math::var, ::nico::chunked_var::call::of_multi_gp_cholesky_lpdf, Ty, Tk, Tw>
    : std::integral_constant<bool,
          is_plain_dense_mat_var_or_dbl<std::decay_t<Ty>>::value
          && is_plain_dense_mat_var_or_dbl<std::decay_t<Tk>>::value
          && is_single_col_vec_var_or_dbl<std::decay_t<Tw>>::value> {};
template <typename Ty, typename Tk, typename Tw>
struct call_is_multi_gp_density<stan::math::var, ::nico::chunked_var::call::of_multi_gp_lpdf, Ty, Tk, Tw>
    : std::integral_constant<bool,
          is_plain_dense_mat_var_or_dbl<std::decay_t<Ty>>::value
          && is_plain_dense_mat_var_or_dbl<std::decay_t<Tk>>::value
          && is_single_col_vec_var_or_dbl<std::decay_t<Tw>>::value> {};

template <::nico::chunked_var::call name, typename Ty, typename Tk, typename Tw>
inline bool multi_gp_density_is_taken(const Ty& y, const Tk& K_mat, const Tw& w) {
      namespace ac = ::nico::auto_chunking;
      if (!ac::chunking_is_on() || ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) {
            return false;
      }
      const long d = static_cast<long>(y.rows());
      const long N = static_cast<long>(y.cols());
      if (d <= 0 || N <= 0 || !ac::rows_are_cut(d)) return false;
      if (static_cast<long>(w.size()) != d) return false;
      if (static_cast<long>(K_mat.rows()) != N || static_cast<long>(K_mat.cols()) != N) return false;
      if (N * N > aov_small_param_collector::max_small_vars) return false;
      ac::operand o_w;
      if (!ac::bind_the_call_operand<name>(o_w, w, 2)) return false;
      if (!(ac::is_cut(o_w) || o_w.kind == ac::small_vars || o_w.kind == ac::small_numbers) || o_w.cols != 1) {
            return false;
      }
      if constexpr (std::is_same<typename std::decay_t<Ty>::Scalar, stan::math::var>::value) {
            const auto& sy = reinterpret_cast<const ac::var_matrix_storage&>(y);
            if (ac::is_gp_tagged_storage(sy) || sy.nico_in_rows()) return false;
            if (sy.nico_in_columns()) {
                  if (N + 1 > ac::max_operands) return false;
                  for (long c = 0; c < N; c++) {
                        if (sy.nico_operation_of_the_column(c) == 0) return false;
                  }
            }
      }
      if constexpr (std::is_same<typename std::decay_t<Tk>::Scalar, stan::math::var>::value) {
            const auto& sk = reinterpret_cast<const ac::var_matrix_storage&>(K_mat);
            if (ac::is_gp_tagged_storage(sk)) return false;
      }
      return true;
}

template <typename F, typename Ty, typename Tk, typename Tw>
struct held_multi_gp_closing {
      static constexpr bool y_is_var = std::is_same<typename std::decay_t<Ty>::Scalar, stan::math::var>::value;
      static constexpr bool k_is_var = std::is_same<typename std::decay_t<Tk>::Scalar, stan::math::var>::value;
      static constexpr bool w_is_var = std::is_same<typename std::decay_t<Tw>::Scalar, stan::math::var>::value;

      struct payload {
            F f;
            long d = 0;
            long N = 0;
            long sub_step = 0;
            bool y_col_bound = false;
            const double* y_dbl_ptr = nullptr;
            long y_dbl_ld = 0;
            const stan::math::var* y_var_ptr = nullptr;
            long y_var_ld = 0;
            aov_held_param_bridge k_bridge{};
            const void* k_arena_ptr = nullptr;
            double** k_adj_dsts = nullptr;
            int n_k_vars = 0;
            stan::math::vari** close_varis = nullptr;
            int n_close = 0;
            //// (the first columns of the op's scratch, made once before sampling, that hold w's sub-step vars (one
            ////  column) and y's (N columns, read as one block); -1 when w or y is no matrix of vars)
            int w_vars_column = -1;
            int y_vars_column = -1;
      };

      static auto make_k_arg(const payload& pl) {
            if constexpr (k_is_var) {
                  if (pl.k_bridge.active) {
                        return aov_small_param_collector::make_nested_param_from_bridge<std::decay_t<Tk>>(pl.k_bridge);
                  }
                  using ArenaM = stan::math::arena_matrix<Eigen::Matrix<stan::math::var, -1, -1>>;
                  const auto& km = *static_cast<const ArenaM*>(pl.k_arena_ptr);
                  return aov_small_param_collector::make_nested_param(km, pl.k_bridge);
            } else {
                  using ArenaM = stan::math::arena_matrix<Eigen::Matrix<double, -1, -1>>;
                  const auto& km = *static_cast<const ArenaM*>(pl.k_arena_ptr);
                  return Eigen::Map<const Eigen::Matrix<double, -1, -1>>(km.data(), pl.N, pl.N);
            }
      }

      //// (w_room: the op's scratch column of w's vars, made once before sampling, rows of the chunk; the sub-step's vars
      ////  made in place at its rows [off, off + sub_n), never an arena matrix each sub-step)
      static auto make_w_arg(const double* w_ptr, const long off, const long sub_n, stan::math::var* w_room) {
            if constexpr (w_is_var) {
                  //// stan::math::arena_matrix<Eigen::Matrix<stan::math::var, -1, 1>> wv(sub_n, 1);
                  //// for (long i = 0; i < sub_n; i++) new (&wv.coeffRef(i)) stan::math::var(w_ptr[off + i]);
                  //// return wv;
                  stan::math::var* const w_vars = w_room + off;
                  for (long i = 0; i < sub_n; i++) new (w_vars + i) stan::math::var(w_ptr[off + i]);
                  return Eigen::Map<Eigen::Matrix<stan::math::var, -1, 1>>(w_vars, sub_n, 1);
            } else {
                  (void)w_room;
                  return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(w_ptr + off, sub_n, 1);
            }
      }

      //// (y_room: the op's N scratch columns of y's vars, made once before sampling, read as one block of chunk rows x N;
      ////  the sub-step's sub_n x N vars made in place from its place off N, column-major as the arena matrix they replace)
      static auto make_y_arg(const payload& pl,
                             const double* const* y_ptrs,
                             const long row_start,
                             const long off,
                             const long sub_n,
                             stan::math::var* y_room) {
            if constexpr (y_is_var) {
                  //// stan::math::arena_matrix<Eigen::Matrix<stan::math::var, -1, -1>> yv(sub_n, pl.N);
                  Eigen::Map<Eigen::Matrix<stan::math::var, -1, -1>> yv(y_room + off * pl.N, sub_n, pl.N);
                  if (pl.y_col_bound) {
                        for (long c = 0; c < pl.N; c++) {
                              for (long i = 0; i < sub_n; i++) {
                                    new (&yv.coeffRef(i, c)) stan::math::var(y_ptrs[c][off + i]);
                              }
                        }
                  } else {
                        for (long c = 0; c < pl.N; c++) {
                              const stan::math::var* col_p = pl.y_var_ptr + c * pl.y_var_ld + row_start;
                              for (long i = 0; i < sub_n; i++) {
                                    new (&yv.coeffRef(i, c)) stan::math::var(col_p[i].val());
                              }
                        }
                  }
                  return yv;
            } else {
                  (void)y_room;
                  return Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>>(
                      pl.y_dbl_ptr + row_start, sub_n, pl.N, Eigen::OuterStride<>(pl.y_dbl_ld));
            }
      }

      static double forward(::nico::auto_chunking::operation& op, const long b, const long n) {
            namespace ac = ::nico::auto_chunking;
            payload* pl = nullptr;
            std::memcpy(&pl, op.call_object, sizeof(pl));
            const double* w_ptr = ac::column_of(op, 0, b, n, true);
            stan::math::var* const w_room
                = pl->w_vars_column >= 0 ? reinterpret_cast<stan::math::var*>(op.scratch.col(pl->w_vars_column).data()) : nullptr;
            stan::math::var* const y_room
                = pl->y_vars_column >= 0 ? reinterpret_cast<stan::math::var*>(op.scratch.col(pl->y_vars_column).data()) : nullptr;
            const double* y_ptrs[ac::max_operands]{};
            if constexpr (y_is_var) {
                  if (pl->y_col_bound) {
                        for (long c = 0; c < pl->N; c++) {
                              y_ptrs[c] = ac::column_of(op, 1 + static_cast<int>(c), b, n, true);
                        }
                  }
            }
            const bool need_grad_in_fwd = (!y_is_var || pl->y_col_bound);
            if (need_grad_in_fwd && pl->n_k_vars > 0) {
                  op.small_adjoints.head(pl->n_k_vars).setZero();
            }
            double total_val = 0.0;
            const long step = pl->sub_step;
            for (long off = 0; off < n; off += step) {
                  const long sub_n = std::min<long>(step, n - off);
                  const stan::math::nested_rev_autodiff nested;
                  auto y_a = make_y_arg(*pl, y_ptrs, b + off, off, sub_n, y_room);
                  auto k_a = make_k_arg(*pl);
                  auto w_a = make_w_arg(w_ptr, off, sub_n, w_room);
                  stan::math::var lp = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                        return pl->f(y_a, k_a, w_a);
                  });
                  total_val += lp.val();
                  if (need_grad_in_fwd) {
                        lp.grad();
                        if constexpr (w_is_var) {
                              for (long i = 0; i < sub_n; i++) op.scratch.coeffRef(off + i, 3) = w_a.coeff(i).adj();
                        }
                        if constexpr (y_is_var) {
                              for (long c = 0; c < pl->N; c++) {
                                    for (long i = 0; i < sub_n; i++) {
                                          op.scratch.coeffRef(off + i, 4 + c) = y_a.coeff(i, c).adj();
                                    }
                              }
                        }
                        if constexpr (k_is_var) {
                              const long nk = pl->N * pl->N;
                              for (long q = 0; q < nk; q++) {
                                    op.small_adjoints.coeffRef(q) += k_a.coeff(q).adj();
                              }
                        }
                  }
            }
            return total_val;
      }

      static void reverse(::nico::auto_chunking::operation& op, const long b, const long n, const double seed) {
            namespace ac = ::nico::auto_chunking;
            payload* pl = nullptr;
            std::memcpy(&pl, op.call_object, sizeof(pl));
            const bool grad_was_in_fwd = (!y_is_var || pl->y_col_bound);
            if (grad_was_in_fwd) {
                  if constexpr (w_is_var) {
                        if (ac::has_adjoints(op.operands[0])) {
                              ac::give(op, 0, b, n, seed, ac::column_t(op.scratch.col(3).data(), n));
                        }
                  }
                  if constexpr (y_is_var) {
                        for (long c = 0; c < pl->N; c++) {
                              ac::give(op, 1 + static_cast<int>(c), b, n, seed,
                                       ac::column_t(op.scratch.col(4 + c).data(), n));
                        }
                  }
                  if constexpr (k_is_var) {
                        for (int q = 0; q < pl->n_k_vars; q++) {
                              *(pl->k_adj_dsts[q]) += seed * op.small_adjoints.coeff(q);
                        }
                        for (int m = 0; m < pl->n_close; m++) pl->close_varis[m]->adj_ = 1.0;
                  }
                  return;
            }
            const double* w_ptr = ac::column_of(op, 0, b, n, true);
            stan::math::var* const w_room
                = pl->w_vars_column >= 0 ? reinterpret_cast<stan::math::var*>(op.scratch.col(pl->w_vars_column).data()) : nullptr;
            stan::math::var* const y_room
                = pl->y_vars_column >= 0 ? reinterpret_cast<stan::math::var*>(op.scratch.col(pl->y_vars_column).data()) : nullptr;
            const long step = pl->sub_step;
            for (long off = 0; off < n; off += step) {
                  const long sub_n = std::min<long>(step, n - off);
                  const stan::math::nested_rev_autodiff nested;
                  auto y_a = make_y_arg(*pl, nullptr, b + off, off, sub_n, y_room);
                  auto k_a = make_k_arg(*pl);
                  auto w_a = make_w_arg(w_ptr, off, sub_n, w_room);
                  stan::math::var lp = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                        return pl->f(y_a, k_a, w_a);
                  });
                  lp.grad();
                  if constexpr (w_is_var) {
                        for (long i = 0; i < sub_n; i++) op.scratch.coeffRef(off + i, 3) = w_a.coeff(i).adj();
                  }
                  if constexpr (y_is_var) {
                        for (long c = 0; c < pl->N; c++) {
                              const stan::math::var* col_p = pl->y_var_ptr + c * pl->y_var_ld + b + off;
                              for (long i = 0; i < sub_n; i++) {
                                    col_p[i].vi_->adj_ += seed * y_a.coeff(i, c).adj();
                              }
                        }
                  }
                  if constexpr (k_is_var) {
                        for (int q = 0; q < pl->n_k_vars; q++) {
                              *(pl->k_adj_dsts[q]) += seed * k_a.coeff(q).adj();
                        }
                  }
            }
            if constexpr (w_is_var) {
                  if (ac::has_adjoints(op.operands[0])) {
                        ac::give(op, 0, b, n, seed, ac::column_t(op.scratch.col(3).data(), n));
                  }
            }
            if constexpr (k_is_var) {
                  for (int m = 0; m < pl->n_close; m++) pl->close_varis[m]->adj_ = 1.0;
            }
      }
};

template <typename Plain, ::nico::chunked_var::call name, bool propto, typename F, typename Ty, typename Tk, typename Tw>
inline stan::math::var multi_gp_density_taken(const F& f, const Ty& y, const Tk& K_mat, const Tw& w) {
      namespace ac = ::nico::auto_chunking;
      using Closing = held_multi_gp_closing<F, Ty, Tk, Tw>;
      using Payload = typename Closing::payload;
      const long d = static_cast<long>(y.rows());
      const long N = static_cast<long>(y.cols());
      void* pmem = ac::bytes_on_the_arena(sizeof(Payload));
      Payload* pl = new (pmem) Payload{f};
      pl->d = d;
      pl->N = N;
      //// (cut SS1: the rows of each run of Stan's own body, y's d rows cut, from the calculator's bytes over a row's N
      ////  values and its weight, 16 bytes a value and its adjoint; the old 32 and 512 were a number of our own)
      pl->sub_step = ::nico::chunked_functions::rows_of_a_chunk_by_the_calculator(d, 16L * (N + 1L));
      aov_build_held_bridge(K_mat, pl->k_bridge);
      pl->n_close = aov_collect_bridge_close_varis(&pl->k_bridge, 1, pl->close_varis);
      if constexpr (Closing::k_is_var) {
            pl->n_k_vars = static_cast<int>(N * N);
            pl->k_adj_dsts = static_cast<double**>(
                ac::bytes_on_the_arena(static_cast<std::size_t>(pl->n_k_vars) * sizeof(double*)));
            long vidx = 0;
            aov_small_param_collector::collect_adj_dsts(K_mat, pl->k_bridge, pl->k_adj_dsts, vidx);
      }
      aov_copy_small_param_for_arena(K_mat, pl->k_bridge, pl->k_arena_ptr);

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
      op.multiplies_chunks = false;
      op.rows = nullptr;
      op.n_operands = 1;
      op.R = d;
      op.one_piece = false;
      op.whole = nullptr;
      op.part = nullptr;
      op.connected_closing = nullptr;
      (void)ac::bind_the_call_operand<name>(op.operands[0], w, 2);
      if constexpr (Closing::y_is_var) {
            const ::nico::auto_chunking::var_matrix_storage& sy
                = reinterpret_cast<const ::nico::auto_chunking::var_matrix_storage&>(y);
            if (sy.nico_in_columns() && !::nico::auto_chunking::is_gp_tagged_storage(sy)) {
                  pl->y_col_bound = true;
                  for (long c = 0; c < N; c++) {
                        const std::uintptr_t op_num = sy.nico_operation_of_the_column(c);
                        op.operands[1 + c] = ac::operand();
                        op.operands[1 + c].kind = ac::held_operation;
                        op.operands[1 + c].operation = static_cast<long>(op_num) - 1;
                        op.operands[1 + c].rows = d;
                        op.operands[1 + c].cols = 1;
                        op.operands[1 + c].leading = d;
                        ac::operation_is_shared(op_num);
                        ac::bind_a_read_of_the_nuisance_block(op.operands[1 + c]);
                  }
                  op.n_operands = 1 + static_cast<int>(N);
                  op.scratch_columns = 4 + static_cast<int>(N);
            } else {
                  pl->y_col_bound = false;
                  pl->y_var_ptr = y.data();
                  pl->y_var_ld = static_cast<long>(y.outerStride());
                  op.scratch_columns = 4;
            }
      } else {
            pl->y_col_bound = false;
            pl->y_dbl_ptr = y.data();
            pl->y_dbl_ld = static_cast<long>(y.outerStride());
            op.scratch_columns = 4;
      }
      //// (more columns of the scratch for the vars of w's and y's sub-steps, each the size of one number, made once
      ////  before sampling with the rest of the op's scratch: one for w, N for y, read as one block)
      if constexpr (Closing::w_is_var) {
            pl->w_vars_column = op.scratch_columns;
            op.scratch_columns += 1;
      }
      if constexpr (Closing::y_is_var) {
            pl->y_vars_column = op.scratch_columns;
            op.scratch_columns += static_cast<int>(N);
      }
      std::memcpy(op.call_object, &pl, sizeof(pl));
      op.forward_of_the_closing = &Closing::forward;
      op.reverse_of_the_closing = &Closing::reverse;
      ac::size_the_workspace(op, (!Closing::y_is_var || pl->y_col_bound) ? static_cast<long>(pl->n_k_vars) : 0L, 0);
      return ac::value_of_a_closing(k, 0.0);
}

//// Held-matrix scalar density and linear algebra bridge
template <::nico::chunked_var::call name>
inline constexpr bool is_held_matrix_density_call() {
      return name == ::nico::chunked_var::call::of_lkj_corr_lpdf
          || name == ::nico::chunked_var::call::of_wishart_lpdf
          || name == ::nico::chunked_var::call::of_inv_wishart_lpdf
          || name == ::nico::chunked_var::call::of_wishart_cholesky_lpdf
          || name == ::nico::chunked_var::call::of_inv_wishart_cholesky_lpdf
          || name == ::nico::chunked_var::call::of_multi_normal_lpdf
          || name == ::nico::chunked_var::call::of_multi_normal_cholesky_lpdf
          || name == ::nico::chunked_var::call::of_multi_normal_prec_lpdf
          || name == ::nico::chunked_var::call::of_multi_student_t_lpdf
          || name == ::nico::chunked_var::call::of_multi_student_t_cholesky_lpdf
          || name == ::nico::chunked_var::call::of_multi_gp_lpdf
          || name == ::nico::chunked_var::call::of_multi_gp_cholesky_lpdf
          || name == ::nico::chunked_var::call::of_gaussian_dlm_obs_lpdf
          || name == ::nico::chunked_var::call::of_lkj_cov_lpdf
          || name == ::nico::chunked_var::call::of_categorical_lpmf
          || name == ::nico::chunked_var::call::of_categorical_logit_lpmf
          || name == ::nico::chunked_var::call::of_categorical_logit_glm_lpmf
          || name == ::nico::chunked_var::call::of_ordered_logistic_lpmf
          || name == ::nico::chunked_var::call::of_ordered_probit_lpmf
          || name == ::nico::chunked_var::call::of_log_determinant
          || name == ::nico::chunked_var::call::of_log_determinant_spd
          || name == ::nico::chunked_var::call::of_determinant
          || name == ::nico::chunked_var::call::of_trace_quad_form
          || name == ::nico::chunked_var::call::of_trace_gen_quad_form
          || name == ::nico::chunked_var::call::of_quad_form
          || name == ::nico::chunked_var::call::of_quad_form_sym
          || name == ::nico::chunked_var::call::of_hmm_marginal;
}

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_held_matrix_density
    : std::integral_constant<bool, std::is_same<Plain, stan::math::var>::value
                                       && is_held_matrix_density_call<name>()
                                       && !(is_array_of_eigen_vec<std::decay_t<P>>::value || ...)
                                       && (is_plain_var_eigen<std::decay_t<P>>::value || ...)> {};

template <typename P>
inline bool held_hmd_param_ok(const P& p, long& total_vars, const bool cap_double = false) {
      //// (every size is held: no cap on the count of vars or numbers; the buffers are sized by the count)
      using D = std::decay_t<P>;
      (void)cap_double;
      if constexpr (stan::is_stan_scalar<D>::value) {
            if constexpr (stan::is_var<D>::value) total_vars += 1;
            return true;
      } else if constexpr (std::is_same<D, std::vector<int>>::value) {
            return true;
      } else if constexpr (stan::is_eigen<D>::value) {
            using S = typename D::Scalar;
            if constexpr (!std::is_same<S, double>::value && !std::is_same<S, stan::math::var>::value) {
                  return false;
            } else {
                  const long r = static_cast<long>(p.rows());
                  const long c = static_cast<long>(p.cols());
                  if (r <= 0 || c <= 0) return false;
                  if constexpr (std::is_same<S, stan::math::var>::value) {
                        if constexpr (is_plain_var_eigen<D>::value && D::RowsAtCompileTime == -1 && D::ColsAtCompileTime == -1) {
                              const auto& st = reinterpret_cast<const ::nico::auto_chunking::var_matrix_storage&>(p);
                              if (::nico::auto_chunking::is_gp_tagged_storage(st)) return false;
                        }
                        total_vars += r * c;
                        return true;
                  } else {
                        return true;
                  }
            }
      } else {
            return false;
      }
}

template <::nico::chunked_var::call name, typename P0, typename... Rest>
inline bool held_hmd_obs_are_cut(const P0& p0, const Rest&... rest) {
      namespace ac = ::nico::auto_chunking;
      using D0 = std::decay_t<P0>;
      if constexpr (std::is_same<D0, std::vector<int>>::value) {
            if (ac::rows_are_cut(static_cast<long>(p0.size()))) return true;
      }
      if constexpr ((name == ::nico::chunked_var::call::of_ordered_logistic_lpmf || name == ::nico::chunked_var::call::of_ordered_probit_lpmf)
                    && sizeof...(Rest) >= 1) {
            auto check_lam = [](const auto& lam, const auto&...) -> bool {
                  using DL = std::decay_t<decltype(lam)>;
                  if constexpr (stan::is_eigen<DL>::value) {
                        return ac::rows_are_cut(static_cast<long>(lam.size()));
                  }
                  return false;
            };
            if (check_lam(rest...)) return true;
      }
      return false;
}

//// (cut HL1: the calls of the two held routes below that have no chunked route of their own in functions/; a call of
////  any other name whose argument is too big for Stan's whole body is handed on to its own route, whose gate stops by
////  name where it cannot read the argument by chunks)
template <::nico::chunked_var::call name>
inline constexpr bool held_call_has_no_chunked_route() {
      return name == ::nico::chunked_var::call::of_gaussian_dlm_obs_lpdf
          || name == ::nico::chunked_var::call::of_mdivide_left
          || name == ::nico::chunked_var::call::of_categorical_logit_glm_lpmf
          || name == ::nico::chunked_var::call::of_wishart_lpdf
          || name == ::nico::chunked_var::call::of_mdivide_right
          || name == ::nico::chunked_var::call::of_matrix_exp
          || name == ::nico::chunked_var::call::of_matrix_exp_multiply
          || name == ::nico::chunked_var::call::of_scale_matrix_exp_multiply
          //// (cut HL2: of_crossprod goes, its own route since CR1, prim/fun/crossprod.hpp, then tcrossprod's)
          || name == ::nico::chunked_var::call::of_hmm_hidden_state_prob;
}
//// (cut HL1: the elements of one argument, every container counted, numbers and integers included: an Eigen object's
////  size, a std::vector's size, an array of vectors the sum of its vectors' sizes; a scalar 0)
template <typename P>
inline long held_call_elements_of(const P& p) {
      using D = std::decay_t<P>;
      if constexpr (stan::is_eigen<D>::value) {
            return static_cast<long>(p.size());
      } else if constexpr (stan::is_std_vector<D>::value) {
            //// (cut HL1 b: an array of Eigen objects or of arrays counts every level, each element by this same count)
            if constexpr (stan::is_eigen<typename D::value_type>::value || stan::is_std_vector<typename D::value_type>::value) {
                  long total = 0;
                  for (const auto& e : p) total += held_call_elements_of(e);
                  return total;
            } else {
                  return static_cast<long>(p.size());
            }
      } else {
            return 0L;
      }
}
//// (cut HL1: true when an argument holds min(49, chunk_size) elements or more, so the held route says no and the call
////  goes on to its own chunked route; for a name with none, the stop by name in front of Stan's whole body)
template <::nico::chunked_var::call name, typename... P>
inline bool held_call_is_handed_on(const P&... p) {
      long most = 0;
      ((most = std::max(most, held_call_elements_of(p))), ...);
      if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(most)) return false;
      if constexpr (held_call_has_no_chunked_route<name>()) {
            ::nico::auto_chunking::never_run_unchunked(::nico::chunked_var::names_of_the_calls[static_cast<int>(name)], most);
      }
      return true;
}
template <::nico::chunked_var::call name, typename... P>
inline bool held_matrix_density_is_taken(const P&... p) {
      namespace ac = ::nico::auto_chunking;
      if (!ac::chunking_is_on() || ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) {
            return false;
      }
      if constexpr (name == ::nico::chunked_var::call::of_trace_quad_form) {
            if constexpr (call_is_held_trace_quad_form<stan::math::var, name, P...>::value) {
                  if (held_trace_quad_form_is_taken(p...)) return false;
            }
      }
      if constexpr ((name == ::nico::chunked_var::call::of_categorical_lpmf || name == ::nico::chunked_var::call::of_categorical_logit_lpmf
                     || name == ::nico::chunked_var::call::of_ordered_logistic_lpmf || name == ::nico::chunked_var::call::of_ordered_probit_lpmf)
                    && sizeof...(P) >= 2) {
            if (held_hmd_obs_are_cut<name>(p...)) return false;
      }
      if (!(aov_is_held_var_eigen(p) || ...)) return false;
      //// (cut HL1: an argument too big for Stan's whole body: on to its own route, or the stop by name)
      if (held_call_is_handed_on<name>(p...)) return false;
      long total_vars = 0;
      return (held_hmd_param_ok(p, total_vars, false) && ...) && total_vars > 0;
}

template <typename F, typename... P, std::size_t... J>
inline double held_hmd_eval_impl(const F& f,
                                   const aov_held_param_bridge* bridges,
                                   const std::tuple<const P&...>& p_refs,
                                   double* grads_out,
                                   const std::index_sequence<J...>&) {
      const ::nico::auto_chunking::inside_the_engine guard;
      const stan::math::nested_rev_autodiff nested;
      auto arguments = std::make_tuple(
          aov_small_param_collector::make_nested_param(std::get<J>(p_refs), bridges[J])...);
      stan::math::var lp = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
            return ::nico::auto_chunking::nico_apply_unwrapped(f, arguments);
      });
      lp.grad();
      aov_small_param_collector::add_tuple_adjs<P...>(arguments, grads_out, std::index_sequence_for<P...>{});
      return lp.val();
}

template <typename Plain, ::nico::chunked_var::call name, bool propto, typename F, typename... P>
inline stan::math::var held_matrix_density_taken(const F& f, const P&... p) {
      namespace ac = ::nico::auto_chunking;
      long total_vars = 0;
      (void)(held_hmd_param_ok(p, total_vars) && ...);
      aov_held_param_bridge bridges[sizeof...(P)]{};
      {
            int bi = 0;
            ((aov_build_held_bridge(p, bridges[bi]), ++bi), ...);
      }
      stan::math::vari** all_close_varis = nullptr;
      const int n_all_close = aov_collect_bridge_close_varis(bridges, static_cast<int>(sizeof...(P)), all_close_varis);
      double** adj_dsts = ac::pointers_kept_for_a_read<double*>(total_vars);
      double* grads = ac::numbers_kept_for_a_read(total_vars);
      std::memset(grads, 0, static_cast<std::size_t>(total_vars) * sizeof(double));
      {
            long vidx = 0;
            int ci = 0;
            ((aov_small_param_collector::collect_adj_dsts(p, bridges[ci], adj_dsts, vidx), ++ci), ...);
      }
      auto p_refs = std::forward_as_tuple(p...);
      const double val = held_hmd_eval_impl<F, P...>(
          f, bridges, p_refs, grads, std::index_sequence_for<P...>{});
      return stan::math::var(
          new aov_small_vars_vari(val, adj_dsts, grads, total_vars, all_close_varis, n_all_close));
}

//// Held-matrix linear algebra bridge (non-GP cholesky_decompose and matrix decompositions)
template <::nico::chunked_var::call name>
inline constexpr bool is_held_matrix_linalg_call() {
      return name == ::nico::chunked_var::call::of_cholesky_decompose
          || name == ::nico::chunked_var::call::of_chol2inv
          || name == ::nico::chunked_var::call::of_inverse
          || name == ::nico::chunked_var::call::of_inverse_spd
          || name == ::nico::chunked_var::call::of_generalized_inverse
          || name == ::nico::chunked_var::call::of_mdivide_left
          || name == ::nico::chunked_var::call::of_mdivide_left_spd
          || name == ::nico::chunked_var::call::of_mdivide_left_tri_low
          || name == ::nico::chunked_var::call::of_mdivide_right
          || name == ::nico::chunked_var::call::of_mdivide_right_spd
          || name == ::nico::chunked_var::call::of_mdivide_right_tri_low
          || name == ::nico::chunked_var::call::of_multiply_lower_tri_self_transpose
          || name == ::nico::chunked_var::call::of_quad_form
          || name == ::nico::chunked_var::call::of_quad_form_sym
          || name == ::nico::chunked_var::call::of_quad_form_diag
          || name == ::nico::chunked_var::call::of_eigenvalues_sym
          || name == ::nico::chunked_var::call::of_eigenvectors_sym
          || name == ::nico::chunked_var::call::of_singular_values
          || name == ::nico::chunked_var::call::of_svd_U
          || name == ::nico::chunked_var::call::of_svd_V
          || name == ::nico::chunked_var::call::of_matrix_exp
          || name == ::nico::chunked_var::call::of_matrix_exp_multiply
          || name == ::nico::chunked_var::call::of_scale_matrix_exp_multiply
          || name == ::nico::chunked_var::call::of_matrix_power
          || name == ::nico::chunked_var::call::of_qr_Q
          || name == ::nico::chunked_var::call::of_qr_R
          || name == ::nico::chunked_var::call::of_qr_thin_Q
          || name == ::nico::chunked_var::call::of_qr_thin_R
          || name == ::nico::chunked_var::call::of_symmetrize_from_lower_tri
          //// (cut HL2 b: of_crossprod goes here too, as at :3636: its own route, prim/fun/crossprod.hpp, then
          ////  tcrossprod's of the Transpose, which this bridge never takes)
          || name == ::nico::chunked_var::call::of_tcrossprod
          || name == ::nico::chunked_var::call::of_csr_matrix_times_vector
          || name == ::nico::chunked_var::call::of_csr_to_dense_matrix
          || name == ::nico::chunked_var::call::of_csr_extract_w
          || name == ::nico::chunked_var::call::of_diag_matrix
          || name == ::nico::chunked_var::call::of_hmm_hidden_state_prob;
}

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_held_matrix_linalg
    : std::integral_constant<bool,
          (std::is_same<Plain, ::nico::auto_chunking::var_matrix>::value
           || std::is_same<Plain, ::nico::auto_chunking::var_vector>::value
           || std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value
           || (name == ::nico::chunked_var::call::of_hmm_hidden_state_prob
               && std::is_same<Plain, Eigen::Matrix<double, -1, -1>>::value))
              && is_held_matrix_linalg_call<name>()
              && (is_plain_var_eigen<std::decay_t<P>>::value || ...)> {};

struct held_arg_snap {
      long rows = 0;
      long cols = 0;
      long ival = 0;
      double sval = 0.0;
      const double* vals = nullptr;
      const int* ivals = nullptr;
      long ilen = 0;
      //// (the room of the arg's nested vars, rows x cols, taken once with the snapshot (numbers_kept_for_a_read))
      stan::math::var* vars_room = nullptr;
};

template <typename P>
inline void held_fill_arg_snap(const P& p,
                                 const aov_held_param_bridge& br,
                                 held_arg_snap& snap) {
      namespace ac = ::nico::auto_chunking;
      using D = std::decay_t<P>;
      if constexpr (std::is_integral<D>::value) {
            snap.ival = static_cast<long>(p);
      } else if constexpr (std::is_same<D, stan::math::var>::value) {
            snap.sval = p.val();
      } else if constexpr (std::is_floating_point<D>::value) {
            snap.sval = static_cast<double>(p);
      } else if constexpr (std::is_same<D, std::vector<int>>::value) {
            snap.ilen = static_cast<long>(p.size());
            if (snap.ilen > 0) {
                  int* dst = ac::integers_kept_for_a_read(snap.ilen);
                  std::memcpy(dst, p.data(), static_cast<std::size_t>(snap.ilen) * sizeof(int));
                  snap.ivals = dst;
            }
      } else if constexpr (stan::is_eigen<D>::value) {
            snap.rows = static_cast<long>(p.rows());
            snap.cols = static_cast<long>(p.cols());
            if constexpr (std::is_same<typename D::Scalar, stan::math::var>::value) {
                  //// (the room of the arg's nested vars, taken once here, before the replay)
                  const long n_vars = snap.rows * snap.cols;
                  if (n_vars > 0) snap.vars_room = reinterpret_cast<stan::math::var*>(ac::numbers_kept_for_a_read(n_vars));
            }
            if (br.active) {
                  snap.vals = br.vals;
            } else {
                  const long n = snap.rows * snap.cols;
                  double* dst = ac::numbers_kept_for_a_read(n);
                  for (long c = 0; c < snap.cols; c++) {
                        for (long r = 0; r < snap.rows; r++) {
                              dst[r + c * snap.rows] = stan::math::value_of(p.coeff(r, c));
                        }
                  }
                  snap.vals = dst;
            }
      }
}

template <typename P>
inline auto held_make_nested_arg(const held_arg_snap& snap) {
      using D = std::decay_t<P>;
      if constexpr (std::is_integral<D>::value) {
            return static_cast<D>(snap.ival);
      } else if constexpr (std::is_same<D, stan::math::var>::value) {
            return stan::math::var(snap.sval);
      } else if constexpr (std::is_floating_point<D>::value) {
            return static_cast<D>(snap.sval);
      } else if constexpr (std::is_same<D, std::vector<int>>::value) {
            namespace ac = ::nico::auto_chunking;
            void* mem = stan::math::ChainableStack::instance_->memalloc_.alloc(
                sizeof(ac::range_of_an_array<int>));
            const std::vector<int>& view
                = *new (mem) ac::range_of_an_array<int>(
                    snap.ivals, static_cast<std::size_t>(snap.ilen));
            return std::cref(view);
      } else if constexpr (stan::is_eigen<D>::value) {
            constexpr int RC = (D::RowsAtCompileTime == 1) ? 1 : -1;
            constexpr int CC = (D::ColsAtCompileTime == 1) ? 1 : -1;
            if constexpr (std::is_same<typename D::Scalar, stan::math::var>::value) {
                  //// stan::math::arena_matrix<Eigen::Matrix<stan::math::var, RC, CC>> m(snap.rows, snap.cols);
                  if (snap.vars_room == nullptr && snap.rows * snap.cols > 0) {
                        throw std::domain_error("held_make_nested_arg: the room of the nested vars was never taken");
                  }
                  Eigen::Map<Eigen::Matrix<stan::math::var, RC, CC>> m(snap.vars_room, snap.rows, snap.cols);
                  for (long c = 0; c < snap.cols; c++) {
                        for (long r = 0; r < snap.rows; r++) {
                              new (snap.vars_room + r + c * snap.rows) stan::math::var(snap.vals[r + c * snap.rows]);
                        }
                  }
                  return m;
            } else {
                  return Eigen::Map<const Eigen::Matrix<double, RC, CC>>(snap.vals, snap.rows, snap.cols);
            }
      } else {
            return 0.0;
      }
}

template <typename P, typename Arg>
inline void held_accum_one_arg_adj(const Arg& arg, double* const* adj_dsts, long& vidx) {
      using D = std::decay_t<P>;
      if constexpr (std::is_same<D, stan::math::var>::value) {
            *(adj_dsts[vidx++]) += arg.adj();
      } else if constexpr (stan::is_eigen<D>::value) {
            if constexpr (std::is_same<typename D::Scalar, stan::math::var>::value) {
                  const long R = static_cast<long>(arg.rows());
                  const long C = static_cast<long>(arg.cols());
                  for (long c = 0; c < C; c++) {
                        for (long r = 0; r < R; r++) {
                              *(adj_dsts[vidx++]) += arg.coeff(r, c).adj();
                        }
                  }
            }
      }
}

template <typename F, typename... P>
class held_linalg_replay_vari final : public stan::math::vari {
      F f_;
      const held_arg_snap* snaps_;
      double* const* adj_dsts_;
      stan::math::vari* const* close_varis_;
      int n_close_;
      const double* out_adjs_;
      long out_R_;
      long out_C_;

      template <std::size_t... J>
      auto make_args(const std::index_sequence<J...>&) const {
            return std::make_tuple(held_make_nested_arg<P>(snaps_[J])...);
      }

      template <typename Tup, std::size_t... J>
      void accum_tuple_adjs(const Tup& args, long& vidx, const std::index_sequence<J...>&) const {
            (held_accum_one_arg_adj<P>(std::get<J>(args), adj_dsts_, vidx), ...);
      }

 public:
      held_linalg_replay_vari(const F& f,
                                const held_arg_snap* snaps,
                                double* const* adj_dsts,
                                stan::math::vari* const* close_varis,
                                const int n_close,
                                const double* out_adjs,
                                const long out_R,
                                const long out_C) noexcept
          : stan::math::vari(0.0),
            f_(f),
            snaps_(snaps),
            adj_dsts_(adj_dsts),
            close_varis_(close_varis),
            n_close_(n_close),
            out_adjs_(out_adjs),
            out_R_(out_R),
            out_C_(out_C) {}

      void chain() final {
            const long n_out = out_R_ * out_C_;
#if 0
            //// (out of the build by cut ZS4: a reverse skipped when every output adjoint is 0; stock skips none)
            bool any_nz = false;
            for (long i = 0; i < n_out; i++) {
                  if (out_adjs_[i] != 0.0) {
                        any_nz = true;
                        break;
                  }
            }
            if (!any_nz) return;
#endif
            //// (cut PR1: in a loop chunk's probe pass it sets closing adjoints to 1 and runs a nested reverse, which the
            ////  undo cannot mirror)
            if (__builtin_expect(::nico::auto_chunking::off_tls_aux().c09_probe_pass_of_the_evaluation
                                     == ::nico::auto_chunking::state_of_this_thread().evaluations, 0)) {
                  ::nico::auto_chunking::off_tls_aux().c09_probe_reached_an_unmirrored_site = true;
            }
            //// (cut SA1: in a loop chunk's seeded pass its nested reverse would add outside the nodes the pass sets back,
            ////  and the closings it sets to 1 would run on the pass)
            if (__builtin_expect(::nico::auto_chunking::off_tls_aux().c09_seeded_pass_of_the_evaluation
                                     == ::nico::auto_chunking::state_of_this_thread().evaluations, 0)) {
                  ::nico::auto_chunking::never_run_unchunked("a loop chunk's seeded pass runs held_linalg_replay_vari", n_out);
            }
            const ::nico::auto_chunking::inside_the_engine guard;
            const stan::math::nested_rev_autodiff nested;
            auto args = make_args(std::index_sequence_for<P...>{});
            auto y_nested = ::nico::chunked_var::stans_own_body([&]() {
                  return ::nico::auto_chunking::nico_apply_unwrapped(f_, args);
            });
            for (long c = 0; c < out_C_; c++) {
                  for (long r = 0; r < out_R_; r++) {
                        const double a = out_adjs_[r + c * out_R_];
                        if (a != 0.0) {
                              y_nested.coeff(r, c).vi_->adj_ += a;
                        }
                  }
            }
            stan::math::grad();
            long vidx = 0;
            accum_tuple_adjs(args, vidx, std::index_sequence_for<P...>{});
            for (int m = 0; m < n_close_; m++) {
                  close_varis_[m]->adj_ = 1.0;
            }
      }
};

template <::nico::chunked_var::call name, typename... P>
inline bool held_linalg_dims_ok(const P&... p) {
      if constexpr (name == ::nico::chunked_var::call::of_csr_matrix_times_vector && sizeof...(P) >= 2) {
            auto check = [](const auto& m, const auto&...) -> bool {
                  using DM = std::decay_t<decltype(m)>;
                  if constexpr (std::is_integral<DM>::value) {
                        const long mv = static_cast<long>(m);
                        //// (every size is held: its buffers come from numbers_kept_for_a_read, the storage
                        ////  made once at min(49, chunk_size) elements or more)
                        return mv > 0;
                  }
                  return false;
            };
            return check(p...);
      } else if constexpr (name == ::nico::chunked_var::call::of_csr_to_dense_matrix && sizeof...(P) >= 2) {
            auto check = [](const auto& m, const auto& n, const auto&...) -> bool {
                  using DM = std::decay_t<decltype(m)>;
                  using DN = std::decay_t<decltype(n)>;
                  if constexpr (std::is_integral<DM>::value && std::is_integral<DN>::value) {
                        const long mv = static_cast<long>(m);
                        const long nv = static_cast<long>(n);
                        return mv > 0 && nv > 0;
                  }
                  return false;
            };
            return check(p...);
      } else if constexpr (name == ::nico::chunked_var::call::of_diag_matrix && sizeof...(P) == 1) {
            auto check = [](const auto& v) -> bool {
                  using DV = std::decay_t<decltype(v)>;
                  if constexpr (stan::is_eigen<DV>::value) {
                        const long k = static_cast<long>(v.size());
                        return k > 0;
                  }
                  return false;
            };
            return check(p...);
      } else {
            return true;
      }
}

template <::nico::chunked_var::call name, typename... P>
inline bool held_matrix_linalg_is_taken(const P&... p) {
      namespace ac = ::nico::auto_chunking;
      if (!ac::chunking_is_on() || ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) {
            return false;
      }
      if (!held_linalg_dims_ok<name>(p...)) return false;
      if (!(aov_is_held_var_eigen(p) || ...)) return false;
      //// (cut HL1: an argument too big for Stan's whole body: on to its own route, or the stop by name)
      if (held_call_is_handed_on<name>(p...)) return false;
      long total_vars = 0;
      return (held_hmd_param_ok(p, total_vars, true) && ...) && total_vars > 0;
}

template <typename P>
inline long held_arg_max_dim(const P& p) {
      using D = std::decay_t<P>;
      if constexpr (stan::is_eigen<D>::value) {
            return std::max<long>(static_cast<long>(p.rows()), static_cast<long>(p.cols()));
      } else if constexpr (std::is_integral<D>::value) {
            return std::max<long>(1L, static_cast<long>(p));
      } else if constexpr (std::is_same<D, std::vector<int>>::value) {
            return std::max<long>(1L, static_cast<long>(p.size()));
      } else {
            return 1L;
      }
}

template <typename Plain, ::nico::chunked_var::call name, bool propto, typename F, typename... P, std::size_t... J>
inline Plain held_matrix_linalg_taken_impl(const F& f,
                                           const std::index_sequence<J...>&,
                                           const P&... p) {
      namespace ac = ::nico::auto_chunking;
      long total_vars = 0;
      (void)(held_hmd_param_ok(p, total_vars) && ...);
      aov_held_param_bridge bridges[sizeof...(P)]{};
      {
            int bi = 0;
            ((aov_build_held_bridge(p, bridges[bi]), ++bi), ...);
      }
      if constexpr (std::is_same<Plain, Eigen::Matrix<double, -1, -1>>::value) {
            held_arg_snap* snaps = static_cast<held_arg_snap*>(
                ac::bytes_on_the_arena(sizeof...(P) * sizeof(held_arg_snap)));
            {
                  int ci = 0;
                  ((new (&snaps[ci]) held_arg_snap{},
                    held_fill_arg_snap(p, bridges[ci], snaps[ci]),
                    ++ci), ...);
            }
            const ac::inside_the_engine guard;
            const stan::math::nested_rev_autodiff nested;
            auto args = std::make_tuple(held_make_nested_arg<P>(snaps[J])...);
            return Plain(::nico::chunked_var::stans_own_body([&]() {
                  return ::nico::auto_chunking::nico_apply_unwrapped(f, args);
            }));
      } else {
      stan::math::vari** all_close_varis = nullptr;
      const int n_all_close = aov_collect_bridge_close_varis(
          bridges, static_cast<int>(sizeof...(P)), all_close_varis);
      double** adj_dsts = ac::pointers_kept_for_a_read<double*>(total_vars);
      held_arg_snap* snaps = static_cast<held_arg_snap*>(
          ac::bytes_on_the_arena(sizeof...(P) * sizeof(held_arg_snap)));
      {
            long vidx = 0;
            int ci = 0;
            ((aov_small_param_collector::collect_adj_dsts(p, bridges[ci], adj_dsts, vidx),
              new (&snaps[ci]) held_arg_snap{},
              held_fill_arg_snap(p, bridges[ci], snaps[ci]),
              ++ci), ...);
      }
      long max_dim = 1;
      ((max_dim = std::max<long>(max_dim, held_arg_max_dim(p))), ...);
      const long cap = (std::is_same<Plain, ac::var_matrix>::value || name == ::nico::chunked_var::call::of_csr_extract_w)
          ? max_dim * max_dim
          : max_dim;
      double* out_vals = ac::numbers_kept_for_a_read(cap);
      double* out_adjs = ac::numbers_kept_for_a_read(cap);
      std::memset(
          out_adjs,
          0,
          static_cast<std::size_t>(cap) * sizeof(double));
      (void)new ac::arena_adjoints_zero_vari(
          out_adjs,
          cap);
      long out_R = 0;
      long out_C = 0;
      {
            const ac::inside_the_engine guard;
            const stan::math::nested_rev_autodiff nested;
            auto args = std::make_tuple(held_make_nested_arg<P>(snaps[J])...);
            auto y_nested = ::nico::chunked_var::stans_own_body([&]() {
                  return ::nico::auto_chunking::nico_apply_unwrapped(f, args);
            });
            out_R = static_cast<long>(y_nested.rows());
            out_C = static_cast<long>(y_nested.cols());
            const long n_out = out_R * out_C;
            if (n_out > cap) {
                  throw std::logic_error("auto-chunking: held matrix linalg output exceeded arena cap");
            }
            for (long c = 0; c < out_C; c++) {
                  for (long r = 0; r < out_R; r++) {
                        out_vals[r + c * out_R] = y_nested.coeff(r, c).val();
                  }
            }
      }
      Plain result;
      if (out_R == 0 || out_C == 0) {
            result.resize(out_R, out_C);
            return result;
      }
      (void)(new held_linalg_replay_vari<F, P...>(
          f, snaps, adj_dsts, all_close_varis, n_all_close, out_adjs, out_R, out_C));
      if constexpr (std::is_same<Plain, ac::var_matrix>::value) {
            auto& st = reinterpret_cast<ac::var_matrix_storage&>(result);
            if (ac::rows_are_cut(out_R) && (!ac::rows_are_cut(out_C) || out_R >= out_C)) {
                  st.nico_wait(out_R, out_C);
                  for (long c = 0; c < out_C; c++) {
                        st.nico_hold_the_column(
                            c, ac::hold_an_arena_column_with_adjoints(
                                   out_vals + c * out_R, out_adjs + c * out_R, out_R, 1));
                  }
                  return result;
            }
            if (ac::rows_are_cut(out_C)) {
                  st.nico_wait_in_rows(out_R, out_C);
                  for (long r = 0; r < out_R; r++) {
                        st.nico_hold_the_row(
                            r, ac::hold_an_arena_column_with_adjoints(
                                   out_vals + r, out_adjs + r, out_C, out_R));
                  }
                  return result;
            }
      } else if constexpr (std::is_same<Plain, ac::var_vector>::value) {
            if (ac::rows_are_cut(out_R)) {
                  ac::storage_of(result).nico_hold(
                      ac::hold_an_arena_column_with_adjoints(out_vals, out_adjs, out_R, 1), out_R);
                  return result;
            }
      } else if constexpr (std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            if (ac::rows_are_cut(out_C)) {
                  ac::operand out_op;
                  out_op.kind = ac::held_operation;
                  out_op.operation = static_cast<long>(
                      ac::hold_an_arena_column_with_adjoints(out_vals, out_adjs, out_C, 1)) - 1;
                  out_op.rows = out_C;
                  out_op.leading = out_C;
                  ac::hold_a_vector(result, out_op, out_C);
                  return result;
            }
      }
      //// (cut R0A: neither axis cut does not make the result small: its total out_R out_C is the rule's count; a matrix
      ////  of min(49, chunk_size) elements or more that no axis can hold as columns stops by name, never made whole.
      ////  R0A b: the stop names the call; the route is a held linear-algebra result whose axes are each below the
      ////  chunk but whose total is not)
      if (ac::bigger_than_min_of_50_and_chunk_size(out_R * out_C)) {
            ac::never_run_unchunked(::nico::chunked_var::names_of_the_calls[static_cast<int>(name)], out_R * out_C);
      }
      result.resize(out_R, out_C);
      for (long c = 0; c < out_C; c++) {
            for (long r = 0; r < out_R; r++) {
                  const long idx = r + c * out_R;
                  result.coeffRef(r, c) = stan::math::var(
                      new ac::nuisance_row_vari(out_vals[idx], out_adjs + idx));
            }
      }
      return result;
      }
}

template <typename Plain, ::nico::chunked_var::call name, bool propto, typename F, typename... P>
inline Plain held_matrix_linalg_taken(const F& f, const P&... p) {
      return held_matrix_linalg_taken_impl<Plain, name, propto>(
          f, std::index_sequence_for<P...>{}, p...);
}
inline bool every_call_runs_in_chunks() {

      return ::nico::auto_chunking::chunking_is_on();

}


