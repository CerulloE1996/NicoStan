#ifndef STAN_MATH_REV_FUN_SQUARED_DISTANCE_HPP
#define STAN_MATH_REV_FUN_SQUARED_DISTANCE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/squared_distance_declared.hpp>
#include <type_traits>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/value_of_rec.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/squared_distance.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/subtract.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/rev/fun/dot_self.hpp>
#endif
#include <vector>

namespace stan {
namespace math {

/**
 * Returns the squared distance.
 */
inline var squared_distance(const var& a, const var& b) {
  check_finite("squared_distance", "a", a);
  check_finite("squared_distance", "b", b);
#ifdef NICOSTAN_AUTO_CHUNKING
  const double d_val = a.val() - b.val();
  return make_callback_vari(d_val * d_val,
                            [a, b, d_val](const auto& vi) mutable {
                              const double g = vi.adj_ * (2.0 * d_val);
                              a.adj() += g;
                              b.adj() -= g;
                            });
#else
  return make_callback_vari(std::pow(a.val() - b.val(), 2),
                            [a, b](const auto& vi) mutable {
                              const double diff = 2.0 * (a.val() - b.val());
                              a.adj() += vi.adj_ * diff;
                              b.adj() -= vi.adj_ * diff;
                            });
#endif
}

/**
 * Returns the squared distance.
 */
inline var squared_distance(const var& a, double b) {
  check_finite("squared_distance", "a", a);
  check_finite("squared_distance", "b", b);
#ifdef NICOSTAN_AUTO_CHUNKING
  const double d_val = a.val() - b;
  return make_callback_vari(d_val * d_val,
                            [a, d_val](const auto& vi) mutable {
                              a.adj() += vi.adj_ * (2.0 * d_val);
                            });
#else
  return make_callback_vari(std::pow(a.val() - b, 2),
                            [a, b](const auto& vi) mutable {
                              a.adj() += vi.adj_ * 2.0 * (a.val() - b);
                            });
#endif
}

/**
 * Returns the squared distance.
 */
inline var squared_distance(double a, const var& b) {
  return squared_distance(b, a);
}

namespace internal {

class squared_distance_vv_vari : public vari {
 protected:
  vari** v1_;
  vari** v2_;
  size_t length_;

 public:
  template <
      typename EigVecVar1, typename EigVecVar2,
      require_all_eigen_vector_vt<is_var, EigVecVar1, EigVecVar2>* = nullptr>
  squared_distance_vv_vari(const EigVecVar1& v1, const EigVecVar2& v2)
      : vari((as_column_vector_or_scalar(v1).val()
              - as_column_vector_or_scalar(v2).val())
                 .squaredNorm()),
        length_(v1.size()) {
    v1_ = reinterpret_cast<vari**>(
        ChainableStack::instance_->memalloc_.alloc(length_ * sizeof(vari*)));
    v2_ = reinterpret_cast<vari**>(
        ChainableStack::instance_->memalloc_.alloc(length_ * sizeof(vari*)));
    Eigen::Map<vector_vi>(v1_, length_) = v1.vi();
    Eigen::Map<vector_vi>(v2_, length_) = v2.vi();
  }

  virtual void chain() {
    //// (the old reverse of a fixed width of 32 removed 25 Nov: Stan's own body below; the file before the edit:
    ////  fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
    Eigen::Map<vector_vi> v1_map(v1_, length_);
    Eigen::Map<vector_vi> v2_map(v2_, length_);
    vector_d di = 2 * adj_ * (v1_map.val() - v2_map.val());
    v1_map.adj() += di;
    v2_map.adj() -= di;
  }
};

class squared_distance_vd_vari : public vari {
 protected:
  vari** v1_;
  double* v2_;
  size_t length_;

 public:
  template <typename EigVecVar, typename EigVecArith,
            require_eigen_vector_vt<is_var, EigVecVar>* = nullptr,
            require_eigen_vector_vt<std::is_arithmetic, EigVecArith>* = nullptr>
  squared_distance_vd_vari(const EigVecVar& v1, const EigVecArith& v2)
      : vari((as_column_vector_or_scalar(v1).val()
              - as_column_vector_or_scalar(v2))
                 .squaredNorm()),
        length_(v1.size()) {
    v1_ = reinterpret_cast<vari**>(
        ChainableStack::instance_->memalloc_.alloc(length_ * sizeof(vari*)));
    v2_ = reinterpret_cast<double*>(
        ChainableStack::instance_->memalloc_.alloc(length_ * sizeof(double)));
    Eigen::Map<vector_vi>(v1_, length_) = v1.vi();
    Eigen::Map<vector_d>(v2_, length_) = v2;
  }

  virtual void chain() {
    //// (the old reverse of a fixed width of 32 removed 25 Nov: Stan's own body below; the file before the edit:
    ////  fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
    Eigen::Map<vector_vi> v1_map(v1_, length_);
    v1_map.adj()
        += 2 * adj_ * (v1_map.val() - Eigen::Map<vector_d>(v2_, length_));
  }
};
}  // namespace internal

template <
    typename EigVecVar1, typename EigVecVar2,
    require_all_eigen_vector_vt<is_var, EigVecVar1, EigVecVar2>* = nullptr>
inline var squared_distance(const EigVecVar1& v1, const EigVecVar2& v2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 068, 25 Nov: two columns of vars chunk by chunk, functions/squared_distance.hpp, Stan's own maths per chunk)
  if constexpr (std::is_same<std::decay_t<EigVecVar1>, plain_type_t<EigVecVar1>>::value
                && std::is_same<std::decay_t<EigVecVar2>, plain_type_t<EigVecVar2>>::value
                //// (cut RW5: a row of vars too, read through OP1's held-row tests)
                && stan::is_eigen_vector<EigVecVar1>::value && stan::is_eigen_vector<EigVecVar2>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(v1.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(v1)
        && ::nico::chunked_functions::rows_are_read_by_chunks(v2)) {
      return ::nico::chunked_functions::squared_distance_by_chunks(v1, v2);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> stan::math::var {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("squared_distance", static_cast<long>(v1.size()));
#endif

  //// (no fallback, his rules B03 / G04, 25 Nov: the old reverse of a fixed width of 32 is gone; what reaches Stan's
  ////  own body bigger than min(50, chunk_size) stops with the error naming it, until the chunked route of its owner,
  ////  Autochunking #3, takes it)
#ifdef NICOSTAN_AUTO_CHUNKING
  ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
      "auto-chunking: squared_distance of vectors no route takes, bigger than min(50, chunk_size), cannot run by "
      "chunks yet", static_cast<long>(v1.size() + v2.size()));
#endif
  check_matching_sizes("squared_distance", "v1", v1, "v2", v2);
  return {new internal::squared_distance_vv_vari(to_ref(v1), to_ref(v2))};

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v1), decltype(v2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_squared_distance>(v1, v2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_squared_distance, false>(
          [](const auto&... nico_a) { return squared_distance(nico_a...); }, v1, v2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v1), decltype(v2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return squared_distance(nico_a...); }(v1, v2));
    } else {
      if constexpr ((std::is_same<std::decay_t<decltype(v1)>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                     || std::is_same<std::decay_t<decltype(v1)>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                     || std::is_same<std::decay_t<decltype(v1)>, Eigen::Matrix<double, -1, 1>>::value
                     || std::is_same<std::decay_t<decltype(v1)>, Eigen::Matrix<double, 1, -1>>::value
                     //// (cut SD1: stanc's data vectors, Eigen::Map of the plain double types, as the plain ones)
                     || std::is_same<std::decay_t<decltype(v1)>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                     || std::is_same<std::decay_t<decltype(v1)>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value
                     || std::is_same<std::decay_t<decltype(v1)>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)
                    && (std::is_same<std::decay_t<decltype(v2)>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                        || std::is_same<std::decay_t<decltype(v2)>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                        || std::is_same<std::decay_t<decltype(v2)>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<decltype(v2)>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<decltype(v2)>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<decltype(v2)>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value
                        || std::is_same<std::decay_t<decltype(v2)>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
        auto nico_is_held = [](const auto& obj) -> bool {
          using Obj = std::decay_t<decltype(obj)>;
          if constexpr (std::is_same<Obj, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
            const auto& st = reinterpret_cast<const st_t&>(obj);
            return st.nico_holds_an_operation() || st.nico_is_a_nuisance() || st.nico_waits();
          } else if constexpr (std::is_same<Obj, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, 0>;
            const auto& st = reinterpret_cast<const st_t&>(obj);
            return st.nico_holds_an_operation() || st.nico_is_a_nuisance_row() || st.nico_waits();
          } else if constexpr (std::is_same<Obj, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
            const auto& st = reinterpret_cast<const st_t&>(obj);
            return st.nico_in_columns() || st.nico_in_rows();
          } else {
            return false;
          }
        };
        if (v1.size() == v2.size() && v1.size() > 0
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(v1.size())) || nico_is_held(v1) || nico_is_held(v2))
            && ::nico::auto_chunking::buffer_can_wait(v1.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(v1.size()))) {
          //// (cut SD1: a column by reference, never a copy of its R elements made during sampling; a row of numbers, or
          ////  stanc's data Map of one, as a column Map of its .data(), contiguous)
          auto as_col = [](const auto& v) -> decltype(auto) {
            using V = std::decay_t<decltype(v)>;
            if constexpr (std::is_same<V, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
              return stan::math::to_vector(v);
            } else if constexpr (std::is_same<V, Eigen::Matrix<double, 1, -1>>::value
                                 || std::is_same<V, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value) {
              return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(v.data(), v.size());
            } else {
              return (v);
            }
          };
          return stan::math::dot_self(stan::math::subtract(as_col(v1), as_col(v2)));
        }
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename EigVecVar, typename EigVecArith,
          require_eigen_vector_vt<is_var, EigVecVar>* = nullptr,
          require_eigen_vector_vt<std::is_arithmetic, EigVecArith>* = nullptr>
inline var squared_distance(const EigVecVar& v1, const EigVecArith& v2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 068, 25 Nov: a column of vars and one of numbers chunk by chunk, functions/squared_distance.hpp)
  //// (cut SD1: stanc's data column, Eigen::Map<Eigen::Matrix<double, -1, 1>>, read in place as a plain one)
  if constexpr (std::is_same<std::decay_t<EigVecVar>, plain_type_t<EigVecVar>>::value
                && (std::is_same<std::decay_t<EigVecArith>, plain_type_t<EigVecArith>>::value
                    || std::is_same<std::decay_t<EigVecArith>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                    //// (cut SD1b: the const column Map distance's row route reads a numbers row as)
                    || std::is_same<std::decay_t<EigVecArith>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)
                && is_col_vector<EigVecVar>::value && is_col_vector<EigVecArith>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(v1.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(v1)) {
      return ::nico::chunked_functions::squared_distance_by_chunks(v1, v2);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> stan::math::var {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("squared_distance", static_cast<long>(v1.size()));
#endif

  //// (no fallback, his rules B03 / G04, 25 Nov: the old reverse of a fixed width of 32 is gone; what reaches Stan's
  ////  own body bigger than min(50, chunk_size) stops with the error naming it, until the chunked route of its owner,
  ////  Autochunking #3, takes it)
#ifdef NICOSTAN_AUTO_CHUNKING
  ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
      "auto-chunking: squared_distance of vectors no route takes, bigger than min(50, chunk_size), cannot run by "
      "chunks yet", static_cast<long>(v1.size() + v2.size()));
#endif
  check_matching_sizes("squared_distance", "v1", v1, "v2", v2);
  return {new internal::squared_distance_vd_vari(to_ref(v1), to_ref(v2))};

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v1), decltype(v2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_squared_distance>(v1, v2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_squared_distance, false>(
          [](const auto&... nico_a) { return squared_distance(nico_a...); }, v1, v2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v1), decltype(v2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return squared_distance(nico_a...); }(v1, v2));
    } else {
      if constexpr ((std::is_same<std::decay_t<decltype(v1)>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                     || std::is_same<std::decay_t<decltype(v1)>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                     || std::is_same<std::decay_t<decltype(v1)>, Eigen::Matrix<double, -1, 1>>::value
                     || std::is_same<std::decay_t<decltype(v1)>, Eigen::Matrix<double, 1, -1>>::value
                     //// (cut SD1: stanc's data vectors, Eigen::Map of the plain double types, as the plain ones)
                     || std::is_same<std::decay_t<decltype(v1)>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                     || std::is_same<std::decay_t<decltype(v1)>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value
                     || std::is_same<std::decay_t<decltype(v1)>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)
                    && (std::is_same<std::decay_t<decltype(v2)>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                        || std::is_same<std::decay_t<decltype(v2)>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                        || std::is_same<std::decay_t<decltype(v2)>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<decltype(v2)>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<decltype(v2)>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<decltype(v2)>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value
                        || std::is_same<std::decay_t<decltype(v2)>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
        auto nico_is_held = [](const auto& obj) -> bool {
          using Obj = std::decay_t<decltype(obj)>;
          if constexpr (std::is_same<Obj, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
            const auto& st = reinterpret_cast<const st_t&>(obj);
            return st.nico_holds_an_operation() || st.nico_is_a_nuisance() || st.nico_waits();
          } else if constexpr (std::is_same<Obj, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, 0>;
            const auto& st = reinterpret_cast<const st_t&>(obj);
            return st.nico_holds_an_operation() || st.nico_is_a_nuisance_row() || st.nico_waits();
          } else if constexpr (std::is_same<Obj, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
            const auto& st = reinterpret_cast<const st_t&>(obj);
            return st.nico_in_columns() || st.nico_in_rows();
          } else {
            return false;
          }
        };
        if (v1.size() == v2.size() && v1.size() > 0
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(v1.size())) || nico_is_held(v1) || nico_is_held(v2))
            && ::nico::auto_chunking::buffer_can_wait(v1.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(v1.size()))) {
          //// (cut SD1: a column by reference, never a copy of its R elements made during sampling; a row of numbers, or
          ////  stanc's data Map of one, as a column Map of its .data(), contiguous)
          auto as_col = [](const auto& v) -> decltype(auto) {
            using V = std::decay_t<decltype(v)>;
            if constexpr (std::is_same<V, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
              return stan::math::to_vector(v);
            } else if constexpr (std::is_same<V, Eigen::Matrix<double, 1, -1>>::value
                                 || std::is_same<V, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value) {
              return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(v.data(), v.size());
            } else {
              return (v);
            }
          };
          return stan::math::dot_self(stan::math::subtract(as_col(v1), as_col(v2)));
        }
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename EigVecArith, typename EigVecVar,
          require_eigen_vector_vt<std::is_arithmetic, EigVecArith>* = nullptr,
          require_eigen_vector_vt<is_var, EigVecVar>* = nullptr>
inline var squared_distance(const EigVecArith& v1, const EigVecVar& v2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 068, 25 Nov: a column of numbers and one of vars chunk by chunk, functions/squared_distance.hpp)
  //// (cut SD1: stanc's data column, Eigen::Map<Eigen::Matrix<double, -1, 1>>, read in place as a plain one)
  if constexpr ((std::is_same<std::decay_t<EigVecArith>, plain_type_t<EigVecArith>>::value
                 || std::is_same<std::decay_t<EigVecArith>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                 //// (cut SD1b: the const column Map distance's row route reads a numbers row as)
                 || std::is_same<std::decay_t<EigVecArith>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)
                && std::is_same<std::decay_t<EigVecVar>, plain_type_t<EigVecVar>>::value
                && is_col_vector<EigVecArith>::value && is_col_vector<EigVecVar>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(v1.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(v2)) {
      return ::nico::chunked_functions::squared_distance_by_chunks(v1, v2);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> stan::math::var {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("squared_distance", static_cast<long>(v1.size()));
#endif

  //// (no fallback, his rules B03 / G04, 25 Nov: the old reverse of a fixed width of 32 is gone; what reaches Stan's
  ////  own body bigger than min(50, chunk_size) stops with the error naming it, until the chunked route of its owner,
  ////  Autochunking #3, takes it)
#ifdef NICOSTAN_AUTO_CHUNKING
  ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
      "auto-chunking: squared_distance of vectors no route takes, bigger than min(50, chunk_size), cannot run by "
      "chunks yet", static_cast<long>(v1.size() + v2.size()));
#endif
  check_matching_sizes("squared_distance", "v1", v1, "v2", v2);
  return {new internal::squared_distance_vd_vari(to_ref(v2), to_ref(v1))};

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v1), decltype(v2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_squared_distance>(v1, v2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_squared_distance, false>(
          [](const auto&... nico_a) { return squared_distance(nico_a...); }, v1, v2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v1), decltype(v2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return squared_distance(nico_a...); }(v1, v2));
    } else {
      if constexpr ((std::is_same<std::decay_t<decltype(v1)>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                     || std::is_same<std::decay_t<decltype(v1)>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                     || std::is_same<std::decay_t<decltype(v1)>, Eigen::Matrix<double, -1, 1>>::value
                     || std::is_same<std::decay_t<decltype(v1)>, Eigen::Matrix<double, 1, -1>>::value
                     //// (cut SD1: stanc's data vectors, Eigen::Map of the plain double types, as the plain ones)
                     || std::is_same<std::decay_t<decltype(v1)>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                     || std::is_same<std::decay_t<decltype(v1)>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value
                     || std::is_same<std::decay_t<decltype(v1)>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)
                    && (std::is_same<std::decay_t<decltype(v2)>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                        || std::is_same<std::decay_t<decltype(v2)>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                        || std::is_same<std::decay_t<decltype(v2)>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<decltype(v2)>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<decltype(v2)>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<decltype(v2)>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value
                        || std::is_same<std::decay_t<decltype(v2)>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
        auto nico_is_held = [](const auto& obj) -> bool {
          using Obj = std::decay_t<decltype(obj)>;
          if constexpr (std::is_same<Obj, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
            const auto& st = reinterpret_cast<const st_t&>(obj);
            return st.nico_holds_an_operation() || st.nico_is_a_nuisance() || st.nico_waits();
          } else if constexpr (std::is_same<Obj, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, 0>;
            const auto& st = reinterpret_cast<const st_t&>(obj);
            return st.nico_holds_an_operation() || st.nico_is_a_nuisance_row() || st.nico_waits();
          } else if constexpr (std::is_same<Obj, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
            const auto& st = reinterpret_cast<const st_t&>(obj);
            return st.nico_in_columns() || st.nico_in_rows();
          } else {
            return false;
          }
        };
        if (v1.size() == v2.size() && v1.size() > 0
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(v1.size())) || nico_is_held(v1) || nico_is_held(v2))
            && ::nico::auto_chunking::buffer_can_wait(v1.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(v1.size()))) {
          //// (cut SD1: a column by reference, never a copy of its R elements made during sampling; a row of numbers, or
          ////  stanc's data Map of one, as a column Map of its .data(), contiguous)
          auto as_col = [](const auto& v) -> decltype(auto) {
            using V = std::decay_t<decltype(v)>;
            if constexpr (std::is_same<V, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
              return stan::math::to_vector(v);
            } else if constexpr (std::is_same<V, Eigen::Matrix<double, 1, -1>>::value
                                 || std::is_same<V, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value) {
              return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(v.data(), v.size());
            } else {
              return (v);
            }
          };
          return stan::math::dot_self(stan::math::subtract(as_col(v1), as_col(v2)));
        }
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Compute the squared distance between the elements in
 * two inputs.
 *
 * This overload handles arguments where one of T1 or T2 are
 * `var_value<T>` where `T` is an Eigen type. The other type can
 * also be a `var_value` or it can be a matrix type that inherits
 * from EigenBase
 *
 * @tparam T1 type of first argument
 * @tparam T2 type of second argument
 * @param A first argument
 * @param B second argument
 * @return sum of squared difference of A and B
 */
template <typename T1, typename T2, require_all_vector_t<T1, T2>* = nullptr,
          require_any_var_vector_t<T1, T2>* = nullptr>
inline var squared_distance(const T1& A, const T2& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_functions::is_contiguous_vector_for_squared_distance<T1>()
                && ::nico::chunked_functions::is_contiguous_vector_for_squared_distance<T2>()) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() + B.size()))) {
      return ::nico::chunked_functions::squared_distance_var_vec_by_chunks(A, B);
    }
  }
  auto nico_body_of_the_call = [&]() -> stan::math::var {
#endif

  //// (no fallback, his rules B03 / G04, 25 Nov: the three old routes of a fixed width of 32 below are gone; a
  ////  var_value vector bigger than min(50, chunk_size) stops with the error naming it)
#ifdef NICOSTAN_AUTO_CHUNKING
  ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
      "auto-chunking: squared_distance of a var_value vector bigger than min(50, chunk_size) cannot run by chunks yet",
      static_cast<long>(A.size() + B.size()));
#endif
  check_matching_sizes("squared_distance", "A", A.val(), "B", B.val());
  if (unlikely(A.size() == 0)) {
    return var(0.0);
  } else if (!is_constant<T1>::value && !is_constant<T2>::value) {
    arena_t<promote_scalar_t<var, T1>> arena_A = A;
    arena_t<promote_scalar_t<var, T2>> arena_B = B;
    //// (the old route of a fixed width of 32 removed 25 Nov: Stan's own body below; the file before the edit:
    ////  fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
    arena_t<Eigen::Matrix<double, -1, 1>> res_diff(arena_A.size());
    double res_val = 0.0;
    for (size_t i = 0; i < arena_A.size(); ++i) {
      const double diff = arena_A.val().coeff(i) - arena_B.val().coeff(i);
      res_diff.coeffRef(i) = diff;
      res_val += diff * diff;
    }
    return var(make_callback_vari(
        res_val, [arena_A, arena_B, res_diff](const auto& res) mutable {
          const double res_adj = 2.0 * res.adj();
          for (size_t i = 0; i < arena_A.size(); ++i) {
            const double diff = res_adj * res_diff.coeff(i);
            arena_A.adj().coeffRef(i) += diff;
            arena_B.adj().coeffRef(i) -= diff;
          }
        }));
  } else if (!is_constant<T1>::value) {
    arena_t<promote_scalar_t<var, T1>> arena_A = A;
    arena_t<promote_scalar_t<double, T2>> arena_B = value_of(B);
    //// (the old route of a fixed width of 32 removed 25 Nov: Stan's own body below; the file before the edit:
    ////  fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
    arena_t<Eigen::Matrix<double, -1, 1>> res_diff(arena_A.size());
    double res_val = 0.0;
    for (size_t i = 0; i < arena_A.size(); ++i) {
      const double diff = arena_A.val().coeff(i) - arena_B.coeff(i);
      res_diff.coeffRef(i) = diff;
      res_val += diff * diff;
    }
    return var(make_callback_vari(
        res_val, [arena_A, arena_B, res_diff](const auto& res) mutable {
          arena_A.adj() += 2.0 * res.adj() * res_diff;
        }));
  } else {
    arena_t<promote_scalar_t<double, T1>> arena_A = value_of(A);
    arena_t<promote_scalar_t<var, T2>> arena_B = B;
    //// (the old route of a fixed width of 32 removed 25 Nov: Stan's own body below; the file before the edit:
    ////  fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
    arena_t<Eigen::Matrix<double, -1, 1>> res_diff(arena_A.size());
    double res_val = 0.0;
    for (size_t i = 0; i < arena_A.size(); ++i) {
      const double diff = arena_A.coeff(i) - arena_B.val().coeff(i);
      res_diff.coeffRef(i) = diff;
      res_val += diff * diff;
    }
    return var(make_callback_vari(
        res_val, [arena_A, arena_B, res_diff](const auto& res) mutable {
          arena_B.adj() -= 2.0 * res.adj() * res_diff;
        }));
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_squared_distance>(A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_squared_distance, false>(
          [](const auto&... nico_a) { return squared_distance(nico_a...); }, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return squared_distance(nico_a...); }(A, B));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan
#endif
