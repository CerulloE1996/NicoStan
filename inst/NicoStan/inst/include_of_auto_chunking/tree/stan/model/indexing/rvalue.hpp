#ifndef STAN_MODEL_INDEXING_RVALUE_HPP
#define STAN_MODEL_INDEXING_RVALUE_HPP

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/model/indexing/index.hpp>
#include <stan/model/indexing/rvalue_at.hpp>
#include <stan/model/indexing/rvalue_index_size.hpp>
#include <stan/model/indexing/access_helpers.hpp>
#include <type_traits>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/range_of_an_array.hpp>
namespace nico {
namespace auto_chunking {
inline stan::math::var_value<double>* vars_kept_for_a_read(const long n);
template <typename P>
inline P* pointers_kept_for_a_read(const long n);
}
}
#endif

namespace stan {

namespace model {

/**
 * Indexing Notes:
 * The different index types:
 * index_uni - A single cell.
 * index_multi - Access multiple cells.
 * index_omni - A no-op for all indices along a dimension.
 * index_min - index from min:N
 * index_max - index from 1:max
 * index_min_max - index from min:max
 * nil_index_list - no-op
 * The order of the overloads are
 * vector / row_vector:
 *  - all index overloads
 * matrix:
 *  - all row index overloads
 *    - Return a subset of rows.
 *  - column/row overloads
 *    - overload on both the row and column indices.
 *  - column overloads
 *    - These take a subset of columns and then call the row slice rvalue
 *       over the column subset.
 * Std vector:
 *  - single element and elementwise overloads
 *  - General overload for nested std vectors.
 */

/**
 * Return the result of indexing a specified value with
 * a nil index list, which just returns the value.
 *
 * Types:  T[] : T
 *
 * @tparam T Scalar type.
 * @param[in] x Value to index.
 * @return Input value.
 */
template <typename T>
inline std::decay_t<T> rvalue(T&& x, const char* /*name*/) {
  return std::forward<T>(x);
}

template <typename T>
inline T& rvalue(T& x, const char* /*name*/) {
  return x;
}

template <typename T>
inline const T& rvalue(const T& x, const char* /*name*/) {
  return x;
}

/**
 * Return the result of indexing a type without taking a subset. Mostly used as
 * an intermediary rvalue function when doing multiple subsets.
 *
 * Types:  plain_type[omni] : plain_type
 *
 * @tparam T A type that is a plain object.
 * @param[in] x an object.
 * @return Result of indexing matrix.
 */
template <typename T>
inline std::decay_t<T> rvalue(T&& x, const char* /*name*/, index_omni /*idx*/) {
  return std::forward<T>(x);
}

template <typename T>
inline T& rvalue(T& x, const char* /*name*/, index_omni /*idx*/) {
  return x;
}

template <typename T>
inline const T& rvalue(const T& x, const char* /*name*/, index_omni /*idx*/) {
  return x;
}

/**
 * Return the result of indexing a type without taking a subset
 *
 * Types:  type[omni, omni] : type
 *
 * @tparam T Any type.
 * @param[in] x an object.
 * @param[in] name String form of expression being evaluated.
 * @return Result of indexing matrix.
 */
template <typename T>
inline std::decay_t<T> rvalue(T&& x, const char* name, index_omni /*idx1*/,
                              index_omni /*idx2*/) {
  return std::forward<T>(x);
}

template <typename T>
inline T& rvalue(T& x, const char* name, index_omni /*idx1*/,
                 index_omni /*idx2*/) {
  return x;
}

template <typename T>
inline const T& rvalue(const T& x, const char* name, index_omni /*idx1*/,
                       index_omni /*idx2*/) {
  return x;
}

/**
 * Return a single element of a Vector.
 *
 * Types:  vector[uni] : scaler
 *
 * @tparam Vec An Eigen vector or `var_value<T>` where `T` is an eigen vector.
 * @param[in] v Vector being indexed.
 * @param[in] name String form of expression being evaluated.
 * @param[in] idx One single index.
 * @return Result of indexing vector.
 */
#ifdef NICOSTAN_AUTO_CHUNKING
__attribute__((noinline)) inline stan::math::var_value<double> nico_rvalue_of_a_vector_of_var_not_lean(
    const Eigen::Matrix<stan::math::var_value<double>, -1, 1>& v, const char* name, index_uni idx) {
  math::check_range("vector[uni] indexing", name, v.size(), idx.n_);
  if (::nico::auto_chunking::element_is_the_engines(v)) {
    //// (cut RD2 (3): while a fill is armed, a read of its own target's row is served by the fill, RD2 (2))
    std::uintptr_t nico_row_raw = 0;
    if (::nico::auto_chunking::vec_collapse_read_a_row_raw_of_its_target(&v, idx.n_ - 1, nico_row_raw)) {
      return stan::math::var_value<double>(reinterpret_cast<stan::math::vari_value<double>*>(nico_row_raw));
    }
    return ::nico::auto_chunking::element_of_a_held_vector(v, idx.n_ - 1);
  }
  using nico_vst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
  const auto& nico_st = reinterpret_cast<const nico_vst_t&>(v);
  if (nico_st.nico_is_a_nuisance()) {
    const std::size_t npos = nico_st.nico_nuisance_position();
    if (::nico::auto_chunking::is_col_array_row_pos(npos)) {
      return ::nico::auto_chunking::col_array_element_at(npos, idx.n_ - 1);
    }
    //// (cut NH1: held once as the block's read, as in rvalue's lean branch, then read as a held column)
    if (::nico::auto_chunking::rows_are_cut(static_cast<long>(v.size())) && !::nico::auto_chunking::inside_a_chunk()
        && ::nico::auto_chunking::evaluation_runs()) {
      ::nico::auto_chunking::read_of_the_nuisance_block(const_cast<Eigen::Matrix<stan::math::var_value<double>, -1, 1>&>(v),
                                                        npos, v.size());
      return nico_rvalue_of_a_vector_of_var_not_lean(v, name, idx);
    }
    return ::nico::auto_chunking::nuisance_value(
        npos + static_cast<std::size_t>(idx.n_ - 1));
  }
  return v.coeff(idx.n_ - 1);
}
__attribute__((noinline)) inline stan::math::var_value<double> nico_rvalue_of_a_row_vector_of_var_not_lean(const Eigen::Matrix<stan::math::var_value<double>, 1, -1>& v,
                                                                                                            const char* name,
                                                                                                            index_uni idx) {
  math::check_range("vector[uni] indexing", name, v.size(), idx.n_);
  std::uintptr_t nico_row_raw = 0;
  if (::nico::auto_chunking::vec_collapse_read_a_row_raw_of_its_target(&v, idx.n_ - 1, nico_row_raw)) {
    return stan::math::var_value<double>(reinterpret_cast<stan::math::vari_value<double>*>(nico_row_raw));
  }
  return ::nico::auto_chunking::element_of_a_connected_row(v, idx.n_ - 1);
}
#endif
template <typename Vec, require_vector_t<Vec>* = nullptr,
          require_not_std_vector_t<Vec>* = nullptr>
__attribute__((always_inline)) inline auto rvalue(
    Vec&& v, const char* name, index_uni idx) {
  using stan::math::to_ref;
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Vec>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
    const std::uintptr_t* nico_data = reinterpret_cast<const std::uintptr_t*>(&v);
    if ((nico_data[0] & 1) != 0 && nico_data[0] != 1 && idx.n_ >= 1 && idx.n_ <= v.size()) {
      const std::uintptr_t nico_handle
          = ::nico::auto_chunking::lean_read_of_a_confirmed_row(nico_data[0] >> 3, idx.n_ - 1);
      if (nico_handle != 0) {
        return stan::math::var_value<double>(reinterpret_cast<stan::math::vari_value<double>*>(nico_handle));
      }
    }
    //// (NicoStan v2: an element of Stan's own vector, a plain pointer with no mark: Stan's own read, inline)
    if ((nico_data[0] & 1) == 0 && (nico_data[0] & 6) != 6 && nico_data[0] != 0 && idx.n_ >= 1
        && idx.n_ <= v.size()) {
      const stan::math::var_value<double>* ptr = reinterpret_cast<const stan::math::var_value<double>*>(nico_data[0] & ~static_cast<std::uintptr_t>(6));
      return stan::math::var_value<double>(ptr[idx.n_ - 1]);
    }
    //// (an element of the nuisance block, not a column array: nuisance_value, its node made at the first read of this
    ////  gradient or taken from the block's node table, as the read below gives it; the vector is not held, so
    ////  element_is_the_engines is false for it, and the index is checked here)
    if ((nico_data[0] & 7) == 6 && idx.n_ >= 1 && idx.n_ <= v.size()
        && !::nico::auto_chunking::is_col_array_row_pos(nico_data[0] >> 3)) {
      //// (cut NH1: a column cut by chunks in an evaluation, outside the engine, is held once as the block's read, the
      ////  operation a read of the whole column makes; this read and every later one then take the held column's row
      ////  handle above, so no node is made for each read. Otherwise nuisance_value, as before)
      if (::nico::auto_chunking::rows_are_cut(static_cast<long>(v.size())) && !::nico::auto_chunking::inside_a_chunk()
          && ::nico::auto_chunking::evaluation_runs()) {
        ::nico::auto_chunking::read_of_the_nuisance_block(const_cast<std::decay_t<Vec>&>(v), nico_data[0] >> 3,
                                                          v.size());
        //// (cut NH1 b: the branches above written out for the new word, as this always_inline function cannot call
        ////  itself: the held column's row handle, else Stan's own vector's element, else the not-lean read)
        if ((nico_data[0] & 1) != 0 && nico_data[0] != 1) {
          const std::uintptr_t nico_held = ::nico::auto_chunking::lean_read_of_a_confirmed_row(nico_data[0] >> 3, idx.n_ - 1);
          if (nico_held != 0) {
            return stan::math::var_value<double>(reinterpret_cast<stan::math::vari_value<double>*>(nico_held));
          }
        } else if ((nico_data[0] & 6) != 6 && nico_data[0] != 0) {
          const stan::math::var_value<double>* ptr = reinterpret_cast<const stan::math::var_value<double>*>(nico_data[0] & ~static_cast<std::uintptr_t>(6));
          return stan::math::var_value<double>(ptr[idx.n_ - 1]);
        }
        return nico_rvalue_of_a_vector_of_var_not_lean(v, name, idx);
      }
      return ::nico::auto_chunking::nuisance_value((nico_data[0] >> 3) + static_cast<std::size_t>(idx.n_ - 1));
    }
    return nico_rvalue_of_a_vector_of_var_not_lean(v, name, idx);
  }
  if constexpr (std::is_same<std::decay_t<Vec>,
                             Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
    const std::uintptr_t* nico_data = reinterpret_cast<const std::uintptr_t*>(&v);
    if (idx.n_ >= 1 && idx.n_ <= v.size()) {
      if ((nico_data[0] & 4) != 0 && nico_data[0] != 4) {
        const std::uintptr_t nico_handle
            = ::nico::auto_chunking::lean_read_of_a_confirmed_row(nico_data[0] >> 3, idx.n_ - 1);
        if (nico_handle != 0) {
          return stan::math::var_value<double>(reinterpret_cast<stan::math::vari_value<double>*>(nico_handle));
        }
      } else if ((nico_data[0] & 5) == 0 && nico_data[0] != 0) {
        const stan::math::var_value<double>* ptr = reinterpret_cast<const stan::math::var_value<double>*>(nico_data[0] & ~static_cast<std::uintptr_t>(2));
        return stan::math::var_value<double>(ptr[idx.n_ - 1]);
      } else if ((nico_data[0] & 1) != 0
                 && !::nico::auto_chunking::is_col_array_row_pos(nico_data[0] >> 3)) {
        //// (cut NH1: a nuisance row cut by chunks in an evaluation, outside the engine, held once as the block's read
        ////  through the row storage's own hold, then read as a held row above; otherwise nuisance_value, as before)
        if (::nico::auto_chunking::rows_are_cut(static_cast<long>(v.size())) && !::nico::auto_chunking::inside_a_chunk()
            && ::nico::auto_chunking::evaluation_runs()) {
          const std::uintptr_t nico_read = ::nico::auto_chunking::hold_a_read_of_the_nuisance_block(nico_data[0] >> 3, v.size());
          reinterpret_cast<::Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, ::Eigen::RowMajor>&>(const_cast<std::decay_t<Vec>&>(v)).nico_hold(nico_read, v.size());
          //// (cut NH1 b: the held row's read above written out, as this always_inline function cannot call itself)
          const std::uintptr_t nico_held = ::nico::auto_chunking::lean_read_of_a_confirmed_row(nico_data[0] >> 3, idx.n_ - 1);
          if (nico_held != 0) {
            return stan::math::var_value<double>(reinterpret_cast<stan::math::vari_value<double>*>(nico_held));
          }
          return nico_rvalue_of_a_row_vector_of_var_not_lean(v, name, idx);
        }
        return ::nico::auto_chunking::nuisance_value((nico_data[0] >> 3) + static_cast<std::size_t>(idx.n_ - 1));
      }
    }
    return nico_rvalue_of_a_row_vector_of_var_not_lean(v, name, idx);
  }
#endif
  math::check_range("vector[uni] indexing", name, v.size(), idx.n_);
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Vec>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
    if (::nico::auto_chunking::element_is_the_engines(v)) {
      return ::nico::auto_chunking::element_of_a_held_vector(v, idx.n_ - 1);
    }
  }
#endif
  return v.coeff(idx.n_ - 1);
}

/**
 * Return a non-contiguous subset of elements in a vector.
 *
 * Types:  vector[multi] = vector
 *
 * @tparam EigVec Eigen type with either dynamic rows or columns, but not both.
 * @tparam MultiIndex A multi index.
 * @param[in] v Eigen vector type.
 * @param[in] name Name of variable
 * @param[in] idx Sequence of integers.
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the value size isn't the same as
 * the indexed size.
 */
template <typename EigVec, typename MultiIndex,
          require_eigen_vector_t<EigVec>* = nullptr,
          require_same_t<MultiIndex, index_multi>* = nullptr>
inline auto rvalue(EigVec&& v, const char* name, MultiIndex&& idx) {
  using fwd_t = decltype(stan::math::to_ref(std::forward<EigVec>(v)));
  const auto v_size = v.size();
#ifdef NICOSTAN_AUTO_CHUNKING
  if (!(std::is_same<std::decay_t<EigVec>,
                     Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
        && ::nico::auto_chunking::integers_are_within(idx.ns_, v_size)))
#endif
  for (auto idx_i : idx.ns_) {
    math::check_range("vector[multi] indexing", name, v_size, idx_i);
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<EigVec>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
    //// (every vector[multi] of vars is gather_by_an_index: a small vector the engine does not hold is read by a view
    ////  of the store made once there, while an evaluation runs. It was a branch here, for a vector the engine does
    ////  not hold and not a nuisance vector, with nico_r and v.size() both under min(49, chunk_size), that copied the
    ////  nico_r vars chosen into plain_out(nico_r) and returned it)
    return ::nico::auto_chunking::gather_by_an_index(v, std::forward<MultiIndex>(idx).ns_);
  } else if constexpr (std::is_same<std::decay_t<EigVec>,
                                    Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
    using nico_rst_t = ::Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, ::Eigen::RowMajor>;
    using nico_vst_t = ::Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
    const auto& nico_st = reinterpret_cast<const nico_rst_t&>(v);
    const long nico_r = static_cast<long>(idx.ns_.size());
    //// (every row_vector[multi] of vars while an evaluation runs takes this route, whatever its size: the gathered
    ////  row is held, never copied. It was taken only for a held row, a nuisance row or a cut index)
    // if (nico_r > 0
    //     && ::nico::auto_chunking::buffers_go_on_the_arena()
    //     && (nico_st.nico_holds_an_operation()
    //         || nico_st.nico_is_a_nuisance_row()
    //         || ::nico::auto_chunking::rows_are_cut(nico_r))) {
    if (nico_r > 0 && ::nico::auto_chunking::buffers_go_on_the_arena()) {
      //// (a row the engine does not hold, not a nuisance row and not the parameters, outside a chunk: only the nico_r
      ////  vars chosen copied into the store made once, the row held as a read of them; never the whole row)
      if (nico_st.nico_holds_an_operation() == false && nico_st.nico_is_a_nuisance_row() == false
          && ::nico::auto_chunking::inside_a_chunk() == false
          && ::nico::auto_chunking::vars_are_deserializer_parameters(v.data(), static_cast<long>(v.size())) == false) {
        stan::math::var_value<double>* const kept_of_the_chosen = ::nico::auto_chunking::vars_kept_for_a_read(nico_r);
        for (long q = 0; q < nico_r; q++) {
          new (&kept_of_the_chosen[q]) stan::math::var_value<double>(v.coeff(idx.ns_[q] - 1));
        }
        const std::uintptr_t op_of_the_chosen
            = ::nico::auto_chunking::hold_a_read_of_the_parameters(kept_of_the_chosen, nico_r, 1);
        std::decay_t<EigVec> row_of_the_chosen;
        reinterpret_cast<nico_rst_t&>(row_of_the_chosen).nico_hold(op_of_the_chosen, nico_r);
        return row_of_the_chosen;
      }
      //// (inside a chunk, a row the engine does not hold and not a nuisance row is stopped by name before any copy)
      if (nico_st.nico_holds_an_operation() == false && nico_st.nico_is_a_nuisance_row() == false
          && ::nico::auto_chunking::inside_a_chunk()) {
        ::nico::auto_chunking::never_run_unchunked("rvalue row_vector[multi] (a row the engine does not hold, gathered inside a chunk)",
                                                   nico_r);
      }
      Eigen::Matrix<stan::math::var_value<double>, -1, 1> col_in;
      if (nico_st.nico_holds_an_operation()) {
        const std::uintptr_t op_in = nico_st.nico_operation();
        ::nico::auto_chunking::operation_is_shared(op_in);
        reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(col_in).nico_hold(
            op_in,
            v.size());
      } else if (nico_st.nico_is_a_nuisance_row()) {
        reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(col_in).nico_hold_nuisance(
            nico_st.nico_nuisance_position(),
            v.size());
      } else {
        const Eigen::Index src_len = v.size();
        if (src_len > 0
            && ::nico::auto_chunking::vars_are_deserializer_parameters(
                v.data(),
                static_cast<long>(src_len))) {
          reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(col_in).nico_view(
              v.data(),
              src_len);
        } else {
          stan::math::var_value<double>* const kept = ::nico::auto_chunking::vars_kept_for_a_read(src_len);
          for (Eigen::Index s = 0; s < src_len; s++) {
            new (&kept[s]) stan::math::var_value<double>(v.coeff(s));
          }
          reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(col_in).nico_view(
              kept,
              src_len);
        }
      }
      auto gathered = ::nico::auto_chunking::gather_by_an_index(
          col_in,
          std::forward<MultiIndex>(idx).ns_);
      const auto& g_st = reinterpret_cast<
          const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(gathered);
      //// (a gathered column read by a view of the store made once: its nico_r vars held as a read of them, so the row
      ////  is held as well; outside a chunk only, where the engine's operations are taken)
      std::uintptr_t op_of_the_view = 0;
      if (g_st.nico_holds_an_operation() == false
          && ::nico::auto_chunking::inside_a_chunk() == false) {
        const auto& gathered_read = gathered;
        op_of_the_view = ::nico::auto_chunking::hold_a_read_of_the_parameters(gathered_read.data(), nico_r, 1);
      }
      // if (g_st.nico_holds_an_operation()) {
      if (g_st.nico_holds_an_operation() || op_of_the_view != 0) {
        Eigen::Matrix<stan::math::var_value<double>, 1, -1> row_out;
        // const std::uintptr_t op_out = g_st.nico_operation();
        const std::uintptr_t op_out = op_of_the_view != 0 ? op_of_the_view : g_st.nico_operation();
        ::nico::auto_chunking::operation_is_shared(op_out);
        reinterpret_cast<
            Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(row_out).nico_hold(
                op_out,
                nico_r);
        return row_out;
      }
      //// (a row of nico_r vars copied whole inside a chunk is a container made during sampling: stopped by name)
      ::nico::auto_chunking::never_run_unchunked("rvalue row_vector[multi] (a row gathered inside a chunk, copied whole)",
                                                 nico_r);
      // Eigen::Matrix<stan::math::var_value<double>, 1, -1> plain_out(nico_r);
      // for (long q = 0; q < nico_r; q++) {
      //   plain_out.coeffRef(q) = gathered.coeff(q);
      // }
      // return plain_out;
    }
    ::Eigen::Matrix<stan::math::var_value<double>, 1, -1> plain_out(nico_r);
    for (long q = 0; q < nico_r; q++) plain_out.coeffRef(q) = v.coeff(idx.ns_[q] - 1);
    return plain_out;
  } else {
#endif
  return stan::math::make_holder(
      [](auto&& v_ref, auto&& idx_inner) {
        Eigen::Map<const Eigen::Array<int, -1, 1>> idx2(idx_inner.ns_.data(),
                                                        idx_inner.ns_.size());
        return std::forward<decltype(v_ref)>(v_ref)(idx2 - 1);
      },
      std::forward<fwd_t>(stan::math::to_ref(std::forward<EigVec>(v))),
      std::forward<MultiIndex>(idx));
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

/**
 * Return a range of a vector
 *
 * Types:  vector[min_max] = vector
 *
 * @tparam Vec An Eigen vector or `var_value<T>` where `T` is an eigen vector.
 * @param[in] v Vector being indexed.
 * @param[in] name String form of expression being evaluated.
 * @param[in] idx An index to select from a minimum to maximum range.
 * @return Result of indexing vector.
 */
template <typename Vec, require_vector_t<Vec>* = nullptr,
          require_not_std_vector_t<Vec>* = nullptr>
inline auto rvalue(Vec&& v, const char* name, index_min_max idx) {
  math::check_range("vector[min_max] min indexing", name, v.size(), idx.min_);
  const Eigen::Index slice_start = idx.min_ - 1;
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Vec>,
                             Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
    if (idx.max_ >= idx.min_) {
      math::check_range("vector[min_max] max indexing", name, v.size(), idx.max_);
      return ::nico::auto_chunking::range_of_a_row(v, slice_start, idx.max_ - slice_start);
    } else {
      return ::nico::auto_chunking::range_of_a_row(v, slice_start, 0);
    }
  } else if constexpr (std::is_same<std::decay_t<Vec>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
    if (idx.max_ >= idx.min_) {
      math::check_range("vector[min_max] max indexing", name, v.size(), idx.max_);
      return ::nico::auto_chunking::range_of_a_vector(v, slice_start, idx.max_ - slice_start, 1);
    } else {
      return ::nico::auto_chunking::range_of_a_vector(v, slice_start, 0, 1);
    }
  } else {
#endif
  if (idx.max_ >= idx.min_) {
    math::check_range("vector[min_max] max indexing", name, v.size(), idx.max_);
    const Eigen::Index slice_size = idx.max_ - slice_start;
    return v.segment(slice_start, slice_size);
  } else {
    return v.segment(slice_start, 0);
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

/**
 * Return a tail slice of a vector
 *
 * Types:  vector[min:N] = vector
 *
 * @tparam Vec An Eigen vector or `var_value<T>` where `T` is an eigen vector.
 * @param[in] x vector
 * @param[in] name Name of variable
 * @param[in] idx An indexing from a specific minimum index to the end out
 *  of a bottom row of a matrix
 * @throw std::out_of_range If any of the indices are out of bounds.
 */
template <typename Vec, require_vector_t<Vec>* = nullptr,
          require_not_std_vector_t<Vec>* = nullptr>
inline auto rvalue(Vec&& x, const char* name, index_min idx) {
  stan::math::check_range("vector[min] indexing", name, x.size(), idx.min_);
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Vec>,
                             Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
    return ::nico::auto_chunking::range_of_a_row(x, idx.min_ - 1, x.size() - idx.min_ + 1);
  } else if constexpr (std::is_same<std::decay_t<Vec>,
                                    Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
    return ::nico::auto_chunking::range_of_a_vector(x, idx.min_ - 1, x.size() - idx.min_ + 1, 1);
  } else {
#endif
  return x.tail(x.size() - idx.min_ + 1);
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

/**
 * Return a head slice of a vector
 *
 * Types:  vector[1:max] <- vector
 *
 * @tparam Vec An Eigen vector or `var_value<T>` where `T` is an eigen vector.
 * @param[in] x vector.
 * @param[in] name Name of variable
 * @param[in] idx An indexing from the start of the container up to
 * the specified maximum index (inclusive).
 * @throw std::out_of_range If any of the indices are out of bounds.
 */
template <typename Vec, require_vector_t<Vec>* = nullptr,
          require_not_std_vector_t<Vec>* = nullptr>
inline auto rvalue(Vec&& x, const char* name, index_max idx) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Vec>,
                             Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
    if (idx.max_ > 0) {
      stan::math::check_range("vector[max] indexing", name, x.size(), idx.max_);
      return ::nico::auto_chunking::range_of_a_row(x, 0, idx.max_);
    } else {
      return ::nico::auto_chunking::range_of_a_row(x, 0, 0);
    }
  } else if constexpr (std::is_same<std::decay_t<Vec>,
                                    Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
    if (idx.max_ > 0) {
      stan::math::check_range("vector[max] indexing", name, x.size(), idx.max_);
      return ::nico::auto_chunking::range_of_a_vector(x, 0, idx.max_, 1);
    } else {
      return ::nico::auto_chunking::range_of_a_vector(x, 0, 0, 1);
    }
  } else {
#endif
  if (idx.max_ > 0) {
    stan::math::check_range("vector[max] indexing", name, x.size(), idx.max_);
    return x.head(idx.max_);
  } else {
    return x.head(0);
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

/**
 * Return the result of indexing the matrix with a
 * sequence consisting of one single index, returning a row vector.
 *
 * Types:  matrix[uni] : row vector
 *
 * @tparam Mat An eigen matrix or `var_value<T>` whose inner type is an Eigen
 * matrix.
 * @param[in] x matrix.
 * @param[in] name String form of expression being evaluated.
 * @param[in] idx uni-index
 * @return Result of indexing matrix.
 */
template <typename Mat, require_dense_dynamic_t<Mat>* = nullptr>
inline auto rvalue(Mat&& x, const char* name, index_uni idx) {
  math::check_range("matrix[uni] indexing", name, x.rows(), idx.n_);
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Mat>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    return ::nico::auto_chunking::row_of_a_matrix(x, idx.n_ - 1);
  } else {
#endif
  return x.row(idx.n_ - 1);
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

/**
 * Return the specified Eigen matrix at the specified multi index.
 *
 * Types:  matrix[multi] = matrix
 *
 * @tparam EigMat Eigen type with dynamic rows and columns.
 * @tparam MultiIndex A multi index.
 * @param[in] x Eigen type
 * @param[in] name Name of variable
 * @param[in] idx A multi index for selecting a set of rows.
 * @throw std::out_of_range If any of the indices are out of bounds.
 */
template <typename EigMat, typename MultiIndex,
          require_eigen_dense_dynamic_t<EigMat>* = nullptr,
          require_same_t<MultiIndex, index_multi>* = nullptr>
inline auto rvalue(EigMat&& x, const char* name, MultiIndex&& idx) {
  for (int i = 0; i < idx.ns_.size(); ++i) {
    math::check_range("matrix[multi] row indexing", name, x.rows(), idx.ns_[i]);
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<EigMat>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    return ::nico::auto_chunking::gather_matrix_by_an_index(x, std::forward<MultiIndex>(idx).ns_);
  } else {
#endif
  return stan::math::make_holder(
      [](auto&& x_ref, auto&& idx_inner) {
        using vec_map = Eigen::Map<const Eigen::Array<int, -1, 1>>;
        return x_ref((vec_map(idx_inner.ns_.data(), idx_inner.ns_.size()) - 1),
                     Eigen::all);
      },
      stan::math::to_ref(std::forward<EigMat>(x)),
      std::forward<MultiIndex>(idx));
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

#ifdef NICOSTAN_AUTO_CHUNKING
inline Eigen::Matrix<stan::math::var_value<double>, -1, -1> nico_rows_of_a_matrix(
    const Eigen::Matrix<stan::math::var_value<double>, -1, -1>& x,
    const Eigen::Index row_start,
    const Eigen::Index row_count) {
  using nico_mst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
  using nico_vst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
  const Eigen::Index cols = x.cols();
  if (row_count <= 0 || cols <= 0) {
    return Eigen::Matrix<stan::math::var_value<double>, -1, -1>(row_count, cols);
  }
  const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& sx
      = reinterpret_cast<
          const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(x);
  const bool sx_is_gp = sx.nico_in_columns()
                        && cols > 0
                        && (sx.nico_operation_of_the_column(0) & (std::uintptr_t{1} << 50)) != 0;
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && (::nico::auto_chunking::element_is_the_engines(x) || sx_is_gp)) {
    if (sx.nico_in_rows()) {
      bool all_held = true;
      for (Eigen::Index i = 0; i < row_count; i++) {
        if (sx.nico_operation_of_the_row(row_start + i) == 0) { all_held = false; break; }
      }
      if (all_held) {
        Eigen::Matrix<stan::math::var_value<double>, -1, -1> out;
        auto& sout = reinterpret_cast<nico_mst_t&>(out);
        sout.nico_wait_in_rows(row_count, cols);
        for (Eigen::Index i = 0; i < row_count; i++) {
          const std::uintptr_t op_r = sx.nico_operation_of_the_row(row_start + i);
          ::nico::auto_chunking::operation_is_shared(op_r);
          sout.nico_hold_the_row(i, op_r);
        }
        return out;
      }
    } else if (sx.nico_in_columns()) {
      if (::nico::auto_chunking::buffer_can_wait(row_count)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(row_count))) {
        Eigen::Matrix<stan::math::var_value<double>, -1, -1> out;
        auto& sout = reinterpret_cast<nico_mst_t&>(out);
        sout.nico_wait(row_count, cols);
        bool ok = true;
        for (Eigen::Index j = 0; j < cols; j++) {
          auto col_slice = ::nico::auto_chunking::range_of_a_vector(
              ::nico::auto_chunking::column_of_a_matrix(x, j), row_start, row_count, 1);
          const auto& sc = reinterpret_cast<const nico_vst_t&>(col_slice);
          if (!sc.nico_holds_an_operation()) { ok = false; break; }
          const std::uintptr_t op_c = sc.nico_operation();
          ::nico::auto_chunking::operation_is_shared(op_c);
          sout.nico_hold_the_column(j, op_c);
        }
        if (ok) return out;
      } else if (!::nico::auto_chunking::rows_are_cut(static_cast<long>(row_count))) {
        Eigen::Matrix<stan::math::var_value<double>, -1, -1> out;
        auto& sout = reinterpret_cast<nico_mst_t&>(out);
        sout.nico_wait(row_count, cols);
        bool ok = true;
        for (Eigen::Index j = 0; j < cols; j++) {
          auto col_slice = ::nico::auto_chunking::range_of_a_vector(
              ::nico::auto_chunking::column_of_a_matrix(x, j), row_start, row_count, 1);
          const auto& sc = reinterpret_cast<const nico_vst_t&>(col_slice);
          if (!sc.nico_holds_an_operation()) { ok = false; break; }
          const std::uintptr_t op_c = sc.nico_operation();
          ::nico::auto_chunking::operation_is_shared(op_c);
          sout.nico_hold_the_column(j, op_c);
        }
        if (ok) return out;
      }
    }
  }
  //// (while an evaluation runs, outside a chunk: the rows held column by column, each column's range held, or its
  ////  view read as a held read of the store made once; never a copy of the rows. Before sampling or inside a chunk,
  ////  Stan's own copy)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::inside_a_chunk() == false) {
    std::decay_t<decltype(x)> held_rows;
    auto& s_held = reinterpret_cast<nico_mst_t&>(held_rows);
    s_held.nico_wait(row_count, cols);
    //// (a matrix the engine does not hold: only the row_count x cols block, column by column, each column's row_count
    ////  vars copied into the store made once and held as a read of them; never a whole column)
    if (::nico::auto_chunking::element_is_the_engines(x) == false) {
      for (Eigen::Index j = 0; j < cols; j++) {
        stan::math::var_value<double>* const kept_of_the_block
            = ::nico::auto_chunking::vars_kept_for_a_read(static_cast<long>(row_count));
        for (Eigen::Index i = 0; i < row_count; i++) {
          new (&kept_of_the_block[i]) stan::math::var_value<double>(x.coeff(row_start + i, j));
        }
        const std::uintptr_t op_of_the_block
            = ::nico::auto_chunking::hold_a_read_of_the_parameters(kept_of_the_block, row_count, 1);
        s_held.nico_hold_the_column(j, op_of_the_block);
      }
      return held_rows;
    }
    for (Eigen::Index j = 0; j < cols; j++) {
      const auto column_of_x = ::nico::auto_chunking::column_of_a_matrix(x, j);
      const auto col_range = ::nico::auto_chunking::range_of_a_vector(column_of_x, row_start, row_count, 1);
      const auto& s_range = reinterpret_cast<const nico_vst_t&>(col_range);
      if (s_range.nico_holds_an_operation()) {
        const std::uintptr_t op_of_the_range = s_range.nico_operation();
        ::nico::auto_chunking::operation_is_shared(op_of_the_range);
        s_held.nico_hold_the_column(j, op_of_the_range);
      } else {
        const std::uintptr_t op_of_the_view
            = ::nico::auto_chunking::hold_a_read_of_the_parameters(col_range.data(), row_count, 1);
        s_held.nico_hold_the_column(j, op_of_the_view);
      }
    }
    return held_rows;
  }
  return Eigen::Matrix<stan::math::var_value<double>, -1, -1>(x.middleRows(row_start, row_count));
}
template <typename ColNs>
inline bool nico_try_select_cols_of_matrix(
    Eigen::Matrix<stan::math::var_value<double>, -1, -1>& out,
    const Eigen::Matrix<stan::math::var_value<double>, -1, -1>& x,
    const ColNs& col_ns) {
  using nico_mst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
  using nico_rst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>;
  const Eigen::Index rows = x.rows();
  const Eigen::Index ncols = static_cast<Eigen::Index>(col_ns.size());
  if (rows <= 0 || ncols <= 0) {
    out.resize(rows, ncols);
    return true;
  }
  if (!::nico::auto_chunking::buffers_go_on_the_arena()) {
    return false;
  }
  const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& sx_gp
      = reinterpret_cast<
          const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(x);
  const bool sx_is_gp = sx_gp.nico_in_columns()
                        && x.cols() > 0
                        && (sx_gp.nico_operation_of_the_column(0) & (std::uintptr_t{1} << 50)) != 0;
  if (sx_is_gp) {
    std::uintptr_t* const col_ops = ::nico::auto_chunking::pointers_kept_for_a_read<std::uintptr_t>(
        static_cast<long>(ncols));
    for (Eigen::Index q = 0; q < ncols; q++) {
      const Eigen::Matrix<stan::math::var_value<double>, -1, 1> col_q
          = ::nico::auto_chunking::column_of_a_matrix(
              x,
              col_ns[static_cast<std::size_t>(q)] - 1);
      const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>& sc
          = reinterpret_cast<
              const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(col_q);
      if (!sc.nico_holds_an_operation()) {
        return false;
      }
      const std::uintptr_t op_c = sc.nico_operation();
      ::nico::auto_chunking::operation_is_shared(op_c);
      col_ops[q] = op_c;
    }
    Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& sout
        = reinterpret_cast<
            Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(out);
    sout.nico_wait(
        rows,
        ncols);
    for (Eigen::Index q = 0; q < ncols; q++) {
      sout.nico_hold_the_column(
          q,
          col_ops[q]);
    }
    return true;
  }
  if (!::nico::auto_chunking::element_is_the_engines(x)) {
    if (::nico::auto_chunking::rows_are_cut(static_cast<long>(ncols))
        && rows < ncols
        && !::nico::auto_chunking::rows_are_cut(static_cast<long>(rows))) {
      const Eigen::Index src_cols = x.cols();
      std::uintptr_t* const row_ops = ::nico::auto_chunking::pointers_kept_for_a_read<std::uintptr_t>(
          static_cast<long>(rows));
      for (Eigen::Index r = 0; r < rows; r++) {
        stan::math::var_value<double>* const kept = ::nico::auto_chunking::vars_kept_for_a_read(src_cols);
        for (Eigen::Index c = 0; c < src_cols; c++) {
          new (&kept[c]) stan::math::var_value<double>(
              x.coeff(
                  r,
                  c));
        }
        Eigen::Matrix<stan::math::var_value<double>, -1, 1> row_in;
        reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(row_in).nico_view(
            kept,
            src_cols);
        Eigen::Matrix<stan::math::var_value<double>, -1, 1> gathered = ::nico::auto_chunking::gather_by_an_index(
            row_in,
            col_ns);
        const auto& g_st = reinterpret_cast<
            const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(gathered);
        if (!g_st.nico_holds_an_operation()) {
          return false;
        }
        const std::uintptr_t op_r = g_st.nico_operation();
        ::nico::auto_chunking::operation_is_shared(op_r);
        row_ops[r] = op_r;
      }
      auto& sout = reinterpret_cast<
          Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(out);
      sout.nico_wait_in_rows(
          rows,
          ncols);
      for (Eigen::Index r = 0; r < rows; r++) {
        sout.nico_hold_the_row(
            r,
            row_ops[r]);
      }
      return true;
    }
    return false;
  }
  const auto& sx = reinterpret_cast<const nico_mst_t&>(x);
  if (sx.nico_in_columns()) {
    for (Eigen::Index q = 0; q < ncols; q++) {
      if (sx.nico_operation_of_the_column(col_ns[static_cast<std::size_t>(q)] - 1) == 0) {
        return false;
      }
    }
    auto& sout = reinterpret_cast<nico_mst_t&>(out);
    sout.nico_wait(rows, ncols);
    for (Eigen::Index q = 0; q < ncols; q++) {
      const std::uintptr_t op_c
          = sx.nico_operation_of_the_column(col_ns[static_cast<std::size_t>(q)] - 1);
      ::nico::auto_chunking::operation_is_shared(op_c);
      sout.nico_hold_the_column(q, op_c);
    }
    return true;
  }
  if (sx.nico_in_rows()) {
    auto& sout = reinterpret_cast<nico_mst_t&>(out);
    sout.nico_wait_in_rows(rows, ncols);
    for (Eigen::Index i = 0; i < rows; i++) {
      auto gathered_row = ::nico::auto_chunking::indexed_row_of_a_matrix(x, i, col_ns);
      const auto& sr = reinterpret_cast<const nico_rst_t&>(gathered_row);
      if (!sr.nico_holds_an_operation()) return false;
      const std::uintptr_t op_r = sr.nico_operation();
      ::nico::auto_chunking::operation_is_shared(op_r);
      sout.nico_hold_the_row(i, op_r);
    }
    return true;
  }
  return false;
}
#endif

/**
 * Return the result of indexing the matrix with a min index
 * returning back a block of rows min:N and all cols
 *
 * Types:  matrix[min:N] = matrix
 *
 * @tparam Mat An eigen matrix or `var_value<T>` whose inner type is an Eigen
 * matrix.
 * @param[in] x matrix.
 * @param[in] name String form of expression being evaluated.
 * @param[in] idx index_min
 * @return Result of indexing matrix.
 */
template <typename Mat, require_dense_dynamic_t<Mat>* = nullptr>
inline auto rvalue(Mat&& x, const char* name, index_min idx) {
  const auto row_size = x.rows() - (idx.min_ - 1);
  math::check_range("matrix[min] row indexing", name, x.rows(), idx.min_);
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Mat>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    return nico_rows_of_a_matrix(x, idx.min_ - 1, row_size);
  } else {
#endif
  return x.bottomRows(row_size);
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

/**
 * Return the 1:max rows of a matrix.
 *
 * Types:  matrix[:max] = matrix
 *
 * @tparam Mat An eigen matrix or `var_value<T>` whose inner type is an Eigen
 * matrix.
 * @param[in] x matrix
 * @param[in] name Name of variable
 * @param[in] idx An indexing from the start of the container up to
 * the specified maximum index (inclusive).
 * @throw std::out_of_range If any of the indices are out of bounds.
 */
template <typename Mat, require_dense_dynamic_t<Mat>* = nullptr>
inline auto rvalue(Mat&& x, const char* name, index_max idx) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Mat>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    if (idx.max_ > 0) {
      math::check_range("matrix[max] row indexing", name, x.rows(), idx.max_);
      return nico_rows_of_a_matrix(x, 0, idx.max_);
    } else {
      return nico_rows_of_a_matrix(x, 0, 0);
    }
  } else {
#endif
  if (idx.max_ > 0) {
    math::check_range("matrix[max] row indexing", name, x.rows(), idx.max_);
    return x.topRows(idx.max_);
  } else {
    return x.topRows(0);
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

/**
 * Return a range of rows for a matrix.
 *
 * Types:  matrix[min_max] = matrix
 *
 * @tparam Mat An eigen matrix or `var_value<T>` whose inner type is an Eigen
 * matrix.
 * @param[in] x Dense matrix
 * @param[in] name Name of variable
 * @param[in] idx A min max index to select a range of rows.
 * @throw std::out_of_range If any of the indices are out of bounds.
 */
template <typename Mat, require_dense_dynamic_t<Mat>* = nullptr>
inline auto rvalue(Mat&& x, const char* name, index_min_max idx) {
  math::check_range("matrix[min_max] min row indexing", name, x.rows(),
                    idx.min_);
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Mat>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    if (idx.max_ >= idx.min_) {
      math::check_range("matrix[min_max] max row indexing", name, x.rows(),
                        idx.max_);
      return nico_rows_of_a_matrix(x, idx.min_ - 1, idx.max_ - idx.min_ + 1);
    } else {
      return nico_rows_of_a_matrix(x, idx.min_ - 1, 0);
    }
  } else {
#endif
  if (idx.max_ >= idx.min_) {
    math::check_range("matrix[min_max] max row indexing", name, x.rows(),
                      idx.max_);
    return x.middleRows(idx.min_ - 1, idx.max_ - idx.min_ + 1);
  } else {
    return x.middleRows(idx.min_ - 1, 0);
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

/**
 * Return the result of indexing a matrix with two min_max
 * indices, returning back a block of a matrix.
 *
 * Types:  matrix[min_max, min_max] = matrix
 *
 * @tparam Mat An eigen matrix or `var_value<T>` whose inner type is an Eigen
 * matrix.
 * @param[in] x Eigen matrix.
 * @param[in] name String form of expression being evaluated.
 * @param[in] row_idx Min max index for selecting rows.
 * @param[in] col_idx Min max index for selecting cols.
 * @return Result of indexing matrix.
 */
template <typename Mat, require_dense_dynamic_t<Mat>* = nullptr>
inline auto rvalue(Mat&& x, const char* name, index_min_max row_idx,
                   index_min_max col_idx) {
  math::check_range("matrix[min_max, min_max] min row indexing", name, x.rows(),
                    row_idx.min_);
  math::check_range("matrix[min_max, min_max] min column indexing", name,
                    x.cols(), col_idx.min_);
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Mat>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    const Eigen::Index row_start = row_idx.min_ - 1;
    const Eigen::Index col_start = col_idx.min_ - 1;
    Eigen::Index row_count = 0;
    Eigen::Index col_count = 0;
    if (row_idx.max_ >= row_idx.min_) {
      math::check_range("matrix[min_max, min_max] max row indexing", name,
                        x.rows(), row_idx.max_);
      row_count = row_idx.max_ - row_start;
    }
    if (col_idx.max_ >= col_idx.min_) {
      math::check_range("matrix[min_max, min_max] max column indexing", name,
                        x.cols(), col_idx.max_);
      col_count = col_idx.max_ - col_start;
    }
    return nico_rows_of_a_matrix(
        ::nico::auto_chunking::columns_of_a_matrix(x, col_start, col_count),
        row_start, row_count);
  } else {
#endif
  if (row_idx.max_ >= row_idx.min_ && col_idx.max_ >= col_idx.min_) {
    math::check_range("matrix[min_max, min_max] max row indexing", name,
                      x.rows(), row_idx.max_);
    math::check_range("matrix[min_max, min_max] max column indexing", name,
                      x.cols(), col_idx.max_);
    return x.block(row_idx.min_ - 1, col_idx.min_ - 1,
                   row_idx.max_ - (row_idx.min_ - 1),
                   col_idx.max_ - (col_idx.min_ - 1));
  } else if (row_idx.max_ >= row_idx.min_) {
    math::check_range("matrix[min_max, min_max] max row indexing", name,
                      x.rows(), row_idx.max_);
    return x.block(row_idx.min_ - 1, col_idx.min_ - 1,
                   row_idx.max_ - (row_idx.min_ - 1), 0);
  } else if (col_idx.max_ >= col_idx.min_) {
    math::check_range("matrix[min_max, min_max] max column indexing", name,
                      x.cols(), col_idx.max_);
    return x.block(row_idx.min_ - 1, col_idx.min_ - 1, 0,
                   col_idx.max_ - (col_idx.min_ - 1));
  } else {
    return x.block(row_idx.min_ - 1, col_idx.min_ - 1, 0, 0);
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

/**
 * Return a scalar from a matrix
 *
 * Types:  matrix[uni,uni] : scalar
 *
 * @tparam Mat An eigen matrix or `var_value<T>` whose inner type is an Eigen
 * matrix.
 * @param[in] x Matrix to index.
 * @param[in] name String form of expression being evaluated.
 * @param[in] row_idx uni index for selecting rows.
 * @param[in] col_idx uni index for selecting cols.
 * @return Result of indexing matrix.
 */
template <typename Mat, require_dense_dynamic_t<Mat>* = nullptr>
__attribute__((always_inline)) inline auto rvalue(
    Mat&& x, const char* name, index_uni row_idx, index_uni col_idx) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Mat>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    const std::uintptr_t nico_bits = *reinterpret_cast<const std::uintptr_t*>(&x);
    if (row_idx.n_ >= 1 && row_idx.n_ <= x.rows() && col_idx.n_ >= 1 && col_idx.n_ <= x.cols()) {
      if ((nico_bits & 5) == 0 && nico_bits != 0) {
        const stan::math::var_value<double>* ptr = reinterpret_cast<const stan::math::var_value<double>*>(nico_bits & ~static_cast<std::uintptr_t>(2));
        return stan::math::var_value<double>(ptr[(row_idx.n_ - 1) + (col_idx.n_ - 1) * x.rows()]);
      }
      const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& nico_ms
          = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(x);
      if (nico_ms.nico_in_rows()) {
        const std::uintptr_t nico_op = nico_ms.nico_operation_of_the_row(row_idx.n_ - 1);
        if (nico_op != 0) {
          const std::uintptr_t nico_handle = ::nico::auto_chunking::lean_read_of_a_confirmed_row(nico_op, col_idx.n_ - 1);
          if (nico_handle != 0) {
            return stan::math::var_value<double>(reinterpret_cast<stan::math::vari_value<double>*>(nico_handle));
          }
        }
      } else if (nico_ms.nico_in_columns()
                 && (nico_ms.nico_operation_of_the_column(0) & (std::uintptr_t{1} << 50)) == 0) {
        const std::uintptr_t nico_op = nico_ms.nico_operation_of_the_column(col_idx.n_ - 1);
        if (nico_op != 0) {
          const std::uintptr_t nico_handle = ::nico::auto_chunking::lean_read_of_a_confirmed_row(nico_op, row_idx.n_ - 1);
          if (nico_handle != 0) {
            return stan::math::var_value<double>(reinterpret_cast<stan::math::vari_value<double>*>(nico_handle));
          }
        }
      }
    }
  }
#endif
  math::check_range("matrix[uni,uni] row indexing", name, x.rows(), row_idx.n_);
  math::check_range("matrix[uni,uni] column indexing", name, x.cols(),
                    col_idx.n_);
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Mat>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    std::uintptr_t nico_gp_raw = 0;
    if (::nico::auto_chunking::gp_element_raw_is_read(x, row_idx.n_ - 1, col_idx.n_ - 1, nico_gp_raw)) {
      return stan::math::var_value<double>(reinterpret_cast<stan::math::vari_value<double>*>(nico_gp_raw));
    }
    if (::nico::auto_chunking::element_is_the_engines(x)) {
      std::uintptr_t nico_elem_raw = 0;
      if (::nico::auto_chunking::element_of_a_matrix_held_in_rows_raw(x, row_idx.n_ - 1, col_idx.n_ - 1,
                                                                       nico_elem_raw)) {
        return stan::math::var_value<double>(reinterpret_cast<stan::math::vari_value<double>*>(nico_elem_raw));
      }
      if (::nico::auto_chunking::can_materialize_simple_written_matrix(x)) {
        (void)x.data();
        return x.coeff(row_idx.n_ - 1, col_idx.n_ - 1);
      }
      const auto column = ::nico::auto_chunking::column_of_a_matrix(x, col_idx.n_ - 1);
      //// (cut MR1: the column read by the vector's own rvalue (above), so its lean read of a confirmed row comes
      ////  first, as for vector[uni]: a row of an operation that reads the nuisance block is its leaf (cut L1), which a
      ////  slot's table names (NB1), where element_of_a_held_vector's element read of a pre-chunk operation gave the
      ////  NL1 b marker; any other row takes that same element_of_a_held_vector in the vector's own slow path)
      // return ::nico::auto_chunking::element_of_a_held_vector(column, row_idx.n_ - 1);
      return rvalue(column, name, index_uni(row_idx.n_));
    }
  }
#endif
  return x.coeff(row_idx.n_ - 1, col_idx.n_ - 1);
}

/**
 * Return a row of an Eigen matrix with possibly unordered cells.
 *
 * Types:  matrix[uni, multi] = row vector
 *
 * @tparam EigMat Eigen type with dynamic rows and columns.
 * @tparam MultiIndex A multi index.
 * @param[in] x Matrix to index.
 * @param[in] name Name of variable
 * @param[in] row_idx uni index for selecting rows.
 * @param[in] col_idx multi index for selecting cols.
 * @throw std::out_of_range If any of the indices are out of bounds.
 */
template <typename EigMat, typename MultiIndex,
          require_eigen_dense_dynamic_t<EigMat>* = nullptr,
          require_same_t<MultiIndex, index_multi>* = nullptr>
inline auto rvalue(EigMat&& x, const char* name, index_uni row_idx,
                   MultiIndex&& col_idx) {
  math::check_range("matrix[uni, multi] row indexing", name, x.rows(),
                    row_idx.n_);
  const auto x_cols = x.cols();
  for (auto idx_i : col_idx.ns_) {
    math::check_range("matrix[uni, multi] column indexing", name, x_cols,
                      idx_i);
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<EigMat>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    using row_type = Eigen::Matrix<stan::math::var_value<double>, 1, -1>;
    const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& sx_row
        = reinterpret_cast<
            const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(x);
    const bool sx_row_is_gp = sx_row.nico_in_columns()
                              && x_cols > 0
                              && (sx_row.nico_operation_of_the_column(0) & (std::uintptr_t{1} << 50)) != 0;
    if (::nico::auto_chunking::element_is_the_engines(x) || sx_row_is_gp) {
      return ::nico::auto_chunking::indexed_row_of_a_matrix(
          x,
          row_idx.n_ - 1,
          std::forward<MultiIndex>(col_idx).ns_);
    }
    const long nico_c = static_cast<long>(col_idx.ns_.size());
    if (nico_c > 0
        && ::nico::auto_chunking::buffers_go_on_the_arena()
        && ::nico::auto_chunking::rows_are_cut(nico_c)) {
      const Eigen::Index row_zero = static_cast<Eigen::Index>(row_idx.n_ - 1);
      stan::math::var_value<double>* const kept = ::nico::auto_chunking::vars_kept_for_a_read(x_cols);
      for (Eigen::Index c = 0; c < x_cols; c++) {
        new (&kept[c]) stan::math::var_value<double>(
            x.coeff(
                row_zero,
                c));
      }
      Eigen::Matrix<stan::math::var_value<double>, -1, 1> row_in;
      reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(row_in).nico_view(
          kept,
          x_cols);
      Eigen::Matrix<stan::math::var_value<double>, -1, 1> gathered = ::nico::auto_chunking::gather_by_an_index(
          row_in,
          std::forward<MultiIndex>(col_idx).ns_);
      const auto& g_st = reinterpret_cast<
          const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(gathered);
      if (g_st.nico_holds_an_operation()) {
        Eigen::Matrix<stan::math::var_value<double>, 1, -1> row_out;
        const std::uintptr_t op_out = g_st.nico_operation();
        ::nico::auto_chunking::operation_is_shared(op_out);
        reinterpret_cast<
            Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(row_out).nico_hold(
                op_out,
                static_cast<Eigen::Index>(nico_c));
        return row_out;
      }
    }
    return row_type(stan::math::make_holder(
        [row_idx](auto&& x_ref, auto&& col_idx_inner) {
          using vec_map = Eigen::Map<const Eigen::Array<int, -1, 1>>;
          return x_ref(
              row_idx.n_ - 1,
              (vec_map(col_idx_inner.ns_.data(), col_idx_inner.ns_.size()) - 1));
        },
        stan::math::to_ref(std::forward<EigMat>(x)),
        std::forward<MultiIndex>(col_idx)));
  } else {
#endif
  return stan::math::make_holder(
      [row_idx](auto&& x_ref, auto&& col_idx_inner) {
        using vec_map = Eigen::Map<const Eigen::Array<int, -1, 1>>;
        return x_ref(
            row_idx.n_ - 1,
            (vec_map(col_idx_inner.ns_.data(), col_idx_inner.ns_.size()) - 1));
      },
      stan::math::to_ref(std::forward<EigMat>(x)),
      std::forward<MultiIndex>(col_idx));
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

/**
 * Return a column of an Eigen matrix that is a possibly non-contiguous subset
 *  of the input Eigen matrix.
 *
 * Types:  matrix[multi, uni] = vector
 *
 * @tparam EigMat Eigen type with dynamic rows and columns.
 * @tparam MultiIndex A multi index.
 * @param[in] x Matrix to index.
 * @param[in] name Name of variable
 * @param[in] row_idx multi index for selecting rows.
 * @param[in] col_idx uni index for selecting cols.
 * @throw std::out_of_range If any of the indices are out of bounds.
 */
template <typename EigMat, typename MultiIndex,
          require_eigen_dense_dynamic_t<EigMat>* = nullptr,
          require_same_t<MultiIndex, index_multi>* = nullptr>
inline auto rvalue(EigMat&& x, const char* name, MultiIndex&& row_idx,
                   index_uni col_idx) {
  math::check_range("matrix[multi, uni] column indexing", name, x.cols(),
                    col_idx.n_);
  const auto x_rows = x.rows();
#ifdef NICOSTAN_AUTO_CHUNKING
  if (!(std::is_same<std::decay_t<EigMat>,
                     Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
        && ::nico::auto_chunking::integers_are_within(row_idx.ns_, x_rows)))
#endif
  for (auto idx_i : row_idx.ns_) {
    math::check_range("matrix[uni, multi] row indexing", name, x_rows, idx_i);
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<EigMat>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    return ::nico::auto_chunking::gather_by_an_index(
        ::nico::auto_chunking::column_of_a_matrix(x, col_idx.n_ - 1), std::forward<MultiIndex>(row_idx).ns_);
  } else {
#endif
  return stan::math::make_holder(
      [col_idx](auto&& x_ref, auto&& row_idx_inner) {
        using vec_map = Eigen::Map<const Eigen::Array<int, -1, 1>>;
        return x_ref(
            (vec_map(row_idx_inner.ns_.data(), row_idx_inner.ns_.size()) - 1),
            col_idx.n_ - 1);
      },
      stan::math::to_ref(std::forward<EigMat>(x)),
      std::forward<MultiIndex>(row_idx));
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

/**
 * Return an Eigen matrix that is a possibly non-contiguous subset of the input
 *  Eigen matrix.
 *
 * Types:  matrix[multi, multi] = matrix
 *
 * @tparam EigMat An eigen matrix
 * @tparam RowMultiIndex A multi index.
 * @tparam ColMultiIndex A multi index.
 * @param[in] x Matrix to index.
 * @param[in] name String form of expression being evaluated.
 * @param[in] row_idx multi index for selecting rows.
 * @param[in] col_idx multi index for selecting cols.
 * @return Result of indexing matrix.
 */
template <typename EigMat, typename RowMultiIndex, typename ColMultiIndex,
          require_eigen_dense_dynamic_t<EigMat>* = nullptr,
          require_same_t<RowMultiIndex, index_multi>* = nullptr,
          require_same_t<ColMultiIndex, index_multi>* = nullptr>
inline auto rvalue(EigMat&& x, const char* name, RowMultiIndex&& row_idx,
                   ColMultiIndex&& col_idx) {
  const Eigen::Index rows = row_idx.ns_.size();
  const Eigen::Index cols = col_idx.ns_.size();
  const auto x_rows = x.rows();
  const auto x_cols = x.cols();
  for (auto idx_i : row_idx.ns_) {
    math::check_range("matrix[uni, multi] row indexing", name, x_rows, idx_i);
  }
  for (auto idx_j : col_idx.ns_) {
    math::check_range("matrix[uni, multi] col indexing", name, x_cols, idx_j);
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<EigMat>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    Eigen::Matrix<stan::math::var_value<double>, -1, -1> col_sel;
    if (nico_try_select_cols_of_matrix(col_sel, x, col_idx.ns_)) {
      return ::nico::auto_chunking::gather_matrix_by_an_index(
          col_sel,
          std::forward<RowMultiIndex>(row_idx).ns_);
    }
    if (rows > 0
        && cols > 0
        && ::nico::auto_chunking::buffers_go_on_the_arena()
        && ::nico::auto_chunking::rows_are_cut(static_cast<long>(rows))
        && !::nico::auto_chunking::rows_are_cut(static_cast<long>(x_rows))) {
      Eigen::Matrix<stan::math::var_value<double>, -1, -1> small_cols(
          x_rows,
          cols);
      for (Eigen::Index c = 0; c < cols; c++) {
        const Eigen::Index src_c = static_cast<Eigen::Index>(col_idx.ns_[static_cast<std::size_t>(c)] - 1);
        for (Eigen::Index r = 0; r < x_rows; r++) {
          small_cols.coeffRef(
              r,
              c) = x.coeff(
                  r,
                  src_c);
        }
      }
      return ::nico::auto_chunking::gather_matrix_by_an_index(
          small_cols,
          std::forward<RowMultiIndex>(row_idx).ns_);
    }
    return Eigen::Matrix<stan::math::var_value<double>, -1, -1>(
        stan::math::make_holder(
            [](auto&& x_ref, auto&& row_idx_inner, auto&& col_idx_inner) {
              using vec_map = Eigen::Map<const Eigen::Array<int, -1, 1>>;
              return x_ref(
                  (vec_map(row_idx_inner.ns_.data(), row_idx_inner.ns_.size()) - 1),
                  (vec_map(col_idx_inner.ns_.data(), col_idx_inner.ns_.size()) - 1));
            },
            stan::math::to_ref(std::forward<EigMat>(x)),
            std::forward<RowMultiIndex>(row_idx),
            std::forward<ColMultiIndex>(col_idx)));
  } else {
#endif
  return stan::math::make_holder(
      [](auto&& x_ref, auto&& row_idx_inner, auto&& col_idx_inner) {
        using vec_map = Eigen::Map<const Eigen::Array<int, -1, 1>>;
        return x_ref(
            (vec_map(row_idx_inner.ns_.data(), row_idx_inner.ns_.size()) - 1),
            (vec_map(col_idx_inner.ns_.data(), col_idx_inner.ns_.size()) - 1));
      },
      stan::math::to_ref(std::forward<EigMat>(x)),
      std::forward<RowMultiIndex>(row_idx),
      std::forward<ColMultiIndex>(col_idx));
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

/**
 * Return a column of a matrix with the range of the column specified
 *  by another index.
 *
 * Types:  matrix[Idx, uni] = vector
 *
 * @tparam Mat An eigen matrix or `var_value<T>` whose inner type is an Eigen
 * matrix.
 * @param[in] x matrix.
 * @param[in] name String form of expression being evaluated.
 * @param[in] row_idx index for selecting rows.
 * @param[in] col_idx uni index for selecting cols.
 */
template <typename Mat, typename Idx, require_dense_dynamic_t<Mat>* = nullptr>
inline auto rvalue(Mat&& x, const char* name, const Idx& row_idx,
                   index_uni col_idx) {
  math::check_range("matrix[..., uni] column indexing", name, x.cols(),
                    col_idx.n_);
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Mat>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                && std::is_same<std::decay_t<Idx>, index_omni>::value) {
    return ::nico::auto_chunking::column_of_a_matrix(x, col_idx.n_ - 1);
  } else if constexpr (std::is_same<std::decay_t<Mat>,
                                    Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                       && (std::is_same<std::decay_t<Idx>, index_min_max>::value
                           || std::is_same<std::decay_t<Idx>, index_min>::value
                           || std::is_same<std::decay_t<Idx>, index_max>::value)) {
    return rvalue(::nico::auto_chunking::column_of_a_matrix(x, col_idx.n_ - 1), name, row_idx);
  } else {
#endif
  return rvalue(x.col(col_idx.n_ - 1), name, row_idx);
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

/**
 * Return an Eigen matrix of possibly unordered columns with each column
 *  range specified by another index.
 *
 * Types:  matrix[Idx, multi] = matrix
 *
 * @tparam EigMat An eigen matrix
 * @tparam Idx An index type
 * @tparam MultiIndex A multi index
 * @param[in] x Eigen matrix
 * @param[in] name String form of expression being evaluated.
 * @param[in] row_idx index for selecting rows.
 * @param[in] col_idx multi index for selecting cols.
 * @return Result of indexing matrix.
 */
template <typename EigMat, typename Idx, typename MultiIndex,
          require_eigen_dense_dynamic_t<EigMat>* = nullptr,
          require_not_same_t<std::decay_t<Idx>, index_uni>* = nullptr,
          require_not_same_t<std::decay_t<Idx>, index_multi>* = nullptr,
          require_same_t<MultiIndex, index_multi>* = nullptr>
inline auto rvalue(EigMat&& x, const char* name, Idx&& row_idx,
                   MultiIndex&& col_idx) {
  const auto x_cols = x.cols();
  for (auto idx_j : col_idx.ns_) {
    math::check_range("matrix[..., multi] column indexing", name, x_cols,
                      idx_j);
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<EigMat>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    Eigen::Matrix<stan::math::var_value<double>, -1, -1> col_sel;
    if (nico_try_select_cols_of_matrix(col_sel, x, col_idx.ns_)) {
      return Eigen::Matrix<stan::math::var_value<double>, -1, -1>(
          rvalue(col_sel, name, std::forward<Idx>(row_idx)));
    }
    return Eigen::Matrix<stan::math::var_value<double>, -1, -1>(
        stan::math::make_holder(
            [name](auto&& x_ref, auto&& row_idx_inner, auto&& col_idx_inner) {
              using vec_map = Eigen::Map<const Eigen::Array<int, -1, 1>>;
              return rvalue(
                  x_ref(Eigen::all,
                        (vec_map(col_idx_inner.ns_.data(), col_idx_inner.ns_.size())
                         - 1)),
                  name, std::forward<decltype(row_idx_inner)>(row_idx_inner));
            },
            stan::math::to_ref(std::forward<EigMat>(x)), std::forward<Idx>(row_idx),
            std::forward<MultiIndex>(col_idx)));
  } else {
#endif
  return stan::math::make_holder(
      [name](auto&& x_ref, auto&& row_idx_inner, auto&& col_idx_inner) {
        using vec_map = Eigen::Map<const Eigen::Array<int, -1, 1>>;
        return rvalue(
            x_ref(Eigen::all,
                  (vec_map(col_idx_inner.ns_.data(), col_idx_inner.ns_.size())
                   - 1)),
            name, std::forward<decltype(row_idx_inner)>(row_idx_inner));
      },
      stan::math::to_ref(std::forward<EigMat>(x)), std::forward<Idx>(row_idx),
      std::forward<MultiIndex>(col_idx));
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

/**
 * Return the matrix with all columns and a slice of rows.
 *
 * Types:  matrix[Idx, omni] = matrix
 *
 * @tparam Mat An eigen matrix or `var_value<T>` whose inner type is an Eigen
 * matrix.
 * @tparam Idx An index type
 * @param[in] x type
 * @param[in] name Name of variable
 * @param[in] row_idx index for selecting rows.
 * @throw std::out_of_range If any of the indices are out of bounds.
 */
template <typename Mat, typename Idx, require_dense_dynamic_t<Mat>* = nullptr>
inline auto rvalue(Mat&& x, const char* name, Idx&& row_idx,
                   index_omni /*col_idx*/) {
  return rvalue(std::forward<Mat>(x), name, std::forward<Idx>(row_idx));
}

/**
 * Return columns min:N of the matrix with the range of the columns
 *  defined by another index.
 *
 * Types:  matrix[Idx, min] = matrix
 *
 * @tparam Mat An eigen matrix or `var_value<T>` whose inner type is an Eigen
 * matrix.
 * @tparam Idx An index.
 * @param[in] x type
 * @param[in] name Name of variable
 * @param[in] row_idx index for selecting rows.
 * @param[in] col_idx min index for selecting cols.
 * @throw std::out_of_range If any of the indices are out of bounds.
 */
template <typename Mat, typename Idx, require_dense_dynamic_t<Mat>* = nullptr>
inline auto rvalue(Mat&& x, const char* name, Idx&& row_idx,
                   index_min col_idx) {
  const Eigen::Index col_size = x.cols() - (col_idx.min_ - 1);
  math::check_range("matrix[..., min] column indexing", name, x.cols(),
                    col_idx.min_);
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Mat>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                && std::is_same<std::decay_t<Idx>, index_uni>::value) {
    math::check_range("matrix[uni, min] row indexing", name, x.rows(), row_idx.n_);
    return ::nico::auto_chunking::row_of_a_matrix_slice(x, row_idx.n_ - 1, col_idx.min_ - 1, col_size);
  } else if constexpr (std::is_same<std::decay_t<Mat>,
                                    Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                       && std::is_same<std::decay_t<Idx>, index_omni>::value) {
    return ::nico::auto_chunking::columns_of_a_matrix(x, col_idx.min_ - 1, col_size);
  } else if constexpr (std::is_same<std::decay_t<Mat>,
                                    Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    if (::nico::auto_chunking::buffers_go_on_the_arena()) {
      return Eigen::Matrix<stan::math::var_value<double>, -1, -1>(
          rvalue(::nico::auto_chunking::columns_of_a_matrix(x, col_idx.min_ - 1, col_size),
                 name, std::forward<Idx>(row_idx)));
    }
    return Eigen::Matrix<stan::math::var_value<double>, -1, -1>(
        rvalue(x.rightCols(col_size), name, std::forward<Idx>(row_idx)));
  } else {
#endif
  return rvalue(x.rightCols(col_size), name, std::forward<Idx>(row_idx));
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

/**
 * Return columns 1:max of input matrix with the range of the columns
 *  defined by another index.
 *
 * Types:  matrix[Idx, max] = matrix
 *
 * @tparam Mat An eigen matrix or `var_value<T>` whose inner type is an Eigen
 * matrix.
 * @tparam Idx An index.
 * @param[in] x Eigen type
 * @param[in] name Name of variable
 * @param[in] row_idx index for selecting rows.
 * @param[in] col_idx max index for selecting cols.
 * @throw std::out_of_range If any of the indices are out of bounds.
 */
template <typename Mat, typename Idx, require_dense_dynamic_t<Mat>* = nullptr>
inline auto rvalue(Mat&& x, const char* name, Idx&& row_idx,
                   index_max col_idx) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Mat>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                && std::is_same<std::decay_t<Idx>, index_uni>::value) {
    math::check_range("matrix[uni, max] row indexing", name, x.rows(), row_idx.n_);
    if (col_idx.max_ > 0) {
      math::check_range("matrix[..., max] column indexing", name, x.cols(), col_idx.max_);
      return ::nico::auto_chunking::row_of_a_matrix_slice(x, row_idx.n_ - 1, 0, col_idx.max_);
    }
    return ::nico::auto_chunking::row_of_a_matrix_slice(x, row_idx.n_ - 1, 0, 0);
  } else if constexpr (std::is_same<std::decay_t<Mat>,
                                    Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                       && std::is_same<std::decay_t<Idx>, index_omni>::value) {
    if (col_idx.max_ > 0) {
      math::check_range("matrix[..., max] column indexing", name, x.cols(), col_idx.max_);
      return ::nico::auto_chunking::columns_of_a_matrix(x, 0, col_idx.max_);
    }
    return ::nico::auto_chunking::columns_of_a_matrix(x, 0, 0);
  } else if constexpr (std::is_same<std::decay_t<Mat>,
                                    Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    const Eigen::Index n_cols = col_idx.max_ > 0 ? col_idx.max_ : 0;
    if (n_cols > 0) {
      math::check_range("matrix[..., max] column indexing", name, x.cols(), col_idx.max_);
    }
    if (::nico::auto_chunking::buffers_go_on_the_arena()) {
      return Eigen::Matrix<stan::math::var_value<double>, -1, -1>(
          rvalue(::nico::auto_chunking::columns_of_a_matrix(x, 0, n_cols),
                 name, std::forward<Idx>(row_idx)));
    }
    return Eigen::Matrix<stan::math::var_value<double>, -1, -1>(
        rvalue(x.leftCols(n_cols), name, std::forward<Idx>(row_idx)));
  } else {
#endif
  if (col_idx.max_ > 0) {
    math::check_range("matrix[..., max] column indexing", name, x.cols(),
                      col_idx.max_);
    return rvalue(x.leftCols(col_idx.max_), name, std::forward<Idx>(row_idx));
  } else {
    return rvalue(x.leftCols(0), name, std::forward<Idx>(row_idx));
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

/**
 * Return the result of indexing the specified matrix with a
 * min_max_index returning a block from min to max.
 *
 * Types:  matrix[Idx, min_max] = matrix
 *
 * @tparam Mat An eigen matrix or `var_value<T>` whose inner type is an Eigen
 * matrix.
 * @tparam Idx Type of index.
 * @param[in] x Matrix to index.
 * @param[in] name String form of expression being evaluated.
 * @param[in] row_idx index for selecting rows.
 * @param[in] col_idx min max index for selecting cols.
 * @return Result of indexing matrix.
 */
template <typename Mat, typename Idx, require_dense_dynamic_t<Mat>* = nullptr>
inline auto rvalue(Mat&& x, const char* name, Idx&& row_idx,
                   index_min_max col_idx) {
  math::check_range("matrix[..., min_max] min column indexing", name, x.cols(),
                    col_idx.min_);
  const Eigen::Index col_start = col_idx.min_ - 1;
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Mat>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                && std::is_same<std::decay_t<Idx>, index_omni>::value) {
    if (col_idx.max_ >= col_idx.min_) {
      math::check_range("matrix[..., min_max] max column indexing", name,
                        x.cols(), col_idx.max_);
      return ::nico::auto_chunking::columns_of_a_matrix(x, col_start, col_idx.max_ - col_start);
    }
    return ::nico::auto_chunking::columns_of_a_matrix(x, col_start, 0);
  } else if constexpr (std::is_same<std::decay_t<Mat>,
                                    Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                       && std::is_same<std::decay_t<Idx>, index_uni>::value) {
    math::check_range("matrix[uni, min_max] row indexing", name, x.rows(), row_idx.n_);
    if (col_idx.max_ >= col_idx.min_) {
      math::check_range("matrix[..., min_max] max column indexing", name, x.cols(), col_idx.max_);
      return ::nico::auto_chunking::row_of_a_matrix_slice(
          x, row_idx.n_ - 1, col_start, col_idx.max_ - col_start);
    }
    return ::nico::auto_chunking::row_of_a_matrix_slice(x, row_idx.n_ - 1, col_start, 0);
  } else if constexpr (std::is_same<std::decay_t<Mat>,
                                    Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    Eigen::Index n_cols = 0;
    if (col_idx.max_ >= col_idx.min_) {
      math::check_range("matrix[..., min_max] max column indexing", name,
                        x.cols(), col_idx.max_);
      n_cols = col_idx.max_ - col_start;
    }
    if (::nico::auto_chunking::buffers_go_on_the_arena()) {
      return Eigen::Matrix<stan::math::var_value<double>, -1, -1>(
          rvalue(::nico::auto_chunking::columns_of_a_matrix(x, col_start, n_cols),
                 name, std::forward<Idx>(row_idx)));
    }
    return Eigen::Matrix<stan::math::var_value<double>, -1, -1>(
        rvalue(x.middleCols(col_start, n_cols), name, std::forward<Idx>(row_idx)));
  } else {
#endif
  if (col_idx.max_ >= col_idx.min_) {
    math::check_range("matrix[..., min_max] max column indexing", name,
                      x.cols(), col_idx.max_);
    return rvalue(x.middleCols(col_start, col_idx.max_ - col_start), name,
                  std::forward<Idx>(row_idx));
  } else {
    return rvalue(x.middleCols(col_start, 0), name, std::forward<Idx>(row_idx));
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

/**
 * Return the result of indexing the specified array with
 * a list of indexes beginning with a single index;  the result is
 * determined recursively.  Note that arrays are represented as
 * standard library vectors.
 *
 * Types:  std::vector<T>[uni | Idx] : T[Idx]
 *
 * @tparam T Type of list elements.
 * @tparam Idxs Index list type for indexes after first index.
 * @param[in] v Container of list elements.
 * @param[in] name String form of expression being evaluated.
 * @param[in] idx1 first index.
 * @param[in] idxs remaining indices.
 * @return Result of indexing array.
 */
template <typename StdVec, typename... Idxs,
          require_std_vector_t<StdVec>* = nullptr,
          require_not_t<std::is_lvalue_reference<StdVec&&>>* = nullptr>
inline auto rvalue(StdVec&& v, const char* name, index_uni idx1,
                   Idxs&&... idxs) {
  math::check_range("array[uni, ...] index", name, v.size(), idx1.n_);
  return rvalue(std::move(v[idx1.n_ - 1]), name, std::forward<Idxs>(idxs)...);
}
//// (NicoStan, 14 Nov: decltype(auto), not auto: an element of the array itself is given by reference, never
////  copied; a value the later indexes make is returned by value as before)
template <typename StdVec, typename... Idxs,
          require_std_vector_t<StdVec>* = nullptr>
inline decltype(auto) rvalue(StdVec& v, const char* name, index_uni idx1,
                             Idxs&&... idxs) {
  math::check_range("array[uni, ...] index", name, v.size(), idx1.n_);
  return rvalue(v[idx1.n_ - 1], name, std::forward<Idxs>(idxs)...);
}

/**
 * Return the result of indexing the specified array with
 * a single index.
 *
 * Types:  std::vector<T>[uni] : T
 *
 * @tparam StdVec a standard vector
 * @param[in] v Container of list elements.
 * @param[in] name String form of expression being evaluated.
 * @param[in] idx single index
 * @return Result of indexing array.
 */
template <typename StdVec, require_std_vector_t<StdVec>* = nullptr>
inline decltype(auto) rvalue(const StdVec& v, const char* name, index_uni idx) {
  math::check_range("array[uni, ...] index", name, v.size(), idx.n_);
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<StdVec>,
                             std::vector<stan::math::var_value<double>>>::value) {
    //// (cut MR2: a held op array's lean read of a confirmed row first, as vector[uni]'s (above): its handle, with no
    ////  element read of the operation; any other read goes on as before. MR2 b: the array's operation plus one is its
    ////  first word >> 3, which nuisance_position_of_array gives and which is declared before this file)
    if (::nico::auto_chunking::is_a_held_op_array(v) && ::nico::auto_chunking::nuisance_position_of_array(v) != 0) {
      const std::uintptr_t nico_handle = ::nico::auto_chunking::lean_read_of_a_confirmed_row(static_cast<std::uintptr_t>(::nico::auto_chunking::nuisance_position_of_array(v)),
                                                                                              idx.n_ - 1);
      if (nico_handle != 0) {
        return stan::math::var_value<double>(reinterpret_cast<stan::math::vari_value<double>*>(nico_handle));
      }
    }
    if (::nico::auto_chunking::element_is_the_engines(v)) {
      //// (cut RD2 (3) b: as the column vector's)
      std::uintptr_t nico_row_raw = 0;
      if (::nico::auto_chunking::vec_collapse_read_a_row_raw_of_its_target(&v, idx.n_ - 1, nico_row_raw)) {
        return stan::math::var_value<double>(reinterpret_cast<stan::math::vari_value<double>*>(nico_row_raw));
      }
      return ::nico::auto_chunking::element_of_a_held_vector(v, idx.n_ - 1);
    }
    if (::nico::auto_chunking::is_a_nuisance_array(v)) {
      const std::size_t npos = ::nico::auto_chunking::nuisance_position_of_array(v);
      if (::nico::auto_chunking::is_col_array_row_pos(npos)) {
        return ::nico::auto_chunking::col_array_element_at(npos, idx.n_ - 1);
      }
      //// (cut NH2: an array cut by chunks is held once, in place, as the read operation of its block (the hold of
      ////  lift_or_materialize_nuisance_array, under its own gate, so only the hold runs); its word is then odd, and
      ////  the read again takes the held op array's row handle above: no leaf for each element read)
      if (::nico::auto_chunking::more_than_one_chunk() && ::nico::auto_chunking::rows_are_cut(static_cast<long>(v.size())) && !::nico::auto_chunking::inside_a_chunk() && ::nico::auto_chunking::evaluation_runs()
          && ::nico::auto_chunking::lift_or_materialize_nuisance_array(const_cast<std::vector<stan::math::var_value<double>>&>(v))) {
        return rvalue(v, name, idx);
      }
      return ::nico::auto_chunking::nuisance_value(
          npos + static_cast<std::size_t>(idx.n_ - 1));
    }
    return stan::math::var_value<double>(v[idx.n_ - 1]);
  } else {
    return (v[idx.n_ - 1]);
  }
#else
  return (v[idx.n_ - 1]);
#endif
}

template <typename StdVec, require_std_vector_t<StdVec>* = nullptr>
inline decltype(auto) rvalue(StdVec& v, const char* name, index_uni idx) {
  math::check_range("array[uni, ...] index", name, v.size(), idx.n_);
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<StdVec>,
                             std::vector<stan::math::var_value<double>>>::value) {
    //// (cut MR2 c: as the const overload above, for the non-const array stanc reads)
    if (::nico::auto_chunking::is_a_held_op_array(v) && ::nico::auto_chunking::nuisance_position_of_array(v) != 0) {
      const std::uintptr_t nico_handle = ::nico::auto_chunking::lean_read_of_a_confirmed_row(static_cast<std::uintptr_t>(::nico::auto_chunking::nuisance_position_of_array(v)),
                                                                                              idx.n_ - 1);
      if (nico_handle != 0) {
        return stan::math::var_value<double>(reinterpret_cast<stan::math::vari_value<double>*>(nico_handle));
      }
    }
    if (::nico::auto_chunking::element_is_the_engines(v)) {
      //// (cut RD2 (3) b: as the column vector's)
      std::uintptr_t nico_row_raw = 0;
      if (::nico::auto_chunking::vec_collapse_read_a_row_raw_of_its_target(&v, idx.n_ - 1, nico_row_raw)) {
        return stan::math::var_value<double>(reinterpret_cast<stan::math::vari_value<double>*>(nico_row_raw));
      }
      return ::nico::auto_chunking::element_of_a_held_vector(v, idx.n_ - 1);
    }
    if (::nico::auto_chunking::is_a_nuisance_array(v)) {
      const std::size_t npos = ::nico::auto_chunking::nuisance_position_of_array(v);
      if (::nico::auto_chunking::is_col_array_row_pos(npos)) {
        return ::nico::auto_chunking::col_array_element_at(npos, idx.n_ - 1);
      }
      //// (cut NH2: as the const overload above)
      if (::nico::auto_chunking::more_than_one_chunk() && ::nico::auto_chunking::rows_are_cut(static_cast<long>(v.size())) && !::nico::auto_chunking::inside_a_chunk() && ::nico::auto_chunking::evaluation_runs()
          && ::nico::auto_chunking::lift_or_materialize_nuisance_array(const_cast<std::vector<stan::math::var_value<double>>&>(v))) {
        return rvalue(v, name, idx);
      }
      return ::nico::auto_chunking::nuisance_value(
          npos + static_cast<std::size_t>(idx.n_ - 1));
    }
    return stan::math::var_value<double>(v[idx.n_ - 1]);
  } else {
    return (v[idx.n_ - 1]);
  }
#else
  return (v[idx.n_ - 1]);
#endif
}

template <typename StdVec, require_std_vector_t<StdVec>* = nullptr,
          require_not_t<std::is_lvalue_reference<StdVec&&>>* = nullptr>
inline auto rvalue(StdVec&& v, const char* name, index_uni idx) {
  math::check_range("array[uni, ...] index", name, v.size(), idx.n_);
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<StdVec>,
                             std::vector<stan::math::var_value<double>>>::value) {
    //// (cut MR2, MR2 b: as the overload above)
    if (::nico::auto_chunking::is_a_held_op_array(v) && ::nico::auto_chunking::nuisance_position_of_array(v) != 0) {
      const std::uintptr_t nico_handle = ::nico::auto_chunking::lean_read_of_a_confirmed_row(static_cast<std::uintptr_t>(::nico::auto_chunking::nuisance_position_of_array(v)),
                                                                                              idx.n_ - 1);
      if (nico_handle != 0) {
        return stan::math::var_value<double>(reinterpret_cast<stan::math::vari_value<double>*>(nico_handle));
      }
    }
    if (::nico::auto_chunking::element_is_the_engines(v)) {
      return ::nico::auto_chunking::element_of_a_held_vector(v, idx.n_ - 1);
    }
    if (::nico::auto_chunking::is_a_nuisance_array(v)) {
      const std::size_t npos = ::nico::auto_chunking::nuisance_position_of_array(v);
      if (::nico::auto_chunking::is_col_array_row_pos(npos)) {
        return ::nico::auto_chunking::col_array_element_at(npos, idx.n_ - 1);
      }
      //// (cut NH2: as the const overload above; v is the caller's temporary, held in place the same way)
      if (::nico::auto_chunking::more_than_one_chunk() && ::nico::auto_chunking::rows_are_cut(static_cast<long>(v.size())) && !::nico::auto_chunking::inside_a_chunk() && ::nico::auto_chunking::evaluation_runs()
          && ::nico::auto_chunking::lift_or_materialize_nuisance_array(v)) {
        return rvalue(std::move(v), name, idx);
      }
      return ::nico::auto_chunking::nuisance_value(
          npos + static_cast<std::size_t>(idx.n_ - 1));
    }
    return stan::math::var_value<double>(v[idx.n_ - 1]);
  } else {
    return std::move(v[idx.n_ - 1]);
  }
#else
  return std::move(v[idx.n_ - 1]);
#endif
}

/**
 * Return the result of indexing the specified array with
 * a list of indexes beginning with a multiple index;  the result is
 * determined recursively.  Note that arrays are represented as
 * standard library vectors.
 *
 * Types:  std::vector<T>[Idx1, Idx2] : std::vector<T>[Idx2]
 *
 * @tparam T Type of list elements.
 * @tparam Idx1 Index list type for first index.
 * @tparam Idxs Index list type for second index index.
 * @param[in] v Container of list elements.
 * @param[in] name String form of expression being evaluated.
 * @param[in] idx1 first index
 * @param[in] idxs remaining indices
 * @return Result of indexing array.
 */
template <typename StdVec, typename Idx1, typename... Idxs,
          require_std_vector_t<StdVec>* = nullptr,
          require_not_same_t<Idx1, index_uni>* = nullptr>
#ifdef NICOSTAN_AUTO_CHUNKING
inline decltype(auto) rvalue(StdVec&& v, const char* name, const Idx1& idx1,
                             Idxs&&... idxs) {
  if constexpr (sizeof...(Idxs) == 0 && std::is_lvalue_reference<StdVec>::value
                && std::is_const<std::remove_reference_t<StdVec>>::value
                && (std::is_same<value_type_t<StdVec>, int>::value
                    || std::is_same<value_type_t<StdVec>, double>::value)
                && (std::is_same<std::decay_t<Idx1>, index_min_max>::value
                    || std::is_same<std::decay_t<Idx1>, index_min>::value
                    || std::is_same<std::decay_t<Idx1>, index_max>::value)) {
    const auto index_size = rvalue_index_size(idx1, v.size());
    stan::math::check_greater_or_equal("array[..., ...] indexing", "size",
                                       index_size, 0);
    if (index_size == 0) {
      return ::nico::auto_chunking::view_of_a_range_of_an_array(v, 0, 0);
    }
    const int first = rvalue_at(0, idx1);
    const int last = rvalue_at(index_size - 1, idx1);
    const int size = static_cast<int>(v.size());
    math::check_range("array[..., ...] index", name, v.size(), first);
    math::check_range("array[..., ...] index", name, v.size(), last > size ? size + 1 : last);
    return ::nico::auto_chunking::view_of_a_range_of_an_array(v, first - 1, index_size);
  } else if constexpr (sizeof...(Idxs) == 0 && std::is_lvalue_reference<StdVec>::value
                       && std::is_const<std::remove_reference_t<StdVec>>::value
                       && std::is_same<value_type_t<StdVec>, std::vector<int>>::value
                       && std::is_same<std::decay_t<Idx1>, index_multi>::value) {
    //// (an array of arrays of integers read at an index: views of the chosen arrays' own integers side by side
    //// in storage made once, a view of those given by reference; no array made, no integer copied)
    const auto index_size = rvalue_index_size(idx1, v.size());
    stan::math::check_greater_or_equal("array[..., ...] indexing", "size",
                                       index_size, 0);
    return ::nico::auto_chunking::view_of_arrays_of_integers_chosen(
        static_cast<std::size_t>(index_size), [&](const std::size_t i) -> const std::vector<int>& {
          const int n = rvalue_at(static_cast<int>(i), idx1);
          math::check_range("array[..., ...] index", name, v.size(), n);
          return v[n - 1];
        });
  } else if constexpr (sizeof...(Idxs) == 0
                       && std::is_same<value_type_t<StdVec>, int>::value
                       && (std::is_same<std::decay_t<Idx1>, index_min_max>::value
                           || std::is_same<std::decay_t<Idx1>, index_min>::value
                           || std::is_same<std::decay_t<Idx1>, index_max>::value
                           || std::is_same<std::decay_t<Idx1>, index_multi>::value)) {
    //// (an array of integers that is not the model's own data, read at a range or at an index: the integers
    //// filled into storage made once, a view of them given by reference, no array made; Stan's checks, in
    //// Stan's order)
    const auto index_size = rvalue_index_size(idx1, v.size());
    stan::math::check_greater_or_equal("array[..., ...] indexing", "size",
                                       index_size, 0);
    return ::nico::auto_chunking::view_of_integers_filled_in(
        static_cast<std::size_t>(index_size), [&](const std::size_t i) {
          const int n = rvalue_at(static_cast<int>(i), idx1);
          math::check_range("array[..., ...] index", name, v.size(), n);
          return v[n - 1];
        });
  } else {
#else
inline auto rvalue(StdVec&& v, const char* name, const Idx1& idx1,
                   Idxs&&... idxs) {
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (sizeof...(Idxs) == 0
                && std::is_same<std::decay_t<StdVec>,
                                std::vector<stan::math::var_value<double>>>::value
                && (std::is_same<std::decay_t<Idx1>, index_min_max>::value
                    || std::is_same<std::decay_t<Idx1>, index_min>::value
                    || std::is_same<std::decay_t<Idx1>, index_max>::value)) {
    if (::nico::auto_chunking::element_is_the_engines(v)
        || ::nico::auto_chunking::is_a_nuisance_array(v)) {
      const auto index_size = rvalue_index_size(idx1, v.size());
      stan::math::check_greater_or_equal("array[..., ...] indexing", "size", index_size, 0);
      if (index_size == 0) return std::vector<stan::math::var_value<double>>{};
      const int first = rvalue_at(0, idx1);
      const int last = rvalue_at(index_size - 1, idx1);
      math::check_range("array[..., ...] index", name, v.size(), first);
      math::check_range("array[..., ...] index", name, v.size(), last);
      if (::nico::auto_chunking::is_a_nuisance_array(v)) {
        const std::size_t npos = ::nico::auto_chunking::nuisance_position_of_array(v);
        //// (a range of a nuisance array is held, whatever its size, outside a chunk: never a copy. Inside a chunk,
        ////  where the engine takes no operation, stopped by name)
        const bool held_reads_are_taken = ::nico::auto_chunking::inside_a_chunk() == false;
        if (::nico::auto_chunking::is_col_array_row_pos(npos)) {
          // std::vector<stan::math::var_value<double>> sub(static_cast<std::size_t>(index_size));
          // for (int i = 0; i < index_size; i++) {
          //   sub[static_cast<std::size_t>(i)]
          //       = ::nico::auto_chunking::col_array_element_at(
          //           npos, static_cast<Eigen::Index>(first - 1 + i));
          // }
          // return sub;
          if (held_reads_are_taken == false) {
            ::nico::auto_chunking::never_run_unchunked("rvalue array[min:max] (a range of a column of a 2-D nuisance array inside a chunk, copied whole)",
                                                       static_cast<long>(index_size));
          }
          if (!::nico::auto_chunking::rows_are_cut(static_cast<long>(index_size))
              && ::nico::auto_chunking::buffers_go_on_the_arena()
              && ::nico::auto_chunking::inside_a_chunk() == false) {
            constexpr long header_numbers
                = static_cast<long>(::nico::auto_chunking::buffer_of_vars<stan::math::var_value<double>>::header
                                    / sizeof(double));
            double* const block = ::nico::auto_chunking::numbers_kept_for_a_read(header_numbers + static_cast<long>(index_size));
            std::uint64_t* const hdr = reinterpret_cast<std::uint64_t*>(block);
            hdr[0] = 3;
            hdr[1] = static_cast<std::uint64_t>(header_numbers + static_cast<long>(index_size)) * sizeof(double);
            hdr[2] = 0;
            hdr[3] = 0;
            stan::math::var_value<double>* const elements
                = reinterpret_cast<stan::math::var_value<double>*>(block + header_numbers);
            for (int i = 0; i < index_size; i++) {
              const stan::math::var_value<double> element_of_the_column
                  = ::nico::auto_chunking::col_array_element_at(npos, static_cast<Eigen::Index>(first - 1 + i));
              new (&elements[i]) stan::math::var_value<double>(element_of_the_column);
            }
            ::nico::auto_chunking::range_of_an_array<stan::math::var_value<double>> chosen(elements, static_cast<std::size_t>(index_size));
            return static_cast<std::vector<stan::math::var_value<double>>>(std::move(chosen));
          }
          stan::math::var_value<double>* const kept_of_v
              = ::nico::auto_chunking::vars_kept_for_a_read(static_cast<long>(index_size));
          for (int i = 0; i < index_size; i++) {
            const stan::math::var_value<double> element_of_the_column
                = ::nico::auto_chunking::col_array_element_at(npos, static_cast<Eigen::Index>(first - 1 + i));
            new (&kept_of_v[i]) stan::math::var_value<double>(element_of_the_column);
          }
          const std::uintptr_t op_of_the_column
              = ::nico::auto_chunking::hold_a_read_of_the_parameters(kept_of_v, index_size, 1);
          return ::nico::auto_chunking::make_a_held_op_array(op_of_the_column, index_size);
        }
        const std::size_t base = npos + static_cast<std::size_t>(first - 1);
        // if (::nico::auto_chunking::rows_are_cut(index_size)) {
        if (held_reads_are_taken) {
          if (!::nico::auto_chunking::rows_are_cut(static_cast<long>(index_size))
              && ::nico::auto_chunking::buffers_go_on_the_arena()
              && ::nico::auto_chunking::inside_a_chunk() == false) {
            constexpr long header_numbers
                = static_cast<long>(::nico::auto_chunking::buffer_of_vars<stan::math::var_value<double>>::header
                                    / sizeof(double));
            double* const block = ::nico::auto_chunking::numbers_kept_for_a_read(header_numbers + static_cast<long>(index_size));
            std::uint64_t* const hdr = reinterpret_cast<std::uint64_t*>(block);
            hdr[0] = 3;
            hdr[1] = static_cast<std::uint64_t>(header_numbers + static_cast<long>(index_size)) * sizeof(double);
            hdr[2] = 0;
            hdr[3] = 0;
            stan::math::var_value<double>* const elements
                = reinterpret_cast<stan::math::var_value<double>*>(block + header_numbers);
            for (int i = 0; i < index_size; i++) {
              new (&elements[i]) stan::math::var_value<double>(::nico::auto_chunking::nuisance_value(base + static_cast<std::size_t>(i)));
            }
            ::nico::auto_chunking::range_of_an_array<stan::math::var_value<double>> chosen(elements, static_cast<std::size_t>(index_size));
            return static_cast<std::vector<stan::math::var_value<double>>>(std::move(chosen));
          }
          return ::nico::auto_chunking::make_a_held_op_array(::nico::auto_chunking::hold_a_read_of_the_nuisance_block(base, index_size),
                                                             index_size);
        }
        ::nico::auto_chunking::never_run_unchunked("rvalue array[min:max] (a range of a nuisance array inside a chunk, copied whole)",
                                                   static_cast<long>(index_size));
        // std::vector<stan::math::var_value<double>> sub(static_cast<std::size_t>(index_size));
        // for (int i = 0; i < index_size; i++) {
        //   sub[static_cast<std::size_t>(i)]
        //       = ::nico::auto_chunking::nuisance_value(base + static_cast<std::size_t>(i));
        // }
        // return sub;
      }
      return ::nico::auto_chunking::range_of_a_held_array(v, first - 1, index_size);
    } else if (::nico::auto_chunking::buffers_go_on_the_arena()) {
      const auto index_size = rvalue_index_size(idx1, v.size());
      if (index_size > 0
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(index_size))
          && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(index_size))) {
        const int first = rvalue_at(0, idx1);
        const int last = rvalue_at(index_size - 1, idx1);
        math::check_range("array[..., ...] index", name, v.size(), first);
        math::check_range("array[..., ...] index", name, v.size(), last);
        const auto* base_ptr = v.data() + (first - 1);
        if (::nico::auto_chunking::vars_are_deserializer_parameters(
                base_ptr, static_cast<long>(index_size))) {
          return ::nico::auto_chunking::make_a_held_op_array(
              ::nico::auto_chunking::hold_a_read_of_the_parameters(
                  base_ptr, static_cast<Eigen::Index>(index_size), 1),
              static_cast<Eigen::Index>(index_size));
        }
      }
    }
  }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (sizeof...(Idxs) == 0
                && std::is_same<std::decay_t<StdVec>,
                                std::vector<stan::math::var_value<double>>>::value
                && std::is_same<std::decay_t<Idx1>, index_multi>::value) {
    if (::nico::auto_chunking::buffers_go_on_the_arena()
        && ::nico::auto_chunking::rows_are_cut(static_cast<long>(idx1.ns_.size()))
        && (::nico::auto_chunking::element_is_the_engines(v)
            || ::nico::auto_chunking::is_a_nuisance_array(v)
            || ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(idx1.ns_.size())))) {
      return ::nico::auto_chunking::array_by_an_index(v, idx1.ns_, name);
    }
  }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr ((sizeof...(Idxs) == 0
                 || (sizeof...(Idxs) == 1
                     && (std::is_same<std::decay_t<Idxs>, index_omni>::value && ...)))
                && (std::is_same<std::decay_t<typename std::decay_t<StdVec>::value_type>,
                                 Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                    || std::is_same<std::decay_t<typename std::decay_t<StdVec>::value_type>,
                                    Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                    || std::is_same<std::decay_t<typename std::decay_t<StdVec>::value_type>,
                                    std::vector<stan::math::var_value<double>>>::value)) {
    bool nico_ok = false;
    auto nico_res = ::nico::auto_chunking::sub_array_of_held_col_array(
        v,
        idx1,
        name,
        nico_ok);
    if (nico_ok) return nico_res;
  }
  if constexpr (sizeof...(Idxs) == 1
                && (std::is_same<std::decay_t<typename std::decay_t<StdVec>::value_type>,
                                 Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                    || std::is_same<std::decay_t<typename std::decay_t<StdVec>::value_type>,
                                    Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                    || std::is_same<std::decay_t<typename std::decay_t<StdVec>::value_type>,
                                    std::vector<stan::math::var_value<double>>>::value)
                && (std::is_same<std::decay_t<Idxs>, index_uni>::value && ...)) {
    bool nico_ok = false;
    const Eigen::Index nico_col = static_cast<Eigen::Index>((idxs.n_, ...));
    auto nico_res = ::nico::auto_chunking::column_slice_of_nuisance_array(
        v,
        idx1,
        nico_col,
        name,
        nico_ok);
    if (nico_ok) return nico_res;
  }
  if constexpr (sizeof...(Idxs) == 1
                && (std::is_same<std::decay_t<typename std::decay_t<StdVec>::value_type>,
                                 Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                    || std::is_same<std::decay_t<typename std::decay_t<StdVec>::value_type>,
                                    Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                    || std::is_same<std::decay_t<typename std::decay_t<StdVec>::value_type>,
                                    std::vector<stan::math::var_value<double>>>::value)
                && ((std::is_same<std::decay_t<Idxs>, index_min_max>::value
                     || std::is_same<std::decay_t<Idxs>, index_min>::value
                     || std::is_same<std::decay_t<Idxs>, index_max>::value
                     || std::is_same<std::decay_t<Idxs>, index_multi>::value)
                    && ...)) {
    bool nico_ok = false;
    const auto& nico_col_idx = std::get<0>(
        std::tie(
            idxs...));
    auto nico_res = ::nico::auto_chunking::sub_array_of_held_col_array_cols(
        v,
        idx1,
        nico_col_idx,
        name,
        nico_ok);
    if (nico_ok) return nico_res;
  }
#endif
  using inner_type = plain_type_t<decltype(
      rvalue(v[rvalue_at(0, idx1) - 1], name, idxs...))>;
  const auto index_size = rvalue_index_size(idx1, v.size());
  stan::math::check_greater_or_equal("array[..., ...] indexing", "size",
                                     index_size, 0);
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (while an evaluation runs, outside a chunk, the array chosen is never made: an array of vars is a held read of
  ////  the vars chosen, copied into the store made once; an array of containers of vars is a range of the store made
  ////  once, after a buffer_of_vars header whose tag 3 its deallocate leaves alone. Any other array, Stan's own body)
  if (index_size > 0 && ::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::inside_a_chunk() == false) {
    if constexpr (std::is_same<inner_type, stan::math::var_value<double>>::value) {
      if (::nico::auto_chunking::rows_are_cut(static_cast<long>(index_size))) {
        stan::math::var_value<double>* const kept_of_v
            = ::nico::auto_chunking::vars_kept_for_a_read(static_cast<long>(index_size));
        for (int i = 0; i < index_size; i++) {
          const int n = rvalue_at(i, idx1);
          math::check_range("array[..., ...] index", name, v.size(), n);
          if constexpr (sizeof...(Idxs) == 0
                        && std::is_same<std::decay_t<StdVec>,
                                        std::vector<stan::math::var_value<double>>>::value) {
            new (&kept_of_v[i]) stan::math::var_value<double>(rvalue(v, name, index_uni(n)));
          } else {
            new (&kept_of_v[i]) stan::math::var_value<double>(rvalue(v[n - 1], name, idxs...));
          }
        }
        const std::uintptr_t op_of_the_chosen
            = ::nico::auto_chunking::hold_a_read_of_the_parameters(kept_of_v, index_size, 1);
        return ::nico::auto_chunking::make_a_held_op_array(op_of_the_chosen, index_size);
      }
      constexpr long header_numbers
          = static_cast<long>(::nico::auto_chunking::buffer_of_vars<stan::math::var_value<double>>::header
                              / sizeof(double));
      double* const block = ::nico::auto_chunking::numbers_kept_for_a_read(header_numbers + static_cast<long>(index_size));
      std::uint64_t* const hdr = reinterpret_cast<std::uint64_t*>(block);
      hdr[0] = 3;
      hdr[1] = static_cast<std::uint64_t>(header_numbers + static_cast<long>(index_size)) * sizeof(double);
      hdr[2] = 0;
      hdr[3] = 0;
      stan::math::var_value<double>* const elements
          = reinterpret_cast<stan::math::var_value<double>*>(block + header_numbers);
      for (int i = 0; i < index_size; i++) {
        const int n = rvalue_at(i, idx1);
        math::check_range("array[..., ...] index", name, v.size(), n);
        if constexpr (sizeof...(Idxs) == 0
                      && std::is_same<std::decay_t<StdVec>,
                                      std::vector<stan::math::var_value<double>>>::value) {
          new (&elements[i]) stan::math::var_value<double>(rvalue(v, name, index_uni(n)));
        } else {
          new (&elements[i]) stan::math::var_value<double>(rvalue(v[n - 1], name, idxs...));
        }
      }
      ::nico::auto_chunking::range_of_an_array<stan::math::var_value<double>> chosen(elements, static_cast<std::size_t>(index_size));
      return static_cast<std::vector<stan::math::var_value<double>>>(std::move(chosen));
    } else if constexpr (std::is_base_of<::nico::auto_chunking::buffer_of_vars<inner_type>,
                                         std::allocator<inner_type>>::value) {
      constexpr long header_numbers
          = static_cast<long>(::nico::auto_chunking::buffer_of_vars<inner_type>::header / sizeof(double));
      const std::size_t element_bytes = static_cast<std::size_t>(index_size) * sizeof(inner_type);
      const long element_numbers = static_cast<long>((element_bytes + sizeof(double) - 1) / sizeof(double));
      double* const block = ::nico::auto_chunking::numbers_kept_for_a_read(header_numbers + element_numbers);
      std::uint64_t* const hdr = reinterpret_cast<std::uint64_t*>(block);
      hdr[0] = 3;
      hdr[1] = static_cast<std::uint64_t>(header_numbers + element_numbers) * sizeof(double);
      hdr[2] = 0;
      hdr[3] = 0;
      inner_type* const elements = reinterpret_cast<inner_type*>(block + header_numbers);
      for (int i = 0; i < index_size; i++) {
        const int n = rvalue_at(i, idx1);
        math::check_range("array[..., ...] index", name, v.size(), n);
        new (&elements[i]) inner_type();
        elements[i] = rvalue(v[n - 1], name, idxs...);
      }
      ::nico::auto_chunking::range_of_an_array<inner_type> chosen(elements, static_cast<std::size_t>(index_size));
      return static_cast<std::vector<inner_type>>(std::move(chosen));
    }
  }
#endif
  std::vector<inner_type> result(index_size);
  if ((std::is_same<std::decay_t<Idx1>, index_min_max>::value
       || std::is_same<std::decay_t<Idx1>, index_max>::value)
      && index_size == 0) {
    return result;
  }
  for (int i = 0; i < index_size; ++i) {
    const int n = rvalue_at(i, idx1);
    math::check_range("array[..., ...] index", name, v.size(), n);
    if ((!std::is_same<std::decay_t<Idx1>, index_multi>::value)
        && std::is_rvalue_reference<StdVec>::value) {
      result[i] = rvalue(std::move(v[n - 1]), name, idxs...);
    } else {
      result[i] = rvalue(v[n - 1], name, idxs...);
    }
  }
  return result;
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

}  // namespace model
}  // namespace stan
#endif
