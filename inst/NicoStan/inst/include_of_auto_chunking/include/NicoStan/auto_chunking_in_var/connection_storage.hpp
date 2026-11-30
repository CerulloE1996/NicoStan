#pragma once

//// -------------------------------------------------------------------------------------------------------------
//// The storage of an Eigen column vector of var. A chunked expression assigned into such a vector is kept as the
//// expression (a pointer to its state), and no element of the vector ever exists: every reader goes on from the
//// expression itself, piece by piece. A parameter's vector gives its own vars (they exist); no other held vector
//// is made whole: a reader without its route gets a null pointer (counted in connection.hpp).
////
//// Same two members and the same 16 bytes as Eigen's own storage, because objects compiled without this header
//// (BridgeStan's pre-built object, NicoStan's runtime) make and pass column vectors of var into model code: a
//// vector they make is an ordinary one here, and a deferred vector never leaves model code. The deferred state
//// is the data pointer itself with its lowest bit set: the expression's state is an object the tape owns (made
//// with operator new, at least 8-byte aligned), a real element buffer is aligned too, so the bit tells them
//// apart.
////
//// Included before any Eigen::Matrix<var, -1, 1> is instantiated (the top of connection.hpp, which is the first
//// header of every auto-chunking build); it needs Eigen and the forward declaration of var_value only.
//// -------------------------------------------------------------------------------------------------------------

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/core/var_value_fwd_declare.hpp>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace nico {
namespace chunked_var {

struct chunked_state;

//// (defined in connection.hpp)
//// a parameter's own vars, or nothing (a reader whose route is not written yet, counted)
const stan::math::var_value<double>* nico_vars_of_a_held_vector(chunked_state* s);
//// nothing: a held vector is never written raw (counted)
stan::math::var_value<double>* nico_vars_to_write_of_a_held_vector(chunked_state* s);
//// the same values read in another shape (rows x cols, column-major order kept), or the first rows * cols
//// (every held container's state, read in its own column-major order, is the container's values)
chunked_state* nico_reshaped(chunked_state* s,
                             Eigen::Index rows,
                             Eigen::Index cols);

}  // namespace chunked_var
}  // namespace nico

namespace Eigen {

template <int _Options>
class DenseStorage<stan::math::var_value<double>, Dynamic, Dynamic, 1, _Options> {

      using T = stan::math::var_value<double>;
      static constexpr bool Align = (_Options & DontAlign) == 0;
      static constexpr std::uintptr_t tag = 1;

      mutable T* m_data;
      Index m_rows;

      static bool is_deferred(const T* p) {

            return (reinterpret_cast<std::uintptr_t>(p) & tag) != 0;

      }
      static nico::chunked_var::chunked_state* state_of(const T* p) {

            const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(p) & ~tag;
            return reinterpret_cast<nico::chunked_var::chunked_state*>(address);

      }
      static T* tagged(nico::chunked_var::chunked_state* s) {

            return reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(s) | tag);

      }
      void allocate(Index size) {

            m_data = size > 0 ? internal::conditional_aligned_new_auto<T, Align>(size) : nullptr;

      }
      //// the element buffer freed (nothing to free for a deferred vector: its state is the tape's)
      void release() {

            if (!is_deferred(m_data)) internal::conditional_aligned_delete_auto<T, Align>(m_data, m_rows);
            m_data = nullptr;

      }
 public:
      DenseStorage() : m_data(nullptr), m_rows(0) {}
      explicit DenseStorage(internal::constructor_without_unaligned_array_assert) : m_data(nullptr), m_rows(0) {}
      DenseStorage(Index size, Index rows, Index) : m_data(nullptr), m_rows(rows) {

            allocate(size);

      }
      DenseStorage(const DenseStorage& other) : m_data(nullptr), m_rows(other.m_rows) {

            //// (a copy of a deferred vector shares the expression; the state is never written after it is made)
            if (is_deferred(other.m_data)) {
                  m_data = other.m_data;
            } else {
                  allocate(m_rows);
                  internal::smart_copy(other.m_data, other.m_data + other.m_rows, m_data);
            }

      }
      DenseStorage& operator=(const DenseStorage& other) {

            if (this != &other) {
                  DenseStorage tmp(other);
                  this->swap(tmp);
            }
            return *this;

      }
      DenseStorage(DenseStorage&& other) noexcept : m_data(other.m_data), m_rows(other.m_rows) {

            other.m_data = nullptr;
            other.m_rows = 0;

      }
      DenseStorage& operator=(DenseStorage&& other) noexcept {

            numext::swap(m_data, other.m_data);
            numext::swap(m_rows, other.m_rows);
            return *this;

      }
      ~DenseStorage() {

            if (!is_deferred(m_data)) internal::conditional_aligned_delete_auto<T, Align>(m_data, m_rows);

      }
      void swap(DenseStorage& other) {

            numext::swap(m_data, other.m_data);
            numext::swap(m_rows, other.m_rows);

      }
      Index rows(void) const EIGEN_NOEXCEPT { return m_rows; }
      static EIGEN_CONSTEXPR Index cols(void) { return 1; }
      void conservativeResize(Index size, Index rows, Index) {

            if (is_deferred(m_data)) {
                  if (size == m_rows) return;
                  nico::chunked_var::chunked_state* s = state_of(m_data);
                  //// (fewer rows: the first rows of the same values)
                  if (size < m_rows) {
                        m_data = tagged(nico::chunked_var::nico_reshaped(s, size, 1));
                        m_rows = rows;
                        return;
                  }
                  //// (more rows: elements again, the first m_rows of them the held values, a parameter's own
                  //// vars; any other held vector has no vars to give: counted)
                  const T* first = nico::chunked_var::nico_vars_of_a_held_vector(s);
                  const Index kept = m_rows;
                  m_data = nullptr;
                  allocate(size);
                  if (first != nullptr) internal::smart_copy(first, first + kept, m_data);
                  m_rows = rows;
                  return;
            }
            m_data = internal::conditional_aligned_realloc_new_auto<T, Align>(m_data, size, m_rows);
            m_rows = rows;

      }
      EIGEN_STRONG_INLINE void resize(Index size, Index rows, Index) {

            if (size != m_rows) {
                  release();
                  allocate(size);
            }
            m_rows = rows;

      }
      const T* data() const {

            return is_deferred(m_data) ? nico::chunked_var::nico_vars_of_a_held_vector(state_of(m_data)) : m_data;

      }
      T* data() {

            return is_deferred(m_data) ? nico::chunked_var::nico_vars_to_write_of_a_held_vector(state_of(m_data))
                                       : m_data;

      }

      ////
      //// ---- Auto-chunking's own side: the expression held, set and asked for ---------------------------------
      ////
      nico::chunked_var::chunked_state* nico_deferred() const {

            return is_deferred(m_data) ? state_of(m_data) : nullptr;

      }
      //// the vector (already of the expression's rows) holds the expression and no elements
      void nico_defer(nico::chunked_var::chunked_state* s) {

            release();
            m_data = tagged(s);

      }
      //// the same, for a vector of any size so far (rows = the expression's rows)
      void nico_defer(nico::chunked_var::chunked_state* s,
                      Index rows) {

            release();
            m_data = tagged(s);
            m_rows = rows;

      }
      //// the vector is elements again, of its rows (not yet written): an ordinary vector is written into it
      void nico_undefer() {

            if (is_deferred(m_data)) allocate(m_rows);

      }
      //// the element buffer given up (its new owner frees it): the vector holds no elements until it is held
      T* nico_take_elements() {

            T* elements = is_deferred(m_data) ? nullptr : m_data;
            if (elements != nullptr) m_data = nullptr;
            return elements;

      }

};

//// -------------------------------------------------------------------------------------------------------------
//// The storage of an Eigen matrix of var: Eigen's own (DenseStorage.h 413-494) with the held state of the column
//// vector above. Same three members, same 24 bytes. A held matrix is R x C values of one state, cut by rows:
//// piece [b, e) is the (e - b) x C block, local index (r - b) + c * (e - b). Column-major only: a row-major
//// matrix of var is an ordinary one here (nico_defer is never called on it).
//// -------------------------------------------------------------------------------------------------------------
template <int _Options>
class DenseStorage<stan::math::var_value<double>, Dynamic, Dynamic, Dynamic, _Options> {

      using T = stan::math::var_value<double>;
      static constexpr bool Align = (_Options & DontAlign) == 0;
      static constexpr std::uintptr_t tag = 1;

      mutable T* m_data;
      Index m_rows;
      Index m_cols;

      static bool is_deferred(const T* p) {

            return (reinterpret_cast<std::uintptr_t>(p) & tag) != 0;

      }
      static nico::chunked_var::chunked_state* state_of(const T* p) {

            const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(p) & ~tag;
            return reinterpret_cast<nico::chunked_var::chunked_state*>(address);

      }
      static T* tagged(nico::chunked_var::chunked_state* s) {

            return reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(s) | tag);

      }
      void allocate(Index size) {

            m_data = size > 0 ? internal::conditional_aligned_new_auto<T, Align>(size) : nullptr;

      }
      //// the element buffer freed (nothing to free for a held matrix: its state is the tape's)
      void release() {

            if (!is_deferred(m_data)) {
                  internal::conditional_aligned_delete_auto<T, Align>(m_data, m_rows * m_cols);
            }
            m_data = nullptr;

      }
 public:
      DenseStorage() : m_data(nullptr), m_rows(0), m_cols(0) {}
      explicit DenseStorage(internal::constructor_without_unaligned_array_assert)
          : m_data(nullptr), m_rows(0), m_cols(0) {}
      DenseStorage(Index size, Index rows, Index cols) : m_data(nullptr), m_rows(rows), m_cols(cols) {

            allocate(size);

      }
      DenseStorage(const DenseStorage& other) : m_data(nullptr), m_rows(other.m_rows), m_cols(other.m_cols) {

            //// (a copy of a held matrix shares the state; the state is never written after it is made)
            if (is_deferred(other.m_data)) {
                  m_data = other.m_data;
            } else {
                  allocate(m_rows * m_cols);
                  internal::smart_copy(other.m_data, other.m_data + other.m_rows * other.m_cols, m_data);
            }

      }
      DenseStorage& operator=(const DenseStorage& other) {

            if (this != &other) {
                  DenseStorage tmp(other);
                  this->swap(tmp);
            }
            return *this;

      }
      DenseStorage(DenseStorage&& other) noexcept
          : m_data(other.m_data), m_rows(other.m_rows), m_cols(other.m_cols) {

            other.m_data = nullptr;
            other.m_rows = 0;
            other.m_cols = 0;

      }
      DenseStorage& operator=(DenseStorage&& other) noexcept {

            numext::swap(m_data, other.m_data);
            numext::swap(m_rows, other.m_rows);
            numext::swap(m_cols, other.m_cols);
            return *this;

      }
      ~DenseStorage() {

            if (!is_deferred(m_data)) {
                  internal::conditional_aligned_delete_auto<T, Align>(m_data, m_rows * m_cols);
            }

      }
      void swap(DenseStorage& other) {

            numext::swap(m_data, other.m_data);
            numext::swap(m_rows, other.m_rows);
            numext::swap(m_cols, other.m_cols);

      }
      Index rows(void) const EIGEN_NOEXCEPT { return m_rows; }
      Index cols(void) const EIGEN_NOEXCEPT { return m_cols; }
      //// (Eigen calls this when a column-major matrix keeps its rows: PlainObjectBase.h 1012-1017)
      void conservativeResize(Index size, Index rows, Index cols) {

            if (is_deferred(m_data)) {
                  if (rows == m_rows && cols == m_cols) return;
                  nico::chunked_var::chunked_state* s = state_of(m_data);
                  //// (the same rows, fewer columns: the first values of the same state)
                  if (rows == m_rows && cols < m_cols) {
                        m_data = tagged(nico::chunked_var::nico_reshaped(s, size, 1));
                        m_cols = cols;
                        return;
                  }
                  //// (more columns: elements again, the first m_cols columns the held values, a parameter's own
                  //// vars; any other held matrix has no vars to give: counted)
                  const T* first = nico::chunked_var::nico_vars_of_a_held_vector(s);
                  const Index kept = m_rows * numext::mini(m_cols, cols);
                  m_data = nullptr;
                  allocate(size);
                  if (first != nullptr && rows == m_rows) internal::smart_copy(first, first + kept, m_data);
                  m_rows = rows;
                  m_cols = cols;
                  return;
            }
            m_data = internal::conditional_aligned_realloc_new_auto<T, Align>(m_data, size, m_rows * m_cols);
            m_rows = rows;
            m_cols = cols;

      }
      //// (the same count in another shape is the same values in the same column-major order, as Eigen's own
      //// resize keeps its buffer: Stan's to_matrix(x, m, n) is y = x; y.resize(m, n); the state is kept)
      EIGEN_STRONG_INLINE void resize(Index size, Index rows, Index cols) {

            if (is_deferred(m_data)) {
                  if (size == m_rows * m_cols) {
                        m_rows = rows;
                        m_cols = cols;
                        return;
                  }
                  //// (another count: elements again, not yet written)
                  m_data = nullptr;
                  allocate(size);
                  m_rows = rows;
                  m_cols = cols;
                  return;
            }
            if (size != m_rows * m_cols) {
                  release();
                  allocate(size);
            }
            m_rows = rows;
            m_cols = cols;

      }
      const T* data() const {

            return is_deferred(m_data) ? nico::chunked_var::nico_vars_of_a_held_vector(state_of(m_data)) : m_data;

      }
      T* data() {

            return is_deferred(m_data) ? nico::chunked_var::nico_vars_to_write_of_a_held_vector(state_of(m_data))
                                       : m_data;

      }

      ////
      //// ---- Auto-chunking's own side: the state held, set and asked for -------------------------------------
      ////
      nico::chunked_var::chunked_state* nico_deferred() const {

            return is_deferred(m_data) ? state_of(m_data) : nullptr;

      }
      //// the matrix holds the state (rows x cols) and no elements
      void nico_defer(nico::chunked_var::chunked_state* s,
                      Index rows,
                      Index cols) {

            static_assert((_Options & RowMajor) == 0, "a held matrix is column-major");
            release();
            m_data = tagged(s);
            m_rows = rows;
            m_cols = cols;

      }
      //// the matrix is elements again, of its shape (not yet written)
      void nico_undefer() {

            if (is_deferred(m_data)) allocate(m_rows * m_cols);

      }
      //// the element buffer given up (its new owner frees it): the matrix holds no elements until it is held
      T* nico_take_elements() {

            T* elements = is_deferred(m_data) ? nullptr : m_data;
            if (elements != nullptr) m_data = nullptr;
            return elements;

      }

};

//// -------------------------------------------------------------------------------------------------------------
//// The storage of an Eigen row vector of var: Eigen's own (DenseStorage.h 498-567, one row) with the same held
//// state as a column vector of its cols() values: piece [b, e) is cols b to e - 1, read as a column of values.
//// Same two members, same 16 bytes.
//// -------------------------------------------------------------------------------------------------------------
template <int _Options>
class DenseStorage<stan::math::var_value<double>, Dynamic, 1, Dynamic, _Options> {

      using T = stan::math::var_value<double>;
      static constexpr bool Align = (_Options & DontAlign) == 0;
      static constexpr std::uintptr_t tag = 1;

      mutable T* m_data;
      Index m_cols;

      static bool is_deferred(const T* p) {

            return (reinterpret_cast<std::uintptr_t>(p) & tag) != 0;

      }
      static nico::chunked_var::chunked_state* state_of(const T* p) {

            const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(p) & ~tag;
            return reinterpret_cast<nico::chunked_var::chunked_state*>(address);

      }
      static T* tagged(nico::chunked_var::chunked_state* s) {

            return reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(s) | tag);

      }
      void allocate(Index size) {

            m_data = size > 0 ? internal::conditional_aligned_new_auto<T, Align>(size) : nullptr;

      }
      //// the element buffer freed (nothing to free for a held row vector: its state is the tape's)
      void release() {

            if (!is_deferred(m_data)) internal::conditional_aligned_delete_auto<T, Align>(m_data, m_cols);
            m_data = nullptr;

      }
 public:
      DenseStorage() : m_data(nullptr), m_cols(0) {}
      explicit DenseStorage(internal::constructor_without_unaligned_array_assert) : m_data(nullptr), m_cols(0) {}
      DenseStorage(Index size, Index, Index cols) : m_data(nullptr), m_cols(cols) {

            allocate(size);

      }
      DenseStorage(const DenseStorage& other) : m_data(nullptr), m_cols(other.m_cols) {

            //// (a copy of a held row vector shares the state; the state is never written after it is made)
            if (is_deferred(other.m_data)) {
                  m_data = other.m_data;
            } else {
                  allocate(m_cols);
                  internal::smart_copy(other.m_data, other.m_data + other.m_cols, m_data);
            }

      }
      DenseStorage& operator=(const DenseStorage& other) {

            if (this != &other) {
                  DenseStorage tmp(other);
                  this->swap(tmp);
            }
            return *this;

      }
      DenseStorage(DenseStorage&& other) noexcept : m_data(other.m_data), m_cols(other.m_cols) {

            other.m_data = nullptr;
            other.m_cols = 0;

      }
      DenseStorage& operator=(DenseStorage&& other) noexcept {

            numext::swap(m_data, other.m_data);
            numext::swap(m_cols, other.m_cols);
            return *this;

      }
      ~DenseStorage() {

            if (!is_deferred(m_data)) internal::conditional_aligned_delete_auto<T, Align>(m_data, m_cols);

      }
      void swap(DenseStorage& other) {

            numext::swap(m_data, other.m_data);
            numext::swap(m_cols, other.m_cols);

      }
      static EIGEN_CONSTEXPR Index rows(void) EIGEN_NOEXCEPT { return 1; }
      Index cols(void) const EIGEN_NOEXCEPT { return m_cols; }
      void conservativeResize(Index size, Index, Index cols) {

            if (is_deferred(m_data)) {
                  if (size == m_cols) return;
                  nico::chunked_var::chunked_state* s = state_of(m_data);
                  //// (fewer values: the first values of the same state)
                  if (size < m_cols) {
                        m_data = tagged(nico::chunked_var::nico_reshaped(s, size, 1));
                        m_cols = cols;
                        return;
                  }
                  //// (more values: elements again, the first m_cols of them the held values, a parameter's own
                  //// vars; any other held row vector has no vars to give: counted)
                  const T* first = nico::chunked_var::nico_vars_of_a_held_vector(s);
                  const Index kept = m_cols;
                  m_data = nullptr;
                  allocate(size);
                  if (first != nullptr) internal::smart_copy(first, first + kept, m_data);
                  m_cols = cols;
                  return;
            }
            m_data = internal::conditional_aligned_realloc_new_auto<T, Align>(m_data, size, m_cols);
            m_cols = cols;

      }
      EIGEN_STRONG_INLINE void resize(Index size, Index, Index cols) {

            if (size != m_cols) {
                  release();
                  allocate(size);
            }
            m_cols = cols;

      }
      const T* data() const {

            return is_deferred(m_data) ? nico::chunked_var::nico_vars_of_a_held_vector(state_of(m_data)) : m_data;

      }
      T* data() {

            return is_deferred(m_data) ? nico::chunked_var::nico_vars_to_write_of_a_held_vector(state_of(m_data))
                                       : m_data;

      }

      ////
      //// ---- Auto-chunking's own side: the state held, set and asked for -------------------------------------
      ////
      nico::chunked_var::chunked_state* nico_deferred() const {

            return is_deferred(m_data) ? state_of(m_data) : nullptr;

      }
      //// the row vector holds the state (its cols values) and no elements
      void nico_defer(nico::chunked_var::chunked_state* s,
                      Index cols) {

            release();
            m_data = tagged(s);
            m_cols = cols;

      }
      //// the row vector is elements again, of its cols (not yet written)
      void nico_undefer() {

            if (is_deferred(m_data)) allocate(m_cols);

      }

};

}  // namespace Eigen

//// (nothing here names Eigen::Matrix of var itself: those types are instantiated only once var and Stan's
////  NumTraits of var are complete; the accessors of their storage, storage_of, are in connection.hpp)
