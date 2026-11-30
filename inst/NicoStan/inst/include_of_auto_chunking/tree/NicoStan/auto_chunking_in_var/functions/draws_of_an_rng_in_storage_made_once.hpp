#pragma once
//// The draws of an _rng whose result is an array (Stan's VectorBuilder<true, S, ...>::type when an argument is a
//// container, or the std::vector<int> of counts of multinomial_rng): written into the storage made once and given by
//// reference as a view of them, with what the engine already has for the integers of a sort or of a range
//// (range_of_an_array.hpp: range_of_an_array, integers_in_storage_made_once; numbers_in_storage_made_once, declared
//// in stan/math/prim/fun/numbers_held_in_the_storage_made_once.hpp: the numbers of the evaluation while one runs,
//// else the chain's blocks made once, else Stan's arena), so the call makes no array. Each function's own file runs
//// Stan's own checks and Stan's own draws, in Stan's order, from the same generator; the model's assign copies the
//// view into its own array, as it copies (moves) Stan's result.
#include <stan/math/prim/fun/numbers_held_in_the_storage_made_once.hpp>
#include <NicoStan/auto_chunking_in_var/range_of_an_array.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>
#include <vector>

namespace nico {
namespace chunked_functions {

//// (Rule 0's one size test, as AGENTS.md section 0 words it: a container is small only when its size is strictly less
////  than min(50, chunk_size). The engine's bigger_than_min_of_50_and_chunk_size(e) is now that strict test,
////  e >= min(50, chunk_size) (operations_piece_00.hpp:139), so e is asked as it is; the e + 1 workaround of before
////  kept as a comment)
inline bool is_not_small_by_rule_0(const long elements) {

      // return ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(elements + 1);
      return ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(elements);

}
//// (the result an _rng gives: a number as Stan gives it; an array as a reference to its view in the storage made once)
template <typename R>
struct result_of_an_rng {

      using type = R;

};
template <typename S>
struct result_of_an_rng<std::vector<S>> {

      using type = const std::vector<S>&;

};
//// (#2, 25 Nov, asked by agents 075, 076, 077, 078, 081: an _rng whose result is an Eigen vector or matrix of numbers
////  (dirichlet_rng, multi_normal*_rng, wishart*_rng, lkj_corr*_rng, gaussian_dlm_obs_rng ...) gives a view of its
////  draws in the storage made once, as the array case does; the model's assign copies the view into its own matrix)
template <int R, int C>
struct result_of_an_rng<Eigen::Matrix<double, R, C>> {

      using type = Eigen::Map<const Eigen::Matrix<double, R, C>>;

};
//// (agent 104, 25 Nov, asked by #2: an _rng whose result is an array of Eigen columns of numbers (multi_student_t_rng,
////  multi_normal_rng ... with an array of locations, Stan's StdVectorBuilder<true, Eigen::Matrix<double, -1, 1>, T>
////  type) gives a view of its draws: the array's view, its n Eigen headers and their numbers, all in the storage made
////  once (view_of_eigen_columns_of_draws below); the model's assign copies the view into its own array)
template <int R>
struct result_of_an_rng<std::vector<Eigen::Matrix<double, R, 1>>> {

      using type = const std::vector<Eigen::Matrix<double, R, 1>>&;

};
template <typename R>
using result_of_an_rng_t = typename result_of_an_rng<R>::type;
template <typename R>
struct is_an_array_of_eigen_columns_of_draws : std::false_type {};
template <int R>
struct is_an_array_of_eigen_columns_of_draws<std::vector<Eigen::Matrix<double, R, 1>>> : std::true_type {};
template <typename R>
struct is_an_array_of_draws : std::false_type {};
template <typename S>
struct is_an_array_of_draws<std::vector<S>> : std::true_type {};
template <typename R>
struct is_an_eigen_of_draws : std::false_type {};
template <int R, int C>
struct is_an_eigen_of_draws<Eigen::Matrix<double, R, C>> : std::true_type {};

//// (a rows x cols block of numbers in the storage made once, written through the Map; Stan's own body fills it in
////  Stan's order. Also the place for an _rng's own working columns (z, an LLT's factor), so nothing of K x K is made)
template <typename M>
inline Eigen::Map<M> eigen_of_draws_in_storage_made_once(const Eigen::Index rows,
                                                         const Eigen::Index cols) {

      static_assert(std::is_same<typename M::Scalar, double>::value, "draws of an Eigen result are numbers");
      const long n = static_cast<long>(rows) * static_cast<long>(cols);
      double* const numbers = ::nico::auto_chunking::numbers_in_storage_made_once(n > 0 ? n : 1L);
      return Eigen::Map<M>(numbers, rows, cols);

}

//// (n draws of type S, int or double, in the storage made once, and the place of their view: the view in the first 4
////  numbers, as integers_in_storage_made_once places it for integers)
template <typename S>
inline S* draws_in_storage_made_once(const std::size_t n,
                                     void*& place_of_the_view) {

      static_assert(std::is_same<S, int>::value || std::is_same<S, double>::value, "draws are integers or numbers");
      if constexpr (std::is_same<S, int>::value) {
            return ::nico::auto_chunking::integers_in_storage_made_once(n, place_of_the_view);
      } else {
            static_assert(sizeof(::nico::auto_chunking::range_of_an_array<double>) <= 4 * sizeof(double),
                          "the view fits in 4 numbers");
            double* const numbers = ::nico::auto_chunking::numbers_in_storage_made_once(4 + static_cast<long>(n));
            place_of_the_view = numbers;
            return numbers + 4;
      }

}
//// (the view of the n draws at first, put at its place; never destroyed, so nothing is freed through it)
template <typename S>
inline const std::vector<S>& view_of_the_draws(S* first,
                                               const std::size_t n,
                                               void* place_of_the_view) {

      return *new (place_of_the_view) ::nico::auto_chunking::range_of_an_array<S>(first, n);

}

//// n Eigen columns of k draws each, all in the storage made once, as view_of_arrays_of_integers_chosen
//// (range_of_an_array.hpp:104-120) places n views side by side: one block of numbers holds, in order, the array's view
//// (its three pointers, in the first 4 numbers), the n Eigen headers (2 numbers each: the data pointer and the rows of
//// Eigen 3.4's DenseStorage of a column with rows -1 (Eigen/src/Core/DenseStorage.h:575-578), placed with placement
//// new and never destroyed, so nothing is freed through them), then the n x k numbers. Each column's numbers start on
//// a 64-byte boundary (EIGEN_MAX_ALIGN_BYTES is at most 64), since Eigen reads a plain Matrix's heap numbers with
//// aligned packets. columns(i) is column i's numbers, for Stan's own body to write; view() the array the call gives.
//// Nothing is resized or pushed: no array and no Eigen column is constructed, only the views. Column is the element
//// type of Stan's StdVectorBuilder array (a column of doubles with rows -1; a fixed number of rows holds its numbers
//// inside the header, not taken here).
template <typename Column>
struct eigen_columns_of_draws_in_storage_made_once {

      static_assert(std::is_same<typename Column::Scalar, double>::value && Column::RowsAtCompileTime == -1
                        && Column::ColsAtCompileTime == 1,
                    "the columns of Stan's StdVectorBuilder are columns of doubles with rows -1");
      using view_of_the_columns = ::nico::auto_chunking::range_of_an_array<Column>;
      //// (Eigen's own two members of a column with rows -1, in its order)
      struct header_of_an_eigen_column {
            double* numbers;
            Eigen::Index rows;
      };
      static_assert(sizeof(header_of_an_eigen_column) == sizeof(Column)
                        && sizeof(header_of_an_eigen_column) == 2 * sizeof(double),
                    "an Eigen column is its data pointer and its rows");
      static_assert(sizeof(view_of_the_columns) == 3 * sizeof(double*), "the view of the array is three pointers");
      static constexpr long numbers_of_64_bytes = 64 / static_cast<long>(sizeof(double));

      double* place_of_the_view = nullptr;
      header_of_an_eigen_column* headers = nullptr;
      double* first_column = nullptr;
      long stride_of_a_column = 0;
      std::size_t n = 0;

      eigen_columns_of_draws_in_storage_made_once(const std::size_t n_of_columns,
                                                  const Eigen::Index k) : n(n_of_columns) {

            const long rows = static_cast<long>(k);
            //// (k rounded up to a whole number of 64-byte lines, so every column starts on a line)
            stride_of_a_column = ((rows + numbers_of_64_bytes - 1) / numbers_of_64_bytes) * numbers_of_64_bytes;
            const long n_long = static_cast<long>(n_of_columns);
            const long numbers_needed = 4 + 2 * n_long + numbers_of_64_bytes + n_long * stride_of_a_column;
            double* const numbers = ::nico::auto_chunking::numbers_in_storage_made_once(numbers_needed);
            place_of_the_view = numbers;
            headers = reinterpret_cast<header_of_an_eigen_column*>(numbers + 4);
            std::uintptr_t first = reinterpret_cast<std::uintptr_t>(numbers + 4 + 2 * n_long);
            first = (first + 63u) & ~static_cast<std::uintptr_t>(63u);
            first_column = reinterpret_cast<double*>(first);
            for (std::size_t i = 0; i < n_of_columns; i++) {
                  new (headers + i) header_of_an_eigen_column{first_column + static_cast<long>(i) * stride_of_a_column,
                                                              k};
            }

      }
      //// (column i's numbers, written through the Map)
      Eigen::Map<Column> columns(const std::size_t i) const {

            return Eigen::Map<Column>(headers[i].numbers, headers[i].rows);

      }
      //// (the array the call gives, by reference: its view put at its place, never destroyed)
      const std::vector<Column>& view() const {

            return *new (place_of_the_view) view_of_the_columns(reinterpret_cast<const Column*>(headers), n);

      }

};

}  // namespace chunked_functions
}  // namespace nico
