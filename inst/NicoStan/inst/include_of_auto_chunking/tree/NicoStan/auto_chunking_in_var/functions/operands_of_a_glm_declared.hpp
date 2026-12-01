#pragma once
//// What the entries of the GLM densities (bernoulli_logit_glm_lpmf, binomial_logit_glm_lpmf,
//// categorical_logit_glm_lpmf) read to choose the route chunk by chunk (his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): the kinds of operands the GLM files run chunk by chunk take.
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <type_traits>
#include <vector>

namespace nico {
namespace auto_chunking {

//// (Rule 0's one size test, defined in the engine, operations_piece_00.hpp)
inline bool bigger_than_min_of_50_and_chunk_size(const long elements);

}  // namespace auto_chunking
namespace chunked_functions {

//// (the matrix x of a GLM as data, read in place, column-major: x(i, j) = x.data()[i + j * rows]; a plain matrix of
////  numbers or a map of one with no stride; never a matrix of vars, and never an expression)
template <typename T>
struct is_a_data_matrix_read_in_place {

      using D = std::decay_t<T>;
      static constexpr bool value = std::is_same<D, Eigen::Matrix<double, -1, -1>>::value
          || std::is_same<D, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value
          || std::is_same<D, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value;

};
//// (integers read through Stan's scalar_seq_view: an int, a std::vector<int>, or a plain column / map of ints)
template <typename T>
struct holds_integers {

      using D = std::decay_t<T>;
      static constexpr bool value = std::is_same<D, int>::value || std::is_same<D, std::vector<int>>::value
          || std::is_same<D, Eigen::Matrix<int, -1, 1>>::value
          || std::is_same<D, Eigen::Map<const Eigen::Matrix<int, -1, 1>>>::value
          || std::is_same<D, Eigen::Map<Eigen::Matrix<int, -1, 1>>>::value;

};
//// (a plain matrix of numbers or of vars: the weights of categorical_logit_glm_lpmf)
template <typename T>
struct is_a_plain_matrix {

      using D = std::decay_t<T>;
      using S = stan::scalar_type_t<D>;
      static constexpr bool value = ((std::is_same<S, double>::value || stan::is_var<S>::value)
          && std::is_same<D, Eigen::Matrix<S, -1, -1>>::value)
          || std::is_same<D, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
          || std::is_same<D, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value;

};

}  // namespace chunked_functions
}  // namespace nico
