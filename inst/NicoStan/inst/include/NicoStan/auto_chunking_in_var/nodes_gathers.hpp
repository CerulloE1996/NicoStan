#pragma once
////
//// ---- Nodes of the gathers ----
////
//// x[idx] (idx an integer array of R rows, x a stored container of var with J rows) is a leaf of R rows: each
//// chunk reads only its own rows' x[idx[i]]. The leaf holds min(R, J) vari pointers and partials, never more:
////   - R > J: x's own J varis; the backward adds each row's gradient into x's partial at idx[i] (the
////     scatter-add), and x's partials are cut into reduce_sum_static's pieces of ceiling(J / N_chunks) rows;
////   - R <= J (a few rows of a long x, e.g. the rows of one chunk): one vari pointer and one partial per row
////     read, as Stan holds one vari per element of x[idx]; rows that read the same element of x add into its
////     adjoint.
//// x is never copied: only vari pointers and, for R > J, the R integer indices, on the arena.
////
#include <stan/model/indexing/index.hpp>
#include <stan/math/prim/err/check_range.hpp>

namespace nico {
namespace chunked_var {

struct gather_leaf : public leaf {

      int* idx_;

      //// idx_ only when R > J (the partials are x's J rows); nullptr when R <= J (one partial per row read)
      gather_leaf(int R, int J, int capacity)
          : leaf(R, capacity, R > J ? J : R, true), idx_(R > J ? nico_arena_array<int>(R) : nullptr) {}
      void forward(int b, int n) override {

            if (idx_ != nullptr) {
                  for (int k = 0; k < n; ++k) val_[k] = varis_[idx_[b + k]]->val_;
            } else {
                  for (int k = 0; k < n; ++k) val_[k] = varis_[b + k]->val_;
            }

      }
      void backward(int b, int n) override {

            if (partials_ == nullptr) {
                  if (idx_ != nullptr) {
                        for (int k = 0; k < n; ++k) varis_[idx_[b + k]]->adj_ += grad_[k];
                  } else {
                        for (int k = 0; k < n; ++k) varis_[b + k]->adj_ += grad_[k];
                  }
            } else if (idx_ != nullptr) {
                  for (int k = 0; k < n; ++k) partials_[idx_[b + k]] += grad_[k];
            } else {
                  for (int k = 0; k < n; ++k) partials_[b + k] += grad_[k];
            }

      }

};

//// the gather of column col of x (col = 0 for a vector) at the 1-based rows of idx, with Stan's own range checks
template <typename X>
inline chunked_vector nico_gather(const X& x,
                                  int col,
                                  const char* name,
                                  const stan::model::index_multi& idx,
                                  const char* message_of_the_check) {

      const int R = static_cast<int>(idx.ns_.size());
      const int J = static_cast<int>(x.rows());
      gather_leaf* gathered = nico_arena_new<gather_leaf>(R, J, nico_capacity_for(R));
      chunked_vector out = nico_make_chunked(gathered);
      const pieces_t& rows = out.functor().s_->pieces;
      for (int c = 0; c < rows.n_pieces; ++c) {
            const int b = rows.begin[c];
            const int n = rows.size[c];
            for (int k = 0; k < n; ++k) {
                  const int i = idx.ns_[b + k];
                  stan::math::check_range(message_of_the_check, name, J, i);
                  if (gathered->idx_ != nullptr) {
                        gathered->idx_[b + k] = i - 1;
                  } else {
                        gathered->varis_[b + k] = x.coeff(i - 1, col).vi_;
                  }
            }
      }
      //// (R > J: the pointers of x's own J varis, piece by piece)
      if (gathered->idx_ != nullptr) {
            const pieces_t& rows_of_x = gathered->partial_pieces_;
            for (int c = 0; c < rows_of_x.n_pieces; ++c) {
                  const int b = rows_of_x.begin[c];
                  const int n = rows_of_x.size[c];
                  for (int k = 0; k < n; ++k) gathered->varis_[b + k] = x.coeff(b + k, col).vi_;
            }
      }
      return out;

}

////
//// ---- The hooks' bodies ----
////
template <typename X, typename I>
template <typename V, typename J>
auto hook<tag_gather_vector, X, I>::apply(const V& x, const char* name, const J& idx) {

      return nico_gather(x, 0, name, idx, "vector[multi] indexing");

}

template <typename X, typename I, typename U>
template <typename V, typename J, typename K>
auto hook<tag_gather_matrix_column, X, I, U>::apply(const V& x,
                                                    const char* name,
                                                    const J& row_idx,
                                                    const K& col_idx) {

      const int n_cols = static_cast<int>(x.cols());
      stan::math::check_range("matrix[multi, uni] column indexing", name, n_cols, col_idx.n_);
      return nico_gather(x, col_idx.n_ - 1, name, row_idx, "matrix[uni, multi] row indexing");

}

}  // namespace chunked_var
}  // namespace nico

////
//// ---- The gathers of stan::model: taken over only for the types above, more specialised than Stan's own ----
////
namespace stan {
namespace model {

template <typename EigVec,
          std::enable_if_t<::nico::chunked_var::hook<::nico::chunked_var::tag_gather_vector, EigVec,
                                                     index_multi>::takes_over>* = nullptr>
inline auto rvalue(EigVec&& v, const char* name, index_multi&& idx) {

      using the_hook = ::nico::chunked_var::hook<::nico::chunked_var::tag_gather_vector, EigVec, index_multi>;
      return the_hook::apply(v, name, idx);

}

template <typename EigMat,
          std::enable_if_t<::nico::chunked_var::hook<::nico::chunked_var::tag_gather_matrix_column, EigMat,
                                                     index_multi, index_uni>::takes_over>* = nullptr>
inline auto rvalue(EigMat&& x, const char* name, index_multi&& row_idx, index_uni col_idx) {

      using the_hook = ::nico::chunked_var::hook<::nico::chunked_var::tag_gather_matrix_column, EigMat,
                                                 index_multi, index_uni>;
      return the_hook::apply(x, name, row_idx, col_idx);

}

}  // namespace model
}  // namespace stan
