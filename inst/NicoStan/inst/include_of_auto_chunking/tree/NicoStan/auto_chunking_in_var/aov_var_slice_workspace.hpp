#pragma once

//// -------------------------------------------------------------------------------------
//// Persistent per-chain workspace for chunked array-of-vectors stan::math::var slices.
//// Allocated once per chain and reused across sub-chunks, chunks, and gradient calls.

template <typename Vec>
struct aov_var_slice_slot_entry {
      int k_len = -1;
      std::vector<Vec> buf;
};

template <typename Vec>
struct aov_var_slice_cache {
      static constexpr int max_slots = 8;
      static constexpr int max_k_buckets = 4;
      aov_var_slice_slot_entry<Vec> entries[max_slots][max_k_buckets];
      int next_bucket[max_slots] = {};
};

template <typename Vec>
struct aov_var_slice_cache_tag {};

template <typename Vec>
inline std::vector<Vec>& persistent_aov_var_slice_buf(const int slot,
                                                      const long sub_n,
                                                      const int K) {

      constexpr int R_ct = Vec::RowsAtCompileTime;
      aov_var_slice_cache<Vec>& cache
          = ::nico::made_once_per_chain::object_made_once<
              aov_var_slice_cache<Vec>,
              aov_var_slice_cache_tag<Vec>>();
      const int s = (slot >= 0 && slot < aov_var_slice_cache<Vec>::max_slots) ? slot : 0;
      aov_var_slice_slot_entry<Vec>* chosen = nullptr;
      for (int b = 0; b < aov_var_slice_cache<Vec>::max_k_buckets; b++) {
            if (cache.entries[s][b].k_len == K) {
                  chosen = &cache.entries[s][b];
                  break;
            }
      }
      if (chosen == nullptr) {
            for (int b = 0; b < aov_var_slice_cache<Vec>::max_k_buckets; b++) {
                  if (cache.entries[s][b].k_len < 0) {
                        chosen = &cache.entries[s][b];
                        chosen->k_len = K;
                        break;
                  }
            }
      }
      if (chosen == nullptr) {
            const int b = cache.next_bucket[s] % aov_var_slice_cache<Vec>::max_k_buckets;
            cache.next_bucket[s] = b + 1;
            chosen = &cache.entries[s][b];
            chosen->k_len = K;
      }
      std::vector<Vec>& buf = chosen->buf;
      //// (sized by the sizing gradients before the seal; more rows, or another K, after it is an error naming it)
      if (::nico::made_once_per_chain::state_of_this_chain().is_sealed
          && ((static_cast<long>(buf.size()) < sub_n)
              || (sub_n > 0 && buf[0].size() != K))) {
            throw std::runtime_error("auto-chunking: the var slices of an array of vectors asked for "
                                     + std::to_string(sub_n)
                                     + " x "
                                     + std::to_string(K)
                                     + " during sampling, outside the workspace of the chain made once before"
                                     + " sampling");
      }
      if (static_cast<long>(buf.size()) < sub_n) {
            buf.resize(static_cast<std::size_t>(sub_n));
      }
      for (long i = 0; i < sub_n; i++) {
            if (buf[static_cast<std::size_t>(i)].size() != K) {
                  if (::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
                        throw std::runtime_error("auto-chunking: the stan::math::var slices of an array of vectors asked for "
                                                 + std::to_string(sub_n)
                                                 + " x "
                                                 + std::to_string(K)
                                                 + " during sampling, outside the workspace of the chain made once before"
                                                 + " sampling");
                  }
                  buf[static_cast<std::size_t>(i)].resize(R_ct == 1 ? 1 : K, R_ct == 1 ? K : 1);
            }
      }
      return buf;

}
