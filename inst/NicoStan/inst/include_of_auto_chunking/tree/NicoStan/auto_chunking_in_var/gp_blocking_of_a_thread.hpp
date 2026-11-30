#pragma once
//// ---- the blocking of a hardware thread for Eigen's own blocked product (Eigen::internal::
//// general_matrix_matrix_product), taken by the GP's products of an A1 / A2 build (gp_gemm_update): three block
//// sizes from the caches of the machine and two packing buffers, made when the thread's first product comes and kept
//// to its end, so nothing is allocated after the first gradient. Eigen's run takes kc as it is, min(rows, mc) and
//// min(cols, nc), and packs into the two buffers when they are there (GeneralMatrixMatrix.h of Eigen 3.4.0, lines
//// 76-78 and 163-167), so the one blocking serves every product of the thread.
////   kc: the depth of a block as Eigen's own computeProductBlockingSizes gives it for a long product (its rule for
////       the L1, a panel of mr rows of the packed left side and nr columns of the packed right side, with the factor
////       of 4 it puts on the L1 under AVX-512: GeneralBlockPanelKernel.h of Eigen 3.4.0, lines 135-144 and 219)
////   nc: the largest multiple of nr with kc x nc doubles in half of the L2 of a hardware thread (the L2 of a core over
////       its two threads, as the chunk count takes it), so the packed right block stays in the L2 while it is swept
////   mc: the largest multiple of 24 with mc x kc doubles in the thread's share of the L3 (the L3 of its CPU over the CPUs that
////       share it), so the packed left block stays in the L3 while it is read once a block of nc columns
//// (included inside the namespace of operations.hpp, after Eigen, <cstdio>, <cstdlib> and <algorithm>)
struct gp_block_sizes {

      ::Eigen::Index kc;
      ::Eigen::Index mc;
      ::Eigen::Index nc;

};
//// (cut MW1: the machine's block sizes and the blocking object below have no caller; every packed product takes
////  Eigen's own blocks capped by cap_the_blocking_by_one_chunk. Kept as old routes are, out of the build)
#if 0
//// (the share of a CPU in the L3 it sits under: the size of CPU 0's L3 over the CPUs that share it, both from the
//// kernel's lists; Eigen's l3CacheSize() reads CPUID, which gives the L3 of the whole socket on the HPC's EPYC, 384 MiB
//// for twelve L3 of 32 MiB; Eigen's L3 over 16 CPUs when the lists cannot be read)
inline long gp_share_of_the_l3_of_a_cpu() {

      long bytes = 0;
      long cpus = 0;
      long level = 0;
      char text[4096];
      std::FILE* f = std::fopen("/sys/devices/system/cpu/cpu0/cache/index3/level", "r");
      if (f != nullptr) {
            if (std::fgets(text, sizeof(text), f) != nullptr) level = std::strtol(text, nullptr, 10);
            std::fclose(f);
      }
      f = std::fopen("/sys/devices/system/cpu/cpu0/cache/index3/size", "r");
      if (f != nullptr) {
            if (std::fgets(text, sizeof(text), f) != nullptr) {
                  char* q = nullptr;
                  bytes = std::strtol(text, &q, 10);
                  if (*q == 'K') bytes *= 1024L;
                  if (*q == 'M') bytes *= 1024L * 1024L;
            }
            std::fclose(f);
      }
      f = std::fopen("/sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list", "r");
      if (f != nullptr) {
            if (std::fgets(text, sizeof(text), f) != nullptr) {
                  const char* p = text;
                  while (*p >= '0' && *p <= '9') {
                        char* q = nullptr;
                        const long a = std::strtol(p, &q, 10);
                        long b = a;
                        if (*q == '-') b = std::strtol(q + 1, &q, 10);
                        cpus += b - a + 1;
                        p = (*q == ',') ? q + 1 : q;
                  }
            }
            std::fclose(f);
      }
      if (level == 3 && bytes > 0 && cpus > 0) return bytes / cpus;
      return static_cast<long>(::Eigen::l3CacheSize()) / 16L;

}
inline gp_block_sizes gp_block_sizes_of_this_machine() {

      static const gp_block_sizes sizes = []() {
            using traits = ::Eigen::internal::gebp_traits<double, double>;
            constexpr long nr = traits::nr;
            constexpr long bytes = static_cast<long>(sizeof(double));
            const long l2 = static_cast<long>(::Eigen::l2CacheSize());
            gp_block_sizes z;
            ::Eigen::Index k = ::Eigen::Index(1) << 20;
            ::Eigen::Index m = ::Eigen::Index(1) << 20;
            ::Eigen::Index n = ::Eigen::Index(1) << 20;
            ::Eigen::internal::computeProductBlockingSizes<double, double, 1>(k, m, n, ::Eigen::Index(1));
            z.kc = std::max(static_cast<long>(k), 8L);
            z.nc = std::max(((l2 / 4L) / (z.kc * bytes)) / nr * nr, nr);
            z.mc = std::max((gp_share_of_the_l3_of_a_cpu() / (z.kc * bytes)) / 24L * 24L, 24L);
            return z;
      }();
      return sizes;

}
struct gp_blocking_of_a_thread : ::Eigen::internal::level3_blocking<double, double> {

      ::Eigen::Index numbers_of_a = 0;
      ::Eigen::Index numbers_of_b = 0;
      gp_blocking_of_a_thread() {
            const gp_block_sizes z = gp_block_sizes_of_this_machine();
            this->m_kc = z.kc;
            this->m_mc = z.mc;
            this->m_nc = z.nc;
            numbers_of_a = z.mc * z.kc;
            numbers_of_b = z.kc * z.nc;
            this->m_blockA = ::Eigen::internal::aligned_new<double>(static_cast<std::size_t>(numbers_of_a));
            this->m_blockB = ::Eigen::internal::aligned_new<double>(static_cast<std::size_t>(numbers_of_b));
      }
      ~gp_blocking_of_a_thread() {
            ::Eigen::internal::aligned_delete(this->m_blockA, static_cast<std::size_t>(numbers_of_a));
            ::Eigen::internal::aligned_delete(this->m_blockB, static_cast<std::size_t>(numbers_of_b));
      }
      gp_blocking_of_a_thread(const gp_blocking_of_a_thread&) = delete;
      gp_blocking_of_a_thread& operator=(const gp_blocking_of_a_thread&) = delete;

};
struct the_gp_blocking_of_the_chain {};
__attribute__((noinline)) inline gp_blocking_of_a_thread& the_gp_blocking_of_this_thread() {

      //// (made once for the chain, the first time it is asked for, in the chain's workspace)
      return ::nico::made_once_per_chain::object_made_once<gp_blocking_of_a_thread, the_gp_blocking_of_the_chain>();

}
#endif
