#pragma once
//
// -| --------- OS-portable L2 cache size per hardware thread (Linux, macOS, Windows, fallback) ---------------
//
//// Detects the L2 cache size shared by the hardware threads on one core, divided by the number of hardware
//// threads sharing that L2 cache (bytes per hardware thread, matching NicoStan's L2_cache_bytes_per_hardware_thread).
//// Queried once per process and cached in a function-local static (zero overhead during sampling).
//
// -----------------------------------------------------------------------------------------------------------

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>

#if defined(__linux__)
#include <unistd.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <vector>
#endif

namespace nico::math {

inline std::size_t parse_cache_size_string_to_bytes(const std::string& text) {

    std::size_t i = 0;
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
    std::size_t value = 0;
    bool has_digits = false;
    while (i < text.size() && std::isdigit(static_cast<unsigned char>(text[i]))) {
        has_digits = true;
        value = value * 10 + static_cast<std::size_t>(text[i] - '0');
        ++i;
    }
    if (!has_digits || value == 0) return 0;
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
    if (i < text.size()) {
        const char suffix = static_cast<char>(std::toupper(static_cast<unsigned char>(text[i])));
        if (suffix == 'K') return value * static_cast<std::size_t>(1024);
        if (suffix == 'M') return value * static_cast<std::size_t>(1024) * static_cast<std::size_t>(1024);
        if (suffix == 'G') return value * static_cast<std::size_t>(1024) * static_cast<std::size_t>(1024)
                                        * static_cast<std::size_t>(1024);
    }
    return value;

}

inline std::size_t count_cpus_in_linux_cpu_list(const std::string& text) {

    std::size_t total = 0;
    std::size_t pos = 0;
    while (pos < text.size()) {
        while (pos < text.size() && (std::isspace(static_cast<unsigned char>(text[pos])) || text[pos] == ',')) {
            ++pos;
        }
        if (pos >= text.size()) break;
        std::size_t a = 0;
        bool has_a = false;
        while (pos < text.size() && std::isdigit(static_cast<unsigned char>(text[pos]))) {
            has_a = true;
            a = a * 10 + static_cast<std::size_t>(text[pos] - '0');
            ++pos;
        }
        if (!has_a) break;
        if (pos < text.size() && text[pos] == '-') {
            ++pos;
            std::size_t b = 0;
            bool has_b = false;
            while (pos < text.size() && std::isdigit(static_cast<unsigned char>(text[pos]))) {
                has_b = true;
                b = b * 10 + static_cast<std::size_t>(text[pos] - '0');
                ++pos;
            }
            if (has_b && b >= a) total += (b - a + 1);
            else total += 1;
        } else {
            total += 1;
        }
        while (pos < text.size() && text[pos] != ',') ++pos;
    }
    return total;

}

inline std::size_t detect_L2_cache_bytes_per_hardware_thread() {

    static constexpr std::size_t FALLBACK_L2_BYTES_PER_THREAD = 262144;   // 256 KB

#if defined(__linux__)
    std::size_t smallest_l2_per_thread = 0;
    const long n_cpus_conf = sysconf(_SC_NPROCESSORS_CONF);
    const long max_cpu = (n_cpus_conf > 0 && n_cpus_conf < 4096) ? n_cpus_conf : 1;
    for (long cpu = 0; cpu < max_cpu; cpu++) {
        const std::string cpu_cache = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cache/";
        for (int index = 0; index < 16; index++) {
            const std::string base = cpu_cache + "index" + std::to_string(index) + "/";
            std::ifstream level_file(base + "level");
            if (!level_file.is_open()) continue;
            int level = 0;
            level_file >> level;
            if (level != 2) continue;

            std::ifstream type_file(base + "type");
            std::string type;
            if (type_file.is_open()) type_file >> type;
            if (!type.empty() && type != "Unified" && type != "Data") continue;

            std::ifstream size_file(base + "size");
            std::string size_str;
            if (!size_file.is_open()) continue;
            size_file >> size_str;
            const std::size_t l2_bytes = parse_cache_size_string_to_bytes(size_str);
            if (l2_bytes == 0) continue;

            std::size_t shared_threads = 1;
            std::ifstream shared_file(base + "shared_cpu_list");
            if (shared_file.is_open()) {
                std::string shared_str;
                std::getline(shared_file, shared_str);
                const std::size_t counted = count_cpus_in_linux_cpu_list(shared_str);
                if (counted >= 1) shared_threads = counted;
            }
            const std::size_t per_thread = l2_bytes / shared_threads;
            if (per_thread > 0 && (smallest_l2_per_thread == 0 || per_thread < smallest_l2_per_thread)) {
                smallest_l2_per_thread = per_thread;
            }
        }
    }
    if (smallest_l2_per_thread > 0) return smallest_l2_per_thread;

#if defined(_SC_LEVEL2_CACHE_SIZE)
    const long sc_l2 = sysconf(_SC_LEVEL2_CACHE_SIZE);
    if (sc_l2 > 0) {
        std::size_t threads_per_core = 1;
        std::ifstream sib_file("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list");
        if (sib_file.is_open()) {
            std::string sib_str;
            std::getline(sib_file, sib_str);
            const std::size_t counted = count_cpus_in_linux_cpu_list(sib_str);
            if (counted >= 1) threads_per_core = counted;
        }
        return static_cast<std::size_t>(sc_l2) / threads_per_core;
    }
#endif

#elif defined(__APPLE__)
    // Apple Silicon (P-core L2 shared across cpusperl2 cores; hw.perflevel0.l2cachesize is a 32-bit int)
    std::int32_t l2_bytes_32 = 0;
    std::size_t sz32 = sizeof(l2_bytes_32);
    if (sysctlbyname("hw.perflevel0.l2cachesize", &l2_bytes_32, &sz32, nullptr, 0) == 0 && l2_bytes_32 > 0) {
        std::int32_t cpus_per_l2 = 1;
        std::size_t sz_c = sizeof(cpus_per_l2);
        if (sysctlbyname("hw.perflevel0.cpusperl2", &cpus_per_l2, &sz_c, nullptr, 0) != 0 || cpus_per_l2 < 1) {
            cpus_per_l2 = 1;
        }
        return static_cast<std::size_t>(l2_bytes_32) / static_cast<std::size_t>(cpus_per_l2);
    }
    //// Intel macOS
    std::uint64_t l2_bytes = 0;
    std::size_t sz = sizeof(l2_bytes);
    if (sysctlbyname("hw.l2cachesize", &l2_bytes, &sz, nullptr, 0) == 0 && l2_bytes > 0) {
        std::int32_t logical_cpus = 1;
        std::int32_t physical_cpus = 1;
        std::size_t sz_i = sizeof(logical_cpus);
        if (sysctlbyname("hw.logicalcpu", &logical_cpus, &sz_i, nullptr, 0) != 0 || logical_cpus < 1) {
            logical_cpus = 1;
        }
        sz_i = sizeof(physical_cpus);
        if (sysctlbyname("hw.physicalcpu", &physical_cpus, &sz_i, nullptr, 0) != 0 || physical_cpus < 1) {
            physical_cpus = 1;
        }
        const std::size_t threads_per_core = std::max<std::size_t>(
              1, static_cast<std::size_t>(logical_cpus / physical_cpus));
        return static_cast<std::size_t>(l2_bytes) / threads_per_core;
    }

#elif defined(_WIN32)
    DWORD buffer_bytes = 0;
    GetLogicalProcessorInformationEx(RelationCache, nullptr, &buffer_bytes);
    if (buffer_bytes > 0) {
        std::vector<unsigned char> buffer(buffer_bytes);
        if (GetLogicalProcessorInformationEx(
                  RelationCache,
                  reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()),
                  &buffer_bytes)) {
            std::size_t smallest_l2_per_thread = 0;
            DWORD offset = 0;
            while (offset < buffer_bytes) {
                const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
                      buffer.data() + offset);
                if (info->Relationship == RelationCache && info->Cache.Level == 2
                    && (info->Cache.Type == CacheUnified || info->Cache.Type == CacheData)
                    && info->Cache.CacheSize > 0) {
                    KAFFINITY mask = info->Cache.GroupMask.Mask;
                    std::size_t shared_threads = 0;
                    while (mask != 0) {
                        shared_threads += static_cast<std::size_t>(mask & static_cast<KAFFINITY>(1));
                        mask >>= 1;
                    }
                    if (shared_threads < 1) shared_threads = 1;
                    const std::size_t per_thread = static_cast<std::size_t>(info->Cache.CacheSize) / shared_threads;
                    if (per_thread > 0 && (smallest_l2_per_thread == 0 || per_thread < smallest_l2_per_thread)) {
                        smallest_l2_per_thread = per_thread;
                    }
                }
                if (info->Size == 0) break;
                offset += info->Size;
            }
            if (smallest_l2_per_thread > 0) return smallest_l2_per_thread;
        }
    }
#endif

    return FALLBACK_L2_BYTES_PER_THREAD;

}

inline std::size_t nico_L2_cache_bytes_per_hardware_thread() {

    static const std::size_t cached_bytes = detect_L2_cache_bytes_per_hardware_thread();
    return cached_bytes;

}

//// ---- Dynamic tile size in subjects from per-hardware-thread L2 cache bytes divided by exact bytes per subject.
////      Targets 75% of one hardware thread's L2 cache so tile working buffers + active data slices + code fit in L2,
////      rounded down to a power of 2 (at least 8 subjects = one AVX-512 / two AVX2 vectors), and capped at M so it
////      composes cleanly inside any outer chunking layer ("chunking within chunking").
inline int nico_GHK_tile_size_from_L2_cache(const int M,
                                            const std::size_t bytes_per_subject) {

    if (M <= 0) return 0;
    const std::size_t l2_per_thread = nico_L2_cache_bytes_per_hardware_thread();
    const std::size_t target_bytes = (l2_per_thread * 3) / 4;
    const std::size_t safe_bps = std::max<std::size_t>(1, bytes_per_subject);
    const std::size_t raw_subjects = target_bytes / safe_bps;
    int tile = 8;
    while (static_cast<std::size_t>(tile) * 2 <= raw_subjects && tile < 1024) {
        tile *= 2;
    }
    return std::min(M, tile);

}

}  // namespace nico::math
