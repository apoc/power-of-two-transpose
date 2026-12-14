// Recreates the "2048x2048 vs 2049x2049 transpose" demo by Egor Garbuz
// (https://www.linkedin.com/in/garbuzegor/), original post:
// https://www.linkedin.com/posts/garbuzegor_cpp-performance-activity-7534612165949972480-uGjj
// Adds the experiments needed to check each claim of its critique, plus the proposed
// faster kernel (cache tiling + 8x8 AVX2 register transpose).
//
// Build: build.bat (MSVC, /O2 /arch:AVX2).  Run: power_of_two.exe [sections], e.g. "ACH".
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#pragma comment(lib, "advapi32.lib")

using Clock = std::chrono::steady_clock;

// ------------------------------------------------------------------------- kernels

// Verbatim from the post: inner loop reads src row i contiguously, writes dst column i
// with a stride of n * 4 bytes.
__declspec(noinline) void transpose(const float* src, float* dst, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            dst[j * n + i] = src[i * n + j];
}

// Same loop, pointers declared non-aliasing.
__declspec(noinline) void transpose_restrict(const float* __restrict src, float* __restrict dst, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            dst[j * n + i] = src[i * n + j];
}

// Loop flipped: strided read of a src column, contiguous write of a dst row.
__declspec(noinline) void transpose_flipped(const float* src, float* dst, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            dst[i * n + j] = src[j * n + i];
}

// Naive loop on a logical n x n matrix whose rows are ld floats apart (row padding).
__declspec(noinline) void transpose_ld(const float* src, float* dst, int n, int ld) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            dst[(size_t)j * ld + i] = src[(size_t)i * ld + j];
}

// In-register transpose of 8 rows of 8 floats: on return r[c] holds column c.
static __forceinline void transpose8(__m256& r0, __m256& r1, __m256& r2, __m256& r3,
                                     __m256& r4, __m256& r5, __m256& r6, __m256& r7) {
    const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    const __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    const __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    const __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    const __m256 t7 = _mm256_unpackhi_ps(r6, r7);
    const __m256 u0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 u1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 u2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 u3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 u4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 u5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 u6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 u7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
    r0 = _mm256_permute2f128_ps(u0, u4, 0x20);
    r1 = _mm256_permute2f128_ps(u1, u5, 0x20);
    r2 = _mm256_permute2f128_ps(u2, u6, 0x20);
    r3 = _mm256_permute2f128_ps(u3, u7, 0x20);
    r4 = _mm256_permute2f128_ps(u0, u4, 0x31);
    r5 = _mm256_permute2f128_ps(u1, u5, 0x31);
    r6 = _mm256_permute2f128_ps(u2, u6, 0x31);
    r7 = _mm256_permute2f128_ps(u3, u7, 0x31);
}

static __forceinline void tile8x8(const float* s, size_t ls, float* d, size_t ld) {
    __m256 r0 = _mm256_loadu_ps(s + 0 * ls), r1 = _mm256_loadu_ps(s + 1 * ls);
    __m256 r2 = _mm256_loadu_ps(s + 2 * ls), r3 = _mm256_loadu_ps(s + 3 * ls);
    __m256 r4 = _mm256_loadu_ps(s + 4 * ls), r5 = _mm256_loadu_ps(s + 5 * ls);
    __m256 r6 = _mm256_loadu_ps(s + 6 * ls), r7 = _mm256_loadu_ps(s + 7 * ls);
    transpose8(r0, r1, r2, r3, r4, r5, r6, r7);
    _mm256_storeu_ps(d + 0 * ld, r0); _mm256_storeu_ps(d + 1 * ld, r1);
    _mm256_storeu_ps(d + 2 * ld, r2); _mm256_storeu_ps(d + 3 * ld, r3);
    _mm256_storeu_ps(d + 4 * ld, r4); _mm256_storeu_ps(d + 5 * ld, r5);
    _mm256_storeu_ps(d + 6 * ld, r6); _mm256_storeu_ps(d + 7 * ld, r7);
}

// Partial tile on the right/bottom edge (rows, cols in 1..8): masked loads and stores,
// so odd sizes need no scalar tail loop.
static void tile_edge(const float* s, size_t ls, float* d, size_t ld, int rows, int cols) {
    alignas(32) static const int kMask[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
    const __m256i cm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kMask + 8 - cols));
    const __m256i rm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kMask + 8 - rows));
    __m256 r[8];
    for (int k = 0; k < 8; ++k)
        r[k] = k < rows ? _mm256_maskload_ps(s + k * ls, cm) : _mm256_setzero_ps();
    transpose8(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
    for (int k = 0; k < cols; ++k)
        _mm256_maskstore_ps(d + k * ld, rm, r[k]);
}

// Proposed fix: B x B cache blocks, each moved as 8x8 register tiles.
template <int B>
__declspec(noinline) void transpose_tiled(const float* src, float* dst, int n, int ld) {
    static_assert(B % 8 == 0);
    for (int ii = 0; ii < n; ii += B) {
        const int ie = std::min(ii + B, n);
        for (int jj = 0; jj < n; jj += B) {
            const int je = std::min(jj + B, n);
            for (int i = ii; i < ie; i += 8) {
                const int rows = std::min(8, ie - i);
                for (int j = jj; j < je; j += 8) {
                    const int cols = std::min(8, je - j);
                    const float* s = src + (size_t)i * ld + j;
                    float* d = dst + (size_t)j * ld + i;
                    if (rows == 8 && cols == 8)
                        tile8x8(s, ld, d, ld);
                    else
                        tile_edge(s, ld, d, ld, rows, cols);
                }
            }
        }
    }
}

// Speed-of-light reference: move the same bytes without transposing.
__declspec(noinline) void copy_baseline(const float* src, float* dst, size_t count) {
    std::memcpy(dst, src, count * sizeof(float));
}

// ------------------------------------------------------------------------- harness

struct Buf {
    unsigned char* base = nullptr;
    float* p = nullptr;
    Buf(size_t floats, size_t offset, bool large) {
        size_t bytes = floats * sizeof(float) + offset;
        DWORD type = MEM_RESERVE | MEM_COMMIT;
        if (large) {
            const size_t lp = GetLargePageMinimum();
            bytes = (bytes + lp - 1) / lp * lp;
            type |= MEM_LARGE_PAGES;
        }
        base = static_cast<unsigned char*>(VirtualAlloc(nullptr, bytes, type, PAGE_READWRITE));
        if (base) p = reinterpret_cast<float*>(base + offset);
    }
    ~Buf() { if (base) VirtualFree(base, 0, MEM_RELEASE); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
};

// src/dst pair of a logical n x n matrix with leading dimension ld; base addresses are
// 64 KiB aligned (VirtualAlloc) plus the given byte offsets.
struct Pair {
    Buf s, d;
    int n, ld;
    Pair(int n_, int ld_, size_t offS = 0, size_t offD = 0, bool large = false)
        : s(size_t(n_) * ld_, offS, large), d(size_t(n_) * ld_, offD, large), n(n_), ld(ld_) {
        if (!ok()) return;
        for (size_t k = 0, e = size_t(n) * ld; k < e; ++k) s.p[k] = float(k);
        reset();
    }
    bool ok() const { return s.p && d.p; }
    void reset() { std::fill(d.p, d.p + size_t(n) * ld, -1.0f); }
};

static bool verify(const float* src, const float* dst, int n, int ld) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            if (dst[(size_t)j * ld + i] != src[(size_t)i * ld + j]) return false;
    return true;
}

static std::vector<int> g_flush;  // 128 MiB: larger than L2 (3 MiB) + L3 (24 MiB)
static void flush_caches() {
    for (size_t k = 0; k < g_flush.size(); k += 16) g_flush[k] += 1;  // one RFO per line
}

struct Stat {
    double med_ms, min_ms;
};

template <class F>
static Stat measure(F&& f, bool cold, int reps = 15, int warmup = 2) {
    std::vector<double> t;
    t.reserve(reps);
    for (int r = 0; r < warmup + reps; ++r) {
        if (cold) flush_caches();
        const auto t0 = Clock::now();
        f();
        const auto t1 = Clock::now();
        if (r >= warmup) t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(t.begin(), t.end());
    return {t[t.size() / 2], t[0]};
}

static double ns_per_el(double ms, int n) { return ms * 1e6 / (double(n) * n); }

// Runs kernel on a freshly poisoned dst, then checks the full result.
template <class K>
static Stat run(Pair& m, K&& kernel, bool cold, bool* ok, bool check = true) {
    m.reset();
    const Stat s = measure([&] { kernel(m.s.p, m.d.p); }, cold);
    *ok = !check || verify(m.s.p, m.d.p, m.n, m.ld);
    return s;
}

static const char* mark(bool ok) { return ok ? "" : "  <-- WRONG RESULT"; }

static const int kPostSizes[] = {1000, 1023, 1024, 1025, 2047, 2048, 2049};

// ------------------------------------------------------------------------- sections

static void section_post() {
    std::printf("\n== A. Post reproduction: verbatim kernel, std::vector buffers, warm, median of 15\n");
    std::printf("%6s %9s %9s %9s   %s\n", "N", "ms", "ns/el", "min ns/el", "src%4K dst%4K src%64K dst%64K");
    for (int n : kPostSizes) {
        std::vector<float> a(size_t(n) * n), b(size_t(n) * n);
        for (size_t k = 0; k < a.size(); ++k) a[k] = float(k);
        std::fill(b.begin(), b.end(), -1.0f);
        const Stat s = measure([&] { transpose(a.data(), b.data(), n); }, false);
        const bool ok = verify(a.data(), b.data(), n, n);
        const auto pa = reinterpret_cast<uintptr_t>(a.data()), pb = reinterpret_cast<uintptr_t>(b.data());
        std::printf("%6d %9.2f %9.2f %9.2f   %6zu %6zu %7zu %7zu%s\n", n, s.med_ms, ns_per_el(s.med_ms, n),
                    ns_per_el(s.min_ms, n), size_t(pa & 0xFFF), size_t(pb & 0xFFF), size_t(pa & 0xFFFF),
                    size_t(pb & 0xFFFF), mark(ok));
    }
}

static void section_cold() {
    std::printf("\n== B. Warm vs cold (128 MiB sweep before every timed run), naive kernel, ns/el\n");
    std::printf("%6s %9s %9s %11s\n", "N", "warm", "cold", "MiB(src+dst)");
    for (int n : kPostSizes) {
        Pair m(n, n);
        bool ok1, ok2;
        const Stat w = run(m, [&](const float* s, float* d) { transpose(s, d, n); }, false, &ok1);
        const Stat c = run(m, [&](const float* s, float* d) { transpose(s, d, n); }, true, &ok2);
        std::printf("%6d %9.2f %9.2f %11.1f%s\n", n, ns_per_el(w.med_ms, n), ns_per_el(c.med_ms, n),
                    2.0 * n * n * 4 / 1048576.0, mark(ok1 && ok2));
    }
}

static void section_sweep() {
    static const int sizes[] = {500,  512,  513,  1000, 1008, 1016, 1020, 1022, 1023, 1024, 1025, 1026,
                                1028, 1032, 1040, 1056, 1088, 1100, 1152, 1200, 1280, 1536, 1792, 2000,
                                2032, 2040, 2044, 2046, 2047, 2048, 2049, 2050, 2052, 2056, 2064, 2080, 2100};
    std::printf("\n== C. Size sweep, naive kernel, warm, ns/el\n");
    std::printf("%6s %7s %13s %13s %9s %9s\n", "N", "stride", "dist to 4K*k", "pages/column", "ns/el", "min");
    for (int n : sizes) {
        Pair m(n, n);
        bool ok;
        const Stat s = run(m, [&](const float* a, float* b) { transpose(a, b, n); }, false, &ok);
        const int stride = 4 * n, r = stride % 4096, dist = std::min(r, 4096 - r);
        const double pages = std::min<double>(n, double(n) * stride / 4096.0);
        std::printf("%6d %7d %13d %13.0f %9.2f %9.2f%s\n", n, stride, dist, pages, ns_per_el(s.med_ms, n),
                    ns_per_el(s.min_ms, n), mark(ok));
    }
}

static void section_flipped() {
    std::printf("\n== D. Strided WRITE (post) vs strided READ (flipped loop), warm, ns/el\n");
    std::printf("%6s %14s %14s\n", "N", "strided write", "strided read");
    for (int n : kPostSizes) {
        Pair m(n, n);
        bool ok1, ok2;
        const Stat a = run(m, [&](const float* s, float* d) { transpose(s, d, n); }, false, &ok1);
        const Stat b = run(m, [&](const float* s, float* d) { transpose_flipped(s, d, n); }, false, &ok2);
        std::printf("%6d %14.2f %14.2f%s\n", n, ns_per_el(a.med_ms, n), ns_per_el(b.med_ms, n), mark(ok1 && ok2));
    }
}

static void section_alignment() {
    static const size_t offs[] = {0, 64, 2112};
    std::printf("\n== E. Relative src/dst alignment (src at 64K boundary, dst offset varied), naive, warm, ns/el\n");
    std::printf("%6s", "N");
    for (size_t o : offs) std::printf("   dst+%-5zu", o);
    std::printf("\n");
    for (int n : {1024, 2048, 2049}) {
        std::printf("%6d", n);
        bool all = true;
        for (size_t o : offs) {
            Pair m(n, n, 0, o);
            bool ok;
            const Stat s = run(m, [&](const float* a, float* b) { transpose(a, b, n); }, false, &ok);
            all &= ok;
            std::printf(" %11.2f", ns_per_el(s.med_ms, n));
        }
        std::printf("%s\n", mark(all));
    }
}

static void section_restrict() {
    std::printf("\n== F. __restrict, warm, ns/el\n");
    std::printf("%6s %9s %11s\n", "N", "plain", "__restrict");
    for (int n : kPostSizes) {
        Pair m(n, n);
        bool ok1, ok2;
        const Stat a = run(m, [&](const float* s, float* d) { transpose(s, d, n); }, false, &ok1);
        const Stat b = run(m, [&](const float* s, float* d) { transpose_restrict(s, d, n); }, false, &ok2);
        std::printf("%6d %9.2f %11.2f%s\n", n, ns_per_el(a.med_ms, n), ns_per_el(b.med_ms, n), mark(ok1 && ok2));
    }
}

static void section_padding() {
    std::printf("\n== G. Real row padding: logical N x N, rows ld floats apart, naive kernel, warm, ns/el\n");
    std::printf("%6s %6s %8s %9s %9s\n", "N", "ld", "pad", "ns/el", "min");
    const std::pair<int, int> cfg[] = {{1024, 1024}, {1024, 1025}, {1024, 1040}, {2048, 2048}, {2048, 2049},
                                       {2048, 2052}, {2048, 2056}, {2048, 2064}, {2048, 2080}, {2048, 2112}};
    for (auto [n, ld] : cfg) {
        Pair m(n, ld);
        bool ok;
        const Stat s = run(m, [&](const float* a, float* b) { transpose_ld(a, b, n, ld); }, false, &ok);
        std::printf("%6d %6d %8d %9.2f %9.2f%s\n", n, ld, ld - n, ns_per_el(s.med_ms, n), ns_per_el(s.min_ms, n),
                    mark(ok));
    }
}

static void section_fast() {
    std::printf("\n== H. Proposed fix: tiled + 8x8 AVX2 register transpose, ns/el (warm / cold)\n");
    std::printf("%6s %5s %13s %13s %13s %13s %13s %13s %13s\n", "N", "ld", "naive", "memcpy", "tile B=8",
                "B=16", "B=32", "B=64", "B=128");
    auto line = [](int n, int ld) {
        Pair m(n, ld);
        bool okAll = true, ok;
        std::printf("%6d %5d", n, ld);
        auto cell = [&](auto&& k, bool check) {
            const Stat w = run(m, k, false, &ok, check);
            okAll &= ok;
            const Stat c = run(m, k, true, &ok, check);
            okAll &= ok;
            std::printf("  %5.2f / %5.2f", ns_per_el(w.med_ms, n), ns_per_el(c.med_ms, n));
        };
        cell([&](const float* s, float* d) { transpose_ld(s, d, n, ld); }, true);
        cell([&](const float* s, float* d) { copy_baseline(s, d, size_t(n) * ld); }, false);
        cell([&](const float* s, float* d) { transpose_tiled<8>(s, d, n, ld); }, true);
        cell([&](const float* s, float* d) { transpose_tiled<16>(s, d, n, ld); }, true);
        cell([&](const float* s, float* d) { transpose_tiled<32>(s, d, n, ld); }, true);
        cell([&](const float* s, float* d) { transpose_tiled<64>(s, d, n, ld); }, true);
        cell([&](const float* s, float* d) { transpose_tiled<128>(s, d, n, ld); }, true);
        std::printf("%s\n", mark(okAll));
    };
    for (int n : kPostSizes) line(n, n);
    std::printf("  -- padded rows (+16 floats = one cache line)\n");
    for (int n : {1024, 2048}) line(n, n + 16);
    std::printf("  -- padded rows (+1 float)\n");
    for (int n : {1024, 2048}) line(n, n + 1);
}

static bool enable_lock_memory() {
    HANDLE tok;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok)) return false;
    TOKEN_PRIVILEGES tp{};
    tp.PrivilegeCount = 1;
    tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
    bool ok = LookupPrivilegeValueW(nullptr, L"SeLockMemoryPrivilege", &tp.Privileges[0].Luid) &&
              AdjustTokenPrivileges(tok, FALSE, &tp, 0, nullptr, nullptr) && GetLastError() == ERROR_SUCCESS;
    CloseHandle(tok);
    return ok;
}

static void section_large_pages() {
    std::printf("\n== L. 2 MiB large pages (removes the TLB from the picture), naive, warm, ns/el\n");
    if (!enable_lock_memory()) {
        std::printf("   unavailable: SeLockMemoryPrivilege not held by this account\n");
        return;
    }
    std::printf("%6s %9s %9s\n", "N", "4K pages", "2M pages");
    for (int n : kPostSizes) {
        Pair small(n, n), big(n, n, 0, 0, true);
        if (!big.ok()) {
            std::printf("   large-page VirtualAlloc failed, error %lu\n", GetLastError());
            return;
        }
        bool ok1, ok2;
        const Stat a = run(small, [&](const float* s, float* d) { transpose(s, d, n); }, false, &ok1);
        const Stat b = run(big, [&](const float* s, float* d) { transpose(s, d, n); }, false, &ok2);
        std::printf("%6d %9.2f %9.2f%s\n", n, ns_per_el(a.med_ms, n), ns_per_el(b.med_ms, n), mark(ok1 && ok2));
    }
}

// ------------------------------------------------------------------------- setup

// Hybrid CPU: run on one performance core, opt out of EcoQoS, raise priority.
static void setup_cpu() {
    PROCESS_POWER_THROTTLING_STATE pt{};
    pt.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    pt.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    pt.StateMask = 0;
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &pt, sizeof pt);
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);

    ULONG len = 0;
    GetSystemCpuSetInformation(nullptr, 0, &len, GetCurrentProcess(), 0);
    std::vector<unsigned char> buf(len);
    auto* first = reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buf.data());
    int best = -1, bestClass = -1, classes[256] = {};
    if (GetSystemCpuSetInformation(first, len, &len, GetCurrentProcess(), 0)) {
        for (ULONG off = 0; off < len;) {
            auto* e = reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buf.data() + off);
            if (e->Type == CpuSetInformation && e->CpuSet.Group == 0) {
                ++classes[e->CpuSet.EfficiencyClass];
                if (e->CpuSet.EfficiencyClass >= bestClass) {
                    bestClass = e->CpuSet.EfficiencyClass;
                    best = e->CpuSet.LogicalProcessorIndex;
                }
            }
            off += e->Size;
        }
    }
    if (best >= 0 && SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << best)) {
        int total = 0;
        for (int c : classes) total += c;
        std::printf("pinned to logical processor %d (efficiency class %d: %d of %d LPs)\n", best, bestClass,
                    classes[bestClass], total);
    } else {
        std::printf("WARNING: could not pin to a performance core\n");
    }
}

int main(int argc, char** argv) {
    const std::string sel = argc > 1 ? argv[1] : "ABCDEFGHL";
    setup_cpu();
    g_flush.assign(size_t(32) << 20, 0);
    for (char c : sel) {
        switch (c) {
            case 'A': section_post(); break;
            case 'B': section_cold(); break;
            case 'C': section_sweep(); break;
            case 'D': section_flipped(); break;
            case 'E': section_alignment(); break;
            case 'F': section_restrict(); break;
            case 'G': section_padding(); break;
            case 'H': section_fast(); break;
            case 'L': section_large_pages(); break;
            default: break;
        }
        std::fflush(stdout);
    }
    return 0;
}
