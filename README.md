# power-of-two-transpose

Why transposing a 2048×2048 float matrix is about 4× slower than 2049×2049, what actually causes it, and what fixes it.

The original demo, the naive kernel below and the 2048 vs 2049 observation, is by [Egor Garbuz](https://www.linkedin.com/in/garbuzegor/), from his [LinkedIn post](https://www.linkedin.com/posts/garbuzegor_cpp-performance-activity-7534612165949972480-uGjj). This repo reproduces it, tests the claims made about it, and adds a tiled AVX2 version.

```cpp
void transpose(const float* src, float* dst, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            dst[j * n + i] = src[i * n + j];
}
```

## Build and run

Requires Windows x64, Visual Studio with the C++ x64 tools, and a CPU with AVX2. Tested with VS 18 (MSVC 14.51).

```
build.bat
power_of_two.exe        # all sections
power_of_two.exe AH     # selected sections only
```

The program pins itself to one performance core (relevant on hybrid CPUs), opts out of EcoQoS and raises its priority. Each number is the median of 15 timed runs after 2 warm-up runs. Every kernel's output is checked element by element.

| Section | Measures |
|---|---|
| A | The post's kernel verbatim, `std::vector` buffers |
| B | Warm vs cold cache (128 MiB sweep before each run) |
| C | Size sweep, N = 500 to 2100 |
| D | Strided write (post) vs strided read (loop flipped) |
| E | Relative alignment of `src` and `dst` |
| F | `__restrict` |
| G | Row padding: N×N matrix stored with a larger row length |
| H | Tiled 8×8 AVX2 transpose, block sizes 8 to 128, vs naive and `memcpy` |
| L | 2 MiB large pages (needs `SeLockMemoryPrivilege`) |

To see the compiler's vectorization notes, add `/Qvec-report:2` to the `cl` line in `build.bat`.

## Results

Intel Core Ultra 7 265H, one P-core. Raw output is in [`results/`](results): `run1.txt` covers all sections, `run2.txt` and `run3.txt` repeat A and H.

Naive kernel, ns per element, across three runs:

| N | ns/el |
|---|---|
| 1000 | 1.03–1.06 |
| 1023 | 1.47–1.49 |
| 1024 | 2.94–3.25 |
| 1025 | 1.40–1.41 |
| 2047 | 1.72–1.78 |
| 2048 | 6.17–7.99 |
| 2049 | 1.60–1.66 |

### What causes it

- **The strided access is the write.** The inner loop reads `src` contiguously and writes `dst` with a stride of N × 4 bytes. With the loop flipped so the read is strided, 1025 goes from 1.41 to 0.41 ns/el and 2048 from 6.73 to 3.56. The 1024/2048 penalty shows up either way.
- **The criterion is how close the row stride is to a multiple of 4 KiB, not whether N is a power of two.** L1 cache sets repeat every 4 KiB, so rows whose addresses differ by a multiple of 4 KiB compete for the same few lines.
  - 1280, 1536 and 1792 are not powers of two and run at 2.36–2.44 ns/el.
  - Near misses are slow too, and recover with distance: 1022 → 1.21, 1023 → 1.43, 1024 → 3.12, 1025 → 1.34, 1026 → 1.19. At 64 bytes past a multiple of 4 KiB: 1008 → 0.73, 1040 → 0.69.
- **It does not need L3 overflow or TLB misses.** N = 512 uses 2 MiB in total, which fits in L2, and still runs at 2.18 ns/el vs 0.48 for 513. Sizes whose column walk touches more than 1024 pages are fast: 1040 → 0.69, 1200 → 0.70, vs 1000 (977 pages) → 1.04.
- **N + 1 is a weak fix.** A stride 4 bytes past a multiple of 4 KiB still puts 16 consecutive rows in the same cache set. Padding by a full cache line (16 floats) spreads them out and keeps rows aligned for SIMD.

### Tiled AVX2 version

`transpose_tiled<B>` walks the matrix in B×B blocks and moves each block as 8×8 AVX2 register transposes. Edges use masked loads and stores, so odd sizes need no scalar tail loop.

ns per element across three runs. "ld" is the row length in floats, i.e. the stride between rows.

| Layout | Naive | Tiled, best block size |
|---|---|---|
| 2048 | 5.1–7.2 | 0.37–0.39 (B = 64) |
| 2049 | 1.58–1.60 | 0.52–0.54 |
| 2048, ld 2049 (+1 float) | 1.54–1.61 | 0.51–0.54 |
| 2048, ld 2064 (+16 floats) | 1.77–2.29 | **0.21–0.22**, cold 0.27–0.28 (B = 32) |
| 1024, ld 1040 (+16 floats) | 0.69–0.73 | 0.16–0.18 |

`memcpy` of the same bytes takes 0.12–0.13 ns/el warm and 0.18–0.19 cold. That is the floor for any transpose of this data.

Tiling alone makes 2048 faster than 2049, because 2049 rows are misaligned for 32-byte loads and stores. Unpadded 2048 is still 1.8× slower than 2048 padded to 2064: rows inside each tile keep colliding in the same cache sets. The fastest layout combines tiling with cache-line padding.

### Caveats

- One machine. Absolute numbers depend on cache sizes and associativity.
- No hardware counter data was collected.
- Large pages were unavailable, so TLB effects were not isolated directly.
- The naive 2048 timing is noisy: medians of 5.1–8.0 ns/el across runs.

## License

[MIT](LICENSE)
