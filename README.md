# HPC Assignment #2: CUDA Parallelization & Optimization of ADI

This project focuses on the CUDA parallelization, memory-access optimization, and numerical validation of the **ADI (Alternating-Direction Implicit)** 2D stencil solver from the [PolyBench/C](https://sourceforge.net/p/polybench/wiki/Home/) benchmark suite on an **NVIDIA Jetson Nano** (Maxwell `sm_53`, 128 CUDA cores, 4 GB shared LPDDR4).

---

## Authors Information

- **Raffaele Cimino**  
  - GitHub: [@Rafxf04](https://github.com/Rafxf04)  
  - Email: [401858@studenti.unimore.it](mailto:401858@studenti.unimore.it)  
  - Role: Implementation of coalesced, multi-stream, and Zero-Copy CUDA variants (`v1_paged`, `v1_pinned`, `v1_uvm`, `v2_uvm`, `v3_uvm_stream`, `v4_zerocopy`, `adi_tiling`), architectural profiling, benchmark automation, and presentation (`Problem_ADI-Alternating-Direction-Implicit-Stencil_Parallel-Solutions_Assignment-2_Team-8.pptx`).

- **Sorelle Sandra Simo Defo**  
  - GitHub: [@Sandra0502](https://github.com/Sandra0502)  
  - Email: [403213@studenti.unimore.it](mailto:403213@studenti.unimore.it)  
  - Role: Co-design of CUDA parallelization strategies, numerical verification, and performance analysis on Jetson Nano.

---

## Project Structure & Implementations

### Sequential Reference Baseline

- **`adi_ref.cu` (`ref`)**:  
  - Single-threaded sequential baseline (`adi_ref`) executed on the host ARM Cortex-A57 CPU in IEEE-754 double precision (`FP64`), used as the accuracy reference and speedup baseline.

### CUDA Implementations

- **`adi_v1_paged.cu` (`v1_paged`)**:  
  - Naive 1D thread-per-row (`adi_row_kernel`, strided access) and thread-per-column (`adi_col_kernel`, coalesced access) decomposition (`blockSize = 256`) using standard pageable host memory (`malloc`) and explicit `cudaMemcpy` transfers.
- **`adi_v1_pinned.cu` (`v1_pinned`)**:  
  - Replaces pageable host allocations with page-locked host memory (`cudaMallocHost`) to eliminate staging copies and maximize DMA transfer bandwidth.
- **`adi_v1_uvm.cu` (`v1_uvm`)**:  
  - Uses Unified Virtual Memory (`cudaMallocManaged`) so CPU and GPU share a single virtual address space with on-demand page migration.
- **`adi_v2_uvm.cu` (`v2_uvm`)**:  
  - Eliminates non-coalesced row sweeps via out-of-place `32x32` Shared Memory matrix transposition (`+1` column padding to avoid bank conflicts), pre-transposing read-only `A` once and fusing `X` and `B` transpositions (`transpose_pair_kernel`) with UVM.
- **`adi_v3_uvm_stream.cu` (`v3_uvm_stream`)**:  
  - Adds intra-thread register caching of recurrence states (`x_prev`, `b_prev`, `x_curr`) and replaces the fused pair transpose with concurrent single-matrix transpositions across two CUDA streams (`streamX`, `streamB`) synchronized on-device via `cudaEventRecord` / `cudaStreamWaitEvent` (`blockSize = 32`).
- **`adi_v4_zerocopy.cu` (`v4_zerocopy`)**:  
  - Jetson Nano SoC-aware optimization combining Zero-Copy pinned mapped host memory (`cudaHostAllocMapped` + `cudaHostGetDevicePointer`) to avoid UVM page faults on unified LPDDR4, L2-cached device buffers for transposed matrices, fused pair transpositions, register caching, and 256-thread sweep blocks (`100%` Maxwell SM occupancy).
- **`adi_tiling.cu` (`adi_tiling`)**:  
  - Transpose-free alternative staging `16x16` sub-blocks in padded Shared Memory (`s_X[16][17]`, `s_A[16][17]`, `s_B[16][17]`) with inter-tile register carry (`carry_X`, `carry_B`) and pinned host memory.

### Headers, Build System & Documentation

- **`adi.h`**:  
  - Problem definitions, dataset dimension presets (`MINI`, `SMALL`, `STANDARD`, `LARGE`, `EXTRALARGE`), and double-precision data type (`DATA_TYPE`).
- **`common/`**:  
  - PolyBench support utilities for high-resolution timing (`POLYBENCH_TIME`) and output array dumping (`POLYBENCH_DUMP_ARRAYS`):
    - `common/polybench.c`: Core timing and array print routines.
    - `common/polybench.h`: Definitions, configuration switches, and macro helpers.
- **`Makefile`**:  
  - GNU Make build system configured for `nvcc` targeting NVIDIA Maxwell (`-arch=sm_53`, `-O2`), supporting single-target builds or `make all`.
- **`test.sh`**:  
  - Automated Bash verification script comparing CUDA output matrices against the sequential reference (`adi_ref`).
- **`benchmark.sh`**:  
  - Automated benchmarking script that builds and runs ADI implementations across all PolyBench/C datasets (`mini` to `extralarge`), computes execution statistics and speedups against `adi_ref`, and exports the results to a `.csv` file.
- **`LICENSE`**:  
  - Project license file.
- **`Problem_ADI-Alternating-Direction-Implicit-Stencil_Parallel-Solutions_Assignment-2_Team-8.pptx`**:  
  - Presentation detailing architectural bottleneck analysis, coalescing strategies, IEEE-754 floating-point error behavior, and Jetson Nano benchmark results.

---

## Building and Configuration

The build system is driven by `make`.

### Available Targets

- `make build`: Compiles the target binary without executing it.
- `make run`: Compiles (if needed) and executes the target binary.
- `make all`: Compiles all `adi_*` executables (`ref` and all CUDA variants).
- `make clean`: Removes all compiled `adi_*` executables.

### Build Variables

You can pass the following variables to `make`:

- **`VER`**: Specifies which implementation to build (default: `ref`).  
  Available values:
  - **Sequential Reference**: `ref`
  - **Naive 1D Baselines**: `v1_paged`, `v1_pinned`, `v1_uvm`
  - **Coalesced & SoC-Optimized CUDA**: `v2_uvm`, `v3_uvm_stream`, `v4_zerocopy`
  - **Transpose-Free Tiling**: `adi_tiling`
- **`DATASET`**: Specifies the problem dimensions (default: `mini`).  
  Available sizes:
  - `mini`: $N = 32$, $TSTEPS = 2$
  - `small`: $N = 500$, $TSTEPS = 10$
  - `standard`: $N = 1024$, $TSTEPS = 50$ (PolyBench default)
  - `large`: $N = 2000$, $TSTEPS = 50$
  - `extralarge`: $N = 4000$, $TSTEPS = 100$
- **`DUMP_ARRAYS`**: When set (`DUMP_ARRAYS=1`), dumps the output matrix `X` to `stderr` for numerical verification against `adi_ref`.

---

## Commands for Reproducing the Experiments

All execution times are measured directly by the PolyBench timing harness in seconds.

### 1. Clean Build Environment

Always ensure previous builds are cleared before running benchmarks:

```sh
make clean
```

### 2. Baseline Sequential Benchmark

Measure the execution time of the sequential reference implementation:

```sh
# Run with standard dataset (1024x1024, 50 timesteps)
make run VER=ref DATASET=standard

# Run with large dataset (2000x2000, 50 timesteps)
make run VER=ref DATASET=large
```

### 3. Benchmarking CUDA Implementations

Build and run any CUDA implementation across the available datasets:

```sh
# Naive baselines
make run VER=v1_paged DATASET=standard
make run VER=v1_pinned DATASET=standard
make run VER=v1_uvm DATASET=standard

# Coalesced SMEM transpose & multi-stream variants
make run VER=v2_uvm DATASET=standard
make run VER=v3_uvm_stream DATASET=standard

# Best Jetson Nano Zero-Copy implementation
make run VER=v4_zerocopy DATASET=standard
make run VER=v4_zerocopy DATASET=extralarge

# Transpose-free 16x16 SMEM tiling
make run VER=adi_tiling DATASET=standard
```

### 4. Automated Multi-Dataset Benchmarking (CSV Export)

To automate multi-run benchmarking across all dataset sizes (`mini` through `extralarge`) and export execution times and speedups to a CSV file:

```sh
chmod +x benchmark.sh
./benchmark.sh

---

## Verification & Correctness Checking

To verify that all CUDA optimizations match the sequential CPU reference (`adi_ref`) within IEEE-754 floating-point tolerances, use `test.sh`.

### Running the Test Script

```sh
# Test specific versions on the standard dataset
./test.sh v4_zerocopy
./test.sh v1_paged v1_pinned v1_uvm v2_uvm v3_uvm_stream v4_zerocopy adi_tiling

# Test on a specific dataset size (e.g., mini or small)
DATASET=small ./test.sh v3_uvm_stream
```

### How Verification Works

1. `test.sh` compiles `adi_ref` with `DUMP_ARRAYS=1`, dumping the output matrix elements to `stderr`.
2. The reference output is cached in `/tmp/hpc-lab-ref_$DATASET.txt`.
3. Each specified CUDA target is compiled with `DUMP_ARRAYS=1` and its output is redirected to a temporary file via `mktemp`.
4. Numerical comparison confirms `0` mismatches across all datasets (`Mini` through `ExtraLarge`).

---

## Performance Summary (NVIDIA Jetson Nano · `sm_53`)

Minimum execution times ($T_{\min}$ in seconds) and speedup ($S_p = T_{\text{ref}} / T_{\min}$) across PolyBench/C datasets:

| Version | Mini ($32^2$) | Small ($500^2$) | Standard ($1024^2$) | Large ($2000^2$) | ExtraLarge ($4000^2$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ref` (Seq. CPU)** | `0.000243 s` (`1.000x`) | `0.311119 s` (`1.000x`) | `6.502479 s` (`1.000x`) | `24.855045 s` (`1.000x`) | `174.672565 s` (`1.000x`) |
| **`v1_paged`** | `0.090079 s` (`0.003x`) | `0.175047 s` (`1.777x`) | `4.185813 s` (`1.553x`) | `35.971274 s` (`0.691x`) | `525.902387 s` (`0.332x`) |
| **`v1_pinned`** | `0.002131 s` (`0.114x`) | `0.085277 s` (`3.648x`) | `4.048608 s` (`1.606x`) | `35.845670 s` (`0.693x`) | `402.330857 s` (`0.434x`) |
| **`v1_uvm`** | `0.000722 s` (`0.337x`) | `0.076047 s` (`4.091x`) | `4.089745 s` (`1.590x`) | `52.293410 s` (`0.475x`) | `797.985671 s` (`0.219x`) |
| **`v2_uvm`** | `0.002025 s` (`0.120x`) | `0.062462 s` (`4.981x`) | `0.941543 s` (`6.906x`) | `4.608868 s` (`5.393x`) | `46.735247 s` (`3.737x`) |
| **`v3_uvm_stream`** | `0.002097 s` (`0.116x`) | `0.058867 s` (`5.308x`) | `0.990980 s` (`6.583x`) | `4.029974 s` (`6.171x`) | `46.763978 s` (`3.737x`) |
| **`v4_zerocopy`** | `0.001943 s` (`0.125x`) | **`0.054927 s` (`5.711x`)** | **`0.929133 s` (`7.017x`)** | **`4.294967 s` (`5.791x`)** | **`45.013168 s` (`3.884x`)** |
| **`adi_tiling`** | `0.002056 s` (`0.118x`) | `0.090516 s` (`3.437x`) | `1.631848 s` (`3.985x`) | `6.386081 s` (`3.892x`) | `63.789107 s` (`2.738x`) |
