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
  - Role: Co-design of CUDA parallelization strategies, numerical verification, and performance analysis on Jetson Nano with variants (`m1_registers`, `m2_transpose`).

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
- **`adi_m1_registers.cu` (`m1_registers`)**:  
  - Uses explicit device memory (`cudaMalloc`) with single H2D/D2H transfers outside the time loop, fuses the 6 ADI stencil loops into 2 kernels per timestep (`adi_row_sweep` and `adi_col_sweep`, `BLOCK_SIZE = 64`), and caches recurrence variables (`prev_x`, `prev_b`, `cur_x`) in thread registers to eliminate redundant global memory loads.
- **`adi_m2_transpose.cu` (`m2_transpose`)**:  
  - Resolves the strided Sweep 1 bottleneck via an out-of-place `16x16` Shared Memory matrix transpose kernel (`transpose_smem`, `TILE_DIM = 16` with `+1` padding `[16][17]` to avoid bank conflicts), pre-transposing read-only `A` once before the time loop and transposing `X` and `B` around each sweep so both `adi_row_sweep_transposed` and `adi_col_sweep` execute with `100%` coalesced (`stride = 1`) L2-cached device accesses, kernel fusion, and register caching (`BLOCK_SIZE = 64`).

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
  - **Register-Cached & `16x17` SMEM Transpose Variants**: `m1_registers`, `m2_transpose`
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
