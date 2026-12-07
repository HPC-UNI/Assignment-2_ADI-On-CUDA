/* POLYBENCH/GPU-OPENMP
 *
 * This file is a part of the Polybench/GPU-OpenMP suite
 *
 * Contact:
 * William Killian <killian@udel.edu>
 *
 * Copyright 2013, The University of Delaware
 */
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Include polybench common header. */
#include <polybench.h>

/* Include benchmark-specific header. */
/* Default data type is double, default size is 10x1024x1024. */
#include "adi.h"

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,         \
              cudaGetErrorString(err));                                        \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

#define TILE_DIM 32

/* Array initialization. */
static void init_array(int n, DATA_TYPE POLYBENCH_2D(X, N, N, n, n),
                       DATA_TYPE POLYBENCH_2D(A, N, N, n, n),
                       DATA_TYPE POLYBENCH_2D(B, N, N, n, n)) {
  int i, j;

  for (i = 0; i < n; i++)
    for (j = 0; j < n; j++) {
      X[i][j] = ((DATA_TYPE)i * (j + 1) + 1) / n;
      A[i][j] = ((DATA_TYPE)i * (j + 2) + 2) / n;
      B[i][j] = ((DATA_TYPE)i * (j + 3) + 3) / n;
    }
}

/* DCE code. Must scan the entire live-out data.
   Can be used also to check the correctness of the output. */
static void print_array(int n, DATA_TYPE POLYBENCH_2D(X, N, N, n, n)) {
  int i, j;

  for (i = 0; i < n; i++)
    for (j = 0; j < n; j++) {
      fprintf(stderr, DATA_PRINTF_MODIFIER, X[i][j]);
      if ((i * N + j) % 20 == 0)
        fprintf(stderr, "\n");
    }
  fprintf(stderr, "\n");
}

/* ============================================================================
 * KERNEL: ADI - Version 2 UVM (v2_uvm - Transpose Coalescing + UVM)
 * Author: Raffaele Cimino
 *
 * Optimization Strategy (SMEM transpose + UVM):
 *   1. Unified Virtual Memory (cudaMallocManaged):
 *      - Host/device arrays X, A, and B are allocated in managed memory,
 *        eliminating explicit H2D/D2H cudaMemcpy calls.
 *      - Temporary transposed buffers d_X_T, d_A_T, and d_B_T are
 *        allocated in device-only memory (cudaMalloc) since they are never
 *        accessed by the host.
 *
 *   2. Shared-Memory Transpose & Coalesced Sweeps:
 *      - Uses transpose_kernel (32x32 tile + 1 padding) so that both
 *        adi_row_coalesced_kernel and adi_col_kernel achieve 100%
 *        coalesced global memory accesses.
 * ============================================================================ */
/*
 * Out-of-place transpose using shared memory (32x32 tile + padding).
 * Guarantees coalesced reads from `in` and coalesced writes to `out`,
 * while avoiding shared-memory bank conflicts via `+ 1` padding.
 */
__global__ static void transpose_kernel(int n, const DATA_TYPE *in,
                                        DATA_TYPE *out) {
  /* Shared-memory tile with +1 column padding to eliminate bank conflicts */
  __shared__ DATA_TYPE tile[TILE_DIM][TILE_DIM + 1];

  int x = blockIdx.x * TILE_DIM + threadIdx.x;
  int y = blockIdx.y * TILE_DIM + threadIdx.y;

  /* Coalesced read from global memory into shared memory */

  if (x < n && y < n)
    tile[threadIdx.y][threadIdx.x] = in[y * n + x];

  /* Ensure the entire tile is loaded before transposed writes begin */

  __syncthreads();

  x = blockIdx.y * TILE_DIM + threadIdx.x;
  y = blockIdx.x * TILE_DIM + threadIdx.y;

  /* Coalesced write from shared memory to transposed global memory */

  if (x < n && y < n)
    out[y * n + x] = tile[threadIdx.x][threadIdx.y];
}

/*
 * Fused out-of-place transpose for two matrices (X and B) in a single launch.
 * Halves transpose kernel launch overhead and amortizes index calculations.
 */
__global__ static void transpose_pair_kernel(int n, const DATA_TYPE *in1,
                                             const DATA_TYPE *in2,
                                             DATA_TYPE *out1, DATA_TYPE *out2) {
  /* Shared-memory tiles with +1 column padding to eliminate bank conflicts */
  __shared__ DATA_TYPE tile1[TILE_DIM][TILE_DIM + 1];
  __shared__ DATA_TYPE tile2[TILE_DIM][TILE_DIM + 1];

  int x = blockIdx.x * TILE_DIM + threadIdx.x;
  int y = blockIdx.y * TILE_DIM + threadIdx.y;

  /* Coalesced reads from global memory into shared memory */
  if (x < n && y < n) {
    int idx = y * n + x;
    tile1[threadIdx.y][threadIdx.x] = in1[idx];
    tile2[threadIdx.y][threadIdx.x] = in2[idx];
  }

  /* Ensure both tiles are loaded before transposed writes begin */
  __syncthreads();

  x = blockIdx.y * TILE_DIM + threadIdx.x;
  y = blockIdx.x * TILE_DIM + threadIdx.y;

  /* Coalesced writes from shared memory to transposed global memory */
  if (x < n && y < n) {
    int out_idx = y * n + x;
    out1[out_idx] = tile1[threadIdx.x][threadIdx.y];
    out2[out_idx] = tile2[threadIdx.x][threadIdx.y];
  }
}

/*
 * Row-wise sweep executed on transposed matrices (X_T, A_T, B_T).
 * Since original rows are now columns, adjacent threads (`i1`, `i1 + 1`, ...)
 * access contiguous locations in global memory -> 100% coalesced accesses.
 */
__global__ static void adi_row_coalesced_kernel(int n, DATA_TYPE *X_T,
                                                const DATA_TYPE *A_T,
                                                DATA_TYPE *B_T) {
  int i1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (i1 >= n)
    return;

  for (int i2 = 1; i2 < n; i2++) {
    X_T[i2 * n + i1] = X_T[i2 * n + i1] - X_T[(i2 - 1) * n + i1] *
                                              A_T[i2 * n + i1] /
                                              B_T[(i2 - 1) * n + i1];
    B_T[i2 * n + i1] = B_T[i2 * n + i1] - A_T[i2 * n + i1] * A_T[i2 * n + i1] /
                                              B_T[(i2 - 1) * n + i1];
  }

  X_T[(n - 1) * n + i1] = X_T[(n - 1) * n + i1] / B_T[(n - 1) * n + i1];

  for (int i2 = 0; i2 < n - 2; i2++) {
    X_T[(n - i2 - 2) * n + i1] =
        (X_T[(n - 2 - i2) * n + i1] -
         X_T[(n - 2 - i2 - 1) * n + i1] * A_T[(n - i2 - 3) * n + i1]) /
        B_T[(n - 3 - i2) * n + i1];
  }
}

/*
 * Column-wise sweep on original matrices (X, A, B).
 * Adjacent threads (`i2`, `i2 + 1`, ...) access contiguous locations ->
 * 100% coalesced accesses.
 */
__global__ static void adi_col_kernel(int n, DATA_TYPE *X, const DATA_TYPE *A,
                                      DATA_TYPE *B) {
  int i2 = blockIdx.x * blockDim.x + threadIdx.x;
  if (i2 >= n)
    return;

  for (int i1 = 1; i1 < n; i1++) {
    X[i1 * n + i2] = X[i1 * n + i2] - X[(i1 - 1) * n + i2] * A[i1 * n + i2] /
                                          B[(i1 - 1) * n + i2];
    B[i1 * n + i2] =
        B[i1 * n + i2] - A[i1 * n + i2] * A[i1 * n + i2] / B[(i1 - 1) * n + i2];
  }

  X[(n - 1) * n + i2] = X[(n - 1) * n + i2] / B[(n - 1) * n + i2];

  for (int i1 = 0; i1 < n - 2; i1++) {
    X[(n - 2 - i1) * n + i2] =
        (X[(n - 2 - i1) * n + i2] -
         X[(n - i1 - 3) * n + i2] * A[(n - 3 - i1) * n + i2]) /
        B[(n - 2 - i1) * n + i2];
  }
}

/* Main computational kernel. The whole function will be timed,
   including the call and return. */
static void kernel_adi(int tsteps, int n, DATA_TYPE POLYBENCH_2D(X, N, N, n, n),
                       DATA_TYPE POLYBENCH_2D(A, N, N, n, n),
                       DATA_TYPE POLYBENCH_2D(B, N, N, n, n)) {
  /* Con UVM i puntatori sono già accessibili sia da CPU che da GPU */
  DATA_TYPE *d_X = &X[0][0];
  DATA_TYPE *d_A = &A[0][0];
  DATA_TYPE *d_B = &B[0][0];

  DATA_TYPE *d_X_T = NULL, *d_A_T = NULL, *d_B_T = NULL;
  size_t size = (size_t)n * (size_t)n * sizeof(DATA_TYPE);
  CUDA_CHECK(cudaMalloc((void **)&d_X_T, size));
  CUDA_CHECK(cudaMalloc((void **)&d_A_T, size));
  CUDA_CHECK(cudaMalloc((void **)&d_B_T, size));

  /* 1D launch configuration for row/column sweep kernels */

  const int blockSize = 256;
  const int gridSize = (n + blockSize - 1) / blockSize;

  /* 2D launch configuration for shared-memory matrix transpose */

  dim3 transposeBlock(TILE_DIM, TILE_DIM);
  dim3 transposeGrid((n + TILE_DIM - 1) / TILE_DIM,
                     (n + TILE_DIM - 1) / TILE_DIM);

  /* A è di sola lettura: la trasponiamo una sola volta prima del ciclo
   * temporale. */
  transpose_kernel<<<transposeGrid, transposeBlock>>>(n, d_A, d_A_T);
  CUDA_CHECK(cudaGetLastError());

  for (int t = 0; t < _PB_TSTEPS; t++) {
    /* Transpose X and B to achieve coalesced accesses in the row sweep */
    transpose_pair_kernel<<<transposeGrid, transposeBlock>>>(n, d_X, d_B, d_X_T, d_B_T);
    CUDA_CHECK(cudaGetLastError());

    adi_row_coalesced_kernel<<<gridSize, blockSize>>>(n, d_X_T, d_A_T, d_B_T);
    CUDA_CHECK(cudaGetLastError());

    /* Ritrasponi X_T e B_T prima dello sweep per colonne */
    transpose_pair_kernel<<<transposeGrid, transposeBlock>>>(n, d_X_T, d_B_T, d_X, d_B);
    CUDA_CHECK(cudaGetLastError());

    adi_col_kernel<<<gridSize, blockSize>>>(n, d_X, d_A, d_B);
    CUDA_CHECK(cudaGetLastError());
  }

  /* Sincronizza prima che l'host legga X in print_array */
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaFree(d_X_T));
  CUDA_CHECK(cudaFree(d_A_T));
  CUDA_CHECK(cudaFree(d_B_T));
}

int main(int argc, char **argv) {
  /* Retrieve problem size. */
  int n = N;
  int tsteps = TSTEPS;

  /* Allocazione in Unified Virtual Memory (accessibile da CPU e GPU) */
  DATA_TYPE(*X)[N] = NULL;
  DATA_TYPE(*A)[N] = NULL;
  DATA_TYPE(*B)[N] = NULL;
  size_t size = (size_t)n * (size_t)n * sizeof(DATA_TYPE);

  CUDA_CHECK(cudaMallocManaged((void **)&X, size));
  CUDA_CHECK(cudaMallocManaged((void **)&A, size));
  CUDA_CHECK(cudaMallocManaged((void **)&B, size));

  /* Initialize array(s). */
  init_array(n, X, A, B);

  /* Start timer. */
  polybench_start_instruments;

  /* Run kernel. */
  kernel_adi(tsteps, n, X, A, B);

  /* Stop and print timer. */
  polybench_stop_instruments;
  polybench_print_instruments;

  /* Prevent dead-code elimination. All live-out data must be printed
     by the function call in argument. */
  polybench_prevent_dce(print_array(n, X));

  /* Be clean.   */
  CUDA_CHECK(cudaFree(X));
  CUDA_CHECK(cudaFree(A));
  CUDA_CHECK(cudaFree(B));

  return 0;
}



