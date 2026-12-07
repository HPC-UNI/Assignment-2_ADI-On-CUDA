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
 * KERNEL: ADI - Version 4 (v4_zerocopy - Zero-Copy Mapped Memory + Register Cache)
 * Target: NVIDIA Jetson Nano (Maxwell sm_53, 1 SM, Shared LPDDR4)
 *
 * Optimization Strategy:
 *   1. Zero-Copy Mapped Memory (cudaHostAllocMapped):
 *      - Avoids physical memory duplication (cudaMemcpy) and UVM page faults
 *        on Tegra unified physical RAM, while keeping transposed buffers in
 *        L2-cached device memory (cudaMalloc).
 *   2. Fused Pair Transpose (transpose_pair_kernel):
 *      - Transposes X and B together in a single launch, eliminating multi-stream
 *        and cudaEvent synchronization overhead on a single-SM GPU.
 *   3. Register Caching + 256-thread Sweep Blocks:
 *      - Caches recurrence values in registers with exact IEEE-754 division
 *        ordering and maximizes SM occupancy (256 threads/block).
 * ============================================================================ */

__global__ static void transpose_kernel(int n, const DATA_TYPE *__restrict__ in,
                                        DATA_TYPE *__restrict__ out) {
  __shared__ DATA_TYPE tile[TILE_DIM][TILE_DIM + 1];

  int x = blockIdx.x * TILE_DIM + threadIdx.x;
  int y = blockIdx.y * TILE_DIM + threadIdx.y;

  if (x < n && y < n)
    tile[threadIdx.y][threadIdx.x] = in[y * n + x];

  __syncthreads();

  x = blockIdx.y * TILE_DIM + threadIdx.x;
  y = blockIdx.x * TILE_DIM + threadIdx.y;

  if (x < n && y < n)
    out[y * n + x] = tile[threadIdx.x][threadIdx.y];
}

__global__ static void transpose_pair_kernel(int n,
                                             const DATA_TYPE *__restrict__ in1,
                                             const DATA_TYPE *__restrict__ in2,
                                             DATA_TYPE *__restrict__ out1,
                                             DATA_TYPE *__restrict__ out2) {
  __shared__ DATA_TYPE tile1[TILE_DIM][TILE_DIM + 1];
  __shared__ DATA_TYPE tile2[TILE_DIM][TILE_DIM + 1];

  int x = blockIdx.x * TILE_DIM + threadIdx.x;
  int y = blockIdx.y * TILE_DIM + threadIdx.y;

  if (x < n && y < n) {
    int idx = y * n + x;
    tile1[threadIdx.y][threadIdx.x] = in1[idx];
    tile2[threadIdx.y][threadIdx.x] = in2[idx];
  }

  __syncthreads();

  x = blockIdx.y * TILE_DIM + threadIdx.x;
  y = blockIdx.x * TILE_DIM + threadIdx.y;

  if (x < n && y < n) {
    int out_idx = y * n + x;
    out1[out_idx] = tile1[threadIdx.x][threadIdx.y];
    out2[out_idx] = tile2[threadIdx.x][threadIdx.y];
  }
}

__global__ static void adi_row_coalesced_kernel(int n,
                                                DATA_TYPE *__restrict__ X_T,
                                                const DATA_TYPE *__restrict__ A_T,
                                                DATA_TYPE *__restrict__ B_T) {
  int i1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (i1 >= n)
    return;

  /* Forward sweep con register caching di x_prev e b_prev */
  DATA_TYPE x_prev = X_T[i1];
  DATA_TYPE b_prev = B_T[i1];

  for (int i2 = 1; i2 < n; i2++) {
    int idx = i2 * n + i1;
    DATA_TYPE a_cur = A_T[idx];
    x_prev = X_T[idx] - x_prev * a_cur / b_prev;
    b_prev = B_T[idx] - a_cur * a_cur / b_prev;
    X_T[idx] = x_prev;
    B_T[idx] = b_prev;
  }

  X_T[(n - 1) * n + i1] = X_T[(n - 1) * n + i1] / b_prev;

  /* Backward sweep con register caching di x_curr */
  if (n > 2) {
    DATA_TYPE x_curr = X_T[(n - 2) * n + i1];
    for (int i2 = 0; i2 < n - 2; i2++) {
      int prev_idx = (n - 3 - i2) * n + i1;
      DATA_TYPE x_left = X_T[prev_idx];
      X_T[(n - i2 - 2) * n + i1] =
          (x_curr - x_left * A_T[prev_idx]) / B_T[prev_idx];
      x_curr = x_left;
    }
  }
}

__global__ static void adi_col_kernel(int n, DATA_TYPE *__restrict__ X,
                                      const DATA_TYPE *__restrict__ A,
                                      DATA_TYPE *__restrict__ B) {
  int i2 = blockIdx.x * blockDim.x + threadIdx.x;
  if (i2 >= n)
    return;

  /* Forward sweep con register caching di x_prev e b_prev */
  DATA_TYPE x_prev = X[i2];
  DATA_TYPE b_prev = B[i2];

  for (int i1 = 1; i1 < n; i1++) {
    int idx = i1 * n + i2;
    DATA_TYPE a_cur = A[idx];
    x_prev = X[idx] - x_prev * a_cur / b_prev;
    b_prev = B[idx] - a_cur * a_cur / b_prev;
    X[idx] = x_prev;
    B[idx] = b_prev;
  }

  X[(n - 1) * n + i2] = X[(n - 1) * n + i2] / b_prev;

  /* Backward sweep con register caching di x_curr */
  if (n > 2) {
    DATA_TYPE x_curr = X[(n - 2) * n + i2];
    for (int i1 = 0; i1 < n - 2; i1++) {
      int prev_idx = (n - 3 - i1) * n + i2;
      int cur_idx = (n - 2 - i1) * n + i2;
      DATA_TYPE x_left = X[prev_idx];
      X[cur_idx] = (x_curr - x_left * A[prev_idx]) / B[cur_idx];
      x_curr = x_left;
    }
  }
}

static void kernel_adi(int tsteps, int n, DATA_TYPE POLYBENCH_2D(X, N, N, n, n),
                       DATA_TYPE POLYBENCH_2D(A, N, N, n, n),
                       DATA_TYPE POLYBENCH_2D(B, N, N, n, n)) {
  DATA_TYPE *d_X = NULL, *d_A = NULL, *d_B = NULL;
  CUDA_CHECK(cudaHostGetDevicePointer((void **)&d_X, &X[0][0], 0));
  CUDA_CHECK(cudaHostGetDevicePointer((void **)&d_A, &A[0][0], 0));
  CUDA_CHECK(cudaHostGetDevicePointer((void **)&d_B, &B[0][0], 0));

  DATA_TYPE *d_X_T = NULL, *d_A_T = NULL, *d_B_T = NULL;
  size_t size = (size_t)n * (size_t)n * sizeof(DATA_TYPE);
  CUDA_CHECK(cudaMalloc((void **)&d_X_T, size));
  CUDA_CHECK(cudaMalloc((void **)&d_A_T, size));
  CUDA_CHECK(cudaMalloc((void **)&d_B_T, size));

  const int blockSize = 256;
  const int gridSize = (n + blockSize - 1) / blockSize;

  dim3 transposeBlock(TILE_DIM, TILE_DIM);
  dim3 transposeGrid((n + TILE_DIM - 1) / TILE_DIM,
                     (n + TILE_DIM - 1) / TILE_DIM);

  /* A è di sola lettura: la trasponiamo una sola volta prima del ciclo */
  transpose_kernel<<<transposeGrid, transposeBlock>>>(n, d_A, d_A_T);
  CUDA_CHECK(cudaGetLastError());

  for (int t = 0; t < _PB_TSTEPS; t++) {
    /* 1. Trasposizione fusa di X e B per accesso coalescente sulle righe */
    transpose_pair_kernel<<<transposeGrid, transposeBlock>>>(n, d_X, d_B, d_X_T,
                                                             d_B_T);
    CUDA_CHECK(cudaGetLastError());

    /* 2. Row sweep coalescente con register caching */
    adi_row_coalesced_kernel<<<gridSize, blockSize>>>(n, d_X_T, d_A_T, d_B_T);
    CUDA_CHECK(cudaGetLastError());

    /* 3. Ritrasposizione fusa di X_T e B_T prima dello sweep per colonne */
    transpose_pair_kernel<<<transposeGrid, transposeBlock>>>(n, d_X_T, d_B_T,
                                                             d_X, d_B);
    CUDA_CHECK(cudaGetLastError());

    /* 4. Column sweep coalescente con register caching */
    adi_col_kernel<<<gridSize, blockSize>>>(n, d_X, d_A, d_B);
    CUDA_CHECK(cudaGetLastError());
  }

  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaFree(d_X_T));
  CUDA_CHECK(cudaFree(d_A_T));
  CUDA_CHECK(cudaFree(d_B_T));
}

int main(int argc, char **argv) {
  int n = N;
  int tsteps = TSTEPS;

  /* Abilita il mapping Zero-Copy (necessario prima di cudaHostAllocMapped) */
  CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));

  DATA_TYPE(*X)[N] = NULL;
  DATA_TYPE(*A)[N] = NULL;
  DATA_TYPE(*B)[N] = NULL;
  size_t size = (size_t)n * (size_t)n * sizeof(DATA_TYPE);

  CUDA_CHECK(cudaHostAlloc((void **)&X, size, cudaHostAllocMapped));
  CUDA_CHECK(cudaHostAlloc((void **)&A, size, cudaHostAllocMapped));
  CUDA_CHECK(cudaHostAlloc((void **)&B, size, cudaHostAllocMapped));

  init_array(n, X, A, B);

  polybench_start_instruments;

  kernel_adi(tsteps, n, X, A, B);

  polybench_stop_instruments;
  polybench_print_instruments;

  polybench_prevent_dce(print_array(n, X));

  CUDA_CHECK(cudaFreeHost(X));
  CUDA_CHECK(cudaFreeHost(A));
  CUDA_CHECK(cudaFreeHost(B));

  return 0;
}