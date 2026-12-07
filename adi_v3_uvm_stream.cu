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
 * KERNEL: ADI - Version 3 UVM Stream (v3_uvm_stream - Dual-Stream + Register Caching)
 * Author: Raffaele Cimino
 *
 * Optimization Strategy:
 *   1. Single transpose_kernel executed concurrently on streamX and streamB
 *      with GPU-side cudaEventRecord / cudaStreamWaitEvent synchronization
 *      (eliminating transpose_pair_kernel and reducing per-block SMEM usage).
 *   2. Register caching of recurrence values in both row and column sweeps
 *      to halve redundant global memory reads.
 * ============================================================================
 */
__global__ static void transpose_kernel(int n, const DATA_TYPE *in,
                                        DATA_TYPE *out) {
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

__global__ static void adi_row_coalesced_kernel(int n, DATA_TYPE *X_T,
                                                const DATA_TYPE *A_T,
                                                DATA_TYPE *B_T) {
  int i1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (i1 >= n)
    return;

  /* Forward sweep con register caching di x_prev e b_prev */
  DATA_TYPE x_prev = X_T[i1];
  DATA_TYPE b_prev = B_T[i1];

  for (int i2 = 1; i2 < n; i2++) {
    DATA_TYPE a_cur = A_T[i2 * n + i1];
    x_prev = X_T[i2 * n + i1] - x_prev * a_cur / b_prev;
    b_prev = B_T[i2 * n + i1] - a_cur * a_cur / b_prev;
    X_T[i2 * n + i1] = x_prev;
    B_T[i2 * n + i1] = b_prev;
  }

  X_T[(n - 1) * n + i1] = X_T[(n - 1) * n + i1] / b_prev;

  /* Backward sweep con register caching di x_curr (identico a PolyBench) */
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

__global__ static void adi_col_kernel(int n, DATA_TYPE *X, const DATA_TYPE *A,
                                      DATA_TYPE *B) {
  int i2 = blockIdx.x * blockDim.x + threadIdx.x;
  if (i2 >= n)
    return;

  /* Forward sweep con register caching di x_prev e b_prev */
  DATA_TYPE x_prev = X[i2];
  DATA_TYPE b_prev = B[i2];

  for (int i1 = 1; i1 < n; i1++) {
    DATA_TYPE a_cur = A[i1 * n + i2];
    x_prev = X[i1 * n + i2] - x_prev * a_cur / b_prev;
    b_prev = B[i1 * n + i2] - a_cur * a_cur / b_prev;
    X[i1 * n + i2] = x_prev;
    B[i1 * n + i2] = b_prev;
  }

  X[(n - 1) * n + i2] = X[(n - 1) * n + i2] / b_prev;

  /* Backward sweep con register caching di x_curr */
  if (n > 2) {
    DATA_TYPE x_curr = X[(n - 2) * n + i2];
    for (int i1 = 0; i1 < n - 2; i1++) {
      int prev_idx = (n - 3 - i1) * n + i2;
      DATA_TYPE x_left = X[prev_idx];
      X[(n - 2 - i1) * n + i2] =
          (x_curr - x_left * A[prev_idx]) / B[(n - 2 - i1) * n + i2];
      x_curr = x_left;
    }
  }
}

static void kernel_adi(int tsteps, int n, DATA_TYPE POLYBENCH_2D(X, N, N, n, n),
                       DATA_TYPE POLYBENCH_2D(A, N, N, n, n),
                       DATA_TYPE POLYBENCH_2D(B, N, N, n, n)) {
  DATA_TYPE *d_X = &X[0][0];
  DATA_TYPE *d_A = &A[0][0];
  DATA_TYPE *d_B = &B[0][0];

  DATA_TYPE *d_X_T = NULL, *d_A_T = NULL, *d_B_T = NULL;
  size_t size = (size_t)n * (size_t)n * sizeof(DATA_TYPE);
  CUDA_CHECK(cudaMalloc((void **)&d_X_T, size));
  CUDA_CHECK(cudaMalloc((void **)&d_A_T, size));
  CUDA_CHECK(cudaMalloc((void **)&d_B_T, size));

  /* Creazione dei due stream asincroni e degli eventi di sincronizzazione */
  cudaStream_t streamX, streamB;
  cudaEvent_t evX, evB;
  CUDA_CHECK(cudaStreamCreate(&streamX));
  CUDA_CHECK(cudaStreamCreate(&streamB));
  CUDA_CHECK(cudaEventCreateWithFlags(&evX, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&evB, cudaEventDisableTiming));

  const int blockSize = 32;
  const int gridSize = (n + blockSize - 1) / blockSize;

  dim3 transposeBlock(TILE_DIM, TILE_DIM);
  dim3 transposeGrid((n + TILE_DIM - 1) / TILE_DIM,
                     (n + TILE_DIM - 1) / TILE_DIM);

  /* A è sola lettura: trasposta una sola volta su streamX */
  transpose_kernel<<<transposeGrid, transposeBlock, 0, streamX>>>(n, d_A, d_A_T);
  CUDA_CHECK(cudaGetLastError());

  for (int t = 0; t < _PB_TSTEPS; t++) {
    /* 1. Trasposizione concorrente di X (streamX) e B (streamB) */
    transpose_kernel<<<transposeGrid, transposeBlock, 0, streamX>>>(n, d_X, d_X_T);
    transpose_kernel<<<transposeGrid, transposeBlock, 0, streamB>>>(n, d_B, d_B_T);

    /* streamX attende che streamB finisca d_B_T prima del row sweep */
    CUDA_CHECK(cudaEventRecord(evB, streamB));
    CUDA_CHECK(cudaStreamWaitEvent(streamX, evB, 0));

    /* 2. Row sweep coalescente su streamX */
    adi_row_coalesced_kernel<<<gridSize, blockSize, 0, streamX>>>(n, d_X_T, d_A_T, d_B_T);

    /* streamB attende che streamX finisca di aggiornare d_B_T */
    CUDA_CHECK(cudaEventRecord(evX, streamX));
    CUDA_CHECK(cudaStreamWaitEvent(streamB, evX, 0));

    /* 3. Ritrasposizione concorrente di X_T (streamX) e B_T (streamB) */
    transpose_kernel<<<transposeGrid, transposeBlock, 0, streamX>>>(n, d_X_T, d_X);
    transpose_kernel<<<transposeGrid, transposeBlock, 0, streamB>>>(n, d_B_T, d_B);

    /* streamX attende che streamB finisca d_B prima del column sweep */
    CUDA_CHECK(cudaEventRecord(evB, streamB));
    CUDA_CHECK(cudaStreamWaitEvent(streamX, evB, 0));

    /* 4. Column sweep coalescente su streamX */
    adi_col_kernel<<<gridSize, blockSize, 0, streamX>>>(n, d_X, d_A, d_B);

    /* streamB attende che streamX finisca di aggiornare d_B prima del timestep t+1 */
    CUDA_CHECK(cudaEventRecord(evX, streamX));
    CUDA_CHECK(cudaStreamWaitEvent(streamB, evX, 0));
  }

  CUDA_CHECK(cudaStreamSynchronize(streamX));

  CUDA_CHECK(cudaEventDestroy(evX));
  CUDA_CHECK(cudaEventDestroy(evB));
  CUDA_CHECK(cudaStreamDestroy(streamX));
  CUDA_CHECK(cudaStreamDestroy(streamB));

  CUDA_CHECK(cudaFree(d_X_T));
  CUDA_CHECK(cudaFree(d_A_T));
  CUDA_CHECK(cudaFree(d_B_T));
}

int main(int argc, char **argv) {
  int n = N;
  int tsteps = TSTEPS;

  DATA_TYPE(*X)[N] = NULL;
  DATA_TYPE(*A)[N] = NULL;
  DATA_TYPE(*B)[N] = NULL;
  size_t size = (size_t)n * (size_t)n * sizeof(DATA_TYPE);

  CUDA_CHECK(cudaMallocManaged((void **)&X, size));
  CUDA_CHECK(cudaMallocManaged((void **)&A, size));
  CUDA_CHECK(cudaMallocManaged((void **)&B, size));

  init_array(n, X, A, B);

  polybench_start_instruments;
  kernel_adi(tsteps, n, X, A, B);
  polybench_stop_instruments;
  polybench_print_instruments;

  polybench_prevent_dce(print_array(n, X));

  CUDA_CHECK(cudaFree(X));
  CUDA_CHECK(cudaFree(A));
  CUDA_CHECK(cudaFree(B));

  return 0;
}