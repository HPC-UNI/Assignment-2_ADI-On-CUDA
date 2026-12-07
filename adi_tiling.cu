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

#define TILE_DIM 16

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

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,         \
              cudaGetErrorString(err));                                        \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

/* ============================================================================
 * KERNEL: ADI - Tiling Version (Shared Memory Tiling for Row-Wise Sweep)
 * Author: Raffaele Cimino
 *
 * Optimization Strategy:
 *   1. Shared-Memory Tiling (adi_row_kernel_opt):
 *      - Eliminates the need for out-of-place matrix transposition.
 *      - A 2D thread block (TILE_DIM x TILE_DIM) loads tiles of X, A,
 *        and B into shared memory (s_X, s_A, s_B with +1 padding to
 *        avoid bank conflicts) using coalesced global memory accesses.
 *      - One thread per row (ty == 0) executes the sequential forward and
 *        backward sweeps in fast shared memory, carrying boundary values
 *        (carry_X, carry_B) across tiles in registers.
 *      - The last tile of the forward sweep is kept in shared memory to
 *        immediately start the backward sweep, saving global memory traffic.
 *
 *   2. Coalesced Column-Wise Sweep (adi_col_kernel):
 *      - Standard 1D thread-per-column kernel, already 100% coalesced.
 * ============================================================================
 */
/* Row-wise sweep optimized with Shared Memory Tiling */
__global__ static void adi_row_kernel_opt(int n, DATA_TYPE *__restrict__ X,
                                          const DATA_TYPE *__restrict__ A,
                                          DATA_TYPE *__restrict__ B) {
  // +1 padding to avoid shared-memory bank conflicts
  __shared__ DATA_TYPE s_X[TILE_DIM][TILE_DIM + 1];
  __shared__ DATA_TYPE s_A[TILE_DIM][TILE_DIM + 1];
  __shared__ DATA_TYPE s_B[TILE_DIM][TILE_DIM + 1];

  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int base_row = blockIdx.x * TILE_DIM;
  int my_row = base_row + tx;

  DATA_TYPE carry_X = 0.0;
  DATA_TYPE carry_B = 0.0;

  /* =========================================================================
   * 1. FORWARD SWEEP (left to right, tile by tile)
   * =========================================================================
   */
  for (int tile_col = 0; tile_col < n; tile_col += TILE_DIM) {
    int g_row = base_row + ty;
    int g_col = tile_col + tx;

    // Coalesced load into shared memory
    if (g_row < n && g_col < n) {
      int idx = g_row * n + g_col;
      s_X[ty][tx] = X[idx];
      s_A[ty][tx] = A[idx];
      s_B[ty][tx] = B[idx];
    }
    /* Synchronize threads within the block before/after shared-memory access */
    __syncthreads();

    int limit_k = (n - tile_col < TILE_DIM) ? (n - tile_col) : TILE_DIM;

    // Process each row in shared memory (one thread per row in the tile)
    if (ty == 0 && my_row < n) {
      int start_k = 1;

      if (tile_col > 0) {
        DATA_TYPE a_val = s_A[tx][0];
        s_X[tx][0] = s_X[tx][0] - carry_X * a_val / carry_B;
        s_B[tx][0] = s_B[tx][0] - a_val * a_val / carry_B;
      }

      for (int k = start_k; k < limit_k; k++) {
        DATA_TYPE a_val = s_A[tx][k];
        DATA_TYPE b_prev = s_B[tx][k - 1];
        s_X[tx][k] = s_X[tx][k] - s_X[tx][k - 1] * a_val / b_prev;
        s_B[tx][k] = s_B[tx][k] - a_val * a_val / b_prev;
      }

      // Save the last element of the current tile for the next tile
      carry_X = s_X[tx][limit_k - 1];
      carry_B = s_B[tx][limit_k - 1];

      // 2. BOUNDARY NORMALIZATION (only on the rightmost tile)
      if (tile_col + limit_k == n) {
        s_X[tx][limit_k - 1] = s_X[tx][limit_k - 1] / s_B[tx][limit_k - 1];
      }
    }
    /* Synchronize threads within the block before/after shared-memory access */
    __syncthreads();

    // Coalesced write to global memory (excluding the last tile, which
    // is reused immediately to start the backward sweep)
    if (tile_col + limit_k < n) {
      if (g_row < n && g_col < n) {
        int idx = g_row * n + g_col;
        X[idx] = s_X[ty][tx];
        B[idx] = s_B[ty][tx];
      }
      /* Synchronize threads within the block before/after shared-memory access
       */
      __syncthreads();
    }
  }

  /* =========================================================================
   * 3. BACKWARD SWEEP (right to left, tile by tile)
   * =========================================================================
   */
  int num_tiles = (n + TILE_DIM - 1) / TILE_DIM;

  for (int t = num_tiles - 1; t >= 0; t--) {
    int tile_col = t * TILE_DIM;
    int limit_k = (n - tile_col < TILE_DIM) ? (n - tile_col) : TILE_DIM;
    int g_row = base_row + ty;
    int g_col = tile_col + tx;

    // The last tile (t == num_tiles - 1) is already in shared memory!
    // Carichiamo dalla global memory solo per i tile precedenti.
    if (t < num_tiles - 1) {
      if (g_row < n && g_col < n) {
        int idx = g_row * n + g_col;
        s_X[ty][tx] = X[idx];
        s_A[ty][tx] = A[idx];
        s_B[ty][tx] = B[idx];
      }
      /* Synchronize threads within the block before/after shared-memory access
       */
      __syncthreads();
    }

    if (ty == 0 && my_row < n) {
      // Se siamo nell'ultimo tile a destra, saltiamo l'elemento n-1 (già
      // normalizzato)
      int start_k = (t == num_tiles - 1) ? (limit_k - 2) : (limit_k - 1);
      // Nella colonna globale 0 ci fermiamo (il ciclo originale fa n - 2
      // iterazioni: da n-2 a 1)
      int end_k = (t == 0) ? 1 : 0;

      for (int k = start_k; k >= end_k; k--) {
        if (k > 0) {
          s_X[tx][k] =
              (s_X[tx][k] - s_X[tx][k - 1] * s_A[tx][k - 1]) / s_B[tx][k - 1];
        } else {
          // k == 0 (e t > 0): necessita dell'elemento a sinistra dal tile
          // precedente Lo leggiamo direttamente dalla global memory (g_col_prev
          // = tile_col - 1)
          int prev_idx = my_row * n + (tile_col - 1);
          s_X[tx][0] = (s_X[tx][0] - X[prev_idx] * A[prev_idx]) / B[prev_idx];
        }
      }
    }
    /* Synchronize threads within the block before/after shared-memory access */
    __syncthreads();

    // Scrittura coalescente del risultato finale di X in global memory
    if (g_row < n && g_col < n) {
      int idx = g_row * n + g_col;
      X[idx] = s_X[ty][tx];
      // Se è l'ultimo tile, scriviamo anche B che non era stato salvato alla
      // fine del forward sweep
      if (t == num_tiles - 1) {
        B[idx] = s_B[ty][tx];
      }
    }
    /* Synchronize threads within the block before/after shared-memory access */
    __syncthreads();
  }
}

/* Column-wise sweep (già coalescente lungo le colonne, ottimizzato con
 * __restrict__). */
__global__ static void adi_col_kernel(int n, DATA_TYPE *__restrict__ X,
                                      const DATA_TYPE *__restrict__ A,
                                      DATA_TYPE *__restrict__ B) {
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

/* Main computational kernel. */
static void kernel_adi(int tsteps, int n, DATA_TYPE POLYBENCH_2D(X, N, N, n, n),
                       DATA_TYPE POLYBENCH_2D(A, N, N, n, n),
                       DATA_TYPE POLYBENCH_2D(B, N, N, n, n)) {
  DATA_TYPE *d_X = NULL;
  DATA_TYPE *d_A = NULL;
  DATA_TYPE *d_B = NULL;
  size_t size = (size_t)n * (size_t)n * sizeof(DATA_TYPE);

  CUDA_CHECK(cudaMalloc((void **)&d_X, size));
  CUDA_CHECK(cudaMalloc((void **)&d_A, size));
  CUDA_CHECK(cudaMalloc((void **)&d_B, size));

  CUDA_CHECK(cudaMemcpy(d_X, &X[0][0], size, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_A, &A[0][0], size, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, &B[0][0], size, cudaMemcpyHostToDevice));

  // Configurazione per adi_row_kernel_opt (Blocco 2D 16x16, Grid 1D)
  dim3 rowBlockSize(TILE_DIM, TILE_DIM);
  dim3 rowGridSize((n + TILE_DIM - 1) / TILE_DIM);

  // Configurazione per adi_col_kernel (Blocco 1D 256, Grid 1D)
  const int colBlockSize = 256;
  const int colGridSize = (n + colBlockSize - 1) / colBlockSize;

  for (int t = 0; t < _PB_TSTEPS; t++) {
    adi_row_kernel_opt<<<rowGridSize, rowBlockSize>>>(n, d_X, d_A, d_B);
    CUDA_CHECK(cudaGetLastError());

    adi_col_kernel<<<colGridSize, colBlockSize>>>(n, d_X, d_A, d_B);
    CUDA_CHECK(cudaGetLastError());
  }

  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaMemcpy(&X[0][0], d_X, size, cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaFree(d_X));
  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
}

int main(int argc, char **argv) {
  int n = N;
  int tsteps = TSTEPS;

  DATA_TYPE(*X)[N] = NULL;
  DATA_TYPE(*A)[N] = NULL;
  DATA_TYPE(*B)[N] = NULL;
  size_t size = (size_t)n * (size_t)n * sizeof(DATA_TYPE);

  CUDA_CHECK(cudaMallocHost((void **)&X, size));
  CUDA_CHECK(cudaMallocHost((void **)&A, size));
  CUDA_CHECK(cudaMallocHost((void **)&B, size));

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
