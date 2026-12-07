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
 * KERNEL: ADI - Version 1 UVM (v1_uvm - Unified Virtual Memory)
 * Author: Raffaele Cimino
 *
 * Optimization Strategy (over v1_paged):
 *   1. Unified Virtual Memory (cudaMallocManaged):
 *      - Arrays X, A, and B are allocated in managed memory, accessible
 *        from both host and device using the same pointer.
 *      - Eliminates explicit cudaMalloc and cudaMemcpy calls; page
 *        migration between host and device is handled automatically by the
 *        CUDA driver on page fault.
 *
 *   2. 1D Thread-per-Row / Thread-per-Column Mapping:
 *      - Same kernel structure as v1_paged: 1D grid of 256-thread blocks.
 *      - Requires cudaDeviceSynchronize() after the timestep loop before
 *        the host accesses X (e.g., in print_array).
 * ============================================================================
 */
/* Row-wise sweep (forward elimination, boundary normalization, backward
 * substitution). Each thread handles one row `i1`. */
__global__ static void adi_row_kernel(int n, DATA_TYPE *X, const DATA_TYPE *A,
                                      DATA_TYPE *B) {
  int i1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (i1 >= n)
    return;

  for (int i2 = 1; i2 < n; i2++) {
    X[i1 * n + i2] = X[i1 * n + i2] - X[i1 * n + (i2 - 1)] * A[i1 * n + i2] /
                                          B[i1 * n + (i2 - 1)];
    B[i1 * n + i2] =
        B[i1 * n + i2] - A[i1 * n + i2] * A[i1 * n + i2] / B[i1 * n + (i2 - 1)];
  }

  X[i1 * n + (n - 1)] = X[i1 * n + (n - 1)] / B[i1 * n + (n - 1)];

  for (int i2 = 0; i2 < n - 2; i2++) {
    X[i1 * n + (n - i2 - 2)] =
        (X[i1 * n + (n - 2 - i2)] -
         X[i1 * n + (n - 2 - i2 - 1)] * A[i1 * n + (n - i2 - 3)]) /
        B[i1 * n + (n - 3 - i2)];
  }
}

/* Column-wise sweep (forward elimination, boundary normalization, backward
 * substitution). */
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
  /* With UVM, pointers are directly accessible from both CPU and GPU */
  DATA_TYPE *d_X = &X[0][0];
  DATA_TYPE *d_A = &A[0][0];
  DATA_TYPE *d_B = &B[0][0];

  const int blockSize = 256;
  const int gridSize = (n + blockSize - 1) / blockSize;

  for (int t = 0; t < _PB_TSTEPS; t++) {
    adi_row_kernel<<<gridSize, blockSize>>>(n, d_X, d_A, d_B);
    CUDA_CHECK(cudaGetLastError());

    adi_col_kernel<<<gridSize, blockSize>>>(n, d_X, d_A, d_B);
    CUDA_CHECK(cudaGetLastError());
  }

  /* Synchronize before host reads X in print_array */
  CUDA_CHECK(cudaDeviceSynchronize());
}

int main(int argc, char **argv) {
  /* Retrieve problem size. */
  int n = N;
  int tsteps = TSTEPS;

  /* Allocate in Unified Virtual Memory (accessible from both CPU and GPU) */
  DATA_TYPE(*X)[N] = NULL;
  DATA_TYPE(*A)[N] = NULL;
  DATA_TYPE(*B)[N] = NULL;
  size_t size = (size_t)n * (size_t)n * sizeof(DATA_TYPE);

  CUDA_CHECK(cudaMallocManaged((void **)&X, size));
  CUDA_CHECK(cudaMallocManaged((void **)&A, size));
  CUDA_CHECK(cudaMallocManaged((void **)&B, size));

  /* Initialize array(s) directly in managed memory. */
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

  /* Be clean. */
  CUDA_CHECK(cudaFree(X));
  CUDA_CHECK(cudaFree(A));
  CUDA_CHECK(cudaFree(B));

  return 0;
}
