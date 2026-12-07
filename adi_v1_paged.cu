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
static void print_array(int n, DATA_TYPE POLYBENCH_2D(X, N, N, n, n))

{
  int i, j;

  for (i = 0; i < n; i++)
    for (j = 0; j < n; j++) {
      fprintf(stderr, DATA_PRINTF_MODIFIER, X[i][j]);
      if ((i * N + j) % 20 == 0)
        fprintf(stderr, "\n");
    }
  fprintf(stderr, "\n");
}

/* Macro for checking CUDA runtime API return codes */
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
 * KERNEL: ADI - Version 1 (v1_paged - Pageable Host Memory)
 * Author: Raffaele Cimino
 *
 * Parallelization Strategy:
 *   1. 1D Thread-per-Row / Thread-per-Column Mapping:
 *      - `adi_row_kernel`: Each CUDA thread processes one independent row `i1`
 *        sequentially across its `n` columns.
 *      - `adi_col_kernel`: Each CUDA thread processes one independent column `i2`
 *        sequentially across its `n` rows.
 *      - Grid configuration: 1D grid of 256-thread blocks covering `n` elements.
 *
 *   2. Explicit Device Memory Management:
 *      - Allocates `d_X`, `d_A`, and `d_B` on the device once before the
 *        timestep loop, transfers `X`, `A`, `B` Host-to-Device (H2D) once,
 *        and copies `d_X` Device-to-Host (D2H) after all timesteps complete.
 *
 *   3. Synchronization:
 *      - Kernel launches on the default stream are implicitly serialized,
 *        enforcing a global barrier between row and column sweeps at each
 *        timestep.
 *
 *   4. Memory Access Characteristics:
 *      - `adi_col_kernel` achieves coalesced global memory accesses (adjacent
 *        threads access adjacent columns `i2` in the same row).
 *      - `adi_row_kernel` suffers from strided (non-coalesced) global memory
 *        accesses (adjacent threads access different rows `i1 * n + i2`,
 *        stride `n`).
 * ============================================================================ */

/* Row-wise sweep (forward elimination, boundary normalization, backward
 * substitution). Each thread handles one row `i1`. */
__global__ static void adi_row_kernel(int n, DATA_TYPE *X, const DATA_TYPE *A,
                                      DATA_TYPE *B) {

  int i1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (i1 >= n)
    return;

  /* Forward elimination along row i1 */

  for (int i2 = 1; i2 < n; i2++) {
    X[i1 * n + i2] = X[i1 * n + i2] - X[i1 * n + (i2 - 1)] * A[i1 * n + i2] /
                                          B[i1 * n + (i2 - 1)];
    B[i1 * n + i2] =
        B[i1 * n + i2] - A[i1 * n + i2] * A[i1 * n + i2] / B[i1 * n + (i2 - 1)];
  }

  /* Boundary normalization at the last column */
  X[i1 * n + (n - 1)] = X[i1 * n + (n - 1)] / B[i1 * n + (n - 1)];

  /* Backward substitution along row i1 */
  for (int i2 = 0; i2 < n - 2; i2++) {
    X[i1 * n + (n - i2 - 2)] =
        (X[i1 * n + (n - 2 - i2)] -
         X[i1 * n + (n - 2 - i2 - 1)] * A[i1 * n + (n - i2 - 3)]) /
        B[i1 * n + (n - 3 - i2)];
  }
}

/* Column-wise sweep (forward elimination, boundary normalization, backward
 * substitution). Each thread handles one column `i2` (coalesced access). */
__global__ static void adi_col_kernel(int n, DATA_TYPE *X, const DATA_TYPE *A,
                                      DATA_TYPE *B) {
  int i2 = blockIdx.x * blockDim.x + threadIdx.x;
  if (i2 >= n)
    return;

  /* Forward elimination along column i2 */

  for (int i1 = 1; i1 < n; i1++) {
    X[i1 * n + i2] = X[i1 * n + i2] - X[(i1 - 1) * n + i2] * A[i1 * n + i2] /
                                          B[(i1 - 1) * n + i2];
    B[i1 * n + i2] =
        B[i1 * n + i2] - A[i1 * n + i2] * A[i1 * n + i2] / B[(i1 - 1) * n + i2];
  }

  /* Boundary normalization at the last row */
  X[(n - 1) * n + i2] = X[(n - 1) * n + i2] / B[(n - 1) * n + i2];

  /* Backward substitution along column i2 */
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
  DATA_TYPE *d_X = NULL;
  DATA_TYPE *d_A = NULL;
  DATA_TYPE *d_B = NULL;
  size_t size = (size_t)n * (size_t)n * sizeof(DATA_TYPE);

  /* Allocate device memory once for all timesteps */
  CUDA_CHECK(cudaMalloc((void **)&d_X, size));
  CUDA_CHECK(cudaMalloc((void **)&d_A, size));
  CUDA_CHECK(cudaMalloc((void **)&d_B, size));

  /* Transfer initial matrices Host -> Device */
  CUDA_CHECK(cudaMemcpy(d_X, &X[0][0], size, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_A, &A[0][0], size, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, &B[0][0], size, cudaMemcpyHostToDevice));

  const int blockSize = 256;
  /* Compute 1D grid size to cover all n rows/columns */
  const int gridSize = (n + blockSize - 1) / blockSize;

  /* Timestep loop: row sweep followed by column sweep on default stream */
  for (int t = 0; t < _PB_TSTEPS; t++) {
    /* Launch row-wise sweep (1 thread per row) */
    adi_row_kernel<<<gridSize, blockSize>>>(n, d_X, d_A, d_B);
    CUDA_CHECK(cudaGetLastError());

    /* Launch column-wise sweep (1 thread per column); serialized on default stream */
    adi_col_kernel<<<gridSize, blockSize>>>(n, d_X, d_A, d_B);
    CUDA_CHECK(cudaGetLastError());
  }

  /* Wait for all GPU kernels to finish before copying results back */
  CUDA_CHECK(cudaDeviceSynchronize());
  /* Transfer final result X Device -> Host */
  CUDA_CHECK(cudaMemcpy(&X[0][0], d_X, size, cudaMemcpyDeviceToHost));

  /* Free device memory */
  CUDA_CHECK(cudaFree(d_X));
  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
}

int main(int argc, char **argv) {
  /* Retrieve problem size. */
  int n = N;
  int tsteps = TSTEPS;

  /* Variable declaration/allocation. */
  POLYBENCH_2D_ARRAY_DECL(X, DATA_TYPE, N, N, n, n);
  POLYBENCH_2D_ARRAY_DECL(A, DATA_TYPE, N, N, n, n);
  POLYBENCH_2D_ARRAY_DECL(B, DATA_TYPE, N, N, n, n);

  /* Initialize array(s). */
  init_array(n, POLYBENCH_ARRAY(X), POLYBENCH_ARRAY(A), POLYBENCH_ARRAY(B));

  /* Start timer. */
  polybench_start_instruments;

  /* Run kernel. */
  kernel_adi(tsteps, n, POLYBENCH_ARRAY(X), POLYBENCH_ARRAY(A),
             POLYBENCH_ARRAY(B));

  /* Stop and print timer. */
  polybench_stop_instruments;
  polybench_print_instruments;

  /* Prevent dead-code elimination. All live-out data must be printed
     by the function call in argument. */
  polybench_prevent_dce(print_array(n, POLYBENCH_ARRAY(X)));

  /* Be clean. */
  POLYBENCH_FREE_ARRAY(X);
  POLYBENCH_FREE_ARRAY(A);
  POLYBENCH_FREE_ARRAY(B);

  return 0;
}
