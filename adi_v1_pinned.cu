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
 * KERNEL: ADI - Version 1 Pinned (v1_pinned - Pinned Host Memory)
 * Author: Raffaele Cimino
 *
 * Optimization Strategy (over v1_paged):
 *   1. Pinned (Page-Locked) Host Memory (`cudaMallocHost`):
 *      - Host arrays `X`, `A`, and `B` are allocated as page-locked memory
 *        instead of standard pageable memory.
 *      - Eliminates the intermediate staging copy in the CUDA driver during
 *        H2D and D2H transfers, enabling higher PCIe DMA bandwidth.
 *
 *   2. 1D Thread-per-Row / Thread-per-Column Mapping:
 *      - Same kernel structure as `v1_paged`: 1D grid of 256-thread blocks.
 *      - `adi_col_kernel` has coalesced global memory accesses; `adi_row_kernel`
 *        has strided (non-coalesced) accesses.
 * ============================================================================ */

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
  DATA_TYPE *d_X = NULL;
  DATA_TYPE *d_A = NULL;
  DATA_TYPE *d_B = NULL;
  size_t size = (size_t)n * (size_t)n * sizeof(DATA_TYPE);

  /* Allocate device memory */
  CUDA_CHECK(cudaMalloc((void **)&d_X, size));
  CUDA_CHECK(cudaMalloc((void **)&d_A, size));
  CUDA_CHECK(cudaMalloc((void **)&d_B, size));

  /* Transfer Host (pinned) -> Device via DMA */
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

  /* Transfer Device -> Host (pinned) via DMA */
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

  /* Allocate pinned (page-locked) host memory with cudaMallocHost */
  DATA_TYPE(*X)[N] = NULL;
  DATA_TYPE(*A)[N] = NULL;
  DATA_TYPE(*B)[N] = NULL;
  size_t size = (size_t)n * (size_t)n * sizeof(DATA_TYPE);

  CUDA_CHECK(cudaMallocHost((void **)&X, size));
  CUDA_CHECK(cudaMallocHost((void **)&A, size));
  CUDA_CHECK(cudaMallocHost((void **)&B, size));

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

  /* Be clean. */
  CUDA_CHECK(cudaFreeHost(X));
  CUDA_CHECK(cudaFreeHost(A));
  CUDA_CHECK(cudaFreeHost(B));

  return 0;
}
