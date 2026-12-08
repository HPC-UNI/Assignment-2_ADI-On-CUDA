/* POLYBENCH/GPU-OPENMP
 *
 * This file is a part of the Polybench/GPU-OpenMP suite
 *
 * Contact:
 * William Killian <killian@udel.edu>
 *
 * Copyright 2013, The University of Delaware
 */

/* =========================================================================
 * HPC Assignment #2 - ADI on CUDA
 * Author: Sorelle Sandra Simo Defo
 *
 * Method 1 - m1_registers (Explicit Device Memory + Kernel Fusion + Register Caching):
 * - Memoria device esplicita (cudaMalloc) con trasferimenti H2D/D2H fuori dal ciclo temporale.
 * - Fusione dei 6 cicli ADI in soli 2 kernel per timestep:
 *     1) adi_row_sweep (Cicli 1 + 2 + 3 della Sweep 1)
 *     2) adi_col_sweep (Cicli 4 + 5 + 6 della Sweep 2)
 *   -> Solo 2 lanci di kernel per timestep (100 lanci su TSTEPS = 50) con BLOCK_SIZE = 64.
 * - Register Caching: mantiene prev_x, prev_b, cur_x e a_val nei registri
 *   del thread, riducendo drasticamente le letture ridondanti in Global Memory.
 * ========================================================================= */

#include <stdio.h>
#include <unistd.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <cuda_runtime.h>


#include "polybench.h"


#include "adi.h"

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 64
#endif

#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
static inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort = true)
{
    if (code != cudaSuccess)
    {
        fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
        if (abort)
            exit(code);
    }
}

static void init_array(int n,
                       DATA_TYPE POLYBENCH_2D(X, N, N, n, n),
                       DATA_TYPE POLYBENCH_2D(A, N, N, n, n),
                       DATA_TYPE POLYBENCH_2D(B, N, N, n, n))
{
    int i, j;
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
        {
            X[i][j] = ((DATA_TYPE)i * (j + 1) + 1) / n;
            A[i][j] = ((DATA_TYPE)i * (j + 2) + 2) / n;
            B[i][j] = ((DATA_TYPE)i * (j + 3) + 3) / n;
        }
}

static void print_array(int n,
                        DATA_TYPE POLYBENCH_2D(X, N, N, n, n))
{
    int i, j;
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
        {
            fprintf(stderr, DATA_PRINTF_MODIFIER, X[i][j]);
            if ((i * N + j) % 20 == 0)
                fprintf(stderr, "\n");
        }
    fprintf(stderr, "\n");
}

/* =========================================================================
 * KERNEL 1 (FUSO): SWEEP 1 — PER RIGHE (Cicli 1 + 2 + 3 + Registri)
 * ========================================================================= */
__global__ void adi_row_sweep(int n,
                              DATA_TYPE *__restrict__ X,
                              const DATA_TYPE *__restrict__ A,
                              DATA_TYPE *__restrict__ B)
{
    int i1 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i1 < n)
    {
        int base = i1 * n;

        /* Ciclo 1 (avanti) con Register Caching */
        DATA_TYPE prev_x = X[base];
        DATA_TYPE prev_b = B[base];
        for (int i2 = 1; i2 < n; i2++)
        {
            int idx = base + i2;
            DATA_TYPE a_val = A[idx];
            DATA_TYPE x_val = X[idx] - prev_x * a_val / prev_b;
            DATA_TYPE b_val = B[idx] - a_val * a_val / prev_b;
            X[idx] = x_val;
            B[idx] = b_val;
            prev_x = x_val;
            prev_b = b_val;
        }

        /* Ciclo 2 (bordo): prev_x e prev_b sono già nei registri! */
        X[base + (n - 1)] = prev_x / prev_b;

        /* Ciclo 3 (indietro) con Register Caching */
        DATA_TYPE cur_x = X[base + (n - 2)];
        for (int i2 = 0; i2 < n - 2; i2++)
        {
            int col = n - 2 - i2;
            DATA_TYPE next_x = X[base + (col - 1)];
            X[base + col] = (cur_x - next_x * A[base + (col - 1)]) / B[base + (col - 1)];
            cur_x = next_x;
        }
    }
}

/* =========================================================================
 * KERNEL 2 (FUSO): SWEEP 2 — PER COLONNE (Cicli 4 + 5 + 6 + Registri)
 * ========================================================================= */
__global__ void adi_col_sweep(int n,
                              DATA_TYPE *__restrict__ X,
                              const DATA_TYPE *__restrict__ A,
                              DATA_TYPE *__restrict__ B)
{
    int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i2 < n)
    {
        /* Ciclo 4 (avanti) con Register Caching */
        DATA_TYPE prev_x = X[i2];
        DATA_TYPE prev_b = B[i2];
        for (int i1 = 1; i1 < n; i1++)
        {
            int idx = i1 * n + i2;
            DATA_TYPE a_val = A[idx];
            DATA_TYPE x_val = X[idx] - prev_x * a_val / prev_b;
            DATA_TYPE b_val = B[idx] - a_val * a_val / prev_b;
            X[idx] = x_val;
            B[idx] = b_val;
            prev_x = x_val;
            prev_b = b_val;
        }

        /* Ciclo 5 (bordo): prev_x e prev_b sono già nei registri! */
        X[(n - 1) * n + i2] = prev_x / prev_b;

        /* Ciclo 6 (indietro) con Register Caching */
        DATA_TYPE cur_x = X[(n - 2) * n + i2];
        for (int i1 = 0; i1 < n - 2; i1++)
        {
            int row = n - 2 - i1;
            int prev_idx = (row - 1) * n + i2;
            int cur_idx = row * n + i2;
            DATA_TYPE next_x = X[prev_idx];
            X[cur_idx] = (cur_x - next_x * A[prev_idx]) / B[cur_idx];
            cur_x = next_x;
        }
    }
}

/* Driver Host */
static void kernel_adi_cuda(int tsteps, int n,
                            DATA_TYPE *h_X, DATA_TYPE *h_A, DATA_TYPE *h_B,
                            DATA_TYPE *d_X, DATA_TYPE *d_A, DATA_TYPE *d_B)
{
    size_t bytes = (size_t)n * (size_t)n * sizeof(DATA_TYPE);
    int numBlocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    /* 1. Copia CPU -> GPU una sola volta */
    gpuErrchk(cudaMemcpy(d_X, h_X, bytes, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    /* 2. Solo 2 lanci di kernel fusi per ogni passo t */
    for (int t = 0; t < tsteps; t++)
    {
        adi_row_sweep<<<numBlocks, BLOCK_SIZE>>>(n, d_X, d_A, d_B);
        adi_col_sweep<<<numBlocks, BLOCK_SIZE>>>(n, d_X, d_A, d_B);
    }

    gpuErrchk(cudaPeekAtLastError());

    /* 3. Copia risultato X da GPU -> CPU una sola volta */
    gpuErrchk(cudaMemcpy(h_X, d_X, bytes, cudaMemcpyDeviceToHost));
}

int main(int argc, char **argv)
{
    int n = N;
    int tsteps = TSTEPS;

    POLYBENCH_2D_ARRAY_DECL(X, DATA_TYPE, N, N, n, n);
    POLYBENCH_2D_ARRAY_DECL(A, DATA_TYPE, N, N, n, n);
    POLYBENCH_2D_ARRAY_DECL(B, DATA_TYPE, N, N, n, n);

    init_array(n, POLYBENCH_ARRAY(X), POLYBENCH_ARRAY(A), POLYBENCH_ARRAY(B));

    size_t bytes = (size_t)n * (size_t)n * sizeof(DATA_TYPE);
    DATA_TYPE *d_X, *d_A, *d_B;
    gpuErrchk(cudaMalloc((void **)&d_X, bytes));
    gpuErrchk(cudaMalloc((void **)&d_A, bytes));
    gpuErrchk(cudaMalloc((void **)&d_B, bytes));

    polybench_start_instruments;

    kernel_adi_cuda(tsteps, n,
                    &((*X)[0][0]), &((*A)[0][0]), &((*B)[0][0]),
                    d_X, d_A, d_B);

    polybench_stop_instruments;
    polybench_print_instruments;

    polybench_prevent_dce(print_array(n, POLYBENCH_ARRAY(X)));

    gpuErrchk(cudaFree(d_X));
    gpuErrchk(cudaFree(d_A));
    gpuErrchk(cudaFree(d_B));

    POLYBENCH_FREE_ARRAY(X);
    POLYBENCH_FREE_ARRAY(A);
    POLYBENCH_FREE_ARRAY(B);

    return 0;
}
