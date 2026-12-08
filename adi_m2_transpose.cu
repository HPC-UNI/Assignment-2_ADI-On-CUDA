/* =========================================================================
 * HPC Assignment #2 - ADI on CUDA
 * Author: Sorelle Sandra Simo Defo
 *
 * Method 2 - m2_transpose (16x17 SMEM Transpose + 100% Coalesced Sweeps + L2-Cached Device):
 * - Risolve il collo di bottiglia principale emerso da nvprof in m1_registers
 *   (Sweep 1 non-coalesced con stride = N, pari all'89.5% del tempo!).
 * - Usa un kernel 2D di trasposizione in Shared Memory (TILE_DIM = 16,
 *   con padding +1 [16][17] per eliminare i Bank Conflicts) così che:
 *     * A viene trasposta UNA SOLA VOLTA prima del ciclo t (sola lettura);
 *     * X e B vengono trasposte prima della Sweep 1 e ri-trasposte prima
 *       della Sweep 2 con letture e scritture 100% coalesced;
 *     * ENTRAMBE Sweep 1 e Sweep 2 eseguono con stride = 1 (Coalescing 100%)
 *       + Kernel Fusion + Register Caching in memoria device L2-cached!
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

#ifndef TILE_DIM
#define TILE_DIM 16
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
 * KERNEL 0: TRASPOSIZIONE 2D IN SHARED MEMORY (CON PADDING ANTI BANK CONFLICTS)
 * Calcola out[c][r] = in[r][c] con accessi 100% coalesced sia in lettura
 * sia in scrittura!
 * ========================================================================= */
__global__ void transpose_smem(int n,
                               const DATA_TYPE *__restrict__ in,
                               DATA_TYPE *__restrict__ out)
{
    /* +1 padding sulla seconda dimensione elimina i Bank Conflicts */
    __shared__ DATA_TYPE tile[TILE_DIM][TILE_DIM + 1];

    /* 1. Lettura COALESCED da Global Memory -> Shared Memory */
    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    if (x < n && y < n)
    {
        tile[threadIdx.y][threadIdx.x] = in[y * n + x];
    }

    /* Barriera: aspetta che tutto il quadratino 16x16 sia caricato */
    __syncthreads();

    /* 2. Scrittura COALESCED da Shared Memory -> Global Memory (trasposta!) */
    int out_x = blockIdx.y * TILE_DIM + threadIdx.x;
    int out_y = blockIdx.x * TILE_DIM + threadIdx.y;

    if (out_x < n && out_y < n)
    {
        out[out_y * n + out_x] = tile[threadIdx.x][threadIdx.y];
    }
}

/* =========================================================================
 * KERNEL 1: SWEEP 1 SU MATRICI TRASPOSTE (100% COALESCED, stride = 1!)
 * Su M_T[c][r] = M[r][c], il thread i1 accede a M_T[col * n + i1]:
 * thread consecutivi (i1 = 0, 1, 2...) leggono celle ADIACENTI!
 * ========================================================================= */
__global__ void adi_row_sweep_transposed(int n,
                                         DATA_TYPE *__restrict__ X_T,
                                         const DATA_TYPE *__restrict__ A_T,
                                         DATA_TYPE *__restrict__ B_T)
{
    int i1 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i1 < n)
    {
        /* Ciclo 1 (avanti) con Coalescing + Register Caching */
        DATA_TYPE prev_x = X_T[i1];
        DATA_TYPE prev_b = B_T[i1];
        for (int i2 = 1; i2 < n; i2++)
        {
            int idx = i2 * n + i1;
            DATA_TYPE a_val = A_T[idx];
            DATA_TYPE x_val = X_T[idx] - prev_x * a_val / prev_b;
            DATA_TYPE b_val = B_T[idx] - a_val * a_val / prev_b;
            X_T[idx] = x_val;
            B_T[idx] = b_val;
            prev_x = x_val;
            prev_b = b_val;
        }

        /* Ciclo 2 (bordo): usa direttamente prev_x e prev_b nei registri */
        X_T[(n - 1) * n + i1] = prev_x / prev_b;

        /* Ciclo 3 (indietro) con Coalescing + Register Caching */
        DATA_TYPE cur_x = X_T[(n - 2) * n + i1];
        for (int i2 = 0; i2 < n - 2; i2++)
        {
            int col = n - 2 - i2;
            int prev_idx = (col - 1) * n + i1;
            int cur_idx = col * n + i1;
            DATA_TYPE next_x = X_T[prev_idx];
            X_T[cur_idx] = (cur_x - next_x * A_T[prev_idx]) / B_T[prev_idx];
            cur_x = next_x;
        }
    }
}

/* =========================================================================
 * KERNEL 2: SWEEP 2 SU MATRICI NORMALI (100% COALESCED, stride = 1!)
 * ========================================================================= */
__global__ void adi_col_sweep(int n,
                              DATA_TYPE *__restrict__ X,
                              const DATA_TYPE *__restrict__ A,
                              DATA_TYPE *__restrict__ B)
{
    int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i2 < n)
    {
        /* Ciclo 4 (avanti) con Coalescing + Register Caching */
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

        /* Ciclo 5 (bordo): usa direttamente prev_x e prev_b nei registri */
        X[(n - 1) * n + i2] = prev_x / prev_b;

        /* Ciclo 6 (indietro) con Coalescing + Register Caching */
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
                            DATA_TYPE *d_X, DATA_TYPE *d_A, DATA_TYPE *d_B,
                            DATA_TYPE *d_X_T, DATA_TYPE *d_A_T, DATA_TYPE *d_B_T)
{
    size_t bytes = (size_t)n * (size_t)n * sizeof(DATA_TYPE);
    int numBlocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    dim3 dimBlockT(TILE_DIM, TILE_DIM);
    dim3 dimGridT((n + TILE_DIM - 1) / TILE_DIM, (n + TILE_DIM - 1) / TILE_DIM);

    /* 1. Copia CPU -> GPU una sola volta */
    gpuErrchk(cudaMemcpy(d_X, h_X, bytes, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    /* 2. A non cambia mai: la trasponiamo UNA SOLA VOLTA fuori dal ciclo t! */
    transpose_smem<<<dimGridT, dimBlockT>>>(n, d_A, d_A_T);

    /* 3. Ciclo temporale: ogni sweep gira con Coalescing al 100% */
    for (int t = 0; t < tsteps; t++)
    {
        /* Trasponi X e B -> Sweep 1 coalesced */
        transpose_smem<<<dimGridT, dimBlockT>>>(n, d_X, d_X_T);
        transpose_smem<<<dimGridT, dimBlockT>>>(n, d_B, d_B_T);
        adi_row_sweep_transposed<<<numBlocks, BLOCK_SIZE>>>(n, d_X_T, d_A_T, d_B_T);

        /* Ri-trasponi X_T e B_T -> Sweep 2 coalesced */
        transpose_smem<<<dimGridT, dimBlockT>>>(n, d_X_T, d_X);
        transpose_smem<<<dimGridT, dimBlockT>>>(n, d_B_T, d_B);
        adi_col_sweep<<<numBlocks, BLOCK_SIZE>>>(n, d_X, d_A, d_B);
    }

    gpuErrchk(cudaPeekAtLastError());

    /* 4. Copia risultato X da GPU -> CPU una sola volta */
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
    DATA_TYPE *d_X_T, *d_A_T, *d_B_T;
    gpuErrchk(cudaMalloc((void **)&d_X, bytes));
    gpuErrchk(cudaMalloc((void **)&d_A, bytes));
    gpuErrchk(cudaMalloc((void **)&d_B, bytes));
    gpuErrchk(cudaMalloc((void **)&d_X_T, bytes));
    gpuErrchk(cudaMalloc((void **)&d_A_T, bytes));
    gpuErrchk(cudaMalloc((void **)&d_B_T, bytes));

    polybench_start_instruments;

    kernel_adi_cuda(tsteps, n,
                    &((*X)[0][0]), &((*A)[0][0]), &((*B)[0][0]),
                    d_X, d_A, d_B, d_X_T, d_A_T, d_B_T);

    polybench_stop_instruments;
    polybench_print_instruments;

    polybench_prevent_dce(print_array(n, POLYBENCH_ARRAY(X)));

    gpuErrchk(cudaFree(d_X));
    gpuErrchk(cudaFree(d_A));
    gpuErrchk(cudaFree(d_B));
    gpuErrchk(cudaFree(d_X_T));
    gpuErrchk(cudaFree(d_A_T));
    gpuErrchk(cudaFree(d_B_T));

    POLYBENCH_FREE_ARRAY(X);
    POLYBENCH_FREE_ARRAY(A);
    POLYBENCH_FREE_ARRAY(B);

    return 0;
}
