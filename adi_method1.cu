/* =========================================================================
 * HPC Assignment #2 - ADI on CUDA
 * Author: Sorelle Sandra Simo Defo
 *
 * Method 1 (Baseline CUDA):
 * - Traduzione diretta 1-a-1 dei 6 cicli di adi_ref.c in 6 kernel CUDA:
 *   3 kernel per la Sweep 1 (righe) + 3 kernel per la Sweep 2 (colonne).
 * - Trasferimento CPU -> GPU una sola volta prima del ciclo for(t)
 *   e GPU -> CPU una sola volta alla fine (zero copie dentro il ciclo!).
 * ========================================================================= */

/* =========================================================================
 * BLOCCO A: SETUP E FUNZIONI DI SUPPORTO
 * ========================================================================= */
#include <stdio.h>
#include <unistd.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <cuda_runtime.h>

/* Serve perché nvcc compila .cu come C++, mentre common/polybench.c è C puro */
extern "C" {
#include <polybench.h>
}

#include "adi.h"

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 64
#endif

/* Controllo errori automatico su ogni chiamata CUDA */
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

/* Inizializzazione array (identica a adi_ref.c) */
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

/* Stampa output per verifica con test.sh (identica a adi_ref.c) */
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
 * BLOCCO B: SWEEP 1 — PER RIGHE (1 thread per ogni riga i1 = 0 .. n-1)
 * ========================================================================= */

/* Ciclo 1 di adi_ref.c: avanti sulle colonne (i2 = 1 .. n-1) */
__global__ void adi_row_fwd(int n,
                            DATA_TYPE *__restrict__ X,
                            const DATA_TYPE *__restrict__ A,
                            DATA_TYPE *__restrict__ B)
{
    int i1 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i1 < n)
    {
        for (int i2 = 1; i2 < n; i2++)
        {
            X[i1 * n + i2] = X[i1 * n + i2] - X[i1 * n + (i2 - 1)] * A[i1 * n + i2] / B[i1 * n + (i2 - 1)];
            B[i1 * n + i2] = B[i1 * n + i2] - A[i1 * n + i2] * A[i1 * n + i2] / B[i1 * n + (i2 - 1)];
        }
    }
}

/* Ciclo 2 di adi_ref.c: ultima colonna (n - 1) */
__global__ void adi_row_bnd(int n,
                            DATA_TYPE *__restrict__ X,
                            const DATA_TYPE *__restrict__ B)
{
    int i1 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i1 < n)
    {
        X[i1 * n + (n - 1)] = X[i1 * n + (n - 1)] / B[i1 * n + (n - 1)];
    }
}

/* Ciclo 3 di adi_ref.c: indietro sulle colonne (i2 = 0 .. n-3) */
__global__ void adi_row_bwd(int n,
                            DATA_TYPE *__restrict__ X,
                            const DATA_TYPE *__restrict__ A,
                            const DATA_TYPE *__restrict__ B)
{
    int i1 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i1 < n)
    {
        for (int i2 = 0; i2 < n - 2; i2++)
        {
            X[i1 * n + (n - i2 - 2)] =
                (X[i1 * n + (n - 2 - i2)] - X[i1 * n + (n - 2 - i2 - 1)] * A[i1 * n + (n - i2 - 3)]) /
                B[i1 * n + (n - 3 - i2)];
        }
    }
}

/* =========================================================================
 * BLOCCO C: SWEEP 2 — PER COLONNE (1 thread per ogni colonna i2 = 0 .. n-1)
 * ========================================================================= */

/* Ciclo 4 di adi_ref.c: avanti sulle righe (i1 = 1 .. n-1) */
__global__ void adi_col_fwd(int n,
                            DATA_TYPE *__restrict__ X,
                            const DATA_TYPE *__restrict__ A,
                            DATA_TYPE *__restrict__ B)
{
    int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i2 < n)
    {
        for (int i1 = 1; i1 < n; i1++)
        {
            X[i1 * n + i2] = X[i1 * n + i2] - X[(i1 - 1) * n + i2] * A[i1 * n + i2] / B[(i1 - 1) * n + i2];
            B[i1 * n + i2] = B[i1 * n + i2] - A[i1 * n + i2] * A[i1 * n + i2] / B[(i1 - 1) * n + i2];
        }
    }
}

/* Ciclo 5 di adi_ref.c: ultima riga (n - 1) */
__global__ void adi_col_bnd(int n,
                            DATA_TYPE *__restrict__ X,
                            const DATA_TYPE *__restrict__ B)
{
    int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i2 < n)
    {
        X[(n - 1) * n + i2] = X[(n - 1) * n + i2] / B[(n - 1) * n + i2];
    }
}

/* Ciclo 6 di adi_ref.c: indietro sulle righe (i1 = 0 .. n-3) */
__global__ void adi_col_bwd(int n,
                            DATA_TYPE *__restrict__ X,
                            const DATA_TYPE *__restrict__ A,
                            const DATA_TYPE *__restrict__ B)
{
    int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i2 < n)
    {
        for (int i1 = 0; i1 < n - 2; i1++)
        {
            X[(n - 2 - i1) * n + i2] =
                (X[(n - 2 - i1) * n + i2] - X[(n - i1 - 3) * n + i2] * A[(n - 3 - i1) * n + i2]) /
                B[(n - 2 - i1) * n + i2];
        }
    }
}

/* =========================================================================
 * BLOCCO D: CODICE HOST (CPU) — TRASFERIMENTI, CICLO t E MAIN
 * ========================================================================= */

static void kernel_adi_cuda(int tsteps, int n,
                            DATA_TYPE *h_X, DATA_TYPE *h_A, DATA_TYPE *h_B,
                            DATA_TYPE *d_X, DATA_TYPE *d_A, DATA_TYPE *d_B)
{
    size_t bytes = (size_t)n * (size_t)n * sizeof(DATA_TYPE);
    int numBlocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    /* 1. Copia CPU -> GPU una sola volta prima del ciclo t */
    gpuErrchk(cudaMemcpy(d_X, h_X, bytes, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    /* 2. Tutti i TSTEPS girano sulla GPU senza nessuna copia! */
    for (int t = 0; t < tsteps; t++)
    {
        adi_row_fwd<<<numBlocks, BLOCK_SIZE>>>(n, d_X, d_A, d_B);
        adi_row_bnd<<<numBlocks, BLOCK_SIZE>>>(n, d_X, d_B);
        adi_row_bwd<<<numBlocks, BLOCK_SIZE>>>(n, d_X, d_A, d_B);

        adi_col_fwd<<<numBlocks, BLOCK_SIZE>>>(n, d_X, d_A, d_B);
        adi_col_bnd<<<numBlocks, BLOCK_SIZE>>>(n, d_X, d_B);
        adi_col_bwd<<<numBlocks, BLOCK_SIZE>>>(n, d_X, d_A, d_B);
    }

    gpuErrchk(cudaPeekAtLastError());

    /* 3. Copia risultato X da GPU -> CPU una sola volta alla fine (sincronizza) */
    gpuErrchk(cudaMemcpy(h_X, d_X, bytes, cudaMemcpyDeviceToHost));
}

int main(int argc, char **argv)
{
    int n = N;
    int tsteps = TSTEPS;

    /* Array Host (CPU) */
    POLYBENCH_2D_ARRAY_DECL(X, DATA_TYPE, N, N, n, n);
    POLYBENCH_2D_ARRAY_DECL(A, DATA_TYPE, N, N, n, n);
    POLYBENCH_2D_ARRAY_DECL(B, DATA_TYPE, N, N, n, n);

    init_array(n, POLYBENCH_ARRAY(X), POLYBENCH_ARRAY(A), POLYBENCH_ARRAY(B));

    /* Allocazione memoria GPU (fuori dal timer, come nei laboratori) */
    size_t bytes = (size_t)n * (size_t)n * sizeof(DATA_TYPE);
    DATA_TYPE *d_X, *d_A, *d_B;
    gpuErrchk(cudaMalloc((void **)&d_X, bytes));
    gpuErrchk(cudaMalloc((void **)&d_A, bytes));
    gpuErrchk(cudaMalloc((void **)&d_B, bytes));

    /* Misurazione tempo PolyBench */
    polybench_start_instruments;

    kernel_adi_cuda(tsteps, n,
                    &((*X)[0][0]), &((*A)[0][0]), &((*B)[0][0]),
                    d_X, d_A, d_B);

    polybench_stop_instruments;
    polybench_print_instruments;

    /* Stampa array solo se compilato con DUMP_ARRAYS=1 (per test.sh) */
    polybench_prevent_dce(print_array(n, POLYBENCH_ARRAY(X)));

    /* Pulizia memoria */
    gpuErrchk(cudaFree(d_X));
    gpuErrchk(cudaFree(d_A));
    gpuErrchk(cudaFree(d_B));

    POLYBENCH_FREE_ARRAY(X);
    POLYBENCH_FREE_ARRAY(A);
    POLYBENCH_FREE_ARRAY(B);

    return 0;
}
