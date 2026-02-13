 /**
 * @file LJForce_GPU.cu
 * @brief GPU implementation for Molecular Dynamics force function
 * 
 *  This program simulates the molecular dynamics with Lennard-Jones Potential Interactions.
 *  Adapted code for CUDA GPU usage
 *  It supports configurable parameters and optional temperature scaling
 */

#include "../include/LJForce_GPU.h"
#include "../include/md_functions.h"
#include <math.h>
#include <cuda_runtime.h>

// Device function to get LJ interaction parameters based on particle types
__device__ LJParams getInteractionParametersDevice(int type_i, int type_j) {
    LJParams params;
    if (type_i == 0 && type_j == 0) {
        params.epsilon = 3.0;
        params.sigma = 1.0;
    } else if (type_i == 1 && type_j == 1) {
        params.epsilon = 60.0;
        params.sigma = 3.0;
    } else {
        // This covers both (0,1) and (1,0) cases
        params.epsilon = 15.0;
        params.sigma = 2.0;
    }
    return params;
}

// Kernel to precompute particle types from mass array
__global__ void computeParticleTypes(int N, const double* mass, int* types) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        // Precompute type: 1 if mass equals 10.0, else 0
        types[i] = (mass[i] == 10.0) ? 1 : 0;
    }
}

// Device function to compute force for a given pair (i, j)
__device__ inline void computeForcePair(
    int i, int j, const double* r, const int* types, double* force, double cutoff2) {

    double dx = r[3 * i]     - r[3 * j];
    double dy = r[3 * i + 1] - r[3 * j + 1];
    double dz = r[3 * i + 2] - r[3 * j + 2];
    double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 > cutoff2 || r2 == 0.0) return;
    
    double r_ij = sqrt(r2);
    int type_i = types[i];
    int type_j = types[j];
    
    LJParams params = getInteractionParametersDevice(type_i, type_j);
    double sigma_over_r = params.sigma / r_ij;
    double sigma_over_r6 = sigma_over_r * sigma_over_r * sigma_over_r;
    sigma_over_r6 *= sigma_over_r6;
    double sigma_over_r12 = sigma_over_r6 * sigma_over_r6;
    double force_coeff = -24.0 * params.epsilon * (2.0 * sigma_over_r12 - sigma_over_r6) / r2;
    
    // Update forces for both particles using atomic adds
    atomicAdd(&force[3 * i],     force_coeff * dx);
    atomicAdd(&force[3 * i + 1], force_coeff * dy);
    atomicAdd(&force[3 * i + 2], force_coeff * dz);
    atomicAdd(&force[3 * j],    -force_coeff * dx);
    atomicAdd(&force[3 * j + 1],-force_coeff * dy);
    atomicAdd(&force[3 * j + 2],-force_coeff * dz);
}

// CUDA kernel for LJ force computation; each thread processes one cell in the 3D grid
__global__ void computeLJForceKernel(
    int N, const double* r, const int* types, double* force,
    const int* cellHead, const int* cellList,
    int nCellsX, int nCellsY, int nCellsZ, double cutoff2) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalCells = nCellsX * nCellsY * nCellsZ;
    if (idx >= totalCells) return;
    
    // Convert linear index to 3D cell coordinates
    int iz = idx / (nCellsX * nCellsY);
    int remainder = idx % (nCellsX * nCellsY);
    int iy = remainder / nCellsX;
    int ix = remainder % nCellsX;
    int cellID = ix + iy * nCellsX + iz * nCellsX * nCellsY;
    
    // Loop over neighboring cells in a 3x3x3 neighborhood
    for (int dz = -1; dz <= 1; dz++) {
        int nz = iz + dz;
        if (nz < 0 || nz >= nCellsZ) continue;
        for (int dy = -1; dy <= 1; dy++) {
            int ny = iy + dy;
            if (ny < 0 || ny >= nCellsY) continue;
            for (int dx = -1; dx <= 1; dx++) {
                int nx = ix + dx;
                if (nx < 0 || nx >= nCellsX) continue;
                
                int neighborID = nx + ny * nCellsX + nz * nCellsX * nCellsY;
                // Process each cell pair only once
                if (neighborID < cellID) continue;
                
                if (cellID == neighborID) {
                    // For particles in the same cell, avoid double counting
                    for (int i = cellHead[cellID]; i != -1; i = cellList[i]) {
                        for (int j = cellList[i]; j != -1; j = cellList[j]) {
                            computeForcePair(i, j, r, types, force, cutoff2);
                        }
                    }
                } else {
                    // For particles in different cells, compute all pairs
                    for (int i = cellHead[cellID]; i != -1; i = cellList[i]) {
                        for (int j = cellHead[neighborID]; j != -1; j = cellList[j]) {
                            computeForcePair(i, j, r, types, force, cutoff2);
                        }
                    }
                }
            }
        }
    }
}

// Host function to coordinate GPU computation for the LJ force calculation
extern "C" void computeLJForceGPU(int N, double* r, double* mass, double* force, 
                                  double Lx, double Ly, double Lz) {
    // Handle edge case
    if (N <= 1) {
        for (int i = 0; i < N * 3; i++) {
            force[i] = 0.0;
        }
        return;
    }
    
    // Define cutoff and cell size (cutoff = 2.5 * 3.0)
    double cutoff = 2.5 * 3.0;
    double cutoff2 = cutoff * cutoff;
    double cellSize = cutoff;
    
    // Determine cell dimensions and pad cells for warp alignment
    int nCellsX = (int)ceil(Lx / cellSize);
    int nCellsY = (int)ceil(Ly / cellSize);
    int nCellsZ = (int)ceil(Lz / cellSize);
    int totalCells = nCellsX * nCellsY * nCellsZ;
    int paddedCells = ((totalCells + 31) / 32) * 32;
    
    // Build cell lists on host
    int* h_cellHead = (int*)malloc(paddedCells * sizeof(int));
    int* h_cellList = (int*)malloc(N * sizeof(int));
    for (int i = 0; i < paddedCells; i++) {
        h_cellHead[i] = -1;
    }
    for (int i = 0; i < N; i++) {
        double x = r[3 * i];
        double y = r[3 * i + 1];
        double z = r[3 * i + 2];
        int ix = (int)(x / cellSize);
        int iy = (int)(y / cellSize);
        int iz = (int)(z / cellSize);
        // Bounds checking
        ix = ix < 0 ? 0 : (ix >= nCellsX ? nCellsX - 1 : ix);
        iy = iy < 0 ? 0 : (iy >= nCellsY ? nCellsY - 1 : iy);
        iz = iz < 0 ? 0 : (iz >= nCellsZ ? nCellsZ - 1 : iz);
        int cellID = ix + iy * nCellsX + iz * nCellsX * nCellsY;
        h_cellList[i] = h_cellHead[cellID];
        h_cellHead[cellID] = i;
    }
    
    // Allocate device memory
    double *d_r, *d_mass, *d_force;
    int *d_cellHead, *d_cellList, *d_types;
    cudaMalloc((void**)&d_r, 3 * N * sizeof(double));
    cudaMalloc((void**)&d_mass, N * sizeof(double));
    cudaMalloc((void**)&d_force, 3 * N * sizeof(double));
    cudaMalloc((void**)&d_cellHead, paddedCells * sizeof(int));
    cudaMalloc((void**)&d_cellList, N * sizeof(int));
    cudaMalloc((void**)&d_types, N * sizeof(int));
    
    // Copy data from host to device
    cudaMemcpy(d_r, r, 3 * N * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_mass, mass, N * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cellHead, h_cellHead, paddedCells * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cellList, h_cellList, N * sizeof(int), cudaMemcpyHostToDevice);
    
    // Initialize the force array on device to zero
    cudaMemset(d_force, 0, 3 * N * sizeof(double));
    
    // Launch kernel to precompute particle types
    int typeBlockSize = 256;
    int typeNumBlocks = (N + typeBlockSize - 1) / typeBlockSize;
    computeParticleTypes<<<typeNumBlocks, typeBlockSize>>>(N, d_mass, d_types);
    
    // Set optimal launch parameters for the force kernel:
    // 512 threads per block; padded cell count ensures full occupancy on the A40.
    int blockSize = 512;
    int numBlocks = (paddedCells + blockSize - 1) / blockSize;
    computeLJForceKernel<<<numBlocks, blockSize>>>(
        N, d_r, d_types, d_force,
        d_cellHead, d_cellList,
        nCellsX, nCellsY, nCellsZ, cutoff2);
    
    // Synchronize to ensure kernel completion
    cudaDeviceSynchronize();
    
    // Copy computed forces back to host
    cudaMemcpy(force, d_force, 3 * N * sizeof(double), cudaMemcpyDeviceToHost);
    
    // Free device memory
    cudaFree(d_r);
    cudaFree(d_mass);
    cudaFree(d_force);
    cudaFree(d_cellHead);
    cudaFree(d_cellList);
    cudaFree(d_types);
    
    // Free host memory
    free(h_cellHead);
    free(h_cellList);
}
