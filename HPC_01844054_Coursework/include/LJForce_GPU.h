/**
 * @file LJForce_GPU.h
 * @brief GPU Accelerated Lennard-Jones force calculation
 *
 * This header defines the interface for GPU-accelerated Lennard-Jones force
 * computation using CUDA. The implementation uses cell lists to reduce
 * computational complexity from O(N²) to O(N) and leverages GPU parallelism
 * for significant performance improvement over CPU implementations.
 *
 */
#ifndef LJFORCE_GPU_H
#define LJFORCE_GPU_H

#ifdef __cplusplus
extern "C" {
#endif

void computeLJForceGPU(int N, double* r, double* mass, double* force, 
                      double Lx, double Ly, double Lz);

#ifdef __cplusplus
}
#endif

#endif // LJFORCE_GPU_H