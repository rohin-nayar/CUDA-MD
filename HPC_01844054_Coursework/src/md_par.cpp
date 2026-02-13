/**
 * @file md_par.cpp
 * @brief Shared Memory Parallelism using OpenMP for implementation of force function serial code
 * 
 */

#include "../include/md_functions.h"

using namespace std;
/**
 * @brief Total Particle Force calculated using Gradient of Lennard-Jones Potential with cell lists
 * 
 * This function calculates the interparticle forces using the Lennard-Jones potential
 * with cell-based neighbor lists in a parallel OpenMP implementation. The domain is 
 * divided into cells of size equal to the cutoff distance to localise computations.
 * 
 * The Lennard-Jones potential is defined as:
 * \f[
 *    V_{LJ}(r) = 4\epsilon \left[ \left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6} \right]
 * \f]
 * 
 * The force is computed as the negative gradient of the potential:
 * \f[
 *    \vec{F} = -\nabla V_{LJ}(r) = 24\epsilon \left[ 2\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6} \right] \frac{\vec{r}}{r^2}
 * \f]
 * 
 * For computational efficiency, the force coefficient is calculated as:
 * \f[
 *    F_{coeff} = -24\epsilon \left[ 2\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6} \right] \frac{1}{r^2}
 * \f]
 * 
 * Then the force components are calculated using the interparticle distance vector components:
 * \f[
 *    F_x = F_{coeff} \cdot r_{ij,x}
 * \f]
 * \f[
 *    F_y = F_{coeff} \cdot r_{ij,y}
 * \f]
 * \f[
 *    F_z = F_{coeff} \cdot r_{ij,z}
 * \f]
 * 
 * @param N     Number of particles in the system
 * @param r     Array of particle positions [x1,y1,z1,x2,y2,z2,...], size 3N
 * @param mass  Array of particle masses, used to determine particle types, size N
 * @param force Output array to store the calculated forces, size 3N
 * @param Lx    Length of simulation box in x direction
 * @param Ly    Length of simulation box in y direction
 * @param Lz    Length of simulation box in z direction
 * 
 * @note Particles with mass=10.0 are considered type 1, others are type 0
 * @note The function uses a cell-list approach to optimise neighbor search
 * @note Forces are computed only for particles within the cutoff distance (2.5σ)
 * @note Cell lists reduce computational complexity from O(N²) to O(N)
 * @note Parallelisation is implemented using OpenMP with thread-local force arrays
 * @note Final forces are accumulated from thread-local arrays in a parallel reduction
 * @note The variables rijX, rijY, rijZ represent the components of the interparticle distance vector
 */
void computeLJForce(int N, double* r, double* mass, double* force, double Lx, double Ly, double Lz) {

    // If only one particle exists, set force to zero and return.
    if (N <= 1) {
        for (int i = 0; i < N * 3; i++) {
            force[i] = 0.0;
        }
        return;
    }
    
    // Initialise the global force array.
    for (int i = 0; i < N * 3; i++) {
        force[i] = 0.0;
    }

    // Define cutoff and cell size.
    double cutoff = 2.5 * 3.0;
    double cutoff2 = cutoff * cutoff;
    double cellSize = cutoff;

    // Determine the number of cells in each dimension.
    int nCellsX = (int)ceil(Lx / cellSize);
    int nCellsY = (int)ceil(Ly / cellSize);
    int nCellsZ = (int)ceil(Lz / cellSize);
    int totalCells = nCellsX * nCellsY * nCellsZ;
    // Pad the total number of cells to be a multiple of 32 for GPU thread block alignment.
    int paddedCells = ((totalCells + 31) / 32) * 32;

    // Allocate cell list structures.
    int* cellHead = (int*)malloc(paddedCells * sizeof(int));
    int* cellList = (int*)malloc(N * sizeof(int));

    // Initialise cell heads.
    for (int i = 0; i < paddedCells; i++) {
        cellHead[i] = -1;
    }

    // Build the cell list (sequentially since each particle's cell assignment is independent).
    for (int i = 0; i < N; i++) {
        double x = r[3 * i];
        double y = r[3 * i + 1];
        double z = r[3 * i + 2];
        int ix = (int)(x / cellSize);
        int iy = (int)(y / cellSize);
        int iz = (int)(z / cellSize);
        if (ix < 0) ix = 0;
        if (ix >= nCellsX) ix = nCellsX - 1;
        if (iy < 0) iy = 0;
        if (iy >= nCellsY) iy = nCellsY - 1;
        if (iz < 0) iz = 0;
        if (iz >= nCellsZ) iz = nCellsZ - 1;
        int cellID = ix + iy * nCellsX + iz * nCellsX * nCellsY;
        // Insert particle i at the head of the linked list for this cell.
        cellList[i] = cellHead[cellID];
        cellHead[cellID] = i;
    }

    // Allocate thread-private force array.
    int numThreads = omp_get_max_threads();
    double* force_local = (double*)calloc(numThreads * N * 3, sizeof(double));

    // Parallel loop over cells (collapse the three loops) to compute force contributions.
    #pragma omp parallel for collapse(3) schedule(dynamic)
    for (int iz = 0; iz < nCellsZ; iz++) {
        for (int iy = 0; iy < nCellsY; iy++) {
            for (int ix = 0; ix < nCellsX; ix++) {
                int cellID = ix + iy * nCellsX + iz * nCellsX * nCellsY;
                int tid = omp_get_thread_num();

                // Loop over neighbor cells in a 3x3x3 cube.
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
                            // Process each cell pair only once.
                            if (neighborID < cellID) continue;

                            if (cellID == neighborID) {
                                // Same cell: only consider unique pairs.
                                for (int i = cellHead[cellID]; i != -1; i = cellList[i]) {
                                    // Start j from the next particle in the list.
                                    for (int j = cellList[i]; j != -1; j = cellList[j]) {
                                        double rijX = r[3 * i]     - r[3 * j];
                                        double rijY = r[3 * i + 1] - r[3 * j + 1];
                                        double rijZ = r[3 * i + 2] - r[3 * j + 2];
                                        double rij2 = rijX * rijX + rijY * rijY + rijZ * rijZ;
                                        if (rij2 > cutoff2) continue;
                                        double rij = sqrt(rij2);
                                        int type_i = (mass[i] == 10.0) ? 1 : 0;
                                        int type_j = (mass[j] == 10.0) ? 1 : 0;
                                        LJParams params = getInteractionParameters(type_i, type_j);
                                        double sigma_over_r = params.sigma / rij;
                                        double sigma_over_r6 = sigma_over_r * sigma_over_r * sigma_over_r;
                                        sigma_over_r6 *= sigma_over_r6;
                                        double sigma_over_r12 = sigma_over_r6 * sigma_over_r6;
                                        double force_coeff = -24.0 * params.epsilon *
                                            (2.0 * sigma_over_r12 - sigma_over_r6) / rij2;
                                        
                                        // Accumulate contributions in the thread's local force array.
                                        force_local[tid * N * 3 + 3 * i]     += force_coeff * rijX;
                                        force_local[tid * N * 3 + 3 * i + 1] += force_coeff * rijY;
                                        force_local[tid * N * 3 + 3 * i + 2] += force_coeff * rijZ;
                                        force_local[tid * N * 3 + 3 * j]     -= force_coeff * rijX;
                                        force_local[tid * N * 3 + 3 * j + 1] -= force_coeff * rijY;
                                        force_local[tid * N * 3 + 3 * j + 2] -= force_coeff * rijZ;
                                    }
                                }
                            } else {
                                // Different cells: consider all pairs.
                                for (int i = cellHead[cellID]; i != -1; i = cellList[i]) {
                                    for (int j = cellHead[neighborID]; j != -1; j = cellList[j]) {
                                        double rijX = r[3 * i]     - r[3 * j];
                                        double rijY = r[3 * i + 1] - r[3 * j + 1];
                                        double rijZ = r[3 * i + 2] - r[3 * j + 2];
                                        double rij2 = rijX * rijX + rijY * rijY + rijZ * rijZ;
                                        if (rij2 > cutoff2) continue;
                                        double rij = sqrt(rij2);
                                        int type_i = (mass[i] == 10.0) ? 1 : 0;
                                        int type_j = (mass[j] == 10.0) ? 1 : 0;
                                        LJParams params = getInteractionParameters(type_i, type_j);
                                        double sigma_over_r = params.sigma / rij;
                                        double sigma_over_r6 = sigma_over_r * sigma_over_r * sigma_over_r;
                                        sigma_over_r6 *= sigma_over_r6;
                                        double sigma_over_r12 = sigma_over_r6 * sigma_over_r6;
                                        double force_coeff = -24.0 * params.epsilon *
                                            (2.0 * sigma_over_r12 - sigma_over_r6) / rij2;
                                        
                                        force_local[tid * N * 3 + 3 * i]     += force_coeff * rijX;
                                        force_local[tid * N * 3 + 3 * i + 1] += force_coeff * rijY;
                                        force_local[tid * N * 3 + 3 * i + 2] += force_coeff * rijZ;
                                        force_local[tid * N * 3 + 3 * j]     -= force_coeff * rijX;
                                        force_local[tid * N * 3 + 3 * j + 1] -= force_coeff * rijY;
                                        force_local[tid * N * 3 + 3 * j + 2] -= force_coeff * rijZ;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Combine the thread-local force contributions into the global force array.
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N * 3; i++) {
        double sum = 0.0;
        for (int t = 0; t < numThreads; t++) {
            sum += force_local[t * N * 3 + i];
        }
        force[i] = sum;
    }

    free(force_local);
    free(cellHead);
    free(cellList);
}