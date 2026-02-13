/**
 * @file md_serial.cpp
 * @brief Serial Code for Molecular Dynamics simulation force function
 * 
 */

/**
 * @brief Computes the forces between particles using the Lennard-Jones potential
 * 
 * This function calculates the interparticle forces using the Lennard-Jones potential
 * with cell-based neighbor lists to optimize performance. The domain is divided into
 * cells of size equal to the cutoff distance to localize computations.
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
 * Then the force components are:
 * \f[
 *    F_x = F_{coeff} \cdot (x_i - x_j)
 * \f]
 * \f[
 *    F_y = F_{coeff} \cdot (y_i - y_j)
 * \f]
 * \f[
 *    F_z = F_{coeff} \cdot (z_i - z_j)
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
 * @note The function uses a cell-list approach to optimize neighbor search
 * @note Forces are computed only for particles within the cutoff distance (2.5σ)
 * @note Cell lists reduce computational complexity from O(N²) to O(N)
 */

#include "../include/md_functions.h"

using namespace std;

void computeLJForce(int N, double* r, double* mass, double* force, double Lx, double Ly, double Lz) {
    // If there is only one particle, no interactions occur.
    if (N <= 1) {
        memset(force, 0, N * 3 * sizeof(double));
        return;
    }

    // Initialise forces to zero.
    memset(force, 0, N * 3 * sizeof(double));

    // Define cutoff distance and squared cutoff.
    const double sigma = 3.0; // Assuming this is the maximum sigma
    const double cutoff = 2.5 * sigma;
    const double cutoff2 = cutoff * cutoff;
    const double cellSize = cutoff;  // use cutoff as the cell size

    // Determine the number of cells in each dimension.
    const int nCellsX = (int)ceil(Lx / cellSize);
    const int nCellsY = (int)ceil(Ly / cellSize);
    const int nCellsZ = (int)ceil(Lz / cellSize);
    const int totalCells = nCellsX * nCellsY * nCellsZ;
    // Pad the total number of cells (removed 32 alignment as it's not needed without GPU)
    const int paddedCells = totalCells;

    // Pre-compute cell lookup constants
    const int nXnY = nCellsX * nCellsY;
    
    // Allocate the cell list arrays.
    int* cellHead = (int*)malloc(paddedCells * sizeof(int));
    int* cellList = (int*)malloc(N * sizeof(int));
    
    // Pre-compute particle types once
    int* types = (int*)malloc(N * sizeof(int));
    for (int i = 0; i < N; i++) {
        types[i] = (mass[i] == 10.0) ? 1 : 0;
    }

    // Initialize cellHead for all padded cells to -1.
    memset(cellHead, -1, paddedCells * sizeof(int));

    // Build the cell list by assigning each particle to its cell.
    for (int i = 0; i < N; i++) {
        const double x = r[3 * i];
        const double y = r[3 * i + 1];
        const double z = r[3 * i + 2];

        // Compute cell indices with bounds checking
        int ix = (int)(x / cellSize);
        int iy = (int)(y / cellSize);
        int iz = (int)(z / cellSize);
        
        ix = (ix < 0) ? 0 : ((ix >= nCellsX) ? nCellsX - 1 : ix);
        iy = (iy < 0) ? 0 : ((iy >= nCellsY) ? nCellsY - 1 : iy);
        iz = (iz < 0) ? 0 : ((iz >= nCellsZ) ? nCellsZ - 1 : iz);

        const int cellID = ix + iy * nCellsX + iz * nXnY;
        cellList[i] = cellHead[cellID];
        cellHead[cellID] = i;
    }

    // Loop over all cells in the grid.
    for (int iz = 0; iz < nCellsZ; iz++) {
        for (int iy = 0; iy < nCellsY; iy++) {
            for (int ix = 0; ix < nCellsX; ix++) {
                const int cellID = ix + iy * nCellsX + iz * nXnY;

                // Loop over neighbor cells (including the current cell).
                for (int dz = -1; dz <= 1; dz++) {
                    const int nz = iz + dz;
                    if (nz < 0 || nz >= nCellsZ) continue;
                    
                    for (int dy = -1; dy <= 1; dy++) {
                        const int ny = iy + dy;
                        if (ny < 0 || ny >= nCellsY) continue;
                        
                        for (int dx = -1; dx <= 1; dx++) {
                            const int nx = ix + dx;
                            if (nx < 0 || nx >= nCellsX) continue;
                            
                            const int neighborID = nx + ny * nCellsX + nz * nXnY;
                            
                            // Process only if neighbor cell has an equal or higher index.
                            if (neighborID < cellID) continue;

                            if (cellID == neighborID) {
                                // Same cell: compute interactions for unique pairs (i < j).
                                for (int i = cellHead[cellID]; i != -1; i = cellList[i]) {
                                    const int type_i = types[i];
                                    const double* ri = &r[3 * i];
                                    double* fi = &force[3 * i];
                                    
                                    for (int j = cellHead[cellID]; j != -1; j = cellList[j]) {
                                        if (i < j) {
                                            const int type_j = types[j];
                                            const double* rj = &r[3 * j];
                                            double* fj = &force[3 * j];
                                            
                                            const double rijX = ri[0] - rj[0];
                                            const double rijY = ri[1] - rj[1];
                                            const double rijZ = ri[2] - rj[2];
                                            
                                            const double rij2 = rijX * rijX + rijY * rijY + rijZ * rijZ;
                                            if (rij2 > cutoff2) continue;
                                            
                                            const double rij = sqrt(rij2);
                                            LJParams params = getInteractionParameters(type_i, type_j);
                                            
                                            const double sigma_over_r = params.sigma / rij;
                                            const double sigma_over_r3 = sigma_over_r * sigma_over_r * sigma_over_r;
                                            const double sigma_over_r6 = sigma_over_r3 * sigma_over_r3;
                                            const double sigma_over_r12 = sigma_over_r6 * sigma_over_r6;
                                            
                                            const double force_coeff = -24.0 * params.epsilon * 
                                                                     (2.0 * sigma_over_r12 - sigma_over_r6) / rij2;
                                            
                                            // Pre-compute force components
                                            const double fx = force_coeff * rijX;
                                            const double fy = force_coeff * rijY;
                                            const double fz = force_coeff * rijZ;
                                            
                                            // Apply forces to both particles
                                            fi[0] += fx;
                                            fi[1] += fy;
                                            fi[2] += fz;
                                            
                                            fj[0] -= fx;
                                            fj[1] -= fy;
                                            fj[2] -= fz;
                                        }
                                    }
                                }
                            } else {
                                // Different cells: compute all interactions
                                for (int i = cellHead[cellID]; i != -1; i = cellList[i]) {
                                    const int type_i = types[i];
                                    const double* ri = &r[3 * i];
                                    double* fi = &force[3 * i];
                                    
                                    for (int j = cellHead[neighborID]; j != -1; j = cellList[j]) {
                                        const int type_j = types[j];
                                        const double* rj = &r[3 * j];
                                        double* fj = &force[3 * j];
                                        
                                        const double rijX = ri[0] - rj[0];
                                        const double rijY = ri[1] - rj[1];
                                        const double rijZ = ri[2] - rj[2];
                                        
                                        const double rij2 = rijX * rijX + rijY * rijY + rijZ * rijZ;
                                        if (rij2 > cutoff2) continue;
                                        
                                        const double rij = sqrt(rij2);
                                        LJParams params = getInteractionParameters(type_i, type_j);
                                        
                                        const double sigma_over_r = params.sigma / rij;
                                        const double sigma_over_r3 = sigma_over_r * sigma_over_r * sigma_over_r;
                                        const double sigma_over_r6 = sigma_over_r3 * sigma_over_r3;
                                        const double sigma_over_r12 = sigma_over_r6 * sigma_over_r6;
                                        
                                        const double force_coeff = -24.0 * params.epsilon * 
                                                                 (2.0 * sigma_over_r12 - sigma_over_r6) / rij2;
                                        
                                        // Pre-compute force components
                                        const double fx = force_coeff * rijX;
                                        const double fy = force_coeff * rijY;
                                        const double fz = force_coeff * rijZ;
                                        
                                        // Apply forces
                                        fi[0] += fx;
                                        fi[1] += fy;
                                        fi[2] += fz;
                                        
                                        fj[0] -= fx;
                                        fj[1] -= fy;
                                        fj[2] -= fz;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    free(cellHead);
    free(cellList);
    free(types);
}