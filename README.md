# Molecular Dynamics HPC Simulation (C++ / OpenMP / CUDA)

This repository contains a high performance Molecular Dynamics simulation written in C++. The code models particle interactions using the Lennard Jones potential and is designed to demonstrate serial optimisation, shared memory parallelism using OpenMP, and GPU acceleration using CUDA. The architecture is modular and can be extended to distributed memory parallelism using MPI or OpenMPI.

---

## Overview

The simulation evolves a system of particles in a three dimensional box over discrete timesteps. At each timestep the code:

1. Computes inter particle forces using a Lennard Jones potential
2. Integrates particle positions and velocities
3. Applies boundary conditions
4. Records diagnostic information such as energy and performance metrics

Profiling shows that the Lennard Jones force computation dominates runtime, so most optimisation effort focuses on improving this part of the code.

---

## Repository Structure

src/  
Core C++ implementation including the simulation loop, integrator, cell list construction, and CPU force computation.

include/  
Header files defining particle data structures, simulation parameters, and function interfaces.

CUDA/  
CUDA kernels and supporting GPU code used to accelerate the force calculation.

run/  
Example run scripts and configuration files for local or HPC cluster execution.

tests/  
Basic validation tests and utilities.

md_run.slr  
Example Slurm submission script for running the simulation on a cluster.

HPC_01844054_Report.pdf  
Project report describing optimisation strategy and performance results.

---

## High Level Architecture

### 1. Simulation Driver

The main program parses command line arguments such as box dimensions, timestep size, temperature, particle count, and initial condition type. It then initialises the particle system and enters the main simulation loop.

The top level flow is:

- Initialise particle positions and velocities
- Build spatial cell list
- For each timestep:
  - Update cell list if necessary
  - Compute forces (CPU or GPU)
  - Integrate motion
  - Collect diagnostics
- Output results and performance data

The simulation is structured so that the force computation can be swapped between serial, OpenMP, and CUDA implementations without changing the overall workflow.

---

### 2. Lennard Jones Force Calculation

The Lennard Jones potential models short range repulsion and longer range attraction between particles. The force calculation:

- Uses a cutoff radius to ignore distant particles
- Avoids unnecessary expensive operations inside inner loops
- Reuses intermediate calculations where possible
- Exploits Newton’s Third Law to reduce redundant work where applicable

Since this routine dominates runtime, it is the primary target for optimisation and parallelisation.

---

### 3. Cell List (Neighbour Search Optimisation)

Instead of checking all particle pairs, the simulation uses a spatial cell list method:

- The simulation box is divided into cubic cells sized according to the cutoff radius.
- Each particle is assigned to a cell.
- Force calculations are restricted to particles in the same or neighbouring cells.

This reduces computational complexity from O(N squared) toward approximately O(N), significantly improving scalability.

---

## Parallelisation Strategy

### OpenMP (Shared Memory Parallelism)

The OpenMP implementation parallelises work across CPU threads. Typical strategy:

- Parallel loop over spatial cells or particle subsets
- Dynamic scheduling to balance uneven workloads
- Use of thread local force buffers to reduce contention
- Reduction step to combine thread results

This approach allows efficient scaling on multi core CPUs within a single node.

---

### CUDA (GPU Acceleration)

The CUDA implementation offloads the Lennard Jones force computation to the GPU.

Key aspects:

- Device memory allocated using cudaMalloc
- Host to device transfers optimised using pinned memory where appropriate
- Force kernel launched with block sizes aligned to warp size
- Atomic operations used where multiple threads update shared particle data
- Particle data kept on the device during force computation to minimise transfer overhead

The GPU implementation focuses on maximising parallel throughput while managing memory access patterns carefully.

---

## Extending to MPI or OpenMPI (Distributed Memory)

The code structure allows extension to multi node execution using MPI.

A typical distributed approach would use spatial domain decomposition:

- Divide the simulation box into subdomains
- Assign each subdomain to an MPI rank
- Maintain ghost particle layers for neighbouring subdomains
- Exchange boundary particle data each timestep using non blocking communication
- Compute forces locally including ghost interactions

This can be combined with OpenMP inside each rank to form a hybrid MPI plus OpenMP model.

OpenMPI can be used as the MPI implementation for compilation and execution on HPC clusters.

---

## Performance Measurement

Execution time can be measured using C++ chrono utilities or internal timers around:

- Cell list construction
- Force computation
- Integration step
- Total runtime

The provided Slurm script allows batch execution for benchmarking across different particle counts or hardware configurations.

---

## Example Run

Example command line usage:

./md --Lx 20 --Ly 20 --Lz 20 --dt 0.001 --T 10 --N 10000 --temp 60

Cluster execution example:

sbatch md_run.slr

---

## Design Goals

- Clear separation between physics, data structures, and parallel layers
- Optimised inner loops for force computation
- Modular design allowing serial, OpenMP, or CUDA backends
- Extensible toward distributed memory MPI scaling

This project demonstrates high performance computing techniques applied to molecular dynamics simulation in C++ with CPU and GPU acceleration.
