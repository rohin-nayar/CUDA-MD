/**
 * @file md_functions.h
 * @brief Contains header declarations for Molecular Dynamics simulation
 */

#ifndef MD_FUNCTIONS_H
#define MD_FUNCTIONS_H

#include <iostream>
#include <cstdlib>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>
#include <vector>
#include <cstring>
#include <vector>
#include <tuple>
#include <algorithm>
#include <omp.h>
#include <filesystem>

using namespace std;

struct LJParams {
    double epsilon;
    double sigma;
};

// Function prototypes
LJParams getInteractionParameters(int type_i, int type_j);

// Compute Lennard-Jones forces (CPU implementation)
void computeLJForce(int N, double* r, double* mass, double* force, double Lx, double Ly, double Lz);
void kineticEnergy(int N, double* mass, double* v, double& KE);
void updateVelocity(int N, double* v, double dt, double* force, double* mass);
void initialisation(int N, double Lx, double Ly, double Lz, double* r, double* v, double* mass, double p); // Intialise all positions and velocities
void rescaleTemperature(int N, double initTemp, double* v, double kb, double KE);
void dataLogger(int N, double* r, double* v, int i, double KE, double exactTime); // Records Data for plotting and analysis (Standard Format)
void updatePosition(int N, double* r, double* v, double dt); // Update subroutine
void reflectionBC(int N, double Lx, double Ly, double Lz, double* r, double* v);
void dump(int N, double* r, int timestep, double Lx, double Ly, double Lz, double* mass);
void showHelp();
void parseArguments(int argc, char* argv[], map<string, string>& config, string& ic);
void loadInitialCondition(string ic, int& N, double Lx, double Ly, double Lz, double* r, double* v, double* mass, double p);

#endif // MD_FUNCTIONS_H