/**
 * @mainpage Molecular Dynamics Simulation
 * 
 * @section intro Introduction
 * This software package implements a molecular dynamics simulation using Lennard-Jones potentials.
 * The simulation supports multiple modes of execution including serial, parallel (OpenMP), 
 * and GPU-accelerated (CUDA) implementations.
 * 
 * @section features Key Features
 * 
 * - Configurable simulation parameters (box size, time step, etc.)
 * - Support for different particle types with varying interaction parameters
 * - Temperature scaling capabilities
 * - Performance tracking and optimisation
 * - Comprehensive testing framework
 * 
 * @section implementation Implementation Details
 * 
 * The code is organised into several components:
 * - Core simulation functions            (md_functions.cpp)
 * - Serial implementation                (md_serial.cpp)
 * - Parallel implementation with OpenMP  (md_par.cpp)
 * - CUDA GPU acceleration                (LJForce_GPU.cu)
 * 
 * @section usage Usage Example
 * 
 * ```
 * ./md --ic-random --N 1000 --percent-type1 50 --Lx 10.0 --Ly 10.0 --Lz 10.0 --dt 0.001 --T 1.0
 * ```
 * 
 * @section Generative AI Usage
 * Generative AI tools, including ChatGPT 4.0 and Claude 3.5 Sonnet, have been utilised in the development of this coursework. 
 * Where applicable, the use of Generative AI has been explicitly acknowledged and clearly commented within the source code to indicate sections of AI-generated content or code. 
 * The AI-generated portions were reviewed, adapted, and integrated into the overall design, ensuring alignment with the coursework requirements and my own conceptual understanding. 
 * This transparent approach has enabled efficient code generation and facilitated a deeper exploration of design concepts.
 */

 /**
 * @file md.cpp
 * @brief Serial Molecular Dynamics Script
 * 
 *  HPC Computing Coursework - Molecular Dynamics Simulation
 *  --------------------------------------------------------
 *  This program simulates the molecular dynamics with Lennard-Jones Potential Interactions.
 *  It supports configurable parameters and optional temperature scaling
 *  Optional CUDA GPU acceleration
 */

#include "../include/md_functions.h"
#include "../include/performanceTracker.h"
#include <chrono> 
#include <iomanip>

// Conditionally include CUDA header
#ifdef CUDA_ENABLED
#include "../include/mdsim_cuda/LJForce_GPU.h"
#endif

using namespace std;

// Constants
const string DASH_LINE = "------------------------------------------------------------";
const double BOLTZMANN_CONSTANT = 0.8314459920816467;

/**
 * @brief Print simulation parameters
 */
void printSimulationParams(int N, double p, const string& ic, double Lx, double Ly, double Lz, double dt, double T) {
    cout << DASH_LINE << endl;
    cout << "Initial condition: " << ic << ", N = " << N << ", Percent Type 1: " << p * 100 << "%" << endl;
    cout << DASH_LINE << endl;
    cout << "Simulation Parameters:\n";
    cout << "Lx = " << Lx << " Å, Ly = " << Ly << " Å, Lz = " << Lz << " Å" << endl;
    cout << "dt = " << dt << " ps, T = " << T << " ps" << endl;
    cout << "Starting Simulation " << endl;
    cout << DASH_LINE << endl;
}

/**
 * @brief Run the simulation for the specified number of steps
 * @returns The total simulation time in seconds
 */
double runSimulation(int N, double Lx, double Ly, double Lz, double dt, int numSteps,
                    double* r, double* v, double* mass, double* force,
                    bool temperature_flag, double initTemp) {
    double KE = 0.0;
    const int outputSteps = static_cast<int>(0.1 / dt);

    // Create performance tracker
    PerformanceTracker tracker;

    // Start timing the entire simulation
    tracker.startSimulation();

    for (int step = 0; step < numSteps; ++step) {

        // 1. Compute LJ Force based on current positions
        tracker.startOperation();
        computeLJForce(N, r, mass, force, Lx, Ly, Lz);
        tracker.endOperation(PerformanceTracker::Category::Force);

        // 2. Update velocities using computed forces
        tracker.startOperation();
        updateVelocity(N, v, dt, force, mass);
        tracker.endOperation(PerformanceTracker::Category::Velocity);

        // 3. Update positions using the new velocities
        tracker.startOperation();
        updatePosition(N, r, v, dt);
        tracker.endOperation(PerformanceTracker::Category::Position);

        // 4. Apply boundary conditions
        tracker.startOperation();
        reflectionBC(N, Lx, Ly, Lz, r, v);
        tracker.endOperation(PerformanceTracker::Category::BoundaryCondition);

        // 5. Compute kinetic energy from updated velocities
        tracker.startOperation();
        kineticEnergy(N, mass, v, KE);
        tracker.endOperation(PerformanceTracker::Category::KineticEnergy);

        // 6. Apply temperature scaling if needed (thermostat)
        if (temperature_flag) {
            tracker.startOperation();
            rescaleTemperature(N, initTemp, v, BOLTZMANN_CONSTANT, KE);
            kineticEnergy(N, mass, v, KE); // Recalculate KE after scaling
            tracker.endOperation(PerformanceTracker::Category::TemperatureScaling);
        }

        // 7. Log data (output every outputSteps steps)
        if (step == 0 || step % outputSteps == 0) {
            tracker.startOperation();
            double exactTime = (static_cast<double>(step) / outputSteps) * 0.1;
            dataLogger(N, r, v, step, KE, exactTime);
            tracker.endOperation(PerformanceTracker::Category::DataLogging);
        }
    }    

    // End timing the entire simulation
    tracker.endSimulation();

    // Print timing results
    tracker.printReport(temperature_flag);

    return tracker.getTotalSimulationTime();
}

/**
 * @brief Main function for molecular dynamics simulation
 */
int main(int argc, char *argv[]) {
    
    // Create performance tracker for the whole program
    PerformanceTracker programTracker;
    programTracker.startSimulation();
    
    // Parse command line arguments
    map<string, string> config;
    string ic;
    parseArguments(argc, argv, config, ic);

    // Parse numerical values with appropriate error handling
    double Lx = atof(config["--Lx"].c_str());
    double Ly = atof(config["--Ly"].c_str());
    double Lz = atof(config["--Lz"].c_str());
    double dt = atof(config["--dt"].c_str());
    double T = atof(config["--T"].c_str());

    // Handle initial condition specific parameters
    int N = 2;  // Default value
    double p = 0.1;  // Default value (10%)
    
    if (ic == "--ic-random") {
        N = stoi(config["--N"]);
        p = stod(config["--percent-type1"]) / 100.0;
    }
    // Handle optional temperature scaling
    bool temperature_flag = (config.find("--temp") != config.end());
    double initTemp = temperature_flag ? stod(config["--temp"]) : 0.0;

    // Calculate derived parameters
    int numSteps = static_cast<int>(T / dt);
    
    double total_simulation_time = 0.0;

    try {
        // Allocate memory for particle data intialise all to zero
        double* r = new double[N * 3]();      
        double* v = new double[N * 3]();      
        double* mass = new double[N]();       
        double* force = new double[N * 3]();  

        // Time the initialisation phase using our tracker
        PerformanceTracker initTracker;
        initTracker.startOperation();
        
        // Initialise particles
        loadInitialCondition(ic, N, Lx, Ly, Lz, r, v, mass, p);
        
        initTracker.endOperation(PerformanceTracker::Category::Initialization);
        double init_time = initTracker.getTimeForCategory(PerformanceTracker::Category::Initialization);
        printSimulationParams(N, p, ic, Lx, Ly, Lz, dt, T);

        // Run the simulation
        total_simulation_time = runSimulation(N, Lx, Ly, Lz, dt, numSteps, r, v, mass, force, temperature_flag, initTemp);

        cout << "Simulation End" << endl;

        // Clean up memory
        delete[] r;
        delete[] v;
        delete[] force;
        delete[] mass;
        
        // End timing the entire program
        programTracker.endSimulation();
        double total_program_time = programTracker.getTotalSimulationTime();
        
        return EXIT_SUCCESS;
    }
    catch (const exception& e) {
        cerr << "Error: " << e.what() << endl;
        return EXIT_FAILURE;
    }
}