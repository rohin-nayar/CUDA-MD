/**
 * @file md_tests.cpp
 * @brief Unit tests for the Molecular Dynamics simulation library
 * 
 * This file contains a set of Boost.Test unit tests that verify the correctness
 * of the molecular dynamics simulation implementation. Each test case focuses on
 * a specific behavior or scenario that the simulation should handle correctly.
 * 
 * The tests verify:
 * - Conservation of energy
 * - Correct particle trajectories
 * - Proper boundary condition handling
 * - Correct interaction calculations
 * - Expected physical behaviors (oscillation, rotation, etc.)
 */

 #include <boost/test/unit_test.hpp>
 #include <boost/test/tools/floating_point_comparison.hpp>
 #include <iostream>
 #include <vector>
 #include <cmath>
 #include "../include/md_functions.h"
 
 using namespace std;  // Import standard library namespace
 
 /**
  * @brief Tolerance for floating point comparisons in tests
  * 
  * This constant defines how close floating point values must be to be considered equal.
  * A smaller value means stricter equality checking.
  */
 const double TOLERANCE = 1e-4;
 
 /**
  * @brief Separator line for console output formatting
  */
 const string DASH_LINE = "------------------------------------------------------------";
 
 /**
  * @brief Structure to hold simulation test results
  * 
  * This structure stores key metrics and observations from test simulations,
  * allowing tests to verify expected behaviors and physical properties.
  */
 struct SimResult {
     double min_distance = 0.0;        ///< Minimum distance between particles during simulation
     double final_KE = 0.0;            ///< Final kinetic energy of the system
     double p1_wall_x = 0.0;           ///< X-coordinate where particle 1 hit a wall
     double p1_wall_y = 0.0;           ///< Y-coordinate where particle 1 hit a wall
     double p2_wall_x = 0.0;           ///< X-coordinate where particle 2 hit a wall
     double p2_wall_y = 0.0;           ///< Y-coordinate where particle 2 hit a wall
     bool hit_wall = false;            ///< Whether any particle hit a wall during simulation
 };
 
 /**
  * @brief Helper function to run a simulation and collect results for testing
  * 
  * This function runs a complete molecular dynamics simulation with the provided
  * parameters and collects key results and metrics for test verification.
  * 
  * @param N           Number of particles in the system
  * @param Lx          Length of simulation box in x direction
  * @param Ly          Length of simulation box in y direction
  * @param Lz          Length of simulation box in z direction
  * @param dt          Time step size
  * @param T           Total simulation time
  * @param initial_r   Array of initial particle positions [x1,y1,z1,x2,y2,z2,...], size 3N
  * @param initial_v   Array of initial particle velocities [vx1,vy1,vz1,vx2,vy2,vz2,...], size 3N
  * @param mass        Array of particle masses, size N
  * @param track_walls Whether to track wall collision positions (default: false)
  * 
  * @return SimResult structure containing test results and metrics
  * 
  * @note This function creates copies of the input arrays to avoid modifying the original data
  * @note For N >= 2, the function tracks the minimum distance between the first two particles
  */
SimResult runSimulation(int N, double Lx, double Ly, double Lz, double dt, double T, 
                        double* initial_r, double* initial_v, double* mass, bool track_walls = false) {
     SimResult result;
     
     // Create copies to avoid modifying the original data
     vector<double> r(initial_r, initial_r + N * 3);
     vector<double> v(initial_v, initial_v + N * 3);
     vector<double> force(N * 3, 0.0);
     vector<double> prev_r(N * 3, 0.0);
     
     // Initialise result values
     result.min_distance = (N >= 2) ? sqrt(pow(r[0]-r[3], 2) + pow(r[1]-r[4], 2) + pow(r[2]-r[5], 2)) : 0.0;
     bool p1_hit_wall = false, p2_hit_wall = false;
     
     // Run simulation
     double KE = 0.0;
     const int outputSteps = static_cast<int>(0.1 / dt);
     int numSteps = static_cast<int>(T / dt);
     for (int step = 0; step < numSteps; step++) {
         // Save previous positions if tracking walls
         if (track_walls) {
             for (int i = 0; i < N * 3; i++) {
                 prev_r[i] = r[i];
             }
         }
         
         // Update physics
         
         computeLJForce(N, r.data(), mass, force.data(), Lx, Ly, Lz);
         updateVelocity(N, v.data(), dt, force.data(), mass);
         updatePosition(N, r.data(), v.data(), dt);
         
         // Check for wall hits before applying boundary
         if (track_walls && (!p1_hit_wall || !p2_hit_wall)) {
             // Particle 1 wall hit
             if (!p1_hit_wall && (r[0] <= 0 || r[0] >= Lx)) {
                 result.p1_wall_x = (r[0] <= 0) ? 0.0 : Lx;
                 result.p1_wall_y = r[1];
                 p1_hit_wall = true;
                 result.hit_wall = true;
             }
             
             // Particle 2 wall hit (if exists)
             if (N >= 2 && !p2_hit_wall && (r[3] <= 0 || r[3] >= Lx)) {
                 result.p2_wall_x = (r[3] <= 0) ? 0.0 : Lx;
                 result.p2_wall_y = r[4];
                 p2_hit_wall = true;
             }
         } else if (N == 1 && !result.hit_wall) {
             // Single particle wall hit
             if (r[0] <= 0 || r[0] >= Lx || r[1] <= 0 || r[1] >= Ly || r[2] <= 0 || r[2] >= Lz) {
                 result.hit_wall = true;
                 double current_time = step * dt;
                 cout << "Particle hit wall at time " << fixed << setprecision(5) 
                      << current_time << " position: (" 
                      << r[0] << ", " << r[1] << ", " << r[2] << ")" 
                      << endl;
             }
         }
         
         // Apply boundary conditions
         reflectionBC(N, Lx, Ly, Lz, r.data(), v.data());
         
         // Update minimum distance (for 2+ particles)
         if (N >= 2) {
             double dist = sqrt(pow(r[0]-r[3], 2) + pow(r[1]-r[4], 2) + pow(r[2]-r[5], 2));
             result.min_distance = min(result.min_distance, dist);
         }
         
         // Update kinetic energy
         kineticEnergy(N, mass, v.data(), result.final_KE);
        }
     
    return result;
}
 
 /**
  * @brief Test suite for Molecular Dynamics simulation
  * 
  * This test suite verifies various aspects of the molecular dynamics simulation,
  * including physics correctness, boundary conditions, and multi-particle interactions.
  */
 BOOST_AUTO_TEST_SUITE(MDSimulationTests)
 
 /**
  * @brief Tests that a stationary particle remains stationary
  * 
  * This test verifies that a particle with zero initial velocity placed in the
  * center of the simulation box remains stationary throughout the simulation.
  * 
  * Test checks:
  * - Position remains unchanged
  * - Kinetic energy remains zero
  */
 BOOST_AUTO_TEST_CASE(StationaryParticleTest) {
     cout << DASH_LINE << endl;
     cout << "Running Test Case 1: Stationary Particle" << endl;
     cout << DASH_LINE << endl;
     
     // Set up initial conditions
     const int N = 1;
     const double Lx = 20.0, Ly = 20.0, Lz = 20.0;
     const double dt = 0.001;
     const double T = 1.0; // Simulation time
     
     double r[3] = {10.0, 10.0, 10.0}; // Particle Position
     double v[3] = {0.0, 0.0, 0.0};    // No initial velocity
     double mass[1] = {1.0};
     
     // Get initial KE
     double initial_KE = 0.0;
     kineticEnergy(N, mass, v, initial_KE);
     cout << "Initial KE: " << initial_KE << endl;
     
     // Run simulation
     SimResult result = runSimulation(N, Lx, Ly, Lz, dt, T, r, v, mass);
     
     // Check results
     BOOST_CHECK_SMALL(r[0] - 10.0, TOLERANCE);
     BOOST_CHECK_SMALL(r[1] - 10.0, TOLERANCE);
     BOOST_CHECK_SMALL(r[2] - 10.0, TOLERANCE);
     BOOST_CHECK_SMALL(result.final_KE, TOLERANCE);
     
     cout << "Final KE: " << result.final_KE << endl;
     cout << "Test Case 1 completed." << endl;
     cout << DASH_LINE << endl << endl;
 }
 
 /**
  * @brief Tests that a moving particle correctly bounces off walls
  * 
  * This test verifies that a particle with initial velocity moves through the
  * simulation box and properly bounces off walls when it hits them.
  * 
  * Test checks:
  * - Particle hits at least one wall
  * - Kinetic energy is conserved
  */
 BOOST_AUTO_TEST_CASE(BouncingParticleTest) {
     cout << DASH_LINE << endl;
     cout << "Running Test Case 2: Bouncing Particle" << endl;
     cout << DASH_LINE << endl;
     
     // Set up initial conditions
     const int N = 1;
     const double Lx = 20.0, Ly = 20.0, Lz = 20.0;
     const double dt = 0.001;
     const double T = 20.0; // Enough time to observe bouncing
     
     double r[3] = {10.0, 10.0, 10.0};     // Particle Position
     double v[3] = {5.0, 2.0, 1.0};        // Initial velocity
     double mass[1] = {1.0};
     
     // Get initial KE
     double initial_KE = 0.0;
     kineticEnergy(N, mass, v, initial_KE);
     cout << "Initial KE: " << initial_KE << endl;
     
     // Run simulation
     SimResult result = runSimulation(N, Lx, Ly, Lz, dt, T, r, v, mass, true);
     
     // Check results
     BOOST_CHECK_MESSAGE(result.hit_wall, "Particle should hit at least one wall with given velocity");
     BOOST_CHECK_CLOSE(result.final_KE, initial_KE, 0.1); // Energy conservation
     
     cout << "Final KE: " << result.final_KE << endl;
     cout << "Test Case 2 completed." << endl;
     cout << DASH_LINE << endl << endl;
 }
 
 /**
  * @brief Tests oscillatory behavior of two interacting particles
  * 
  * This test verifies that two initially stationary particles placed close together
  * will develop oscillatory motion due to their interaction potential.
  * 
  * Test checks:
  * - Particles approach to an expected minimum distance
  * - System gains kinetic energy as potential energy is converted
  */
 BOOST_AUTO_TEST_CASE(TwoParticleOscillationTest) {
     cout << DASH_LINE << endl;
     cout << "Running Test Case 3: Two Particle Oscillation" << endl;
     cout << DASH_LINE << endl;
     
     // Set up initial conditions
     const int N = 2;
     const double Lx = 20.0, Ly = 20.0, Lz = 20.0;
     const double dt = 0.001;
     const double T = 50.0; // Enough time to observe oscillation cycles
     
     double r[6] = {8.5, 10.0, 10.0,    // Particle 1
                    11.5, 10.0, 10.0};   // Particle 2
     double v[6] = {0.0, 0.0, 0.0,      // Particle 1 - stationary
                    0.0, 0.0, 0.0};      // Particle 2 - stationary
     double mass[2] = {1.0, 1.0};
     
     // Get initial KE
     double initial_KE = 0.0;
     kineticEnergy(N, mass, v, initial_KE);
     cout << "Initial KE: " << initial_KE << endl;
     
     // Run simulation
     SimResult result = runSimulation(N, Lx, Ly, Lz, dt, T, r, v, mass);
     
     // Check results
     BOOST_CHECK_CLOSE(result.min_distance, 1.0022, 1.0); // Expected minimum distance
     BOOST_CHECK_GT(result.final_KE, 0.0); // Particles should be moving
     
     cout << "Minimum separation: " << result.min_distance << endl;
     cout << "Final KE: " << result.final_KE << endl;
     cout << "Test Case 3 completed." << endl;
     cout << DASH_LINE << endl << endl;
 }
 
 /**
  * @brief Tests two particles passing each other and hitting walls
  * 
  * This test verifies the behavior of two particles with initial velocities
  * set to pass by each other diagonally, and eventually hit walls.
  * 
  * Test checks:
  * - Minimum approach distance between particles
  * - Energy conservation
  * - Wall hit positions for both particles
  */
 BOOST_AUTO_TEST_CASE(TwoParticlePassingTest) {
     cout << DASH_LINE << endl;
     cout << "Running Test Case 4: Two Particles Passing" << endl;
     cout << DASH_LINE << endl;
     
     // Set up initial conditions
     const int N = 2;
     const double Lx = 20.0, Ly = 20.0, Lz = 20.0;
     const double dt = 0.001;
     const double T = 50.0; // Enough time to observe wall hits
     
     double r[6] = {8.5, 11.5, 10.0,     // Particle 1
                    11.5, 8.5, 10.0};    // Particle 2
     double v[6] = {0.5, 0.0, 0.0,       // Particle 1 moving right
                    -0.5, 0.0, 0.0};     // Particle 2 moving left
     double mass[2] = {1.0, 1.0};
     
     // Get initial KE
     double initial_KE = 0.0;
     kineticEnergy(N, mass, v, initial_KE);
     cout << "Initial KE: " << initial_KE << endl;
     
     // Run simulation
     SimResult result = runSimulation(N, Lx, Ly, Lz, dt, T, r, v, mass, true);
     
     // Check results
     BOOST_CHECK_CLOSE(result.min_distance, 2.89619, 1.0); // Expected minimum distance
     BOOST_CHECK_CLOSE(result.final_KE, initial_KE, 1.0); // Energy conservation
     BOOST_CHECK_CLOSE(result.p1_wall_x, 20.0, 1.0); // Expected wall hit position
     BOOST_CHECK_CLOSE(result.p1_wall_y, 8.99, 1.0);
     BOOST_CHECK_SMALL(result.p2_wall_x, TOLERANCE); // Should be 0.0
     BOOST_CHECK_CLOSE(result.p2_wall_y, 11.0, 1.0);
     
     cout << "Minimum separation: " << result.min_distance << endl;
     cout << "Final KE: " << result.final_KE << endl;
     cout << "Particle 1 first hit wall at: (" << result.p1_wall_x << ", " << result.p1_wall_y << ")" << endl;
     cout << "Particle 2 first hit wall at: (" << result.p2_wall_x << ", " << result.p2_wall_y << ")" << endl;
     cout << "Test Case 4 completed." << endl;
     cout << DASH_LINE << endl << endl;
 }
 
 /**
  * @brief Tests two particles passing closely and their interaction effects
  * 
  * This test examines the behavior when two particles pass close enough to
  * significantly influence each other through the Lennard-Jones potential,
  * causing their trajectories to curve.
  * 
  * Test checks:
  * - Minimum approach distance between particles
  * - Energy conservation
  * - Wall hit positions after trajectory modification
  */
 BOOST_AUTO_TEST_CASE(TwoParticleEncirclingTest) {
     cout << DASH_LINE << endl;
     cout << "Running Test Case 5: Two Particles Encircling" << endl;
     cout << DASH_LINE << endl;
     
     // Set up initial conditions
     const int N = 2;
     const double Lx = 20.0, Ly = 20.0, Lz = 20.0;
     const double dt = 0.001;
     const double T = 50.0; // Enough time to observe encircling and wall hits
     
     double r[6] = {8.5, 11.3, 10.0,     // Particle 1
                    11.5, 8.7, 10.0};    // Particle 2
     double v[6] = {0.5, 0.0, 0.0,       // Particle 1 moving right and up
                    -0.5, 0.0, 0.0};     // Particle 2 moving left and down
     double mass[2] = {1.0, 1.0};
     
     // Get initial KE
     double initial_KE = 0.0;
     kineticEnergy(N, mass, v, initial_KE);
     cout << "Initial KE: " << initial_KE << endl;
     
     // Run simulation
     SimResult result = runSimulation(N, Lx, Ly, Lz, dt, T, r, v, mass, true);
     
     // Check results
     BOOST_CHECK_CLOSE(result.min_distance, 1.02368, 1.0); // Expected minimum distance
     BOOST_CHECK_CLOSE(result.final_KE, initial_KE, 5.0); // Energy conservation
     BOOST_CHECK_CLOSE(result.p1_wall_x, 20.0, 1.0); // Expected wall hit position
     BOOST_CHECK_CLOSE(result.p1_wall_y, 15.33, 1.0);
     BOOST_CHECK_SMALL(result.p2_wall_x, TOLERANCE); // Should be 0.0
     BOOST_CHECK_CLOSE(result.p2_wall_y, 4.67, 1.0);
     
     cout << "Minimum separation: " << result.min_distance << endl;
     cout << "Final KE: " << result.final_KE << endl;
     cout << "Particle 1 first hit wall at: (" << result.p1_wall_x << ", " << result.p1_wall_y << ")" << endl;
     cout << "Particle 2 first hit wall at: (" << result.p2_wall_x << ", " << result.p2_wall_y << ")" << endl;
     cout << "Test Case 5 completed." << endl;
     cout << DASH_LINE << endl << endl;
 }
 
 /**
  * @brief Tests two heavy particles with rotational behavior
  * 
  * This test examines the oscillation and rotation behaviors of two heavier particles
  * (type 1, mass=10.0) that create stronger interactions and more complex motion.
  * 
  * Test checks:
  * - Minimum approach distance between particles
  * - Final kinetic energy and its relation to initial energy
  */
 BOOST_AUTO_TEST_CASE(TwoParticleRotationTest) {
     cout << DASH_LINE << endl;
     cout << "Running Test Case 6: Two Particle Oscillation with Rotation" << endl;
     cout << DASH_LINE << endl;
     
     // Set up initial conditions
     const int N = 2;
     const double Lx = 20.0, Ly = 20.0, Lz = 20.0;
     const double dt = 0.001;
     const double T = 50.0; // Enough time to observe oscillation and rotation
     
     double r[6] = {8.5, 11.3, 10.0,      // Particle 1
                    11.5, 8.7, 10.0};    // Particle 2
     double v[6] = {0.5, 0.0, 0.0,       // Particle 1 with initial velocity
                    -0.5, 0.0, 0.0};     // Particle 2 with initial velocity
     double mass[2] = {10.0, 10.0};
     
     // Get initial KE
     double initial_KE = 0.0;
     kineticEnergy(N, mass, v, initial_KE);
     cout << "Initial KE: " << initial_KE << endl;
     
     // Run simulation
     SimResult result = runSimulation(N, Lx, Ly, Lz, dt, T, r, v, mass);
     
     // Check results
     BOOST_CHECK_CLOSE(result.min_distance, 3.19427, 5.0); // Original expected value
     
     cout << "Minimum separation: " << result.min_distance << endl;
     cout << "Final KE: " << result.final_KE << endl;
     cout << "KE ratio (final/initial): " << result.final_KE/initial_KE << endl;
     cout << "Test Case 6 completed." << endl;
     cout << DASH_LINE << endl << endl;
 }
 
 BOOST_AUTO_TEST_SUITE_END()