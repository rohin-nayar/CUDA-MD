/**
 * @file md_functions.cpp
 * @brief Physics and supporting functions for Molecular Dynamics simulation
 * 
 */

 #include "../include/md_functions.h"
 
void showHelp() {
    cout << "\n=================================================================\n";
    cout << "                 MOLECULAR DYNAMICS SIMULATION\n";
    cout << "=================================================================\n\n";
    
    cout << "DESCRIPTION:\n";
    cout << "  This program simulates molecular dynamics using the Lennard-Jones\n";
    cout << "  potential to model interparticle forces. The simulation supports\n";
    cout << "  various initial conditions, temperature scaling, and boundary effects.\n\n";
    
    cout << "AVAILABLE EXECUTABLES:\n";
    cout << "  md          - Serial CPU implementation\n";
    cout << "  mdpar       - Parallel CPU implementation using OpenMP\n";
    cout << "  mdcuda      - GPU-accelerated implementation using CUDA (if available)\n";
    cout << "  unittests   - Test suite to verify simulation correctness\n\n";
    
    cout << "USAGE EXAMPLE:\n";
    cout << "  ./md --Lx 20 --Ly 20 --Lz 20 --dt 0.001 --T 10 --ic-random --N 100 --percent-type1 20 --temp 300\n\n";
    
    cout << "COMMAND-LINE OPTIONS:\n";
    cout << "  --help                    Print this help message\n";
    cout << "  --Lx arg (=20)            x length of simulation box (Angstroms)\n";
    cout << "  --Ly arg (=20)            y length of simulation box (Angstroms)\n";
    cout << "  --Lz arg (=20)            z length of simulation box (Angstroms)\n";
    cout << "  --dt arg (=0.001)         Time-step for integration\n";
    cout << "  --T arg                   Final simulation time\n";
    
    cout << "INITIAL CONDITIONS (select one):\n";
    cout << "  --ic-one                  One stationary particle at box center\n";
    cout << "  --ic-one-vel              One moving particle (v=[5,2,1])\n";
    cout << "  --ic-two                  Two stationary particles set to oscillate\n";
    cout << "  --ic-two-pass1            Two particles passing with distance 3.0\n";
    cout << "  --ic-two-pass2            Two particles passing with distance 2.6\n";
    cout << "  --ic-two-pass3            Two heavy particles (type 1) passing\n";
    cout << "  --ic-random               N random particles with specified properties\n\n";
    
    cout << "RANDOM INITIALISATION OPTIONS:\n";
    cout << "  --N arg                   Number of particles to spawn\n";
    cout << "  --percent-type1 arg (=10) Percentage of type 1 particles (heavier)\n\n";
    
    cout << "THERMOSTAT OPTIONS:\n";
    cout << "  --temp arg                Temperature in Kelvin (enables thermostat)\n\n";
    
    cout << "NOTE: Type 0 particles have mass=1.0, Type 1 particles have mass=10.0\n";
    cout << "      The types have different interaction parameters.\n";
    cout << "=================================================================\n";
    
    exit(0);
}

/**
 * @brief Parses and validates command-line arguments
 * 
 * Processes command-line arguments to extract simulation parameters and initial
 * condition specification. Performs validation to ensure all required parameters
 * are provided and combinations are valid.
 * 
 * @param argc    Number of command-line arguments
 * @param argv    Array of command-line argument strings
 * @param config  Map to store parameter name-value pairs
 * @param ic      String to store the selected initial condition
 * 
 * @throws Exits with error message if arguments are invalid or incomplete
 */
void parseArguments(int argc, char* argv[], map<string, string>& config, string& ic) {

    for (int i = 1; i < argc; ++i) {
        if (string(argv[i]) == "--help") {
            showHelp();
        }
    }
    
    // Process Input Arguments
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        
        // Handle initial condition options
        if (arg == "--ic-one" || arg == "--ic-one-vel" || arg == "--ic-two" ||
            arg == "--ic-two-pass1" || arg == "--ic-two-pass2" || arg == "--ic-two-pass3" ||
            arg == "--ic-random") {
            if (!ic.empty()) {
                cerr << "Error: Multiple initial conditions specified! Choose only one.\n";
                exit(EXIT_FAILURE);
            }
            ic = arg;
        }
        // Handle options that require a value
        else if (arg == "--Lx" || arg == "--Ly" || arg == "--Lz" || arg == "--dt" || arg == "--T" ||
                 arg == "--N" || arg == "--percent-type1" || arg == "--temp") {
            if (i + 1 < argc) {
                config[arg] = argv[++i]; // Store the next argument as value
            } else {
                cerr << "Error: " << arg << " requires a value.\n";
                exit(EXIT_FAILURE);
            }
        }
        else {
            cerr << "Unknown option: " << arg << ". Use --help for more info.\n";
            exit(EXIT_FAILURE);
        }
    }
    
    // Validate that only one initial condition is provided
    if (ic.empty()) {
        cerr << "Error: No initial condition (--ic-*) option specified!\n";
        exit(EXIT_FAILURE);
    }
    
    // Validate all mandatory arguments are provided
    vector<string> mandatoryArgs = {"--Lx", "--Ly", "--Lz", "--dt", "--T"};
    for (const auto& arg : mandatoryArgs) {
        if (config.find(arg) == config.end()) {
            cerr << "Error: Missing required argument " << arg << ". Use --help for more info.\n";
            exit(EXIT_FAILURE);
        }
    }
    
    // Validate --ic-random specific requirements
    if (ic == "--ic-random") {
        if (config.find("--N") == config.end()) {
            cerr << "Error: --N is required when using --ic-random.\n";
            exit(EXIT_FAILURE);
        }
        
        if (config.find("--percent-type1") == config.end()) {
            cerr << "Error: --percent-type1 is required when using --ic-random.\n";
            exit(EXIT_FAILURE);
        }
    }
    
}

/**
 * @brief Initialises molecular dynamics simulation with specified initial conditions
 * 
 * Sets up the initial state of the simulation by positioning particles and
 * assigning velocities and masses according to the specified initial condition.
 * For random initialisation, ensures particles are not placed too close to each
 * other to avoid initial instability.
 * 
 * @param ic    Initial condition identifier (e.g., "--ic-random", "--ic-one")
 * @param N     Reference to number of particles, may be set by this function
 * @param Lx    Length of simulation box in x direction (Angstroms)
 * @param Ly    Length of simulation box in y direction (Angstroms)
 * @param Lz    Length of simulation box in z direction (Angstroms)
 * @param r     Array to store particle positions [x1,y1,z1,x2,y2,z2,...], size 3N
 * @param v     Array to store particle velocities [vx1,vy1,vz1,vx2,vy2,vz2,...], size 3N
 * @param mass  Array to store particle masses, size N
 * @param p     Percentage of type 1 particles (as a decimal) for random initialization
 * 
 * @note For random initial conditions, particles are placed with minimum separation R_min = 1.0
 * @note Type 1 particles have mass = 10.0, Type 0 particles have mass = 1.0
 */
void loadInitialCondition(string ic, int& N, double Lx, double Ly, double Lz, double* r, double* v, double* mass, double p) {
    
    srand(time(0));
    double R_min = 1.0;  // Minimum separation distance

    if (ic == "--ic-random"){
        for (int i = 0; i < N; ++i) {
            bool valid_position = false;
            double tempPosition[3];  // Temporary array for storing new position
    
            // Keep trying until a valid position is found
            while (!valid_position) {
                valid_position = true;  // Assume valid until proven otherwise
    
                // Generate a random position in the box
                tempPosition[0] = Lx * ((double)rand() / RAND_MAX);
                tempPosition[1] = Ly * ((double)rand() / RAND_MAX);
                tempPosition[2] = Lz * ((double)rand() / RAND_MAX);
    
                // Check against previously placed particles
                for (int j = 0; j < i; ++j) {
                    double dx = tempPosition[0] - r[j * 3 + 0];
                    double dy = tempPosition[1] - r[j * 3 + 1];
                    double dz = tempPosition[2] - r[j * 3 + 2];
                    double distance = sqrt(dx * dx + dy * dy + dz * dz);
                    if (distance < R_min) {
                        valid_position = false;  // Reject this position
                        break;
                    }
                }
            }
    
            // Assign the valid position to the `r` array
            r[i * 3 + 0] = tempPosition[0];
            r[i * 3 + 1] = tempPosition[1];
            r[i * 3 + 2] = tempPosition[2];
    
        }

        int numType1 = static_cast<int>(N * p);

        for (int i = 0; i < N; ++i) {
            v[i * 3] = ((double)rand() / RAND_MAX) - 0.5;
            v[i * 3 + 1] = ((double)rand() / RAND_MAX) - 0.5;
            v[i * 3 + 2] = ((double)rand() / RAND_MAX) - 0.5;

            // Assign mass based on type
            if (i < numType1) {
                mass[i] = 10.0; // Type 1 (First p% of particles)
            } else {
                mass[i] = 1.0; // Type 0 (Remaining particles)
            }
        }

    }
    
    else if (ic == "--ic-one") {
        N = 1;
        r[0 * 3] = 10; r[0 * 3 + 1] = 10; r[0 * 3 + 2] = 10;
        v[0 * 3] = v[0 * 3 + 1] = v[0 * 3 + 2] = 0;
        mass[0] = 1.0;
    }
    else if (ic == "--ic-one-vel") {
        N = 1;
        r[0 * 3] = 10; r[0 * 3 + 1] = 10; r[0 * 3 + 2] = 10;
        v[0 * 3] = 5.0; v[0 * 3 + 1] = 2.0; v[0 * 3 + 2] = 1.0;
        mass[0] = 1.0;
    }
    else if (ic == "--ic-two") {
        N = 2;
        r[0 * 3] = 8.5; r[0 * 3 + 1] = 10; r[0 * 3 + 2] = 10;
        r[1 * 3] = 11.5; r[1 * 3 + 1] = 10; r[1 * 3 + 2] = 10;
        v[0 * 3] = v[0 * 3 + 1] = v[0 * 3 + 2] = 0;
        v[1 * 3] = v[1 * 3 + 1] = v[1 * 3 + 2] = 0;
        mass[0] = mass[1] = 1.0;
    }
    else if (ic == "--ic-two-pass1") {
        N = 2;
        r[0 * 3] = 8.5; r[0 * 3 + 1] = 11.5; r[0 * 3 + 2] = 10;
        r[1 * 3] = 11.5; r[1 * 3 + 1] = 8.5; r[1 * 3 + 2] = 10;
        v[0 * 3] = 0.5; v[0 * 3 + 1] = v[0 * 3 + 2] = 0;
        v[1 * 3] = -0.5; v[1 * 3 + 1] = v[1 * 3 + 2] = 0;
        mass[0] = mass[1] = 1.0;
    }
    else if (ic == "--ic-two-pass2") {
        N = 2;
        r[0 * 3] = 8.5; r[0 * 3 + 1] = 11.3; r[0 * 3 + 2] = 10;
        r[1 * 3] = 11.5; r[1 * 3 + 1] = 8.7; r[1 * 3 + 2] = 10;
        v[0 * 3] = 0.5; v[0 * 3 + 1] = v[0 * 3 + 2] = 0;
        v[1 * 3] = -0.5; v[1 * 3 + 1] = v[1 * 3 + 2] = 0;
        mass[0] = mass[1] = 1.0;
    }
    else if (ic == "--ic-two-pass3") {
        N = 2;
        r[0 * 3] = 8.5; r[0 * 3 + 1] = 11.3; r[0 * 3 + 2] = 10;
        r[1 * 3] = 11.5; r[1 * 3 + 1] = 8.7; r[1 * 3 + 2] = 10;
        v[0 * 3] = 0.5; v[0 * 3 + 1] = v[0 * 3 + 2] = 0;
        v[1 * 3] = -0.5; v[1 * 3 + 1] = v[1 * 3 + 2] = 0;
        mass[0] = mass[1] = 10.0;  // Type 1 mass
    }
    else {
        cerr << "Error: Unknown initial condition.\n";
        exit(EXIT_FAILURE);
    }
}

/**
 * @brief Determines Lennard-Jones interaction parameters based on particle types
 * 
 * Retrieves the appropriate epsilon and sigma values from predefined interaction
 * matrices based on the types of the two interacting particles.
 * 
 * @param type_i Type of the first particle (0 or 1)
 * @param type_j Type of the second particle (0 or 1)
 * @return LJParams Structure containing epsilon and sigma values for the interaction
 * 
 * @note The interaction matrices define stronger interactions between particles of type 1
 * @note For type 0-0: epsilon=3.0, sigma=1.0
 * @note For type 0-1/1-0: epsilon=15.0, sigma=2.0
 * @note For type 1-1: epsilon=60.0, sigma=3.0
 */
LJParams getInteractionParameters(int type_i, int type_j) {
    // Interaction matrices
    const double epsilon_matrix[2][2] = {
        {3.0, 15.0},
        {15.0, 60.0}
    };

    const double sigma_matrix[2][2] = {
        {1.0, 2.0},
        {2.0, 3.0}
    };

    return {epsilon_matrix[type_i][type_j], sigma_matrix[type_i][type_j]};
}

/**
 * @brief Updates particle positions using the Euler integration method
 * 
 * Advances particle positions based on their current velocities using the 
 * explicit Euler method: r(t+dt) = r(t) + v(t)*dt
 * 
 * @param N   Number of particles in the system
 * @param r   Array of particle positions [x1,y1,z1,x2,y2,z2,...], size 3N
 * @param v   Array of particle velocities [vx1,vy1,vz1,vx2,vy2,vz2,...], size 3N
 * @param dt  Time step size
 * 
 * @note The implementation updates all x coordinates first, then y, then z for better cache efficiency
 */
void updatePosition(int N, double* r, double* v, double dt){
    // Update all x coordinates, then all y, then all z
    for (int j = 0; j < 3; j++) {
        for (int i = 0; i < N; i++) {
            r[i * 3 + j] += v[i * 3 + j] * dt;
        }
    }
}

/**
 * @brief Updates particle velocities using the Euler integration method
 * 
 * Advances particle velocities based on the forces acting on them using the
 * explicit Euler method: v(t+dt) = v(t) + (F(t)/m)*dt
 * 
 * @param N     Number of particles in the system
 * @param v     Array of particle velocities [vx1,vy1,vz1,vx2,vy2,vz2,...], size 3N
 * @param dt    Time step size
 * @param force Array of forces acting on particles [Fx1,Fy1,Fz1,Fx2,Fy2,Fz2,...], size 3N
 * @param mass  Array of particle masses, size N
 * 
 * @note Force is divided by mass to get acceleration (F = ma)
 * @note The implementation updates velocity by component for better cache efficiency
 * @note The negative sign is because force is the negative gradient of potential
 */
void updateVelocity(int N, double* v, double dt, double* force, double* mass){

    // Update velocity by component (cache locality)
    for (int j = 0; j < 3; j++){
        for (int i = 0; i < N; i++){
            v[i * 3 + j] += (-force[i * 3 + j] / mass[i]) * dt;
        }
    }
}

/**
 * @brief Applies reflection boundary conditions to the simulation box
 * 
 * When particles hit the boundaries of the simulation box, this function
 * reflects both their position and velocity to keep them within the box
 * and maintain energy conservation.
 * 
 * @param N   Number of particles in the system
 * @param Lx  Length of simulation box in x direction
 * @param Ly  Length of simulation box in y direction
 * @param Lz  Length of simulation box in z direction
 * @param r   Array of particle positions [x1,y1,z1,x2,y2,z2,...], size 3N
 * @param v   Array of particle velocities [vx1,vy1,vz1,vx2,vy2,vz2,...], size 3N
 * 
 * @note For positions beyond the lower boundary (r < 0), r becomes -r and v becomes |v|
 * @note For positions beyond the upper boundary (r > L), r becomes 2L-r and v becomes -|v|
 */
void reflectionBC(int N, double Lx, double Ly, double Lz, double* r, double* v){

    double L[3] = {Lx, Ly, Lz};

    for (int i = 0; i < N; ++i){
        for (int j = 0; j < 3; ++j){
            int index = i * 3 + j;

            if (r[index] < 0){
                r[index] = -r[index];
                v[index] = fabs(v[index]);
            }
            if (r[index] > L[j]){
                r[index] = 2.0 * L[j] - r[index];
                v[index] = -fabs(v[index]);
            }
        }
    }
}

/**
 * @brief Logs simulation data to CSV files for analysis
 * 
 * Creates and writes to CSV files containing kinetic energy and particle
 * trajectory information throughout the simulation. Files are stored in 
 * a directory named "simResults".
 * 
 * @param N         Number of particles in the system
 * @param r         Array of particle positions [x1,y1,z1,x2,y2,z2,...], size 3N
 * @param v         Array of particle velocities [vx1,vy1,vz1,vx2,vy2,vz2,...], size 3N
 * @param i         Current iteration/time step number
 * @param KE        Current kinetic energy of the system
 * @param exactTime Current simulation time
 * 
 * @note Creates two files: KE_data.csv for kinetic energy, particle_data.csv for trajectories
 * @note For step 0, creates new files with headers; for later steps, appends to existing files
 * @note Particle trajectories are only recorded if N < 2 for performance reasons
 */
void dataLogger(int N, double* r, double* v, int i, double KE, double exactTime){
    // Create output directory if it doesn't exist using C++17 filesystem
    const string outputDir = "../../simResults";
    
    #include <filesystem>
    namespace fs = std::filesystem;
    fs::create_directories(outputDir);
    
    static const string keFile = outputDir + "/KE_data.csv";
    ofstream file;
   
    if (i == 0){
        file.open(keFile, ios::out);
        file << "Time, Kinetic Energy\n";
    }
    else{
        file.open(keFile, ios::app);
    }
    if (!file.is_open()){
        cerr << "Error: Could not open " << keFile << " for writing\n";
        return;
    }
    
    // Write kinetic energy data
    file << fixed << setprecision(5)
         << exactTime << ", "
         << KE << "\n";
    file.close();
    
    if (N <= 2){
        static const string particleFile = outputDir + "/particle_data.csv";
       
        if (i == 0){
            file.open(particleFile, ios::out);
            file << "Time, Particle, x, y, z, vx, vy, vz\n";
        }
        else{
            file.open(particleFile, ios::app);
        }
   
        if (!file.is_open()){
            cerr << "Error: Could not open " << particleFile << " for writing\n";
            return;
        }
   
        // Write particle data
        for (int j = 0; j < N; ++j) {
            file << fixed << setprecision(5)
                 << exactTime << ", "
                 << j << ", "
                 << r[j * 3] << ", " << r[j * 3 + 1] << ", " << r[j * 3 + 2] << ", "
                 << v[j * 3] << ", " << v[j * 3 + 1] << ", " << v[j * 3 + 2] << "\n";
        }
   
        file.close();
    }
}

/**
 * @brief Calculates the total kinetic energy of the system
 * 
 * Computes the sum of kinetic energies for all particles in the system
 * using the formula KE = 0.5 * m * v²
 * 
 * @param N     Number of particles in the system
 * @param mass  Array of particle masses, size N
 * @param v     Array of particle velocities [vx1,vy1,vz1,vx2,vy2,vz2,...], size 3N
 * @param KE    Reference to variable where the calculated kinetic energy will be stored
 * 
 * @note KE is reset to zero before summing to ensure accurate calculation
 * @note For each particle, KE = 0.5 * m * (vx² + vy² + vz²)
 */
void kineticEnergy(int N, double* mass, double* v, double& KE){

    KE = 0.0; // Reset KE to zero before summing

    for (int i = 0; i < N; ++i) {
        double speedSq = v[i * 3] * v[i * 3] 
                       + v[i * 3 + 1] * v[i * 3 + 1] 
                       + v[i * 3 + 2] * v[i * 3 + 2];

        KE += mass[i] * speedSq;  // Accumulate kinetic energy
    }

    KE *= 0.5; // Total Kinetic Energy
}

/**
 * @brief Rescales particle velocities to maintain desired system temperature
 * 
 * Adjusts all particle velocities by a common scaling factor to achieve the
 * desired temperature based on the kinetic energy of the system. Uses the
 * relation between temperature and kinetic energy: T = (2/3kB) * (KE/N)
 * 
 * @param N         Number of particles in the system
 * @param initTemp  Desired temperature to maintain (Kelvin)
 * @param v         Array of particle velocities [vx1,vy1,vz1,vx2,vy2,vz2,...], size 3N
 * @param kb        Boltzmann constant in relevant units
 * @param KE        Current kinetic energy of the system
 * 
 * @note The rescaling factor is computed as λ = sqrt(Tdesired/Tcurrent)
 * @note All velocity components are multiplied by this same factor
 * @note Current temperature is derived from KE using the equipartition theorem
 */
void rescaleTemperature(int N, double initTemp, double* v, double kb, double KE) {
    double currTemp = (2.0 / (3.0 * kb)) * (KE / N);  // Compute current temperature
    double lambda = sqrt(initTemp / currTemp); // Compute scaling factor

    // Scale each velocity component
    for (int i = 0; i < N * 3; ++i) {
        v[i] *= lambda;
    }
}