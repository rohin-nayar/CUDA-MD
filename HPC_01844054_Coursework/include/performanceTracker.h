/**
 * @file PerformanceTracker.h
 * @brief A utility class for tracking and reporting performance metrics in molecular dynamics simulations
 */

 #ifndef PERFORMANCE_TRACKER_H
 #define PERFORMANCE_TRACKER_H
 
 #include <chrono>
 #include <string>
 #include <map>
 #include <iostream>
 #include <iomanip>
 
 /**
  * @class PerformanceTracker
  * @brief Tracks execution time of different operations in molecular dynamics simulations
  *
  * This class provides functionality to measure and report the execution time of
  * various operations in a molecular dynamics simulation. It can track both the
  * overall simulation time and the time spent in specific operation categories.
  */
 class PerformanceTracker {
 public:
     /**
      * @brief Categories of operations that can be timed
      *
      * Enumeration of different operation types in a molecular dynamics simulation
      * that can be individually timed and reported.
      */
     enum class Category {
         Force,              ///< Lennard-Jones force calculation
         Velocity,           ///< Velocity update operations
         Position,           ///< Position update operations
         BoundaryCondition,  ///< Periodic boundary condition application
         KineticEnergy,      ///< Kinetic energy calculation
         TemperatureScaling, ///< Temperature scaling/thermostat operations
         DataLogging,        ///< Writing data to files or other logging
         Initialization,     ///< System initialization
         Other               ///< Miscellaneous operations
     };
 
 private:
     /// Overall simulation timing points
     std::chrono::high_resolution_clock::time_point simulationStartTime;
     std::chrono::high_resolution_clock::time_point simulationEndTime;
     
     /// Storage for cumulative time spent in each category
     std::map<Category, double> timings;
     
     /// Timing for current operation
     std::chrono::high_resolution_clock::time_point currentOperationStart;
     bool isTimingOperation;  ///< Flag to track if an operation is currently being timed
     
     /**
      * @brief Converts a Category enum to its string representation
      *
      * @param category The Category enum to convert
      * @return std::string Human-readable description of the category
      */
     std::string categoryToString(Category category) const {
         switch (category) {
             case Category::Force: return "LJ Force calculation";
             case Category::Velocity: return "Velocity updates";
             case Category::Position: return "Position updates";
             case Category::BoundaryCondition: return "Boundary conditions";
             case Category::KineticEnergy: return "Kinetic Energy calculations";
             case Category::TemperatureScaling: return "Temperature scaling";
             case Category::DataLogging: return "Data logging";
             case Category::Initialization: return "Initialisation";
             case Category::Other: return "Other operations";
             default: return "Unknown operation";
         }
     }
 
 public:
     /**
      * @brief Default constructor
      *
      * Initializes all timing categories to zero and sets the timing state to inactive.
      */
     PerformanceTracker() : isTimingOperation(false) {
         // Initialize all timings to zero
         for (int i = 0; i < static_cast<int>(Category::Other) + 1; ++i) {
             timings[static_cast<Category>(i)] = 0.0;
         }
     }
     
     /**
      * @brief Starts timing the entire simulation
      *
      * Records the start time for the overall simulation. This should be called
      * once at the beginning of the simulation.
      */
     void startSimulation() {
         simulationStartTime = std::chrono::high_resolution_clock::now();
     }
     
     /**
      * @brief Ends timing the entire simulation
      *
      * Records the end time for the overall simulation. This should be called
      * once at the end of the simulation.
      */
     void endSimulation() {
         simulationEndTime = std::chrono::high_resolution_clock::now();
     }
     
     /**
      * @brief Starts timing a specific operation
      *
      * Begins tracking the execution time of an operation. Must be followed by
      * a call to endOperation() to record the elapsed time.
      *
      * @warning Issues a warning if called while already timing an operation
      */
     void startOperation() {
         if (isTimingOperation) {
             std::cerr << "Warning: Starting a new operation timing without ending the previous one\n";
         }
         currentOperationStart = std::chrono::high_resolution_clock::now();
         isTimingOperation = true;
     }
     
     /**
      * @brief Ends timing a specific operation and records its duration
      *
      * Stops timing the current operation and adds the elapsed time to the
      * cumulative total for the specified category.
      *
      * @param category The Category to which the elapsed time should be attributed
      * @warning Issues a warning if called without a matching startOperation() call
      */
     void endOperation(Category category) {
         if (!isTimingOperation) {
             std::cerr << "Warning: Ending an operation timing without starting one\n";
             return;
         }
         
         auto end = std::chrono::high_resolution_clock::now();
         double duration = std::chrono::duration_cast<std::chrono::microseconds>(
             end - currentOperationStart).count() / 1000000.0;
         
         timings[category] += duration;
         isTimingOperation = false;
     }
     
     /**
      * @brief Directly records a pre-measured duration for an operation
      *
      * Adds a pre-calculated time to the cumulative total for a category.
      * Useful when timing is done externally or when integrating with other timing mechanisms.
      *
      * @param category The Category to which the time should be attributed
      * @param seconds The duration in seconds to record
      */
     void recordTime(Category category, double seconds) {
         timings[category] += seconds;
     }
     
     /**
      * @brief Gets the total simulation time
      *
      * Calculates the total elapsed time for the entire simulation.
      * If endSimulation() hasn't been called, calculates the time up to now.
      *
      * @return double The total simulation time in seconds
      */
     double getTotalSimulationTime() const {
         if (simulationEndTime <= simulationStartTime) {
             // If endSimulation wasn't called, calculate current elapsed time
             auto now = std::chrono::high_resolution_clock::now();
             return std::chrono::duration_cast<std::chrono::microseconds>(
                 now - simulationStartTime).count() / 1000000.0;
         }
         
         return std::chrono::duration_cast<std::chrono::microseconds>(
             simulationEndTime - simulationStartTime).count() / 1000000.0;
     }
     
     /**
      * @brief Gets the time spent on a specific category
      *
      * Retrieves the cumulative time recorded for a specific operation category.
      *
      * @param category The Category to query
      * @return double The time in seconds spent on the specified category
      */
     double getTimeForCategory(Category category) const {
         auto it = timings.find(category);
         if (it != timings.end()) {
             return it->second;
         }
         return 0.0;
     }
     
     /**
      * @brief Calculates time spent on unmeasured operations
      *
      * Determines the difference between the total simulation time and the
      * sum of all explicitly measured categories. This represents overhead
      * and operations not explicitly timed.
      *
      * @return double The time in seconds spent on unmeasured operations
      */
     double calculateOtherTime() const {
         double totalMeasured = 0.0;
         for (const auto& pair : timings) {
             if (pair.first != Category::Other) {
                 totalMeasured += pair.second;
             }
         }
         
         double totalTime = getTotalSimulationTime();
         return totalTime - totalMeasured;
     }
     
     /**
      * @brief Prints a formatted performance report to standard output
      *
      * Generates and displays a detailed breakdown of time spent in each
      * operation category, including percentages of the total execution time.
      *
      * @param includeTempScaling Whether to include temperature scaling in the report
      *                          (set to false if temperature scaling was not used)
      */
     void printReport(bool includeTempScaling = false) const {
         const std::string DASH_LINE = "------------------------------------------------------------";
         double totalTime = getTotalSimulationTime();
         
         std::cout << DASH_LINE << std::endl;
         std::cout << "Performance Timing Results:" << std::endl;
         std::cout << DASH_LINE << std::endl;
         
         // Print CPU/GPU information first
         #ifdef CUDA_ENABLED
         std::cout << "Using CUDA GPU acceleration for force calculations" << std::endl;
         #else
         std::cout << "Using CPU for force calculations (CUDA disabled)" << std::endl;
         #endif
         
         // Print column headers
         std::cout << std::left << std::setw(32) << "Operation"
                   << std::right << std::setw(12) << "Time (s)"
                   << std::right << std::setw(16) << "Percentage" << std::endl;
         std::cout << DASH_LINE << std::endl;
         
         // Print each timing category
         for (const auto& pair : timings) {
             // Skip temperature scaling if not used
             if (pair.first == Category::TemperatureScaling && !includeTempScaling) {
                 continue;
             }
             
             // Skip "Other" category as we'll calculate it separately
             if (pair.first == Category::Other) {
                 continue;
             }
             
             double percentage = (pair.second / totalTime) * 100.0;
             
             // Format the percentage with 1 decimal place
             std::stringstream percentageStr;
             percentageStr << std::fixed << std::setprecision(1) << percentage << "%";
             
             std::cout << std::left << std::setw(32) << categoryToString(pair.first) + ":"
                      << std::right << std::setprecision(5) << std::setw(11) << pair.second
                      << std::right << std::setw(15) << "(" + percentageStr.str() + ")"
                      << std::endl;
         }
         
         // Calculate and print "Other" time
         double otherTime = calculateOtherTime();
         double otherPercentage = (otherTime / totalTime) * 100.0;
         
         // Format the other percentage with 1 decimal place
         std::stringstream otherPercentageStr;
         otherPercentageStr << std::fixed << std::setprecision(1) << otherPercentage << "%";
         
         std::cout << std::left << std::setw(32) << "Other operations:"
                  << std::right << std::setprecision(5) << std::setw(11) << otherTime
                  << std::right << std::setw(15) << "(" + otherPercentageStr.str() + ")"
                  << std::endl;
         
         // Add a separator line before the total time
         std::cout << DASH_LINE << std::endl;
         
         // Print total time at the bottom
         std::cout << std::fixed << std::setprecision(5);
         std::cout << std::left << std::setw(32) << "Total simulation time:"
                   << std::right << std::setw(11) << totalTime << " seconds" << std::endl;
                   
         std::cout << DASH_LINE << std::endl;
     }
 };
 
 #endif // PERFORMANCE_TRACKER_H