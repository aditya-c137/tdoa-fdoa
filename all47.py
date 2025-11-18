# import numpy as np

# # ---
# # STEP 1: SCENARIO SETUP (FROM TABLE 1)
# # ---

# # Constants
# c = 299792458.0  # Speed of light (m/s)
# f0 = 70e6          # Carrier frequency (70 MHz)

# # Target position (at the origin)
# u_true = np.array([0.0, 0.0])

# # Initial positions (m)
# s_initial = np.array([
#     [-10000.0, 0.0],
#     [6500.0, 3500.0],
#     [3000.0, 2000.0],
#     [0.0, 8000.0]
# ])

# # Initial velocities (m/s)
# s_velocities = np.array([
#     [80.0, -60.0],
#     [-20.0, 70.0],
#     [100.0, 80.0],
#     [-50.0, -90.0]
# ])

# K = 10              # 10 signal segments
# dt = 0.1            # 0.1s duration for each
# N_STATIONS = 4
# N_DIMS = 2
# N_PAIRS = N_STATIONS - 1 # (L-1) pairs: (2,1), (3,1), (4,1)
# N_MEASUREMENTS = K * N_PAIRS # 10*3 = 30 total measurements of each type

# # Create a 3D array to store all station positions over time
# # Shape: (10 segments, 4 stations, 2 coordinates)
# s_k_paths = np.zeros((K, N_STATIONS, N_DIMS))
# for k in range(K):
#     time_elapsed = k * dt
#     s_k_paths[k, :, :] = s_initial + s_velocities * time_elapsed

# print(f"Scenario Setup:")
# print(f"True Target: {u_true}")
# print(f"Total Measurements per type: {N_MEASUREMENTS}")

# # ---
# # STEP 2: THEORETICAL & MEASUREMENT FUNCTIONS
# # ---

# def calculate_theoretical_r(u_target, s_station, s_ref):
#     """Calculates theoretical distance difference r (in meters) [Eq. 4]"""
#     dist_station = np.linalg.norm(u_target - s_station)
#     dist_ref = np.linalg.norm(u_target - s_ref)
#     return dist_station - dist_ref

# def calculate_theoretical_r_dot(u_target, s_station, v_station, s_ref, v_ref):
#     """Calculates theoretical radial velocity difference r_dot (in m/s) [Eq. 5]"""
#     dist_station = np.linalg.norm(s_station - u_target)
#     vec_station = s_station - u_target
#     radial_vel_station = np.dot(vec_station, v_station) / dist_station
    
#     dist_ref = np.linalg.norm(s_ref - u_target)
#     vec_ref = s_ref - u_target
#     radial_vel_ref = np.dot(vec_ref, v_ref) / dist_ref
#     return radial_vel_station - radial_vel_ref

# def calculate_theoretical_pdoa(u_target, s_station, s_ref, c_light, f_0, initial_phase_error=0.0):
#     """Calculates theoretical PDOA (in radians) [Eq. 3]"""
#     dist_ref = np.linalg.norm(u_target - s_ref)
#     vec_s1_u = s_ref - u_target
#     vec_sl_s1 = s_station - s_ref
    
#     geometric_part = np.dot(vec_sl_s1, vec_s1_u) / dist_ref
#     pdoa = initial_phase_error + (2 * np.pi * f_0 / c_light) * geometric_part
#     return pdoa

# def wrap_phase(phase_array):
#     """Wraps phase values to the [-pi, pi] interval."""
#     # This is a fast, vectorized way to implement the "clock face" logic
#     return np.angle(np.exp(1j * phase_array))

# # ---
# # STEP 3: GENERATE "MESSY" MEASUREMENTS
# # ---

# # Variances from the paper (e.g., [cite: 332, 338, 341])
# # We use the noisy TDOA from our last experiment
# var_r = 100.0     # sigma_t^2 = 100.0 (m^2) -> Noisy TDOA
# var_r_dot = 0.1   # sigma_f^2 = 0.1 (m/s)^2
# var_pdoa = 1e-4   # sigma_p^2 = 10e-4 (rad^2)

# # Standard deviations
# std_r = np.sqrt(var_r)
# std_r_dot = np.sqrt(var_r_dot)
# std_pdoa = np.sqrt(var_pdoa)

# # Create arrays to hold all 30 measurements of each type
# r_true = np.zeros(N_MEASUREMENTS)
# r_dot_true = np.zeros(N_MEASUREMENTS)
# pdoa_true = np.zeros(N_MEASUREMENTS)

# i = 0 # Measurement counter
# for k in range(K):
#     s_ref = s_k_paths[k, 0, :]
#     v_ref = s_velocities[0, :]
#     for l in range(N_PAIRS):
#         station_index = l + 1
#         s_station = s_k_paths[k, station_index, :]
#         v_station = s_velocities[station_index, :]
        
#         r_true[i] = calculate_theoretical_r(u_true, s_station, s_ref)
#         r_dot_true[i] = calculate_theoretical_r_dot(u_true, s_station, v_station, s_ref, v_ref)
#         pdoa_true[i] = calculate_theoretical_pdoa(u_true, s_station, s_ref, c, f0)
#         i += 1

# # 1. Add Gaussian noise
# r_measured = r_true + np.random.normal(0, std_r, r_true.shape)
# r_dot_measured = r_dot_true + np.random.normal(0, std_r_dot, r_dot_true.shape)
# pdoa_with_noise = pdoa_true + np.random.normal(0, std_pdoa, pdoa_true.shape)

# # 2. Wrap the phase (The "messy" part)
# pdoa_measured = wrap_phase(pdoa_with_noise)

# print(f"\nData Generation (Noisy TDOA, var_r = {var_r}):")
# print(f"True PDOA (example): {pdoa_true[0]:.2f} rad")
# print(f"Measured PDOA (wrapped): {pdoa_measured[0]:.2f} rad")

# # ---
# # STEP 4: SOLVER HELPER FUNCTIONS (JACOBIAN, ERROR, COST)
# # ---

# def calculate_jacobian_block(u_guess, s_station, v_station, s_ref, v_ref):
#     """
#     Calculates the (3, 2) Jacobian block for ONE measurement.
#     Returns derivatives for [r, r_dot, pdoa] w.r.t [x, y]
#     """
#     dist_l = np.linalg.norm(u_guess - s_station)
#     vec_u_minus_sl = u_guess - s_station
#     dist_1 = np.linalg.norm(u_guess - s_ref)
#     vec_u_minus_s1 = u_guess - s_ref

#     # 1. grad_r (Derivative of r) [from Eq. 28, w/o 1/c]
#     grad_r = (vec_u_minus_sl / dist_l) - (vec_u_minus_s1 / dist_1)
    
#     # 2. grad_r_dot (Derivative of r_dot) [from Eq. 29, w/o const]
#     term_l1 = -v_station / dist_l
#     term_l2 = np.dot(s_station - u_guess, v_station) * vec_u_minus_sl / (dist_l**3)
#     grad_radial_vel_l = term_l1 + term_l2
    
#     term_11 = -v_ref / dist_1
#     term_12 = np.dot(s_ref - u_guess, v_ref) * vec_u_minus_s1 / (dist_1**3)
#     grad_radial_vel_1 = term_11 + term_12
#     grad_r_dot = grad_radial_vel_l - grad_radial_vel_1

#     # 3. grad_pdoa (Derivative of pdoa) [from Eq. 30]
#     vec_sl_minus_s1 = s_station - s_ref
#     term_p1 = -vec_sl_minus_s1 / dist_1
#     term_p2 = np.dot(vec_sl_minus_s1, s_ref - u_guess) * vec_u_minus_s1 / (dist_1**3)
#     grad_pdoa = (2 * np.pi * f0 / c) * (term_p1 + term_p2)

#     # Stack them: [d(r)/du, d(r_dot)/du, d(pdoa)/du]
#     return np.vstack([grad_r, grad_r_dot, grad_pdoa])

# def calculate_error_vector(u_guess):
#     """Calculates the full error vector Y (90x1)"""
    
#     error_r = np.zeros(N_MEASUREMENTS)
#     error_r_dot = np.zeros(N_MEASUREMENTS)
#     error_pdoa = np.zeros(N_MEASUREMENTS)
    
#     i = 0
#     for k in range(K):
#         s_ref = s_k_paths[k, 0, :]
#         v_ref = s_velocities[0, :]
#         for l in range(N_PAIRS):
#             station_index = l + 1
#             s_station = s_k_paths[k, station_index, :]
#             v_station = s_velocities[station_index, :]
            
#             # 1. Calculate theoretical values for the guess
#             r_guess = calculate_theoretical_r(u_guess, s_station, s_ref)
#             r_dot_guess = calculate_theoretical_r_dot(u_guess, s_station, v_station, s_ref, v_ref)
#             pdoa_guess = calculate_theoretical_pdoa(u_guess, s_station, s_ref, c, f0)

#             # 2. Calculate errors for r and r_dot
#             error_r[i] = r_measured[i] - r_guess
#             error_r_dot[i] = r_dot_measured[i] - r_dot_guess
            
#             # 3. THE "CLOCK FACE" FIX for PDOA [Eq. 39]
#             # Compare "clock time" to "clock time"
#             pdoa_diff_raw = pdoa_measured[i] - wrap_phase(pdoa_guess)
#             # Find the shortest path (e.g., -1 hour, not +11 hours)
#             error_pdoa[i] = wrap_phase(pdoa_diff_raw) 
            
#             i += 1
            
#     # Stack them: [r_errors, r_dot_errors, pdoa_errors]
#     return np.hstack([error_r, error_r_dot, error_pdoa]).reshape(-1, 1)

# def calculate_cost(u_guess, Q_inv_matrix):
#     """Calculates the WLS cost (Y.T @ Q_inv @ Y) for a given guess."""
#     Y = calculate_error_vector(u_guess)
#     cost = Y.T @ Q_inv_matrix @ Y
#     return cost[0, 0] # Return the scalar value

# # ---
# # STEP 5: BUILD WEIGHTING MATRICES
# # ---

# # Q_inv for TDOA/FDOA only (for rough guess)
# weights_r_rough = np.full(N_MEASUREMENTS, 1.0 / var_r)
# weights_r_dot_rough = np.full(N_MEASUREMENTS, 1.0 / var_r_dot)
# weights_pdoa_rough = np.zeros(N_MEASUREMENTS) # PDOA is OFF (zero weight)
# diag_rough = np.hstack([weights_r_rough, weights_r_dot_rough, weights_pdoa_rough])
# Q_inv_tdoa_fdoa = np.diag(diag_rough)

# # Q_inv for FULL solver (for grid search & fine tune)
# weights_r_full = np.full(N_MEASUREMENTS, 1.0 / var_r)
# weights_r_dot_full = np.full(N_MEASUREMENTS, 1.0 / var_r_dot)
# weights_pdoa_full = np.full(N_MEASUREMENTS, 1.0 / var_pdoa) # PDOA is ON
# diag_full = np.hstack([weights_r_full, weights_r_dot_full, weights_pdoa_full])
# Q_inv_full = np.diag(diag_full)

# # ---
# # STEP 6: GRID SEARCH & SOLVER FUNCTIONS
# # ---

# def find_best_guess_on_grid(rough_guess, Q_inv_matrix):
#     """
#     Implements the Grid Search from Section 3.1.
#     Searches around the rough_guess to find the point with the
#     lowest cost (i.e., the correct phase cycle).
#     """
#     print(f"\n--- STEP 2: Ambiguity Resolution (Grid Search) ---")
#     print(f"Searching around 'rough guess': [{rough_guess[0]:.2f}, {rough_guess[1]:.2f}]")
    
#     # Our guess is ~20m off, so we need a search radius > 20m
#     search_radius = 30.0 # meters
#     # The "wavelength" is ~4.3m, so step must be < 2.15m
#     grid_step = 1.0      # meters
    
#     x_range = np.arange(rough_guess[0] - search_radius, rough_guess[0] + search_radius, grid_step)
#     y_range = np.arange(rough_guess[1] - search_radius, rough_guess[1] + search_radius, grid_step)
    
#     min_cost = np.inf
#     best_guess = rough_guess
    
#     total_points = len(x_range) * len(y_range)
#     print(f"Searching {len(x_range)} x {len(y_range)} = {total_points} grid points...")

#     # This is a "brute force" check of the cost function (like Fig 7d)
#     for i, x_guess in enumerate(x_range):
#         for y_guess in y_range:
#             current_guess = np.array([x_guess, y_guess])
#             cost = calculate_cost(current_guess, Q_inv_matrix)
            
#             if cost < min_cost:
#                 min_cost = cost
#                 best_guess = current_guess
        
#         if (i+1) % 10 == 0:
#              print(f"Grid search... {((i+1)/len(x_range)*100):.0f}% complete")

    
#     print(f"Grid Search found new best guess: [{best_guess[0]:.4f}, {best_guess[1]:.4f}]")
#     return best_guess

# def run_solver(initial_guess, Q_inv_matrix, n_iterations=6):
#     """
#     Runs the iterative ML solver.
#     """
#     u_guess = np.array(initial_guess) # Copy the guess
    
#     for i in range(n_iterations):
#         # 1. Build Jacobian (Sensitivity) G (90x2)
#         G_r_list, G_r_dot_list, G_pdoa_list = [], [], []
        
#         i_meas = 0
#         for k in range(K):
#             s_ref = s_k_paths[k, 0, :]
#             v_ref = s_velocities[0, :]
#             for l in range(N_PAIRS):
#                 station_index = l + 1
#                 s_station = s_k_paths[k, station_index, :]
#                 v_station = s_velocities[station_index, :]
                
#                 jacobian_block = calculate_jacobian_block(
#                     u_guess, s_station, v_station, s_ref, v_ref
#                 )
                
#                 G_r_list.append(jacobian_block[0, :])
#                 G_r_dot_list.append(jacobian_block[1, :])
#                 G_pdoa_list.append(jacobian_block[2, :])
#                 i_meas += 1

#         G = np.vstack([np.vstack(G_r_list), 
#                        np.vstack(G_r_dot_list), 
#                        np.vstack(G_pdoa_list)])

#         # 2. Build Error Vector Y (90x1)
#         Y = calculate_error_vector(u_guess)

#         # 3. WLS formula (Eq. 47)
#         G_T_Q_inv = G.T @ Q_inv_matrix
#         term1_inv = np.linalg.inv(G_T_Q_inv @ G)
#         term2 = G_T_Q_inv @ Y
#         delta_u = term1_inv @ term2

#         # 4. Update guess
#         u_guess = u_guess + delta_u.reshape(-1)
#         change = np.linalg.norm(delta_u)
#         print(f"Iter {i+1}: Guess is [{u_guess[0]:.4f}, {u_guess[1]:.4f}], Change was {change:.4f}m")
#         if change < 1e-3: # Stop if we've converged
#             break
            
#     print(f"Solver Final Guess: [{u_guess[0]:.4f}, {u_guess[1]:.4f}]")
#     print(f"Final Error: {np.linalg.norm(u_guess - u_true):.4f} meters")
#     return u_guess

# # ---
# # STEP 7: RUN THE FULL 3-STEP PROCESS
# # ---

# # 1. COARSE: TDOA/FDOA only
# print("\n--- STEP 1: Coarse Localization (TDOA/FDOA) ---")
# rough_guess = run_solver(initial_guess=[500.0, 500.0], Q_inv_matrix=Q_inv_tdoa_fdoa)

# # 2. AMBIGUITY RESOLUTION: Grid Search
# # This finds the correct phase cycle
# grid_search_guess = find_best_guess_on_grid(rough_guess, Q_inv_full)

# # 3. FINE: TDOA/FDOA/PDOA
# # This starts from the *correct* cycle and converges
# print("\n--- STEP 3: Fine Localization (TDOA/FDOA/PDOA) ---")
# final_guess = run_solver(initial_guess=grid_search_guess, Q_inv_matrix=Q_inv_full)

# print("\n--- FINAL COMPARISON ---")
# print(f"True Target:    [{u_true[0]:.4f}, {u_true[1]:.4f}]")
# print(f"Rough Guess (TDOA/FDOA): [{rough_guess[0]:.4f}, {rough_guess[1]:.4f}] (Error: {np.linalg.norm(rough_guess - u_true):.4f}m)")
# print(f"Grid Guess (Found Cycle):[{grid_search_guess[0]:.4f}, {grid_search_guess[1]:.4f}] (Error: {np.linalg.norm(grid_search_guess - u_true):.4f}m)")
# print(f"Final Guess (w/ PDOA):   [{final_guess[0]:.4f}, {final_guess[1]:.4f}] (Error: {np.linalg.norm(final_guess - u_true):.4f}m)")

import numpy as np

# ---
# STEP 1: SCENARIO SETUP (FROM TABLE 1)
# ---

# Constants
c = 299792458.0  # Speed of light (m/s)
f0 = 70e6          # Carrier frequency (70 MHz)

# Target position (at the origin)
u_true = np.array([0.0, 0.0])

# Initial positions (m)
s_initial = np.array([
    [-10000.0, 0.0],
    [6500.0, 3500.0],
    [3000.0, 2000.0],
    [0.0, 8000.0]
])

# Initial velocities (m/s)
s_velocities = np.array([
    [80.0, -60.0],
    [-20.0, 70.0],
    [100.0, 80.0],
    [-50.0, -90.0]
])

K = 10              # 10 signal segments
dt = 0.1            # 0.1s duration for each
N_STATIONS = 4
N_DIMS = 2
N_PAIRS = N_STATIONS - 1 # (L-1) pairs: (2,1), (3,1), (4,1)
N_MEASUREMENTS = K * N_PAIRS # 10*3 = 30 total measurements of each type

# Create a 3D array to store all station positions over time
# Shape: (10 segments, 4 stations, 2 coordinates)
s_k_paths = np.zeros((K, N_STATIONS, N_DIMS))
for k in range(K):
    time_elapsed = k * dt
    s_k_paths[k, :, :] = s_initial + s_velocities * time_elapsed

print(f"Scenario Setup:")
print(f"True Target: {u_true}")
print(f"Total Measurements per type: {N_MEASUREMENTS}")

# ---
# STEP 2: THEORETICAL & MEASUREMENT FUNCTIONS
# ---

def calculate_theoretical_r(u_target, s_station, s_ref):
    """Calculates theoretical distance difference r (in meters) [Eq. 4]"""
    dist_station = np.linalg.norm(u_target - s_station)
    dist_ref = np.linalg.norm(u_target - s_ref)
    return dist_station - dist_ref

def calculate_theoretical_r_dot(u_target, s_station, v_station, s_ref, v_ref):
    """Calculates theoretical radial velocity difference r_dot (in m/s) [Eq. 5]"""
    dist_station = np.linalg.norm(s_station - u_target)
    vec_station = s_station - u_target
    radial_vel_station = np.dot(vec_station, v_station) / dist_station
    
    dist_ref = np.linalg.norm(s_ref - u_target)
    vec_ref = s_ref - u_target
    radial_vel_ref = np.dot(vec_ref, v_ref) / dist_ref
    return radial_vel_station - radial_vel_ref

def calculate_theoretical_pdoa(u_target, s_station, s_ref, c_light, f_0, initial_phase_error=0.0):
    """Calculates theoretical PDOA (in radians) [Eq. 3]"""
    dist_ref = np.linalg.norm(u_target - s_ref)
    vec_s1_u = s_ref - u_target
    vec_sl_s1 = s_station - s_ref
    
    geometric_part = np.dot(vec_sl_s1, vec_s1_u) / dist_ref
    pdoa = initial_phase_error + (2 * np.pi * f_0 / c_light) * geometric_part
    return pdoa

def wrap_phase(phase_array):
    """Wraps phase values to the [-pi, pi] interval."""
    # This is a fast, vectorized way to implement the "clock face" logic
    return np.angle(np.exp(1j * phase_array))

# ---
# STEP 3: GENERATE "MESSY" MEASUREMENTS
# ---

# Variances from the paper (e.g., [cite: 332, 338, 341])
# We use the noisy TDOA from our last experiment
var_r = 1.0     # sigma_t^2 = 100.0 (m^2) -> Noisy TDOA
var_r_dot = 0.1   # sigma_f^2 = 0.1 (m/s)^2
# var_r_dot = 0.5   # sigma_f^2 = 0.1 (m/s)^2
var_pdoa = 1e-4   # sigma_p^2 = 10e-4 (rad^2)

# Standard deviations
std_r = np.sqrt(var_r)
std_r_dot = np.sqrt(var_r_dot)
std_pdoa = np.sqrt(var_pdoa)

# Create arrays to hold all 30 measurements of each type
r_true = np.zeros(N_MEASUREMENTS)
r_dot_true = np.zeros(N_MEASUREMENTS)
pdoa_true = np.zeros(N_MEASUREMENTS)

i = 0 # Measurement counter
for k in range(K):
    s_ref = s_k_paths[k, 0, :]
    v_ref = s_velocities[0, :]
    for l in range(N_PAIRS):
        station_index = l + 1
        s_station = s_k_paths[k, station_index, :]
        v_station = s_velocities[station_index, :]
        
        r_true[i] = calculate_theoretical_r(u_true, s_station, s_ref)
        r_dot_true[i] = calculate_theoretical_r_dot(u_true, s_station, v_station, s_ref, v_ref)
        pdoa_true[i] = calculate_theoretical_pdoa(u_true, s_station, s_ref, c, f0)
        i += 1

# 1. Add Gaussian noise
r_measured = r_true + np.random.normal(0, std_r, r_true.shape)
r_dot_measured = r_dot_true + np.random.normal(0, std_r_dot, r_dot_true.shape)
pdoa_with_noise = pdoa_true + np.random.normal(0, std_pdoa, pdoa_true.shape)

# 2. Wrap the phase (The "messy" part)
pdoa_measured = wrap_phase(pdoa_with_noise)

print(f"\nData Generation (Noisy TDOA, var_r = {var_r}):")
print(f"True PDOA (example): {pdoa_true[0]:.2f} rad")
print(f"Measured PDOA (wrapped): {pdoa_measured[0]:.2f} rad")

# ---
# STEP 4: SOLVER HELPER FUNCTIONS (JACOBIAN, ERROR, COST)
# ---

def calculate_jacobian_block(u_guess, s_station, v_station, s_ref, v_ref):
    """
    Calculates the (3, 2) Jacobian block for ONE measurement.
    Returns derivatives for [r, r_dot, pdoa] w.r.t [x, y]
    """
    dist_l = np.linalg.norm(u_guess - s_station)
    vec_u_minus_sl = u_guess - s_station
    dist_1 = np.linalg.norm(u_guess - s_ref)
    vec_u_minus_s1 = u_guess - s_ref

    # 1. grad_r (Derivative of r) [from Eq. 28, w/o 1/c]
    grad_r = (vec_u_minus_sl / dist_l) - (vec_u_minus_s1 / dist_1)
    
    # 2. grad_r_dot (Derivative of r_dot) [from Eq. 29, w/o const]
    term_l1 = -v_station / dist_l
    term_l2 = np.dot(s_station - u_guess, v_station) * vec_u_minus_sl / (dist_l**3)
    grad_radial_vel_l = term_l1 + term_l2
    
    term_11 = -v_ref / dist_1
    term_12 = np.dot(s_ref - u_guess, v_ref) * vec_u_minus_s1 / (dist_1**3)
    grad_radial_vel_1 = term_11 + term_12
    grad_r_dot = grad_radial_vel_l - grad_radial_vel_1

    # 3. grad_pdoa (Derivative of pdoa) [from Eq. 30]
    vec_sl_minus_s1 = s_station - s_ref
    term_p1 = -vec_sl_minus_s1 / dist_1
    term_p2 = np.dot(vec_sl_minus_s1, s_ref - u_guess) * vec_u_minus_s1 / (dist_1**3)
    grad_pdoa = (2 * np.pi * f0 / c) * (term_p1 + term_p2)

    # Stack them: [d(r)/du, d(r_dot)/du, d(pdoa)/du]
    return np.vstack([grad_r, grad_r_dot, grad_pdoa])

def calculate_error_vector(u_guess):
    """Calculates the full error vector Y (90x1)"""
    
    error_r = np.zeros(N_MEASUREMENTS)
    error_r_dot = np.zeros(N_MEASUREMENTS)
    error_pdoa = np.zeros(N_MEASUREMENTS)
    
    i = 0
    for k in range(K):
        s_ref = s_k_paths[k, 0, :]
        v_ref = s_velocities[0, :]
        for l in range(N_PAIRS):
            station_index = l + 1
            s_station = s_k_paths[k, station_index, :]
            v_station = s_velocities[station_index, :]
            
            # 1. Calculate theoretical values for the guess
            r_guess = calculate_theoretical_r(u_guess, s_station, s_ref)
            r_dot_guess = calculate_theoretical_r_dot(u_guess, s_station, v_station, s_ref, v_ref)
            pdoa_guess = calculate_theoretical_pdoa(u_guess, s_station, s_ref, c, f0)

            # 2. Calculate errors for r and r_dot
            error_r[i] = r_measured[i] - r_guess
            error_r_dot[i] = r_dot_measured[i] - r_dot_guess
            
            # 3. THE "CLOCK FACE" FIX for PDOA [Eq. 39]
            # Compare "clock time" to "clock time"
            pdoa_diff_raw = pdoa_measured[i] - wrap_phase(pdoa_guess)
            # Find the shortest path (e.g., -1 hour, not +11 hours)
            error_pdoa[i] = wrap_phase(pdoa_diff_raw) 
            
            i += 1
            
    # Stack them: [r_errors, r_dot_errors, pdoa_errors]
    return np.hstack([error_r, error_r_dot, error_pdoa]).reshape(-1, 1)

def calculate_cost(u_guess, Q_inv_matrix):
    """Calculates the WLS cost (Y.T @ Q_inv @ Y) for a given guess."""
    Y = calculate_error_vector(u_guess)
    cost = Y.T @ Q_inv_matrix @ Y
    return cost[0, 0] # Return the scalar value

# ---
# STEP 5: BUILD WEIGHTING MATRICES
# ---

# Q_inv for TDOA/FDOA only (for rough guess)
weights_r_rough = np.full(N_MEASUREMENTS, 1.0 / var_r)
weights_r_dot_rough = np.full(N_MEASUREMENTS, 1.0 / var_r_dot)
weights_pdoa_rough = np.zeros(N_MEASUREMENTS) # PDOA is OFF (zero weight)
diag_rough = np.hstack([weights_r_rough, weights_r_dot_rough, weights_pdoa_rough])
Q_inv_tdoa_fdoa = np.diag(diag_rough)

# Q_inv for FULL solver (for grid search & fine tune)
weights_r_full = np.full(N_MEASUREMENTS, 1.0 / var_r)
weights_r_dot_full = np.full(N_MEASUREMENTS, 1.0 / var_r_dot)
weights_pdoa_full = np.full(N_MEASUREMENTS, 1.0 / var_pdoa) # PDOA is ON
diag_full = np.hstack([weights_r_full, weights_r_dot_full, weights_pdoa_full])
Q_inv_full = np.diag(diag_full)

# ---
# STEP 6: GRID SEARCH & SOLVER FUNCTIONS
# ---

def find_best_guess_on_grid(rough_guess, Q_inv_matrix):
    """
    Implements the Grid Search from Section 3.1.
    Searches around the rough_guess to find the point with the
    lowest cost (i.e., the correct phase cycle).
    """
    print(f"\n--- STEP 2: Ambiguity Resolution (Grid Search) ---")
    print(f"Searching around 'rough guess': [{rough_guess[0]:.2f}, {rough_guess[1]:.2f}]")
    
    # Our guess is ~20m off, so we need a search radius > 20m
    search_radius = 40.0 # meters <--- BUMP THIS FROM 30.0 to 40.0
    # The "wavelength" is ~4.3m, so step must be < 2.15m
    grid_step = 1.0      # meters
    
    x_range = np.arange(rough_guess[0] - search_radius, rough_guess[0] + search_radius, grid_step)
    y_range = np.arange(rough_guess[1] - search_radius, rough_guess[1] + search_radius, grid_step)
    
    min_cost = np.inf
    best_guess = rough_guess
    
    total_points = len(x_range) * len(y_range)
    print(f"Searching {len(x_range)} x {len(y_range)} = {total_points} grid points...")

    # This is a "brute force" check of the cost function (like Fig 7d)
    for i, x_guess in enumerate(x_range):
        for y_guess in y_range:
            current_guess = np.array([x_guess, y_guess])
            cost = calculate_cost(current_guess, Q_inv_matrix)
            
            if cost < min_cost:
                min_cost = cost
                best_guess = current_guess
        
        if (i+1) % 10 == 0:
             print(f"Grid search... {((i+1)/len(x_range)*100):.0f}% complete")

    
    print(f"Grid Search found new best guess: [{best_guess[0]:.4f}, {best_guess[1]:.4f}]")
    return best_guess

def run_solver(initial_guess, Q_inv_matrix, n_iterations=6):
    """
    Runs the iterative ML solver.
    """
    u_guess = np.array(initial_guess) # Copy the guess
    
    for i in range(n_iterations):
        # 1. Build Jacobian (Sensitivity) G (90x2)
        G_r_list, G_r_dot_list, G_pdoa_list = [], [], []
        
        i_meas = 0
        for k in range(K):
            s_ref = s_k_paths[k, 0, :]
            v_ref = s_velocities[0, :]
            for l in range(N_PAIRS):
                station_index = l + 1
                s_station = s_k_paths[k, station_index, :]
                v_station = s_velocities[station_index, :]
                
                jacobian_block = calculate_jacobian_block(
                    u_guess, s_station, v_station, s_ref, v_ref
                )
                
                G_r_list.append(jacobian_block[0, :])
                G_r_dot_list.append(jacobian_block[1, :])
                G_pdoa_list.append(jacobian_block[2, :])
                i_meas += 1

        G = np.vstack([np.vstack(G_r_list), 
                       np.vstack(G_r_dot_list), 
                       np.vstack(G_pdoa_list)])

        # 2. Build Error Vector Y (90x1)
        Y = calculate_error_vector(u_guess)

        # 3. WLS formula (Eq. 47)
        G_T_Q_inv = G.T @ Q_inv_matrix
        term1_inv = np.linalg.inv(G_T_Q_inv @ G)
        term2 = G_T_Q_inv @ Y
        delta_u = term1_inv @ term2

        # 4. Update guess
        u_guess = u_guess + delta_u.reshape(-1)
        change = np.linalg.norm(delta_u)
        print(f"Iter {i+1}: Guess is [{u_guess[0]:.4f}, {u_guess[1]:.4f}], Change was {change:.4f}m")
        if change < 1e-3: # Stop if we've converged
            break
            
    print(f"Solver Final Guess: [{u_guess[0]:.4f}, {u_guess[1]:.4f}]")
    print(f"Final Error: {np.linalg.norm(u_guess - u_true):.4f} meters")
    return u_guess

# ---
# STEP 7: RUN THE FULL 3-STEP PROCESS
# ---

# 1. COARSE: TDOA/FDOA only
print("\n--- STEP 1: Coarse Localization (TDOA/FDOA) ---")
rough_guess = run_solver(initial_guess=[500.0, 500.0], Q_inv_matrix=Q_inv_tdoa_fdoa)

# 2. AMBIGUITY RESOLUTION: Grid Search
# This finds the correct phase cycle
grid_search_guess = find_best_guess_on_grid(rough_guess, Q_inv_full)

# 3. FINE: TDOA/FDOA/PDOA
# This starts from the *correct* cycle and converges
print("\n--- STEP 3: Fine Localization (TDOA/FDOA/PDOA) ---")
final_guess = run_solver(initial_guess=grid_search_guess, Q_inv_matrix=Q_inv_full)

print("\n--- FINAL COMPARISON ---")
print(f"True Target:    [{u_true[0]:.4f}, {u_true[1]:.4f}]")
print(f"Rough Guess (TDOA/FDOA): [{rough_guess[0]:.4f}, {rough_guess[1]:.4f}] (Error: {np.linalg.norm(rough_guess - u_true):.4f}m)")
print(f"Grid Guess (Found Cycle):[{grid_search_guess[0]:.4f}, {grid_search_guess[1]:.4f}] (Error: {np.linalg.norm(grid_search_guess - u_true):.4f}m)")
print(f"Final Guess (w/ PDOA):   [{final_guess[0]:.4f}, {final_guess[1]:.4f}] (Error: {np.linalg.norm(final_guess - u_true):.4f}m)")