import numpy as np

def gridSearch(sLoc, tdoaMeasured, fdoaMeasured, f0, c):
    best_u = None
    min_error = float('inf')
    
    # X and Y: -20km to 20km, Z: 0 to 3km
    x_range = np.arange(-40000, 40000, 2000)
    y_range = np.arange(-40000, 40000, 2000)
    z_range = np.arange(0, 3000, 500)

    scale_tdoa = c
    scale_fdoa = c / (2 * np.pi * f0)
    
    u_dot_search = np.array([0.0, 0.0, 0.0])

    for x in x_range:
        for y in y_range:
            for z in z_range:
                u_try = np.array([x, y, z])
                
                dists = np.linalg.norm(u_try - sLoc, axis=1)
                tdoa_calc = (1/c) * (dists[1:4] - dists[0])
                fdoa_calc = np.zeros(3)
                
                tdoa_err = scale_tdoa * (tdoaMeasured - tdoa_calc)
                fdoa_err = scale_fdoa * (fdoaMeasured - fdoa_calc)
                total_cost = np.linalg.norm(np.concatenate((tdoa_err, fdoa_err)))
                
                # Keep the best one
                if total_cost < min_error:
                    min_error = total_cost
                    best_u = u_try
                    
    return best_u

c = 299792458.0
#70 MHz
f0 = 75e6
NUM_STEPS = 100 #number of time steps to simulate
scale_tdoa = c 
scale_fdoa = c / (2 * np.pi * f0)

# station positions (meters)
sLoc = np.array([
    [-5000.0, 0.0, 125.0],
    [6490.0, 3500.0, 110.0],
    [3000.0, 2000.0, 120.0],
    [-170.0 , 1900.0, 2000.0]
])

# uGuess = np.mean(sLoc, axis=0)
# uDotGuess = np.array([[0.0,0.0,0.0]])

# print(f"Initial Position Guess: {uGuess}")
# print(f"Initial Velocity Guess: {uDotGuess}\n")

# uTrueInitial = np.array([[500.0, 700.0, 150.0]])
uTrueInitial = np.array([60000.0, 40000.0, 20000.0])

uDotTrue = np.array([[30.0, -10.0, 0.0]])
#timestep
deltaT = 0.1 #second

uTrue = uTrueInitial

fdoaMeasured = None

# uGuess = uTrueInitial + np.array([1000.0, 1700.0, 200.0])
uTrue = uTrueInitial
allDistances = np.linalg.norm(uTrue - sLoc, axis=1)
tdoaMsg = (1/c) * (allDistances[1:4] - allDistances[0])
targetVectors = sLoc - uTrue
dotProd = np.sum(targetVectors * uDotTrue, axis=1)
fdoaMsg = (2*np.pi*f0/c)*(dotProd[1:4]/allDistances[1:4] - dotProd[0]/allDistances[0])

# RUN THE SEARCH
print("Running Grid Search...")
uGuess = gridSearch(sLoc, tdoaMsg, fdoaMsg, f0, c)
# uDotGuess = np.array([0.0, 0.0, 0.0]) # Still assume 0 velocity start
uDotGuess = np.array([0.1, 0.1, 0.1])

print(f"Grid Search Found: {uGuess}")
uEst = uGuess
uDotEst = uDotGuess

J = np.zeros((6,6))

for k in range(NUM_STEPS):
    uTrue = uTrue + (uDotTrue * deltaT)

    allDistances = np.linalg.norm(uTrue - sLoc, axis=1)

    tdoaMeasured = 1/c*(allDistances[1:4] - allDistances[0])
    #add noise
    tdoaMeasured = tdoaMeasured + np.random.normal(0, 10*10**-9) #100ns

    targetVectors = sLoc - uTrue

    dotProd = np.sum(targetVectors * uDotTrue, axis=1)

    fdoaMeasured = (2*np.pi*f0/c)*(dotProd[1:4]/allDistances[1:4] - dotProd[0]/allDistances[0])
    #add noise
    fdoaMeasured = fdoaMeasured + np.random.normal(0, 1*6.283) #5 Hz * 6.283 = Rads/sec

    if k > 0:
        uEst = uEst + uDotEst * deltaT
    
    for iter in range(50):
        allEstDist = np.linalg.norm(uEst - sLoc, axis=1)
        tdoaCalc = 1/c*(allEstDist[1:4] - allEstDist[0])
        targetEstVectors = sLoc - uEst
        dotEstProd = np.sum(targetEstVectors * uDotEst, axis=1)
        fdoaCalc = (2*np.pi*f0/c)*(dotEstProd[1:4]/allEstDist[1:4] - dotEstProd[0]/allEstDist[0])
        
        errorVec = np.concatenate((scale_tdoa * (tdoaMeasured - tdoaCalc), scale_fdoa * (fdoaMeasured - fdoaCalc)))

        dists = allEstDist[1:4, None] # Shape becomes (3, 1)
        dist0 = allEstDist[0]
        # TDOA wrt position
        J[0:3, 0:3] = (1/c)*(-targetEstVectors[1:4]/dists + targetEstVectors[0]/dist0)
        # TDOA wrt speed
        J[0:3, 3:6] = np.zeros((3,3))
        # FDOA wrt position
        term1_i = -uDotEst / dists
        term1_0 = -uDotEst / dist0
        term2_i = (targetEstVectors[1:4] * dotEstProd[1:4, None]) / (dists**3)
        term2_0 = (targetEstVectors[0] * dotEstProd[0]) / (dist0**3)
        J[3:6, 0:3] = (2*np.pi*f0/c) * ((term1_i + term2_i) - (term1_0 + term2_0))
        # FDOA wrt speed
        J[3:6, 3:6] = (2*np.pi*f0/c)*(targetEstVectors[1:4]/allEstDist[1:4, None] - targetEstVectors[0]/allEstDist[0])

        # scale jacobian
        J[0:3, :] = J[0:3, :] * scale_tdoa
        J[3:6, :] = J[3:6, :] * scale_fdoa

        delta = np.linalg.pinv(J) @ errorVec

        uEst = uEst + delta[0:3]
        uDotEst = uDotEst + delta[3:6]
    
    # Track performance
    pos_error = np.linalg.norm(uTrue - uEst)
    if k % 10 == 0:
        print(f"Step {k}: Pos Error = {pos_error:.4f} m; Update magnitude = {np.linalg.norm(delta)}")
