# Arda Çeker 110200131 - 2026/06/07
# Istanbul Technical University - Faculty of Aeronautics and Astronautics - Astronautical Engineering
# Introduction to Optimal Control - 2026 Spring - Term Project

import numpy as np
import matplotlib.pyplot as plt
import os
import time
from scipy.integrate import solve_bvp
from math import sin, cos, atan2, sqrt, radians, degrees
from dataclasses import dataclass, field

# Predefined functions

def sind(x): # sin function in degrees
    return sin(radians(x))

def cosd(x): # cos function in degrees
    return cos(radians(x))

def atan2d(y, x): # inverse tan function in degrees
    return degrees(atan2(y, x))

def wrap180(angle): # Normalize angle between +/-180
    while angle > 180.0:
        angle -= 360.0
    while angle <= -180.0:
        angle += 360.0
    return angle

def wrap360(angle):  # Normalize angle between 0/360
    return angle % 360.0

# Data Classes

@dataclass
class AircraftParameters: # Aircraft coefficients and constants defined in the assignments
    C_f: list[float]
    C_T: list[float]
    C_d0: float
    k: float
    S: float
    C_Wx: list[float]
    C_Wy: list[float]
    rho_0: float = 1.225  # Air density @h=0 [kg/m3]
    g_0: float = 9.80665 # Gravitational acceleration [m/s2]
    R_E: float = 6.3781366e6 # Radius of Earth [m]

@dataclass
class Flight: # Initial and destination flight conditions
    lambda_0: float
    phi_0: float
    h_0: float
    v_0: float
    psi_0: float
    m_0: float
    lambda_d: float
    phi_d: float
    h_d: float

    lambda_final: float = None
    phi_final: float = None
    h_final: float = None

@dataclass
class State: # Aircraft six states
    x: float
    y: float
    h: float
    v: float
    psi: float
    m: float

@dataclass
class Control: # Aircraft three control inputs
    gamma: float
    mu: float
    delta: float

@dataclass
class PIDController: # PID controller parameters / PID used for preliminary simulation, not a must for assignment
    Kp: float # Proportional gain
    Ki: float = 0.0 # Integral gain
    Kd: float = 0.0 # Derivative gain
    out_min: float = -1e9 # Output saturation limits
    out_max: float = 1e9 # Output saturation limits
    integral_min: float = -1e9 # Limits on the integral term
    integral_max: float = 1e9 # Limits on the integral term
    integral: float = 0.0
    prev_error: float = 0.0
    initialized: bool = False

    def update(self, error, dt):
        # Integral term with anti wind up 
        self.integral += error * dt
        self.integral = min(max(self.integral, self.integral_min), self.integral_max)

        # Derivative term
        if self.initialized:
            derivative = (error - self.prev_error) / dt
        else:
            derivative = 0.0
            self.initialized = True
        self.prev_error = error

        output = self.Kp * error + self.Ki * self.integral + self.Kd * derivative # PID tuning
        return min(max(output, self.out_min), self.out_max)

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0
        self.initialized = False

@dataclass
class Results: # Results for printing and plotting
    lambda_final: float = None
    phi_final: float = None
    h_final: float = None
    x_final: float = None
    y_final: float = None
    time: float = None
    total_fuel: float = None
    fuel_history: list = field(default_factory=list)
    cost_history: list = field(default_factory=list)
    time_history: list = field(default_factory=list)
    lambda_history: list = field(default_factory=list)
    phi_history: list = field(default_factory=list)
    h_history: list = field(default_factory=list)
    x_history: list = field(default_factory=list)
    y_history: list = field(default_factory=list)
    v_history: list = field(default_factory=list)
    mass_history: list = field(default_factory=list)
    psi_history: list = field(default_factory=list)
    thrust_history: list = field(default_factory=list)
    throttle_history: list = field(default_factory=list)
    bank_angle_history: list = field(default_factory=list)
    flight_path_angle_history: list = field(default_factory=list)
    wx_history: list = field(default_factory=list)
    wy_history: list = field(default_factory=list)

# Aircraft coefficients and constants assignment into the class

def createAircraftParameters():
    # Engine
    C_f = [       # Fuel Consumpttion Coefficient [-] (Performance Coefficients of B737-800, Ref: BADA)
        0.92958,  # C_f_cr
        0.70057,  # C_f_c1
        1068.1    # C_f_c2
    ]

    C_T = [         # Engine Thrust Coefficient [-] (Performance Coefficients of B737-800, Ref: BADA)
        0.95,       # C_T_cr
        146590,     # C_T_c1
        53872,      # C_T_c2
        3.0453e-11  # C_T_c3
    ]

    # Aerodynamics
    C_d0 = 0.025452  # Minimum Drag Coefficient [-] (Performance Coefficients of B737-800, Ref: BADA)
    k = 0.035815  # Induced Drag Factor [-] Performance Coefficients of B737-800, Ref: BADA)
    S = 124.65  # Reference Aera [m2] (Performance Coefficients of B737-800, Ref: BADA)

    # Wind
    C_Wx = [      # Polynomial Coefficients for the wind speed
        -21.151,  # c*0
        10.0039,  # c*1
        1.1081,   # c*2
        -0.5239,  # c*3
        -0.1297,  # c*4
        -0.006,   # c*5
        0.0073,   # c*6 
        0.0066,   # c*7
        -0.0001   # c*8
    ]

    C_Wy = [      # Polynomial Coefficients for the wind speed
        -65.3035, # c*0
        17.6148,  # c*1
        1.0855,   # c*2
        -0.7001,  # c*3
        -0.5508,  # c*4
        -0.003,   # c*5
        0.0241,   # c*6 
        0.0064,   # c*7
        -0.000227 # c*8
    ]

    return AircraftParameters(C_f=C_f, C_T=C_T, C_d0=C_d0, k=k, S=S, C_Wx=C_Wx, C_Wy=C_Wy)

# Flight data assignment into the classes

def createFlights():
    # Flight 1 
    Flight1 = Flight(
        lambda_0 = -4,  # deg
        phi_0 = 40,  # deg
        h_0 = 8000,  # Initial altitude [m]
        v_0 = 200,  # Initial veloctiy [m/s]
        psi_0 = 0,  # deg
        m_0 = 71000,  # Initial mass [kg]

        # Destination Waypoint
        lambda_d = 30,  # deg
        phi_d = 52,  # deg
        h_d = 9000  # Destination altitude [m]
    )

    # Flight 2
    Flight2 = Flight(
        lambda_0 = 30,  # deg
        phi_0 = 50,  # deg
        h_0 = 10000,  # Initial altitude [m]
        v_0 = 220,  # Initial veloctiy [m/s]
        psi_0 = 225,  # deg
        m_0 = 56000,  # Initial mass [kg]

        # Destination Waypoint
        lambda_d = 20,  # deg
        phi_d = 45,  # deg
        h_d = 9000  # Destination altitude [m]
    )

    # Flight 3
    Flight3 = Flight(
        lambda_0 = 15,  # deg
        phi_0 = 40,  # deg
        h_0 = 9000,  # Initial altitude [m]
        v_0 = 210,  # Initial veloctiy [m/s]
        psi_0 = 0,  # deg
        m_0 = 66000,  # Initial mass [kg]

        # Destination Waypoint
        lambda_d = 15,  # deg
        phi_d = 53,  # deg
        h_d = 7000  # Destination altitude [m]
    )

    return Flight1, Flight2, Flight3


# Coordinate functions (x,y,h) → (lambda,phi) → (x,y,h) 

def localDestination(flight, aircraft):
    x_d = aircraft.R_E * cosd(flight.phi_0) * radians(flight.lambda_d - flight.lambda_0)
    y_d = aircraft.R_E * radians(flight.phi_d - flight.phi_0)
    return x_d, y_d

def localToGeodetic(state, flight, aircraft):
    lambda_current = flight.lambda_0 + degrees(state.x / (aircraft.R_E * cosd(flight.phi_0)))
    phi_current = flight.phi_0 + degrees(state.y / aircraft.R_E)
    return lambda_current, phi_current

# Wind model

def windFunction(lambda_current, phi_current, C_Wx, C_Wy):
    W_x = C_Wx[0] + C_Wx[1] * lambda_current + C_Wx[2] * phi_current + C_Wx[3] * lambda_current * phi_current + C_Wx[4] * lambda_current ** 2 + \
          C_Wx[5] * phi_current ** 2 + C_Wx[6] * lambda_current ** 2 * phi_current + C_Wx[7] * lambda_current * phi_current ** 2 + C_Wx[8] * lambda_current ** 2 * phi_current ** 2

    W_y = C_Wy[0] + C_Wy[1] * lambda_current + C_Wy[2] * phi_current + C_Wy[3] * lambda_current * phi_current + C_Wy[4] * lambda_current ** 2 + \
          C_Wy[5] * phi_current ** 2 + C_Wy[6] * lambda_current ** 2 * phi_current + C_Wy[7] * lambda_current * phi_current ** 2 + C_Wy[8] * lambda_current ** 2 * phi_current ** 2

    return W_x, W_y

# Aircraft dynamics 1-6

def aircraftDynamics(state, control, flight, aircraft):
    lambda_current, phi_current = localToGeodetic(state, flight, aircraft)

    W_x, W_y = windFunction(lambda_current, phi_current, aircraft.C_Wx, aircraft.C_Wy)

    # Medium Parameters
    rho = aircraft.rho_0 * max(1 - (2.2257e-5) * state.h, 1e-6) ** 4.2586  # Air density [kg/m3] (base clamped to stay >0 above ~44.9 km)
    g = aircraft.g_0 * (aircraft.R_E / (aircraft.R_E + state.h)) ** 2  # Gravitational acceleration @h=0 [m/s2]

    # Aerodynamics
    C_L = (2 * state.m * g) / (rho * aircraft.S * state.v ** 2 * cosd(control.mu))  # Lift Coefficient [-]
    C_D = aircraft.C_d0 + aircraft.k * C_L ** 2  # Drag Coefficient [-]

    # Engine Performance
    eta = (aircraft.C_f[1] / 60000) * (1 + (1.9343 * state.v / aircraft.C_f[2]))  # Engine efficiency [%?]
    Thrust_max = aircraft.C_T[0] * aircraft.C_T[1] * (1 - (3.28 * state.h / aircraft.C_T[2]) + aircraft.C_T[3] * (3.28 * state.h) ** 2)  # Maximum Thrust [N?]
    thrust = control.delta * Thrust_max
    f = thrust * eta * aircraft.C_f[0]  # Specific Fuel Consumption?? [kg/N.s]

    x_dot = state.v * cosd(state.psi) * cosd(control.gamma) + W_x
    y_dot = state.v * sind(state.psi) * cosd(control.gamma) + W_y
    h_dot = state.v * sind(control.gamma)
    v_dot = thrust / state.m - g * sind(control.gamma) - 0.5 * rho * C_D * aircraft.S * state.v ** 2 / state.m
    # psi is stored in degrees, but the physical yaw rate below is in rad/s -> convert to deg/s
    psi_dot = degrees(0.5 * C_L * aircraft.S * rho * state.v * sind(control.mu) / state.m / cosd(control.gamma))
    m_dot = -f

    X_dot = np.array([         # State vector
        x_dot,
        y_dot,
        h_dot,
        v_dot,
        psi_dot,
        m_dot
    ])

    return X_dot, f, thrust, W_x, W_y

# Control functions (PID / optimal / RL)

class Controller:
    def reset(self):
        pass
    def compute(self, state, flight, aircraft, x_d, y_d, dt):
        raise NotImplementedError

# 1) PID Controller / PID is used for preliminary simulation studies. 
# As well as, it is used ONLY for an "initial point" for optimal controllers with its advantage of faster compute time.
 
class PIDController_Set(Controller):
    def __init__(self, v_target, delta_trim=0.6): # v_target is initially zero
        self.heading_pid = PIDController( Kp=2.0, Ki=0.0, Kd=1.0, out_min=-35.0, out_max=35.0) # Heading → mu [deg] controller
        self.altitude_pid = PIDController( Kp=0.005, Ki=0.0, Kd=0.02, out_min=-8.0, out_max=8.0) # Altitude → gamma [deg] controller
        self.speed_pid = PIDController( Kp=0.02, Ki=0.004, Kd=0.0, out_min=-0.5, out_max=0.5, integral_min=-50.0, integral_max=50.0) # TAS → delta [-] controller
        self.v_target = v_target
        self.delta_trim = delta_trim

    def reset(self): # Reset for each start
        self.heading_pid.reset()
        self.altitude_pid.reset()
        self.speed_pid.reset()

    def compute(self, state, flight, aircraft, x_d, y_d, dt): # control inputs definition
        psi_d = atan2d(y_d - state.y, x_d - state.x) # x, y psi conversion 
        e_psi = wrap180(psi_d - state.psi) # lateral error calculation
        mu = self.heading_pid.update(e_psi, dt) #  heading control
        
        e_h = flight.h_d - state.h # longitudinal error calculation
        gamma = self.altitude_pid.update(e_h, dt) # altitude control

        e_v = self.v_target - state.v # velocity error calculation
        delta = self.delta_trim + self.speed_pid.update(e_v, dt) # throlle control
        delta = min(max(delta, 0.0), 1.0) # throtlle limitting between 0-1

        return Control(gamma=gamma, mu=mu, delta=delta)


# 2) Direct Controller (Collocation Method)

class DirectController(Controller):
    # Initial conditions

    def __init__(self, N, maxiter=120, free_tf=True, tf_bracket=(0.85, 1.25)): 
        self.N = N
        self.maxiter = maxiter
        self.free_tf = free_tf # 'True' → fixed final time 'free_tf '→ free final time (optimisation)
        self.tf_bracket = tf_bracket # initial guess time upper and lower boundries
        self.solved = False # Initial guess is defined ? No
        self.t_grid = None # Free final time not defined
        self.U_opt = None # Optimal controls at nodes [N,3]
        self.X_opt = None # Optimal states at nodes [N,6]
        self.t_f = None # Free tf
        self.fuel_opt = None # Fuel is not optimized
        self.max_defect = None # Results are not manipulated at initial point

    # Direct method solution

    def solve(self, flight, aircraft, x_d, y_d):
        import numpy as np
        from scipy.optimize import minimize, minimize_scalar

        N = self.N # Direct method grid
        hd = flight.h_d
        x0 = np.array([0.0, 0.0, flight.h_0, flight.v_0, flight.psi_0, flight.m_0])

        
        def dyn(xv, uv): # States and control values
            st = State(x=xv[0], y=xv[1], h=xv[2], v=xv[3], psi=xv[4], m=xv[5])
            ct = Control(gamma=uv[0], mu=uv[1], delta=uv[2])
            Xd, f, thr, wx, wy = aircraftDynamics(st, ct, flight, aircraft)
            return np.asarray(Xd, float), f

        # ONE TIME CALL! Initial point for simulation > used due to decrease optimal solution computing faster with better initial guess
        pid_res = trajectoryOptimization(flight, aircraft, PIDController_Set(flight.v_0))
        tf_pid = pid_res.time
        idx = np.linspace(0, len(pid_res.time_history) - 1, N).astype(int)
        Xws = np.column_stack([np.array(getattr(pid_res, a))[idx] for a in('x_history', 'y_history', 'h_history', 'v_history', 'psi_history', 'mass_history')])
        Uws = np.column_stack([np.array(getattr(pid_res, a))[idx] for a in ('flight_path_angle_history', 'bank_angle_history', 'throttle_history')])

        Sx = np.array([1e6, 1e6, 1e4, 200.0, 100.0, 1e5]) # Variable scaling so the optimizer sees O(1) numbers

        def unpack(z):
            X = z[:N * 6].reshape(N, 6) * Sx # Aircraft states - empty unpacking
            U = z[N * 6:].reshape(N, 3) # Aircraft control - empty unpacking
            return X, U

        def all_derivs(X, U):
            F = np.empty((N, 6)); fs = np.empty(N)
            for k in range(N):
                F[k], fs[k] = dyn(X[k], U[k])
            return F, fs

        # Boundaries for states and control inputs
        s_lb = np.array([-6, -6, 0.05, 0.4, -10, 0.3]) # Lower boundaries for states
        s_ub = np.array([6, 6, 1.3, 1.6, 10, 0.8]) # Upper boundaries for states
        bounds = []
        for _ in range(N):
            for j in range(6):
                bounds.append((s_lb[j], s_ub[j])) # Boundary matrix for states
        for _ in range(N):
            bounds += [(-10, 10), (-35, 35), (0.0, 1.0)] # Boundary matrix for control: gamma, mu, delta

        z_warm = np.concatenate([(Xws / Sx).ravel(), Uws.ravel()]) # Inital point assignment for warm start up

        # Initial guess is defined up to here.

        # Collocation solution 
        # (inner loop)

        def solve_inner(tf, z_init):

            def objective(z):  # Objective function
                X, U = unpack(z); F, fs = all_derivs(X, U) # Getting data from initial point
                dt = tf / (N - 1); g = 0.05 + fs #  integral differential for the optimization
                return np.sum((g[:-1] + g[1:]) * 0.5 * dt) * 1e-3

            def constraints(z): # Boundary conditions
                X, U = unpack(z); F, fs = all_derivs(X, U)
                dt = tf / (N - 1)
                defect = ((X[1:] - X[:-1] - 0.5 * dt * (F[:-1] + F[1:])) / Sx).ravel()
                ic = (X[0] - x0) / Sx
                tc = np.array([(X[-1, 0] - x_d) / Sx[0],
                               (X[-1, 1] - y_d) / Sx[1],
                               (X[-1, 2] - hd) / Sx[2]])
                return np.concatenate([defect, ic, tc])

            res = minimize(objective, # Non linear optimization for state and control inputs
                           z_init, method='SLSQP', bounds=bounds,constraints=[{'type': 'eq', 'fun': constraints}], options={'maxiter': self.maxiter, 'ftol': 1e-8})  
            
            X, U = unpack(res.x) # Getting optimized inputs
            fuel = flight.m_0 - X[-1, 5] # Getting fuel consumption at current grid element
            defect = float(np.max(np.abs(constraints(res.x)))) # Assigning defect parameter for non initial solutions
            return res.x, X, U, fuel, defect

        # outer loop: optimize t_f (free final time)
        # Free time integral solution

        if self.free_tf:
            cache = {"z": z_warm.copy()}
            def J(tf):
                z, X, U, fuel, defect = solve_inner(tf, cache["z"]) # Had control inputs and states as optimized from the cache
                cache["z"] = z 
                cache[round(float(tf), 3)] = (X, U, fuel, defect)
                return 0.05 * tf + fuel
            lo, hi = self.tf_bracket
            opt = minimize_scalar(J, # Objective function J optimization in minimum time (tf_pid means multiplies of pid time defined to make it consistent with initial guess)
                                  bounds=(lo * tf_pid, hi * tf_pid),method='bounded', options={'xatol': 0.01 * tf_pid})
            tf = float(opt.x) # Optimal t_f solution
            
            z, X, U, fuel, defect = solve_inner(tf, cache["z"]) # Saving optimized solution into the states and control matrices
        else:
            tf = tf_pid # If no free time solution assign initial guess (set free time from pid)
            z, X, U, fuel, defect = solve_inner(tf, z_warm) # Saving initial guess solution into the states and control matrices

        self.t_grid = np.linspace(0, tf, N) # Time grid with optimized final time and grids
        self.X_opt = X # Optimized states matrix
        self.U_opt = U # Optimized control matrix
        self.t_f = tf # Optimized final time
        self.fuel_opt = fuel # Optimized fuel consumption
        self.total_cost = 0.05 * tf + fuel # Optimized cost J
        self.max_defect = defect # Defect assignment, soluion is not initial point
        self.solved = True # Solution is done
        self._t = 0.0
        return self

    def reset(self):
        self._t = 0.0

    def compute(self, state, flight, aircraft, x_d, y_d, dt):
        if not self.solved: # If not optimized
            self.solve(flight, aircraft, x_d, y_d) # Optimize
        
        import numpy as np
        t = min(getattr(self, "_t", 0.0), self.t_f) # Optimal solution interpolated in time
        gamma = float(np.interp(t, self.t_grid, self.U_opt[:, 0])) # Optimized gamma control 
        mu = float(np.interp(t, self.t_grid, self.U_opt[:, 1])) # Optimized mu control 
        delta = float(np.interp(t, self.t_grid, self.U_opt[:, 2]))  # Optimized delta control 
        self._t = getattr(self, "_t", 0.0) + dt # Time steps according to optimized final time and grids
        return Control(gamma=gamma, mu=mu, delta=delta)

# 3) Reinforced Learning 
# Continuous actions (gamma, mu, delta)

# turn the current state into the numbers we give to the policy
def rlObservation(state, flight, aircraft, x_d, y_d):
    dx = x_d - state.x  # how far to go in x
    dy = y_d - state.y  # how far to go in y
    lambda_current, phi_current = localToGeodetic(state, flight, aircraft)
    W_x, W_y = windFunction(lambda_current, phi_current, aircraft.C_Wx, aircraft.C_Wy)
    e_psi = radians(wrap180(atan2d(dy, dx) - state.psi))  # bearing-to-goal error
    return np.array([
        dx / 1.0e6, # east error
        dy / 1.0e6, # north error
        (state.h - flight.h_d) / 1000.0, # altitude error [km]
        (state.v - 200.0) / 100.0, # speed (centered)
        sin(e_psi), # heading error (sin)
        cos(e_psi), # heading error (cos)
        (state.m - flight.m_0) / flight.m_0, # fuel fraction used (negative)
        W_x / 30.0, # wind east
        W_y / 30.0, # wind north
    ], dtype=np.float64)

# turn the policy's raw output into real control values
def rlControl(action):
    a = np.tanh(np.asarray(action, dtype=np.float64))  # squash everything to -1..1 first
    gamma = float(a[0] * 8.0) # flight path angle 
    mu = float(a[1] * 35.0) # bank angle 
    delta = float((a[2] + 1.0) * 0.5) # throttle
    return Control(gamma=gamma, mu=mu, delta=delta)

def _rlDiverged(state):
    s = state
    if not np.all(np.isfinite([s.x, s.y, s.h, s.v, s.psi, s.m])): # check if the plane is safe
        return True  # nan/inf, it blew up
    if abs(s.x) > 6.0e6 or abs(s.y) > 6.0e6:
        return True  # flew way too far away
    if s.v < 80.0 or s.v > 320.0:
        return True  # too slow or too fast
    if s.h < 100.0 or s.h > 14000.0:
        return True  # too low or too high
    return False

# the training environment, wraps the plane dynamics so the agent can practice
class RLFlightEnv:
    def __init__(self, flight, aircraft, dt_rl=30.0, dt_sub=5.0, max_steps=1200,
                 tol_pos=12000.0, tol_h=250.0, reward_scale=100.0):
        self.flight = flight
        self.aircraft = aircraft
        self.dt_rl = dt_rl
        self.dt_sub = dt_sub
        self.n_sub = max(1, int(round(dt_rl / dt_sub)))
        self.max_steps = max_steps
        self.tol_pos = tol_pos
        self.tol_h = tol_h
        self.reward_scale = reward_scale
        self.x_d, self.y_d = localDestination(flight, aircraft)
        self.h_d = flight.h_d

    def _potential(self, s):  # how far from the goal (distance + altitude)
        horiz = sqrt((s.x - self.x_d) ** 2 + (s.y - self.y_d) ** 2)
        return horiz / self.L0 + abs(s.h - self.h_d) / self.dh0

    def reset(self):  # start a new flight from the beginning
        f = self.flight
        self.state = State(x=0.0, y=0.0, h=f.h_0, v=f.v_0, psi=f.psi_0, m=f.m_0)
        self.steps = 0
        self.L0 = max(sqrt(self.x_d ** 2 + self.y_d ** 2), 1.0)   # initial horizontal distance
        self.dh0 = max(abs(f.h_0 - self.h_d), 500.0)              # initial altitude error (floored)
        self.prev_phi = self._potential(self.state)
        return rlObservation(self.state, self.flight, self.aircraft, self.x_d, self.y_d)

    def step(self, action): # do one action and move the plane forward
        ctrl = rlControl(action)
        crashed = False
        try:
            for _ in range(self.n_sub):
                if self.state.v < 1.0: # small velocity protection
                    self.state.v = 1.0
                self.state = updateStateRK4(self.state, ctrl, self.flight, self.aircraft, self.dt_sub)
                if _rlDiverged(self.state):
                    break
        except (OverflowError, FloatingPointError, ValueError):
            crashed = True

        self.steps += 1
        s = self.state
        bad = crashed or _rlDiverged(s)  # did it crash this step?

        if bad:  # big penalty and stop the flight
            reward = -100.0
            done = True
            info = {"dist": sqrt((s.x - self.x_d) ** 2 + (s.y - self.y_d) ** 2)
                    if np.isfinite(s.x) and np.isfinite(s.y) else float("inf"),
                    "dh": abs(s.h - self.h_d), "term": "divergence"}
            obs = np.zeros(9, dtype=np.float64)
            return obs, reward, done, info

        _, f_now, _, _, _ = aircraftDynamics(s, ctrl, self.flight, self.aircraft)
        dist = sqrt((s.x - self.x_d) ** 2 + (s.y - self.y_d) ** 2)
        dh = abs(s.h - self.h_d)

        phi = self._potential(s)
        progress = (self.prev_phi - phi) * self.reward_scale # normalizing
        cost_pen = -(0.05 + f_now) * self.dt_rl * 1.0e-3 # small time+fuel penalty
        reward = progress + cost_pen
        self.prev_phi = phi

        done = False
        info = {"dist": dist, "dh": dh}
        if dist < self.tol_pos and dh < self.tol_h:  # reached the goal -> bonus
            reward += 100.0; done = True; info["term"] = "arrived"
        elif self.steps >= self.max_steps:  # took too long
            done = True; info["term"] = "timeout"

        obs = rlObservation(s, self.flight, self.aircraft, self.x_d, self.y_d)
        return obs, reward, done, info

# builds the two PPO neural networks (needs torch)
def _make_actor_critic(obs_dim=9, act_dim=3, hidden=64):
    import torch
    import torch.nn as nn

    class ActorCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(
                nn.Linear(obs_dim, hidden), nn.Tanh(),
                nn.Linear(hidden, hidden), nn.Tanh())
            self.mu_head = nn.Linear(hidden, act_dim)     # action mean
            self.v_head = nn.Linear(hidden, 1)            # state value (critic)
            self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))  # state-independent std

        def forward(self, x):
            h = self.body(x)
            return self.mu_head(h), self.v_head(h).squeeze(-1)

        def distribution(self, x):
            mu, v = self.forward(x)
            std = torch.exp(self.log_std)
            return torch.distributions.Normal(mu, std), v

    return ActorCritic()

class RLPolicy:
    """Thin numpy-in/numpy-out wrapper around a trained ActorCritic (used at evaluation)."""
    def __init__(self, net):
        self.net = net

    def act(self, obs, deterministic=True):  # ask the network what to do
        import torch
        self.net.eval()
        with torch.no_grad():
            x = torch.as_tensor(np.asarray(obs), dtype=torch.float32).unsqueeze(0)
            mu, _ = self.net(x)
            if deterministic:
                a = mu
            else:
                std = torch.exp(self.net.log_std)
                a = torch.normal(mu, std)
        return a.squeeze(0).cpu().numpy()

    def save(self, path):
        import torch
        torch.save(self.net.state_dict(), path)

# PPO training loop 
# # import torch!

def trainRLPolicy(flights, aircraft, iters=600, eps_per_iter=8, seed=0,gamma=0.999, lam=0.95, clip=0.2, epochs=10, lr=3.0e-4,
                  ent_coef=0.0, vf_coef=0.5, hidden=64,save_path="rl_policy.pt", verbose=True):
    import torch
    import torch.nn as nn

    if isinstance(flights, Flight):
        flights = [flights]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed) # random seed searching

    net = _make_actor_critic(obs_dim=9, act_dim=3, hidden=hidden)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    def gae(rewards, values): # rewards function
        # Generalized Advantage Estimation; terminal bootstrap value = 0.
        T = len(rewards)
        adv = np.zeros(T, dtype=np.float64)
        last = 0.0
        for t in range(T - 1, -1, -1): # control actions
            next_v = values[t + 1] if t + 1 < T else 0.0
            delta = rewards[t] + gamma * next_v - values[t]
            last = delta + gamma * lam * last
            adv[t] = last
        ret = adv + np.asarray(values, dtype=np.float64)
        return adv, ret

    for it in range(iters):
        obs_b, act_b, logp_b, adv_b, ret_b = [], [], [], [], []
        ep_returns, arrivals = [], 0

        for _ in range(eps_per_iter):
            fl = flights[int(rng.integers(len(flights)))]
            env = RLFlightEnv(fl, aircraft)
            obs = env.reset()
            o_ep, a_ep, lp_ep, r_ep, v_ep = [], [], [], [], []
            done = False
            while not done:
                with torch.no_grad():
                    x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                    dist, v = net.distribution(x)
                    a = dist.sample()
                    lp = dist.log_prob(a).sum(-1)
                a_np = a.squeeze(0).numpy()
                o_ep.append(obs); a_ep.append(a_np)
                lp_ep.append(float(lp.item())); v_ep.append(float(v.item()))
                obs, r, done, info = env.step(a_np)
                r_ep.append(r)
            adv, ret = gae(r_ep, v_ep)
            obs_b += o_ep; act_b += a_ep; logp_b += lp_ep
            adv_b += list(adv); ret_b += list(ret)
            ep_returns.append(sum(r_ep))
            arrivals += (info.get("term") == "arrived")

        # Tensors
        O = torch.as_tensor(np.array(obs_b), dtype=torch.float32)
        A = torch.as_tensor(np.array(act_b), dtype=torch.float32)
        LP = torch.as_tensor(np.array(logp_b), dtype=torch.float32)
        ADV = torch.as_tensor(np.array(adv_b), dtype=torch.float32)
        RET = torch.as_tensor(np.array(ret_b), dtype=torch.float32)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8) # normalize advantages

        for _ in range(epochs):
            dist, v = net.distribution(O)
            new_lp = dist.log_prob(A).sum(-1)
            ratio = torch.exp(new_lp - LP)
            s1 = ratio * ADV
            s2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * ADV
            pi_loss = -torch.min(s1, s2).mean()
            v_loss = ((v - RET) ** 2).mean()
            ent = dist.entropy().sum(-1).mean()
            loss = pi_loss + vf_coef * v_loss - ent_coef * ent
            opt.zero_grad(); loss.backward(); opt.step()

        if verbose and (it % 10 == 0 or it == iters - 1):
            print(f"[PPO] iter {it:4d}  avgReturn {np.mean(ep_returns):8.2f}  "
                  f"arrived {arrivals}/{eps_per_iter}")

    policy = RLPolicy(net)
    policy.save(save_path)
    if verbose:
        print(f"[PPO] training done, policy saved to {save_path}")
    return policy

# Saved RL policy import function

# load a saved PPO policy if we have one, otherwise train a new one
def getRLPolicy(flights, aircraft, path="rl_policy.pt", retrain=False, **train_kwargs):
    import os
    if (not retrain) and os.path.exists(path): # Search the rl policy in the path
        import torch
        net = _make_actor_critic(obs_dim=9, act_dim=3, hidden=train_kwargs.get("hidden", 64))
        net.load_state_dict(torch.load(path)) # Learns the policy
        print(f"[PPO] loaded policy from {path}")
        return RLPolicy(net)
    return trainRLPolicy(flights, aircraft, save_path=path, **train_kwargs)

#  CEM policy search 

_CEM_OBS, _CEM_ACT = 9, 3
_CEM_NP = _CEM_ACT * _CEM_OBS + _CEM_ACT # 30 params: linear policy W(3x9) + b(3)

#  simple policy
class CEMPolicy:
    def __init__(self, params):
        self.params = np.asarray(params, dtype=np.float64)

    def act(self, obs, deterministic=True):  # action = W * obs + b
        W = self.params[:_CEM_ACT * _CEM_OBS].reshape(_CEM_ACT, _CEM_OBS)
        b = self.params[_CEM_ACT * _CEM_OBS:]
        return W @ np.asarray(obs, dtype=np.float64) + b

# fly one whole flight with this policy and see how it did (used for scoring)
def _cemRollout(params, flight, aircraft, dt_rl=30.0, dt_sub=5.0, max_steps=1500,tol_pos=12000.0, tol_h=250.0):
    x_d, y_d = localDestination(flight, aircraft)
    n_sub = max(1, int(round(dt_rl / dt_sub)))
    policy = CEMPolicy(params)
    s = State(x=0.0, y=0.0, h=flight.h_0, v=flight.v_0, psi=flight.psi_0, m=flight.m_0)
    t = 0.0; diverged = False; arrived = False
    for _ in range(max_steps):
        ctrl = rlControl(policy.act(rlObservation(s, flight, aircraft, x_d, y_d)))
        try:
            for _ in range(n_sub):
                if s.v < 1.0:
                    s.v = 1.0
                s = updateStateRK4(s, ctrl, flight, aircraft, dt_sub)
                if _rlDiverged(s):
                    diverged = True; break
        except (OverflowError, FloatingPointError, ValueError):
            diverged = True
        t += dt_rl
        if diverged:
            break
        horiz = sqrt((s.x - x_d) ** 2 + (s.y - y_d) ** 2)
        dh = abs(s.h - flight.h_d)
        if horiz < tol_pos and dh < tol_h:  # made it to the goal
            arrived = True; break
    horiz = sqrt((s.x - x_d) ** 2 + (s.y - y_d) ** 2) if np.isfinite(s.x) else 1.0e9
    dh = abs(s.h - flight.h_d) if np.isfinite(s.h) else 1.0e9
    return dict(horiz=horiz, dh=dh, fuel=flight.m_0 - s.m, t=t, arrived=arrived, diverged=diverged)

def _cemScore(r):
    # maximize -J-like objective: 3D arrival error [km] + fuel [tons] + 0.05*time, balanced.
    sc = -(r["horiz"] / 1000.0) - (r["dh"] / 1000.0) - (r["fuel"] / 1000.0) - 0.05 * (r["t"] / 1000.0)
    if r["arrived"]:
        sc += 50.0
    if r["diverged"]:
        sc -= 200.0
    return sc

def trainCEMPolicy(flight, aircraft, iters=30, pop=48, elite_frac=0.2, seed=1, verbose=True):
    """Cross-Entropy Method: sample policies ~ N(mu, sigma), keep the best (elites), refit."""
    rng = np.random.default_rng(seed)
    mu = np.zeros(_CEM_NP)
    sigma = np.ones(_CEM_NP) * 0.5
    n_elite = max(2, int(pop * elite_frac))
    best_p, best_sc = mu.copy(), -1.0e9
    for it in range(iters):
        samples = rng.normal(mu, sigma, size=(pop, _CEM_NP))  # try a bunch of random policies
        scores = np.array([_cemScore(_cemRollout(samples[i], flight, aircraft)) for i in range(pop)])
        elites = samples[np.argsort(scores)[::-1][:n_elite]]  # keep the best ones
        mu = elites.mean(axis=0)  # move toward the good ones
        sigma = elites.std(axis=0) + 0.02 # noise floor (avoids premature collapse)
        sc_mu = _cemScore(_cemRollout(mu, flight, aircraft))
        if sc_mu > best_sc:
            best_sc, best_p = sc_mu, mu.copy()
        if verbose and (it % 5 == 0 or it == iters - 1):
            print(f"[CEM] it{it:3d}  bestScore={best_sc:7.2f}")
    return best_p, best_sc

def getCEMPolicy(flight, aircraft, path, retrain=False, **train_kwargs):
    """Train a CEM policy and save it (.npy), or load a previously saved one. First run trains."""
    import os
    if (not retrain) and os.path.exists(path):
        print(f"[CEM] loaded policy from {path}")
        return CEMPolicy(np.load(path))
    params, _ = trainCEMPolicy(flight, aircraft, **train_kwargs)
    np.save(path, params)
    print(f"[CEM] trained and saved policy to {path}")
    return CEMPolicy(params)

# RL controller 

# the RL controller actually used in the simulation
class RLController(Controller):
    def __init__(self, policy=None, dt_rl=30.0, dt_sub=5.0, max_steps=2000, tol_pos=12000.0, tol_h=250.0):
        self.policy = policy
        self.dt_rl = dt_rl
        self.dt_sub = dt_sub
        self.max_steps = max_steps
        self.tol_pos = tol_pos
        self.tol_h = tol_h

    def reset(self):
        pass

    def compute(self, state, flight, aircraft, x_d, y_d, dt):  # get obs, ask policy, return controls
        if self.policy is None:
            raise RuntimeError("RLController has no policy. Train/load one with getRLPolicy().")
        obs = rlObservation(state, flight, aircraft, x_d, y_d)
        action = self.policy.act(obs, deterministic=True)
        return rlControl(action)


# Controller selection 'pid', 'direct' or 'rl'
def makeController(kind, flight, N, policy=None):
    if kind == "pid":
        return PIDController_Set(v_target=flight.v_0)
    elif kind == "direct":
        return DirectController(N=N)  # N is collocation node count
    elif kind == "rl":
        return RLController(policy=policy)  # policy: trained PPO policy (see getRLPolicy)
    else:
        raise ValueError(f"Only controller options are 'pid', 'direct', 'rl' not {kind} ")

# Cost Function

def costFunction(state, flight, x_d, y_d, fuel_history, dt):
    F_obj = (state.x - x_d) ** 2 + (state.y - y_d) ** 2 + (state.h - flight.h_d) ** 2 + sum(fuel_history) * dt  # Fuel minimizing cost

    return F_obj

# Time Propagation - Forward Euler Method

def updateState(state, X_dot, dt):
    X = np.array([
        state.x,
        state.y,
        state.h,
        state.v,
        state.psi,
        state.m
    ])

    X = X + X_dot * dt  # State update

    state.x = X[0]
    state.y = X[1]
    state.h = X[2]
    state.v = X[3]
    state.psi = X[4]
    state.m = X[5]

    return state

# Time Propagation - Runge Kutta 4th Order

def updateStateRK4(state, control, flight, aircraft, dt):
    X0 = np.array([state.x, state.y, state.h, state.v, state.psi, state.m])

    def deriv(Xv):  # Derivative function for states
        s = State(x=Xv[0], y=Xv[1], h=Xv[2], v=Xv[3], psi=Xv[4], m=Xv[5])
        X_dot, f, thrust, W_x, W_y = aircraftDynamics(s, control, flight, aircraft)
        return X_dot

    k1 = deriv(X0)# slope at the beginning
    k2 = deriv(X0 + 0.5 * dt * k1) # slope at the midpoint (using k1)
    k3 = deriv(X0 + 0.5 * dt * k2) # slope at the midpoint (using k2)
    k4 = deriv(X0 + dt * k3) # slope at the end (using k3)

    X = X0 + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)  # state update

    state.x = X[0]
    state.y = X[1]
    state.h = X[2]
    state.v = X[3]
    state.psi = X[4]
    state.m = X[5]

    return state

# Saving Optimal Control results - direct method

def fillResultsFromDirectController(controller, flight, aircraft, x_d, y_d, results):

    if not controller.solved:
        controller.solve(flight, aircraft, x_d, y_d)

    X = controller.X_opt # Optimal states X_opt[N,6]
    U = controller.U_opt # optimal control inputs U_opt[N,3]
    tg = controller.t_grid # Time grid

    for k in range(len(tg)): # Six states - x, y, h, v, psi, m and Three control - gamma, mu, delta
        state = State(x=X[k, 0], y=X[k, 1], h=X[k, 2], v=X[k, 3], psi=X[k, 4], m=X[k, 5])
        control = Control(gamma=U[k, 0], mu=U[k, 1], delta=U[k, 2])
        X_dot, f, thrust, W_x, W_y = aircraftDynamics(state, control, flight, aircraft) # Data store for each state
        lambda_current, phi_current = localToGeodetic(state, flight, aircraft) # Lambda, Psi → X, Y conversion

        # Assign all gridded data into results struct
        results.time_history.append(tg[k])
        results.lambda_history.append(lambda_current)
        results.phi_history.append(phi_current)
        results.h_history.append(state.h)
        results.x_history.append(state.x)
        results.y_history.append(state.y)
        results.v_history.append(state.v)
        results.mass_history.append(state.m)
        results.psi_history.append(state.psi)
        results.thrust_history.append(thrust)
        results.throttle_history.append(control.delta)
        results.bank_angle_history.append(control.mu)
        results.flight_path_angle_history.append(control.gamma)
        results.wx_history.append(W_x)
        results.wy_history.append(W_y)
        results.fuel_history.append(f)
        results.cost_history.append(0.0)

    # Assign final results into the struct
    results.lambda_final = results.lambda_history[-1]
    results.phi_final = results.phi_history[-1]
    results.h_final = float(X[-1, 2])
    results.x_final = float(X[-1, 0])
    results.y_final = float(X[-1, 1])
    results.time = float(controller.t_f)
    results.total_fuel = float(flight.m_0 - X[-1, 5])
    return results

# Saving RL results

# run the trained RL policy and save everything so we can plot it
def fillResultsFromRLController(controller, flight, aircraft, x_d, y_d, results):
    if controller.policy is None:
        raise RuntimeError("RLController has no policy. Train/load one with getRLPolicy().")

    dt_sub = controller.dt_sub
    n_sub = max(1, int(round(controller.dt_rl / dt_sub)))
    max_time = controller.max_steps * controller.dt_rl

    state = State(x=0.0, y=0.0, h=flight.h_0, v=flight.v_0, psi=flight.psi_0, m=flight.m_0)
    t = 0.0
    done = False

    while not done:
        obs = rlObservation(state, flight, aircraft, x_d, y_d)
        control = rlControl(controller.policy.act(obs, deterministic=True))

        for _ in range(n_sub):
            if state.v < 1.0: # small speed protection
                state.v = 1.0
            try:
                X_dot, f, thrust, W_x, W_y = aircraftDynamics(state, control, flight, aircraft)
                state = updateStateRK4(state, control, flight, aircraft, dt_sub)
            except (OverflowError, FloatingPointError, ValueError):
                done = True  # wind polynomial error → stop the rollout
                break
            t += dt_sub

            lambda_current, phi_current = localToGeodetic(state, flight, aircraft)
            results.time_history.append(t)
            results.lambda_history.append(lambda_current)
            results.phi_history.append(phi_current)
            results.h_history.append(state.h)
            results.x_history.append(state.x)
            results.y_history.append(state.y)
            results.v_history.append(state.v)
            results.mass_history.append(state.m)
            results.psi_history.append(state.psi)
            results.thrust_history.append(thrust)
            results.throttle_history.append(control.delta)
            results.bank_angle_history.append(control.mu)
            results.flight_path_angle_history.append(control.gamma)
            results.wx_history.append(W_x)
            results.wy_history.append(W_y)
            results.fuel_history.append(f)
            results.cost_history.append(0.0)

            e_pos = sqrt((state.x - x_d) ** 2 + (state.y - y_d) ** 2) # error calculation
            e_h = abs(state.h - flight.h_d) # error calculation
            # stop if we arrived, crashed, or ran out of time
            if _rlDiverged(state) or (e_pos < controller.tol_pos and e_h < controller.tol_h) or t >= max_time:
                done = True
                break

    # Assign final results into the struct
    results.lambda_final = results.lambda_history[-1]
    results.phi_final = results.phi_history[-1]
    results.h_final = float(state.h)
    results.x_final = float(state.x)
    results.y_final = float(state.y)
    results.time = float(t)
    results.total_fuel = float(flight.m_0 - state.m)
    return results

# One flight trajectory optimization function for defined flight parameters

def trajectoryOptimization(flight, aircraft, controller):
    results = Results()

    # Extract initial conditions from parameters
    lambda_0 = flight.lambda_0  # Initial longitude [deg]
    phi_0 = flight.phi_0  # Initial latitude [deg]
    h_0 = flight.h_0  # Initial altitude [m]
    v_0 = flight.v_0  # Initial velocity [m/s]
    psi_0 = flight.psi_0  # Initial 
    m_0 = flight.m_0 # Initail mass [kg]

    # Extract destination waypoint from parameters
    lambda_d = flight.lambda_d  # Destination longitude [deg]
    phi_d = flight.phi_d  # Destination latitude [deg]
    h_d = flight.h_d  # Destination altitude [m]

    x_d, y_d = localDestination(flight, aircraft)

    # Initial Conditions
    time = 0  # Initial time [s]
    dt = 0.5  # Time step [s]
    max_time = 30000  # Maximum time [s]

    integrator = "rk4"  # Time propagation: "rk4" or "euler" 

    tol_pos = 1000  # Position tolerance [m]
    tol_h = 10  # Altitude tolerance [m]

    state = State(
        x = 0,  # Initial X Location [m]
        y = 0,  # Initial X Location [m]
        h = h_0,  # Initial Altitude [m]
        v = v_0,  # Initial Velocity [m/s]
        psi = psi_0,  # Initial X Location [m]
        m = m_0  # Initial Mass [kg]
    )

    controller.reset() # Clear control data

    if isinstance(controller, DirectController): # If controller is DirectController
        return fillResultsFromDirectController(controller, flight, aircraft, x_d, y_d, results) # Use Direct Control Results assignment

    if isinstance(controller, RLController): # If controller is RLController
        return fillResultsFromRLController(controller, flight, aircraft, x_d, y_d, results) # Closed-loop policy rollout

    f_storage = []  # Empty fuel consumption matrix to store data

    # Time Loop
    while True:
        control = controller.compute(state, flight, aircraft, x_d, y_d, dt) # Getting control inputs from control function
        X_dot, f, thrust, W_x, W_y = aircraftDynamics(state, control, flight, aircraft) # Aircraft dynamics 1-6
        if integrator == "rk4":
            state = updateStateRK4(state, control, flight, aircraft, dt) # Update states - Runge Kutta 4th order
        else:
            state = updateState(state, X_dot, dt) # Update states - Forward Euler Method

        f_storage.append(0.05 + f) # Fuel consumption 
        F_obj = costFunction(state, flight, x_d, y_d, f_storage, dt) # Cost calculation
        results.fuel_history.append(f) # Fuel consumption
        results.cost_history.append(F_obj) # Cost function

        time = time + dt  # Update time

        lambda_current, phi_current = localToGeodetic(state, flight, aircraft) # x,y → lambda phi representation

        # Getting data from optimized data at that time
        results.time_history.append(time)
        results.lambda_history.append(lambda_current)
        results.phi_history.append(phi_current)
        results.h_history.append(state.h)
        results.x_history.append(state.x)
        results.y_history.append(state.y)
        results.v_history.append(state.v)
        results.mass_history.append(state.m)
        results.psi_history.append(state.psi)
        results.thrust_history.append(thrust)
        results.throttle_history.append(control.delta)
        results.bank_angle_history.append(control.mu)
        results.flight_path_angle_history.append(control.gamma)
        results.wx_history.append(W_x)
        results.wy_history.append(W_y)

        # Current final values
        results.lambda_final = lambda_current
        results.phi_final = phi_current
        results.h_final = state.h
        results.x_final = state.x
        results.y_final = state.y
        results.time = time
        results.total_fuel = m_0 - state.m

        e_pos = sqrt((state.x - x_d) ** 2 + (state.y - y_d) ** 2)  # Least squares error for position
        e_h = abs(state.h - h_d)  # Absolute error for altitude

        if e_pos < tol_pos and e_h < tol_h:  # End time loop crtieria
            break

        if time >= max_time: # Up time
            break

    return results

# Plot Function for X-Y, H-Time, vTAS-Time, Mass-Time, Thrust-Time, Throttle-Time, BankAngle-Time, FlightPathAngle-Time

def plotResults(results, flight_name):
    fig, axes = plt.subplots(4, 2, figsize=(12, 12))
    # fig, axes = plt.subplots(5, 2, figsize=(12, 12))
    fig.suptitle(f"{flight_name} | Fuel: {results.total_fuel:.2f} kg | Duration: {results.time:.2f} s")

    axes[0, 0].plot(results.x_history, results.y_history)
    axes[0, 0].set_xlabel("x [m]")
    axes[0, 0].set_ylabel("y [m]")
    axes[0, 0].set_title("x-y")
    axes[0, 0].grid(True)

    axes[0, 1].plot(results.time_history, results.h_history)
    axes[0, 1].set_xlabel("time [s]")
    axes[0, 1].set_ylabel("h [m]")
    axes[0, 1].set_title("Altitude-Time")
    axes[0, 1].grid(True)

    axes[1, 0].plot(results.time_history, results.v_history)
    axes[1, 0].set_xlabel("time [s]")
    axes[1, 0].set_ylabel("Vtas [m/s]")
    axes[1, 0].set_title("Vtas-Time")
    axes[1, 0].grid(True)

    axes[1, 1].plot(results.time_history, results.mass_history)
    axes[1, 1].set_xlabel("time [s]")
    axes[1, 1].set_ylabel("mass [kg]")
    axes[1, 1].set_title("Mass-Time")
    axes[1, 1].grid(True)

    axes[2, 0].plot(results.time_history, results.thrust_history)
    axes[2, 0].set_xlabel("time [s]")
    axes[2, 0].set_ylabel("thrust [N]")
    axes[2, 0].set_title("Thrust-Time")
    axes[2, 0].grid(True)

    axes[2, 1].plot(results.time_history, results.throttle_history)
    axes[2, 1].set_xlabel("time [s]")
    axes[2, 1].set_ylabel("throttle [-]")
    axes[2, 1].set_title("Throttle-Time")
    axes[2, 1].grid(True)

    axes[3, 0].plot(results.time_history, results.bank_angle_history)
    axes[3, 0].set_xlabel("time [s]")
    axes[3, 0].set_ylabel("bank angle [deg]")
    axes[3, 0].set_title("Bank Angle-Time")
    axes[3, 0].grid(True)

    axes[3, 1].plot(results.time_history, results.flight_path_angle_history)
    axes[3, 1].set_xlabel("time [s]")
    axes[3, 1].set_ylabel("flight path angle [deg]")
    axes[3, 1].set_title("Flight Path Angle-Time")
    axes[3, 1].grid(True)

    # axes[4, 0].plot(results.time_history, results.wx_history)
    # axes[4, 0].set_xlabel("time [s]")
    # axes[4, 0].set_ylabel("Wx [m/s]")
    # axes[4, 0].set_title("Wind X-Time")
    # axes[4, 0].grid(True)
 
    # axes[4, 1].plot(results.time_history, results.wy_history)
    # axes[4, 1].set_xlabel("time [s]")
    # axes[4, 1].set_ylabel("Wy [m/s]")
    # axes[4, 1].set_title("Wind Y-Time")
    # axes[4, 1].grid(True)

    plt.tight_layout()

# Plot in X, Y, H, Geodetic Frame

def plotGeodeticResults(results, flight_name):
    plt.figure()

    plt.subplot(3, 1, 1)
    plt.plot(results.time_history, results.phi_history)
    plt.ylabel("phi [deg]")
    plt.title(f"{flight_name} Geodetic States")
    plt.grid(True)

    plt.subplot(3, 1, 2)
    plt.plot(results.time_history, results.lambda_history)
    plt.ylabel("lambda [deg]")
    plt.grid(True)

    plt.subplot(3, 1, 3)
    plt.plot(results.time_history, results.h_history)
    plt.xlabel("time [s]")
    plt.ylabel("h [m]")
    plt.grid(True)

    plt.tight_layout()

# Main

def main():
    aircraft = createAircraftParameters()
    Flight1, Flight2, Flight3 = createFlights()

    # Control options: "pid", "direct", "rl"
    controllerOption = "direct"

    if controllerOption == "direct":
        N = 50 # Number of collocation nodes: 50 → around half hour / 25 → around five to ten minutes / in my PC
    else:
        N = None

    # RL First run trains each flight (1-3 min each)
    
    if controllerOption == "rl":
        import os
        here = os.path.dirname(os.path.abspath(__file__)) # File path
        #rl_policy1 = getRLPolicy(Flight1, aircraft, os.path.join(here, "ppo_F1.pt"), retrain=False, iters=600)
        #rl_policy2 = getRLPolicy(Flight2, aircraft, os.path.join(here, "ppo_F2.pt"), retrain=False, iters=600)
        #rl_policy3 = getRLPolicy(Flight3, aircraft, os.path.join(here, "ppo_F3.pt"), retrain=False, iters=600)
        rl_policy1 = getCEMPolicy(Flight1, aircraft, os.path.join(here, "cem_F1.pt"), retrain=False, iters=30) # Policy settings
        rl_policy2 = getCEMPolicy(Flight2, aircraft, os.path.join(here, "cem_F2.pt"), retrain=False, iters=30) # Policy settings
        rl_policy3 = getCEMPolicy(Flight3, aircraft, os.path.join(here, "cem_F3.pt"), retrain=False, iters=30) # Policy settings
    else: 
        rl_policy1 = rl_policy2 = rl_policy3 = None

    # Flight 1
    results1 = trajectoryOptimization(Flight1, aircraft, makeController(controllerOption, Flight1, N, rl_policy1))

    Flight1.lambda_final = results1.lambda_final
    Flight1.phi_final = results1.phi_final
    Flight1.h_final = results1.h_final

    # Flight 2
    results2 = trajectoryOptimization(Flight2, aircraft, makeController(controllerOption, Flight2, N, rl_policy2))

    Flight2.lambda_final = results2.lambda_final
    Flight2.phi_final = results2.phi_final
    Flight2.h_final = results2.h_final

    # Flight 3
    results3 = trajectoryOptimization(Flight3, aircraft, makeController(controllerOption, Flight3, N, rl_policy3))

    Flight3.lambda_final = results3.lambda_final
    Flight3.phi_final = results3.phi_final
    Flight3.h_final = results3.h_final

    # Results

    print("Flight 1 Final Results")
    print(Flight1)
    print(f"Flight 1 Total Fuel Consumption: {results1.total_fuel:.2f} kg")
    print(f"Flight 1 Flight Duration: {results1.time:.2f} s")
    print("Flight 2 Final Results")
    print(Flight2)
    print(f"Flight 2 Total Fuel Consumption: {results2.total_fuel:.2f} kg")
    print(f"Flight 2 Flight Duration: {results2.time:.2f} s")
    print("Flight 3 Final Results")
    print(Flight3)
    print(f"Flight 3 Total Fuel Consumption: {results3.total_fuel:.2f} kg")
    print(f"Flight 3 Flight Duration: {results3.time:.2f} s")

    # Figures
    plotResults(results1, "Flight 1")
    #plotGeodeticResults(results1, "Flight 1")
    plotResults(results2, "Flight 2")
    #plotGeodeticResults(results2, "Flight 2")
    plotResults(results3, "Flight 3")
    #plotGeodeticResults(results3, "Flight 3")
    plt.show()

if __name__ == "__main__":
    main()
