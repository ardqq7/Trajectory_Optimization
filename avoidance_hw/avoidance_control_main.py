# Arda Ceker 110200131
# Istanbul Technical University - Astronautical Engineering
# UCK 439E - Introduction to Optimal Control - Spring 2026 - Homework 2 

import numpy as np
import matplotlib.pyplot as plt
import os
import time
from scipy.integrate import solve_bvp
from math import sin, cos, atan2, sqrt, radians, degrees
from dataclasses import dataclass, field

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

# Data classes are used to store large number of data in a single parameter

@dataclass
class VehicleParameters:
    V: float # Velocity [m/s]
    obstacle_x: float # Obstacle X-Location [m]
    obstacle_y: float # Obstacle Y-Location [m]
    obstacle_r: float # Obstacle Radius [m]

@dataclass
class Mission:
    x_0: float # Initial X-Location [m]
    y_0: float # Initial Y-Location [m]
    psi_0: float # Initial Heading Angle [deg]
    x_d: float # Destination X-Location [m]
    y_d: float  # Destination Y-Location [m]

@dataclass
class State:
    x: float # X-Location [m]
    y: float # Y-Location [m]
    psi: float  # Heading Angle [deg]

@dataclass
class Control:
    u: float # Yaw Rate Control [deg/s]

@dataclass
class PMPSolution:
    time:  np.ndarray
    u:     np.ndarray
    lx:    np.ndarray
    ly:    np.ndarray
    lpsi:  np.ndarray
    tf:    float

@dataclass
class Results:
    time: float = None
    x_final: float = None
    y_final: float = None
    psi_final: float = None
    reached_target: bool = False

    time_history: list = field(default_factory=list)
    x_history: list = field(default_factory=list)
    y_history: list = field(default_factory=list)
    psi_history: list = field(default_factory=list)
    u_history: list = field(default_factory=list)
    distance_history: list = field(default_factory=list)
    obstacle_distance_history: list = field(default_factory=list)  

def createVehicleParameters():
    vehicle = VehicleParameters(
        V=10.0, # Constant Speed [m/s]
        obstacle_x = 60, # Obstacle X-Location [m]
        obstacle_y = 50, # Obstacle Y-Location [m]
        obstacle_r = 15 # Obstacle Radius [m]
    )
    return vehicle

def createMission(): # Location and destination definition
    mission = Mission(
        x_0 = 0, # Initial X-Location [m]
        y_0 = 50, # Initial Y-Location [m]
        psi_0 = 45, # Initial Heading Angle [deg]
        x_d = 120, # Destination X-Location [m]
        y_d = 50 # Destination Y-Location [m]
    )
    return mission

def vehicleDynamics(state, control, vehicle): # Defining states

    x_dot   = vehicle.V * cosd(state.psi) # State X-Location [m]
    y_dot   = vehicle.V * sind(state.psi) # State Y-Location [m]
    psi_dot = control.u # Control hEading angle [deg]

    return np.array([x_dot, y_dot, psi_dot]) # Control input assigned to the state

def solvePMP(mission, vehicle) -> PMPSolution:
    """
    Pontryagin Minimum Principle.
 
    Hamiltonian:
        H = L(x,u) + λ·f(x,u)
        L = 1 + 0.5·R·u² + barrier(x,y)
    Optimal control
        u* = –λψ / R,  clamp(±u_max)
    """
    V     = vehicle.V # Vehicle speed [m/s]
    R     = 2.0 # Control weight in Lagrangian (large R -> smooth u, small R -> bang-bang)
    u_max = 45.0 # Yaw rate saturation limit [deg/s]
 

    r_inf = vehicle.obstacle_r + 25.0 # Barrier influence radius [m]
    k_pen = 8.0 # Barrier penalty gain
 
    def barrier(x, y): # Obstacle barrier
        dx  = x - vehicle.obstacle_x # X-distance to obstacle center
        dy  = y - vehicle.obstacle_y # Y-distance to obstacle center
        d   = np.sqrt(dx**2 + dy**2) + 1e-9 # Euclidean distance (eps avoids div/0)
        return np.where(d < r_inf, 0.5 * k_pen * (r_inf - d)**2 / (r_inf**2),0.0) # Quadratic penalty inside influence zone
 
    def dbarrier_dx(x, y): # Obstacle barrier
        dx  = x - vehicle.obstacle_x
        dy  = y - vehicle.obstacle_y
        d   = np.sqrt(dx**2 + dy**2) + 1e-9
        return np.where(d < r_inf,-k_pen * (r_inf - d) / (r_inf**2) * (dx / d),0.0) # ∂barrier/∂x for costate dynamics
 
    def dbarrier_dy(x, y): # Obstacle barrier
        dx  = x - vehicle.obstacle_x
        dy  = y - vehicle.obstacle_y
        d   = np.sqrt(dx**2 + dy**2) + 1e-9
        return np.where(d < r_inf,-k_pen * (r_inf - d) / (r_inf**2) * (dy / d),0.0) # ∂barrier/∂y for costate dynamics
 
    tf_guess = np.hypot(mission.x_d - mission.x_0, mission.y_d - mission.y_0) / V * 1.4  # Initial guess
    N = 400 # Number of collocation nodes for BVP
    tau = np.linspace(0.0, 1.0, N) # Normalized time (real time = tau * tf)
 
    x_g   = mission.x_0 + (mission.x_d - mission.x_0) * tau     # Trajectory guess
    y_g   = mission.y_0 + (mission.y_d - mission.y_0) * tau + 25.0 * np.sin(np.pi * tau) # Arc above the obstacle as initial trajectory guess
    psi_g = np.full_like(tau, mission.psi_0) # Constant heading guess
 
    dx_tot = mission.x_d - mission.x_0
    dy_tot = mission.y_d - mission.y_0
    mag    = np.hypot(dx_tot, dy_tot) + 1e-9
    lx_g   = np.full_like(tau, -dx_tot / mag) # Costate initial guess pointing back from goal
    ly_g   = np.full_like(tau, -dy_tot / mag) # Costate initial guess pointing back from goal
    lpsi_g = np.zeros_like(tau) # Heading costate starts at zero
 
    Y_guess = np.vstack([x_g, y_g, psi_g, lx_g, ly_g, lpsi_g]) # Stack all six BVP variables row-wise
 
    def ode(tau, Y, p): # ODE solution
        tf = p[0] # Free parameter is final time
        x,   y,   psi  = Y[0], Y[1], Y[2] # Unpack state from solver
        lx,  ly,  lpsi = Y[3], Y[4], Y[5] # Unpack costate from solver
 
        u       = np.clip(-lpsi / R, -u_max, u_max) # Optimal control from PMP minimization
        psi_rad = np.deg2rad(psi) # Convert heading to rad for trig
        cp, sp  = np.cos(psi_rad), np.sin(psi_rad)
 
        # State derivatives
        x_dot   = V * cp
        y_dot   = V * sp
        psi_dot = u
 
        # Costate derivatives
        lx_dot   = -dbarrier_dx(x, y) # λ̇x = -∂H/∂x (only barrier depends on x)
        ly_dot   = -dbarrier_dy(x, y) # λ̇y = -∂H/∂y (only barrier depends on y)
        lpsi_dot = -(lx * (-sp) + ly * cp) * V * (np.pi / 180.0) # λ̇ψ = -∂H/∂ψ (deg→rad chain rule factor)
 
        return tf * np.vstack([x_dot, y_dot, psi_dot, lx_dot, ly_dot, lpsi_dot]) # Multiply by tf because of time rescaling τ∈[0,1]
 
    def bc(Ya, Yb, p):     # Boundary conditions (n=6 state + k=1 parameter)
        tf = p[0]
 
        x_f,  y_f,  psi_f  = Yb[0], Yb[1], Yb[2] # State at tf
        lx_f, ly_f, lpsi_f = Yb[3], Yb[4], Yb[5] # Costate at tf
 
        u_f     = np.clip(-lpsi_f / R, -u_max, u_max) # Optimal control evaluated at tf
        psi_rad = np.deg2rad(psi_f)
 
        # H(tf) = 0 Terminal time transversality
        H_f = (1.0
               + barrier(x_f, y_f)
               + 0.5 * R * u_f**2
               + lx_f * V * np.cos(psi_rad)
               + ly_f * V * np.sin(psi_rad)
               + lpsi_f * u_f)
 
        return np.array([ # 7 condition = 6 state + 1 parameter
            Ya[0] - mission.x_0, # x(0)   = x0
            Ya[1] - mission.y_0, # y(0)   = y0
            Ya[2] - mission.psi_0, # ψ(0)   = ψ0
            Yb[0] - mission.x_d, # x(tf)  = xd
            Yb[1] - mission.y_d, # y(tf)  = yd
            Yb[5], # λψ(tf) = 0  (λ(tf) free  → transversality)
            H_f,  # H(tf)  = 0  (tf free → transversality)
        ])  
 
    sol = solve_bvp( # BVP solver from library
        ode, bc, tau, Y_guess,
        p=np.array([tf_guess]),
        max_nodes=10000, # Maximum mesh nodes the solver may use
        tol=1e-3, # Relative tolerance for residual
        verbose=0 # Silent mode
    )
 
    if not sol.success:
        print(f"BVP not converged: {sol.message}")
    else:
        print(f"BVP Converged. tf = {sol.p[0]:.2f} s")
 
    tau_d = np.linspace(0.0, 1.0, 500) # Dense grid for output
    Y_d   = sol.sol(tau_d) # Evaluate continuous BVP solution on dense grid
    tf    = float(sol.p[0]) # Final time recovered from solver
    t_pmp = tau_d * tf # Convert τ back to physical time
 
    u_pmp = np.clip(-Y_d[5] / R, -u_max, u_max) # Optimal control trajectory u*(t)
 
    return PMPSolution(
        time  = t_pmp,
        u     = u_pmp,
        lx    = Y_d[3],
        ly    = Y_d[4],
        lpsi  = Y_d[5],
        tf    = tf,
    )
 
def createPMPController(pmp_sol): # Assigns all PMP controller properties to the controller
    state_t = {"t": 0.0, "dt": 0.1} # Closure-local sim clock (mutable dict needed since nonlocal not used)
    def controller(state, mission, vehicle):
        t = state_t["t"] # Current sim time inside the closure
        if t <= pmp_sol.time[-1]:
            u = float(np.interp(t, pmp_sol.time, pmp_sol.u)) # Look up precomputed u*(t) via linear interpolation
        else:
            u = 0.0 # After tf hold zero control (no further turning)
        state_t["t"] += state_t["dt"] # Advance internal clock for next call
        return Control(u=u)
    return controller

def pmpControlFunction(state, mission, vehicle):

    V   = vehicle.V
    R   = 0.05
    u_max = 45.0

    dx  = mission.x_d - state.x # Costate to the destination
    dy  = mission.y_d - state.y
    mag = sqrt(dx**2 + dy**2) + 1e-9

    lx   = -dx / mag   # λx ≈ -∂φ/∂x  (terminal cost gradient)
    ly   = -dy / mag   # λy ≈ -∂φ/∂y
    lpsi = ( lx * sind(state.psi) - ly * cosd(state.psi)) * V * (3.14159 / 180.0) * 0.5   

    u = max(-u_max, min(u_max, -lpsi / R)) # PMP optimal control: u* = -λψ / R

    return Control(u=u)

def _rl_obs(state: State, mission: Mission, vehicle: VehicleParameters): # RL obstacle watching vector
    return np.array([
        (mission.x_d - state.x) / 100.0, # Normalized X-distance to target
        (mission.y_d - state.y) / 100.0, # Normalized Y-distance to target
        sind(state.psi), cosd(state.psi), # Heading as sin/cos (avoids ±180 discontinuity)
        (vehicle.obstacle_x - state.x) / 100.0, # Normalized X-distance to obstacle
        (vehicle.obstacle_y - state.y) / 100.0, # Normalized Y-distance to obstacle
    ])
 
_OBS_DIM = 6 # Observation vector dimension
_HID     = 64 # Hidden layer width
 
def _mlp_init(out_dim, rng): # Xavier-initialized 2-hidden-layer MLP
    def x(in_d, out_d): return rng.randn(in_d, out_d) * np.sqrt(1.0/in_d) # Xavier scaling
    return {"W1": x(_OBS_DIM, _HID), "b1": np.zeros(_HID),
            "W2": x(_HID, _HID),     "b2": np.zeros(_HID),
            "W3": x(_HID, out_dim),  "b3": np.zeros(out_dim)}
 
def _mlp_fwd(p, o): # Forward pass through tanh-MLP, returns output and activation cache
    if o.ndim == 1: o = o[None, :] # Promote single sample to batch shape (1, OBS_DIM)
    z1 = o @ p["W1"] + p["b1"]; h1 = np.tanh(z1) # Layer 1
    z2 = h1 @ p["W2"] + p["b2"]; h2 = np.tanh(z2) # Layer 2
    y  = h2 @ p["W3"] + p["b3"] # Linear output layer
    return y, (o, h1, h2) # Cache used for backprop
 
def _mlp_bwd(p, cache, dy): # Backprop through MLP; dy is gradient of loss w.r.t. output
    o, h1, h2 = cache
    dW3 = h2.T @ dy; db3 = dy.sum(0) # Output layer gradients
    dh2 = dy @ p["W3"].T;  dz2 = dh2 * (1 - h2**2) # Backprop through tanh (derivative = 1 - tanh²)
    dW2 = h1.T @ dz2; db2 = dz2.sum(0) # Layer 2 gradients
    dh1 = dz2 @ p["W2"].T; dz1 = dh1 * (1 - h1**2) # Backprop through tanh again
    dW1 = o.T @ dz1;  db1 = dz1.sum(0) # Layer 1 gradients
    return {"W1":dW1, "b1":db1, "W2":dW2, "b2":db2, "W3":dW3, "b3":db3}
 
def _adam_init(params): # Adam optimizer state (1st and 2nd moments + step counter per tensor)
    return {k:{"m":np.zeros_like(v),"v":np.zeros_like(v),"t":0} for k,v in params.items()}
 
def _adam_step(params, grads, state, lr): # Standard Adam update with bias correction
    b1, b2, eps = 0.9, 0.999, 1e-8 # Adam hyperparameters (momentum, RMS, numerical eps)
    for k in params:
        st = state[k]; st["t"] += 1 # Increment timestep counter
        st["m"] = b1*st["m"] + (1-b1)*grads[k] # Update biased 1st moment estimate
        st["v"] = b2*st["v"] + (1-b2)*grads[k]**2 # Update biased 2nd moment estimate
        mh = st["m"] / (1 - b1**st["t"]); vh = st["v"] / (1 - b2**st["t"]) # Bias-corrected moments
        params[k] -= lr * mh / (np.sqrt(vh) + eps) # Parameter step
 
def _rl_step_env(s, u, vehicle, dt): # RK4 dynamics step on a (x,y,psi) numpy array (training env)
    x, y, psi = s
    V = vehicle.V
    def f(xx, yy, pp):
        return V*cos(radians(pp)), V*sin(radians(pp)), u
    k1 = f(x, y, psi)
    k2 = f(x+0.5*dt*k1[0], y+0.5*dt*k1[1], psi+0.5*dt*k1[2])
    k3 = f(x+0.5*dt*k2[0], y+0.5*dt*k2[1], psi+0.5*dt*k2[2])
    k4 = f(x+dt*k3[0],     y+dt*k3[1],     psi+dt*k3[2])
    return np.array([x + dt/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]),y + dt/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1]),psi + dt/6*(k1[2]+2*k2[2]+2*k3[2]+k4[2])]) # Standard RK4 weighted average
 
def _rollout(pi, vf, log_std, mission, vehicle, dt, max_steps, tol_pos,explore=True, rng=None): # Run one episode and collect transitions for PPO update
    if rng is None: rng = np.random
    U_MAX = 45.0 # Action scale (same as u_max elsewhere)
    s = np.array([mission.x_0, mission.y_0, mission.psi_0]) # Reset to mission initial state
    obs_buf, act_buf, logp_buf, rew_buf, val_buf = [], [], [], [], [] # Per-step buffers
    reached = crashed = False
 
    for _ in range(max_steps):
        state_obj = State(x=s[0], y=s[1], psi=s[2]) # Wrap ndarray state into dataclass for obs function
        o = _rl_obs(state_obj, mission, vehicle)
        mu, _ = _mlp_fwd(pi, o); mu = mu[0, 0] # Policy mean (Gaussian)
        std = np.exp(log_std) # Policy std (learned scalar)
        a = mu + std*rng.randn() if explore else mu # Stochastic sample during training, deterministic at eval
        logp = -0.5*((a-mu)/std)**2 - log_std - 0.5*np.log(2*np.pi) # Gaussian log-prob of sampled action
        v, _ = _mlp_fwd(vf, o); v = v[0, 0] # Value function estimate V(s)
 
        u = float(np.clip(a, -1.0, 1.0)) * U_MAX # Map action ∈[-1,1] to yaw rate command [deg/s]
        s_next = _rl_step_env(s, u, vehicle, dt) # Advance one RK4 step
 
        d_t = sqrt((s_next[0]-mission.x_d)**2 + (s_next[1]-mission.y_d)**2) # New distance to target
        d_o = sqrt((s_next[0]-vehicle.obstacle_x)**2 + (s_next[1]-vehicle.obstacle_y)**2) # New distance to obstacle
        d_t_old = sqrt((s[0]-mission.x_d)**2 + (s[1]-mission.y_d)**2) # Old distance to target (for reward shaping)
        reached = d_t < tol_pos; crashed = d_o < vehicle.obstacle_r # Terminal flags
 
        # Reward
        r = (d_t_old - d_t) * 0.5 - 0.05 # Progress bonus minus time penalty per step
        if d_o < vehicle.obstacle_r:
            r -= 10.0 # Strong penalty inside obstacle
        elif d_o < vehicle.obstacle_r + 5.0:
            r -= 0.5 * (vehicle.obstacle_r + 5.0 - d_o) # Soft penalty within 5 m buffer
        if reached: r += 50.0 # Terminal goal bonus
        if crashed: r -= 50.0 # Terminal crash penalty
 
        obs_buf.append(o); act_buf.append(a); logp_buf.append(logp)
        rew_buf.append(r); val_buf.append(v)
        s = s_next
        if reached or crashed: break # Episode termination
 
    gamma, lam = 0.99, 0.95 # Discount factor and GAE smoothing
    val_buf.append(0.0) # Bootstrap value at terminal step = 0
    adv = np.zeros(len(rew_buf)); last = 0.0 # GAE accumulator
    for t in reversed(range(len(rew_buf))):
        delta = rew_buf[t] + gamma*val_buf[t+1] - val_buf[t] # TD residual
        last = delta + gamma*lam*last # GAE recursion
        adv[t] = last
    ret = adv + np.array(val_buf[:-1]) # Returns = advantages + values (target for value function)
 
    return {"obs":np.array(obs_buf), "act":np.array(act_buf),
            "logp":np.array(logp_buf), "adv":adv, "ret":ret,
            "ep_len":len(rew_buf), "ep_ret":float(np.sum(rew_buf)),
            "reached":reached, "crashed":crashed}
 
def _ppo_update(pi, vf, log_std, pi_adam, vf_adam, batch,
                clip=0.2, ent_coef=0.005, epochs=6, mb_size=64): # PPO clipped-objective update
    obs, act, old_lp = batch["obs"], batch["act"], batch["logp"]
    adv, ret = batch["adv"], batch["ret"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8) # Normalize advantages (standard PPO trick)
    N = len(obs)
    log_std_cur = log_std
 
    for _ in range(epochs): # Multiple passes over the same batch
        idx = np.random.permutation(N) # Shuffle once per epoch
        for start in range(0, N, mb_size):
            mb = idx[start:start+mb_size] # Mini-batch indices
            o_mb, a_mb, oldlp_mb = obs[mb], act[mb], old_lp[mb]
            adv_mb, ret_mb = adv[mb], ret[mb]
 
            mu, pi_cache = _mlp_fwd(pi, o_mb); mu = mu[:, 0] # Current policy mean on minibatch
            std = np.exp(log_std_cur)
            new_lp = -0.5*((a_mb-mu)/std)**2 - log_std_cur - 0.5*np.log(2*np.pi) # Log-prob under new policy
            ratio = np.exp(new_lp - oldlp_mb) # Importance ratio π_new/π_old
            clipped = np.clip(ratio, 1-clip, 1+clip) # PPO clip
 
            use_unclipped = (ratio*adv_mb) <= (clipped*adv_mb) # Only decreasing gradient
            d_obj_dlp = np.where(use_unclipped, adv_mb*ratio, 0.0) # Gradient flows only through the active min branch
            d_loss_dlp = -d_obj_dlp # We minimize negative objective
 
            d_lp_dmu = (a_mb - mu) / (std**2) # ∂new_lp/∂μ = (a-μ)/σ²
            d_loss_dmu = d_loss_dlp * d_lp_dmu # Chain rule
            dy_pi = d_loss_dmu[:, None] / len(mb) # Average over minibatch and reshape for MLP backward
            g_pi = _mlp_bwd(pi, pi_cache, dy_pi) # Policy gradients via backprop
 
            d_lp_dlogstd = ((a_mb-mu)**2 / std**2) - 1.0 # ∂new_lp/∂log_σ
            d_loss_dlogstd = (d_loss_dlp * d_lp_dlogstd).mean() - ent_coef # Add entropy bonus (encourages exploration)
            log_std_cur = float(np.clip(log_std_cur - 1e-3*d_loss_dlogstd, -2.0, 0.5)) # Manual SGD step, clip to keep σ in sane range
 
            # Value MSE
            v_pred, vf_cache = _mlp_fwd(vf, o_mb); v_pred = v_pred[:, 0]
            d_v = 2*(v_pred - ret_mb) / len(mb) # ∂MSE/∂V = 2(V-ret)
            g_vf = _mlp_bwd(vf, vf_cache, d_v[:, None]) # Value-net gradients
 
            _adam_step(pi, g_pi, pi_adam, lr=3e-4) # Adam step on policy network
            _adam_step(vf, g_vf, vf_adam, lr=1e-3) # Adam step on value network (higher LR is standard)
 
    return log_std_cur # Return updated log_σ to persist across iters
 
def trainRLPolicy(mission, vehicle, iters=200, eps_per_iter=6, seed=42, verbose=True): # PPO Train
    rng = np.random.RandomState(seed) # Seeded RNG for reproducibility
    pi = _mlp_init(1, rng); vf = _mlp_init(1, rng) # Separate policy and value networks
    log_std = np.log(0.5) # Initial exploration std (σ = 0.5)
    pi_adam, vf_adam = _adam_init(pi), _adam_init(vf) # Optimizer states
    dt, max_steps, tol = 0.1, 250, 2.0 # Training-env timestep, horizon (25 s), target tolerance
 
    if verbose:
        print(f"RL is training {iters} iter × {eps_per_iter} episod")
    t0 = time.time() # Wall-clock for training duration
 
    for it in range(iters):
        all_o, all_a, all_lp, all_adv, all_ret = [], [], [], [], [] # Aggregate buffers across episodes
        ep_rets, ep_lens, n_reach, n_crash = [], [], 0, 0 # Iteration statistics
        for _ in range(eps_per_iter):
            roll = _rollout(pi, vf, log_std, mission, vehicle, dt, max_steps, tol,explore=True, rng=rng) # One stochastic rollout
            all_o.append(roll["obs"]); all_a.append(roll["act"])
            all_lp.append(roll["logp"]); all_adv.append(roll["adv"])
            all_ret.append(roll["ret"])
            ep_rets.append(roll["ep_ret"]); ep_lens.append(roll["ep_len"])
            n_reach += int(roll["reached"]); n_crash += int(roll["crashed"])
        batch = {"obs":np.concatenate(all_o), "act":np.concatenate(all_a),
                 "logp":np.concatenate(all_lp), "adv":np.concatenate(all_adv),
                 "ret":np.concatenate(all_ret)} # Concatenate all episodes into one big batch
        log_std = _ppo_update(pi, vf, log_std, pi_adam, vf_adam, batch) # PPO update step
 
        if verbose and (it % 20 == 0 or it == iters-1): # Print progress every 20 iters and at end
            print(f"  iter {it:3d} | R̄ {np.mean(ep_rets):+7.2f} | "
                  f"len̄ {np.mean(ep_lens):5.1f} | reach {n_reach}/{eps_per_iter} | "
                  f"crash {n_crash}/{eps_per_iter} | σ {np.exp(log_std):.3f}")
 
    if verbose:
        print(f"RL Trained ({time.time()-t0:.1f} s)")
    return {"pi": pi, "vf": vf, "log_std": log_std} # Return trained policy and value networks
 
 
def createRLController(policy): # Trained PPO integrated into the RL controller
    pi = policy["pi"] # Only policy net is needed at inference time
    U_MAX = 45.0
    def controller(state, mission, vehicle):
        o = _rl_obs(state, mission, vehicle) # Build observation from current state
        mu, _ = _mlp_fwd(pi, o) # Policy network forward pass (deterministic at eval, use μ directly)
        a = float(np.clip(mu[0, 0], -1.0, 1.0)) # Clip action to valid range
        return Control(u=a * U_MAX) # Scale to yaw rate command [deg/s]
    return controller

def proportionalController(state, mission, vehicle):

    # Target aiming
    psi_desired = atan2d(mission.y_d - state.y, mission.x_d - state.x) # Heading angle to the destination
    psi_error = wrap180(psi_desired - state.psi)

    # Proportional gain [deg/s per deg]
    K_psi = 1.5
    u_track = K_psi * psi_error

    # Avoiding from obstacle algorithm

    dx_obs = vehicle.obstacle_x - state.x
    dy_obs = vehicle.obstacle_y - state.y
    distance_obstacle = sqrt(dx_obs**2 + dy_obs**2)

    angle_to_obstacle = atan2d(dy_obs, dx_obs)  
    angle_diff = wrap180(angle_to_obstacle - state.psi) # Angle difference between obstacle and heading anlge

    avoidance_direction = -1.0 if angle_diff > 0 else 1.0 # Obstacle on left - negative u turn right and opposite

    K_avoid = 40.0 # Avoiding gain [deg/s]
    u_avoid = avoidance_direction * K_avoid # Control input

    # Blending control
    safety_radius   = vehicle.obstacle_r + 8.0   # [m]  kesin güvenli mesafe
    influence_radius = vehicle.obstacle_r + 30.0  # [m]  etkinin başladığı mesafe

    if distance_obstacle <= safety_radius:
        # When close to the obstacle
        blend = 1.0
    elif distance_obstacle >= influence_radius: # When far away from the obstacle
        blend = 0.0
    else: # Goal to get close to de destination by smooth transition
        blend = (influence_radius - distance_obstacle) / (influence_radius - safety_radius)
        blend = blend ** 2

    # Aplling blending control
    u = (1.0 - blend) * u_track + blend * u_avoid

    # Control limit

    u_max = 45.0  # [deg/s]
    u = max(-u_max, min(u_max, u))

    return Control(u=u)

def updateStateRK4(state, control, vehicle, dt): # Time Propagation with Runge Kutte 4th Order

    def f(x, y, psi):
        s = State(x=x, y=y, psi=psi) # State assigned in a single parameter
        Xd = vehicleDynamics(s, control, vehicle) # State - dot calculation
        return Xd[0], Xd[1], Xd[2]

    x0, y0, psi0 = state.x, state.y, state.psi # Previous data for time propagation

    k1x, k1y, k1p = f(x0, y0, psi0) # k1

    k2x, k2y, k2p = f( # k2
        x0 + 0.5 * dt * k1x,
        y0 + 0.5 * dt * k1y,
        psi0 + 0.5 * dt * k1p)

    k3x, k3y, k3p = f( # k3
        x0 + 0.5 * dt * k2x,
        y0 + 0.5 * dt * k2y,
        psi0 + 0.5 * dt * k2p)

    k4x, k4y, k4p = f( # k4
        x0 + dt * k3x,
        y0 + dt * k3y,
        psi0 + dt * k3p)

    state.x   = x0   + (dt / 6.0) * (k1x + 2*k2x + 2*k3x + k4x) # X update in time
    state.y   = y0   + (dt / 6.0) * (k1y + 2*k2y + 2*k3y + k4y) # Y update in time
    state.psi = wrap360(psi0 + (dt / 6.0) * (k1p + 2*k2p + 2*k3p + k4p)) # Psi update in time

    return state

def trajectorySimulation(mission, vehicle, controller):

    results = Results()

    state = State( # Asssigning initial state
        x = mission.x_0,
        y = mission.y_0,
        psi = wrap360(mission.psi_0))

    time    = 0.0 # Initial time [s]
    dt      = 0.1 # Time step [s]
    max_time = 100 # Upper time limit [s]

    tol_pos = 1  # Position tolerance to the destination point [m]

    while True:

        control = controller(state, mission, vehicle) # Calculate control for current state

        state = updateStateRK4(state, control, vehicle, dt) # Propagate in time dt of the current state with respect to control input

        time += dt # Time update

        distance_to_target = sqrt( (state.x - mission.x_d)**2 + (state.y - mission.y_d)**2 ) # Calculation on distance to the target
        distance_to_obstacle = sqrt( (state.x - vehicle.obstacle_x)**2 + (state.y - vehicle.obstacle_y)**2 ) # Calculation on distance to the obstacle

        # Data storage in class
        results.time_history.append(time)
        results.x_history.append(state.x)
        results.y_history.append(state.y)
        results.psi_history.append(state.psi)
        results.u_history.append(control.u)
        results.distance_history.append(distance_to_target)
        results.obstacle_distance_history.append(distance_to_obstacle)

        # Update results
        results.time      = time
        results.x_final   = state.x
        results.y_final   = state.y
        results.psi_final = state.psi

        # End condition
        if distance_to_target < tol_pos: # If the distance to the destination is less than defined tolerance 
            results.reached_target = True 
            print("Arrived to the destination.")
            break # Exits from the while loop

        if time >= max_time: # If upper defined time limit is exceeded
            print("Time exceed the upper time limit")
            break # Exits from the while loop

    return results

def plotResults(results, mission, vehicle): # Plots simulation data

    theta = np.linspace(0, 2 * np.pi, 200) # Obstacle r,theta
    obs_x = vehicle.obstacle_x + vehicle.obstacle_r * np.cos(theta) # Obstacle r,theta
    obs_y = vehicle.obstacle_y + vehicle.obstacle_r * np.sin(theta) # Obstacle r,theta

    fig, axes = plt.subplots(1, 3, figsize=(15, 8))
    fig.suptitle("Simulation Results", fontsize=14, fontweight='bold')

    # Trajectory Plot in X-Y
    ax1 = axes[0]
    ax1.plot(results.x_history, results.y_history,color='g', linewidth=2, label='Trajectory', zorder=3)
    ax1.plot(mission.x_0, mission.y_0,'bo', markersize=10, label='Start', zorder=5)
    ax1.plot(mission.x_d, mission.y_d,'k*', markersize=14, label='Destination', zorder=5)
    ax1.plot(obs_x, obs_y, color='r', alpha=0.4, label='Obstacle')
    ax1.set_xlabel('X [m]')
    ax1.set_ylabel('Y [m]')
    ax1.set_title('Trajectory')
    ax1.axis('equal')
    ax1.grid(True, alpha=0.4)
    ax1.legend(loc='upper right', fontsize=8)

    # Heading angle change in time
    ax2 = axes[1]
    ax2.plot(results.time_history, results.psi_history,color='c', linewidth=1.5)
    ax2.set_xlabel('Time [s]')
    ax2.set_ylabel('\psi [deg]')
    ax2.set_title('Heading Angle vs Time')
    ax2.grid(True, alpha=0.4)

    # Control inputs in time
    ax3 = axes[2]
    ax3.plot(results.time_history, results.u_history,color='m', linewidth=1.5)
    ax3.axhline(y=0, color='black', linewidth=0.8, linestyle='--')
    ax3.set_xlabel('Time [s]')
    ax3.set_ylabel('u [deg/s]')
    ax3.set_title('Control Input vs Time')
    ax3.grid(True, alpha=0.4)

    plt.tight_layout()

def main(): # Main function

    os.system('cls')
    plt.close('all')

    vehicle = createVehicleParameters() # Gathering vehicle parameters
    mission = createMission() # Gathering the mission

    results = trajectorySimulation(mission, vehicle, proportionalController) # Calling simulation function
    min_obs_dist = min(results.obstacle_distance_history)
    margin = min_obs_dist - vehicle.obstacle_r

    print("\n// Final Results \\")
    print(f" Final X-Location              : {results.x_final:.1f} m")
    print(f" Final Y-Location              : {results.y_final:.1f} m")
    print(f" Final Heading Angle           : {results.psi_final:.1f} deg")
    print(f" Total Time                    : {results.time:.2f} s")
    print(f" Minimum Distatnce to obstacle : {margin:.2f} m")

    plotResults(results, mission, vehicle)
    plt.show()

    pmp_sol        = solvePMP(mission, vehicle)
    pmp_controller = createPMPController(pmp_sol)

    results = trajectorySimulation(mission, vehicle, pmp_controller)
    min_obs_dist = min(results.obstacle_distance_history)
    margin = min_obs_dist - vehicle.obstacle_r

    print("\n// PMP Final Results \\")
    print(f" Final X-Location              : {results.x_final:.1f} m")
    print(f" Final Y-Location              : {results.y_final:.1f} m")
    print(f" Final Heading Angle           : {results.psi_final:.1f} deg")
    print(f" Total Time                    : {results.time:.2f} s")
    print(f" Minimum Distatnce to obstacle : {margin:.2f} m")

    plotResults(results, mission, vehicle)
    plt.show()

    rl_policy = trainRLPolicy(mission, vehicle, iters=200, eps_per_iter=6, seed=42)
    results = trajectorySimulation(mission, vehicle, createRLController(rl_policy))
    min_obs_dist = min(results.obstacle_distance_history)
    margin = min_obs_dist - vehicle.obstacle_r

    print("\n// RL Final Results \\")
    print(f" Final X-Location              : {results.x_final:.1f} m")
    print(f" Final Y-Location              : {results.y_final:.1f} m")
    print(f" Final Heading Angle           : {results.psi_final:.1f} deg")
    print(f" Total Time                    : {results.time:.2f} s")
    print(f" Minimum Distatnce to obstacle : {margin:.2f} m")

    plotResults(results, mission, vehicle)
    plt.show()

if __name__ == "__main__":
    main()