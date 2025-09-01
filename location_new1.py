import numpy as np
from scipy.optimize import least_squares
from itertools import product

# Constants
c = 3e8
f = 1.57542e9
lambda_ = c / f

# Stations with larger separation
stations = np.array([
    [0, 0, 0],
    [100000, 0, 0],
    [0, 100000, 0],
    [0, 0, 100000]
])

# Time
t = np.linspace(0, 100, 20)

# True params
v_true = np.array([100, 100, 100])
pos0_true = np.array([50000, 50000, 100000])

true_positions = pos0_true + np.outer(t, v_true)

# Phases
num_epochs = len(t)
num_stations = len(stations)

true_phases = np.zeros((num_epochs, num_stations))
for i in range(num_epochs):
    dists = np.linalg.norm(true_positions[i] - stations, axis=1)
    true_phases[i] = dists / lambda_

ambiguities = np.random.randint(-10, 10, size=num_stations)
noise_std = 0.01
observed_phases = true_phases + ambiguities + np.random.normal(0, noise_std, (num_epochs, num_stations))

# Reference station
ref = 0

# Observed SD
observed_sd = observed_phases[:, 1:] - observed_phases[:, [ref]]

# Residuals function for SD
def residuals_sd(params, t, stations, observed_sd, lambda_):
    pos0 = params[:3]
    v = params[3:6]
    delta_N = params[6:]
    
    res = []
    ref_station = stations[0]
    other_stations = stations[1:]
    for i in range(len(t)):
        pos = pos0 + t[i] * v
        dist_ref = np.linalg.norm(pos - ref_station)
        dists_other = np.linalg.norm(pos - other_stations, axis=1)
        predicted_sd = (dists_other - dist_ref) / lambda_ + delta_N
        res.append(predicted_sd - observed_sd[i])
    
    return np.concatenate(res)

# Initial guess
initial_pos0 = pos0_true + np.random.normal(0, 10, 3)  # 10m error
initial_v = v_true + np.random.normal(0, 0.1, 3)  # small
initial_delta_N = np.zeros(num_stations - 1)

initial_params = np.concatenate([initial_pos0, initial_v, initial_delta_N])

# Float solution
res_float = least_squares(residuals_sd, initial_params, args=(t, stations, observed_sd, lambda_), method='trf')

est_pos0_float = res_float.x[:3]
est_v_float = res_float.x[3:6]
est_delta_N_float = res_float.x[6:]

print("Float delta ambiguities:", est_delta_N_float)

# Integer search
search_range = range(-2, 3)

candidates = []
for i in range(num_stations - 1):
    center = round(est_delta_N_float[i])
    cand = [center + d for d in search_range]
    candidates.append(cand)

all_combos = list(product(*candidates))
print("Number of candidates:", len(all_combos))

# RSS function
def compute_rss_sd(pos0, v, fixed_delta_N, t, stations, observed_sd, lambda_):
    res = []
    ref_station = stations[0]
    other_stations = stations[1:]
    for i in range(len(t)):
        pos = pos0 + t[i] * v
        dist_ref = np.linalg.norm(pos - ref_station)
        dists_other = np.linalg.norm(pos - other_stations, axis=1)
        predicted_sd = (dists_other - dist_ref) / lambda_ + fixed_delta_N
        res.append(predicted_sd - observed_sd[i])
    return np.sum(np.square(np.concatenate(res)))

# Find best
best_rss = np.inf
best_delta_N = None

for combo in all_combos:
    delta_cand = np.array(combo)
    rss = compute_rss_sd(est_pos0_float, est_v_float, delta_cand, t, stations, observed_sd, lambda_)
    if rss < best_rss:
        best_rss = rss
        best_delta_N = delta_cand

print("Best delta N:", best_delta_N)

# Fixed optimization
def residuals_fixed_sd(params, t, stations, observed_sd, lambda_, fixed_delta_N):
    pos0 = params[:3]
    v = params[3:]
    
    res = []
    ref_station = stations[0]
    other_stations = stations[1:]
    for i in range(len(t)):
        pos = pos0 + t[i] * v
        dist_ref = np.linalg.norm(pos - ref_station)
        dists_other = np.linalg.norm(pos - other_stations, axis=1)
        predicted_sd = (dists_other - dist_ref) / lambda_ + fixed_delta_N
        res.append(predicted_sd - observed_sd[i])
    
    return np.concatenate(res)

res_fixed = least_squares(residuals_fixed_sd, np.concatenate([est_pos0_float, est_v_float]), args=(t, stations, observed_sd, lambda_, best_delta_N), method='trf')

est_pos0 = res_fixed.x[:3]
est_v = res_fixed.x[3:]

# Estimated positions
estimated_positions = est_pos0 + np.outer(t, est_v)

# Errors
errors = np.linalg.norm(estimated_positions - true_positions, axis=1)

# Output
print("True initial position:", pos0_true)
print("Estimated initial position:", est_pos0)
print("True velocity:", v_true)
print("Estimated velocity:", est_v)
print("True ambiguities:", ambiguities)
print("True delta N:", ambiguities[1:] - ambiguities[0])
print("Estimated delta N:", best_delta_N)
print("Position errors per epoch (m):", errors)
print("Max error:", np.max(errors))
print("All errors < 10m:", np.all(errors < 10))