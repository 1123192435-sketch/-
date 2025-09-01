import numpy as np
from scipy.optimize import least_squares

# 数据（模拟）
stations = np.array([[0, 0, 0], [100000, 0, 0], [0, 100000, 0], [0, 0, 100000]])
times = np.arange(0, 100, 5)  # 20历元
lambda_wave = 0.1903  # 波长(m)
# 相位数据（部分，完整数据由dist_i(t)/λ + N_i + noise生成）
phases = np.zeros((len(times), 4))  # 模拟生成，实际从接收机获取
true_pos0 = np.array([50000, 50000, 100000])
true_vel = np.array([100, 100, 100])
true_N = np.array([-1, 2, 3, 2])  # 真实模糊度，仅用于模拟
for i, t in enumerate(times):
    pos = true_pos0 + true_vel * t
    dists = np.linalg.norm(stations - pos, axis=1)
    phases[i] = dists / lambda_wave + true_N + np.random.normal(0, 0.01, 4)

# 单差分
ref = 0
SD_obs = phases[:, 1:] - phases[:, ref][:, np.newaxis]

def residual(params, stations, times, SD_obs, lambda_wave, fix_amb=None):
    pos0, vel = params[:3], params[3:6]
    amb = params[6:] if fix_amb is None else fix_amb
    res = []
    for i, t in enumerate(times):
        pos = pos0 + vel * t
        dists = np.linalg.norm(stations - pos, axis=1)
        SD_pred = (dists[1:] - dists[0]) / lambda_wave + amb
        res.extend(SD_pred - SD_obs[i])
    return np.array(res)

# 初始猜值（伪距粗定位）
init_pos0 = true_pos0 + np.random.normal(0, 100, 3)  # 假设粗误差~100m
init_vel = true_vel + np.random.normal(0, 0.1, 3)    # 粗误差~0.1m/s
init_guess = np.concatenate([init_pos0, init_vel, [0, 0, 0]])

# 浮点解
sol_float = least_squares(residual, init_guess, args=(stations, times, SD_obs, lambda_wave))
amb_float = sol_float.x[6:]

# 整数模糊度搜索
best_rss, second_rss, best_amb = float('inf'), float('inf'), None
for da1 in range(-5, 6):
    for da2 in range(-5, 6):
        for da3 in range(-5, 6):
            amb_cand = amb_float + [da1, da2, da3]
            sol_cand = least_squares(residual, sol_float.x[:6], args=(stations, times, SD_obs, lambda_wave, amb_cand))
            rss = np.sum(sol_cand.fun**2)
            if rss < best_rss:
                second_rss, best_rss = best_rss, rss
                best_amb = amb_cand
ratio = best_rss / second_rss

# 最终估计
sol_final = least_squares(residual, sol_float.x[:6], args=(stations, times, SD_obs, lambda_wave, best_amb))
pos0_est, vel_est = sol_final.x[:3], sol_final.x[3:]

# 预测
t_future = 200
pos_pred = pos0_est + vel_est * t_future
print(f"Estimated Position: {pos0_est}, Estimated Velocity: {vel_est}")
print(f"Predicted Position at t={t_future}s: {pos_pred}")

# 误差评估
errors = []
for t in times:
    pos_true = true_pos0 + true_vel * t
    pos_est = pos0_est + vel_est * t
    errors.append(np.linalg.norm(pos_est - pos_true))
max_error = max(errors)
pred_error = np.linalg.norm(pos_pred - (true_pos0 + true_vel * t_future))
print(f"Max Error over epochs: {max_error}, Prediction Error at t={t_future}s: {pred_error}")


