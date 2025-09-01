import numpy as np
from scipy.optimize import least_squares
import matplotlib.pyplot as plt

# KeplerOrbit类（不变）
class KeplerOrbit:
    def __init__(self, a, e, i, Omega, omega, f0, mu=3.986004418e14):
        self.a = a
        self.e = e
        self.i = np.deg2rad(i)
        self.Omega = np.deg2rad(Omega)
        self.omega = np.deg2rad(omega)
        self.f0 = np.deg2rad(f0)
        self.mu = mu
        self.p = a * (1 - e**2)
        self.h = np.sqrt(mu * self.p)

    def solve_ecc_anomaly(self, M):
        E = M
        for _ in range(10):
            E = M + self.e * np.sin(E)
        return E

    def position_velocity(self, t, t0=0):
        sin_f0 = np.sin(self.f0)
        cos_f0 = np.cos(self.f0)
        E0 = np.arctan2(np.sqrt(1 - self.e**2) * sin_f0, self.e + cos_f0)
        M0 = E0 - self.e * np.sin(E0)
        n = np.sqrt(self.mu / self.a**3)
        M = n * (t - t0) + M0
        E = self.solve_ecc_anomaly(M)
        sin_f = np.sin(E) * np.sqrt(1 - self.e**2) / (1 - self.e * np.cos(E))
        cos_f = (np.cos(E) - self.e) / (1 - self.e * np.cos(E))
        f = np.arctan2(sin_f, cos_f)
        r = self.p / (1 + self.e * cos_f)
        x_orb = r * cos_f
        y_orb = r * sin_f
        z_orb = 0
        dr_dt = (self.h * self.e / self.p) * np.sin(f)
        df_dt = self.h / r**2
        vx_orb = dr_dt * cos_f - r * sin_f * df_dt
        vy_orb = dr_dt * sin_f + r * cos_f * df_dt
        vz_orb = 0
        cO, sO = np.cos(self.Omega), np.sin(self.Omega)
        cw, sw = np.cos(self.omega), np.sin(self.omega)
        ci, si = np.cos(self.i), np.sin(self.i)
        R = np.array([
            [cO*cw - sO*sw*ci, -cO*sw - sO*cw*ci, sO*si],
            [sO*cw + cO*sw*ci, -sO*sw + cO*cw*ci, -cO*si],
            [sw*si, cw*si, ci]
        ])
        pos = R @ np.array([x_orb, y_orb, z_orb])
        vel = R @ np.array([vx_orb, vy_orb, vz_orb])
        return pos, vel

# 残差函数
def residual(params, stations, times, SD_obs, lambda_wave, fix_amb=None):
    a, e, i, Omega, omega, f0 = params[:6]
    amb = params[6:] if fix_amb is None else fix_amb
    orbit = KeplerOrbit(a, e, i, Omega, omega, f0)
    res = []
    for i, t in enumerate(times):
        pos, _ = orbit.position_velocity(t)
        dists = np.linalg.norm(stations - pos, axis=1)
        SD_pred = (dists[1:] - dists[0]) / lambda_wave + amb
        res.extend(SD_pred - SD_obs[i])
    return np.array(res)

# PDOP计算函数（修正以避免nan）
def compute_pdop(pos, stations):
    H = np.zeros((3, 3))  # 单差分设计矩阵（简化，3个基站差分）
    ref_station = stations[0]
    for i in range(1, 4):
        delta = pos - stations[i]
        dist = np.linalg.norm(delta)
        delta_ref = pos - ref_station
        dist_ref = np.linalg.norm(delta_ref)
        if dist > 0 and dist_ref > 0:
            H[i-1] = (delta / dist - delta_ref / dist_ref)
    try:
        H_inv = np.linalg.inv(H.T @ H)
        pdop = np.sqrt(np.trace(H_inv))
    except np.linalg.LinAlgError:
        pdop = np.nan  # 奇异矩阵返回nan
    return pdop

# 数据生成（增加历元到50，降低噪声）
stations = np.array([[0,0,0], [100000,0,0], [0,100000,0], [0,0,100000]])
times = np.arange(0, 250, 5)  # 50历元，跨度250秒
lambda_wave = 0.1903
noise_std = 0.001  # 降低到0.001周期（RTK级）
true_a, true_e, true_i, true_Omega, true_omega, true_f0 = 6771000, 0.001, 51.6, 0, 0, 0
true_orbit = KeplerOrbit(true_a, true_e, true_i, true_Omega, true_omega, true_f0)
true_N = np.array([-1, 2, 3, 2])
phases = np.zeros((len(times), 4))
for i, t in enumerate(times):
    pos, _ = true_orbit.position_velocity(t)
    dists = np.linalg.norm(stations - pos, axis=1)
    phases[i] = dists / lambda_wave + true_N + np.random.normal(0, noise_std, 4)
SD_obs = phases[:, 1:] - phases[:, 0][:, np.newaxis]

# 初始猜（改进：用伪距粗定位）
init_pos = np.array([0.0, 0.0, 0.0])  # 粗略初始位置，使用 NumPy 数组
for j, t in enumerate(times[:3]):  # 用前3历元三角测量
    dists = phases[j] * lambda_wave  # 伪距（忽略N），使用对应历元
    for i in range(1, 4):
        delta = init_pos - stations[i]
        norm_delta = np.linalg.norm(delta)
        if norm_delta > 0:  # 避免除零
            init_pos -= 0.1 * (norm_delta - dists[i]) * (delta / norm_delta)
# 注意：init_pos 计算了但未使用，如果你不需要，可以注释掉以上循环以加速
init_params = [6771000 + 100, 0.001, 51.6, 0, 0, 0, 0, 0, 0]  # 更接近真实

# 浮点解
sol_float = least_squares(
    residual, 
    init_params, 
    args=(stations, times, SD_obs, lambda_wave), 
    bounds=([6371000, 0, 0, -180, -180, -180, -np.inf, -np.inf, -np.inf], 
            [1e8, 1, 180, 180, 180, 180, np.inf, np.inf, np.inf]),
    ftol=1e-12, xtol=1e-12  # 提高收敛精度
)

# 模糊度搜索（增强：更大范围+统计检验），缩小范围到 -5~5 以加速
amb_float = sol_float.x[6:]
best_rss, second_rss, best_amb = float('inf'), float('inf'), None
candidates = []
for da1 in range(-5, 6):  # 缩小范围，加速运行
    for da2 in range(-5, 6):
        for da3 in range(-5, 6):
            amb_cand = amb_float + np.array([da1, da2, da3])
            sol_cand = least_squares(residual, sol_float.x[:6], args=(stations, times, SD_obs, lambda_wave, amb_cand))
            rss = np.sum(sol_cand.fun**2)
            candidates.append((rss, amb_cand))
candidates.sort()
best_rss, best_amb = candidates[0]
second_rss = candidates[1][0] if len(candidates) > 1 else float('inf')
ratio = best_rss / second_rss if second_rss != 0 else 0
print(f"比率测试: {ratio}")
print(f"真实相对模糊度: {true_N[1:] - true_N[0]}")
print(f"浮点模糊度: {amb_float}")
print(f"最佳整数模糊度: {best_amb}")

# 最终估计
sol_final = least_squares(
    residual, 
    sol_float.x[:6], 
    args=(stations, times, SD_obs, lambda_wave, best_amb), 
    bounds=([6371000, 0, 0, -180, -180, -180], 
            [1e8, 1, 180, 180, 180, 180]),
    ftol=1e-12, xtol=1e-12
)
print(f"真实轨道参数: {[true_a, true_e, true_i, true_Omega, true_omega, true_f0]}")
print(f"估计轨道参数: {sol_final.x}")

# 计算误差和轨迹
est_orbit = KeplerOrbit(*sol_final.x)
true_positions = []
est_positions = []
errors = []
pdops = []
for t in times:
    true_pos, _ = true_orbit.position_velocity(t)
    est_pos, _ = est_orbit.position_velocity(t)
    true_positions.append(true_pos)
    est_positions.append(est_pos)
    error = np.linalg.norm(est_pos - true_pos)
    errors.append(error)
    pdop = compute_pdop(est_pos, stations)
    pdops.append(pdop)

true_positions = np.array(true_positions)
est_positions = np.array(est_positions)
max_error = max(errors)
max_error_index = np.argmax(errors)
max_error_time = times[max_error_index]
print(f"所有时刻中最大误差: {max_error:.2f} m (在时间 t={max_error_time} s)")
print(f"所有误差: {errors}")
print(f"PDOP over time: {pdops}")

# 绘制图像：轨迹和误差
fig, axs = plt.subplots(4, 1, figsize=(10, 16), sharex=True)
# X分量
axs[0].plot(times, true_positions[:, 0], label='Actual X', color='blue')
axs[0].plot(times, est_positions[:, 0], label='Estimated X', color='red', linestyle='--')
axs[0].set_ylabel('X Position (m)')
axs[0].legend()
# Y分量
axs[1].plot(times, true_positions[:, 1], label='Actual Y', color='blue')
axs[1].plot(times, est_positions[:, 1], label='Estimated Y', color='red', linestyle='--')
axs[1].set_ylabel('Y Position (m)')
axs[1].legend()
# Z分量
axs[2].plot(times, true_positions[:, 2], label='Actual Z', color='blue')
axs[2].plot(times, est_positions[:, 2], label='Estimated Z', color='red', linestyle='--')
axs[2].set_ylabel('Z Position (m)')
axs[2].legend()
# 误差
axs[3].plot(times, errors, label='Position Error', color='purple')
axs[3].set_ylabel('Error (m)')
axs[3].set_xlabel('Time (s)')
axs[3].legend()
plt.suptitle('Actual vs Estimated Trajectory and Error')
plt.tight_layout()
plt.show()

# 预测
t_future = 200
pos_pred, vel_pred = est_orbit.position_velocity(t_future)
print("预测位置:", pos_pred)
print("预测速度:", np.linalg.norm(vel_pred) / 1000, "km/s")