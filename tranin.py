# train.py
import torch
import numpy as np
from pyDOE2 import lhs
import time
from config import *
from model import FCN

def run_training():
    """执行训练并返回所有结果数据（字典）"""
    print("---------------------------数据准备---------------------------------")

    # ---------- 生成网格 ----------
    x = torch.linspace(x_min, x_max, total_points_x).view(-1, 1)
    t = torch.linspace(t_min, t_max, total_points_t).view(-1, 1)
    X, T = torch.meshgrid(x.squeeze(1), t.squeeze(1))

    # ---------- 负荷数据 ----------
    Pd_data = torch.zeros(42300, 1)
    Pd_data[0:6300] = 15000
    Pd_data[6300:12300] = 35000
    Pd_data[12300:18300] = 60000
    Pd_data[18300:24300] = 80000
    Pd_data[24300:30300] = 95000
    Pd_data[30300:36300] = 50000
    Pd_data[36300:42300] = 25000

    # ---------- 光伏/风电数据 ----------
    t_flat_temp = T.transpose(1, 0).flatten()
    phase_tensor = (t_flat_temp - t_flat_temp.min()) / (t_flat_temp.max() - t_flat_temp.min() + 1e-9)
    decay_tensor = torch.clamp(1.0 - 0.7 * phase_tensor, 0.3, 1.0)
    pv_peak_W = 0.4 * 95000
    wind_peak_W = 0.2 * 95000
    Ppv_data = (pv_peak_W * decay_tensor).view(-1, 1)
    Pwind_data = (wind_peak_W * (0.8 * decay_tensor + 0.2)).view(-1, 1)

    # ---------- 准备训练数据 ----------
    x_test = torch.hstack((X.transpose(1, 0).flatten()[:, None],
                           T.transpose(1, 0).flatten()[:, None]))
    lb = x_test[0]
    ub = x_test[-1]

    # 终端约束（右边界）
    right_X = torch.hstack((X[:, 0][:, None], T[:, -1][:, None]))
    right_Y = alpha * torch.square(X[:, 0] - 0.5).unsqueeze(1)

    X_train = torch.vstack([right_X])
    Y_train = torch.vstack([right_Y])
    idx = np.random.choice(X_train.shape[0], Nu, replace=False)
    X_train_Nu = X_train[idx, :]
    Y_train_Nu = Y_train[idx, :]

    # 配点
    X_train_Nf = lb + (ub - lb) * lhs(2, Nf)
    X_train_Nf = torch.vstack((X_train_Nf, X_train_Nu))

    # 为配点匹配功率数据
    x_test_column = x_test[:, 1]
    X_train_Nf_column = X_train_Nf[:, 1]
    indexes = []
    for x_Pd in X_train_Nf_column:
        closest_index = torch.argmin(torch.abs(x_Pd - x_test_column))
        indexes.append(closest_index.item())
    Pd_Nf = Pd_data[indexes]
    Ppv_Nf = Ppv_data[indexes]
    Pwind_Nf = Pwind_data[indexes]

    # 转移到 GPU（如果可用）
    X_train_Nu = X_train_Nu.float().to(device)
    Y_train_Nu = Y_train_Nu.float().to(device)
    X_train_Nf = X_train_Nf.float().to(device)
    X_test = x_test.float().to(device)
    Pd_Nf = Pd_Nf.float().to(device)
    Ppv_Nf = Ppv_Nf.float().to(device)
    Pwind_Nf = Pwind_Nf.float().to(device)

    # ---------- 创建模型 ----------
    PINN = FCN(layers)
    PINN.to(device)
    optimizer = torch.optim.Adam(PINN.parameters(), lr=lr, amsgrad=False)

    # ---------- 训练 ----------
    print("---------------------------开始训练---------------------------------")
    start_time = time.time()
    for i in range(steps):
        loss = PINN.loss(X_train_Nu, Y_train_Nu, X_train_Nf,
                         Pd_Nf, Ppv_Nf, Pwind_Nf,
                         R, Uoc, Qbat, Qlhv, gamma, Pf0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if i % 500 == 0:
            print(f'Iter: {i}, total loss: {loss.item():.6f}')
    elapsed = time.time() - start_time
    print(f'Training time: {elapsed:.4f} seconds')

    # ---------- 计算值函数 V(t,x) ----------
    y1 = PINN(X_test)
    x1 = X_test[:, 0]
    t1 = X_test[:, 1]
    arr_x1 = x1.reshape(shape=[total_points_t, total_points_x]).transpose(1, 0).detach().cpu()
    arr_T1 = t1.reshape(shape=[total_points_t, total_points_x]).transpose(1, 0).detach().cpu()
    arr_y1 = y1.reshape(shape=[total_points_t, total_points_x]).transpose(1, 0).detach().cpu()

    # ---------- 计算导数 dV/dx ----------
    x_test_np = X_test[:, 1].cpu().numpy()
    y1_numpy = y1.detach().cpu().numpy()
    derivatives = np.zeros((total_points_t, total_points_x))
    dx = (x_max - x_min) / (total_points_x - 1)
    for i, t_d in enumerate(np.linspace(t_min, t_max, total_points_t)):
        indices = np.where(np.isclose(x_test_np, t_d))[0]
        u_values = y1_numpy[indices].flatten()
        for j in range(total_points_x):
            if j == 0:
                derivatives[i, j] = (u_values[1] - u_values[0]) / dx
            elif j == total_points_x - 1:
                derivatives[i, j] = (u_values[-1] - u_values[-2]) / dx
            else:
                derivatives[i, j] = (u_values[j+1] - u_values[j-1]) / (2*dx)
    derivatives_tensor = torch.tensor(derivatives).T

    # ---------- 计算最优轨迹 ----------
    t0 = 0
    x0 = 0.38
    t_values_opt = np.zeros((total_points_t, 1))
    x_values_opt = np.zeros((total_points_t, 1))
    Pb_values_opt = np.zeros((total_points_t, 1))
    t_values_opt[0] = t0
    x_values_opt[0] = x0
    t_opt = t0

    t_numpy = t.numpy()
    x_numpy = x.numpy()
    deltat = 0.1

    for i in range(total_points_t):
        t_opt_index = np.where(np.isclose(t_numpy, t_opt))[0]
        if len(t_opt_index) == 0:
            # 若没有精确匹配，取最近
            t_opt_index = np.argmin(np.abs(t_numpy - t_opt))
        else:
            t_opt_index = t_opt_index[0]
        diff = np.abs(x_numpy - x_values_opt[i])
        x_opt_dex = np.argmin(diff)

        du_dx = derivatives[t_opt_index, x_opt_dex]
        Pb_temp = Uoc**2 / (4*R) - (Qlhv**2 * du_dx**2) / (R * Qbat**2)
        Pb_values_opt[i] = max(Pb_temp, -20200)   # 限幅

        if i < total_points_t - 1:
            # 更新SOC
            x_values_opt[i+1] = x_values_opt[i] - delatat * (Uoc - np.sqrt(Uoc**2 - 4*R*Pb_values_opt[i])) / (2*R*Qbat)
            t_opt += delatat
            t_values_opt[i+1] = t_opt

    # 负荷曲线（用于绘图）
    Pd_plt = torch.zeros(total_points_t, 1)
    Pd_plt[0:21] = 15000
    Pd_plt[21:41] = 20000
    Pd_plt[41:61] = 40000
    Pd_plt[61:81] = 80000
    Pd_plt[81:101] = 95000
    Pd_plt[101:121] = 50000
    Pd_plt[121:141] = 25000

    # 返回所有结果
    results = {
        'X': arr_x1,
        'T': arr_T1,
        'V': arr_y1,
        'dVdx': derivatives_tensor,
        't_opt': t_values_opt,
        'x_opt': x_values_opt,
        'Pb_opt': Pb_values_opt,
        'Pd_plt': Pd_plt,
        'x_numpy': x_numpy,
        't_numpy': t_numpy,
        'derivatives': derivatives,
    }
    return results