# visualize.py
import os
import json
import threading
import webbrowser
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
import torch
from config import path, R, Uoc, Qbat, Qlhv, gamma, Pf0

# 确保输出目录存在
os.makedirs(path, exist_ok=True)

def plot_all(results):
    """绘制所有图表并保存为 PDF"""
    font_size = 18
    X = results['X']
    T = results['T']
    V = results['V']
    dVdx = results['dVdx']
    t_opt = results['t_opt']
    x_opt = results['x_opt']
    Pb_opt = results['Pb_opt']
    Pd_plt = results['Pd_plt']

    # ---- 1. 值函数热图 ----
    fig, ax = plt.subplots(1, 1)
    cp = ax.contourf(T, X, V, 20, cmap="rainbow")
    cbar = fig.colorbar(cp)
    cbar.ax.tick_params(labelsize=font_size)
    ax.set_title('V(t,x)', fontsize=font_size)
    ax.set_xlabel('t', fontsize=font_size)
    ax.set_ylabel('x', fontsize=font_size)
    plt.tight_layout()
    fig.savefig(os.path.join(path, '值函数热图.pdf'), format='pdf', dpi=300, bbox_inches='tight')
    plt.close(fig)

    # ---- 2. 值函数3D图 ----
    fig_3d = plt.figure()
    ax_3d = fig_3d.add_subplot(111, projection='3d')
    ax_3d.plot_surface(T.numpy(), X.numpy(), V.numpy(), cmap="rainbow")
    ax_3d.set_xlabel('t', fontsize=font_size)
    ax_3d.set_ylabel('x', fontsize=font_size)
    ax_3d.set_zlabel('V(t,x)', fontsize=font_size)
    plt.tight_layout()
    fig_3d.savefig(os.path.join(path, '值函数3D图.pdf'), format='pdf', dpi=300, bbox_inches='tight')
    plt.close(fig_3d)

    # ---- 3. dV/dx 热图 ----
    fig, ax = plt.subplots(1, 1)
    cp = ax.contourf(T, X, dVdx, 20, cmap="rainbow")
    cbar = fig.colorbar(cp)
    cbar.ax.tick_params(labelsize=font_size)
    ax.set_title('dV/dx(t,x)', fontsize=font_size)
    ax.set_xlabel('t', fontsize=font_size)
    ax.set_ylabel('x', fontsize=font_size)
    plt.tight_layout()
    fig.savefig(os.path.join(path, '值函数对x偏导的热图.pdf'), format='pdf', dpi=300, bbox_inches='tight')
    plt.close(fig)

    # ---- 4. dV/dx 3D图 ----
    fig_3d = plt.figure()
    ax_3d = fig_3d.add_subplot(111, projection='3d')
    ax_3d.plot_surface(T.numpy(), X.numpy(), dVdx.numpy(), cmap="rainbow")
    ax_3d.set_xlabel('t', fontsize=font_size)
    ax_3d.set_ylabel('x', fontsize=font_size)
    ax_3d.set_zlabel('dV/dx', fontsize=font_size)
    plt.tight_layout()
    fig_3d.savefig(os.path.join(path, '值函数对x偏导的3D图.pdf'), format='pdf', dpi=300, bbox_inches='tight')
    plt.close(fig_3d)

    # ---- 5. 功率需求曲线 ----
    fig_Pd = plt.figure()
    plt.plot(t_opt, Pd_plt/1000)
    plt.xlabel('t(min)', fontsize=font_size)
    plt.ylabel('$P_{d}$(kW)', fontsize=font_size)
    plt.tight_layout()
    fig_Pd.savefig(os.path.join(path, '功率需求.pdf'), format='pdf', dpi=300, bbox_inches='tight')
    plt.close(fig_Pd)

    # ---- 6. 最优控制 Pb ----
    fig_u = plt.figure()
    plt.plot(t_opt, Pb_opt)
    plt.xlabel('t(min)', fontsize=font_size, labelpad=12)
    plt.ylabel('$P_{b}$(kW)', fontsize=font_size, labelpad=12)
    plt.tight_layout()
    fig_u.savefig(os.path.join(path, '控制Pb最优解.pdf'), format='pdf', dpi=300, bbox_inches='tight')
    plt.close(fig_u)

    # ---- 7. SOC 最优轨迹 ----
    fig_x = plt.figure()
    plt.plot(t_opt, x_opt)
    plt.xlabel('t(min)', fontsize=font_size, labelpad=12)
    plt.ylabel('SOC', fontsize=font_size, labelpad=12)
    plt.tight_layout()
    fig_x.savefig(os.path.join(path, '状态SOC最优解.pdf'), format='pdf', dpi=300, bbox_inches='tight')
    plt.close(fig_x)

    # ---- 8. 发电机组功率 Pgs = Pd - Pb (近似) ----
    Pgs = Pd_plt.numpy().flatten() - Pb_opt.flatten()
    fig_Pgs = plt.figure()
    plt.plot(t_opt, Pgs)
    plt.xlabel('t(min)')
    plt.ylabel('$P_{gs}$(kW)')
    plt.tight_layout()
    fig_Pgs.savefig(os.path.join(path, '发电机组功率输出.pdf'), format='pdf', dpi=300, bbox_inches='tight')
    plt.close(fig_Pgs)

    print("所有图表已保存至", path)


def export_json(results):
    """导出 sim_data.json 供前端使用"""
    t_flat = results['t_opt'].flatten()
    soc_flat = results['x_opt'].flatten()
    Pd_plt = results['Pd_plt'].numpy().flatten()
    Pb_opt = results['Pb_opt'].flatten()

    # 重新计算光伏/风电
    phase = (t_flat - t_flat.min()) / (t_flat.max() - t_flat.min() + 1e-9)
    decay = np.clip(1.0 - 0.7 * phase, 0.3, 1.0)
    pv_peak = 0.4 * np.max(Pd_plt)
    wind_peak = 0.2 * np.max(Pd_plt)
    pv_kW = pv_peak * decay
    wind_kW = wind_peak * (0.8 * decay + 0.2)

    # 电价和成本系数
    price_grid = 0.6 + 0.4 * np.sin(2 * np.pi * phase - 0.4)
    batt_cost_coeff = 0.1
    dt_min = t_flat[1] - t_flat[0] if len(t_flat) > 1 else 0
    dt_hour = dt_min / 60

    # 计算电网功率
    grid_kW = Pd_plt - pv_kW - wind_kW - Pb_opt
    total_cost = float(np.sum(np.maximum(grid_kW, 0) * price_grid * dt_hour) +
                       np.sum(batt_cost_coeff * (Pb_opt ** 2) * dt_hour))

    sim_data = {
        "t": t_flat.tolist(),
        "SOC": soc_flat.tolist(),
        "P_load": Pd_plt.tolist(),
        "P_pv": pv_kW.tolist(),
        "P_wind": wind_kW.tolist(),
        "P_grid": grid_kW.tolist(),
        "P_b": Pb_opt.tolist(),
        "price_grid": price_grid.tolist(),
        "total_cost": total_cost
    }

    json_path = os.path.join(os.path.dirname(__file__), "web", "sim_data.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(sim_data, f)
    print("仿真数据已导出至", json_path)


def start_web_server(port=8000):
    """启动本地 HTTP 服务，根目录为项目根目录"""
    root_dir = os.path.dirname(__file__)
    os.chdir(root_dir)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), SimpleHTTPRequestHandler)
    print(f"Web 服务已启动: http://127.0.0.1:{port}/web/gui.html")
    httpd.serve_forever()
