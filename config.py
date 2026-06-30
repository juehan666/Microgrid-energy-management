# config.py
import torch
import numpy as np

# -------------------- 随机种子 --------------------
torch.manual_seed(1234)
np.random.seed(1234)

# -------------------- 设备 --------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# -------------------- 训练参数 --------------------
steps = 5000
lr = 1e-3
layers = np.array([2, 32, 64, 64, 32, 1])   # 神经网络结构

# -------------------- 时空范围 --------------------
x_min = 0.2
x_max = 0.8
t_min = 0
t_max = 14
total_points_x = 300
total_points_t = 141

# -------------------- 训练数据点数 --------------------
Nu = 100          # 边界点数量
Nf = 5000         # 配点数量

# -------------------- 物理参数 --------------------
alpha = 200
R = 0.6
Uoc = 220
Qbat = 23400
Qlhv = 44000
gamma = 0.5
Pf0 = 1200

# -------------------- 输出路径 --------------------
path = "./result/picture"   # 图片输出目录