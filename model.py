# model.py
import torch
import torch.autograd as autograd
import torch.nn as nn

class FCN(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.activation = nn.Tanh()
        self.loss_function = nn.MSELoss(reduction='mean')
        self.linears = nn.ModuleList(
            [nn.Linear(layers[i], layers[i+1]) for i in range(len(layers)-1)]
        )
        self.iter = 0
        # Xavier 初始化
        for i in range(len(layers)-1):
            nn.init.xavier_normal_(self.linears[i].weight.data, gain=1.0)
            nn.init.zeros_(self.linears[i].bias.data)

    def forward(self, x):
        if not torch.is_tensor(x):
            x = torch.from_numpy(x)
        a = x.float()
        for i in range(len(self.linears)-1):
            z = self.linears[i](a)
            a = self.activation(z)
        a = self.linears[-1](a)
        return a

    def lossBC(self, x_BC, y_BC):
        return self.loss_function(self.forward(x_BC), y_BC)

    def lossPDE(self, x_PDE, Pduse, Ppvuse, Pwinduse,
                Ruse, Uocuse, Qbatuse, Qlhvuse, gammause, Pf0use):
        g = x_PDE.clone()
        g.requires_grad = True
        f = self.forward(g)
        f_x_t = autograd.grad(f, g, torch.ones([g.shape[0], 1]).to(g.device),
                              retain_graph=True, create_graph=True)[0]
        f_t = f_x_t[:, [1]]
        f_x = f_x_t[:, [0]]

        Pnetuse = Pduse - Ppvuse - Pwinduse

        # HJB 方程残差
        residual = - f_t + (Uocuse/(2*Ruse*Qbatuse)) * f_x \
                   - (Qlhvuse/(2*Ruse*gammause*Qbatuse**2)) * f_x * torch.sqrt(torch.square(f_x)) \
                   - (Qlhvuse/(4*Ruse*gammause*Qbatuse**2)) * torch.square(f_x) \
                   + (Uocuse**2 * gammause / (4*Ruse*Qlhvuse)) - Pf0use/Qlhvuse \
                   - (gammause * Pnetuse)/Qlhvuse
        return self.loss_function(residual, torch.zeros_like(residual))

    def loss(self, x_BC, y_BC, x_PDE, Pduse, Ppvuse, Pwinduse,
             Ruse, Uocuse, Qbatuse, Qlhvuse, gammause, Pf0use):
        loss_bc = self.lossBC(x_BC, y_BC)
        loss_pde = self.lossPDE(x_PDE, Pduse, Ppvuse, Pwinduse,
                                Ruse, Uocuse, Qbatuse, Qlhvuse, gammause, Pf0use)
        return loss_bc + loss_pde

    def closure(self, optimizer):
        """用于 L-BFGS（本项目未使用，保留备用）"""
        optimizer.zero_grad()
        loss = self.loss(...)   # 需外部传入，此处不实现
        loss.backward()
        self.iter += 1
        return loss