# hccd/models/layers.py
import torch
import torch.nn as nn
import geoopt

class HypLinear(nn.Module):
    """
    双曲线性层 (Hyperbolic Linear Layer)
    公式: y = W \otimes x \oplus b (Möbius matvec + addition)
    """
    def __init__(self, in_features, out_features, c=1.0, dropout=0.0):
        super(HypLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.c = c
        self.ball = geoopt.PoincareBall(c=c)
        
        # 权重定义为 ManifoldParameter，优化器会自动处理黎曼梯度
        self.weight = geoopt.ManifoldParameter(
            torch.empty(out_features, in_features), manifold=self.ball
        )
        self.bias = geoopt.ManifoldParameter(
            torch.empty(out_features), manifold=self.ball
        )
        self.reset_parameters()
        self.dropout = nn.Dropout(dropout)

    def reset_parameters(self):
        # 初始化在切空间，然后投影到双曲空间
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x):
        # x is assumed to be in Poincare Ball
        mv = self.ball.mobius_matvec(self.weight, x)
        res = self.ball.mobius_add(mv, self.bias)
        # Dropout 通常在切空间做，这里简化处理，也可略过
        return res

class HypDist(nn.Module):
    """
    双曲距离计算层
    """
    def __init__(self, c=1.0):
        super(HypDist, self).__init__()
        self.ball = geoopt.PoincareBall(c=c)

    def forward(self, x, y):
        return self.ball.dist(x, y)
    