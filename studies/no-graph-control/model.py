"""The two-layer GCN used by the study."""
import torch
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.nn.inits import glorot

class Conv(MessagePassing):
    """GCN layer with given weights. The node's own features are never masked."""
    def __init__(self, i, o):
        super().__init__(aggr="add"); self.w = torch.nn.Parameter(torch.empty(i, o)); self.b = torch.nn.Parameter(torch.zeros(o)); glorot(self.w)
    def forward(self, x, e, w, own):
        h = x @ self.w
        return self.propagate(e, x=h, w=w, size=(h.size(0), h.size(0))) + own.view(-1, 1) * h + self.b
    def message(self, x_j, w): return w.view(-1, 1) * x_j

class GCN(torch.nn.Module):
    def __init__(self, i, h, o): super().__init__(); self.c1 = Conv(i, h); self.c2 = Conv(h, o)
    def forward(self, x, e, w, own):
        return self.c2(F.dropout(F.relu(self.c1(x, e, w, own)), p=0.5, training=self.training), e, w, own)
