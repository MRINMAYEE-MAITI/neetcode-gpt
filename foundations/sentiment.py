import torch
import torch.nn as nn
from torchtyping import TensorType

class Solution(nn.Module):
    def __init__(self, vocabulary_size: int):
        super().__init__()
        torch.manual_seed(0)
        self.emb=nn.Embedding(vocabulary_size,16)
        self.lin=nn.Linear(16,1)
        self.actv=nn.Sigmoid()
        

    def forward(self, x: TensorType[int]) -> TensorType[float]:
        # Hint: The embedding layer outputs a B, T, embed_dim tensor
        # but you should average it into a B, embed_dim tensor before using the Linear layer

        # Return a B, 1 tensor and round to 4 decimal places
        out=self.emb(x)
        sen_mean=out.mean(dim=1)
        out=self.lin(sen_mean)
        prob=self.actv(out)
        return prob
