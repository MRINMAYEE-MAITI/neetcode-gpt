import torch
import torch.nn as nn
from typing import List, Dict


class Solution:

    def compute_activation_stats(self, model: nn.Module, x: torch.Tensor) -> List[Dict[str, float]]:
        # Forward pass through model layer by layer
        # After each nn.Linear, record: mean, std, dead_fraction
        # Run with torch.no_grad(). Round to 4 decimals.
        op=[]
        out=x
        with torch.no_grad():
            for layer in model:
                out=layer(out)
                if isinstance(layer, nn.Linear):
                    op.append({"mean":round(torch.mean(out).item(),4),"std":round(torch.std(out).item(),4),"dead_fraction":round(torch.all(out <= 0, dim=0).float().mean().item(),4)})
        return op
                    

        

    def compute_gradient_stats(self, model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> List[Dict[str, float]]:
        # Forward + backward pass with nn.MSELoss
        # For each nn.Linear layer's weight gradient, record: mean, std, norm
        # Call model.zero_grad() first. Round to 4 decimals.
        op=[]
        model.zero_grad()
        y_hat=model(x)
        criterion=nn.MSELoss()
        loss=criterion(y_hat,y)
        loss.backward()
        for layer in model:
            if isinstance(layer,nn.Linear):
                gradt=layer.weight.grad
                op.append({"mean":round(torch.mean(gradt).item(),4),"std":round(torch.std(gradt).item(),4),"norm":round(torch.norm(gradt).item(),4)})
        return op
        

    def diagnose(self, activation_stats: List[Dict[str, float]], gradient_stats: List[Dict[str, float]]) -> str:
        # Classify network health based on the stats
        # Return: 'dead_neurons', 'exploding_gradients', 'vanishing_gradients', or 'healthy'
        # Check in priority order (see problem description for thresholds)
        for l in range(len(activation_stats)):
            dct_a=activation_stats[l]
            mean_a,std_a,dead_fraction_a=dct_a["mean"],dct_a["std"],dct_a["dead_fraction"]
            dct_g=gradient_stats[l]
            mean_g,std_g,norm_g=dct_g["mean"],dct_g["std"],dct_g["norm"]
            if dead_fraction_a>0.5:
                return "dead_neurons"
            elif norm_g>1000:
                return "exploding_gradients"
            elif norm_g<1e-5:
                return "vanishing_gradients"
            elif std_a<0.1:
                return "vanishing_gradients"
            elif std_a>10.0:
                return "exploding_gradients"
        return "healthy"

