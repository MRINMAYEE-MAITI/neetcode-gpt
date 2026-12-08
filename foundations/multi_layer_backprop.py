import numpy as np
from typing import List


class Solution:
    def forward_and_backward(self,
                              x: List[float],
                              W1: List[List[float]], b1: List[float],
                              W2: List[List[float]], b2: List[float],
                              y_true: List[float]) -> dict:
        # Architecture: x -> Linear(W1, b1) -> ReLU -> Linear(W2, b2) -> predictions
        # Loss: MSE = mean((predictions - y_true)^2)
        #
        # Return dict with keys:
        #   'loss':  float (MSE loss, rounded to 4 decimals)
        #   'dW1':   2D list (gradient w.r.t. W1, rounded to 4 decimals)
        #   'db1':   1D list (gradient w.r.t. b1, rounded to 4 decimals)
        #   'dW2':   2D list (gradient w.r.t. W2, rounded to 4 decimals)
        #   'db2':   1D list (gradient w.r.t. b2, rounded to 4 decimals)
        op={}
        z1=np.matmul(W1,x)+b1
        a1=np.maximum(0,z1)
        z2=np.matmul(W2,a1)+b2
        predictions=z2
        loss=((predictions - y_true)**2).mean()
        dout=(2/predictions.size)*(predictions-y_true)
        W2=np.asarray(W2)
        dz1=np.matmul(W2.T,dout)*(z1>0) 
        op['loss']=np.round(loss,4)
        op['dW2']=np.round(np.outer(dout,a1),4)
        op['db2']=np.round(dout,4)
        op['dW1']=np.round(np.outer(dz1,x),4)
        op['db1']=np.round(dz1,4)
        return op
