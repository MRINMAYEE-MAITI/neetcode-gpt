import numpy as np
from numpy.typing import NDArray
from typing import List


class Solution:
    def forward(self, x: NDArray[np.float64], weights: List[NDArray[np.float64]], biases: List[NDArray[np.float64]]) -> NDArray[np.float64]:
        # x: 1D input array
        # weights: list of 2D weight matrices
        # biases: list of 1D bias vectors
        # Apply ReLU after each hidden layer, no activation on output layer
        # return np.round(your_answer, 5)
        n_layers=len(weights)
        h=x
        for i in range(n_layers-1):
            z=np.matmul(h,weights[i])+biases[i]
            h=np.maximum(0,z)
        last_weight=np.asarray(weights[-1])
        o=np.matmul(last_weight.T,h)+biases[-1]
        return np.round(o,5)


