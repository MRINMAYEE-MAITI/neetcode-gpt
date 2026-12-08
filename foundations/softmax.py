import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array of logits
        # Hint: subtract max(z) for numerical stability before computing exp
        # return np.round(your_answer, 4)
        max1=np.max(z)
        new_z=z-max1
        denom= np.sum(np.exp(new_z))
        prob=np.array(np.exp(new_z)/denom)

        return np.round(prob,4)

