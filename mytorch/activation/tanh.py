import numpy as np
from mytorch import Tensor, Dependency

def tanh(x: Tensor) -> Tensor:
    """
    TODO: (optional) implement tanh function
    hint: you can do it using function you've implemented (not directly define grad func)
    """
    e_x = x.exp()
    e_minus_x = (-x).exp()

    numerator = e_x - e_minus_x
    denominator = e_x + e_minus_x


    denominator_inv = denominator ** (-1.0)
    tanh_result = numerator * denominator_inv

    if x.requires_grad:
        def grad_fn(grad: np.ndarray): 
            s = tanh_result.data
            return grad * (1 - s**2)

        depends_on = [Dependency(x, grad_fn)]
    else:
        depends_on = []

    return Tensor(data=tanh_result.data, requires_grad=x.requires_grad, depends_on=depends_on)