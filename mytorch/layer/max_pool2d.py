from mytorch import Tensor, Dependency
from mytorch.layer import Layer
import numpy as np

class MaxPool2d(Layer):
    def __init__(self, kernel_size=(2, 2), stride=(2, 2), padding=(0, 0)) -> None:
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding

    def forward(self, x: Tensor) -> Tensor:
        N, C, H, W = x.shape
        KH, KW = self.kernel_size
        SH, SW = self.stride
        
        H_out = (H - KH) // SH + 1
        W_out = (W - KW) // SW + 1
        
        reshaped = x.data.reshape(N, C, H_out, SH, W_out, SW)
        out = reshaped.max(axis=(3, 5))
        
        requires_grad = x.requires_grad
        depends_on = []

        if requires_grad:
            def grad_fn(grad: np.ndarray):
                grad_input = np.zeros_like(x.data)
                
                grad_expanded = grad.reshape(N, C, H_out, 1, W_out, 1)
                grad_expanded = np.repeat(grad_expanded, SH, axis=3)
                grad_expanded = np.repeat(grad_expanded, SW, axis=5)
                grad_expanded = grad_expanded.reshape(N, C, H_out*SH, W_out*SW)
                
                x_reshaped_back = reshaped.reshape(N, C, H_out*SH, W_out*SW)
                mask = (x_reshaped_back == np.repeat(np.repeat(out, SH, axis=2), SW, axis=3))
                
                grad_input[:, :, :H_out*SH, :W_out*SW] = grad_expanded * mask
                return grad_input

            depends_on.append(Dependency(x, grad_fn))

        return Tensor(data=out, requires_grad=requires_grad, depends_on=depends_on)

    def __str__(self) -> str:
        return "MaxPool2d - kernel: {}, stride: {}".format(self.kernel_size, self.stride)