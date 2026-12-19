import torch
from train_export import BNN
from brevitas.export import export_qonnx
from qonnx.util.cleanup import cleanup

m = BNN()
m.load_state_dict(torch.load("bnn_mnist.pt", map_location="cpu"))
m.eval()
export_qonnx(m, torch.randn(1, 1, 28, 28), export_path="bnn_mnist_qonnx.onnx")
cleanup("bnn_mnist_qonnx.onnx", out_file="bnn_mnist_clean.onnx")
print("done")