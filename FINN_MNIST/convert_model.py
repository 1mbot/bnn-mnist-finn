from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.infer_shapes import InferShapes

from finn.transformation.qonnx.convert_qonnx_to_finn import (
    ConvertQONNXtoFINN
)

# Load QONNX model
model = ModelWrapper("bnn_mnist_patched.onnx")

print("Original QONNX model loaded")

# Infer tensor shapes
model = model.transform(InferShapes())

print("Tensor shapes inferred")

# Convert QONNX to FINN-ONNX
model = model.transform(ConvertQONNXtoFINN())

print("Converted to FINN-ONNX")

# Save converted model
model.save("bnn_mnist_finn.onnx")

print("Saved bnn_mnist_finn.onnx")
