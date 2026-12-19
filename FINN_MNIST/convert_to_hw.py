from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.transformation.infer_datatypes import InferDataTypes

from finn.transformation.fpgadataflow.convert_to_hw_layers import (
    InferThresholdingLayer
)

from finn.transformation.fpgadataflow.convert_to_hw.quantized_matrix_vector_activation import (
    InferQuantizedMatrixVectorActivation
)

model = ModelWrapper("bnn_mnist_streamlined.onnx")

print("Loaded streamlined model")

model = model.transform(
    InferQuantizedMatrixVectorActivation()
)
print("Converted MatMul to MVAU")

model = model.transform(
    InferThresholdingLayer()
)
print("Converted MultiThreshold operations")

model = model.transform(InferShapes())
model = model.transform(InferDataTypes())

model.save("bnn_mnist_hw.onnx")

print("Saved bnn_mnist_hw.onnx")
