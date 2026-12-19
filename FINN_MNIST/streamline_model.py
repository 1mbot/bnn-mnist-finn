from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.transformation.infer_datatypes import InferDataTypes

from finn.transformation.streamline import Streamline

model = ModelWrapper("bnn_mnist_cleaned.onnx")

print("Loaded cleaned FINN model")

model = model.transform(InferShapes())
model = model.transform(InferDataTypes())

print("Starting FINN streamlining...")

model = model.transform(Streamline())

print("Streamlining completed")

model = model.transform(InferShapes())
model = model.transform(InferDataTypes())

model.save("bnn_mnist_streamlined.onnx")

print("Saved bnn_mnist_streamlined.onnx")
