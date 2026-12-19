from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.transformation.fold_constants import FoldConstants

model = ModelWrapper("bnn_mnist_finn.onnx")

print("Loaded FINN-ONNX model")

model = model.transform(InferShapes())
print("Inferred tensor shapes")

model = model.transform(FoldConstants())
print("Folded constant operations")

model.save("bnn_mnist_cleaned.onnx")

print("Saved bnn_mnist_cleaned.onnx")
