from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.transformation.infer_datatypes import InferDataTypes

from finn.transformation.bipolar_to_xnor import ConvertBipolarToXnorPopcount
from finn.transformation.streamline import Streamline
from finn.transformation.fpgadataflow.infer_dotprod import InferDotProd

# Load the existing streamlined model
model = ModelWrapper("bnn_mnist_streamlined.onnx")

print("Loaded streamlined model")

# Step 1: Convert bipolar MatMul operations to XNOR-popcount
model = model.transform(ConvertBipolarToXnorPopcount())
print("Bipolar-to-XNOR conversion complete")

# Step 2: Streamline the graph
model = model.transform(Streamline())
print("Streamlining complete")

# Step 3: Convert supported dot products into FINN DotProd layers
model = model.transform(InferDotProd())
print("DotProd conversion complete")

# Infer final shapes and datatypes
model = model.transform(InferShapes())
model = model.transform(InferDataTypes())

# Save separately
model.save("bnn_mnist_dotprod.onnx")

print("\nFinal graph:")
for node in model.graph.node:
    print(f"{node.name}: {node.op_type}")

print("\nSaved as bnn_mnist_dotprod.onnx")
