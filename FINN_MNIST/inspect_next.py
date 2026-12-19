import onnx
import numpy as np
from onnx import numpy_helper

import finn.transformation.fpgadataflow.convert_to_hw_layers as to_hw

model = onnx.load("bnn_mnist_streamlined.onnx")

print("REMAINING MUL:")
for node in model.graph.node:
    if node.op_type == "Mul":
        print("Node:", node.name)
        print("Inputs:", list(node.input))

        for name in node.input:
            for init in model.graph.initializer:
                if init.name == name:
                    print("Constant:", name)
                    print(numpy_helper.to_array(init))

print("\nAVAILABLE FINN TRANSFORMATIONS:")
for name in dir(to_hw):
    if not name.startswith("_"):
        print(name)
