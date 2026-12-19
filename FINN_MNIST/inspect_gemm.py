import onnx
from onnx import numpy_helper

model = onnx.load("bnn_mnist_clean.onnx")

print("ONNX OPSET:")
for opset in model.opset_import:
    print(opset.domain, opset.version)

print("\nGEMM NODES:")

for node in model.graph.node:
    if node.op_type == "Gemm":

        print("\nNode:", node.name)
        print("Inputs:", list(node.input))

        for attr in node.attribute:
            print("Attribute:", attr.name, attr)

        for inp in node.input:
            for initializer in model.graph.initializer:
                if initializer.name == inp:
                    arr = numpy_helper.to_array(initializer)
                    print("Initializer:", inp)
                    print("Shape:", arr.shape)
