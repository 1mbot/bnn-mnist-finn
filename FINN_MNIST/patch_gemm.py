import onnx
import numpy as np
from onnx import numpy_helper

# Load original model
model = onnx.load("bnn_mnist_clean.onnx")

count = 0

for node in model.graph.node:

    if node.op_type == "Gemm" and len(node.input) == 2:

        # Create a scalar zero bias
        bias_name = node.name + "_zero_bias"

        zero_bias = numpy_helper.from_array(
            np.array(0.0, dtype=np.float32),
            name=bias_name
        )

        model.graph.initializer.append(zero_bias)

        # Add zero bias as third Gemm input
        node.input.append(bias_name)

        count += 1

print("Patched Gemm nodes:", count)

# Validate ONNX structure
onnx.checker.check_model(model)

# Save as a separate file
onnx.save(model, "bnn_mnist_patched.onnx")

print("Saved bnn_mnist_patched.onnx")
