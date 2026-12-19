from qonnx.core.modelwrapper import ModelWrapper

model = ModelWrapper("bnn_mnist_streamlined.onnx")

for node in model.graph.node:
    if node.op_type in ["MatMul", "XnorPopcountMatMul", "MultiThreshold", "Mul"]:
        print(f"\nNode: {node.name}")
        print(f"Operation: {node.op_type}")

        for name in node.input:
            if not name:
                continue

            print(
                f"  Input: {name}"
                f" | Shape: {model.get_tensor_shape(name)}"
                f" | Datatype: {model.get_tensor_datatype(name)}"
                f" | Initializer: {model.get_initializer(name) is not None}"
            )
