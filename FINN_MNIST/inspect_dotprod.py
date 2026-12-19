from qonnx.core.modelwrapper import ModelWrapper

model = ModelWrapper("bnn_mnist_dotprod.onnx")

for node in model.graph.node:
    print(f"\n{'='*55}")
    print(f"Node: {node.name}")
    print(f"Operation: {node.op_type}")

    for name in node.input:
        if not name:
            continue

        value = model.get_initializer(name)

        print(f"\n  Input: {name}")
        print(f"  Shape: {model.get_tensor_shape(name)}")
        print(f"  Datatype: {model.get_tensor_datatype(name)}")

        if value is not None:
            print(f"  Constant value: {value}")

    for name in node.output:
        print(f"\n  Output: {name}")
        print(f"  Shape: {model.get_tensor_shape(name)}")
        print(f"  Datatype: {model.get_tensor_datatype(name)}")
