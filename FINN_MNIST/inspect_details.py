from qonnx.core.modelwrapper import ModelWrapper

model = ModelWrapper("bnn_mnist_finn.onnx")

for node in model.graph.node:
    print("\n" + "=" * 50)
    print("OPERATOR:", node.op_type)
    print("NAME:", node.name)
    print("INPUTS:", list(node.input))
    print("OUTPUTS:", list(node.output))

    for output in node.output:
        try:
            print("OUTPUT SHAPE:", model.get_tensor_shape(output))
        except:
            pass
