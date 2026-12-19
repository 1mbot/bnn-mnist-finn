from qonnx.core.modelwrapper import ModelWrapper

model = ModelWrapper("bnn_mnist_finn.onnx")

print("INPUTS:", model.graph.input)
print("\nOUTPUTS:", model.graph.output)

print("\nOPERATORS:")
for node in model.graph.node:
    print(node.op_type, node.name)

print("\nTOTAL NODES:", len(model.graph.node))
