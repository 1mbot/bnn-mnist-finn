from qonnx.core.modelwrapper import ModelWrapper

model = ModelWrapper("bnn_mnist_clean.onnx")

print("\n========== INPUTS ==========")
for inp in model.graph.input:
    print(inp.name)

print("\n========== OUTPUTS ==========")
for out in model.graph.output:
    print(out.name)

print("\n========== OPERATORS ==========")
for node in model.graph.node:
    print(node.op_type, node.name)

print("\nTotal nodes:", len(model.graph.node))
