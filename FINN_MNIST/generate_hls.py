from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.transformation.infer_datatypes import InferDataTypes

from finn.transformation.fpgadataflow.convert_to_hw_layers import (
    InferThresholdingLayer,
    InferElementwiseBinaryOperation,
)
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.streamline.round_thresholds import RoundAndClipThresholds
from qonnx.transformation.general import GiveUniqueNodeNames

# Load the already converted DotProd model
model = ModelWrapper("bnn_mnist_dotprod.onnx")

# Convert MultiThreshold, Mul and Add into FINN hardware operators
model = model.transform(InferThresholdingLayer())
model = model.transform(InferElementwiseBinaryOperation())

model = model.transform(InferShapes())
model = model.transform(InferDataTypes())
model = model.transform(RoundAndClipThresholds())

model.save("bnn_mnist_hw.onnx")

print("\nHardware operator conversion:")
for node in model.graph.node:
    print(node.name, ":", node.op_type)

# Specialize operators for the target FPGA
# Zynq-7020 part; change this if targeting a different FPGA.
fpgapart = "xc7z020clg400-1"

model = model.transform(SpecializeLayers(fpgapart))
model = model.transform(GiveUniqueNodeNames())

model.save("bnn_mnist_specialized.onnx")

print("\nGenerating HLS C++ source files...")

# 10 ns = 100 MHz target clock
model = model.transform(PrepareIP(fpgapart, 10.0))

model.save("bnn_mnist_hls_codegen.onnx")

print("\nHLS code generation completed.")
print("Generated files are in the per-node code_gen_dir_ipgen directories.")

for node in model.graph.node:
    if node.domain == "finn.custom_op.fpgadataflow":
        print(node.name, ":", node.op_type)
        try:
            from finn.custom_op.registry import getCustomOp
            print("  Source directory:",
                  getCustomOp(node).get_nodeattr("code_gen_dir_ipgen"))
        except Exception:
            pass
