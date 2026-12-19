# BNN-MNIST-FINN
### Binary Neural Network Implementation and FPGA-Oriented Hardware Generation using FINN

An exploration of Binary Neural Networks (BNNs), quantization-aware training, and FPGA-oriented hardware compilation using **Brevitas, QONNX, and FINN**.

This project implements a fully connected Binary Neural Network for handwritten digit classification using the MNIST dataset. The trained network is exported into QONNX format and processed through a customized FINN compilation workflow to transform its neural network operations into hardware-oriented representations.

The primary objective is to understand how a quantized neural network can be progressively transformed from a PyTorch model into FPGA-oriented hardware components.

---

## 1. Project Overview

Traditional neural networks generally use floating-point weights and activations, resulting in considerable computational and memory requirements.

Binary Neural Networks reduce this complexity by representing weights and activations using only two possible values:

- Binary weights: {-1, +1}
- Binary activations: {-1, +1}

This allows multiplication operations to be replaced by simpler XNOR and population-count operations in suitable hardware implementations.

In this project, a W1A1 Binary Neural Network is trained for MNIST classification and subsequently processed using the FINN compiler.

### Network Architecture

The network consists of four fully connected layers:

| Layer | Input Features | Output Features |
|---|---:|---:|
| Input | 784 | 784 |
| FC1 | 784 | 64 |
| FC2 | 64 | 64 |
| FC3 | 64 | 64 |
| FC4 | 64 | 10 |

The input image is flattened from 28 × 28 pixels into a 784-element vector.

The network uses:
- 1-bit weights (W1)
- 1-bit activations (A1)
- Batch normalization
- Fully connected layers
- MNIST classification across 10 digit classes

The final layer produces the classification scores.

---

## 2. Technologies and Frameworks

| Technology | Purpose |
|---|---|
| Python | Main development language |
| PyTorch | Neural network training |
| Brevitas | Quantization-aware neural network training |
| ONNX | Intermediate neural network representation |
| QONNX | Quantized neural network model representation |
| FINN | FPGA-oriented quantized neural network compiler |
| HLS | High-Level Synthesis-oriented hardware generation |

### Important Resources

- [FINN Compiler – GitHub](https://github.com/Xilinx/finn)
- [FINN Documentation](https://finn.readthedocs.io/en/latest/)
- [FINN Project Website](https://xilinx.github.io/finn/)
- [Brevitas – GitHub](https://github.com/Xilinx/brevitas)
- [Brevitas Documentation](https://xilinx.github.io/brevitas/)
- [QONNX – GitHub](https://github.com/fastmachinelearning/qonnx)
- [FINN HLS Library](https://github.com/Xilinx/finn-hlslib)
- [FINN Examples](https://github.com/Xilinx/finn-examples)

---

## 3. Repository Structure

```text
BNN-MNIST-FINN/
│
├── BNN/
│   ├── train_export.py
│   ├── export_only.py
│   ├── requirements.txt
│   ├── bnn_mnist.pt
│   ├── bnn_mnist_clean.onnx
│   ├── bnn_mnist_qonnx.onnx
│   └── bnn_mnist_qonnx.onnx.data
│
├── FINN_MNIST/
│   ├── patch_gemm.py
│   ├── convert_model.py
│   ├── cleanup_model.py
│   ├── streamline_model.py
│   ├── convert_to_dotprod.py
│   ├── convert_to_hw.py
│   ├── generate_hls.py
│   │
│   ├── check_datatypes.py
│   ├── inspect_details.py
│   ├── inspect_dotprod.py
│   ├── inspect_finn.py
│   ├── inspect_gemm.py
│   ├── inspect_model.py
│   ├── inspect_next.py
│   │
│   └── Intermediate ONNX models
│
├── README.md
└── .gitignore
```

---

## 4. Project Workflow

The implementation is divided into two major stages.

### Stage 1: Binary Neural Network Development

The first stage involves training and exporting the quantized neural network using PyTorch and Brevitas.

**Step 1 – Model Training**

`train_export.py` implements and trains the W1A1 Binary Neural Network on the MNIST dataset.

The trained model is saved as:

`bnn_mnist.pt`

**Step 2 – QONNX Export**

The trained model is exported into QONNX format to preserve its quantization information.

The exported model is:

`bnn_mnist_qonnx.onnx`

The associated external tensor data file is:

`bnn_mnist_qonnx.onnx.data`

**Step 3 – ONNX Model Cleanup**

The exported model is processed to produce a cleaned ONNX representation.

This stage prepares the model for subsequent FINN transformations.

---

### Stage 2: FINN Compiler Workflow

The second stage focuses on transforming the quantized neural network into hardware-oriented representations.

The FINN workflow uses a sequence of model transformations rather than directly translating the original PyTorch model into hardware.

**Step 1 – GEMM Patching**

Script: `patch_gemm.py`

The original QONNX model contained GEMM operations with two inputs.

The model was patched by introducing zero-valued bias inputs to make the graph compatible with the subsequent FINN transformations.

Output:

`bnn_mnist_patched.onnx`

**Step 2 – Model Conversion**

Script: `convert_model.py`

The patched QONNX model is processed into a FINN-compatible ONNX representation.

Output:

`bnn_mnist_finn.onnx`

**Step 3 – Model Cleanup**

Script: `cleanup_model.py`

Performs additional graph transformations and cleanup operations.

Output:

`bnn_mnist_cleaned.onnx`

**Step 4 – Streamlining**

Script: `streamline_model.py`

Applies FINN streamlining transformations to simplify the computational graph and prepare it for hardware-oriented processing.

Output:

`bnn_mnist_streamlined.onnx`

**Step 5 – Dot Product Conversion**

Script: `convert_to_dotprod.py`

This is an important stage in the workflow.

The original binary neural network uses bipolar values:

- -1
- +1

The model is transformed into an XNOR-popcount representation.

For bipolar binary values:

- Matching bits produce an XNOR result of 1.
- Non-matching bits produce an XNOR result of 0.

The number of matching bits is obtained using a population-count operation.

The bipolar dot product can therefore be represented as:

`Dot Product = 2 × Popcount(XNOR(A, B)) - N`

where N represents the number of elements in the dot product.

The transformation uses:

- `ConvertBipolarToXnorPopcount()`
- `Streamline()`
- `InferDotProd()`

Output:

`bnn_mnist_dotprod.onnx`

The resulting graph contains:

- MultiThreshold operations
- DotProd operations
- Final scaling and offset operations

The original final scaling operation is mathematically represented by:

`0.0125 × (2P - 64)`

After conversion, the equivalent representation becomes:

`0.025 × P - 0.8`

where P is the population count.

**Step 6 – Hardware Layer Conversion**

Script: `convert_to_hw.py`

The dot-product model is further processed for hardware-oriented implementation.

The FINN transformation flow identifies operations that can be represented using specialized hardware operators.

**Step 7 – Hardware Specialization and Code Generation**

Script: `generate_hls.py`

The final stage performs hardware operator conversion and prepares the model for code generation.

The workflow includes:

- `InferThresholdingLayer`
- `InferElementwiseBinaryOperation`
- `InferShapes`
- `InferDataTypes`
- `RoundAndClipThresholds`
- `SpecializeLayers`
- `GiveUniqueNodeNames`
- `PrepareIP`

The resulting model contains specialized hardware nodes, including:

| Operation | Hardware Representation |
|---|---|
| MultiThreshold | Thresholding |
| DotProd | DotProd |
| Elementwise multiplication | ElementwiseMul |
| Elementwise addition | ElementwiseAdd |

The FINN workflow successfully completed its hardware preparation and code-generation stage.

---

## 5. Current Implementation Status

The project has progressed through the following stages:

| Stage | Status |
|---|---|
| BNN architecture implementation | Completed |
| Quantization-aware training | Implemented |
| PyTorch model export | Completed |
| QONNX export | Completed |
| GEMM graph patching | Completed |
| FINN-compatible model conversion | Completed |
| Model streamlining | Completed |
| Bipolar-to-XNOR-popcount conversion | Completed |
| DotProd inference | Completed |
| Hardware operator conversion | Completed |
| Hardware specialization | Completed |
| FINN IP preparation and code generation | Completed |

**Current scope:** The work focuses on neural network conversion, hardware operator specialization, and code-generation preparation.

HLS synthesis, Vivado implementation, FPGA bitstream generation, and on-board deployment have not yet been performed.

---

## 6. Running the Project

### BNN Training and Export

Navigate to the BNN directory:

```bash
cd BNN
```

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Train and export the model:

```bash
python train_export.py
```

Alternatively, use the export script:

```bash
python export_only.py
```

### FINN Model Processing

Navigate to the FINN directory:

```bash
cd FINN_MNIST
```

The conversion scripts can be executed in the following order:

```bash
python patch_gemm.py
python convert_model.py
python cleanup_model.py
python streamline_model.py
python convert_to_dotprod.py
python convert_to_hw.py
python generate_hls.py
```

**Note:** The FINN scripts require a compatible FINN, QONNX, and Python environment. The scripts in this repository represent the customized workflow used during development. They are not a replacement for the complete FINN installation procedure.

Refer to the official [FINN installation and getting-started documentation](https://finn.readthedocs.io/en/latest/getting_started.html) for environment setup and supported compiler workflows.

---

## 7. Learning Objectives

This project explores several concepts across machine learning and digital hardware design:

- Binary Neural Networks and quantization-aware training.
- Quantized neural network representations using QONNX.
- ONNX computational graph transformations.
- Bipolar arithmetic and XNOR-popcount operations.
- FINN compiler transformations.
- Dot-product hardware architectures.
- Thresholding-based neural network activation.
- FPGA-oriented hardware operator specialization.
- HLS-based hardware code-generation workflows.

---

## 8. References

1. Umuroglu et al., *FINN: A Framework for Fast, Scalable Binarized Neural Network Inference*, FPGA 2017.
2. Blott et al., *FINN-R: An End-to-End Deep-Learning Framework for Fast Exploration of Quantized Neural Networks*, ACM TRETS, 2018.

Additional resources:

- [FINN Compiler](https://github.com/Xilinx/finn)
- [FINN Documentation](https://finn.readthedocs.io/)
- [Brevitas](https://github.com/Xilinx/brevitas)
- [QONNX](https://github.com/fastmachinelearning/qonnx)

---

## Author

**Ameya Joshi**

GitHub: [@1mbot](https://github.com/1mbot)

Project Repository: [BNN-MNIST-FINN](https://github.com/1mbot/bnn-mnist-finn)
