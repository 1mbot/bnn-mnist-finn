"""Train a W1A1 binary neural network on MNIST with Brevitas, export to QONNX.

pip install torch torchvision brevitas onnx qonnx
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

from brevitas.nn import QuantIdentity, QuantLinear
from brevitas.quant.binary import (
    SignedBinaryActPerTensorConst,      # activation -> {-1, +1}
    SignedBinaryWeightPerTensorConst,   # weight     -> {-1, +1}
)
from brevitas.export import export_qonnx
from qonnx.util.cleanup import cleanup

HIDDEN = 64          # neurons per hidden layer (like FINN's "TFC" = 3 x 64)
EPOCHS = 15
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class ScalarScale(nn.Module):
    """Fixed scalar multiply on the logits (argmax-invariant, FINN removes it)."""
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        return x * self.scale


class BNN(nn.Module):
    def __init__(self, hidden=HIDDEN):
        super().__init__()
        layers = [QuantIdentity(act_quant=SignedBinaryActPerTensorConst)]  # binarize input
        in_f = 28 * 28
        for _ in range(3):
            layers += [
                QuantLinear(in_f, hidden, bias=False,
                            weight_quant=SignedBinaryWeightPerTensorConst),
                nn.BatchNorm1d(hidden),
                QuantIdentity(act_quant=SignedBinaryActPerTensorConst),
            ]
            in_f = hidden
        layers += [
            QuantLinear(in_f, 10, bias=False,
                        weight_quant=SignedBinaryWeightPerTensorConst),
            ScalarScale(1.0 / math.sqrt(in_f)),
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(torch.flatten(x, 1))


def main():
    # Pixels scaled to [-1, 1]; the first QuantIdentity then binarizes around 0.
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    train = datasets.MNIST("data", train=True, download=True, transform=tfm)
    test = datasets.MNIST("data", train=False, download=True, transform=tfm)
    train_dl = torch.utils.data.DataLoader(train, batch_size=100, shuffle=True)
    test_dl = torch.utils.data.DataLoader(test, batch_size=1000)

    model = BNN().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)

    for ep in range(EPOCHS):
        model.train()
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
        sched.step()

        model.eval()
        correct = 0
        with torch.no_grad():
            for x, y in test_dl:
                correct += (model(x.to(DEVICE)).argmax(1).cpu() == y).sum().item()
        print(f"epoch {ep + 1:2d}  test acc {correct / len(test):.4f}")

    torch.save(model.state_dict(), "bnn_mnist.pt")

    # ---- export ----
    model = model.cpu().eval()
    export_qonnx(model, torch.randn(1, 1, 28, 28), export_path="bnn_mnist_qonnx.onnx")
    cleanup("bnn_mnist_qonnx.onnx", out_file="bnn_mnist_clean.onnx")
    print("wrote bnn_mnist_clean.onnx")


if __name__ == "__main__":
    main()