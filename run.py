"""BatchNorm running statistics are not updated in eager mode on the neuron device."""
import torch
import torch_neuronx  # noqa: F401

def versions():
    import importlib.metadata as md
    import platform

    found = []
    for n in ("torch", "torch-neuronx", "neuronx-cc"):
        try:
            found.append(f"{n} {md.version(n)}")
        except md.PackageNotFoundError:
            pass
    return ", ".join(found) + f", Python {platform.python_version()}"

print(versions())
x = torch.randn(32, 4, generator=torch.Generator().manual_seed(0)) * 3 + 5
stats = {}
for dev in ("cpu", "neuron"):
    bn = torch.nn.BatchNorm1d(4).to(dev).train()
    bn(x.to(dev))
    stats[dev] = (bn.running_mean.cpu(), bn.running_var.cpu())
    print(f"{dev:7s} running_mean {stats[dev][0].tolist()}")
    print(f"{dev:7s} running_var  {stats[dev][1].tolist()}")

untouched = torch.equal(stats["neuron"][0], torch.zeros(4)) and torch.equal(stats["neuron"][1], torch.ones(4))
matches = torch.allclose(stats["cpu"][0], stats["neuron"][0], atol=1e-4)
print("RESULT:", "BUG REPRODUCED (statistics still at their initial values)" if untouched else "matches CPU" if matches else "differs from CPU")
