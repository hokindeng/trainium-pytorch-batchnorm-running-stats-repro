# BatchNorm running_mean / running_var are not updated in eager mode

**Area:** eager · wrong result, no error · **Status:** reproduces on torch-neuronx 2.14.3.1 with neuronx-cc 2.29 (December 2026) · **Run time:** under a minute

One forward pass of `BatchNorm1d(4).train()` on the device leaves `running_mean` and `running_var` at their initial values. The output of the layer is correct, since training mode uses batch statistics, so training looks normal. A model trained on the device and then evaluated, probed or checkpointed uses the initial statistics.

We saw the same for `BatchNorm2d` / `BatchNorm3d`, `F.batch_norm(training=True)`, under bf16 autocast, with and without gradients, and for `InstanceNorm` with `track_running_stats=True`. Under `torch.compile(backend="neuron")` the buffers are updated, except with `momentum=None` (cumulative average), which stays wrong.

Our workaround is a forward hook that computes the batch statistics and writes the buffers when the module is on a `neuron` device.

## Expected

`running_mean` and `running_var` updated as on CPU.

## Why it matters

Evaluation, linear probing and checkpoints of any BatchNorm model trained in eager mode use the initial statistics (mean 0, variance 1). Training metrics look normal, since training mode uses batch statistics.

## Run

Needs a Trainium instance with the Neuron PyTorch packages (we used the DLAMI environment `aws_neuronx_venv_torch_neuronx_2_14_3_1`); uses one NeuronCore. No dataset and no library other than `torch` and `torch-neuronx`.

```bash
python run.py
```

Every run ends with a `RESULT:` line. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (one forward pass on CPU and on the device).

## Output on trn2

```
$ python run.py
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
cpu     running_mean [0.4401097297668457, 0.5088955760002136, 0.5626612901687622, 0.5512627363204956]
cpu     running_var  [1.735352635383606, 2.3786399364471436, 1.6187447309494019, 1.782821774482727]
neuron  running_mean [0.0, 0.0, 0.0, 0.0]
neuron  running_var  [1.0, 1.0, 1.0, 1.0]
RESULT: BUG REPRODUCED (statistics still at their initial values)
```

Same text as a file: [`results/trn2_output.txt`](results/trn2_output.txt).

## Environment

```
torch-neuronx             : 2.14.3.1.5+b3b0a82
torch                     : 2.14.0+cpu
neuronx-cc                : 2.29.40821.0+49bd17bc
nki                       : 0.8.1+48175565016.gc1567cff
Neuron driver             : 2.32.27.0
aws-neuronx-runtime-lib   : 2.36.47.0-16ab5d80c
aws-neuronx-collectives   : 2.36.15.0-8875d385c
aws-neuronx-tools         : 2.34.58.0-e55ceef94
instance type             : trn2.48xlarge
logical NeuronCore config : 2
device usable from torch  : yes
OS                        : Linux-7.0.0-1021-aws-x86_64-with-glibc2.39
Python                    : 3.12.3
```

(`python -m torch_neuronx.collect_env`, Neuron DLAMI venv `aws_neuronx_venv_torch_neuronx_2_14_3_1`.)

## Context

Found while adding Trainium support (native PyTorch backend) to [stable-pretraining](https://github.com/galilai-group/stable-pretraining), a self-supervised learning library, by comparing every method with CPU on identical weights, inputs and random draws. Reported to the AWS Neuron team as [aws-neuron/torch-neuronx#1073](https://github.com/aws-neuron/torch-neuronx/issues/1073).

Author: Hokin Deng · License: Apache-2.0
