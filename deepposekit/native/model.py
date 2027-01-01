"""Translate the Keras 3 StackedDenseNet graph into native PyTorch operations."""

from contextlib import contextmanager

import h5py
import torch
from torch import fx, nn
from torch.nn import functional as F


class _ImageNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)[:, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)[:, None, None])

    def forward(self, x):
        return (x / 255.0 - self.mean) / self.std


class _BatchNorm(nn.Module):
    """Keras tracks population variance and weights old statistics by momentum."""

    def __init__(self, channels, config):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(channels, dtype=torch.float32))
        self.register_buffer("running_mean", torch.zeros(channels, dtype=torch.float32))
        self.register_buffer("running_var", torch.ones(channels, dtype=torch.float32))
        self.momentum = config["momentum"]
        self.eps = config["epsilon"]
        self._fast = False

    def forward(self, x):
        if not self._fast:
            return self._normalize(x)
        if not self.training:
            return F.batch_norm(
                x, self.running_mean, self.running_var, self.weight, self.bias,
                training=False, eps=self.eps,
            )
        count = x.numel() // x.shape[1]
        if count <= 1:
            # PyTorch's training kernel requires multiple values per channel.
            return self._normalize(x.float()).to(x.dtype)

        # PyTorch normalizes with population variance but updates its buffer
        # with sample variance. Isolate that update before correcting it.
        update = torch.zeros_like(self.running_var)
        output = F.batch_norm(
            x, self.running_mean, update, self.weight, self.bias,
            training=True, momentum=1 - self.momentum, eps=self.eps,
        )
        with torch.no_grad():
            self.running_var.mul_(self.momentum).add_(update, alpha=(count - 1) / count)
        return output

    def _normalize(self, x):
        if self.training:
            variance, mean = torch.var_mean(x, dim=(0, 2, 3), correction=0)
            with torch.no_grad():
                self.running_mean.lerp_(mean, 1 - self.momentum)
                self.running_var.lerp_(variance, 1 - self.momentum)
        else:
            mean, variance = self.running_mean, self.running_var
        scale = torch.rsqrt(variance + self.eps) * self.weight
        return (x - mean[:, None, None]) * scale[:, None, None] + self.bias[:, None, None]


@contextmanager
def fast_batch_norm(network: nn.Module):
    """Temporarily use PyTorch batch normalization kernels in this network."""
    previous = [(layer, layer._fast) for layer in network.modules() if isinstance(layer, _BatchNorm)]
    try:
        for layer, _ in previous:
            layer._fast = True
        yield
    finally:
        for layer, enabled in previous:
            layer._fast = enabled


class _SubPixel(nn.Module):
    """TensorFlow packs channels by spatial offset, unlike nn.PixelShuffle."""

    def __init__(self, scale, up):
        super().__init__()
        self.scale = scale
        self.up = up

    def forward(self, x):
        s = self.scale
        x = x.permute(0, 2, 3, 1)
        n, h, w, c = x.shape
        if self.up:
            x = x.reshape(n, h, w, s, s, c // (s * s))
            shape = (n, h * s, w * s, c // (s * s))
        else:
            x = x.reshape(n, h // s, s, w // s, s, c)
            shape = (n, h // s, w // s, c * s * s)
        return x.permute(0, 1, 3, 2, 4, 5).reshape(shape).permute(0, 3, 1, 2)


def _conv(layer):
    cfg = layer["config"]
    shape = layer["build_config"]["input_shape"]
    kernel, stride = cfg["kernel_size"], cfg["strides"]
    if cfg["groups"] != 1 or cfg["dilation_rate"] != [1, 1]:
        raise ValueError("Unsupported grouped or dilated StackedDenseNet convolution")
    layers = []
    padding = 0
    if cfg["padding"] == "same":
        if stride == [1, 1]:
            padding = "same"
        else:
            # The stride-two stem pads even images asymmetrically in TensorFlow.
            pads = []
            for size, k, s in zip(shape[1:3], kernel, stride):
                extra = max(0, k - (size % s or s))
                pads[:0] = [extra // 2, extra - extra // 2]
            layers.append(nn.ZeroPad2d(tuple(pads)))
    elif cfg["padding"] != "valid":
        raise ValueError("Unsupported convolution padding")
    conv = nn.Conv2d(
        shape[-1],
        cfg["filters"],
        tuple(kernel),
        tuple(stride),
        padding=padding,
        bias=cfg["use_bias"],
        dtype=torch.float32,
    )
    conv.keras_name = cfg["name"]
    layers.append(conv)
    if cfg["activation"] == "selu":
        layers.append(nn.SELU())
    elif cfg["activation"] != "linear":
        raise ValueError("Unsupported convolution activation")
    return nn.Sequential(*layers)


def _module(layer):
    kind, cfg = layer["class_name"], layer["config"]
    if kind == "Functional" and cfg["name"] == "densenet121":
        return _translate(cfg, nested=True)
    if kind == "ImageNetPreprocess" and cfg["network"] == "densenet121":
        return _ImageNet()
    if kind == "Conv2D":
        return _conv(layer)
    if kind == "BatchNormalization":
        if not cfg["scale"] or not cfg["center"] or cfg.get("renorm"):
            raise ValueError("Unsupported BatchNormalization settings")
        norm = _BatchNorm(layer["build_config"]["input_shape"][-1], cfg)
        norm.keras_name = cfg["name"]
        return norm
    if kind == "Activation" and cfg["activation"] == "relu":
        return nn.ReLU()
    if kind == "ZeroPadding2D":
        vertical, horizontal = cfg["padding"]
        return nn.ZeroPad2d((*horizontal, *vertical))
    if kind in {"MaxPooling2D", "AveragePooling2D"} and cfg["padding"] == "valid":
        pool = nn.MaxPool2d if kind == "MaxPooling2D" else nn.AvgPool2d
        return pool(tuple(cfg["pool_size"]), tuple(cfg["strides"]))
    if kind in {"SubPixelUpscaling", "SubPixelDownscaling"}:
        return _SubPixel(cfg["scale_factor"], up=kind == "SubPixelUpscaling")
    raise ValueError(f"Unsupported StackedDenseNet layer or settings for {kind}")


def _translate(config, *, nested=False):
    # FX releases intermediate feature maps after their final consumer. Only
    # generated module indices and fixed operators enter the executable graph.
    graph, modules = fx.Graph(), {}
    x = graph.placeholder("images")
    if not nested:
        x = graph.call_method("float", (x,))
        x = graph.call_method("permute", (x, 0, 3, 1, 2))

    nodes = {}
    for i, layer in enumerate(config["layers"]):
        kind, cfg = layer["class_name"], layer["config"]
        name = cfg["name"]
        key = (name, 0, 0)
        if key in nodes or not cfg.get("trainable", True):
            raise ValueError(f"Duplicate or frozen layer {name}")
        if (
            cfg.get("data_format", "channels_last") != "channels_last"
            or cfg.get("axis", -1) not in (-1, 3)
        ):
            raise ValueError("Expected channels-last StackedDenseNet configuration")
        dtype = cfg.get("dtype", "float32")
        if isinstance(dtype, dict):
            dtype = dtype["config"]["name"]
        if dtype != "float32":
            raise ValueError(f"Expected float32 parameters for {name}")
        if kind == "InputLayer" and list(key) == config["input_layers"]:
            nodes[key] = x
            continue
        (inbound,) = layer["inbound_nodes"]
        if inbound.get("kwargs", {}).get("training") is not None:
            raise ValueError(f"Unsupported fixed training mode for {name}")
        (arg,) = inbound["args"]
        if kind == "Concatenate":
            inputs = [nodes[tuple(t["config"]["keras_history"])] for t in arg]
            nodes[key] = graph.call_function(torch.cat, (inputs, 1))
            continue
        value = nodes[tuple(arg["config"]["keras_history"])]
        if kind == "ImageNormalization":
            scaled = graph.call_function(torch.mul, (value, 2.0 / 255.0))
            nodes[key] = graph.call_function(torch.sub, (scaled, 1.0))
            continue
        target = f"layer_{i}"
        modules[target] = _module(layer)
        nodes[key] = graph.call_module(target, (value,))

    outputs = config["output_layers"]
    if isinstance(outputs[0], str):
        outputs = [outputs]
    values = [nodes[tuple(endpoint)] for endpoint in outputs]
    if nested:
        (output,) = values
        graph.output(output)
    else:
        if outputs != [[f"output_{i}", 0, 0] for i in range(len(outputs))]:
            raise ValueError("Expected ordered StackedDenseNet output heads")
        graph.output([graph.call_method("permute", (y, 0, 2, 3, 1)) for y in values])
    return fx.GraphModule(modules, graph)


def build_model(graph: dict) -> nn.Module:
    """Build a training-mode module from config.json. Inputs and outputs are NHWC."""
    try:
        if (
            graph["class_name"] != "Functional"
            or graph["config"]["name"] != "StackedDenseNet"
            or not graph["config"].get("trainable", True)
        ):
            raise ValueError("Expected a StackedDenseNet Functional graph")
        return _translate(graph["config"]).to(memory_format=torch.channels_last)
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("Malformed StackedDenseNet graph") from error


@torch.no_grad()
def load_weights(model: nn.Module, weights: h5py.File) -> None:
    """Load Keras 3 model.weights.h5 by layer identity, excluding optimizer slots."""
    variables = {}

    def collect(path, group):
        if path.endswith("/vars") and isinstance(group, h5py.Group) and len(group):
            name = group.attrs.get("name")
            if not name or name in variables:
                raise ValueError(f"Missing or duplicate layer identity at {path}")
            variables[name] = group

    if "layers" not in weights:
        raise ValueError("Missing Keras weights")
    weights["layers"].visititems(collect)
    for module in model.modules():
        if not isinstance(module, (nn.Conv2d, _BatchNorm)):
            continue
        name = module.keras_name
        group = variables.pop(name, None)
        tensors = [module.weight]
        if module.bias is not None:
            tensors.append(module.bias)
        if isinstance(module, _BatchNorm):
            tensors.extend((module.running_mean, module.running_var))
        if group is None or set(group) != {str(i) for i in range(len(tensors))}:
            raise ValueError(f"Missing or unexpected weights for {name}")
        for i, tensor in enumerate(tensors):
            dataset = group[str(i)]
            if isinstance(module, nn.Conv2d) and i == 0:
                tensor = tensor.permute(2, 3, 1, 0)  # view OIHW as Keras HWIO
            if not isinstance(dataset, h5py.Dataset) or dataset.shape != tensor.shape:
                raise ValueError(f"Wrong weight shape for {name} variable {i}")
            tensor.copy_(torch.from_numpy(dataset[()]))
    if variables:
        raise ValueError(f"Unexpected weighted layers: {sorted(variables)}")
