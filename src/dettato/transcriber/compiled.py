"""The transcriber network compiled ahead of time with AOTInductor: a process loads machine code in milliseconds, where
``torch.compile`` takes about 45 s of every process that starts.

Inductor cannot compile the spectrogram's complex numbers nor cuDNN's GRU. Under ``torch.compile`` the GRU breaks the graph, so every
lane block is compiled on its own, once per dilation, until the recompile limit leaves the rest uncompiled. Here each stretch of
layers between two GRUs is one compiled segment. Segments hold no weights: they read the network's own tensors.

    network = Transcriber.from_pretrained("cuda").model
    compile_network(network, "transcriber.pt2")                      # minutes, once per GPU generation and torch version
    transcriber.load_compiled("transcriber.pt2")                     # in every process

A package runs on the GPU generation and the torch version it was compiled with (``package_name`` names both).
"""
from __future__ import annotations

from itertools import pairwise

import torch
import torch.nn as nn
import torch.nn.functional as F

from .frontend import N_KEYS
from .model import LaneGRU, LaneNet

BATCH = 2                                # windows per call, as Transcriber.run batches them


def package_name() -> str:
    """Where a package for this torch version and GPU belongs, e.g. torch-2.15.0/sm_86/transcriber.pt2 (sm_86: A10; sm_89: L4)."""
    major, minor = torch.cuda.get_device_capability()
    return f"torch-{torch.__version__.split('+')[0]}/sm_{major}{minor}/transcriber.pt2"


class Segment(nn.Module):
    """The layers between two GRUs; the first segment also holds the stem and the last one the refine blocks and the heads."""

    def __init__(self, net: LaneNet, start: int, stop: int):
        super().__init__()
        self.layers, self.n_lanes = net.layers[start:stop], net.n_lanes
        self.first, self.last = start == 0, stop == len(net.layers)
        if self.first:
            self.stem, self.down = net.stem, net.down
        if self.last:
            self.up_norm, self.refine, self.head = net.up_norm, net.refine, net.head

    def forward(self, h, stem=None):
        """First: features -> (h, stem). Middle: h -> (h,). Last: h, stem -> (logits (B, heads, T, 88), hidden)."""
        with torch.autocast(h.device.type, torch.bfloat16, enabled=h.is_cuda):
            if self.first:
                stem = self.stem(h)
                h = self.down(stem[:, :, :, :self.n_lanes])
            for layer in self.layers:
                h = layer(h)
            if not self.last:
                return (h, stem) if self.first else (h,)
            skip = stem[:, :, :, :self.n_lanes]
            h = self.up_norm(h.repeat_interleave(2, dim=2)[:, :, :skip.shape[2]] + skip)
            for layer in self.refine:
                h = layer(h)
            hidden = h[:, :, :, :N_KEYS]
            return self.head(hidden), hidden


def split(net: LaneNet):
    """-> (segments, the GRUs between them)."""
    grus = [i for i, layer in enumerate(net.layers) if isinstance(layer, LaneGRU)]
    return [Segment(net, a + 1, b) for a, b in pairwise([-1, *grus, len(net.layers)])], [net.layers[i] for i in grus]


class SegmentedNet(nn.Module):
    """A ``LaneNet`` whose segments run through ``runners`` (the segments themselves, or their compiled versions)."""

    def __init__(self, net: LaneNet, runners):
        super().__init__()
        self.net, self.head, self.runners = net, net.head, list(runners)
        self.grus = split(net)[1]

    def forward(self, audio, taps: dict | None = None):
        B = audio.shape[0]
        first, *middle, last = self.runners
        x = F.pad(audio, (0, 0, 0, BATCH - B))         # a silent window fills a song's odd last batch
        h, stem = first(self.net.front(x).contiguous())
        for gru, run in zip(self.grus, middle):
            h, = run(gru(h).contiguous())
        o, hidden = last(self.grus[-1](h).contiguous(), stem.contiguous())
        if taps is not None:
            taps["stem"], taps["hidden"] = stem[:B], hidden[:B]
        return {n: o[:B, i] for i, n in enumerate(self.net.head_names)}


@torch.no_grad()
def compile_network(net: LaneNet, path: str, n_samples: int) -> None:
    """Compile every segment for ``BATCH`` windows of ``n_samples`` and write the package (.pt2) to ``path``."""
    from torch._inductor import aot_compile
    from torch._inductor.package import package_aoti

    options = {
        "aot_inductor.package": True,
        "aot_inductor.package_constants_in_so": False,
        # the default targets the build machine's CPU: with AVX-512 it crashes on hosts without
        "cpp.march": "x86-64-v3" if torch.backends.cpu.get_cpu_capability().startswith("AVX") else None,
        "cpp.simdlen": 256,
        # channels-last moves the depthwise convolutions to a cuDNN kernel three times slower
        "layout_optimization": False,
    }
    files = {}

    def compiler(i, segment):
        def run(*inputs):
            exported = torch.export.export(segment, inputs, strict=False)
            files[f"segment{i}"] = aot_compile(exported.module(), inputs, options=options)
            print(f"dettato: compiled segment {i}", flush=True)
            return segment(*inputs)
        return run

    audio = 0.1 * torch.randn(BATCH, n_samples, device=next(net.parameters()).device)
    with torch.autocast(audio.device.type, torch.bfloat16, enabled=audio.is_cuda):
        SegmentedNet(net, [compiler(i, s) for i, s in enumerate(split(net)[0])])(audio)
    package_aoti(str(path), files)


def load_compiled(net: LaneNet, path: str) -> SegmentedNet:
    """``net`` running the compiled segments of the package at ``path``."""
    from torch.export.pt2_archive._package import load_pt2

    compiled = load_pt2(str(path)).aoti_runners
    runners = []
    for i, segment in enumerate(split(net)[0]):
        tensors = dict(segment.named_parameters()) | dict(segment.named_buffers())
        run = compiled[f"segment{i}"]
        run.load_constants({k: tensors[k].detach() for k in run.get_constant_fqns()}, check_full_update=True, user_managed=True)
        runners.append(run)
    return SegmentedNet(net, runners)
