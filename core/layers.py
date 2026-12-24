from dataclasses import dataclass
from functools import partial
from typing import Callable

import matplotlib.colors as cl


@dataclass(frozen=True)
class Layer:
    key: str
    label: str
    cmap: str
    bar_name: str
    norm: Callable = cl.Normalize   # no parentheses


centered = partial(cl.TwoSlopeNorm, vcenter=0)

LAYERS = [
    Layer("aspect", "Aspect", "twilight", "Degrees (°)"),
    Layer("distRiver", "Distance to River", "Blues_r", "meters (m)"),
    Layer("elevation", "Elevation", "terrain", "meters (m)"),
    Layer("flowAccumulation", "Flow Accumulation", "inferno", "cells", cl.LogNorm),
    Layer("flowDirection", "Flow Direction", "tab10", ""),
    Layer("planCurv", "Planform Curvature", "coolwarm", "1/m (per meter)", centered),
    Layer("profCurv", "Profile Curvature", "RdBu_r", "1/m (per meter)", centered),
    Layer("relativeRelief", "Relative Relief", "cividis", "meters (m)"),
    Layer("slope", "Slope", "magma", "Degrees (°)"),
    Layer("TWI", "Topographic Wetness Index", "viridis", ""),
]