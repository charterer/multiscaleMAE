"""Keep the historical timm 0.3.2 model compatible with pinned PyTorch 1.13.

PyTorch removed its private collections alias; timm uses it only to recognize
iterable size arguments. Restoring that alias changes no model operations or
checkpoint keys. Keep this bridge until the historical architecture is migrated
and numerically verified against archived checkpoints.
"""
import collections.abc
import torch._six

if not hasattr(torch._six, "container_abcs"):
    torch._six.container_abcs = collections.abc

import timm

if timm.__version__ != "0.3.2":
    raise RuntimeError("Historical MAE checkpoints require timm==0.3.2")
