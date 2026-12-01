"""Turing retouch SDK — Python bindings over recovered 图灵精修 ONNX models.

Modules
-------
models    : registry mapping SDK roles → ONNX files (native ONNX + converted Sentis)
runtime   : onnxruntime session cache, image/tensor helpers, tiling
retouch   : high-level operators (neutral gray, textured smoothing, blemish, skin mask, inpaint)
datasets  : dataset → (input, target) pair generators for training
cli       : command-line entry point `turing-retouch`
"""
from .retouch import TuringRetoucher  # noqa: F401

__version__ = '0.1.0'
