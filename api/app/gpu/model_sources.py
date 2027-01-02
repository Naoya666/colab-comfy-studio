"""Model source resolution. Credentials never appear in persisted URLs.

Network requests pin a public DNS result while retaining TLS SNI/Host, including
on redirects. No environment proxy, automatic redirect, or cross-host auth.
"""
from __future__ import annotations

import hashlib
import io
import ipaddress
import json
import logging
import os
import pickletools
import re
import socket
import struct
import threading
import time
import zipfile
from contextlib import closing, contextmanager
from contextvars import ContextVar
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlencode, urljoin, urlsplit, urlunsplit

import httpx

SHA = re.compile(r"^[a-fA-F0-9]{64}$")
SHORT_HASH = re.compile(r"^[a-fA-F0-9]{8,64}$")
SAFE_EXTENSIONS = {".safetensors", ".gguf", ".onnx"}
CONTROLLED_UPSCALE_EXTENSIONS = {".pt", ".pth"}
ULTRALYTICS_MODEL_TYPES = frozenset({"ultralytics_bbox", "ultralytics_segm"})
ULTRALYTICS_PT_EXTENSIONS = {".pt"}
CONTROLLED_PT_MODEL_TYPES = frozenset({"upscale_models"}) | ULTRALYTICS_MODEL_TYPES
CIVITAI_HOSTS = frozenset({"civitai.com", "civitai.red"})
PYTORCH_LEGACY_MAGIC = 0x1950A86A20F9469CFC6C
MAX_PICKLE_ENTRY_BYTES = 64 * 1024 * 1024
TRUSTED_UPSCALE_GITHUB_OWNERS = frozenset({
    "xinntao",
    "jingyunliang",
    "phhofm",
    "helaman",
    "chainner-org",
    "cszn",
    "k4yt3x",
    "umzi2",
    "sniklaus",
    "ultralytics",
    "bing-su",
})
SAFE_TORCH_PICKLE_GLOBALS = frozenset({
    ("collections", "OrderedDict"),
    ("torch", "Size"),
    ("torch._utils", "_rebuild_tensor"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch._utils", "_rebuild_device_tensor_from_numpy"),
    ("torch", "FloatStorage"),
    ("torch", "DoubleStorage"),
    ("torch", "HalfStorage"),
    ("torch", "BFloat16Storage"),
    ("torch", "IntStorage"),
    ("torch", "LongStorage"),
    ("torch", "ShortStorage"),
    ("torch", "CharStorage"),
    ("torch", "ByteStorage"),
    ("torch", "BoolStorage"),
    ("torch", "ComplexFloatStorage"),
    ("torch", "ComplexDoubleStorage"),
    ("torch", "UntypedStorage"),
    ("torch", "QUInt8Storage"),
    ("torch", "QInt8Storage"),
    ("torch", "QInt32Storage"),
    ("_codecs", "encode"),
    ("builtins", "set"),
    ("builtins", "frozenset"),
    ("builtins", "slice"),
    ("builtins", "bytearray"),
})
SAFE_ULTRALYTICS_PICKLE_GLOBALS = frozenset({
    ("__builtin__", "set"),
    ("__builtin__", "frozenset"),
    ("__builtin__", "slice"),
    ("__builtin__", "bytearray"),
    ("torch", "device"),
    ("torch.nn.parameter", "Parameter"),
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"),
})
SAFE_ULTRALYTICS_MODULE_CLASSES: dict[str, frozenset[str]] = {
    "ultralytics.nn.tasks": frozenset({
        "BaseModel", "DetectionModel", "SegmentationModel", "PoseModel",
        "ClassificationModel", "OBBModel", "RTDETRDetectionModel", "WorldModel", "Ensemble",
    }),
    "ultralytics.nn.modules": frozenset({
        "Conv", "Conv2", "LightConv", "DWConv", "DWConvTranspose2d", "ConvTranspose",
        "Focus", "GhostConv", "ChannelAttention", "SpatialAttention", "CBAM", "Concat", "RepConv", "Index",
        "DFL", "HGBlock", "HGStem", "SPP", "SPPF", "C1", "C2", "C3", "C2f", "C3x", "C3TR", "C3Ghost",
        "GhostBottleneck", "Bottleneck", "BottleneckCSP", "Proto", "RepC3", "C2fAttn", "C2fCIB", "C2PSA",
        "C3k", "C3k2", "PSA", "SCDown", "CIB", "Attention", "RepVGGDW", "A2C2f", "ABlock", "AAttn",
        "AreaAttention", "SPPELAN", "RepNCSPELAN4", "ADown", "CBFuse", "CBLinear", "Silence", "ELAN1",
        "AConv", "RepNBottleneck", "RepNCSP", "ResNetLayer", "ContrastiveHead", "BNContrastiveHead",
        "MaxSigmoidAttnBlock", "Detect", "Segment", "Pose", "Classify", "OBB", "RTDETRDecoder",
        "WorldDetect", "v10Detect", "YOLOEDetect", "YOLOESegment", "TransformerEncoderLayer", "AIFI",
        "TransformerLayer", "TransformerBlock", "MLPBlock", "MLP", "LayerNorm2d", "MSDeformAttn",
        "DeformableTransformerDecoder", "DeformableTransformerDecoderLayer", "RTDETRTransformer",
    }),
    "ultralytics.nn.modules.conv": frozenset({
        "Conv", "Conv2", "LightConv", "DWConv", "DWConvTranspose2d", "ConvTranspose",
        "Focus", "GhostConv", "ChannelAttention", "SpatialAttention", "CBAM", "Concat", "RepConv", "Index",
    }),
    "ultralytics.nn.modules.block": frozenset({
        "DFL", "HGBlock", "HGStem", "SPP", "SPPF", "C1", "C2", "C3", "C2f", "C3x", "C3TR", "C3Ghost",
        "GhostBottleneck", "Bottleneck", "BottleneckCSP", "Proto", "RepC3", "C2fAttn", "C2fCIB", "C2PSA",
        "C3k", "C3k2", "PSA", "SCDown", "CIB", "Attention", "RepVGGDW", "A2C2f", "ABlock", "AAttn",
        "AreaAttention", "SPPELAN", "RepNCSPELAN4", "ADown", "CBFuse", "CBLinear", "Silence", "ELAN1",
        "AConv", "RepNBottleneck", "RepNCSP", "ResNetLayer", "ContrastiveHead", "BNContrastiveHead",
        "MaxSigmoidAttnBlock",
    }),
    "ultralytics.nn.modules.head": frozenset({
        "Detect", "Segment", "Pose", "Classify", "OBB", "RTDETRDecoder",
        "WorldDetect", "v10Detect", "YOLOEDetect", "YOLOESegment",
    }),
    "ultralytics.nn.modules.transformer": frozenset({
        "TransformerEncoderLayer", "AIFI", "TransformerLayer", "TransformerBlock", "MLPBlock", "MLP",
        "LayerNorm2d", "MSDeformAttn", "DeformableTransformerDecoder",
        "DeformableTransformerDecoderLayer", "RTDETRTransformer",
    }),
    "models.yolo": frozenset({
        "Model", "BaseModel", "DetectionModel", "SegmentationModel", "ClassificationModel",
        "Detect", "Segment", "IDetect", "IKeypoint", "IAuxDetect",
    }),
    "models.common": frozenset({
        "Conv", "DWConv", "DWConvTranspose2d", "TransformerLayer", "TransformerBlock",
        "Bottleneck", "BottleneckCSP", "C3", "C3TR", "C3SPP", "C3Ghost", "SPP", "SPPF",
        "Focus", "GhostConv", "GhostBottleneck", "Contract", "Expand", "Concat", "Proto",
        "CrossConv", "RepC3", "MP", "SPPCSPC", "ImplicitA", "ImplicitM",
    }),
    "torch.nn.modules.container": frozenset({
        "Sequential", "ModuleList", "ModuleDict", "ParameterList", "ParameterDict",
    }),
    "torch.nn.modules.conv": frozenset({
        "Conv1d", "Conv2d", "Conv3d", "ConvTranspose1d", "ConvTranspose2d", "ConvTranspose3d",
    }),
    "torch.nn.modules.batchnorm": frozenset({
        "BatchNorm1d", "BatchNorm2d", "BatchNorm3d", "SyncBatchNorm",
    }),
    "torch.nn.modules.normalization": frozenset({
        "LayerNorm", "GroupNorm", "LocalResponseNorm", "RMSNorm",
    }),
    "torch.nn.modules.instancenorm": frozenset({
        "InstanceNorm1d", "InstanceNorm2d", "InstanceNorm3d",
    }),
    "torch.nn.modules.activation": frozenset({
        "ReLU", "ReLU6", "SiLU", "GELU", "LeakyReLU", "PReLU", "ELU", "CELU", "SELU",
        "Sigmoid", "Tanh", "Hardswish", "Hardsigmoid", "Hardtanh", "Softmax", "Softmax2d",
        "LogSoftmax", "Mish", "MultiheadAttention",
    }),
    "torch.nn.modules.pooling": frozenset({
        "MaxPool1d", "MaxPool2d", "MaxPool3d", "AvgPool1d", "AvgPool2d", "AvgPool3d",
        "AdaptiveAvgPool1d", "AdaptiveAvgPool2d", "AdaptiveAvgPool3d",
        "AdaptiveMaxPool1d", "AdaptiveMaxPool2d", "AdaptiveMaxPool3d",
    }),
    "torch.nn.modules.upsampling": frozenset({
        "Upsample", "UpsamplingNearest2d", "UpsamplingBilinear2d",
    }),
    "torch.nn.modules.linear": frozenset({"Linear", "Identity", "Bilinear"}),
    "torch.nn.modules.dropout": frozenset({
        "Dropout", "Dropout1d", "Dropout2d", "Dropout3d", "AlphaDropout",
    }),
    "torch.nn.modules.padding": frozenset({
        "ZeroPad2d", "ConstantPad1d", "ConstantPad2d", "ConstantPad3d",
        "ReflectionPad1d", "ReflectionPad2d", "ReplicationPad1d", "ReplicationPad2d",
    }),
    "torch.nn.modules.flatten": frozenset({"Flatten", "Unflatten"}),
    "torch.nn.modules.pixelshuffle": frozenset({"PixelShuffle", "PixelUnshuffle"}),
    "torch.nn.modules.fold": frozenset({"Fold", "Unfold"}),
    "torch.nn.modules.sparse": frozenset({"Embedding"}),
    "torch.nn.modules.loss": frozenset({
        "BCEWithLogitsLoss", "CrossEntropyLoss", "MSELoss", "L1Loss", "SmoothL1Loss",
    }),
}
MAX_ZIP_ENTRIES = 10_000
MAX_PICKLE_ENTRIES = 4


def _is_early_access_active(availability, early_access_ends_at) -> bool:
    avail = availability.strip().lower() if isinstance(availability, str) else ""
    if avail == "earlyaccess":
        return True
    if avail == "public":
        return False
    if isinstance(early_access_ends_at, str) and early_access_ends_at.strip():
        from datetime import datetime, timezone

        raw = early_access_ends_at.strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            ends_dt = datetime.fromisoformat(raw)
            if ends_dt.tzinfo is None:
                ends_dt = ends_dt.replace(tzinfo=timezone.utc)
            return ends_dt > datetime.now(timezone.utc)
        except ValueError:
            return False
    return False
_SAFE_ATTR_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
DISALLOWED_PICKLE_OPCODES = frozenset({"INST", "OBJ", "EXT1", "EXT2", "EXT4", "PERSID"})
HF_REPO_TYPE_ALIASES = {
    "model": "models",
    "models": "models",
    "dataset": "datasets",
    "datasets": "datasets",
    "space": "spaces",
    "spaces": "spaces",
}


_SOURCE_REQUEST = ContextVar("model_source_request", default=False)


def _omit_source_request(record):
    return not _SOURCE_REQUEST.get()


# HTTP client request logs can contain signed redirect URLs. Keep other
# clients' request logging and suppress transport tracing only for this stream.
for _logger_name in ("httpx", "httpcore.connection", "httpcore.http11", "httpcore.http2", "httpcore.proxy"):
    logging.getLogger(_logger_name).addFilter(_omit_source_request)


class ModelError(ValueError):
    pass


class SourceNotFound(ModelError):
    pass


def relative_path(value: str) -> str:
    if (not isinstance(value, str) or not value or len(value) > 512 or "\\" in value
            or any(ord(c) < 32 for c in value) or value.startswith("/")
            or any(p in {"", ".", ".."} for p in value.split("/")) or ":" in value):
        raise ModelError("模型文件路径无效，不能包含绝对路径或目录穿越")
    return value


def filename(value: str, *, model_type: str | None = None) -> str:
    value = relative_path(value)
    if "/" in value:
        raise ModelError("模型文件路径无效，不能包含绝对路径或目录穿越")
    ext = PurePosixPath(value).suffix.lower()
    if ext in SAFE_EXTENSIONS:
        return value
    if ext in CONTROLLED_UPSCALE_EXTENSIONS:
        if model_type == "upscale_models":
            return value
        if model_type in ULTRALYTICS_MODEL_TYPES and ext in ULTRALYTICS_PT_EXTENSIONS:
            return value
        raise ModelError("只允许 safetensors、gguf、onnx 文件；.pt/.pth 仅允许在 upscale_models 分类下受控导入，.pt 亦可在 ultralytics_bbox / ultralytics_segm 分类下经安全校验后导入")
    raise ModelError("只允许 safetensors、gguf、onnx 文件；可执行或 pickle 权重需先在可信环境转换")


def is_ultralytics_model_type(model_type: str | None) -> bool:
    return isinstance(model_type, str) and model_type in ULTRALYTICS_MODEL_TYPES


def is_controlled_upscale_extension(value: str) -> bool:
    return isinstance(value, str) and PurePosixPath(value).suffix.lower() in CONTROLLED_UPSCALE_EXTENSIONS


def is_allowed_controlled_pt(value: str, model_type: str | None) -> bool:
    if not isinstance(value, str):
        return False
    ext = PurePosixPath(value).suffix.lower()
    if model_type == "upscale_models":
        return ext in CONTROLLED_UPSCALE_EXTENSIONS
    if model_type in ULTRALYTICS_MODEL_TYPES:
        return ext in ULTRALYTICS_PT_EXTENSIONS
    return False


def _is_allowed_pickle_global(mod: str, attr: str, *, model_type: str | None = None) -> bool:
    if (mod, attr) in SAFE_TORCH_PICKLE_GLOBALS:
        return True
    if model_type in ULTRALYTICS_MODEL_TYPES:
        if (mod, attr) in SAFE_ULTRALYTICS_PICKLE_GLOBALS:
            return True
        allowed_classes = SAFE_ULTRALYTICS_MODULE_CLASSES.get(mod)
        if allowed_classes is not None and attr in allowed_classes:
            return True
    return False


def normalize_civitai_host(host: str | None) -> str | None:
    """Return the canonical Civitai host ('civitai.com' or 'civitai.red') for supported domains."""
    lower = (host or "").strip().lower()
    if lower in CIVITAI_HOSTS:
        return lower
    if lower.startswith("www.") and lower[4:] in CIVITAI_HOSTS:
        return lower[4:]
    return None


def is_civitai_host(host: str | None) -> bool:
    return normalize_civitai_host(host) is not None


def trusted_upscale_github_owners() -> frozenset[str]:
    extra = {
        item.strip().lower()
        for item in os.getenv("MODEL_LIBRARY_TRUSTED_UPSCALE_GITHUB_OWNERS", "").split(",")
        if item.strip()
    }
    return TRUSTED_UPSCALE_GITHUB_OWNERS | extra


def trusted_upscale_hosts() -> frozenset[str]:
    return frozenset(
        item.strip().lower()
        for item in os.getenv("MODEL_LIBRARY_TRUSTED_UPSCALE_HOSTS", "").split(",")
        if item.strip()
    )


def parse_github_release_url(url: str) -> tuple[str, str, str, str] | None:
    p = urlsplit(normalize_source_url(url))
    if p.hostname != "github.com":
        return None
    parts = [unquote(seg) for seg in p.path.split("/") if seg != ""]
    if len(parts) >= 6 and parts[2] == "releases" and parts[3] == "download":
        owner, repo, tag, asset = parts[0], parts[1], parts[4], "/".join(parts[5:])
        if (re.fullmatch(r"[\w.-]+", owner) and re.fullmatch(r"[\w.-]+", repo)
                and tag and "/" not in asset and asset not in {".", ".."}):
            return owner, repo, tag, asset
    return None


def validate_controlled_upscale_source(url: str | None, *, source: str | None = None) -> None:
    """Enforce trusted release origins for controlled .pt/.pth upscale imports."""
    if not url:
        raise ModelError("受控 .pt/.pth 超分模型必须提供可信 HTTPS 下载来源，不支持无来源本地或任意导入")
    normalized = normalize_source_url(url)
    p = urlsplit(normalized)
    host = (p.hostname or "").lower()
    if source == "huggingface" or host == "huggingface.co":
        if host != "huggingface.co":
            raise ModelError("Hugging Face 来源地址域名无效")
        parse_hf_url(normalized)
        return
    if host == "github.com":
        release = parse_github_release_url(normalized)
        if release and release[0].lower() in trusted_upscale_github_owners():
            return
        raise ModelError("未授权的 GitHub .pt/.pth 来源；upscale_models 仅允许受信任上游项目的 Release 发布文件")
    if source == "civitai" and host in CIVITAI_HOSTS:
        return
    if host in trusted_upscale_hosts():
        return
    raise ModelError("未授权的 .pt/.pth 来源；upscale_models 受控导入仅允许 Hugging Face、受信任 GitHub Release 或管理员授权来源")


def _inspect_pickle_stream(stream, *, expect_magic: int | None = None, model_type: str | None = None) -> tuple[set[tuple[str, str]], bool]:
    """Statically inspect one pickle stream using pickletools without executing any code."""
    globals_seen: set[tuple[str, str]] = set()
    stack: list[str | int | None | object] = []
    memo: dict[int, str | int | None] = {}
    mark = object()
    ops_count = 0
    saw_stop = False
    magic_matched = False

    def pop_value():
        return stack.pop() if stack else None

    def pop_to_mark():
        while stack:
            if stack.pop() is mark:
                return

    try:
        for op, arg, _pos in pickletools.genops(stream):
            ops_count += 1
            if ops_count > 2_000_000:
                raise ModelError("权重 pickle 指令数量超出安全上限，已拒绝导入")
            name = op.name
            if name in DISALLOWED_PICKLE_OPCODES:
                raise ModelError(f"检测到不安全的 pickle 指令（{name}），已拒绝导入")
            if name == "STOP":
                saw_stop = True
                break
            if name == "GLOBAL":
                mod, sep, attr = str(arg).partition(" ")
                if not sep or not _is_allowed_pickle_global(mod, attr, model_type=model_type):
                    raise ModelError(f"检测到未授权的 pickle 引用（{arg}），已拒绝导入")
                globals_seen.add((mod, attr))
                stack.append(None)
            elif name == "STACK_GLOBAL":
                attr = pop_value()
                mod = pop_value()
                if not isinstance(mod, str) or not isinstance(attr, str) or not _is_allowed_pickle_global(mod, attr, model_type=model_type):
                    raise ModelError("检测到未授权或不可静态解析的 STACK_GLOBAL 引用，已拒绝导入")
                globals_seen.add((mod, attr))
                stack.append(None)
            elif name in {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "SHORT_BINSTRING", "BINSTRING", "STRING"}:
                stack.append(arg if isinstance(arg, str) else None)
            elif name in {"LONG", "LONG1", "LONG4", "INT", "BININT", "BININT1", "BININT2"}:
                if expect_magic is not None and arg == expect_magic:
                    magic_matched = True
                stack.append(arg if isinstance(arg, int) else None)
            elif name == "MEMOIZE":
                top = stack[-1] if stack else None
                memo[len(memo)] = top if isinstance(top, (str, int)) else None
            elif name in {"PUT", "BINPUT", "LONG_BINPUT"}:
                top = stack[-1] if stack else None
                memo[int(arg)] = top if isinstance(top, (str, int)) else None
            elif name in {"GET", "BINGET", "LONG_BINGET"}:
                stack.append(memo.get(int(arg)))
            elif name == "MARK":
                stack.append(mark)
            elif name == "POP":
                pop_value()
            elif name == "POP_MARK":
                pop_to_mark()
            elif name == "DUP":
                stack.append(stack[-1] if stack else None)
            elif name in {"TUPLE", "LIST", "DICT", "FROZENSET"}:
                pop_to_mark()
                stack.append(None)
            elif name in {"SETITEMS", "APPENDS", "ADDITEMS"}:
                pop_to_mark()
            elif name == "TUPLE1":
                pop_value()
                stack.append(None)
            elif name in {"TUPLE2", "REDUCE", "BUILD", "NEWOBJ"}:
                pop_value()
                pop_value()
                stack.append(None)
            elif name in {"TUPLE3", "NEWOBJ_EX"}:
                pop_value()
                pop_value()
                pop_value()
                stack.append(None)
            elif name == "SETITEM":
                pop_value()
                pop_value()
            elif name == "APPEND":
                pop_value()
            elif name == "BINPERSID":
                pop_value()
                stack.append(None)
            elif name in {
                "NONE", "NEWTRUE", "NEWFALSE", "FLOAT", "BINFLOAT",
                "EMPTY_DICT", "EMPTY_LIST", "EMPTY_TUPLE", "EMPTY_SET",
                "BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8",
            }:
                stack.append(None)
            elif name in {"PROTO", "FRAME"}:
                continue
            else:
                raise ModelError(f"检测到不受支持的 pickle 指令（{name}），已拒绝导入")
    except ModelError:
        raise
    except (ValueError, EOFError, struct.error) as exc:
        raise ModelError("权重文件损坏或 pickle 结构异常，已拒绝导入") from exc
    if not saw_stop:
        raise ModelError("权重文件不完整或已损坏，已拒绝导入")
    if expect_magic is not None and not magic_matched:
        raise ModelError("无效的 PyTorch 权重文件头，已拒绝导入")
    return globals_seen, any(mod in {"torch", "torch._utils"} for mod, _ in globals_seen)


def validate_weight_prefix(prefix: bytes, filename_value: str, size: int | None = None, *, model_type: str | None = None) -> None:
    """Validate leading weight bytes without requiring the full file on disk."""
    if size is not None and size <= 0:
        raise ModelError("模型文件为空，已拒绝导入")
    ext = PurePosixPath(filename_value).suffix.lower()
    lower_prefix = prefix.lstrip().lower()

    if ext in SAFE_EXTENSIONS:
        if (prefix.startswith((b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05", b"PK\x03\x04", b"\x7fELF", b"MZ", b"#!"))
                or lower_prefix.startswith((b"<!doctype", b"<html", b"<?xml"))):
            raise ModelError("文件内容与扩展名不匹配或包含不受支持的格式（禁止通过修改扩展名绕过安全检查）")
        if ext == ".gguf" and not prefix.startswith(b"GGUF"):
            raise ModelError("无效的 GGUF 文件头，文件内容与扩展名不匹配")
        return

    if ext in CONTROLLED_UPSCALE_EXTENSIONS:
        if not is_allowed_controlled_pt(filename_value, model_type):
            raise ModelError("仅 upscale_models 分类允许受控导入 .pt/.pth 文件，ultralytics_bbox / ultralytics_segm 分类允许导入经安全校验的 .pt 文件")
        if size is not None and size < 16:
            raise ModelError("PyTorch 权重文件过小或已损坏，已拒绝导入")
        if not prefix.startswith((b"PK\x03\x04", b"\x80\x02")):
            raise ModelError("无效或不受支持的 PyTorch 权重文件格式（文件内容与 .pt/.pth 不匹配）")
        return

    raise ModelError("不支持的模型文件扩展名")


def validate_weight_file(path: Path, filename_value: str, size: int, *, model_type: str | None = None) -> None:
    """Byte-only static validation preventing spoofing and unsafe pickle payloads."""
    if size <= 0:
        raise ModelError("模型文件为空，已拒绝导入")
    ext = PurePosixPath(filename_value).suffix.lower()
    with path.open("rb") as stream:
        prefix = stream.read(64)

    validate_weight_prefix(prefix, filename_value, size, model_type=model_type)
    if ext in SAFE_EXTENSIONS:
        return

    if ext in CONTROLLED_UPSCALE_EXTENSIONS:
        if prefix.startswith(b"PK\x03\x04"):
            try:
                with zipfile.ZipFile(path, "r") as archive:
                    infos = archive.infolist()
                    if len(infos) > MAX_ZIP_ENTRIES:
                        raise ModelError("PyTorch ZIP 权重包含过多条目，已拒绝导入")
                    seen_names: set[str] = set()
                    pkl_infos: list[zipfile.ZipInfo] = []
                    for info in infos:
                        name = info.filename
                        if name.startswith("/") or ".." in PurePosixPath(name).parts:
                            raise ModelError("PyTorch ZIP 权重包含非法路径，已拒绝导入")
                        norm = name.lstrip("./")
                        if norm in seen_names:
                            raise ModelError("PyTorch ZIP 权重包含重复条目，已拒绝导入")
                        seen_names.add(norm)
                        if name == "data.pkl" or name.endswith("/data.pkl"):
                            pkl_infos.append(info)
                    if not pkl_infos:
                        raise ModelError("ZIP 文件缺少 PyTorch data.pkl 权重元数据，禁止伪造扩展名")
                    if len(pkl_infos) > MAX_PICKLE_ENTRIES:
                        raise ModelError("PyTorch ZIP 权重包含过多 data.pkl 条目，已拒绝导入")
                    saw_tensor = False
                    total_pkl_bytes = 0
                    for info in pkl_infos:
                        if info.file_size <= 0 or info.file_size > MAX_PICKLE_ENTRY_BYTES:
                            raise ModelError("PyTorch 权重元数据大小异常，已拒绝导入")
                        remaining_budget = MAX_PICKLE_ENTRY_BYTES - total_pkl_bytes
                        if remaining_budget <= 0:
                            raise ModelError("PyTorch 权重元数据总大小超出限制，已拒绝导入")
                        with archive.open(info, "r") as entry_stream:
                            raw_pkl = entry_stream.read(remaining_budget + 1)
                            if not raw_pkl or len(raw_pkl) > remaining_budget:
                                raise ModelError("PyTorch 权重元数据大小异常，已拒绝导入")
                            total_pkl_bytes += len(raw_pkl)
                            _, has_tensor = _inspect_pickle_stream(io.BytesIO(raw_pkl), model_type=model_type)
                            saw_tensor = saw_tensor or has_tensor
                    if not saw_tensor:
                        raise ModelError("权重文件不包含有效的 PyTorch 张量重建结构，已拒绝导入")
                    return
            except zipfile.BadZipFile as exc:
                raise ModelError("PyTorch ZIP 权重文件损坏，已拒绝导入") from exc
        if prefix.startswith(b"\x80\x02"):
            with path.open("rb") as stream:
                _inspect_pickle_stream(stream, expect_magic=PYTORCH_LEGACY_MAGIC, model_type=model_type)
                _inspect_pickle_stream(stream, model_type=model_type)
                _inspect_pickle_stream(stream, model_type=model_type)
                _, has_tensor = _inspect_pickle_stream(stream, model_type=model_type)
                if not has_tensor:
                    raise ModelError("权重文件不包含有效的 PyTorch 张量重建结构，已拒绝导入")
                # PyTorch _legacy_load also unpickles a 5th stream (deserialized_storage_keys)
                # immediately after stream 4; inspect it whenever additional bytes exist.
                pos = stream.tell()
                if stream.read(1):
                    stream.seek(pos)
                    _inspect_pickle_stream(stream, model_type=model_type)
                return
        raise ModelError("无效或不受支持的 PyTorch 权重文件格式（文件内容与 .pt/.pth 不匹配）")

    raise ModelError("不支持的模型文件扩展名")


def https_url(value: str, *, persisted=True) -> str:
    if not isinstance(value, str):
        raise ModelError("下载链接必须是 HTTPS 字符串")
    try:
        p = urlsplit(value)
        if (len(value) > 4096 or p.scheme != "https" or not p.hostname or p.username or p.password
                or p.port not in {None, 443} or p.fragment or any(ord(c) < 33 for c in value)):
            raise ValueError
        if persisted and any(
            k.lower() == "sig" or any(s in k.lower() for s in ("token", "key", "auth", "signature", "credential", "password", "secret"))
            for k in parse_qs(p.query)
        ):
            raise ModelError("链接含凭据或签名，请使用无密钥来源链接并在设置中配置 Token")
    except (ValueError, TypeError) as exc:
        raise ModelError("只允许无凭据的 HTTPS 公网链接") from exc
    return value


def normalize_source_url(value: str) -> str:
    """Percent-encode literal spaces in the URL path before strict HTTPS validation."""
    if isinstance(value, str) and " " in value and not any(ord(c) < 32 for c in value):
        p = urlsplit(value)
        if p.scheme == "https" and p.hostname and " " not in p.netloc and " " not in p.scheme:
            value = urlunsplit((p.scheme, p.netloc, p.path.replace(" ", "%20"), p.query, p.fragment))
    return https_url(value)


def normalize_hf_repo_type(value: str | None = None) -> str:
    if value is None or value == "":
        return "models"
    if isinstance(value, str):
        normalized = HF_REPO_TYPE_ALIASES.get(value.strip().lower())
        if normalized:
            return normalized
    raise ModelError("不支持的 Hugging Face 仓库类型")


def _validate_hf_repo_and_revision(repo: str, revision: str) -> None:
    if (not isinstance(repo, str) or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo)
            or any(seg in {".", ".."} for seg in repo.split("/"))
            or not isinstance(revision, str) or not revision
            or any(ord(c) < 33 for c in revision)):
        raise ModelError("Hugging Face 仓库或 revision 无效")


def hf_metadata_url(repo: str, revision: str, repo_type: str = "models") -> str:
    repo_type = normalize_hf_repo_type(repo_type)
    _validate_hf_repo_and_revision(repo, revision)
    return f"https://huggingface.co/api/{repo_type}/{repo}/revision/{quote(revision, safe='')}?blobs=true"


def hf_download_url(repo: str, revision: str, path: str, repo_type: str = "models") -> str:
    repo_type = normalize_hf_repo_type(repo_type)
    _validate_hf_repo_and_revision(repo, revision)
    path = relative_path(path)
    prefix = "" if repo_type == "models" else f"{repo_type}/"
    return f"https://huggingface.co/{prefix}{repo}/resolve/{quote(revision, safe='')}/{quote(path, safe='/')}"


def parse_hf_url(url: str) -> tuple[str, str, str, str | None, bool]:
    """Parse a Hugging Face URL into (repo_type, repo_id, revision, path, is_tree)."""
    p = urlsplit(normalize_source_url(url))
    if p.hostname != "huggingface.co":
        raise ModelError("不是有效的 Hugging Face 链接")
    parts = [unquote(seg) for seg in p.path.split("/") if seg != ""]
    if parts and parts[0] in {"datasets", "spaces"}:
        repo_type = parts[0]
        parts = parts[1:]
    else:
        repo_type = "models"
    if len(parts) < 2:
        raise ModelError("Hugging Face 链接缺少仓库")
    repo = f"{parts[0]}/{parts[1]}"
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or any(seg in {".", ".."} for seg in parts[:2]):
        raise ModelError("Hugging Face 仓库或 revision 无效")
    rest = parts[2:]
    if not rest:
        return repo_type, repo, "main", None, False
    action = rest[0]
    if action not in {"resolve", "blob", "tree"}:
        raise ModelError("不支持的 Hugging Face 链接路径，请使用仓库、resolve、blob 或 tree 链接")
    if len(rest) < 2 or not rest[1]:
        raise ModelError("Hugging Face 链接缺少 revision")
    revision = rest[1]
    _validate_hf_repo_and_revision(repo, revision)
    subpath = "/".join(rest[2:]) if len(rest) > 2 else None
    if action in {"resolve", "blob"} and not subpath:
        raise ModelError("Hugging Face 文件链接缺少文件路径")
    if subpath is not None:
        subpath = relative_path(subpath)
    return repo_type, repo, revision, subpath, action == "tree"


MAX_REDIRECTS = 10


def _is_forbidden_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str.split("%", 1)[0])
    except ValueError:
        return True
    return bool(
        not addr.is_global
        or addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def public_addresses(host: str) -> list[str]:
    try:
        addresses = list(dict.fromkeys(x[4][0] for x in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)))
        if not addresses or any(_is_forbidden_ip(ip) for ip in addresses):
            raise ModelError("下载地址指向内部、保留或本地网络，已拒绝")
        return addresses
    except OSError as exc:
        raise ModelError("下载域名解析失败，请检查来源链接") from exc


def _assert_proxy_target_host(host: str) -> None:
    """Pre-DNS SSRF check when routing model downloads through an explicit proxy."""
    lowered = (host or "").strip().lower().strip("[]").rstrip(".")
    if (
        not lowered
        or lowered == "localhost"
        or lowered.endswith((".localhost", ".local", ".internal"))
        or "." not in lowered
    ):
        raise ModelError("下载地址指向内部、保留或本地网络，已拒绝")
    try:
        ipaddress.ip_address(lowered.split("%", 1)[0])
        if _is_forbidden_ip(lowered):
            raise ModelError("下载地址指向内部、保留或本地网络，已拒绝")
        return
    except ValueError:
        pass
    if re.fullmatch(r"[0-9a-fA-FxX.]+", lowered):
        try:
            packed = socket.inet_aton(lowered)
            ip_str = str(ipaddress.IPv4Address(packed))
            if _is_forbidden_ip(ip_str):
                raise ModelError("下载地址指向内部、保留或本地网络，已拒绝")
        except OSError:
            pass


class SourceHTTP:
    def __init__(self, tokens=None, client=None, resolver=public_addresses):
        import threading

        from ..net_proxy import resolve_outbound_proxy

        self.tokens = tokens or {}
        self._owns_client = client is None
        self._proxy_url = resolve_outbound_proxy("default") if client is None else None
        self.client = client or httpx.Client(
            timeout=httpx.Timeout(30.0, read=180.0),
            follow_redirects=False,
            trust_env=False,
        )
        self._proxy_client: httpx.Client | None = (
            httpx.Client(
                timeout=httpx.Timeout(30.0, read=180.0),
                follow_redirects=False,
                proxy=self._proxy_url,
                trust_env=False,
            )
            if self._proxy_url
            else None
        )
        self.resolver = resolver
        self._pool_lock = threading.Lock()
        self._host_clients: dict[tuple[str, bool], httpx.Client] = {}
        self._ip_last_host: dict[str, str] = {}

    def _client_for_host(self, host: str, *, keep_alive: bool, use_proxy: bool = False) -> httpx.Client:
        if not self._owns_client:
            return self.client
        if not keep_alive:
            return self._proxy_client if (use_proxy and self._proxy_client is not None) else self.client
        pool_key = (host, bool(use_proxy and self._proxy_url))
        with self._pool_lock:
            existing = self._host_clients.get(pool_key)
            if existing is not None:
                return existing
            if len(self._host_clients) >= 16:
                oldest_key, oldest_client = next(iter(self._host_clients.items()))
                self._host_clients.pop(oldest_key, None)
                try:
                    oldest_client.close()
                except Exception:
                    pass
            extra: dict[str, Any] = {}
            if pool_key[1] and self._proxy_url:
                extra["proxy"] = self._proxy_url
            dedicated = httpx.Client(
                timeout=httpx.Timeout(30.0, read=180.0),
                follow_redirects=False,
                trust_env=False,
                limits=httpx.Limits(max_connections=16, max_keepalive_connections=16),
                **extra,
            )
            self._host_clients[pool_key] = dedicated
            return dedicated

    @contextmanager
    def stream(
        self,
        url,
        *,
        offset=0,
        end=None,
        validator=None,
        drive_token=None,
        keep_alive=False,
        allow_statuses=None,
    ):
        token = _SOURCE_REQUEST.set(True)
        try:
            with self._stream(
                url,
                offset,
                validator,
                drive_token,
                end=end,
                keep_alive=keep_alive,
                allow_statuses=allow_statuses,
            ) as response:
                yield response
        finally:
            _SOURCE_REQUEST.reset(token)

    def probe_range(self, url, *, drive_token=None):
        """Resolve redirects once via a 1-byte Range probe while preserving SSRF & auth rules."""
        with self.stream(
            url,
            offset=0,
            end=0,
            drive_token=drive_token,
            keep_alive=False,
            allow_statuses={200, 206, 405, 416, 501},
        ) as response:
            info = {
                "status_code": response.status_code,
                "content_range": response.headers.get("content-range", ""),
                "content_length": response.headers.get("content-length", ""),
                "content_type": response.headers.get("content-type", ""),
                "content_encoding": response.headers.get("content-encoding", "identity"),
                "etag": response.headers.get("etag"),
                "resource": response.extensions.get("studio_source_resource"),
                "final_url": response.extensions.get("studio_source_final_url") or url,
                "final_host": response.extensions.get("studio_source_final_host") or "",
                "initial_host": response.extensions.get("studio_source_initial_host") or "",
            }
            if response.status_code == 206 and (response.headers.get("content-length") or "").strip() == "1":
                try:
                    response.read()
                except httpx.HTTPError:
                    pass
            return info

    @contextmanager
    def _stream(
        self,
        url,
        offset,
        validator,
        drive_token,
        *,
        end=None,
        keep_alive=False,
        allow_statuses=None,
    ):
        from ..net_proxy import is_loopback_host, should_bypass_proxy

        initial_host = urlsplit(https_url(url, persisted=False)).hostname
        for hop in range(MAX_REDIRECTS + 1):
            parsed = urlsplit(https_url(url, persisted=False))
            host = parsed.hostname
            original = httpx.URL(url)
            if self._proxy_url and is_loopback_host(host):
                raise ModelError("下载地址指向内部、保留或本地网络，已拒绝")
            use_proxy = bool(self._proxy_url and not should_bypass_proxy(url))
            effective_keep_alive = bool(keep_alive)
            if use_proxy:
                _assert_proxy_target_host(host)
                request_url = original
                headers = {"Accept-Encoding": "identity"}
                req_extensions = None
            else:
                address = self.resolver(host)[0]
                request_url = original.copy_with(host=address)
                headers = {"Host": host, "Accept-Encoding": "identity"}
                req_extensions = {"sni_hostname": host.encode()}
                # Never pool across distinct hostnames that share a CDN edge IP:
                # httpcore pools by (scheme, ip, port) and ignores sni_hostname.
                if effective_keep_alive and not self._owns_client:
                    with self._pool_lock:
                        prev_host = self._ip_last_host.get(address)
                        if prev_host is not None and prev_host != host:
                            effective_keep_alive = False
                        else:
                            self._ip_last_host[address] = host
            if not effective_keep_alive:
                headers["Connection"] = "close"
            if end is not None:
                headers["Range"] = f"bytes={offset}-{end}"
                if validator:
                    headers["If-Range"] = validator
            elif offset:
                headers["Range"] = f"bytes={offset}-"
                if validator:
                    headers["If-Range"] = validator
            source = "huggingface" if host == "huggingface.co" else ("civitai" if host in CIVITAI_HOSTS else None)
            if host == initial_host and source and self.tokens.get(source):
                headers["Authorization"] = "Bearer " + self.tokens[source]
            if host == initial_host == "www.googleapis.com" and drive_token:
                headers["Authorization"] = "Bearer " + drive_token
            active_client = self._client_for_host(host, keep_alive=effective_keep_alive, use_proxy=use_proxy)
            try:
                build_kwargs: dict[str, Any] = {"headers": headers}
                if req_extensions is not None:
                    build_kwargs["extensions"] = req_extensions
                request = active_client.build_request("GET", request_url, **build_kwargs)
                request.headers.pop("Cookie", None)
                with closing(active_client.send(request, stream=True)) as response:
                    if response.status_code in {301, 302, 303, 307, 308}:
                        location = response.headers.get("location")
                        if not location:
                            raise ModelError("下载来源重定向缺少目标")
                        url = urljoin(url, location)
                        continue
                    allowed = allow_statuses is not None and response.status_code in allow_statuses
                    if not allowed and not ((offset or end is not None) and response.status_code in {206, 416}):
                        self.check(response)
                    response.extensions["studio_source_resource"] = hashlib.sha256(
                        f"{host}{parsed.path}".encode()
                    ).hexdigest()
                    response.extensions["studio_source_final_url"] = url
                    response.extensions["studio_source_final_host"] = host
                    response.extensions["studio_source_initial_host"] = initial_host
                    yield response
                    return
            except httpx.HTTPError:
                raise ModelError("来源网络连接中断，请重试；不会记录可能含凭据的响应内容") from None
        raise ModelError("下载来源重定向次数过多")

    @staticmethod
    def _inspect_auth_error(response) -> tuple[str, str]:
        """Classify a 401/403 response internally without ever echoing raw upstream text."""
        host = ""
        req = getattr(response, "request", None)
        if req is not None:
            host = str(req.headers.get("host") or getattr(req.url, "host", "") or "").lower()
        body_text = ""
        try:
            raw = bytearray()
            for chunk in response.iter_bytes(4096):
                raw.extend(chunk)
                if len(raw) >= 4096:
                    break
            body_text = bytes(raw[:4096]).decode("utf-8", errors="ignore").strip()
        except Exception:
            body_text = ""
        return host, body_text.lower()

    @staticmethod
    def check(response):
        code = response.status_code
        if code >= 400:
            if code in {401, 403}:
                host, body_lower = SourceHTTP._inspect_auth_error(response)
                civitai_host = normalize_civitai_host(host)
                if code == 401:
                    if civitai_host:
                        if any(k in body_lower for k in ("early access", "earlyaccess", "buzz", "purchase", "unlock")):
                            message = "鉴权失败：Civitai 模型处于 Early Access 或需 Buzz 积分解锁，请登录并解锁后重试"
                        else:
                            message = "鉴权失败，请配置或更新 Civitai API Token（部分模型/NSFW 版本需要登录凭据）"
                    elif host == "huggingface.co":
                        message = "鉴权失败，请配置或更新 Hugging Face Token（私有或受限仓库需要有效凭据）"
                    else:
                        message = "鉴权失败，请更新下载源凭据"
                else:
                    if civitai_host:
                        if any(k in body_lower for k in ("early access", "earlyaccess", "buzz", "purchase", "unlock", "paid")):
                            message = "无权限（Civitai Early Access / Buzz 积分解锁限制，或许可未接受）：请到 Civitai 页面使用积分/权限解锁后再试"
                        elif any(k in body_lower for k in ("login", "sign in", "unauthorized", "authentication", "nsfw")):
                            message = "无权限或许可未接受：Civitai 要求登录/配置有效 API Token，或需开启账号 NSFW 权限"
                        else:
                            message = "无权限或许可未接受：请确认 Civitai API Token、到页面接受许可，或检查该版本是否需要 Early Access / Buzz 解锁"
                    elif host == "huggingface.co":
                        if any(k in body_lower for k in ("gated", "access", "accept", "agreement", "license")):
                            message = "无权限或许可未接受：Hugging Face 受限（Gated）仓库需先在页面接受许可协议并配置 HF Token"
                        else:
                            message = "无权限或许可未接受，请到 Hugging Face 仓库页面授权/接受许可并确认 Token 权限"
                    else:
                        message = "无权限或许可未接受，请到来源页面授权/接受许可"
                raise ModelError(f"{message}（HTTP {code}）")
            message = {
                404: "模型或版本不存在，或链接已失效",
                429: "来源限流，请稍后重试",
            }.get(code, "来源服务错误，请稍后重试")
            error = SourceNotFound if code == 404 else ModelError
            raise error(f"{message}（HTTP {code}）")
        if code != 200:
            raise ModelError(f"来源返回非完整响应（HTTP {code}）")

    def json(self, url):
        with self.stream(url) as response:
            raw = bytearray()
            for chunk in response.iter_bytes(65536):
                raw.extend(chunk)
                if len(raw) > 16 * 1024 * 1024:
                    raise ModelError("来源元数据超过大小限制，请指定具体版本/文件")
        try:
            return json.loads(raw)
        except ValueError as exc:
            raise ModelError("来源未返回有效 JSON") from exc

    def close(self):
        with self._pool_lock:
            clients = list(self._host_clients.values())
            self._host_clients.clear()
            self._ip_last_host.clear()
        for cl in clients:
            try:
                cl.close()
            except Exception:
                pass
        if self._proxy_client is not None:
            try:
                self._proxy_client.close()
            except Exception:
                pass
        self.client.close()


CIVITAI_TYPES = {"Checkpoint": "checkpoints", "LORA": "loras", "LoCon": "loras", "DoRA": "loras", "VAE": "vae",
                 "TextualInversion": "embeddings", "Controlnet": "controlnet", "Upscaler": "upscale_models"}
_CIVITAI_OBFUSCATED_STEMS = frozenset({
    "lora",
    "locon",
    "dora",
    "checkpoint",
    "vae",
    "textualinversion",
    "controlnet",
    "upscaler",
    "hypernetwork",
    "poses",
    "wildcards",
    "other",
})


def is_civitai_obfuscated_filename(name: str | None) -> bool:
    """Return True when Civitai replaced a real NSFW filename with a generic type placeholder (e.g. LoRA.safetensors)."""
    if not isinstance(name, str) or not name.strip():
        return False
    return PurePosixPath(name.strip()).stem.lower() in _CIVITAI_OBFUSCATED_STEMS
CIVITAI_SEARCH_TYPE_MAP = {
    "checkpoints": "Checkpoint",
    "diffusion_models": "Checkpoint",
    "unet": "Checkpoint",
    "loras": "LORA",
    "locon": "LoCon",
    "dora": "DoRA",
    "vae": "VAE",
    "embeddings": "TextualInversion",
    "controlnet": "Controlnet",
    "upscale_models": "Upscaler",
    "hypernetworks": "Hypernetwork",
}
_HF_ONLY_SEARCH_TYPES = frozenset({
    "text_encoders",
    "clip",
    "clip_vision",
    "audio_encoders",
    "latent_upscale_models",
    "style_models",
    "gligen",
    "diffusers",
})


_HF_META_CACHE_TTL = 60.0
_HF_META_CACHE_MAX = 32
_HF_META_CACHE_LOCK = threading.Lock()
_HF_META_CACHE: dict[tuple[str, str, str, str], tuple[float, dict[str, Any]]] = {}


def clear_hf_metadata_cache() -> None:
    """Clear the process-local short-TTL Hugging Face repo metadata cache."""
    with _HF_META_CACHE_LOCK:
        _HF_META_CACHE.clear()


class Sources:
    def __init__(self, http):
        self.http = http
        self._local_hf_cache: dict[tuple[str, str, str], dict[str, Any]] = {}

    def _hf_cache_shared_enabled(self) -> bool:
        if not isinstance(self.http, SourceHTTP):
            return False
        if getattr(self.http, "use_hf_metadata_cache", None) is True:
            return True
        if getattr(self.http, "use_hf_metadata_cache", None) is False:
            return False
        client = getattr(self.http, "client", None)
        return isinstance(getattr(client, "_transport", None), httpx.HTTPTransport)

    def _fetch_hf_metadata(self, repo: str, revision: str, repo_type: str = "models") -> dict[str, Any]:
        repo_type = normalize_hf_repo_type(repo_type)
        _validate_hf_repo_and_revision(repo, revision)
        local_key = (repo_type, repo, revision)
        if local_key in self._local_hf_cache:
            return self._local_hf_cache[local_key]

        use_shared = self._hf_cache_shared_enabled()
        shared_key: tuple[str, str, str, str] | None = None
        if use_shared:
            raw_tok = str((getattr(self.http, "tokens", None) or {}).get("huggingface") or "")
            tok_digest = hashlib.sha256(raw_tok.encode("utf-8")).hexdigest()[:16] if raw_tok else "anon"
            shared_key = (repo_type, repo, revision, tok_digest)
            now = time.monotonic()
            with _HF_META_CACHE_LOCK:
                entry = _HF_META_CACHE.get(shared_key)
                if entry is not None:
                    ts, cached_meta = entry
                    if now - ts < _HF_META_CACHE_TTL:
                        self._local_hf_cache[local_key] = cached_meta
                        return cached_meta
                    _HF_META_CACHE.pop(shared_key, None)

        meta = self.http.json(hf_metadata_url(repo, revision, repo_type))
        if not isinstance(meta, dict):
            raise ModelError("Hugging Face 返回的仓库元数据格式无效")
        self._local_hf_cache[local_key] = meta
        if use_shared and shared_key is not None:
            now = time.monotonic()
            with _HF_META_CACHE_LOCK:
                if len(_HF_META_CACHE) >= _HF_META_CACHE_MAX:
                    oldest_key = min(_HF_META_CACHE.items(), key=lambda kv: kv[1][0])[0]
                    _HF_META_CACHE.pop(oldest_key, None)
                _HF_META_CACHE[shared_key] = (now, meta)
        return meta

    def civitai_version(self, version, *, host: str = "civitai.com", requested_type: str | None = None):
        civitai_host = normalize_civitai_host(host) or "civitai.com"
        model = version.get("model") or {}
        model_type = CIVITAI_TYPES.get(model.get("type"), "unknown")
        if model_type == "upscale_models":
            allowed = SAFE_EXTENSIONS | CONTROLLED_UPSCALE_EXTENSIONS
        elif requested_type in ULTRALYTICS_MODEL_TYPES:
            allowed = SAFE_EXTENSIONS | ULTRALYTICS_PT_EXTENSIONS
        else:
            allowed = SAFE_EXTENSIONS
        availability = version.get("availability")
        early_access_ends_at = version.get("earlyAccessEndsAt")
        early_access_config = version.get("earlyAccessConfig")
        is_early_access = _is_early_access_active(availability, early_access_ends_at)
        creator_obj = model.get("creator") if isinstance(model.get("creator"), dict) else None
        creator_name = creator_obj.get("username") if isinstance(creator_obj, dict) else None
        result = []
        for f in version.get("files") or []:
            ext = PurePosixPath(f["name"]).suffix.lower()
            if ext not in allowed:
                continue
            item_type = requested_type if (requested_type in ULTRALYTICS_MODEL_TYPES and ext in ULTRALYTICS_PT_EXTENSIONS) else model_type
            digest = (f.get("hashes") or {}).get("SHA256")
            entry = {"display_name": model.get("name") or version.get("name"), "filename": f["name"],
                     "model_type": item_type,
                     "architecture": version.get("baseModel") or "unknown", "source": "civitai",
                     "source_url": f"https://{civitai_host}/models/{version.get('modelId')}?modelVersionId={version['id']}",
                     "download_url": https_url(f["downloadUrl"]),
                     "expected_sha256": digest.lower() if isinstance(digest, str) and SHA.fullmatch(digest) else None,
                     "expected_size": None,  # sizeKB is rounded, not an exact byte count
                     "reported_size": round(float(f.get("sizeKB") or 0) * 1024),
                     "source_identity": {"model_id": version.get("modelId"), "version_id": version["id"], "file_id": f["id"]},
                     "version_name": version.get("name"), "trigger_words": version.get("trainedWords") or []}
            if isinstance(creator_name, str) and creator_name.strip():
                entry["creator"] = creator_name.strip()
            if model.get("nsfw") is True:
                entry["nsfw"] = True
            if isinstance(availability, str) and availability.strip() and availability.strip().lower() != "public":
                entry["availability"] = availability.strip()
            if is_early_access:
                entry["early_access"] = True
                if early_access_ends_at:
                    entry["early_access_ends_at"] = early_access_ends_at
                if isinstance(early_access_config, dict) and early_access_config:
                    entry["early_access_config"] = early_access_config
            result.append(entry)
        return result

    def _hf_resolve_url(self, url: str, *, model_type: str | None = None):
        repo_type, repo, revision, path, is_tree = parse_hf_url(url)
        try:
            return self.huggingface(repo, revision, path, repo_type=repo_type, is_tree=is_tree, model_type=model_type)
        except SourceNotFound as initial_error:
            if "/" in revision:  # An encoded slash already identifies the exact revision.
                raise
            # Disambiguate branch/tag names containing '/' (e.g. release/v1.0 or refs/pr/1).
            p = urlsplit(normalize_source_url(url))
            parts = [unquote(seg) for seg in p.path.split("/") if seg != ""]
            if parts and parts[0] in {"datasets", "spaces"}:
                parts = parts[1:]
            rest = parts[2:]
            if len(rest) < 3 or rest[0] not in {"resolve", "blob", "tree"}:
                raise
            action = rest[0]
            tail = rest[1:]
            candidates: list[tuple[str, str | None]] = []
            try:
                refs_data = self.http.json(f"https://huggingface.co/api/{repo_type}/{repo}/refs")
                ref_names = [
                    item.get("name")
                    for group in ("branches", "tags", "converts")
                    for item in (refs_data.get(group) or [])
                    if isinstance(item, dict) and isinstance(item.get("name"), str) and "/" in item["name"]
                ]
                for name in sorted(set(ref_names), key=len, reverse=True):
                    segs = name.split("/")
                    if tail[:len(segs)] == segs:
                        sub = "/".join(tail[len(segs):]) or None
                        if action in {"resolve", "blob"} and not sub:
                            continue
                        candidates.append((name, sub))
            except ModelError:
                pass
            max_split = min(len(tail) if action == "tree" else len(tail) - 1, 4)
            for idx in range(2, max_split + 1):
                cand_rev = "/".join(tail[:idx])
                cand_sub = "/".join(tail[idx:]) or None
                pair = (cand_rev, cand_sub)
                if pair not in candidates:
                    candidates.append(pair)
            for cand_rev, cand_sub in candidates:
                try:
                    return self.huggingface(repo, cand_rev, cand_sub, repo_type=repo_type, is_tree=(action == "tree"), model_type=model_type)
                except SourceNotFound:
                    continue
            raise initial_error

    def _github_release_metadata(self, owner: str, repo: str, tag: str, asset_name: str) -> tuple[int | None, str | None]:
        try:
            release = self.http.json(f"https://api.github.com/repos/{owner}/{repo}/releases/tags/{quote(tag, safe='')}")
        except ModelError as exc:
            if "HTTP 404" in str(exc):
                raise
            return None, None
        for asset in release.get("assets") or []:
            if asset.get("name") == asset_name:
                size = asset.get("size") if type(asset.get("size")) is int and asset["size"] > 0 else None
                raw_digest = asset.get("digest") or ""
                digest = None
                if isinstance(raw_digest, str) and raw_digest.lower().startswith("sha256:"):
                    candidate = raw_digest.split(":", 1)[1].strip()
                    if SHA.fullmatch(candidate):
                        digest = candidate.lower()
                return size, digest
        return None, None

    def _recover_civitai_version_filenames(self, version: dict[str, Any], *, host: str) -> dict[str, Any]:
        """When Civitai's version API obfuscates NSFW filenames (e.g. ``LoRA.safetensors``),
        look up the parent ``/api/v1/models/{modelId}`` record to restore the real filename.
        """
        raw_files = version.get("files") or []
        if not any(isinstance(f, dict) and is_civitai_obfuscated_filename(f.get("name")) for f in raw_files):
            return version
        model_id = version.get("modelId")
        if not model_id or not str(model_id).isdigit():
            return version
        civitai_host = normalize_civitai_host(host) or "civitai.com"
        version_id = str(version.get("id") or "")
        model_doc: dict[str, Any] | None = None
        by_file_id: dict[str, str] = {}
        by_sha256: dict[str, str] = {}
        for cand_host in ((civitai_host, "civitai.red") if civitai_host == "civitai.com" else (civitai_host,)):
            try:
                fetched = self.http.json(f"https://{cand_host}/api/v1/models/{model_id}")
            except ModelError:
                continue
            if not isinstance(fetched, dict):
                continue
            matched_ver = next(
                (v for v in (fetched.get("modelVersions") or []) if isinstance(v, dict) and str(v.get("id") or "") == version_id),
                None,
            )
            if not matched_ver:
                continue
            cand_by_file_id: dict[str, str] = {}
            cand_by_sha256: dict[str, str] = {}
            for mf in matched_ver.get("files") or []:
                if not isinstance(mf, dict):
                    continue
                mname = mf.get("name")
                if not isinstance(mname, str) or not mname.strip() or is_civitai_obfuscated_filename(mname):
                    continue
                if mf.get("id") is not None:
                    cand_by_file_id[str(mf["id"])] = mname
                msha = (mf.get("hashes") or {}).get("SHA256")
                if isinstance(msha, str) and msha.strip():
                    cand_by_sha256[msha.strip().lower()] = mname
            if cand_by_file_id or cand_by_sha256:
                model_doc = fetched
                by_file_id = cand_by_file_id
                by_sha256 = cand_by_sha256
                break
        if not by_file_id and not by_sha256:
            return version
        patched_files = []
        changed = False
        for f in raw_files:
            if not isinstance(f, dict) or not is_civitai_obfuscated_filename(f.get("name")):
                patched_files.append(f)
                continue
            real_name = by_file_id.get(str(f.get("id") or ""))
            if not real_name:
                fsha = (f.get("hashes") or {}).get("SHA256")
                if isinstance(fsha, str) and fsha.strip():
                    real_name = by_sha256.get(fsha.strip().lower())
            if real_name:
                patched_files.append({**f, "name": real_name})
                changed = True
            else:
                patched_files.append(f)
        if not changed:
            return version
        patched = {**version, "files": patched_files}
        if not patched.get("model") and isinstance(model_doc, dict):
            patched["model"] = model_doc
        return patched

    def _fetch_civitai_by_hash(self, value: str) -> tuple[dict[str, Any], str]:
        try:
            version = self.http.json("https://civitai.com/api/v1/model-versions/by-hash/" + value)
            return self._recover_civitai_version_filenames(version, host="civitai.com"), "civitai.com"
        except SourceNotFound:
            version = self.http.json("https://civitai.red/api/v1/model-versions/by-hash/" + value)
            return self._recover_civitai_version_filenames(version, host="civitai.red"), "civitai.red"

    @staticmethod
    def _civitai_file_matches_short_hash(file_entry: dict[str, Any], query_lower: str) -> bool:
        hashes = file_entry.get("hashes")
        if not isinstance(hashes, dict):
            return False
        for key, raw_val in hashes.items():
            if not isinstance(raw_val, str):
                continue
            val = raw_val.strip().lower()
            if not val:
                continue
            if val == query_lower:
                return True
            if str(key).lower() in {"sha256", "blake3"} and val.startswith(query_lower):
                return True
        return False

    def resolve(self, body):
        requested_type = body.get("model_type")
        if body.get("sha256"):
            value = body["sha256"]
            if not isinstance(value, str) or not SHA.fullmatch(value):
                raise ModelError("Hash 来源查询需要完整 SHA-256，不能把短 Hash 当作 SHA-256")
            version, host = self._fetch_civitai_by_hash(value)
            return [f for f in self.civitai_version(version, host=host, requested_type=requested_type) if f["expected_sha256"] == value.lower()]
        if body.get("hash"):
            raw_hash = body["hash"]
            value = raw_hash.strip() if isinstance(raw_hash, str) else ""
            if not SHORT_HASH.fullmatch(value):
                raise ModelError("Hash 查询需要 8–64 位十六进制哈希值（支持 AutoV2 短 Hash 或完整 SHA-256）")
            version, host = self._fetch_civitai_by_hash(value)
            all_files = self.civitai_version(version, host=host, requested_type=requested_type)
            value_lower = value.lower()
            if len(value) == 64:
                return [f for f in all_files if f["expected_sha256"] == value_lower]
            matched_file_ids = {
                raw_f.get("id")
                for raw_f in (version.get("files") or [])
                if isinstance(raw_f, dict) and self._civitai_file_matches_short_hash(raw_f, value_lower)
            }
            if matched_file_ids:
                narrowed = [
                    f for f in all_files
                    if (f.get("source_identity") or {}).get("file_id") in matched_file_ids
                ]
                if narrowed:
                    return narrowed
            return all_files
        if body.get("repo_id"):
            repo = body["repo_id"]
            return self.huggingface(
                repo,
                body.get("revision") or "main",
                body.get("filename"),
                repo_type=body.get("repo_type") or "models",
                model_type=requested_type,
            )
        url = normalize_source_url(body.get("url") or "")
        p = urlsplit(url)
        parts = [unquote(seg) for seg in p.path.split("/") if seg != ""]
        civitai_host = normalize_civitai_host(p.hostname)
        if civitai_host:
            query = parse_qs(p.query)
            version_id = (query.get("modelVersionId") or [None])[0]
            file_id = None
            if parts[:3] == ["api", "download", "models"] and len(parts) == 4:
                version_id = parts[3]
                file_id = (query.get("fileId") or [None])[0]
            if version_id:
                if not str(version_id).isdigit():
                    raise ModelError("Civitai 版本 ID 无效")
                try:
                    version = self.http.json(f"https://{civitai_host}/api/v1/model-versions/{version_id}")
                    resolved_host = civitai_host
                except SourceNotFound:
                    if civitai_host != "civitai.com":
                        raise
                    version = self.http.json(f"https://civitai.red/api/v1/model-versions/{version_id}")
                    resolved_host = "civitai.red"
                version = self._recover_civitai_version_filenames(version, host=resolved_host)
                files = self.civitai_version(
                    version,
                    host=resolved_host,
                    requested_type=requested_type,
                )
                if file_id is not None:
                    if not str(file_id).isdigit():
                        raise ModelError("Civitai 文件 ID 无效")
                    files = [f for f in files if str(f["source_identity"].get("file_id")) == str(file_id)]
                return files
            if len(parts) >= 2 and parts[0] == "models" and parts[1].isdigit():
                try:
                    model = self.http.json(f"https://{civitai_host}/api/v1/models/{parts[1]}")
                    resolved_host = civitai_host
                except SourceNotFound:
                    if civitai_host != "civitai.com":
                        raise
                    model = self.http.json(f"https://civitai.red/api/v1/models/{parts[1]}")
                    resolved_host = "civitai.red"
                return [f for v in model.get("modelVersions") or []
                        for f in self.civitai_version({**v, "model": model, "modelId": model["id"]}, host=resolved_host, requested_type=requested_type)]
            raise ModelError("请提供 Civitai 模型页面或指定版本链接")
        if p.hostname == "huggingface.co":
            return self._hf_resolve_url(url, model_type=requested_type)
        resolved_name = body.get("filename") or unquote(PurePosixPath(p.path).name)
        effective_type = requested_type or "unknown"
        expected_size = body.get("expected_size")
        expected_sha256 = body.get("expected_sha256")
        if resolved_name and is_controlled_upscale_extension(resolved_name):
            ext = PurePosixPath(resolved_name).suffix.lower()
            if requested_type in ULTRALYTICS_MODEL_TYPES:
                if ext not in ULTRALYTICS_PT_EXTENSIONS:
                    raise ModelError("ultralytics_bbox / ultralytics_segm 分类仅支持 safetensors、gguf、onnx 或 .pt 文件")
                validate_controlled_upscale_source(url, source="https")
                effective_type = requested_type
            elif requested_type in {None, "", "unknown", "upscale_models"}:
                validate_controlled_upscale_source(url, source="https")
                effective_type = "upscale_models"
            else:
                raise ModelError("只允许 safetensors、gguf、onnx 文件；.pt/.pth 仅允许在 upscale_models 分类下受控导入，.pt 亦可在 ultralytics_bbox / ultralytics_segm 分类下经安全校验后导入")
        gh = parse_github_release_url(url)
        if gh and (expected_size is None or expected_sha256 is None):
            gh_size, gh_sha = self._github_release_metadata(*gh)
            expected_size = expected_size if expected_size is not None else gh_size
            expected_sha256 = expected_sha256 if expected_sha256 is not None else gh_sha
        return [{"source": "https", "source_url": url, "download_url": url,
                 "filename": resolved_name,
                 "display_name": body.get("display_name") or resolved_name or None,
                 "model_type": effective_type,
                 "architecture": body.get("architecture") or "unknown", "expected_sha256": expected_sha256,
                 "expected_size": expected_size, "source_identity": {"url": url}}]

    def huggingface(self, repo, revision, path=None, *, repo_type="models", is_tree=False, model_type=None):
        repo_type = normalize_hf_repo_type(repo_type)
        _validate_hf_repo_and_revision(repo, revision)
        if path is not None:
            path = relative_path(path)
        meta = self._fetch_hf_metadata(repo, revision, repo_type)
        commit = meta.get("sha") or ""
        if not re.fullmatch(r"[a-fA-F0-9]{40}", commit):
            raise ModelError("无法固定 Hugging Face commit，请稍后重试")
        siblings = meta.get("siblings") or []
        if path and not is_tree:
            exact = [f for f in siblings if (f.get("rfilename") or "") == path]
            if not exact:
                raise SourceNotFound("仓库中未找到指定文件，请检查路径或版本（HTTP 404）")
            leaf = PurePosixPath(path).name
            if is_controlled_upscale_extension(leaf):
                leaf_ext = PurePosixPath(leaf).suffix.lower()
                if model_type in ULTRALYTICS_MODEL_TYPES:
                    if leaf_ext not in ULTRALYTICS_PT_EXTENSIONS:
                        raise ModelError("ultralytics_bbox / ultralytics_segm 分类仅支持 safetensors、gguf、onnx 或 .pt 文件")
                    allowed = SAFE_EXTENSIONS | ULTRALYTICS_PT_EXTENSIONS
                elif model_type in {None, "", "unknown", "upscale_models"}:
                    allowed = SAFE_EXTENSIONS | CONTROLLED_UPSCALE_EXTENSIONS
                else:
                    raise ModelError("只允许 safetensors、gguf、onnx 文件；.pt/.pth 仅允许在 upscale_models 分类下受控导入，.pt 亦可在 ultralytics_bbox / ultralytics_segm 分类下经安全校验后导入")
            else:
                filename(leaf, model_type=model_type)
                allowed = SAFE_EXTENSIONS
        else:
            if model_type == "upscale_models":
                allowed = SAFE_EXTENSIONS | CONTROLLED_UPSCALE_EXTENSIONS
            elif model_type in ULTRALYTICS_MODEL_TYPES:
                allowed = SAFE_EXTENSIONS | ULTRALYTICS_PT_EXTENSIONS
            else:
                allowed = SAFE_EXTENSIONS
        files = []
        for f in siblings:
            name = f.get("rfilename") or ""
            ext = PurePosixPath(name).suffix.lower()
            if ext not in allowed:
                continue
            if path:
                if is_tree:
                    if name != path and not name.startswith(path + "/"):
                        continue
                elif name != path:
                    continue
            relative_path(name)
            lfs = f.get("lfs") or {}
            digest = lfs.get("sha256")
            download = hf_download_url(repo, commit, name, repo_type)
            identity = {"repo_id": repo, "revision": commit, "filename": name}
            if repo_type != "models":
                identity["repo_type"] = repo_type
            if ext in CONTROLLED_UPSCALE_EXTENSIONS:
                item_type = model_type if model_type in ULTRALYTICS_MODEL_TYPES else "upscale_models"
            else:
                item_type = "unknown"
            files.append({"display_name": name, "filename": PurePosixPath(name).name,
                          "source": "huggingface", "source_url": download, "download_url": download,
                          "architecture": "unknown", "model_type": item_type,
                          "source_identity": identity,
                          "expected_sha256": digest.lower() if isinstance(digest, str) and SHA.fullmatch(digest) else None,
                          "expected_size": lfs.get("size") or f.get("size")})
        if is_tree and not files:
            if path and not any((f.get("rfilename") or "").startswith(path + "/") for f in siblings):
                raise SourceNotFound("仓库中未找到指定目录，请检查路径或版本（HTTP 404）")
            raise ModelError("该目录下没有符合当前分类安全策略的受支持模型文件（目录链接需选择具体权重文件）")
        return files

    def search_hf_files(
        self,
        repo_ids: list[str] | str,
        *,
        query: str = "",
        filenames: list[str] | None = None,
        model_type: str | None = None,
        revision: str = "main",
        repo_type: str = "models",
        limit: int = 50,
    ) -> dict[str, Any]:
        """Search supported weight files inside one or more explicit Hugging Face repositories."""
        if repo_ids is None:
            raw_repos: list[Any] = []
        elif isinstance(repo_ids, str):
            raw_repos = [repo_ids]
        elif isinstance(repo_ids, (list, tuple)):
            raw_repos = list(repo_ids)
        else:
            raise ModelError("repo_ids 必须为字符串或字符串数组")
        norm_repo_type = normalize_hf_repo_type(repo_type)
        cleaned_repos: list[tuple[str, str]] = []
        seen_repos: set[tuple[str, str]] = set()
        for item in raw_repos:
            if not isinstance(item, str):
                continue
            val = item.strip()
            eff_type = norm_repo_type
            if val.startswith(("https://huggingface.co/", "http://huggingface.co/")):
                parsed = urlsplit(val)
                segs = [unquote(s) for s in parsed.path.split("/") if s]
                if segs and segs[0] in {"datasets", "spaces"}:
                    eff_type = normalize_hf_repo_type(segs[0])
                    segs = segs[1:]
                if len(segs) >= 2:
                    val = f"{segs[0]}/{segs[1]}"
            if val and (val, eff_type) not in seen_repos:
                seen_repos.add((val, eff_type))
                cleaned_repos.append((val, eff_type))
        if not cleaned_repos:
            raise ModelError("请提供至少一个 Hugging Face 仓库 ID（如 owner/repo）")
        if len(cleaned_repos) > 10:
            raise ModelError("单次最多检索 10 个 Hugging Face 仓库")
        try:
            eff_limit = max(1, min(int(limit), 200))
        except (TypeError, ValueError) as exc:
            raise ModelError("limit 必须为整数") from exc

        clean_query = query.strip().lower() if isinstance(query, str) else ""
        query_tokens = [tok for tok in re.split(r"\s+", clean_query) if tok]
        if filenames is None:
            raw_filenames: list[Any] = []
        elif isinstance(filenames, str):
            raw_filenames = [filenames]
        elif isinstance(filenames, (list, tuple)):
            raw_filenames = list(filenames)
        else:
            raise ModelError("filenames 必须为字符串数组")
        requested_filenames: list[tuple[str, str]] = []
        for fn in raw_filenames:
            if isinstance(fn, str) and fn.strip():
                raw_fn = fn.strip()
                bn = PurePosixPath(raw_fn.replace("\\", "/")).name.lower()
                if bn:
                    requested_filenames.append((raw_fn, bn))
        wanted_basenames = {bn for _, bn in requested_filenames}
        wanted_stems = {PurePosixPath(bn).stem.lower() for bn in wanted_basenames if PurePosixPath(bn).stem}

        if model_type == "upscale_models":
            allowed = SAFE_EXTENSIONS | CONTROLLED_UPSCALE_EXTENSIONS
        elif model_type in ULTRALYTICS_MODEL_TYPES:
            allowed = SAFE_EXTENSIONS | ULTRALYTICS_PT_EXTENSIONS
        else:
            allowed = SAFE_EXTENSIONS

        repo_summaries: list[dict[str, Any]] = []
        matches: list[dict[str, Any]] = []
        matched_basenames: set[str] = set()
        warnings: list[str] = []

        for repo, eff_repo_type in cleaned_repos:
            try:
                _validate_hf_repo_and_revision(repo, revision)
                meta = self._fetch_hf_metadata(repo, revision, eff_repo_type)
            except ModelError as exc:
                warnings.append(f"{repo}: {exc}")
                repo_summaries.append({"repo_id": repo, "error": str(exc)})
                continue
            commit = meta.get("sha") or ""
            if not re.fullmatch(r"[a-fA-F0-9]{40}", commit):
                msg = "无法固定 Hugging Face commit"
                warnings.append(f"{repo}: {msg}")
                repo_summaries.append({"repo_id": repo, "error": msg})
                continue
            siblings = meta.get("siblings") or []
            total_supported = 0
            repo_matched = 0
            for f in siblings:
                if not isinstance(f, dict):
                    continue
                name = str(f.get("rfilename") or "")
                if not name:
                    continue
                ext = PurePosixPath(name).suffix.lower()
                if ext not in allowed:
                    continue
                try:
                    relative_path(name)
                except ModelError:
                    continue
                total_supported += 1
                leaf = PurePosixPath(name).name
                leaf_l = leaf.lower()
                name_l = name.lower()
                stem_l = PurePosixPath(leaf_l).stem.lower()

                exact_hit = False
                hit = False
                if wanted_basenames:
                    if leaf_l in wanted_basenames or name_l in wanted_basenames:
                        exact_hit = True
                        hit = True
                        matched_basenames.add(leaf_l)
                    elif stem_l in wanted_stems or any(bn in name_l for bn in wanted_basenames):
                        hit = True
                elif query_tokens:
                    hit = all(tok in name_l for tok in query_tokens)
                    exact_hit = clean_query == leaf_l or clean_query == name_l
                else:
                    hit = True

                if not hit:
                    continue
                repo_matched += 1
                lfs = f.get("lfs") or {}
                digest = lfs.get("sha256")
                download = hf_download_url(repo, commit, name, eff_repo_type)
                item_type = (
                    model_type
                    if (ext in CONTROLLED_UPSCALE_EXTENSIONS and model_type in ULTRALYTICS_MODEL_TYPES)
                    else ("upscale_models" if ext in CONTROLLED_UPSCALE_EXTENSIONS else (model_type or "unknown"))
                )
                matches.append(
                    {
                        "repo_id": repo,
                        "revision": commit,
                        "path": name,
                        "filename": leaf,
                        "model_type": item_type,
                        "expected_size": lfs.get("size") or f.get("size"),
                        "expected_sha256": digest.lower() if isinstance(digest, str) and SHA.fullmatch(digest) else None,
                        "download_url": download,
                        "source_url": download,
                        "exact_match": exact_hit,
                    }
                )
            repo_summaries.append(
                {
                    "repo_id": repo,
                    "revision": commit,
                    "total_model_files": total_supported,
                    "matched_count": repo_matched,
                }
            )

        matches.sort(key=lambda m: (not m.get("exact_match"), str(m.get("filename") or "").lower(), str(m.get("path") or "").lower()))
        total_matched = len(matches)
        truncated = total_matched > eff_limit
        out: dict[str, Any] = {
            "repos": repo_summaries,
            "total_matched": total_matched,
            "returned": min(total_matched, eff_limit),
            "truncated": truncated,
            "matches": matches[:eff_limit],
            "warnings": warnings,
        }
        if requested_filenames:
            out["missing_filenames"] = [raw_fn for raw_fn, bn in requested_filenames if bn not in matched_basenames]
        return out

    def _search_civitai_host(
        self,
        host: str,
        source_name: str,
        params: dict[str, Any],
    ) -> list[tuple[str | None, dict[str, Any]]]:
        data = self.http.json(f"https://{host}/api/v1/models?" + urlencode(params))
        items = data.get("items") if isinstance(data, dict) else None
        results: list[tuple[str | None, dict[str, Any]]] = []
        for m in items or []:
            if not (isinstance(m, dict) and m.get("id") is not None and m.get("name")):
                continue
            model_id_str = str(m["id"])
            item: dict[str, Any] = {
                "name": m["name"],
                "source": source_name,
                "url": f"https://{host}/models/{m['id']}",
            }
            c_creator = (m.get("creator") or {}).get("username") if isinstance(m.get("creator"), dict) else None
            if isinstance(c_creator, str) and c_creator.strip():
                item["creator"] = c_creator.strip()
            if isinstance(m.get("type"), str) and m["type"]:
                item["type"] = m["type"]
            if isinstance(m.get("nsfw"), bool):
                item["nsfw"] = m["nsfw"]
            stats = m.get("stats") if isinstance(m.get("stats"), dict) else None
            if stats and isinstance(stats.get("downloadCount"), int):
                item["downloads"] = stats["downloadCount"]
            versions = m.get("modelVersions") if isinstance(m.get("modelVersions"), list) else []
            base_models = list(
                dict.fromkeys(
                    v.get("baseModel")
                    for v in versions
                    if isinstance(v, dict) and isinstance(v.get("baseModel"), str) and v.get("baseModel")
                )
            )
            if base_models:
                item["base_models"] = base_models
            if any(
                isinstance(v, dict)
                and _is_early_access_active(v.get("availability"), v.get("earlyAccessEndsAt"))
                for v in versions
            ):
                item["early_access"] = True
            results.append((model_id_str, item))
        return results

    def search_with_warnings(
        self,
        query: str = "",
        *,
        include_nsfw: bool = True,
        include_civitai_red: bool = False,
        creator: str | None = None,
        source: str | None = None,
        model_type: str | None = None,
        base_model: str | None = None,
        limit: int = 20,
    ):
        clean_query = query.strip() if isinstance(query, str) else ""
        clean_creator = creator.strip() if isinstance(creator, str) and creator.strip() else None
        clean_base_model = base_model.strip() if isinstance(base_model, str) and base_model.strip() else None
        if not clean_query and not clean_creator:
            raise ModelError("搜索名称或作者名至少需提供一个")
        if clean_query and len(clean_query) > 200:
            raise ModelError("搜索名称需为 1–200 字符")
        if clean_creator and len(clean_creator) > 100:
            raise ModelError("作者名长度不能超过 100 字符")
        if clean_base_model and len(clean_base_model) > 100:
            raise ModelError("底模名称长度不能超过 100 字符")
        norm_source = (source or "all").strip().lower()
        if norm_source == "hf":
            norm_source = "huggingface"
        elif norm_source in {"civitai.red", "red"}:
            norm_source = "civitai_red"
        if norm_source not in {"all", "civitai", "civitai_red", "huggingface"}:
            raise ModelError("source 仅支持 all、civitai、civitai_red 或 huggingface")
        clean_type = model_type.strip().lower() if isinstance(model_type, str) and model_type.strip() else None
        mapped_civitai_type: str | None = None
        is_hf_only_type = False
        if clean_type is not None:
            mapped_civitai_type = CIVITAI_SEARCH_TYPE_MAP.get(clean_type)
            if not mapped_civitai_type:
                if clean_type in _HF_ONLY_SEARCH_TYPES:
                    is_hf_only_type = True
                else:
                    supported = "、".join(sorted(set(CIVITAI_SEARCH_TYPE_MAP) | _HF_ONLY_SEARCH_TYPES))
                    raise ModelError(f"不支持的 model_type 类型筛选「{clean_type}」，仅支持：{supported}")
            if norm_source == "huggingface" and not is_hf_only_type:
                raise ModelError(
                    f"Hugging Face 搜索不支持按 model_type（{clean_type}）筛选，请去掉 model_type 或改用 source=civitai"
                )
            if is_hf_only_type and norm_source in {"civitai", "civitai_red"}:
                raise ModelError(
                    f"Civitai 不支持按 {clean_type} 分类筛选，请去掉 model_type 或改用 source=huggingface / source=all"
                )
        if clean_base_model is not None and norm_source == "huggingface":
            raise ModelError(
                f"Hugging Face 搜索不支持按底模（{clean_base_model}）筛选，请去掉 base_model 或改用 source=civitai"
            )
        try:
            eff_limit = max(1, min(int(limit), 50))
        except (TypeError, ValueError) as exc:
            raise ModelError("limit 必须为整数") from exc

        candidates = []
        warnings = []
        errors = []
        enabled_sources = 0
        seen_civitai_ids: set[str] = set()

        civitai_params: dict[str, Any] = {
            "limit": eff_limit,
            "nsfw": "true" if include_nsfw else "false",
        }
        if clean_query:
            civitai_params["query"] = clean_query
        if clean_creator:
            civitai_params["username"] = clean_creator
        if mapped_civitai_type:
            civitai_params["types"] = mapped_civitai_type
        if clean_base_model:
            civitai_params["baseModels"] = clean_base_model

        if is_hf_only_type and norm_source == "all":
            warnings.append(
                f"Civitai 无原生 {clean_type} 分类筛选，已跳过 Civitai 并保留 Hugging Face 关键词搜索"
            )
        elif is_hf_only_type and norm_source == "huggingface":
            warnings.append(
                f"Hugging Face 无原生 {clean_type} 分类筛选，已按关键词搜索 Hugging Face"
            )

        if norm_source in {"all", "civitai"} and not is_hf_only_type:
            enabled_sources += 1
            try:
                for model_id_str, item in self._search_civitai_host("civitai.com", "civitai", civitai_params):
                    if model_id_str:
                        seen_civitai_ids.add(model_id_str)
                    candidates.append(item)
            except ModelError as exc:
                errors.append(str(exc))
                warnings.append(f"Civitai 暂不可用：{exc}")

        if (norm_source == "civitai_red" or (norm_source == "all" and include_civitai_red)) and not is_hf_only_type:
            enabled_sources += 1
            try:
                for model_id_str, item in self._search_civitai_host("civitai.red", "civitai_red", civitai_params):
                    if model_id_str and model_id_str in seen_civitai_ids:
                        continue
                    if model_id_str:
                        seen_civitai_ids.add(model_id_str)
                    candidates.append(item)
            except ModelError as exc:
                errors.append(str(exc))
                warnings.append(f"Civitai.red 暂不可用：{exc}")

        if norm_source in {"all", "huggingface"}:
            if clean_type is not None or clean_base_model is not None:
                reasons = []
                if clean_type is not None:
                    reasons.append(f"model_type（{clean_type}）")
                if clean_base_model is not None:
                    reasons.append(f"底模（{clean_base_model}）")
                warnings.append(
                    f"Hugging Face 不支持按{'与'.join(reasons)}筛选，以下 Hugging Face 结果仅按关键词匹配"
                )
            enabled_sources += 1
            try:
                hf_params: dict[str, Any] = {"limit": eff_limit}
                if clean_query:
                    hf_params["search"] = clean_query
                if clean_creator:
                    hf_params["author"] = clean_creator
                hf = self.http.json("https://huggingface.co/api/models?" + urlencode(hf_params))
                for m in (hf if isinstance(hf, list) else []):
                    if not (isinstance(m, dict) and m.get("id")):
                        continue
                    item = {
                        "name": m["id"],
                        "source": "huggingface",
                        "url": "https://huggingface.co/" + m["id"],
                    }
                    if isinstance(m.get("author"), str) and m["author"].strip():
                        item["creator"] = m["author"].strip()
                    if isinstance(m.get("downloads"), int):
                        item["downloads"] = m["downloads"]
                    if isinstance(m.get("likes"), int):
                        item["likes"] = m["likes"]
                    if m.get("gated"):
                        item["gated"] = m["gated"]
                    candidates.append(item)
            except ModelError as exc:
                errors.append(str(exc))
                warnings.append(f"Hugging Face 暂不可用：{exc}")

        if enabled_sources and len(errors) == enabled_sources:
            raise ModelError(errors[0])
        return candidates, warnings

    def search(
        self,
        query: str = "",
        *,
        include_nsfw: bool = True,
        include_civitai_red: bool = False,
        creator: str | None = None,
        source: str | None = None,
        model_type: str | None = None,
        base_model: str | None = None,
        limit: int = 20,
    ):
        candidates, _ = self.search_with_warnings(
            query,
            include_nsfw=include_nsfw,
            include_civitai_red=include_civitai_red,
            creator=creator,
            source=source,
            model_type=model_type,
            base_model=base_model,
            limit=limit,
        )
        return candidates
