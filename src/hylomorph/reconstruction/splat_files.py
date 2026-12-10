"""Splat files beyond the standard 3DGS `.ply`: the compressed `.spz`
(Niantic's format, read by SuperSplat, Spark, Polycam and others) and a
lower spherical-harmonics degree for lighter files.

SPZ version 3 is written: the whole payload gzip-compressed, the colour
and shape of every Gaussian quantised to a byte, positions to 24-bit
fixed point and rotations to 32 bits ("smallest three"). About ten
times smaller than the `.ply`. Version 4 (zstd, one frame per attribute)
would need a library the program does not otherwise use; readers of
version 4 read version 3 too.

The layout follows nianticlabs/spz (load-spz.cc). The `.ply` is in the
3DGS convention (x right, y down, z forward: RDF); SPZ stores x right,
y up, z back (RUB): a half turn about x, applied to positions,
rotations and the odd spherical-harmonics coefficients.
"""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np

from hylomorph.reconstruction.splats import Splats

MAGIC = 0x5053474E  # "NGSP"
VERSION = 3
FRACTIONAL_BITS = 12
#: f_dc to a byte: f_dc * COLOUR_SCALE * 255 + 127.5 (load-spz.cc).
COLOUR_SCALE = 0.15
#: Quantisation bits of the degree-1 and higher spherical harmonics.
SH1_BITS, SH_REST_BITS = 5, 4
#: Sign of each SH coefficient (in order) under the RDF <-> RUB half turn
#: about x: y and z change sign (load-spz.cc's flipSh with x=1, y=z=-1).
_SH_FLIP = np.array(
    [-1, -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1, -1, 1, -1, 1, 1, -1, 1, -1, -1],
    np.float32,
)
_ROOT_HALF = 0.7071067811865476


def _sh_count(degree: int) -> int:
    return (degree + 1) ** 2 - 1


def with_degree(splats: Splats, degree: int) -> Splats:
    """The splats with spherical harmonics up to `degree` (0: one colour
    from every side; 3: the full view-dependent colour)."""
    degree = max(0, min(int(degree), splats.sh_degree))
    return Splats(
        splats.means,
        splats.scales,
        splats.quats,
        splats.opacities,
        splats.sh0,
        splats.shN[:, : _sh_count(degree), :],
    )


def _u8(values: np.ndarray) -> np.ndarray:
    return np.clip(np.round(values), 0, 255).astype(np.uint8)


def _quantise_sh(values: np.ndarray, bits: int) -> np.ndarray:
    bucket = 1 << (8 - bits)
    q = np.round(values * 128.0).astype(np.int32) + 128
    q = (q + bucket // 2) // bucket * bucket
    return np.clip(q, 0, 255).astype(np.uint8)


def _pack_rotations(quats: np.ndarray) -> np.ndarray:
    """(N, 4) wxyz quaternions as SPZ's 32-bit "smallest three"."""
    xyzw = quats[:, [1, 2, 3, 0]].astype(np.float64)
    xyzw /= np.linalg.norm(xyzw, axis=1, keepdims=True)
    largest = np.argmax(np.abs(xyzw), axis=1)
    negate = xyzw[np.arange(len(xyzw)), largest] < 0
    comp = largest.astype(np.uint32)
    for i in range(4):
        # the three others, in increasing index
        others = largest != i
        neg = (xyzw[:, i] < 0) ^ negate
        mag = (511.0 * np.abs(xyzw[:, i]) / _ROOT_HALF + 0.5).astype(np.uint32)
        mag = np.minimum(mag, 511)
        packed = (neg.astype(np.uint32) << 9) | mag
        comp = np.where(others, (comp << 10) | packed, comp)
    return comp.astype("<u4").view(np.uint8).reshape(-1, 4)


def _unpack_rotations(raw: np.ndarray) -> np.ndarray:
    comp = raw.reshape(-1, 4).copy().view("<u4")[:, 0].astype(np.uint64)
    largest = (comp >> 30).astype(np.int64)
    xyzw = np.zeros((len(comp), 4), np.float64)
    shift = 20
    for slot in range(3):
        bits = (comp >> shift) & 0x3FF
        value = _ROOT_HALF * (bits & 0x1FF).astype(np.float64) / 511.0
        value = np.where(bits & 0x200, -value, value)
        # slot-th index that is not the largest
        index = np.where(largest <= slot, slot + 1, slot)
        xyzw[np.arange(len(comp)), index] = value
        shift -= 10
    rest = np.clip(1.0 - (xyzw**2).sum(axis=1), 0.0, None)
    xyzw[np.arange(len(comp)), largest] = np.sqrt(rest)
    return xyzw[:, [3, 0, 1, 2]].astype(np.float32)


def write_spz(splats: Splats, path: Path, antialiased: bool = False) -> Path:
    """Write `splats` (3DGS .ply convention) as SPZ version 3."""
    n = len(splats)
    if n == 0:
        raise ValueError("No splats to write")
    degree = splats.sh_degree
    flip = np.array([1.0, -1.0, -1.0], np.float32)
    fixed = np.round(splats.means * flip * (1 << FRACTIONAL_BITS)).astype(np.int64)
    if np.abs(fixed).max() >= 1 << 23:
        raise ValueError(
            "The splats reach more than 2048 units from the origin: SPZ cannot hold them"
        )
    positions = (
        np.ascontiguousarray((fixed & 0xFFFFFF).astype("<u4"))
        .view(np.uint8)
        .reshape(n, 3, 4)[:, :, :3]
    )
    alphas = _u8(255.0 / (1.0 + np.exp(-splats.opacities.astype(np.float64))))
    colours = _u8(splats.sh0[:, 0, :] * (COLOUR_SCALE * 255.0) + 127.5)
    scales = _u8((splats.scales + 10.0) * 16.0)
    quats = splats.quats * np.array([1.0, 1.0, -1.0, -1.0], np.float32)  # wxyz: y, z flip
    rotations = _pack_rotations(quats)
    parts = [positions.tobytes(), alphas.tobytes(), colours.tobytes(), scales.tobytes()]
    parts.append(rotations.tobytes())
    if degree > 0:
        k = _sh_count(degree)
        sh = splats.shN[:, :k, :] * _SH_FLIP[:k, None]
        out = np.empty((n, k, 3), np.uint8)
        out[:, :3] = _quantise_sh(sh[:, :3], SH1_BITS)
        if k > 3:
            out[:, 3:] = _quantise_sh(sh[:, 3:], SH_REST_BITS)
        parts.append(out.tobytes())
    header = struct.pack(
        "<IIIBBBB", MAGIC, VERSION, n, degree, FRACTIONAL_BITS, 1 if antialiased else 0, 0
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(header + b"".join(parts), compresslevel=9))
    return path


def read_spz(path: Path) -> Splats:
    """Read an SPZ file of version 2 or 3 into the .ply convention."""
    data = gzip.decompress(Path(path).read_bytes())
    magic, version, n, degree, bits, _flags, _reserved = struct.unpack_from("<IIIBBBB", data)
    if magic != MAGIC or version not in (2, 3):
        raise ValueError(f"Not an SPZ file of version 2 or 3: {path}")
    at = 16

    def take(size: int) -> np.ndarray:
        nonlocal at
        chunk = np.frombuffer(data, np.uint8, size, at)
        at += size
        return chunk

    raw = take(9 * n).reshape(n, 3, 3).astype(np.int32)
    fixed = raw[..., 0] | (raw[..., 1] << 8) | (raw[..., 2] << 16)
    fixed = np.where(fixed & 0x800000, fixed - (1 << 24), fixed)
    flip = np.array([1.0, -1.0, -1.0], np.float32)
    means = (fixed / float(1 << bits)).astype(np.float32) * flip
    alpha = take(n).astype(np.float64) / 255.0
    alpha = np.clip(alpha, 1e-6, 1 - 1e-6)
    opacities = np.log(alpha / (1 - alpha)).astype(np.float32)
    sh0 = ((take(3 * n).reshape(n, 1, 3) / 255.0 - 0.5) / COLOUR_SCALE).astype(np.float32)
    scales = (take(3 * n).reshape(n, 3) / 16.0 - 10.0).astype(np.float32)
    if version >= 3:
        quats = _unpack_rotations(take(4 * n))
    else:
        xyz = take(3 * n).reshape(n, 3) / 127.5 - 1.0
        w = np.sqrt(np.clip(1.0 - (xyz**2).sum(axis=1), 0.0, None))
        quats = np.c_[w, xyz].astype(np.float32)
    quats = quats * np.array([1.0, 1.0, -1.0, -1.0], np.float32)
    k = _sh_count(degree)
    shN = np.zeros((n, k, 3), np.float32)
    if k:
        shN = ((take(3 * k * n).reshape(n, k, 3).astype(np.float32) - 128.0) / 128.0) * _SH_FLIP[
            :k, None
        ]
    return Splats(means, scales, quats, opacities, sh0, shN.astype(np.float32))
