"""The ground as its own render layer, so objects the splat model doesn't
contain (an overlay: robots, spawned objects) stand on the floor instead of
sinking into it.

A reconstructed floor isn't a plane: it's a few centimetres of fuzz around
the world's z = 0 (and, under a glossy floor, reflections trained as
geometry below it). Merged by depth, that fuzz hides the bottom of anything
standing on z = 0. Rendered separately, it becomes a background the overlay
always covers, while every other splat still occludes the overlay by depth:

    image = rest (with alpha)  over  overlay  over  ground

Which splats are ground comes from a mesh split made from the same trained
model, Spirula Studio's `spirula mesh --ground-prompt` (`<base>_ground.ply`
and `<base>_noground.ply`, in the model's training frame, the input gs2sdf
builds the world from): a splat is ground if the nearest vertex of the two
meshes, within `max_distance`, is a ground vertex, or if it lies below the
floor (world z < 0), which can only be seen through the floor.

The split reorders the loaded model in place (ground first) so both
layers are views of it: no extra GPU memory. Cameras without an overlay
render the whole model as before. With one, a camera pays a second
rasterization; with no overlay object in view this changes nothing
visible: rest over ground matches the single render to ~45 dB or better on
the 5 M Crosslab model (worst of 18 views), because the only splats whose
order changes are those the floor/rest boundary splits.
"""
from __future__ import annotations

import hashlib
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from gsplat2d_rendering.culling.octree import Octree
from gsplat2d_rendering.model import GaussianModel
from plyfile import PlyData

from gs_sensor_core.frames import GSFrameTransform

_FIELDS = ("xyz", "raw_opacity", "raw_scaling", "raw_rotation", "features_dc", "features_rest")


def _mesh_vertices(path: str) -> np.ndarray:
    v = PlyData.read(path)["vertex"]
    return np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)


def label_ground(xyz_gs: np.ndarray, gs_transform: GSFrameTransform, ground_mesh: str,
                 noground_mesh: str, max_distance: float) -> np.ndarray:
    """Per splat (`xyz_gs`, training frame): True = ground. `max_distance`
    in metres (world); meshes in the training frame, like the model."""
    from scipy.spatial import cKDTree

    ground = _mesh_vertices(ground_mesh)
    noground = _mesh_vertices(noground_mesh)
    tree = cKDTree(np.concatenate([ground, noground]))
    # Training-frame distance = metres * scale (Sim(3), uniform scale).
    _, nearest = tree.query(xyz_gs, k=1, distance_upper_bound=max_distance * gs_transform.scale,
                            workers=-1)
    near_ground = nearest < len(ground)  # a miss returns len(vertices): not ground
    inv = gs_transform.inverse()
    z_world = inv.scale * (xyz_gs @ inv.rotation[2] + inv.translation[2])
    return near_ground | (z_world < 0.0)


def split_in_place(model: GaussianModel, octree: Octree | None, mask: torch.Tensor
                   ) -> tuple[Octree | None, slice, Octree | None, Octree | None]:
    """Reorder `model` (in `octree`'s leaf-contiguous order, as loaded) to
    [ground | rest], each still leaf-ordered, so both are plain slices of
    it: no copy, no extra GPU memory. Returns (octree for the whole model,
    the ground's slice, the ground's octree, the rest's octree). The whole
    model's octree lists each leaf twice, its ground part and its rest part
    (same box, which still bounds both), so it renders exactly the same
    splats as before. No octree (culling off): all three are None."""
    idx_ground = torch.nonzero(mask).squeeze(1)  # sorted: leaf order kept
    idx_rest = torch.nonzero(~mask).squeeze(1)
    model.reorder_(torch.cat([idx_ground, idx_rest]))
    n_ground = len(idx_ground)
    if octree is None:
        return None, slice(0, n_ground), None, None
    sizes = torch.as_tensor(np.diff(octree.node_offsets), device=mask.device)
    leaf = torch.repeat_interleave(torch.arange(len(sizes), device=mask.device), sizes)

    def part(sel: torch.Tensor) -> Octree:
        counts = torch.zeros(len(sizes), dtype=torch.int64, device=mask.device)
        counts = counts.scatter_add_(0, leaf, sel.long()).cpu().numpy()
        keep = counts > 0
        offsets = np.concatenate([[0], np.cumsum(counts[keep])]).astype(np.int64)
        return Octree(node_aabbs=octree.node_aabbs[keep], node_offsets=offsets,
                      flat_indices=np.arange(offsets[-1], dtype=np.int64))

    ground, rest = part(mask), part(~mask)
    whole = Octree(node_aabbs=np.concatenate([ground.node_aabbs, rest.node_aabbs]),
                   node_offsets=np.concatenate([ground.node_offsets, n_ground + rest.node_offsets[1:]]),
                   flat_indices=np.arange(model.num_points, dtype=np.int64))
    return whole, slice(0, n_ground), ground, rest


def model_slice(model: GaussianModel, sl: slice) -> GaussianModel:
    """A view of `model`'s splats `sl` (shares its memory)."""
    return replace(model, **{f: getattr(model, f)[sl] for f in _FIELDS})


def _file_id(path: str) -> str:
    st = os.stat(path)
    return f"{os.path.realpath(path)}:{st.st_size}:{st.st_mtime_ns}"


def label_cache_path(ply_path: str, ground_mesh: str, noground_mesh: str, max_distance: float,
                     gs_transform: GSFrameTransform, load_key: tuple) -> Path:
    """Where the labels of this model + split + transform are cached:
    `<model dir>/.gs_sensors/ground_<hash>.npy`. `load_key`: whatever else
    changes which splats are loaded and in what order (opacity threshold,
    culling index...). Any file change (size or mtime) gives a new name."""
    key = repr((_file_id(ply_path), _file_id(ground_mesh), _file_id(noground_mesh), max_distance,
                gs_transform.rotation.round(12).tolist(), gs_transform.translation.round(12).tolist(),
                round(gs_transform.scale, 12), load_key))
    digest = hashlib.sha1(key.encode()).hexdigest()[:16]
    return Path(ply_path).resolve().parent / ".gs_sensors" / f"ground_{digest}.npy"


class GroundSplit:
    """Splits a loaded model into ground and rest, in place (see
    split_in_place): afterwards `octree` is the whole model's, and
    `ground` / `rest` are views of the model with their own octrees."""

    def __init__(self, model: GaussianModel, octree: Octree | None, gs_transform: GSFrameTransform,
                 ground_mesh: str, noground_mesh: str, max_distance: float,
                 log: Callable[[str], None] = print, cache_path: Path | None = None):
        """`cache_path`: labels are read from / written to it (see
        label_cache_path); a cache that can't be written is only logged."""
        t0 = time.perf_counter()
        mask = None
        if cache_path is not None and cache_path.is_file():
            cached = np.load(cache_path)
            if cached.shape == (model.num_points,) and cached.dtype == np.bool_:
                mask, source = cached, f"cached {cache_path}"
        if mask is None:
            mask = label_ground(model.xyz.detach().cpu().numpy(), gs_transform, ground_mesh,
                                noground_mesh, max_distance)
            source = ground_mesh
            if cache_path is not None:
                try:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(cache_path, mask)
                except OSError as e:
                    log(f"Ground layer: can't cache the labels at {cache_path} ({e}); "
                        "they'll be recomputed next time")
        mask_t = torch.as_tensor(mask, device=model.xyz.device)
        self.octree, sl, self.ground_octree, self.rest_octree = split_in_place(model, octree, mask_t)
        self.ground = model_slice(model, sl)
        self.rest = model_slice(model, slice(sl.stop, None))
        log(f"Ground layer: {int(mask.sum()):,} of {len(mask):,} splats are ground "
            f"({source}), split in {time.perf_counter() - t0:.1f} s")
