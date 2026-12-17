"""Spatial partition of a COLMAP scene, for training it as independent parts.

A scene too large for one GPU is trained as N smaller COLMAP datasets whose
Gaussian models are merged afterwards (utils/partition_merge.py):

1. Cells. Space is cut into N axis-aligned cells, in a frame aligned with the
   scene (principal axes of the SfM points), by recursive median bisection of
   the SfM points: the cell holding most points is halved at the median point
   along its widest axis. The cells tile all of R^3 (outer cells are
   unbounded) and hold about the same number of SfM points, i.e. about the
   same share of the scene content, which is what drives the number of
   Gaussians and so the GPU memory of each part. (Splitting the camera
   centres instead can leave a cell with cameras but no content in object-
   centric captures, where the cameras surround the scene.)
2. Images. An image joins a cell when at least `min_view_fraction` of its SfM
   observations (the points it actually sees) fall inside the cell enlarged
   by `overlap`. Every image also joins the cell holding most of its
   observations, so no image is dropped.
3. Parts. Each cell becomes a standard COLMAP dataset (sparse/0 plus a link
   to the image folder) holding its images, their cameras and every SfM point
   those images observe, so train_sem.py trains it unchanged.
4. Merge. From each trained part only the Gaussians whose centre lies in that
   part's own (not enlarged) cell are kept. Cells are half-open boxes
   [lo, hi) that tile space, so every location is owned by exactly one part.

This follows the visibility-based camera selection and crop-to-cell merging
of VastGaussian (Lin et al., CVPR 2024), with two changes: cells balance SfM
points rather than camera positions, and visibility is measured by SfM
observations instead of projected area.

Coordinates: "world" is the COLMAP frame; "local" is world expressed in the
partition frame, local = (world - origin) @ axes.T.
"""

import json
import os

import numpy as np

from utils.read_write_model import qvec2rotmat, read_model, write_model

PARTITION_FILENAME = "partition.json"
PARTS_DIRNAME = "parts"


def part_name(index):
    """Folder name of part `index` (0-based), e.g. part_00."""
    return "part_{:02d}".format(index)


def camera_centers(images):
    """World positions of the cameras of a COLMAP model.

    Args:
        images: dict image_id -> read_write_model.Image.

    Returns:
        (image_ids [N] int64, centers [N, 3] float64). COLMAP stores
        world-to-camera (R, t), so the centre is C = -R^T t.
    """
    ids = np.array(sorted(images), dtype=np.int64)
    centers = np.stack([-qvec2rotmat(images[i].qvec).T @ np.asarray(images[i].tvec) for i in ids])
    return ids, centers


def layout_frame(xyz, robust_percentile=2.0):
    """Partition frame aligned with a set of points.

    Args:
        xyz: [N, 3] world points (the SfM points).
        robust_percentile: points outside the [p, 100-p] percentile range on
            any world axis are ignored, so far stray points do not tilt it.

    Returns:
        (origin [3], axes [3, 3]): origin is the mean of the kept points; the
        rows of axes are their principal directions, widest spread first,
        forming a right-handed orthonormal basis.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    lo = np.percentile(xyz, robust_percentile, axis=0)
    hi = np.percentile(xyz, 100.0 - robust_percentile, axis=0)
    core = xyz[np.all((xyz >= lo) & (xyz <= hi), axis=1)]
    if len(core) < 3:
        core = xyz
    origin = core.mean(axis=0)
    # rows of vt are the principal directions, sorted by decreasing variance
    _, _, vt = np.linalg.svd(core - origin, full_matrices=False)
    axes = vt.copy()
    if np.linalg.det(axes) < 0:
        axes[2] = -axes[2]
    return origin, axes


def to_local(xyz, origin, axes):
    """World points [N, 3] -> partition-frame points [N, 3]."""
    return (np.asarray(xyz, dtype=np.float64) - origin) @ axes.T


def in_cell(local_xyz, lo, hi):
    """Half-open box membership: lo <= x < hi on every axis.

    Args:
        local_xyz: [N, 3] points in the partition frame.
        lo, hi: [3] bounds (may be -inf / +inf).

    Returns:
        [N] bool. Half-open bounds make cells that share a face disjoint.
    """
    return np.all((local_xyz >= lo) & (local_xyz < hi), axis=1)


def split_cells(samples_local, n_parts):
    """Recursive median bisection of a point set into n_parts cells.

    Args:
        samples_local: [N, 3] points to balance (the SfM points) in the
            partition frame.
        n_parts: number of cells wanted (>= 1).

    Returns:
        list of (lo [3], hi [3]) float arrays; together the cells tile R^3.

    Raises:
        ValueError if a cell would have to be split with fewer than 2 points
        or its points cannot be separated (identical positions).
    """
    if n_parts < 1:
        raise ValueError("n_parts must be >= 1, got {}".format(n_parts))
    cells = [(np.full(3, -np.inf), np.full(3, np.inf))]
    while len(cells) < n_parts:
        counts = [int(in_cell(samples_local, lo, hi).sum()) for lo, hi in cells]
        k = int(np.argmax(counts))
        lo, hi = cells[k]
        inside = samples_local[in_cell(samples_local, lo, hi)]
        if len(inside) < 2:
            raise ValueError("cannot split into {} parts: a cell has {} point(s)".format(
                n_parts, len(inside)))
        # widest axis of this cell's points; robust spread ignores stray points
        spread = np.percentile(inside, 90, axis=0) - np.percentile(inside, 10, axis=0)
        axis = int(np.argmax(spread))
        values = np.sort(inside[:, axis])
        # median, moved up to the next distinct value so both halves are non-empty
        cut = values[len(values) // 2]
        if cut <= values[0]:
            larger = values[values > values[0]]
            if len(larger) == 0:
                raise ValueError("cannot split a cell whose {} points share one position".format(len(values)))
            cut = larger[0]
        left_hi, right_lo = hi.copy(), lo.copy()
        left_hi[axis] = cut
        right_lo[axis] = cut
        cells[k:k + 1] = [(lo, left_hi), (right_lo, hi)]
    return cells


def enlarged_box(cell, points_local, overlap, robust_percentile=1.0):
    """Finite box around a cell's SfM points, enlarged for image selection.

    Args:
        cell: (lo, hi) bounds of the cell (may be infinite).
        points_local: [M, 3] all SfM points in the partition frame.
        overlap: enlargement, as a fraction of the box size on each side.
        robust_percentile: the box spans the [p, 100-p] percentiles of the
            cell's points, so stray points do not inflate it.

    Returns:
        (lo [3], hi [3]) finite bounds; the cell bounds themselves when the
        cell holds fewer than 2 points.
    """
    lo, hi = cell
    pts = points_local[in_cell(points_local, lo, hi)]
    if len(pts) < 2:
        return lo.copy(), hi.copy()
    box_lo = np.maximum(np.percentile(pts, robust_percentile, axis=0), lo)
    box_hi = np.minimum(np.percentile(pts, 100.0 - robust_percentile, axis=0), hi)
    size = np.maximum(box_hi - box_lo, 0.0)
    return box_lo - overlap * size, box_hi + overlap * size


def assign_images(images, center_local, point_row, points_local, cells, boxes, min_view_fraction):
    """Images of every cell, chosen by what each image observes.

    Args:
        images: dict image_id -> Image.
        center_local: dict image_id -> [3] camera centre in the partition frame.
        point_row: dict point3D_id -> row in points_local.
        points_local: [M, 3] SfM points in the partition frame.
        cells: list of (lo, hi) cell bounds.
        boxes: list of (lo, hi) enlarged boxes, one per cell.
        min_view_fraction: an image joins a cell when at least this fraction
            of its observations fall in the cell's enlarged box.

    Returns:
        list (one per cell) of sorted image-id lists. Every image is in at
        least one list: its primary cell (most observations inside the cell
        itself; the cell of its camera centre when it observes no point).
    """
    members = [set() for _ in cells]
    for image_id in sorted(images):
        image = images[image_id]
        rows = [point_row[int(p)] for p in image.point3D_ids if int(p) != -1 and int(p) in point_row]
        if rows:
            obs = points_local[np.asarray(rows)]
            for k, (lo, hi) in enumerate(boxes):
                if in_cell(obs, lo, hi).mean() >= min_view_fraction:
                    members[k].add(image_id)
            primary = int(np.argmax([in_cell(obs, lo, hi).sum() for lo, hi in cells]))
        else:
            centre = np.asarray(center_local[image_id])[None]
            primary = int(np.argmax([in_cell(centre, lo, hi)[0] for lo, hi in cells]))
        members[primary].add(image_id)
    return [sorted(m) for m in members]


def subset_model(cameras, images, points3D, image_ids):
    """COLMAP model restricted to a set of images.

    Args:
        cameras, images, points3D: a read_write_model model.
        image_ids: images to keep.

    Returns:
        (cameras, images, points3D) holding the kept images, the cameras they
        use, and every point observed by at least one kept image, with its
        track cut to the kept images. Image ids, point ids and the images'
        2D-3D links are unchanged (every point a kept image observes is kept).
    """
    keep = set(int(i) for i in image_ids)
    sub_images = {i: images[i] for i in keep}
    sub_cameras = {c: cameras[c] for c in set(img.camera_id for img in sub_images.values())}
    sub_points = {}
    for pid, pt in points3D.items():
        sel = np.array([int(i) in keep for i in pt.image_ids], dtype=bool)
        if sel.any():
            sub_points[pid] = pt._replace(image_ids=pt.image_ids[sel], point2D_idxs=pt.point2D_idxs[sel])
    return sub_cameras, sub_images, sub_points


def scene_extent(images):
    """Camera extent used by training (Scene.cameras_extent) for these images.

    Same computation as scene.dataset_readers.getNerfppNorm on the training
    cameras: 1.1 x the largest distance of a camera centre from their mean.
    """
    from types import SimpleNamespace
    from scene.dataset_readers import getNerfppNorm
    cams = [SimpleNamespace(R=np.transpose(qvec2rotmat(img.qvec)), T=np.asarray(img.tvec))
            for img in images.values()]
    return float(getNerfppNorm(cams)["radius"])


def write_part_dataset(part_dir, source_path, images_subdir, cameras, images, points3D):
    """Write one part as a COLMAP dataset that train_sem.py reads unchanged.

    Writes part_dir/sparse/0/{cameras,images,points3D}.bin and points3D.ply,
    and links part_dir/<images_subdir> to the source image folder (only the
    images listed in images.bin are loaded).
    """
    from scene.dataset_readers import storePly
    sparse = os.path.join(part_dir, "sparse", "0")
    os.makedirs(sparse, exist_ok=True)
    write_model(cameras, images, points3D, sparse, ext=".bin")
    pids = sorted(points3D)
    xyz = np.array([points3D[p].xyz for p in pids], dtype=np.float64).reshape(-1, 3)
    rgb = np.array([points3D[p].rgb for p in pids], dtype=np.uint8).reshape(-1, 3)
    storePly(os.path.join(sparse, "points3D.ply"), xyz, rgb)
    link = os.path.join(part_dir, images_subdir)
    target = os.path.abspath(os.path.join(source_path, images_subdir))
    if os.path.islink(link):
        os.remove(link)
    elif os.path.exists(link):
        raise FileExistsError("{} exists and is not a link; refusing to replace it".format(link))
    os.symlink(target, link)


def _json_bounds(values):
    """[3] float array -> JSON list with None for infinite bounds."""
    return [None if not np.isfinite(v) else float(v) for v in values]


def bounds_from_json(values, infinite):
    """Inverse of _json_bounds: None -> `infinite` (-inf for lo, +inf for hi)."""
    return np.array([infinite if v is None else float(v) for v in values], dtype=np.float64)


def partition_scene(source_path, out_dir, n_parts, overlap=0.2, min_view_fraction=0.25,
                    images_subdir="images"):
    """Split a COLMAP scene into n_parts datasets and write the partition manifest.

    Args:
        source_path: dataset root with sparse/0 and the image folder.
        out_dir: output folder; parts go to out_dir/parts/part_XX and the
            manifest to out_dir/partition.json.
        n_parts: number of parts.
        overlap: enlargement of each cell's box for image selection (fraction
            of the box size per side).
        min_view_fraction: fraction of an image's observations that must fall
            in a cell's enlarged box for the image to join that cell.
        images_subdir: image folder name inside source_path.

    Returns:
        The manifest dict (also written to partition.json).
    """
    sparse = os.path.join(source_path, "sparse", "0")
    model = read_model(sparse)
    if not model:
        raise FileNotFoundError("no COLMAP model (cameras/images/points3D) in {}".format(sparse))
    cameras, images, points3D = model

    point_ids = np.array(sorted(points3D), dtype=np.int64)
    point_row = {int(p): r for r, p in enumerate(point_ids)}
    points_world = np.stack([points3D[int(p)].xyz for p in point_ids])
    origin, axes = layout_frame(points_world)
    points_local = to_local(points_world, origin, axes)
    cells = split_cells(points_local, n_parts)

    image_ids, centers = camera_centers(images)
    cam_local = to_local(centers, origin, axes)
    boxes = [enlarged_box(c, points_local, overlap) for c in cells]
    center_local = {int(i): c for i, c in zip(image_ids, cam_local)}
    members = assign_images(images, center_local, point_row, points_local, cells, boxes, min_view_fraction)
    empty = [part_name(k) for k, m in enumerate(members) if not m]
    if empty:
        raise ValueError("{} get no image; use fewer parts or a lower min_view_fraction".format(empty))

    full_extent = scene_extent(images)
    parts = []
    for k, (cell, box, ids) in enumerate(zip(cells, boxes, members)):
        sub_cameras, sub_images, sub_points = subset_model(cameras, images, points3D, ids)
        part_dir = os.path.join(out_dir, PARTS_DIRNAME, part_name(k))
        write_part_dataset(part_dir, source_path, images_subdir, sub_cameras, sub_images, sub_points)
        parts.append({
            "name": part_name(k),
            "dataset": os.path.abspath(part_dir),
            "cell_lo": _json_bounds(cell[0]),
            "cell_hi": _json_bounds(cell[1]),
            "box_lo": _json_bounds(box[0]),
            "box_hi": _json_bounds(box[1]),
            "num_images": len(sub_images),
            "num_points": len(sub_points),
            "points_in_cell": int(in_cell(points_local, *cell).sum()),
            "cameras_in_cell": int(in_cell(cam_local, *cell).sum()),
            "own_extent": scene_extent(sub_images),
            "images": sorted(img.name for img in sub_images.values()),
        })

    manifest = {
        "source_path": os.path.abspath(source_path),
        "images_subdir": images_subdir,
        "n_parts": n_parts,
        "overlap": overlap,
        "min_view_fraction": min_view_fraction,
        "frame_origin": origin.tolist(),
        "frame_axes": axes.tolist(),
        "num_images": len(images),
        "num_points": len(points3D),
        # extent of the full scene, passed to every part (--scene_extent) so
        # learning rates and densification thresholds match a full-scene run
        "scene_extent": full_extent,
        "parts": parts,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, PARTITION_FILENAME), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def load_partition(out_dir):
    """Read out_dir/partition.json; return (manifest, origin, axes, cells).

    cells is a list of (lo, hi) float arrays with infinite outer bounds.
    """
    with open(os.path.join(out_dir, PARTITION_FILENAME)) as f:
        manifest = json.load(f)
    origin = np.asarray(manifest["frame_origin"], dtype=np.float64)
    axes = np.asarray(manifest["frame_axes"], dtype=np.float64)
    cells = [(bounds_from_json(p["cell_lo"], -np.inf), bounds_from_json(p["cell_hi"], np.inf))
             for p in manifest["parts"]]
    return manifest, origin, axes, cells
