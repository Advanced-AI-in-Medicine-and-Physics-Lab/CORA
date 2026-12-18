"""
Plaque synthesis engine.

Synthetic calcified, non-calcified and mixed plaques are inserted into a CCTA
patch (HU) along the coronary artery mask. Each lesion is described in vessel
coordinates (position along a centerline segment, angle around it, radial
distance from it):

    location     wall-adherent; larger vessels and bifurcations are sampled
                 more often
    morphology   non-calcified: eccentric or concentric, with positive,
                 intermediate or stenotic remodeling; calcified: spot, nodule,
                 wall band, ring, or a cluster of spots
    attenuation  drawn per lesion from CCTA attenuation classes
                 (low-attenuation, fibrofatty, fibrous, napkin-ring; calcium
                 with a log-normal peak)
    imaging      sub-voxel partial volume, anisotropic scanner PSF with
                 blooming for calcium, additive insertion that keeps the native
                 noise texture, beam hardening next to dense calcium, motion
                 (stair-step or blur), reduced lumen contrast distal to a
                 stenosis

The label is the true lesion geometry (occupancy >= 0.5), in two channels:
0 = calcified, 1 = non-calcified. Voxel size is 0.5 mm.
"""

import random

import numpy as np
from scipy.ndimage import (
    binary_dilation,
    convolve,
    distance_transform_edt,
    gaussian_filter,
    label as cc_label,
    shift as nd_shift,
)
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

VOXEL_MM = 0.5

# Lesion type and number of lesions per patch
TYPE_PROBS = {"calcified": 0.45, "noncalcified": 0.35, "mixed": 0.20}
N_LESION_PROBS = {1: 0.70, 2: 0.20, 3: 0.10}
MAX_ATTEMPTS = 5
MIN_VOXELS = {"calcified": 8, "noncalcified": 30}

# Location
UNIFORM_LOCATION_PROB = 0.2
BIFURCATION_RADIUS_MM = 3.0
BIFURCATION_WEIGHT = 2.0
MIN_RADIUS_MM = 0.5

# Calcified morphology: length (mm), half arc (deg), thickness (mm)
CALC_STYLE_PROBS = {"wall": 0.70, "ring": 0.15, "cluster": 0.15}
CALC_SHAPES = {
    "spot": {"prob": 0.4, "length": (1.5, 3.0), "half_arc": (30, 60), "thickness": (1.0, 1.8)},
    "nodule": {"prob": 0.3, "length": (2.5, 5.0), "half_arc": (40, 90), "thickness": (1.5, 3.0)},
    "band": {"prob": 0.3, "length": (3.0, 8.0), "half_arc": (45, 135), "thickness": (0.8, 1.6)},
}
RING_SHAPE = {"length": (2.0, 5.0), "half_arc": (135, 180), "thickness": (0.6, 1.2)}
CLUSTER_SPOTS = (2, 4)
CLUSTER_SPAN_MM = 5.0
CALC_INWARD_FRACTION = (0.3, 0.7)

# Non-calcified morphology and remodeling (inward fraction, max lumen encroachment)
NONCALC_SHAPE = {"length": (3.0, 15.0), "half_arc": (30, 120), "thickness_ratio": (0.4, 1.2), "thickness": (0.5, 2.5)}
CONCENTRIC_PROB = 0.25
REMODELING = {
    "positive": {"prob": 0.4, "inward": (0.0, 0.3), "max_encroach": 0.5},
    "stenotic": {"prob": 0.4, "inward": (0.5, 0.9), "max_encroach": 0.85},
    "intermediate": {"prob": 0.2, "inward": (0.3, 0.5), "max_encroach": 0.7},
}

# Attenuation (HU)
CALC_HU_LOG_MEDIAN = 1000.0
CALC_HU_LOG_SIGMA = 0.4
CALC_HU_RANGE = (350.0, 1900.0)
NONCALC_CLASSES = {
    "low_attenuation": {"prob": 0.25, "mean": (-30.0, 30.0), "sd": (8.0, 20.0)},
    "fibrofatty": {"prob": 0.45, "mean": (31.0, 130.0), "sd": (10.0, 30.0)},
    "fibrous": {"prob": 0.30, "mean": (131.0, 200.0), "sd": (10.0, 35.0)},
}
NAPKIN_RING_PROB = 0.15
NAPKIN_CORE_HU = (-30.0, 30.0)
NAPKIN_RIM_HU = (60.0, 130.0)

# Scanner PSF (FWHM, mm) and blooming
SUPERSAMPLE = 3
PSF_FWHM_XY = (0.5, 0.7)
PSF_FWHM_Z = (0.6, 1.0)
BLOOM_TAIL_WEIGHT = (0.05, 0.15)
BLOOM_TAIL_SCALE = 3.0
BACKGROUND_SIGMA = 1.5

# Artifacts
BEAM_HARDENING_PROB = 0.3
BEAM_HARDENING_MIN_PEAK = 700.0
BEAM_HARDENING_HU = (30.0, 100.0)
BEAM_HARDENING_REACH = (2, 4)
MOTION_PROB = 0.2
STAIR_SHIFT_VOX = (1, 4)
MOTION_BLUR_VOX = (2, 4)

# Lumen contrast distal to a stenosis
DISTAL_STENOSIS_MIN = 0.5
DISTAL_DROP = (0.05, 0.15)
DISTAL_LENGTH_MM = 10.0


def _choice(prob_table):
    keys = list(prob_table)
    weights = [prob_table[k]["prob"] if isinstance(prob_table[k], dict) else prob_table[k] for k in keys]
    return random.choices(keys, weights=weights)[0]


def sample_calc_peak_hu():
    value = np.exp(np.log(CALC_HU_LOG_MEDIAN) + random.gauss(0, CALC_HU_LOG_SIGMA))
    return float(np.clip(value, *CALC_HU_RANGE))


def sample_scanner():
    """Per-patch scanner PSF: sigma in voxels for (z, y, x)."""
    to_sigma = lambda fwhm: fwhm / 2.355 / VOXEL_MM
    xy = to_sigma(random.uniform(*PSF_FWHM_XY))
    return {"psf_sigma": (to_sigma(random.uniform(*PSF_FWHM_Z)), xy, xy)}


def sample_noise_params():
    """Per-patch acquisition noise for add_poisson_noise."""
    return {"I0": float(np.exp(random.uniform(np.log(2e4), np.log(1e5)))), "L": 200.0, "sigma_e": random.uniform(2.0, 8.0)}


# =============================================================================
# Vessel geometry
# =============================================================================

class VesselGeometry:
    """Centerline and radius of the coronary mask inside one patch."""

    def __init__(self, vessel_mask, image):
        self.mask = vessel_mask > 0
        self.shape = np.array(self.mask.shape)
        self.dist_in = distance_transform_edt(self.mask)
        self.dist_lumen = self._lumen_distance(image)
        self.skeleton = skeletonize(self.mask) > 0
        self.points = np.argwhere(self.skeleton)
        self.valid = len(self.points) >= 3
        if not self.valid:
            return
        self.point_index = {tuple(p): i for i, p in enumerate(self.points)}
        counts = convolve(self.skeleton.astype(np.uint8), np.ones((3, 3, 3), np.uint8), mode="constant") - 1
        self.bifurcations = self.points[counts[self.skeleton] >= 3]
        self.radius_mm = self.dist_in[self.skeleton] * VOXEL_MM
        self.weights = self._location_weights()

    def _lumen_distance(self, image):
        """Distance to the edge of the contrast-filled lumen, which the lesions attach to."""
        if not self.mask.any():
            return self.dist_in
        threshold = 0.5 * np.percentile(image[self.mask], 90)
        return distance_transform_edt(self.mask & (image > threshold))

    def _location_weights(self):
        weights = np.clip(self.radius_mm, MIN_RADIUS_MM, None)
        weights = np.where(self.radius_mm < MIN_RADIUS_MM, 1e-3, weights)
        if len(self.bifurcations):
            near, _ = cKDTree(self.bifurcations).query(self.points)
            weights = weights * np.where(near * VOXEL_MM <= BIFURCATION_RADIUS_MM, BIFURCATION_WEIGHT, 1.0)
        return weights / weights.sum()

    def sample_seed(self):
        if random.random() < UNIFORM_LOCATION_PROB:
            return self.points[np.random.randint(len(self.points))]
        return self.points[np.random.choice(len(self.points), p=self.weights)]

    def _walk(self, start, direction, n_steps, visited):
        """Follow the skeleton, preferring the neighbor that continues straight."""
        path, current = [], np.array(start)
        for _ in range(n_steps):
            best, best_score = None, -np.inf
            for offset in np.ndindex(3, 3, 3):
                step = np.array(offset) - 1
                if not step.any():
                    continue
                candidate = current + step
                if np.any(candidate < 0) or np.any(candidate >= self.shape):
                    continue
                key = tuple(candidate)
                if key in visited or key not in self.point_index:
                    continue
                score = np.dot(step / np.linalg.norm(step), direction) + random.uniform(0, 0.2)
                if score > best_score:
                    best, best_score = candidate, score
            if best is None:
                break
            step = best - current
            direction = 0.7 * direction + 0.3 * step / np.linalg.norm(step)
            direction = direction / (np.linalg.norm(direction) + 1e-8)
            visited.add(tuple(best))
            path.append(best)
            current = best
        return path

    def trace_segment(self, seed, length_mm):
        """Centerline segment around the seed, ordered along the vessel."""
        half_steps = max(1, int(round(length_mm / VOXEL_MM / 2)))
        direction = np.random.normal(size=3)
        direction /= np.linalg.norm(direction) + 1e-8
        visited = {tuple(seed)}
        forward = self._walk(seed, direction, half_steps, visited)
        backward = self._walk(seed, -direction, half_steps, visited)
        path = backward[::-1] + [np.array(seed)] + forward
        return np.array(path, dtype=np.float32)


def _smooth_noise(shape, sigma):
    field = gaussian_filter(np.random.normal(size=shape).astype(np.float32), sigma=sigma)
    return field / (field.std() + 1e-6)


def _smooth_path(path, window=3):
    if len(path) < window:
        return path
    kernel = np.ones(window) / window
    pad = window // 2
    padded = np.pad(path, ((pad, pad), (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, axis], kernel, mode="valid") for axis in range(3)], axis=1)


def _vessel_frames(path):
    """Tangent plus a transported perpendicular pair, so the angle stays consistent along the segment."""
    tangents = np.gradient(path, axis=0) if len(path) > 1 else np.array([[1.0, 0.0, 0.0]])
    tangents = tangents / (np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-8)
    e1 = np.zeros_like(path)
    e2 = np.zeros_like(path)
    start = np.random.normal(size=3)
    for i, t in enumerate(tangents):
        reference = e1[i - 1] if i else start
        perpendicular = reference - np.dot(reference, t) * t
        norm = np.linalg.norm(perpendicular)
        if norm < 1e-3:
            perpendicular = np.cross(t, [1.0, 0.0, 0.0])
            norm = np.linalg.norm(perpendicular) + 1e-8
        e1[i] = perpendicular / norm
        e2[i] = np.cross(t, e1[i])
    return e1, e2


# =============================================================================
# Lesion geometry with partial volume
# =============================================================================

def _depth_at(points, ctx, bumps):
    """Signed depth (voxels, > 0 inside), normalised depth and lumen encroachment for points."""
    distance, nearest = ctx["tree"].query(points)
    offset = points - ctx["path"][nearest]
    angle = np.arctan2((offset * ctx["e2"][nearest]).sum(1), (offset * ctx["e1"][nearest]).sum(1))
    position = (nearest + 0.5) / len(ctx["path"])
    taper = np.sin(np.pi * position) ** ctx["taper_power"]
    if ctx["concentric"]:
        angular = np.ones_like(angle)
    else:
        half_arc = np.deg2rad(ctx["half_arc_deg"]) * np.sqrt(taper)
        angular = np.cos(np.pi / 2 * np.clip(np.abs(angle) / np.maximum(half_arc, 1e-3), 0, 1)) ** 0.5
    local_thickness = ctx["thickness_vox"] * taper * angular * np.maximum(1 + ctx["roughness"] * bumps, 0.2)
    local_radius = ctx["radius_vox"][nearest]
    inward = np.minimum(ctx["inward_fraction"] * local_thickness, ctx["max_encroach"] * local_radius)
    outward = (1 - ctx["inward_fraction"]) * local_thickness
    depth_signed = np.minimum(distance - (local_radius - inward), (local_radius + outward) - distance)
    depth_signed = np.where(angular > 0, depth_signed, -1.0)
    half_width = np.maximum((inward + outward) / 2, 0.5)
    return depth_signed, np.clip(depth_signed / half_width, 0.0, 1.0), inward / np.maximum(local_radius, 1e-3)


def build_lesion_geometry(geometry, path, half_arc_deg, thickness_mm, inward_fraction,
                          concentric=False, max_encroach=0.7):
    """
    Returns (occupancy, depth, slices, encroachment): fractional occupancy in
    [0, 1], normalised depth, the crop, and the largest fraction of the lumen
    radius taken by the lesion.
    """
    path = _smooth_path(path)
    radius_vox = np.maximum(geometry.dist_lumen[tuple(np.round(path).astype(int).T)], 1.0)
    radius_vox = np.convolve(np.pad(radius_vox, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    thickness_vox = thickness_mm / VOXEL_MM

    margin = int(np.ceil(radius_vox.max() + thickness_vox + 5))
    low = np.maximum(np.floor(path.min(0)).astype(int) - margin, 0)
    high = np.minimum(np.ceil(path.max(0)).astype(int) + margin + 1, geometry.shape)
    slices = tuple(slice(a, b) for a, b in zip(low, high))
    crop_shape = tuple(high - low)

    e1, e2 = _vessel_frames(path)
    ctx = dict(tree=cKDTree(path), path=path, e1=e1, e2=e2, radius_vox=radius_vox, thickness_vox=thickness_vox,
               half_arc_deg=half_arc_deg, inward_fraction=inward_fraction, max_encroach=max_encroach,
               concentric=concentric, taper_power=random.uniform(0.5, 1.2), roughness=random.uniform(0.15, 0.35))
    bumps = _smooth_noise(crop_shape, sigma=random.uniform(1.0, 2.0)).reshape(-1)

    grid = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(low, high)], indexing="ij"), axis=-1).astype(np.float32)
    centers = grid.reshape(-1, 3)
    depth_signed, depth, encroach = _depth_at(centers, ctx, bumps)
    occupancy = (depth_signed > 0).astype(np.float32)

    # Sub-voxel sampling where the lesion surface can cross the voxel
    band = np.abs(depth_signed) < 1.5
    if band.any():
        offsets = (np.arange(SUPERSAMPLE) + 0.5) / SUPERSAMPLE - 0.5
        sub = np.stack(np.meshgrid(offsets, offsets, offsets, indexing="ij"), axis=-1).reshape(-1, 3).astype(np.float32)
        idx = np.nonzero(band)[0]
        points = (centers[idx, None, :] + sub[None]).reshape(-1, 3)
        sub_depth, sub_norm, _ = _depth_at(points, ctx, np.repeat(bumps[idx], len(sub)))
        occupancy[idx] = (sub_depth > 0).reshape(len(idx), -1).mean(1)
        depth[idx] = sub_norm.reshape(len(idx), -1).mean(1)

    occupancy = occupancy.reshape(crop_shape)
    depth = depth.astype(np.float32).reshape(crop_shape)
    solid = occupancy >= 0.5
    if not solid.any():
        return None
    components, count = cc_label(solid)
    if count > 1:
        sizes = np.bincount(components.ravel())[1:]
        grown = binary_dilation(components == (np.argmax(sizes) + 1), iterations=1)
        occupancy, depth = occupancy * grown, depth * grown
    inside = depth_signed.reshape(crop_shape) > 0
    max_encroach_seen = float(encroach.reshape(crop_shape)[inside].max()) if inside.any() else 0.0
    return occupancy, depth, slices, max_encroach_seen


# =============================================================================
# Image formation
# =============================================================================

def _insert(image, target_hu, occupancy, slices, scanner, bloom=False):
    """Add the lesion to the image through the scanner PSF, keeping the native noise texture."""
    region = image[slices]
    sigma = scanner["psf_sigma"]
    background = gaussian_filter(region, sigma=BACKGROUND_SIGMA)
    contrast = occupancy * (target_hu - background)
    blurred = gaussian_filter(contrast, sigma=sigma)
    if bloom:
        w = random.uniform(*BLOOM_TAIL_WEIGHT)
        blurred = (1 - w) * blurred + w * gaussian_filter(contrast, sigma=[s * BLOOM_TAIL_SCALE for s in sigma])
    image[slices] = region + blurred


def _beam_hardening(image, solid, slices):
    """Dark band on one side of a dense calcification."""
    reach = random.randint(*BEAM_HARDENING_REACH)
    dist = distance_transform_edt(~solid)
    shell = (dist > 0) & (dist <= reach)
    if not shell.any():
        return
    coords = np.argwhere(shell)
    direction = np.random.normal(size=3)
    direction /= np.linalg.norm(direction) + 1e-8
    side = ((coords - np.argwhere(solid).mean(0)) @ direction) > 0
    weight = np.zeros(solid.shape, np.float32)
    weight[tuple(coords[side].T)] = np.exp(-(dist[tuple(coords[side].T)] - 1) / max(reach / 2, 1))
    weight = gaussian_filter(weight, 0.7)
    image[slices] -= random.uniform(*BEAM_HARDENING_HU) * weight / max(weight.max(), 1e-6)


def _distal_attenuation(image, geometry, path):
    """Lower lumen contrast past the end of the segment with the smaller vessel radius."""
    ends = [path[0], path[-1]]
    inner = [path[min(3, len(path) - 1)], path[max(len(path) - 4, 0)]]
    radius = [geometry.dist_lumen[tuple(np.round(e).astype(int))] for e in ends]
    k = int(np.argmin(radius))
    end, outward = ends[k], ends[k] - inner[k]
    outward = outward / (np.linalg.norm(outward) + 1e-8)
    lumen = geometry.dist_lumen > 0
    coords = np.argwhere(lumen)
    if not len(coords):
        return
    rel = coords - end
    along = rel @ outward
    reach = DISTAL_LENGTH_MM / VOXEL_MM
    keep = (along > 0) & (along < reach) & (np.linalg.norm(rel, axis=1) < reach * 1.2)
    if not keep.any():
        return
    pts = tuple(coords[keep].T)
    drop = random.uniform(*DISTAL_DROP) * np.clip(1.2 - along[keep] / reach, 0.2, 1.0)
    image[pts] -= drop * np.clip(image[pts], 0, None)


def _apply_motion(image, masks):
    """Stair-step slab shift (with the labels) or in-plane directional blur of the patch."""
    if random.random() < 0.5:
        boundary = random.randint(image.shape[0] // 4, 3 * image.shape[0] // 4)
        dy, dx = (random.choice([-1, 1]) * random.randint(*STAIR_SHIFT_VOX) for _ in range(2))
        image[boundary:] = nd_shift(image[boundary:], (0, dy, dx), order=1, mode="nearest")
        for m in masks:
            m[boundary:] = nd_shift(m[boundary:], (0, dy, dx), order=0, mode="constant")
    else:
        length = random.randint(*MOTION_BLUR_VOX)
        theta = random.uniform(0, np.pi)
        steps = np.linspace(-length / 2, length / 2, 2 * length + 1)
        image[:] = np.mean([nd_shift(image, (0, s * np.sin(theta), s * np.cos(theta)), order=1, mode="nearest")
                            for s in steps], axis=0)


# =============================================================================
# Lesion renderers
# =============================================================================

def _render_calc_piece(image, geometry, seed, params, scanner, concentric=False):
    path = geometry.trace_segment(seed, random.uniform(*params["length"]))
    built = build_lesion_geometry(
        geometry, path,
        half_arc_deg=random.uniform(*params["half_arc"]),
        thickness_mm=random.uniform(*params["thickness"]),
        inward_fraction=random.uniform(*CALC_INWARD_FRACTION),
        concentric=concentric,
    )
    if built is None:
        return None
    occupancy, depth, slices, _ = built
    if (occupancy >= 0.5).sum() < MIN_VOXELS["calcified"]:
        return None
    peak = sample_calc_peak_hu()
    hu = peak * (0.85 + 0.15 * depth) * (1 + 0.05 * _smooth_noise(occupancy.shape, sigma=1.0))
    _insert(image, hu, occupancy, slices, scanner, bloom=True)
    solid = occupancy >= 0.5
    if peak >= BEAM_HARDENING_MIN_PEAK and random.random() < BEAM_HARDENING_PROB:
        _beam_hardening(image, solid, slices)
    return solid, slices


def render_calcified(image, geometry, seed, scanner, shape_name=None):
    """Returns a list of (solid, slices); a cluster gives several pieces."""
    style = "wall" if shape_name else _choice(CALC_STYLE_PROBS)
    if style == "wall":
        params = CALC_SHAPES[shape_name or _choice(CALC_SHAPES)]
        piece = _render_calc_piece(image, geometry, seed, params, scanner)
        return [piece] if piece else []
    if style == "ring":
        piece = _render_calc_piece(image, geometry, seed, RING_SHAPE, scanner, concentric=random.random() < 0.5)
        return [piece] if piece else []
    stretch = geometry.trace_segment(seed, CLUSTER_SPAN_MM)
    pieces = []
    for _ in range(random.randint(*CLUSTER_SPOTS)):
        pick = stretch[random.randint(0, len(stretch) - 1)].astype(int)
        piece = _render_calc_piece(image, geometry, pick, CALC_SHAPES["spot"], scanner)
        if piece:
            pieces.append(piece)
    return pieces


def render_noncalcified(image, geometry, seed, scanner):
    params = NONCALC_SHAPE
    path = geometry.trace_segment(seed, random.uniform(*params["length"]))
    radius_mm = max(float(geometry.dist_lumen[tuple(seed)]), 1.0) * VOXEL_MM
    thickness = float(np.clip(radius_mm * random.uniform(*params["thickness_ratio"]), *params["thickness"]))
    remodel = REMODELING[_choice(REMODELING)]
    inward, max_encroach = random.uniform(*remodel["inward"]), remodel["max_encroach"]
    concentric = random.random() < CONCENTRIC_PROB
    built = build_lesion_geometry(geometry, path, half_arc_deg=random.uniform(*params["half_arc"]),
                                  thickness_mm=thickness, inward_fraction=inward, concentric=concentric,
                                  max_encroach=max_encroach)
    if built is None:
        return None
    occupancy, depth, slices, encroach = built
    if (occupancy >= 0.5).sum() < MIN_VOXELS["noncalcified"]:
        return None
    if random.random() < NAPKIN_RING_PROB:
        core_hu, rim_hu = random.uniform(*NAPKIN_CORE_HU), random.uniform(*NAPKIN_RIM_HU)
        hu = rim_hu + (core_hu - rim_hu) * np.clip(depth / 0.6, 0, 1)
        hu = hu + random.uniform(5, 15) * _smooth_noise(occupancy.shape, sigma=1.0)
    else:
        klass = NONCALC_CLASSES[_choice(NONCALC_CLASSES)]
        # The native noise is kept by the additive insertion; only the heterogeneity is added here
        sd = random.uniform(*klass["sd"]) * 0.5
        hu = random.uniform(*klass["mean"]) + sd * _smooth_noise(occupancy.shape, sigma=1.0)
    if encroach >= DISTAL_STENOSIS_MIN:
        _distal_attenuation(image, geometry, path)
    _insert(image, hu, occupancy, slices, scanner)
    return occupancy >= 0.5, slices


# =============================================================================
# Engine
# =============================================================================

class PlaqueSynthesizer:
    """
    Call with a HU patch (D, H, W) and its coronary mask. Returns
    (image_hu, label, lesion_mask): label is 0 (none), 1 (calcified),
    2 (non-calcified) or 3 (mixed) for the first lesion; lesion_mask is
    (2, D, H, W) with channel 0 = calcified and channel 1 = non-calcified.
    """

    def __call__(self, img_hu, vessel_mask):
        image = img_hu.astype(np.float32).copy()
        geometry = VesselGeometry(vessel_mask, image)
        lesion_mask = np.zeros((2,) + image.shape, dtype=np.float32)
        first_type = 0
        if geometry.valid:
            scanner = sample_scanner()
            n_lesions = random.choices(list(N_LESION_PROBS), weights=list(N_LESION_PROBS.values()))[0]
            for _ in range(n_lesions):
                kind = random.choices(list(TYPE_PROBS), weights=list(TYPE_PROBS.values()))[0]
                for _ in range(MAX_ATTEMPTS):
                    results = self._render(image, geometry, kind, scanner)
                    if results:
                        for solid, slices, channel in results:
                            region = lesion_mask[(slice(None),) + slices]
                            region[1 - channel][solid] = 0.0
                            region[channel] = np.maximum(region[channel], solid.astype(np.float32))
                        first_type = first_type or {"calcified": 1, "noncalcified": 2, "mixed": 3}[kind]
                        break
        if random.random() < MOTION_PROB:
            _apply_motion(image, list(lesion_mask))
        return image, first_type, lesion_mask

    def _render(self, image, geometry, kind, scanner):
        """One lesion; (solid, slices, channel) triples. A failed attempt leaves the image untouched."""
        work = image.copy()
        seed = geometry.sample_seed()
        results = []
        if kind in ("noncalcified", "mixed"):
            result = render_noncalcified(work, geometry, seed, scanner)
            if result is None:
                return []
            results.append((*result, 1))
        if kind == "calcified":
            pieces = render_calcified(work, geometry, seed, scanner)
            if not pieces:
                return []
            results.extend((*p, 0) for p in pieces)
        if kind == "mixed":
            for _ in range(random.randint(1, 2)):
                nearby = geometry.trace_segment(seed, 4.0)
                pick = nearby[random.randint(0, len(nearby) - 1)].astype(int)
                pieces = render_calcified(work, geometry, pick, scanner, shape_name=random.choice(["spot", "nodule"]))
                results.extend((*p, 0) for p in pieces)
        image[:] = work
        return results
