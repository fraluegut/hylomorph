"""Maps: digital elevation model (DEM) and orthomosaic, as in Metashape.

Both are rasters on a horizontal plane:

- With GPS on the photos, in **WGS 84 / UTM** (the zone of the site):
  X = easting, Y = northing, Z = ellipsoidal height, in metres. The
  reconstruction is carried there through the GPS fit (scale, rotation,
  translation into local east/north/up) and an affine fit from local
  east/north to UTM (exact to millimetres over a site; heights ignore the
  earth's curvature, under 2 cm within 500 m of the centre).
- Without GPS, in the view's own upright frame (the ground grid's), in
  metres if the scale is known, otherwise in model units, with no
  coordinate system.

**DEM** (a digital surface model: roofs and trees included): the dense
cloud binned into cells (mean height), or the model sampled by vertical
rays (the top surface). Holes are left (*Disabled*), filled when small
(*Enabled*, normalised convolution) or filled everywhere inside the
bounds (*Extrapolated*, nearest).

**Orthomosaic**: every map pixel is coloured from the photos, using the
DEM as the surface, so it is a true top-down image with no perspective.
Per area, the photo that sees it most from above, closest and nearest
its centre wins (*Mosaic*). Seams between photos are feathered, and
photos can be colour-matched to each other first. *Average* blends all
photos that see a pixel. Masked photo areas and areas hidden from a
photo by higher ground (z-buffer on the DEM) are not used.

Outputs are GeoTIFFs (tiled, deflate) with a world file and a .prj, plus
small previews for the map view.
"""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from hylomorph.engines import memory
from hylomorph.engines.cancel import CancelToken, check

NODATA = -32767.0
INTERPOLATION = ("Disabled", "Enabled", "Extrapolated")
BLENDING = ("Mosaic", "Average", "Disabled")
SURFACES = ("DEM", "Mesh", "Dense cloud", "Plane")
#: Orthomosaic views: (elevation, azimuth) of the viewer in degrees, the
#: viewport's numpad views (Front: from -Y looking +Y, Top: from above,
#: north up). "Current" is the viewport's camera when built.
VIEWS = {
    "Top": (90.0, -90.0),
    "Front": (0.0, -90.0),
    "Back": (0.0, 90.0),
    "Left": (0.0, 180.0),
    "Right": (0.0, 0.0),
    "Bottom": (-90.0, -90.0),
}
#: Surfaces a side (non-top) view can use: a DEM and a plane are horizontal.
VIEW_SURFACES = ("Mesh", "Dense cloud")
FORMATS = ("TIFF", "PNG", "JPEG")
SUFFIX = {"TIFF": ".tif", "PNG": ".png", "JPEG": ".jpg"}
WORLD_SUFFIX = {"TIFF": ".tfw", "PNG": ".pgw", "JPEG": ".jgw"}
#: PNG and JPEG are written whole from memory.
IMAGE_MAX_PIXELS = 400_000_000
#: The materials layer: at most this many cells.
MATERIAL_CELLS_MAX = 16_000_000
#: Views more than ~75° from the vertical are not used for the orthomosaic.
MIN_NADIR = 0.25
#: Enabled interpolation fills holes up to this many cells from data.
FILL_CELLS = 12
TILE = 512
BAND = 2048
PREVIEW_PX = 4096
#: Photo choice grid: at most this many cells.
LABEL_CELLS_MAX = 2_000_000
#: The automatic resolution is coarsened to keep the map under this size.
AUTO_MAX_PIXELS = 600_000_000
PHOTO_CACHE = 10
#: Measured working memory of the colouring per map pixel of a block
#: (coordinates, projections, colours; float64 where numpy needs it).
BLOCK_BYTES_PER_PIXEL = 300
#: Smallest block the colouring splits down to when memory runs out.
MIN_BLOCK = 256
#: Raw tiles tifffile gathers before compressing and writing them (its
#: default, 512 MB, kept the whole band in memory and the file empty).
WRITE_BUFFER = 32 * 1024 * 1024


# ------------------------------------------------------------------- frame


@dataclass
class MapFrame:
    """plane = cloud @ linear.T + offset (X east, Y north, Z up)."""

    linear: np.ndarray
    offset: np.ndarray
    units: str  # "m" or "units"
    epsg: int | None = None
    crs_name: str = "Local coordinates"
    fit_rms: float = 0.0  # metres, of the ENU -> UTM affine fit

    def to_plane(self, xyz: np.ndarray) -> np.ndarray:
        return np.asarray(xyz, dtype=np.float64) @ self.linear.T + self.offset

    def to_cloud(self, plane: np.ndarray) -> np.ndarray:
        return (np.asarray(plane, dtype=np.float64) - self.offset) @ np.linalg.inv(self.linear).T

    def to_json(self) -> dict:
        return {
            "linear": self.linear.tolist(),
            "offset": self.offset.tolist(),
            "units": self.units,
            "epsg": self.epsg,
            "crs_name": self.crs_name,
            "fit_rms": self.fit_rms,
        }

    @classmethod
    def from_json(cls, d: dict) -> MapFrame:
        return cls(
            np.array(d["linear"]),
            np.array(d["offset"]),
            d["units"],
            d.get("epsg"),
            d.get("crs_name", "Local coordinates"),
            d.get("fit_rms", 0.0),
        )


def map_frame(chunk, poses, display: tuple[np.ndarray, np.ndarray]) -> MapFrame:
    """The ground control fit when there is one for this alignment, else
    UTM when the photos have GPS that fits the alignment, else the view's
    upright frame (`display` = (R, t) from the viewport)."""
    from hylomorph.core import georef

    gcp = gcp_frame(chunk)
    if gcp is not None:
        return gcp
    fit = georef.gps_fit_for_chunk(chunk, poses) if poses else None
    frame = georef.gps_frame_for_chunk(chunk) if fit is not None else None
    if fit is not None and frame is not None:
        # Local ENU -> UTM, fitted on a grid around the site.
        lat0, lon0, _ = frame.to_geodetic(np.zeros((1, 3)))[0]
        zone, north = georef.utm_zone(lat0, lon0)
        half = max(fit.extent, 200.0)
        g = np.linspace(-half, half, 9)
        e, n = np.meshgrid(g, g)
        enu = np.c_[e.ravel(), n.ravel(), np.zeros(e.size)]
        geo = frame.to_geodetic(enu)
        utm = georef.geodetic_to_utm(geo[:, 0], geo[:, 1], zone, north)
        design = np.c_[enu[:, :2], np.ones(len(enu))]
        coef, *_ = np.linalg.lstsq(design, utm, rcond=None)  # (3, 2)
        rms = float(np.sqrt(((design @ coef - utm) ** 2).sum(axis=1).mean()))
        a = np.eye(3)
        a[:2, :2] = coef[:2].T
        b = np.array([coef[2, 0], coef[2, 1], frame.altitude])
        linear = a @ (fit.scale * fit.rotation)
        offset = a @ fit.translation + b
        return MapFrame(
            linear,
            offset,
            "m",
            georef.utm_epsg(zone, north),
            f"WGS 84 / UTM zone {zone}{'N' if north else 'S'}",
            rms,
        )
    rotation, translation = display
    scale = chunk.metres_per_unit or 1.0
    return MapFrame(
        scale * np.asarray(rotation, dtype=np.float64),
        scale * np.asarray(translation, dtype=np.float64),
        "m" if chunk.metres_per_unit else "units",
    )


def gcp_frame(chunk) -> MapFrame | None:
    """The markers' coordinate system, when control markers were fitted on
    the chunk's current alignment."""
    data = getattr(chunk, "gcp_fit", None)
    if not data or str(data.get("model_dir")) != str(chunk.sparse_model_dir):
        return None
    rotation = np.asarray(data["rotation"], dtype=np.float64)
    rms = (data.get("control_rmse") or [0, 0, 0, 0])[3]
    return MapFrame(
        data["scale"] * rotation,
        np.asarray(data["translation"], dtype=np.float64),
        "m",
        data.get("epsg"),
        data.get("crs_name") or "Local coordinates (m)",
        float(rms),
    )


def view_axes(elevation: float, azimuth: float) -> np.ndarray:
    """Rows right, up, towards the viewer of a view from (elevation,
    azimuth), in an upright frame (Z up), as the viewport's camera:
    the viewer sits along (cos e cos a, cos e sin a, sin e)."""
    e, a = np.radians(elevation), np.radians(azimuth)
    toward = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    up = np.array([-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)])
    right = np.cross(-toward, up)
    rows = np.array([right, up, toward])
    rows[np.abs(rows) < 1e-12] = 0.0
    return rows


def orthonormal_rows(rows: np.ndarray) -> np.ndarray:
    """Right-handed orthonormal rows (right, up, toward) closest to these,
    keeping the viewing direction exact."""
    rows = np.asarray(rows, dtype=np.float64)
    toward = rows[2] / np.linalg.norm(rows[2])
    up = rows[1] - (rows[1] @ toward) * toward
    if np.linalg.norm(up) < 1e-9:  # looking along up: keep right instead
        right = rows[0] - (rows[0] @ toward) * toward
        right /= np.linalg.norm(right)
        up = np.cross(toward, right)
    up /= np.linalg.norm(up)
    return np.array([np.cross(up, toward), up, toward])


def rows_in_frame(base: MapFrame, cloud_rows: np.ndarray) -> np.ndarray:
    """Directions given in cloud coordinates (e.g. the viewport camera's)
    as orthonormal rows in a map frame's axes."""
    return orthonormal_rows(np.asarray(cloud_rows, dtype=np.float64) @ base.linear.T)


def view_frame(base: MapFrame, rows: np.ndarray, name: str = "") -> MapFrame:
    """The map frame turned to a view: X right, Y up on the image, Z
    towards the viewer, in the base frame's units. A top view keeps the
    base frame (and its coordinate system); any other view has local
    coordinates whose axes the base frame gives (with UTM, a Front view's
    X is the easting and Y the height)."""
    rows = orthonormal_rows(rows)
    if np.allclose(rows, np.eye(3), atol=1e-9):
        return base
    return MapFrame(
        rows @ base.linear,
        rows @ base.offset,
        base.units,
        None,
        f"View{': ' + name if name else ''}, axes of {base.crs_name}",
        base.fit_rms,
    )


# ------------------------------------------------------------------ geotiff


def _prj(epsg: int) -> str | None:
    if not (32601 <= epsg <= 32660 or 32701 <= epsg <= 32760):
        return None
    zone = epsg % 100
    north = epsg < 32700
    return (
        f'PROJCS["WGS_1984_UTM_Zone_{zone}{"N" if north else "S"}",GEOGCS["GCS_WGS_1984",'
        'DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],'
        'UNIT["Degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],'
        'PARAMETER["False_Easting",500000.0],'
        f'PARAMETER["False_Northing",{0.0 if north else 10000000.0}],'
        f'PARAMETER["Central_Meridian",{(zone - 1) * 6 - 180 + 3}.0],PARAMETER["Scale_Factor",0.9996],'
        'PARAMETER["Latitude_Of_Origin",0.0],UNIT["Meter",1.0]]'
    )


def _geotags(x0: float, y0: float, pixel: float, epsg: int | None, nodata: float | None) -> list:
    tags = [
        (33550, "d", 3, (pixel, pixel, 0.0), True),
        (33922, "d", 6, (0.0, 0.0, 0.0, x0, y0, 0.0), True),
    ]
    if epsg:
        keys = [1, 1, 0, 4, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, epsg, 3076, 0, 1, 9001]
        tags.append((34735, "H", len(keys), tuple(keys), True))
    if nodata is not None:
        tags.append((42113, "s", 0, f"{nodata:g}", True))
    return tags


def write_georeferenced(
    path: Path,
    data,
    shape: tuple,
    dtype,
    x0: float,
    y0: float,
    pixel: float,
    epsg: int | None,
    nodata: float | None = None,
    georeference: bool = True,
) -> None:
    """A tiled, deflate-compressed GeoTIFF (BigTIFF when large), plus a
    world file (.tfw) and, in UTM, a .prj; a plain TIFF without
    `georeference`. `data` is an array or an iterator of TILE x TILE
    tiles in row-major order."""
    import tifffile

    big = int(np.prod(shape)) * np.dtype(dtype).itemsize > 3_500_000_000
    photometric = "rgb" if len(shape) == 3 and shape[2] in (3, 4) else "minisblack"
    extrasamples = ("unassalpha",) if len(shape) == 3 and shape[2] == 4 else None
    tifffile.imwrite(
        path,
        data,
        shape=shape,
        dtype=dtype,
        tile=(TILE, TILE),
        compression="zlib",
        buffersize=WRITE_BUFFER,
        bigtiff=big,
        photometric=photometric,
        extrasamples=extrasamples,
        extratags=_geotags(x0, y0, pixel, epsg, nodata) if georeference else [],
        metadata=None,
    )
    if georeference:
        write_world_file(path, ".tfw", x0, y0, pixel, epsg)


def write_world_file(
    path: Path, suffix: str, x0: float, y0: float, pixel: float, epsg: int | None
) -> None:
    """World file (pixel centres) and, in UTM, a .prj next to an image."""
    path.with_suffix(suffix).write_text(
        f"{pixel:.10f}\n0\n0\n{-pixel:.10f}\n{x0 + pixel / 2:.6f}\n{y0 - pixel / 2:.6f}\n"
    )
    prj = _prj(epsg) if epsg else None
    if prj:
        path.with_suffix(".prj").write_text(prj)


def write_image(
    path: Path,
    tiles: Iterator[np.ndarray],
    shape: tuple,
    fmt: str,
    x0: float,
    y0: float,
    pixel: float,
    epsg: int | None,
    georeference: bool,
    jpeg_quality: int = 90,
) -> None:
    """An RGBA uint8 raster given as TILE x TILE tiles (row-major) in a
    format: TIFF streams (GeoTIFF when georeferenced), PNG keeps the
    transparency, JPEG has none (no-data turns white). PNG and JPEG get
    a world file (.pgw / .jgw) when georeferenced."""
    if fmt == "TIFF":
        write_georeferenced(
            path, tiles, shape, np.uint8, x0, y0, pixel, epsg, georeference=georeference
        )
        return
    from PIL import Image as PILImage

    height, width = shape[:2]
    if width * height > IMAGE_MAX_PIXELS:
        raise ValueError(
            f"{width:,} × {height:,} pixels is too large for {fmt}: choose TIFF or a coarser pixel"
        )
    if fmt == "JPEG" and max(width, height) > 65_500:
        raise ValueError(
            "JPEG images are at most 65,500 pixels a side: choose TIFF or a coarser pixel"
        )
    image = np.zeros(
        (int(np.ceil(height / TILE)) * TILE, int(np.ceil(width / TILE)) * TILE, shape[2]), np.uint8
    )
    cols = image.shape[1] // TILE
    for k, tile in enumerate(tiles):
        r, c = divmod(k, cols)
        image[r * TILE : (r + 1) * TILE, c * TILE : (c + 1) * TILE] = tile
    image = image[:height, :width]
    if fmt == "PNG":
        PILImage.fromarray(image).save(path, compress_level=6)
    else:
        rgb = image[..., :3].copy()
        rgb[image[..., 3] == 0] = 255
        PILImage.fromarray(rgb).save(
            path, quality=int(jpeg_quality), subsampling=0 if jpeg_quality >= 90 else 2
        )
    if georeference:
        write_world_file(path, WORLD_SUFFIX[fmt], x0, y0, pixel, epsg)


def _tiles(image: np.ndarray) -> Iterator[np.ndarray]:
    h, w = image.shape[:2]
    for r in range(0, h, TILE):
        for c in range(0, w, TILE):
            tile = np.zeros((TILE, TILE, *image.shape[2:]), dtype=image.dtype)
            if image.dtype.kind == "f":
                tile[:] = NODATA
            block = image[r : r + TILE, c : c + TILE]
            tile[: block.shape[0], : block.shape[1]] = block
            yield tile


# --------------------------------------------------------------------- DEM


@dataclass
class DemSettings:
    source: str = "Dense cloud"  # or "Mesh"
    interpolation: str = "Enabled"
    resolution: float = 0.0  # plane units per pixel; 0 = automatic
    bounds: tuple[float, float, float, float] | None = None  # xmin, ymin, xmax, ymax
    #: Dense cloud cells: "Mean" height, or "Front": the surface nearest
    #: the viewer (the mean of the points close to the highest), for side
    #: views where a cell holds the front and back walls.
    aggregate: str = "Mean"


@dataclass
class DemInfo:
    """What a DEM is: kept as dem.json next to dem.tif."""

    width: int
    height: int
    resolution: float
    x0: float  # left edge
    y0: float  # top edge
    zmin: float
    zmax: float
    coverage: float  # share of cells with a height
    source: str
    interpolation: str
    frame: dict = field(default_factory=dict)
    seconds: float = 0.0

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (
            self.x0,
            self.y0 - self.height * self.resolution,
            self.x0 + self.width * self.resolution,
            self.y0,
        )


@dataclass
class DemResult:
    out_dir: Path
    info: DemInfo


def load_dem(out_dir: str | Path) -> tuple[np.ndarray, DemInfo]:
    import tifffile

    out_dir = Path(out_dir)
    info = DemInfo(**json.loads((out_dir / "dem.json").read_text()))
    return tifffile.imread(out_dir / "dem.tif"), info


def dem_estimate_seconds(points: int) -> float:
    return 3.0 + points * 4e-6


def _fill(z: np.ndarray, valid: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    from scipy import ndimage

    if not valid.any():
        return z, valid
    # Stray cells (a few lone points far from the rest) are noise.
    stray = valid & (ndimage.uniform_filter(valid.astype(np.float32), 25) < 8 / 625)
    valid = valid & ~stray
    z = np.where(valid, z, NODATA)
    if mode == "Disabled" or valid.all() or not valid.any():
        return z, valid
    distance, (iy, ix) = ndimage.distance_transform_edt(~valid, return_indices=True)
    if mode == "Extrapolated":
        return z[iy, ix], np.ones_like(valid)
    # Enabled: normalised convolution over holes near data, so filled
    # patches are smooth rather than terraced.
    z0 = np.where(valid, z, 0.0)
    w = valid.astype(np.float64)
    out = z.copy()
    for sigma in (1.0, 2.5, 6.0):
        num = ndimage.gaussian_filter(z0, sigma)
        den = ndimage.gaussian_filter(w, sigma)
        # Only where data surrounds the hole (den: share of cells with data).
        take = ~valid & (den > 0.05) & (out == NODATA) & (distance <= FILL_CELLS)
        out[take] = num[take] / den[take]
    filled = out != NODATA
    return out, filled


def build_dem(
    xyz: np.ndarray | None,
    mesh_path: Path | None,
    frame: MapFrame,
    out_dir: Path,
    settings: DemSettings,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
    region: np.ndarray | None = None,
) -> DemResult:
    """`region`: the 8 corners of a box (cloud coordinates): only the
    points, or the triangles, inside it are used."""
    say = progress or (lambda _m: None)
    started = time.monotonic()
    if settings.source == "Mesh":
        import open3d as o3d

        if mesh_path is None:
            raise ValueError("Build Model first, or build the DEM from the dense cloud")
        mesh = o3d.io.read_triangle_mesh(str(mesh_path))
        vertices = np.asarray(mesh.vertices)
        triangles = np.asarray(mesh.triangles)
        if region is not None:
            triangles = triangles[inside_box(region, vertices)[triangles].all(axis=1)]
            if len(triangles) == 0:
                raise ValueError("No part of the model is inside the region")
        points = frame.to_plane(vertices)
    else:
        if xyz is None or len(xyz) == 0:
            raise ValueError("Build the dense cloud first")
        if region is not None:
            xyz = xyz[inside_box(region, xyz)]
            if len(xyz) == 0:
                raise ValueError("No dense cloud point is inside the region")
        say(f"Projecting {len(xyz):,} points onto the map plane…")
        points = frame.to_plane(xyz)
    check(cancel_token)

    used = points[np.unique(triangles)] if settings.source == "Mesh" else points
    (dxmin, dymin, dxmax, dymax), spacing = _dense_bounds(used[:, :2])
    resolution = settings.resolution if settings.resolution > 0 else _nice(spacing, nearest=True)
    if settings.bounds is not None:
        xmin, ymin, xmax, ymax = settings.bounds
    else:
        xmin, ymin, xmax, ymax = dxmin, dymin, dxmax, dymax
    x0 = np.floor(xmin / resolution) * resolution
    y0 = np.ceil(ymax / resolution) * resolution
    width = max(int(np.ceil((xmax - x0) / resolution)), 1)
    height = max(int(np.ceil((y0 - ymin) / resolution)), 1)
    if width * height > 400_000_000:
        raise ValueError(
            f"The DEM would be {width:,} × {height:,} pixels: choose a coarser resolution"
        )
    say(f"DEM grid {width:,} × {height:,} at {resolution:g} {frame.units}/pixel")

    if settings.source == "Mesh":
        import open3d as o3d

        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(
            o3d.core.Tensor(points.astype(np.float32)), o3d.core.Tensor(triangles.astype(np.uint32))
        )
        top = float(points[:, 2].max()) + 10 * resolution
        z = np.full((height, width), NODATA)
        for r0 in range(0, height, 512):
            check(cancel_token)
            rows = np.arange(r0, min(r0 + 512, height))
            yy = y0 - (rows + 0.5) * resolution
            xx = x0 + (np.arange(width) + 0.5) * resolution
            gx, gy = np.meshgrid(xx, yy)
            rays = np.c_[
                gx.ravel(),
                gy.ravel(),
                np.full(gx.size, top),
                np.zeros(gx.size),
                np.zeros(gx.size),
                -np.ones(gx.size),
            ].astype(np.float32)
            t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
            z[rows[0] : rows[-1] + 1] = np.where(np.isfinite(t), top - t, NODATA).reshape(
                len(rows), width
            )
        valid = z != NODATA
    else:
        col = np.floor((points[:, 0] - x0) / resolution).astype(np.int64)
        row = np.floor((y0 - points[:, 1]) / resolution).astype(np.int64)
        inside = (col >= 0) & (col < width) & (row >= 0) & (row < height)
        cell = row[inside] * width + col[inside]
        height_in = points[inside, 2]
        if settings.aggregate == "Front":
            top = np.full(width * height, -np.inf)
            np.maximum.at(top, cell, height_in)
            near = height_in >= top[cell] - 3 * resolution
            cell, height_in = cell[near], height_in[near]
        total = np.bincount(cell, weights=height_in, minlength=width * height)
        count = np.bincount(cell, minlength=width * height)
        valid = (count > 0).reshape(height, width)
        z = np.full(width * height, NODATA)
        z[count > 0] = total[count > 0] / count[count > 0]
        z = z.reshape(height, width)
    check(cancel_token)
    say(f"Filling holes ({settings.interpolation.lower()})…")
    z, valid = _fill(z, valid, settings.interpolation)
    z = np.where(valid, z, NODATA).astype(np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    say("Writing dem.tif…")
    write_georeferenced(
        out_dir / "dem.tif", _tiles(z), z.shape, np.float32, x0, y0, resolution, frame.epsg, NODATA
    )
    zs = z[valid]
    info = DemInfo(
        width,
        height,
        float(resolution),
        float(x0),
        float(y0),
        float(zs.min()) if len(zs) else 0.0,
        float(zs.max()) if len(zs) else 0.0,
        float(valid.mean()),
        settings.source,
        settings.interpolation,
        frame.to_json(),
        time.monotonic() - started,
    )
    (out_dir / "dem.json").write_text(json.dumps(asdict(info), indent=1))
    _save_preview(out_dir / "dem_preview.png", dem_colours(z, resolution))
    say(
        f"DEM done: {width:,} × {height:,}, heights {info.zmin:.2f}–{info.zmax:.2f} {frame.units}, "
        f"{100 * info.coverage:.0f}% covered"
    )
    return DemResult(out_dir, info)


def inside_box(corners: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """Mask of points inside a box given by its 8 corners (corner k at
    +half on axis i when bit i of k is set)."""
    corners = np.asarray(corners, dtype=np.float64)
    origin = corners[0]
    inside = np.ones(len(xyz), bool)
    for i in range(3):
        edge = corners[1 << i] - origin
        t = (np.asarray(xyz, dtype=np.float64) - origin) @ edge / max(float(edge @ edge), 1e-18)
        inside &= (t >= 0) & (t <= 1)
    return inside


def _dense_bounds(xy: np.ndarray) -> tuple[tuple[float, float, float, float], float]:
    """Bounds of where the points really are, and their mean spacing there.

    A coarse histogram, its cells grown until a typical cell holds a few
    points: cells with a fair share of points count, so stray points far
    out do not stretch the map into empty space. Spacing = sqrt(area /
    points) over those cells, each cell's count capped at a few times the
    typical one: the mean density Metashape's default DEM resolution
    follows, not set by a small very dense patch (a median of
    nearest-neighbour distances would follow the densest parts)."""
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    cell = max(float((hi - lo).max()) / 400, 1e-9)
    for _ in range(12):
        keys = np.floor((xy - lo) / cell).astype(np.int64)
        shape = keys.max(axis=0) + 1
        counts = np.bincount(keys[:, 1] * shape[0] + keys[:, 0], minlength=int(shape[0] * shape[1]))
        typical = float(np.median(counts[counts > 0]))
        if typical >= 8 or shape.max() <= 8:
            break
        cell *= 2
    dense = counts >= max(2.0, 0.1 * typical)
    if not dense.any():
        dense = counts > 0
    ys, xs = np.divmod(np.flatnonzero(dense), shape[0])
    capped = np.minimum(counts[dense], 4 * typical).sum()
    spacing = float(np.sqrt(dense.sum() * cell**2 / max(capped, 1)))
    bounds = (
        float(lo[0] + xs.min() * cell),
        float(lo[1] + ys.min() * cell),
        float(lo[0] + (xs.max() + 1) * cell),
        float(lo[1] + (ys.max() + 1) * cell),
    )
    return bounds, max(spacing, 1e-6)


def _nice(value: float, nearest: bool = False) -> float:
    """1, 2 or 5 × a power of ten: the next one up, or the nearest (in log)."""
    exp = np.floor(np.log10(value))
    steps = [m * 10**exp for m in (1, 2, 5, 10)]
    if nearest:
        return float(min(steps, key=lambda v: abs(np.log(v / value))))
    return float(next(v for v in steps if v >= value * (1 - 1e-9)))


def dem_colours(z: np.ndarray, resolution: float, max_px: int = PREVIEW_PX) -> np.ndarray:
    """Hypsometric tint × hillshade, RGBA uint8 (transparent = no data)."""
    step = max(1, int(np.ceil(max(z.shape) / max_px)))
    zz = z[::step, ::step].astype(np.float64)
    valid = zz != NODATA
    if not valid.any():
        return np.zeros((*zz.shape, 4), np.uint8)
    lo, hi = np.percentile(zz[valid], [1, 99])
    filled = np.where(valid, zz, lo)
    gy, gx = np.gradient(filled, resolution * step)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = np.radians(315), np.radians(45)
    shade = np.clip(
        np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect), 0, 1
    )
    t = np.clip((filled - lo) / max(hi - lo, 1e-9), 0, 1)
    stops = np.array(
        [
            [0.16, 0.36, 0.60],
            [0.25, 0.62, 0.38],
            [0.86, 0.82, 0.45],
            [0.70, 0.45, 0.30],
            [0.96, 0.96, 0.96],
        ]
    )
    pos = t * (len(stops) - 1)
    i = np.minimum(pos.astype(int), len(stops) - 2)
    f = (pos - i)[..., None]
    rgb = stops[i] * (1 - f) + stops[i + 1] * f
    rgb = rgb * (0.35 + 0.65 * shade[..., None])
    out = np.zeros((*zz.shape, 4), np.uint8)
    out[..., :3] = np.clip(rgb * 255, 0, 255)
    out[..., 3] = np.where(valid, 255, 0)
    out[~valid] = 0
    return out


def _save_preview(path: Path, rgba: np.ndarray) -> None:
    from PIL import Image as PILImage

    PILImage.fromarray(rgba).save(path)


# ------------------------------------------------------------- orthomosaic


@dataclass
class OrthoSettings:
    #: What each map pixel is projected onto: "DEM" (the last one built),
    #: "Mesh" (the model's top surface) or "Plane" (flat, at the ground
    #: height of the tie points: right after aligning; true only where the
    #: ground is flat, raised things lean).
    surface: str = "DEM"
    resolution: float = 0.0  # plane units per pixel; 0 = the photos' ground pixel size
    blending: str = "Mosaic"
    color_correction: bool = True
    use_masks: bool = True
    #: Seen from: a name of VIEWS, or "Current" (the viewport camera, its
    #: axes in view_axes). Any view but Top projects onto the model or the
    #: dense cloud, seen from that side.
    view: str = "Top"
    #: Rows right, up, toward the viewer in the map frame's axes; None =
    #: from VIEWS[view].
    view_axes: list | None = None
    name: str = ""  # shown in the list; "" = from the view
    format: str = "TIFF"  # FORMATS
    jpeg_quality: int = 90
    #: GeoTIFF tags / world file + .prj, and georef.json (pixel -> 3D).
    georeference: bool = True
    #: A materials layer (materials.tif + legend), when materials exist.
    materials: bool = False
    #: Only what is inside the region box (surfaces built here).
    region: bool = False

    def rows(self) -> np.ndarray:
        if self.view_axes is not None:
            return orthonormal_rows(np.asarray(self.view_axes, dtype=np.float64))
        return view_axes(*VIEWS.get(self.view, VIEWS["Top"]))


def view_title(view: str) -> str:
    return "Current view" if view == "Current" else f"{view} view"


@dataclass
class OrthoInfo:
    width: int
    height: int
    resolution: float
    x0: float
    y0: float
    photos_used: int
    coverage: float
    blending: str
    frame: dict = field(default_factory=dict)
    seconds: float = 0.0
    surface: str = "DEM"
    view: str = "Top"
    name: str = ""
    file: str = "orthomosaic.tif"
    format: str = "TIFF"
    georeferenced: bool = True
    materials_file: str = ""
    bytes: int = 0


def load_ortho_info(out_dir: str | Path) -> OrthoInfo:
    data = json.loads((Path(out_dir) / "ortho.json").read_text())
    known = set(OrthoInfo.__dataclass_fields__)
    return OrthoInfo(**{k: v for k, v in data.items() if k in known})


def ortho_file(out_dir: str | Path) -> Path:
    """The orthomosaic image in a result folder."""
    return Path(out_dir) / load_ortho_info(out_dir).file


@dataclass
class OrthoResult:
    out_dir: Path
    info: OrthoInfo


@dataclass
class _Photo:
    name: str
    image_id: str
    path: Path
    camera: object
    rot: np.ndarray
    trans: np.ndarray
    centre: np.ndarray  # plane coordinates
    scale: float  # original photo pixels per camera pixel
    width: int  # original
    height: int
    owner: object = None  # the pycolmap reconstruction, which owns the camera


def ortho_estimate_seconds(megapixels: float, photos: int) -> float:
    return 5.0 + megapixels * 0.6 + photos * 0.4


def _photos(chunk, model_dir: Path, frame: MapFrame) -> list[_Photo]:
    import pycolmap

    from hylomorph.reconstruction.masks import alignment_names, photo_size

    names = alignment_names(chunk)
    rec = pycolmap.Reconstruction(str(model_dir))
    out = []
    for image in rec.images.values():
        image_id = names.get(image.name)
        if not image.has_pose or image_id is None or image_id not in chunk.images:
            continue
        path = chunk.images[image_id].path
        if not path.is_file():
            continue
        w, h = photo_size(chunk, image_id)
        pose = image.cam_from_world().matrix()
        out.append(
            _Photo(
                image.name,
                image_id,
                path,
                image.camera,
                pose[:, :3],
                pose[:, 3],
                frame.to_plane(np.asarray(image.projection_center())[None])[0],
                w / image.camera.width,
                w,
                h,
                rec,
            )
        )
    return out


class _PhotoCache:
    def __init__(self, size: int = PHOTO_CACHE) -> None:
        self.size = size
        self.target = size  # the size chosen at the start, grown back to
        self.items: OrderedDict[str, np.ndarray] = OrderedDict()

    @classmethod
    def for_memory(cls, photos: list[_Photo], share: int) -> _PhotoCache:
        """As many decoded photos as fit in `share` bytes (2 to PHOTO_CACHE)."""
        each = max((p.width * p.height * 3 for p in photos), default=1)
        return cls(int(np.clip(share // max(each, 1), 2, PHOTO_CACHE)))

    def shrink(self) -> None:
        """Memory ran out: keep fewer photos for a while."""
        self.size = max(1, self.size // 2)
        while len(self.items) > self.size:
            self.items.popitem(last=False)

    def grow(self) -> None:
        """A part went well: one photo more, up to the size chosen."""
        self.size = min(self.size + 1, self.target)

    def get(self, photo: _Photo) -> np.ndarray:
        if photo.image_id in self.items:
            self.items.move_to_end(photo.image_id)
            return self.items[photo.image_id]
        from PIL import Image as PILImage

        with PILImage.open(photo.path) as im:
            rgb = np.asarray(im.convert("RGB"))
        self.items[photo.image_id] = rgb
        if len(self.items) > self.size:
            self.items.popitem(last=False)
        return rgb


def _project(
    photo: _Photo, frame: MapFrame, plane_pts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Plane points -> original photo pixel coordinates, and depth."""
    cloud = frame.to_cloud(plane_pts)
    cam = cloud @ photo.rot.T + photo.trans
    depth = cam[:, 2]
    px = np.full((len(cloud), 2), -1e9)
    front = depth > 1e-9
    if front.any():
        px[front] = (
            np.asarray(photo.camera.img_from_cam(cam[front]), dtype=np.float64) * photo.scale
        )
    return px, depth


class DemSampler:
    """Bilinear DEM heights at plane x, y (NODATA outside and on holes)."""

    def __init__(self, z: np.ndarray, info: DemInfo) -> None:
        self.info = info
        self.valid = (z != NODATA).astype(np.float32)
        self.filled = np.where(z != NODATA, z, 0.0).astype(np.float32)

    def __call__(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        from scipy import ndimage

        col = (np.asarray(x) - self.info.x0) / self.info.resolution - 0.5
        row = (self.info.y0 - np.asarray(y)) / self.info.resolution - 0.5
        out = ndimage.map_coordinates(self.filled, [row, col], order=1, mode="nearest")
        ok = ndimage.map_coordinates(self.valid, [row, col], order=1, mode="constant", cval=0.0)
        # Near holes, the nearest valid cell rather than a mix with nothing.
        return np.where(ok > 0.99, out, NODATA)


def height_at(z: np.ndarray, info: DemInfo, x: float, y: float) -> float | None:
    """The DEM cell under one map point, or None."""
    col = int(np.floor((x - info.x0) / info.resolution))
    row = int(np.floor((info.y0 - y) / info.resolution))
    if 0 <= row < info.height and 0 <= col < info.width and z[row, col] != NODATA:
        return float(z[row, col])
    return None


def plane_surface(
    xyz: np.ndarray,
    frame: MapFrame,
    out_dir: Path,
    camera_centres: np.ndarray | None = None,
    progress: Callable[[str], None] | None = None,
) -> DemResult:
    """A flat DEM at the tie points' ground height (the median height of
    the lower half: roofs and trees sit above it), over the area under the
    cameras plus about two flying heights around (oblique photos see tie
    points far towards the horizon, which a map does not want)."""
    say = progress or (lambda _m: None)
    if xyz is None or len(xyz) < 10:
        raise ValueError("Align the photos first")
    points = frame.to_plane(xyz)
    (xmin, ymin, xmax, ymax), _spacing = _dense_bounds(points[:, :2])
    if camera_centres is not None and len(camera_centres):
        cams = frame.to_plane(camera_centres)
        # ground first from points near the cameras, then the margin from it
        lo, hi = cams[:, :2].min(axis=0), cams[:, :2].max(axis=0)
        span = float((hi - lo).max())
        near = np.all((points[:, :2] >= lo - span) & (points[:, :2] <= hi + span), axis=1)
        heights = np.sort(points[near, 2]) if near.sum() >= 10 else np.sort(points[:, 2])
        ground = float(np.median(heights[: max(len(heights) // 2, 1)]))
        margin = 2 * max(float(np.median(cams[:, 2])) - ground, 0.0)
        xmin, ymin = max(xmin, lo[0] - margin), max(ymin, lo[1] - margin)
        xmax, ymax = min(xmax, hi[0] + margin), min(ymax, hi[1] + margin)
    else:
        inside = (
            (points[:, 0] >= xmin)
            & (points[:, 0] <= xmax)
            & (points[:, 1] >= ymin)
            & (points[:, 1] <= ymax)
        )
        heights = np.sort(points[inside, 2])
        ground = float(np.median(heights[: max(len(heights) // 2, 1)]))
    resolution = _nice(max(xmax - xmin, ymax - ymin) / 500)
    x0 = np.floor(xmin / resolution) * resolution
    y0 = np.ceil(ymax / resolution) * resolution
    width = max(int(np.ceil((xmax - x0) / resolution)), 1)
    height = max(int(np.ceil((y0 - ymin) / resolution)), 1)
    z = np.full((height, width), ground, np.float32)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_georeferenced(
        out_dir / "dem.tif", _tiles(z), z.shape, np.float32, x0, y0, resolution, frame.epsg, NODATA
    )
    info = DemInfo(
        width,
        height,
        float(resolution),
        float(x0),
        float(y0),
        ground,
        ground,
        1.0,
        "Plane",
        "Extrapolated",
        frame.to_json(),
    )
    (out_dir / "dem.json").write_text(json.dumps(asdict(info), indent=1))
    say(
        f"Flat surface at height {ground:.2f} {frame.units} over {width * resolution:.0f} × "
        f"{height * resolution:.0f} {frame.units}"
    )
    return DemResult(out_dir, info)


def orthomosaic(
    chunk,
    model_dir: Path,
    out_dir: Path,
    settings: OrthoSettings,
    dem_dir: Path | None = None,
    frame: MapFrame | None = None,
    mesh_path: Path | None = None,
    tie_points: np.ndarray | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
    dense_points: np.ndarray | None = None,
    region: np.ndarray | None = None,
    materials: tuple | None = None,
) -> OrthoResult:
    """Build the orthomosaic on the chosen surface: the given DEM, or a
    surface made here (kept in out_dir/surface) from the model, the dense
    cloud or the tie points, seen from the settings' view (`frame` is
    the map frame; the view turns it). `region`: the region box's 8
    corners in cloud coordinates, used when settings.region. `materials`:
    (SiteFeatures, MaterialMap) for the materials layer."""
    rows = settings.rows()
    top = bool(np.allclose(rows, np.eye(3), atol=1e-9))
    if frame is not None:
        frame = view_frame(frame, rows, view_title(settings.view))
    box = region if settings.region else None
    if not top and settings.surface not in VIEW_SURFACES:
        raise ValueError(
            "A side view is projected onto the model or the dense cloud: choose one of them"
        )
    if settings.surface == "Mesh":
        if mesh_path is None or frame is None:
            raise ValueError("Build the model first")
        surface = build_dem(
            None,
            mesh_path,
            frame,
            out_dir / "surface",
            DemSettings(source="Mesh", interpolation="Enabled"),
            progress,
            cancel_token,
            region=box,
        ).out_dir
    elif settings.surface == "Dense cloud":
        if dense_points is None or frame is None:
            raise ValueError("Build the dense cloud first")
        surface = build_dem(
            dense_points,
            None,
            frame,
            out_dir / "surface",
            DemSettings(interpolation="Enabled", aggregate="Mean" if top else "Front"),
            progress,
            cancel_token,
            region=box,
        ).out_dir
    elif settings.surface == "Plane":
        if tie_points is None or frame is None:
            raise ValueError("Align the photos first")
        import pycolmap

        rec = pycolmap.Reconstruction(str(model_dir))
        centres = np.array([im.projection_center() for im in rec.images.values() if im.has_pose])
        points = tie_points[inside_box(box, tie_points)] if box is not None else tie_points
        surface = plane_surface(points, frame, out_dir / "surface", centres, progress).out_dir
    else:
        if dem_dir is None:
            raise ValueError(
                "Build the DEM first, or choose the model, the dense cloud or a plane as the surface"
            )
        surface = dem_dir
    result = build_orthomosaic(chunk, model_dir, surface, out_dir, settings, progress, cancel_token)
    if settings.materials and materials is not None:
        material_layer(surface, result, *materials, progress=progress, cancel_token=cancel_token)
    return result


def build_orthomosaic(
    chunk,
    model_dir: Path,
    dem_dir: Path,
    out_dir: Path,
    settings: OrthoSettings,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> OrthoResult:
    from PIL import Image as PILImage
    from scipy import ndimage

    from hylomorph.reconstruction import masks as photo_masks

    say = progress or (lambda _m: None)
    started = time.monotonic()
    z, dem = load_dem(dem_dir)
    frame = MapFrame.from_json(dem.frame)
    photos = _photos(chunk, model_dir, frame)
    if not photos:
        raise ValueError("No aligned photos found on disk")
    valid_dem = z != NODATA
    sample = DemSampler(z, dem)
    zmed = float(np.median(z[valid_dem])) if valid_dem.any() else 0.0
    x0, y0 = dem.x0, dem.y0
    span_x, span_y = dem.width * dem.resolution, dem.height * dem.resolution

    # ---- photo choice on a coarse grid (fixed by the DEM, not by the
    # orthomosaic's resolution, which is chosen from it)
    cell = max(dem.resolution * 2, np.sqrt(span_x * span_y / LABEL_CELLS_MAX))
    gw, gh = max(int(np.ceil(span_x / cell)), 1), max(int(np.ceil(span_y / cell)), 1)
    gx, gy = np.meshgrid(x0 + (np.arange(gw) + 0.5) * cell, y0 - (np.arange(gh) + 0.5) * cell)
    gz = sample(gx.ravel(), gy.ravel())
    ground = gz != NODATA
    pts = np.c_[gx.ravel(), gy.ravel(), np.where(ground, gz, zmed)]
    scores = np.zeros((len(photos), gw * gh), dtype=np.float32)
    best_score = np.zeros(gw * gh, np.float32)
    best_pixel = np.zeros(gw * gh, np.float32)
    masks_on = settings.use_masks and chunk.masks_dir and chunk.masks_enabled
    for k, photo in enumerate(photos):
        check(cancel_token)
        if k % 10 == 0:
            say(f"Choosing photos per area: {k + 1}/{len(photos)}")
        px, depth = _project(photo, frame, pts)
        inside = (
            ground
            & (depth > 0)
            & (px[:, 0] >= 0)
            & (px[:, 0] < photo.width)
            & (px[:, 1] >= 0)
            & (px[:, 1] < photo.height)
        )
        idx = np.flatnonzero(inside)
        if len(idx) == 0:
            continue
        # Hidden by higher ground: a z-buffer of the coarse DEM in this photo.
        zb_scale = 400 / max(photo.width, photo.height)
        zw, zh = int(photo.width * zb_scale) + 1, int(photo.height * zb_scale) + 1
        zcell = (px[idx, 1] * zb_scale).astype(np.int64) * zw + (px[idx, 0] * zb_scale).astype(
            np.int64
        )
        zbuf = np.full(zw * zh, np.inf)
        np.minimum.at(zbuf, zcell, depth[idx])
        seen = depth[idx] <= zbuf[zcell] * 1.01 + 2 * cell / max(
            np.cbrt(abs(np.linalg.det(frame.linear))), 1e-12
        )
        idx = idx[seen]
        ray = photo.centre - pts[idx]
        dist = np.linalg.norm(ray, axis=1)
        nadir = np.clip(ray[:, 2] / np.maximum(dist, 1e-12), 0, 1)
        r = np.hypot(px[idx, 0] / photo.width - 0.5, px[idx, 1] / photo.height - 0.5) / 0.7071
        s = nadir**2 * (1 - 0.6 * r**2) / np.maximum(dist, 1e-12)
        s = np.where(nadir > MIN_NADIR, s, 0.0)  # grazing views smear the ground
        # Ground size of a photo pixel here (plane units), for the default resolution.
        pixel_size = dist / (photo.camera.mean_focal_length() * photo.scale)
        if masks_on:
            keep = photo_masks.load_mask(chunk.masks_dir, photo.image_id)
            if keep is not None:
                mr = np.clip(
                    (px[idx, 1] * keep.shape[0] / photo.height).astype(np.int64),
                    0,
                    keep.shape[0] - 1,
                )
                mc = np.clip(
                    (px[idx, 0] * keep.shape[1] / photo.width).astype(np.int64),
                    0,
                    keep.shape[1] - 1,
                )
                s = np.where(keep[mr, mc], s, 0.0)
        scores[k, idx] = s
        better = s > best_score[idx]
        best_score[idx[better]] = s[better]
        best_pixel[idx[better]] = pixel_size[better]
    best = scores.max(axis=0)
    labels = np.where(best > 0, scores.argmax(axis=0), -1).reshape(gh, gw)
    if not (best > 0).any():
        raise ValueError("No photo sees the DEM: check the alignment")
    resolution = settings.resolution
    if resolution <= 0:
        # Metashape's default: the photos' ground pixel size where they are used.
        resolution = _nice(float(np.median(best_pixel[best > 0])))
        while span_x * span_y / resolution**2 > AUTO_MAX_PIXELS:
            resolution = _nice(resolution * 1.01)
    width = max(int(np.ceil(span_x / resolution)), 1)
    height = max(int(np.ceil(span_y / resolution)), 1)
    if width * height > 2_000_000_000:
        raise ValueError(
            f"The orthomosaic would be {width:,} × {height:,} pixels: choose a coarser resolution"
        )
    say(
        f"Orthomosaic {width:,} × {height:,} at {resolution:g} {frame.units}/pixel; "
        f"{int((best > 0).sum()):,} of {gw * gh:,} areas seen, smoothing the photo choice…"
    )
    # Mode filter: fewer, larger patches (seams cross fewer features).
    for _ in range(2):
        present = np.unique(labels[labels >= 0])
        votes = np.zeros((gh, gw), np.float32)
        new = labels.copy()
        for lab in present:
            v = ndimage.uniform_filter((labels == lab).astype(np.float32), 5)
            take = (v > votes) & (scores[lab].reshape(gh, gw) > 0)
            votes[take] = v[take]
            new[take] = lab
        labels = np.where(labels >= 0, new, -1)
    check(cancel_token)

    # ---- per-photo colour gains
    gains = np.ones((len(photos), 3), np.float32)
    if settings.color_correction and settings.blending != "Disabled":
        gains = _colour_gains(photos, frame, pts, scores, say, cancel_token)

    # ---- blending weights on the coarse grid
    used = np.unique(labels[labels >= 0])
    weights: dict[int, np.ndarray] = {}
    for lab in used if settings.blending != "Average" else np.flatnonzero(scores.max(axis=1) > 0):
        visible = (scores[lab] > 0).reshape(gh, gw)
        if settings.blending == "Average":
            w = visible.astype(np.float32)
        elif settings.blending == "Disabled":
            w = (labels == lab).astype(np.float32)
        else:
            w = np.where(
                visible, ndimage.gaussian_filter((labels == lab).astype(np.float32), 1.2), 0.0
            )
        if w.max() > 1e-4:
            weights[int(lab)] = w.astype(np.float32)
    say(f"{len(weights)} photos contribute; colouring the map…")

    # ---- full-resolution bands, sized from the memory free now: a full
    # machine makes them smaller and slower, never fails the map.
    budget = memory.budget(0.5)
    cache = _PhotoCache.for_memory([photos[k] for k in weights], budget // 3)
    block = int(np.clip(np.sqrt(budget / 2 / BLOCK_BYTES_PER_PIXEL), MIN_BLOCK, BAND))
    block = max(MIN_BLOCK, block // MIN_BLOCK * MIN_BLOCK)
    band_rows = int(np.clip(budget / 6 / max(width * 4, 1), TILE, BAND)) // TILE * TILE
    now = memory.read()
    say(
        f"Working in {band_rows}-row bands of {block} × {block} blocks, "
        f"{cache.size} photos kept decoded (memory: {now.describe() if now else 'unknown'})"
    )
    pstep = max(1, int(np.ceil(max(width, height) / PREVIEW_PX)))
    preview = np.zeros((int(np.ceil(height / pstep)), int(np.ceil(width / pstep)), 4), np.uint8)
    covered = 0
    out_dir.mkdir(parents=True, exist_ok=True)

    def bands() -> Iterator[np.ndarray]:
        nonlocal covered
        n_bands = int(np.ceil(height / band_rows))
        for b in range(n_bands):
            r0 = b * band_rows
            rows = min(band_rows, height - r0)
            band = np.zeros((rows, width, 4), np.uint8)
            say(f"Colouring the orthomosaic: band {b + 1}/{n_bands}")
            for br in range(0, rows, block):
                for c0 in range(0, width, block):
                    check(cancel_token)
                    h, cols = min(block, rows - br), min(block, width - c0)
                    band[br : br + h, c0 : c0 + cols] = _fit_block(r0 + br, c0, h, cols)
            cache.grow()
            covered += int((band[..., 3] > 0).sum())
            small = band[::pstep, ::pstep]
            preview[r0 // pstep : r0 // pstep + small.shape[0], : small.shape[1]] = small
            padded_rows = int(np.ceil(rows / TILE)) * TILE
            for tr in range(0, padded_rows, TILE):
                for tc in range(0, width, TILE):
                    tile = np.zeros((TILE, TILE, 4), np.uint8)
                    part = band[tr : tr + TILE, tc : tc + TILE]
                    tile[: part.shape[0], : part.shape[1]] = part
                    yield tile

    def _fit_block(r0: int, c0: int, rows: int, cols: int) -> np.ndarray:
        """A block, after waiting for the memory it needs; when an
        allocation still fails, in four smaller blocks (down to MIN_BLOCK)."""
        memory.wait_for_memory(
            rows * cols * BLOCK_BYTES_PER_PIXEL, say, cancel_token, patience=600.0
        )
        try:
            return _block(r0, c0, rows, cols)
        except (MemoryError, OSError) as exc:
            if not memory.is_out_of_memory(exc) or max(rows, cols) <= MIN_BLOCK:
                raise
        cache.shrink()
        say(f"Short of memory: this block again in smaller parts ({cache.size} photos kept)")
        out = np.zeros((rows, cols, 4), np.uint8)
        hr, hc = max(rows // 2, 1), max(cols // 2, 1)
        for rr, h in ((0, hr), (hr, rows - hr)):
            for cc, w in ((0, hc), (hc, cols - hc)):
                if h > 0 and w > 0:
                    out[rr : rr + h, cc : cc + w] = _fit_block(r0 + rr, c0 + cc, h, w)
        return out

    def _block(r0: int, c0: int, rows: int, cols: int) -> np.ndarray:
        yy = y0 - (r0 + np.arange(rows) + 0.5) * resolution
        xx = x0 + (c0 + np.arange(cols) + 0.5) * resolution
        bx, by = np.meshgrid(xx, yy)
        bz = sample(bx.ravel(), by.ravel())
        ok = bz != NODATA
        out = np.zeros((rows * cols, 4), np.uint8)
        if not ok.any():
            return out.reshape(rows, cols, 4)
        # coarse-grid coordinates of each pixel, for the weights
        gr = (r0 + np.arange(rows) + 0.5) * resolution / cell - 0.5
        gc = (c0 + np.arange(cols) + 0.5) * resolution / cell - 0.5
        grr, gcc = np.meshgrid(gr, gc, indexing="ij")
        coords = [grr.ravel()[ok], gcc.ravel()[ok]]
        rlo, rhi = int(max(gr[0] - 2, 0)), int(min(gr[-1] + 3, gh))
        clo, chi = int(max(gc[0] - 2, 0)), int(min(gc[-1] + 3, gw))
        acc = np.zeros((int(ok.sum()), 3), np.float32)
        wsum = np.zeros(int(ok.sum()), np.float32)
        pts_ok = np.c_[bx.ravel()[ok], by.ravel()[ok], bz[ok]]
        for lab, wmap in weights.items():
            if wmap[rlo:rhi, clo:chi].max() <= 1e-4:
                continue
            w = ndimage.map_coordinates(wmap, coords, order=1, mode="nearest")
            sel = np.flatnonzero(w > 1e-4)
            if len(sel) == 0:
                continue
            photo = photos[lab]
            px, depth = _project(photo, frame, pts_ok[sel])
            inside = (
                (depth > 0)
                & (px[:, 0] >= 0)
                & (px[:, 0] < photo.width - 1)
                & (px[:, 1] >= 0)
                & (px[:, 1] < photo.height - 1)
            )
            sel, px = sel[inside], px[inside]
            if len(sel) == 0:
                continue
            rgb = cache.get(photo)
            colour = (
                np.stack(
                    [
                        ndimage.map_coordinates(
                            rgb[..., ch], [px[:, 1] - 0.5, px[:, 0] - 0.5], order=1, mode="nearest"
                        )
                        for ch in range(3)
                    ],
                    axis=1,
                ).astype(np.float32)
                * gains[lab]
            )
            acc[sel] += colour * w[sel, None]
            wsum[sel] += w[sel]
        have = wsum > 0
        idx_ok = np.flatnonzero(ok)
        out[idx_ok[have], :3] = np.clip(acc[have] / wsum[have, None], 0, 255).astype(np.uint8)
        out[idx_ok[have], 3] = 255
        return out.reshape(rows, cols, 4)

    fmt = settings.format if settings.format in FORMATS else "TIFF"
    if fmt != "TIFF" and width * height > IMAGE_MAX_PIXELS:
        raise ValueError(
            f"{width:,} × {height:,} pixels is too large for {fmt}: choose TIFF or a coarser pixel"
        )
    image_path = out_dir / f"orthomosaic{SUFFIX[fmt]}"
    write_image(
        image_path,
        bands(),
        (height, width, 4),
        fmt,
        x0,
        y0,
        resolution,
        frame.epsg,
        settings.georeference,
        settings.jpeg_quality,
    )
    PILImage.fromarray(preview).save(out_dir / "ortho_preview.png")
    if settings.georeference:
        write_georef_json(
            out_dir / "georef.json", frame, settings.rows(), x0, y0, resolution, dem_dir
        )
    info = OrthoInfo(
        width,
        height,
        float(resolution),
        float(x0),
        float(y0),
        len(weights),
        covered / max(width * height, 1),
        settings.blending,
        frame.to_json(),
        time.monotonic() - started,
        settings.surface,
        settings.view,
        settings.name or f"Orthomosaic {view_title(settings.view)}",
        image_path.name,
        fmt,
        settings.georeference,
        "",
        folder_bytes(out_dir),
    )
    (out_dir / "ortho.json").write_text(json.dumps(asdict(info), indent=1))
    say(
        f"Orthomosaic done: {width:,} × {height:,} px at {resolution:g} {frame.units}, "
        f"{len(weights)} photos, in {info.seconds:.0f}s"
    )
    return OrthoResult(out_dir, info)


def material_layer(
    surface_dir: Path,
    result: OrthoResult,
    sites,
    material_map,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> Path:
    """materials.tif next to the orthomosaic, over the same area: per
    cell the material of the nearest site (the value is the index in
    materials.json's legend; 255 = unknown or no surface), at the
    orthomosaic's pixel or the materials' own detail (half a site),
    whichever is coarser. Also a coloured preview."""
    from PIL import Image as PILImage

    from hylomorph.reconstruction import materials as mat

    say = progress or (lambda _m: None)
    info = result.info
    z, dem = load_dem(surface_dir)
    frame = MapFrame.from_json(dem.frame)
    sample = DemSampler(z, dem)
    scale = float(np.cbrt(abs(np.linalg.det(frame.linear))))
    span_x, span_y = info.width * info.resolution, info.height * info.resolution
    res = max(info.resolution, sites.voxel * scale / 2)
    while span_x * span_y / res**2 > MATERIAL_CELLS_MAX:
        res *= 1.25
    width, height = max(int(np.ceil(span_x / res)), 1), max(int(np.ceil(span_y / res)), 1)
    say(f"Materials layer {width:,} × {height:,} at {res:g} {frame.units}/pixel…")
    labels = np.asarray(material_map.label, dtype=np.int64)
    out = np.full((height, width), 255, np.uint8)
    xx = info.x0 + (np.arange(width) + 0.5) * res
    for r0 in range(0, height, 512):
        check(cancel_token)
        rows = np.arange(r0, min(r0 + 512, height))
        gx, gy = np.meshgrid(xx, info.y0 - (rows + 0.5) * res)
        gz = sample(gx.ravel(), gy.ravel())
        ok = np.flatnonzero(gz != NODATA)
        if len(ok) == 0:
            continue
        cloud = frame.to_cloud(np.c_[gx.ravel()[ok], gy.ravel()[ok], gz[ok]])
        site = mat.site_of_points(sites, cloud)
        lab = np.where(site >= 0, labels[np.maximum(site, 0)], -1)
        block = np.full(gx.size, 255, np.uint8)
        block[ok] = np.where((lab >= 0) & (lab < 255), lab, 255).astype(np.uint8)
        out[rows[0] : rows[-1] + 1] = block.reshape(len(rows), width)
    out_dir = result.out_dir
    path = out_dir / "materials.tif"
    write_georeferenced(
        path,
        _tiles_u8(out),
        out.shape,
        np.uint8,
        info.x0,
        info.y0,
        res,
        frame.epsg,
        255,
        georeference=info.georeferenced,
    )
    legend = [
        {"value": i, "name": m.name, "kind": m.kind, "color": [round(c * 255) for c in m.color]}
        for i, m in enumerate(material_map.materials)
    ]
    counts = (
        np.bincount(out[out != 255], minlength=len(legend))
        if (out != 255).any()
        else np.zeros(len(legend))
    )
    for item in legend:
        item["share"] = round(float(counts[item["value"]]) / max(int((out != 255).sum()), 1), 4)
    (out_dir / "materials.json").write_text(
        json.dumps(
            {
                "pixel": res,
                "x0": info.x0,
                "y0": info.y0,
                "width": width,
                "height": height,
                "nodata": 255,
                "units": frame.units,
                "legend": legend,
            },
            indent=1,
        )
    )
    palette = np.zeros((256, 4), np.uint8)
    for item in legend:
        palette[item["value"]] = [*item["color"], 255]
    step = max(1, int(np.ceil(max(out.shape) / PREVIEW_PX)))
    PILImage.fromarray(palette[out[::step, ::step]]).save(out_dir / "materials_preview.png")
    info.materials_file = path.name
    info.bytes = folder_bytes(out_dir)
    (out_dir / "ortho.json").write_text(json.dumps(asdict(info), indent=1))
    say(f"Materials layer: {len(legend)} materials, {100 * (out != 255).mean():.0f}% of the area")
    return path


def _tiles_u8(image: np.ndarray) -> Iterator[np.ndarray]:
    h, w = image.shape[:2]
    for r in range(0, h, TILE):
        for c in range(0, w, TILE):
            tile = np.full((TILE, TILE), 255, np.uint8)
            block = image[r : r + TILE, c : c + TILE]
            tile[: block.shape[0], : block.shape[1]] = block
            yield tile


# --------------------------------------------------------------- estimate


@dataclass
class OrthoEstimate:
    """What an orthomosaic will be, before building it."""

    width: int
    height: int
    resolution: float  # the one that will be used
    photo_pixel: float  # the photos' pixel on the surface (0 = unknown)
    coverage: float  # share of the image with something on it
    photos: int  # photos that see this side
    seconds: float
    bytes: int
    units: str
    quality: str  # a word
    note: str = ""

    @property
    def megapixels(self) -> float:
        return self.width * self.height / 1e6


def _bytes_per_pixel(fmt: str, jpeg_quality: int) -> tuple[float, float]:
    """Typical bytes per covered and per empty pixel of an orthophoto
    (measured on drone orthomosaics)."""
    if fmt == "PNG":
        return 1.2, 0.01
    if fmt == "JPEG":
        q = min(max(jpeg_quality, 10), 100) / 100
        bits = 0.8 + 3.2 * q**3 + (3.0 if q >= 0.99 else 0.0)
        return bits / 8, 0.005
    return 2.2, 0.01  # TIFF deflate, RGBA


@dataclass
class EstimateCamera:
    """An aligned photo for the estimate (cloud coordinates)."""

    centre: np.ndarray
    world_from_cam: np.ndarray  # 3x3, camera axes x right, y down, z forward
    width: int  # camera pixels
    height: int
    focal: float  # camera pixels
    scale: float = 1.0  # original photo pixels per camera pixel


def estimate_orthomosaic(
    points: np.ndarray,
    frame: MapFrame,
    cameras: list[EstimateCamera],
    settings: OrthoSettings,
    region: np.ndarray | None = None,
    surface_points: int = 0,
    material_voxel: float | None = None,
) -> OrthoEstimate:
    """Size, pixel, time and file size of an orthomosaic seen from the
    settings' view, from a sample of the surface (cloud coordinates: dense
    points, mesh vertices or tie points) and the cameras. The photo choice
    is played on a coarse grid as the build does it (per area the photo
    that sees it most face-on, closest, nearest its centre), so the pixel
    is the one the automatic resolution will pick. `frame` is the map
    frame. `surface_points`: points or vertices the surface is built from
    (its time)."""
    rows = settings.rows()
    vf = view_frame(frame, rows)
    top = vf is frame
    pts = np.asarray(points, dtype=np.float64)
    if settings.region and region is not None:
        pts = pts[inside_box(region, pts)]
    if len(pts) < 10:
        return OrthoEstimate(
            0,
            0,
            0.0,
            0.0,
            0.0,
            0,
            0.0,
            0,
            frame.units,
            "Nothing to see",
            "No surface inside: build the surface or widen the region",
        )
    plane = vf.to_plane(pts)
    (xmin, ymin, xmax, ymax), spacing = _dense_bounds(plane[:, :2])
    keep = (
        (plane[:, 0] >= xmin)
        & (plane[:, 0] <= xmax)
        & (plane[:, 1] >= ymin)
        & (plane[:, 1] <= ymax)
    )
    plane = plane[keep]
    span_x, span_y = max(xmax - xmin, 1e-9), max(ymax - ymin, 1e-9)
    # the surface as the build makes it: the DEM cell (coarsened to at
    # most ~1M cells), the points nearest the viewer on a side view, small
    # holes filled — filled areas are photographed too
    cell = max(_nice(spacing, nearest=True), float(np.sqrt(span_x * span_y / 1_000_000)))
    gw, gh = max(int(np.ceil(span_x / cell)), 1), max(int(np.ceil(span_y / cell)), 1)
    key = np.minimum(((ymax - plane[:, 1]) / cell).astype(int), gh - 1) * gw + np.minimum(
        ((plane[:, 0] - xmin) / cell).astype(int), gw - 1
    )
    heights = plane[:, 2]
    if not top:
        front = np.full(gw * gh, -np.inf)
        np.maximum.at(front, key, heights)
        near = heights >= front[key] - 3 * cell
        key, heights = key[near], heights[near]
    count = np.bincount(key, minlength=gw * gh)
    z = np.where(
        count > 0,
        np.bincount(key, weights=heights, minlength=gw * gh) / np.maximum(count, 1),
        NODATA,
    )
    if settings.surface != "Plane":
        z, valid = _fill(z.reshape(gh, gw), (count > 0).reshape(gh, gw), "Enabled")
        z, occupied = z.ravel(), valid.ravel()
    else:
        occupied = np.ones(gw * gh, bool)
        lower = np.sort(heights)[: max(len(heights) // 2, 1)]
        z = np.full(gw * gh, float(np.median(lower)))
    cells = np.flatnonzero(occupied)
    if len(cells) > 20_000:
        cells = np.random.default_rng(0).choice(cells, 20_000, replace=False)
    r, c = np.divmod(cells, gw)
    centres = np.c_[xmin + (c + 0.5) * cell, ymax - (r + 0.5) * cell, z[cells]]
    cloud = vf.to_cloud(centres)
    best = np.zeros(len(cells))
    best_pixel = np.zeros(len(cells))
    winner = np.full(len(cells), -1)
    for k, cam in enumerate(cameras):
        cam_plane = vf.to_plane(np.asarray(cam.centre, dtype=np.float64)[None])[0]
        ray = cam_plane - centres
        dist = np.linalg.norm(ray, axis=1)
        nadir = ray[:, 2] / np.maximum(dist, 1e-12)
        local = (cloud - np.asarray(cam.centre)) @ np.asarray(
            cam.world_from_cam
        )  # camera coordinates
        front = local[:, 2] > 1e-9
        u = cam.focal * local[:, 0] / np.where(front, local[:, 2], 1) + cam.width / 2
        v = cam.focal * local[:, 1] / np.where(front, local[:, 2], 1) + cam.height / 2
        seen = (
            front & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height) & (nadir > MIN_NADIR)
        )
        rr = np.hypot(u / cam.width - 0.5, v / cam.height - 0.5) / 0.7071
        score = np.where(seen, nadir**2 * (1 - 0.6 * rr**2) / np.maximum(dist, 1e-12), 0.0)
        better = score > best
        best[better] = score[better]
        best_pixel[better] = dist[better] / (cam.focal * cam.scale)
        winner[better] = k
    seen_share = float((best > 0).mean()) if len(best) else 0.0
    coverage = float(np.clip(occupied.mean() * seen_share, 0.0, 1.0))
    used = len(np.unique(winner[winner >= 0]))
    photo_pixel = float(np.median(best_pixel[best > 0])) if (best > 0).any() else 0.0
    if settings.resolution > 0:
        resolution = settings.resolution
    elif photo_pixel > 0:
        resolution = _nice(photo_pixel)
        while span_x * span_y / resolution**2 > AUTO_MAX_PIXELS:
            resolution = _nice(resolution * 1.01)
    else:
        resolution = _nice(max(span_x, span_y) / 4000)
    width, height = (
        max(int(np.ceil(span_x / resolution)), 1),
        max(int(np.ceil(span_y / resolution)), 1),
    )
    covered = width * height * coverage
    seconds = ortho_estimate_seconds(covered / 1e6, max(used, 1))
    if settings.surface in ("Mesh", "Dense cloud"):
        seconds += dem_estimate_seconds(surface_points) + (
            5.0 if settings.surface == "Mesh" else 0.0
        )
    per_covered, per_empty = _bytes_per_pixel(settings.format, settings.jpeg_quality)
    size = covered * per_covered + (width * height - covered) * per_empty
    note = ""
    if settings.materials and material_voxel:
        scale = float(np.cbrt(abs(np.linalg.det(frame.linear))))
        mres = max(resolution, material_voxel * scale / 2)
        mcells = min(span_x * span_y / mres**2, MATERIAL_CELLS_MAX)
        size += mcells * coverage * 0.15
        seconds += 2.0 + mcells * 1.5e-6
    if settings.format != "TIFF" and width * height > IMAGE_MAX_PIXELS:
        note = f"Too large for {settings.format}: choose TIFF or a coarser pixel"
    elif used == 0:
        note = "No photo sees this side (all more than 75° away or looking elsewhere): it will be empty"
    if photo_pixel <= 0:
        quality = "Unknown"
    else:
        ratio = resolution / photo_pixel
        quality = (
            "Full detail (the photos' own pixel)"
            if ratio <= 1.05
            else "High (slightly coarser than the photos)"
            if ratio <= 2.05
            else "Medium (details lost)"
            if ratio <= 4.05
            else "Low (overview)"
        )
        if ratio < 0.7:
            quality = "Finer than the photos: larger file, no extra detail"
    return OrthoEstimate(
        width,
        height,
        float(resolution),
        photo_pixel,
        coverage,
        used,
        float(seconds),
        int(size),
        frame.units,
        quality,
        note,
    )


def folder_bytes(folder: Path) -> int:
    return sum(f.stat().st_size for f in Path(folder).rglob("*") if f.is_file())


def write_georef_json(
    path: Path,
    frame: MapFrame,
    rows: np.ndarray,
    x0: float,
    y0: float,
    pixel: float,
    surface_dir: Path,
) -> None:
    """Where every pixel is in 3D, for any view: `pixel_to_crs` maps
    (column, row, depth, 1) — column/row from the image's top-left
    corner, depth the surface raster's value (surface/dem.tif, same
    axes) — to the base coordinate system (UTM with GPS, else the
    upright view frame); `crs_from_cloud` takes reconstruction points
    there too. `rows`: the view's axes in that system."""
    rows = orthonormal_rows(rows)
    to_base = rows.T  # base = rows.T @ view
    matrix = np.c_[
        to_base[:, 0] * pixel,
        -to_base[:, 1] * pixel,
        to_base[:, 2],
        to_base @ np.array([x0, y0, 0.0]),
    ]
    surface_dir = Path(surface_dir)
    info = (
        json.loads((surface_dir / "dem.json").read_text())
        if (surface_dir / "dem.json").is_file()
        else {}
    )
    data = {
        "crs": frame.crs_name.split("axes of ", 1)[-1],
        "epsg": frame.epsg,
        "units": frame.units,
        "view_axes_in_crs": {
            "right": rows[0].tolist(),
            "up": rows[1].tolist(),
            "toward_viewer": rows[2].tolist(),
        },
        "pixel": pixel,
        "x0": x0,
        "y0": y0,
        "pixel_to_crs": matrix.tolist(),
        "crs_from_cloud": np.c_[to_base @ frame.linear, to_base @ frame.offset].tolist(),
        "surface": "surface/dem.tif"
        if surface_dir.parent == path.parent
        else str(surface_dir / "dem.tif"),
        "surface_pixel": info.get("resolution"),
    }
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


def _colour_gains(photos, frame, pts, scores, say, cancel_token) -> np.ndarray:
    """One gain per photo and channel so overlapping photos agree:
    robust least squares on log colour differences between the two or
    three best photos of each area, sampled from small copies."""
    from PIL import Image as PILImage
    from scipy import sparse
    from scipy.sparse.linalg import lsqr

    say("Matching the photos' colours…")
    top = np.argsort(-scores, axis=0)[:3]  # (3, cells)
    top_score = np.take_along_axis(scores, top, axis=0)
    rng = np.random.default_rng(0)
    cells = np.flatnonzero(top_score[1] > 0)
    if len(cells) > 60_000:
        cells = rng.choice(cells, 60_000, replace=False)
    samples: dict[int, dict[int, np.ndarray]] = {}
    needed: dict[int, list[int]] = {}
    for rank in range(3):
        for c in cells[top_score[rank, cells] > 0]:
            needed.setdefault(int(top[rank, c]), []).append(int(c))
    for k, (lab, cs) in enumerate(needed.items()):
        check(cancel_token)
        photo = photos[lab]
        with PILImage.open(photo.path) as im:
            im.draft("RGB", (photo.width // 8, photo.height // 8))
            small = np.asarray(im.convert("RGB"), dtype=np.float32)
        f = small.shape[1] / photo.width
        cs_arr = np.array(cs)
        px, _ = _project(photo, frame, pts[cs_arr])
        c_ = np.clip((px[:, 0] * f).astype(int), 0, small.shape[1] - 1)
        r_ = np.clip((px[:, 1] * f).astype(int), 0, small.shape[0] - 1)
        samples[lab] = dict(zip(cs, small[r_, c_], strict=True))
    a_idx, b_idx, diffs = [], [], []
    for c in cells:
        labs = [int(top[r, c]) for r in range(3) if top_score[r, c] > 0]
        for i in range(len(labs)):
            for j in range(i + 1, len(labs)):
                ca, cb = samples[labs[i]].get(int(c)), samples[labs[j]].get(int(c))
                if (
                    ca is None
                    or cb is None
                    or ca.min() < 8
                    or cb.min() < 8
                    or ca.max() > 250
                    or cb.max() > 250
                ):
                    continue
                a_idx.append(labs[i])
                b_idx.append(labs[j])
                diffs.append(np.log(cb) - np.log(ca))
    gains = np.ones((len(photos), 3), np.float32)
    if len(diffs) < 50:
        return gains
    diffs = np.array(diffs)
    m = len(diffs)
    n = len(photos)
    for ch in range(3):
        # log g_a - log g_b = log c_b - log c_a ; plus a weak pull to 0.
        a = sparse.coo_matrix(
            (
                np.r_[np.ones(m), -np.ones(m), np.full(n, 0.1)],
                (
                    np.r_[np.arange(m), np.arange(m), m + np.arange(n)],
                    np.r_[a_idx, b_idx, np.arange(n)],
                ),
            ),
            shape=(m + n, n),
        ).tocsr()
        rhs = np.r_[diffs[:, ch], np.zeros(n)]
        sol = lsqr(a, rhs)[0]
        resid = np.abs(a[:m] @ sol - diffs[:, ch])
        keep = np.r_[resid < max(3 * np.median(resid), 0.02), np.ones(n, bool)]
        sol = lsqr(a[keep], rhs[keep])[0]
        gains[:, ch] = np.exp(np.clip(sol - np.median(sol), -0.7, 0.7))
    return gains


# ------------------------------------------------------------------- export


def export_raster(source: Path, target_dir: Path, name: str) -> list[Path]:
    """Copy a raster with its world file and .prj under a new name."""
    import shutil

    target_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for suffix in (source.suffix, ".tfw", ".pgw", ".jgw", ".prj"):
        src = source.with_suffix(suffix)
        if src.is_file():
            dst = target_dir / f"{name}{suffix}"
            shutil.copy2(src, dst)
            out.append(dst)
    return out


def export_orthomosaic(out_dir: Path, target_dir: Path, name: str) -> list[Path]:
    """The orthomosaic image (with its world file / .prj), its georef.json
    and its materials layer and legend, under a new name."""
    import shutil

    out_dir = Path(out_dir)
    info = load_ortho_info(out_dir)
    written = export_raster(out_dir / info.file, target_dir, name)
    if info.materials_file:
        written += export_raster(out_dir / info.materials_file, target_dir, f"{name}_materials")
    for extra, suffix in (("georef.json", "_georef.json"), ("materials.json", "_materials.json")):
        if (out_dir / extra).is_file():
            shutil.copy2(out_dir / extra, target_dir / f"{name}{suffix}")
            written.append(target_dir / f"{name}{suffix}")
    return written
