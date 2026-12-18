"""Interactive ADCIRC mesh viewer for locating nodes, elements and boundary segments.

Everything is drawn in ADCIRC numbering (1-based nodes, elements, and boundary
segments) on top of a web-map basemap, with optional bathymetry shading.

Notebook usage (needs an interactive backend, e.g. ``pip install ipympl``)::

    %matplotlib widget
    import mesh_viewer
    v = mesh_viewer.MeshViewer('../../meshes/120m_cut/fort.14')   # or an ADCIRCMesh object
    v.goto(-97.15, 25.96, width_km=10)                            # Rio Grande mouth
    # ... edit mesh_modified's boundaries, then redraw without rebuilding the spatial index:
    v.sync(mesh_modified)
    v.selected_nodes                                              # node numbers you clicked
    v.describe_boundaries()                                       # DataFrame of all segments

Script usage::

    python mesh_viewer.py ../../meshes/120m_v2/fort.14 --basemap esri_imagery

Mouse / widgets
    left click          pick the nearest node and the containing element (info panel);
                        picked nodes accumulate in ``v.selected_nodes``
    left drag           pan the map
    scroll wheel        zoom about the cursor
    toolbar pan / zoom  as usual (clicks are ignored while a toolbar tool is active)
    layer checkboxes    basemap, bathymetry, mesh edges, boundaries, labels
    "Go to" box         ``n 1428845`` node, ``e 120`` element, ``o 1`` open boundary,
                        ``l 12`` land boundary, ``-97.3 25.4 [width_km]`` lon/lat

Labels (node / element / segment numbers) only appear once few enough are in view
(see ``max_labels``); zoom in to see them.

Input is a standard-format fort.14 (triangles, sequential numbering) with geographic
coordinates (lon, lat in degrees). Internally everything is drawn in Web Mercator so
that web tiles line up exactly.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import threading
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.tri
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.ticker import FuncFormatter, Locator, MaxNLocator
from matplotlib.widgets import Button, CheckButtons, Slider, TextBox

__all__ = ['MeshViewer', 'MeshData', 'read_fort14', 'view_mesh']

DEFAULT_CACHE = Path.home() / '.cache' / 'mesh_viewer'

# --------------------------------------------------------------------------------------
# Web Mercator helpers
# --------------------------------------------------------------------------------------
R_EARTH = 6378137.0
ORIGIN = np.pi * R_EARTH  # half-width of the Web Mercator world square (m)


def lonlat_to_merc(lon, lat):
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    return (np.radians(lon) * R_EARTH,
            np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) * R_EARTH)


def merc_to_lonlat(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return (np.degrees(x / R_EARTH),
            np.degrees(2 * np.arctan(np.exp(y / R_EARTH)) - np.pi / 2))


# --------------------------------------------------------------------------------------
# Mesh container + fort.14 reader
# --------------------------------------------------------------------------------------
@dataclass
class Boundary:
    kind: str            # 'open' or 'land'
    number: int          # 1-based index within its kind (ADCIRC ordering)
    ibtype: int
    nodes: np.ndarray    # 0-based node indices, in file order

    @property
    def tag(self) -> str:
        return ('O' if self.kind == 'open' else 'L') + str(self.number)


@dataclass
class MeshData:
    agrid: str
    lon: np.ndarray      # (NP,)
    lat: np.ndarray      # (NP,)
    dp: np.ndarray       # (NP,)  ADCIRC depth, positive down
    tri: np.ndarray      # (NE, 3) int32, 0-based node indices
    boundaries: list     # open boundaries first, then land boundaries, in file order

    @property
    def np_(self): return len(self.lon)

    @property
    def ne(self): return len(self.tri)


def _parse_boundaries(lines: list) -> list:
    """Parse everything after the element table of a standard fort.14.

    One record per line, ``!`` starts a comment. Open-boundary headers are ``NVDLL``
    (an ``IBTYPEE`` after it is accepted, and defaults to 0 when absent); land headers
    are ``NVELL IBTYPE``. Boundary node lines start with the node number; barrier types
    carry extra columns, which are ignored here.
    """
    pos = 0

    def record():
        nonlocal pos
        while pos < len(lines):
            tok = lines[pos].split('!')[0].split()
            pos += 1
            if tok:
                return tok
        raise ValueError('Unexpected end of fort.14 while reading boundaries')

    def nodes_of(n):
        return np.fromiter((int(record()[0]) - 1 for _ in range(n)), dtype=np.int64, count=n)

    out = []
    nope = int(record()[0])
    int(record()[0])                                  # NETA, not needed
    for k in range(nope):
        t = record()
        n, ib = int(t[0]), (int(t[1]) if len(t) > 1 else 0)
        out.append(Boundary('open', k + 1, ib, nodes_of(n)))
    nbou = int(record()[0])
    int(record()[0])                                  # NVEL, not needed
    for k in range(nbou):
        t = record()
        n, ib = int(t[0]), int(t[1])
        out.append(Boundary('land', k + 1, ib, nodes_of(n)))
    return out


def _cache_path(path: Path, cache_dir: Path) -> Path:
    st = path.stat()
    key = hashlib.sha1(f'{path.resolve()}|{st.st_size}|{st.st_mtime_ns}'.encode()).hexdigest()[:16]
    return cache_dir / f'{path.parent.name}_{path.stem}_{key}.npz'


def read_fort14(path, cache_dir=DEFAULT_CACHE, use_cache=True, verbose=True) -> MeshData:
    """Parse a standard ADCIRC fort.14 (triangles only). Parsed arrays are cached as .npz."""
    import pandas as pd

    path = Path(path)
    cache_dir = Path(cache_dir)
    cp = _cache_path(path, cache_dir)
    if use_cache and cp.exists():
        z = np.load(cp, allow_pickle=False)
        offs, bn = z['b_offsets'], z['b_nodes']
        bnds, counters = [], {'open': 0, 'land': 0}
        for i in range(len(offs) - 1):
            kind = 'open' if z['b_kind'][i] == 0 else 'land'
            counters[kind] += 1
            bnds.append(Boundary(kind, counters[kind], int(z['b_ibtype'][i]), bn[offs[i]:offs[i + 1]]))
        if verbose:
            print(f'[mesh_viewer] loaded cached parse of {path.name}')
        return MeshData(str(z['agrid']), z['lon'], z['lat'], z['dp'], z['tri'], bnds)

    if verbose:
        print(f'[mesh_viewer] parsing {path} (first time only; result is cached)')
    with open(path) as f:
        agrid = f.readline().strip()
        head = f.readline().split('!')[0].split()
        ne, npts = int(head[0]), int(head[1])
        for _ in itertools.islice(f, npts + ne):
            pass
        tail = f.read().splitlines()

    nodes = pd.read_csv(path, sep=r'\s+', header=None, skiprows=2, nrows=npts,
                        usecols=[0, 1, 2, 3], dtype={0: np.int64, 1: np.float64, 2: np.float64, 3: np.float64})
    elems = pd.read_csv(path, sep=r'\s+', header=None, skiprows=2 + npts, nrows=ne,
                        usecols=[0, 1, 2, 3, 4], dtype=np.int64)
    jn = nodes.iloc[:, 0].to_numpy()
    je = elems.iloc[:, 0].to_numpy()
    if not np.array_equal(jn, np.arange(1, npts + 1)) or not np.array_equal(je, np.arange(1, ne + 1)):
        raise ValueError('Node/element numbers are not sequential 1..N; this viewer assumes they are.')
    if not np.all(elems.iloc[:, 1].to_numpy() == 3):
        raise ValueError('Only triangular elements (NHY=3) are supported.')
    lon = nodes.iloc[:, 1].to_numpy()
    lat = nodes.iloc[:, 2].to_numpy()
    dp = nodes.iloc[:, 3].to_numpy()
    tri = (elems.iloc[:, 2:5].to_numpy() - 1).astype(np.int32)
    bnds = _parse_boundaries(tail)

    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        offs = np.concatenate([[0], np.cumsum([len(b.nodes) for b in bnds])]).astype(np.int64)
        np.savez(cp, agrid=agrid, lon=lon, lat=lat, dp=dp, tri=tri,
                 b_kind=np.array([0 if b.kind == 'open' else 1 for b in bnds], dtype=np.int8),
                 b_ibtype=np.array([b.ibtype for b in bnds], dtype=np.int32),
                 b_offsets=offs,
                 b_nodes=np.concatenate([b.nodes for b in bnds]) if bnds else np.zeros(0, np.int64))
    return MeshData(agrid, lon, lat, dp, tri, bnds)


def mesh_from_adcirc_mesh(m) -> MeshData:
    """Duck-typed adapter for an adcircxtools ``ADCIRCMesh`` (attribute names follow fort.14).

    Reads X, Y, DP, NM (1-based), NOPE, IBTYPEE, NBDV, NBOU, IBTYPE, NBVV, AGRID.
    """
    nm = np.asarray(m.NM)
    tri = (nm - 1 if nm.min() >= 1 else nm).astype(np.int32)

    def ids(a):
        a = np.asarray(a)
        if a.ndim > 1:      # barrier-type segments carry extra columns; node id is first
            a = a[:, 0]
        return a.astype(np.int64) - 1

    bnds = []
    for k in range(int(m.NOPE)):
        bnds.append(Boundary('open', k + 1, int(m.IBTYPEE[k]), ids(m.NBDV[k])))
    for k in range(int(m.NBOU)):
        bnds.append(Boundary('land', k + 1, int(m.IBTYPE[k]), ids(m.NBVV[k])))
    return MeshData(str(getattr(m, 'AGRID', 'mesh')), np.asarray(m.X, float), np.asarray(m.Y, float),
                    np.asarray(m.DP, float), tri, bnds)


def _as_meshdata(mesh, **kw) -> MeshData:
    if isinstance(mesh, MeshData):
        return mesh
    if isinstance(mesh, (str, Path)):
        return read_fort14(mesh, **kw)
    return mesh_from_adcirc_mesh(mesh)


# --------------------------------------------------------------------------------------
# Web tile basemap
# --------------------------------------------------------------------------------------
TILE_PROVIDERS = {
    'osm': ('https://tile.openstreetmap.org/{z}/{x}/{y}.png', '© OpenStreetMap contributors', 19),
    'carto_light': ('https://basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png',
                    '© OpenStreetMap contributors © CARTO', 19),
    'esri_imagery': ('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
                     'Imagery © Esri, Maxar, Earthstar Geographics', 18),
    'esri_topo': ('https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}',
                  'Map © Esri, USGS, NOAA', 18),
}
_USER_AGENT = 'mesh-viewer/1.0 (python; local research tool)'


class TileSource:
    def __init__(self, name: str, cache_dir: Path, max_workers: int = 8):
        if name not in TILE_PROVIDERS:
            raise ValueError(f'Unknown basemap {name!r}; choose from {sorted(TILE_PROVIDERS)}')
        self.name = name
        self.url, self.attribution, self.max_zoom = TILE_PROVIDERS[name]
        self.cache = Path(cache_dir) / 'tiles' / name
        self.pool = ThreadPoolExecutor(max_workers=max_workers)
        self.n_failed = 0
        self._warned = False

    def _fetch(self, z, x, y):
        from PIL import Image
        p = self.cache / str(z) / str(x) / f'{y}.img'
        data = None
        if p.exists():
            data = p.read_bytes()
        else:
            try:
                import requests
                r = requests.get(self.url.format(z=z, x=x, y=y), headers={'User-Agent': _USER_AGENT}, timeout=10)
                r.raise_for_status()
                data = r.content
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
            except Exception as e:  # offline, blocked, rate-limited ...
                self.n_failed += 1
                if not self._warned:
                    self._warned = True
                    warnings.warn(f'Basemap tile fetch failed ({type(e).__name__}: {e}); '
                                  f'missing tiles are left blank.')
                return None
        try:
            return np.asarray(Image.open(io.BytesIO(data)).convert('RGB'))
        except Exception:
            return None

    def ideal_zoom(self, mpp):
        """Tile zoom whose pixels best match the screen (mpp = Mercator metres per screen pixel)."""
        return int(np.clip(round(np.log2(2 * ORIGIN / 256 / mpp)), 0, self.max_zoom))

    def mosaic(self, x0, x1, y0, y1, width_px, max_tiles=48):
        """Return (image, extent, key) covering the view."""
        z = self.ideal_zoom((x1 - x0) / max(width_px, 1))
        while True:
            size = 2 * ORIGIN / 2 ** z
            ix0 = int(np.clip(np.floor((x0 + ORIGIN) / size), 0, 2 ** z - 1))
            ix1 = int(np.clip(np.floor((x1 + ORIGIN) / size), 0, 2 ** z - 1))
            iy0 = int(np.clip(np.floor((ORIGIN - y1) / size), 0, 2 ** z - 1))
            iy1 = int(np.clip(np.floor((ORIGIN - y0) / size), 0, 2 ** z - 1))
            if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) <= max_tiles or z == 0:
                break
            z -= 1
        key = (z, ix0, ix1, iy0, iy1)
        coords = [(ix, iy) for iy in range(iy0, iy1 + 1) for ix in range(ix0, ix1 + 1)]
        tiles = list(self.pool.map(lambda c: self._fetch(z, c[0], c[1]), coords))
        img = np.full(((iy1 - iy0 + 1) * 256, (ix1 - ix0 + 1) * 256, 3), 235, dtype=np.uint8)
        for (ix, iy), t in zip(coords, tiles):
            if t is not None:
                img[(iy - iy0) * 256:(iy - iy0 + 1) * 256, (ix - ix0) * 256:(ix - ix0 + 1) * 256] = t
        extent = (ix0 * size - ORIGIN, (ix1 + 1) * size - ORIGIN,
                  ORIGIN - (iy1 + 1) * size, ORIGIN - iy0 * size)
        return img, extent, key


# --------------------------------------------------------------------------------------
# Axis ticks in degrees on a Mercator axes
# --------------------------------------------------------------------------------------
class _DegreeLocator(Locator):
    def __init__(self, axis):
        self._axis = axis
        self._loc = MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10])

    def __call__(self):
        return self.tick_values(*self.axis.get_view_interval())

    def tick_values(self, vmin, vmax):
        if self._axis == 'x':
            lo, hi = merc_to_lonlat([vmin, vmax], [0, 0])[0]
            t = self._loc.tick_values(lo, hi)
            return lonlat_to_merc(t, np.zeros_like(t))[0]
        lo, hi = merc_to_lonlat([0, 0], [vmin, vmax])[1]
        t = self._loc.tick_values(lo, hi)
        return lonlat_to_merc(np.zeros_like(t), t)[1]


# --------------------------------------------------------------------------------------
# Viewer
# --------------------------------------------------------------------------------------
LAYERS = ['Basemap', 'Bathymetry', 'Mesh edges', 'Boundaries', 'Segment labels',
          'Node #', 'Boundary node #', 'Element #']
DEFAULT_LAYERS = {'Basemap': True, 'Bathymetry': False, 'Mesh edges': True, 'Boundaries': True,
                  'Segment labels': True, 'Node #': True, 'Boundary node #': True, 'Element #': False}

# land-boundary IBTYPE -> color; 2/12/22/32/52 are the specified-flux types used for rivers
_LAND_COLORS = {0: '#d95f02', 1: '#5e3c99', 2: '#00a651', 10: '#d95f02', 11: '#5e3c99', 12: '#00a651',
                20: '#d95f02', 21: '#5e3c99', 22: '#00a651', 52: '#00a651', 3: '#e7298a', 13: '#e7298a',
                23: '#e7298a', 4: '#a6761d', 24: '#a6761d', 5: '#666666', 25: '#666666'}
_OPEN_COLOR = '#0057e7'
_halo = [pe.withStroke(linewidth=2.2, foreground='white')]


def _seg_color(b: Boundary) -> str:
    return _OPEN_COLOR if b.kind == 'open' else _LAND_COLORS.get(b.ibtype, '#444444')


class MeshViewer:
    """Interactive viewer. See the module docstring."""

    def __init__(self, mesh, basemap='osm', extent=None, layers=None, cmap=None, clim=(-30.0, 30.0),
                 bathy_alpha=0.75, max_labels=400, max_edge_elements=120_000, max_tripcolor_elements=150_000,
                 mesh_color='#202020', scroll_zoom=1.1, figsize=(14, 8.5), cache_dir=DEFAULT_CACHE, interactive=True):
        """
        Parameters
        ----------
        mesh : path to fort.14, an adcircxtools ``ADCIRCMesh``-like object, or ``MeshData``
        basemap : 'osm', 'carto_light', 'esri_imagery', 'esri_topo' or None
        extent : (lon_min, lon_max, lat_min, lat_max); default is the whole mesh
        layers : dict overriding DEFAULT_LAYERS (keys in LAYERS)
        cmap, clim : bathymetry colormap / limits (DP, positive down). Default mimics the notebook's
            ``cmocean.cm.topo.reversed()`` with clim (-30, 30) when cmocean is installed.
        max_labels : max node / element / segment labels drawn at once
        max_edge_elements : mesh edges are only drawn when fewer elements are in view
        scroll_zoom : zoom factor per wheel step (1.1 = 10 %); closer to 1 is gentler. Also settable as
            ``v.scroll_zoom`` at any time.
        max_tripcolor_elements : above this many in-view elements, bathymetry is drawn as a raster
        """
        self.cache_dir = Path(cache_dir)
        self.max_labels = max_labels
        self.max_edge_elements = max_edge_elements
        self.max_tripcolor_elements = max_tripcolor_elements
        self.mesh_color = mesh_color
        self.scroll_zoom = scroll_zoom
        self.layers = dict(DEFAULT_LAYERS, **(layers or {}))
        if basemap is None:
            self.layers['Basemap'] = False
        self.tiles = TileSource(basemap, self.cache_dir) if basemap else None
        self.bathy_alpha = bathy_alpha
        self.norm = matplotlib.colors.Normalize(*clim)
        if cmap is None:
            try:
                import cmocean
                cmap = cmocean.cm.topo.reversed()
            except Exception:
                cmap = 'terrain_r'
        self.cmap = matplotlib.colormaps[cmap].copy() if isinstance(cmap, str) else cmap.copy()
        self.cmap.set_bad((0, 0, 0, 0))

        self._busy = False
        self._dyn = []                  # artists rebuilt on every refresh
        self._static = []               # boundary artists
        self._pick_artists = []
        self._tile_key = None
        self._tile_im = None
        self._tile_cover = None
        self._tile_zi = None
        self._last_state = None
        self._drag = None
        self._dragging = False
        self._drag_t = 0.0
        self._last_nvis = 0
        self._timer = None
        self._selected = []             # ADCIRC node numbers, in click order
        self._ready = threading.Event()
        self.last_pick = None

        self._set_mesh(_as_meshdata(mesh, cache_dir=self.cache_dir))
        self._build_figure(figsize)
        if extent is None:
            extent = (self.mesh.lon.min(), self.mesh.lon.max(), self.mesh.lat.min(), self.mesh.lat.max())
        self.set_extent(*extent)
        if interactive and 'inline' in matplotlib.get_backend().lower():
            warnings.warn("The inline backend gives a static image. In a notebook run `%matplotlib widget` "
                          "(needs ipympl) or `%matplotlib qt` / `%matplotlib osx` first.")

    # ------------------------------------------------------------------ mesh data
    def _set_mesh(self, mesh: MeshData):
        old = getattr(self, 'mesh', None)
        same_geom = (old is not None and old.np_ == mesh.np_ and old.ne == mesh.ne
                     and np.array_equal(old.lon, mesh.lon) and np.array_equal(old.lat, mesh.lat)
                     and np.array_equal(old.tri, mesh.tri))
        self.mesh = mesh
        self.dp = np.asarray(mesh.dp, float)
        if not same_geom:
            self._ready.clear()
            self.mx, self.my = lonlat_to_merc(mesh.lon, mesh.lat)
            self.tri = np.ascontiguousarray(mesh.tri, dtype=np.int32)
            tx, ty = self.mx[self.tri], self.my[self.tri]
            self._ebox = (tx.min(1), tx.max(1), ty.min(1), ty.max(1))
            del tx, ty
            threading.Thread(target=self._build_lookups, daemon=True).start()
        self._index_boundaries()

    def _build_lookups(self):
        from scipy.spatial import cKDTree
        n = len(self.mx)
        self._tree = cKDTree(np.column_stack((self.mx, self.my)), balanced_tree=False, compact_nodes=False)
        # node -> incident elements (CSR)
        flat = self.tri.ravel()
        self._csr_order = np.argsort(flat, kind='stable')
        self._csr_start = np.concatenate([[0], np.cumsum(np.bincount(flat, minlength=n))])
        # longest incident edge per node: how far a node's value may be extended in raster mode
        hmax = np.zeros(n)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            ia, ib = self.tri[:, a], self.tri[:, b]
            L = np.hypot(self.mx[ia] - self.mx[ib], self.my[ia] - self.my[ib])
            np.maximum.at(hmax, ia, L)
            np.maximum.at(hmax, ib, L)
        self._hmax = hmax
        self._ready.set()

    def _wait_ready(self):
        if not self._ready.is_set():
            print('[mesh_viewer] building spatial index ...')
            self._ready.wait()

    def _index_boundaries(self):
        bnds = self.mesh.boundaries
        self.boundaries = bnds
        n_open = sum(b.kind == 'open' for b in bnds)
        self._open = bnds[:n_open]
        self._land = bnds[n_open:]
        if bnds:
            nodes = np.concatenate([b.nodes for b in bnds])
            seg = np.concatenate([np.full(len(b.nodes), i) for i, b in enumerate(bnds)])
            pos = np.concatenate([np.arange(len(b.nodes)) for b in bnds])
            o = np.argsort(nodes, kind='stable')
            self._bn_nodes, self._bn_seg, self._bn_pos = nodes[o], seg[o], pos[o]
            self._bnodes = np.unique(nodes)
            bb = []
            for b in bnds:
                x, y = self.mx[b.nodes], self.my[b.nodes]
                bb.append((x.min(), x.max(), y.min(), y.max()))
            self._seg_bbox = np.array(bb)
        else:
            self._bn_nodes = self._bn_seg = self._bn_pos = np.zeros(0, int)
            self._bnodes = np.zeros(0, int)
            self._seg_bbox = np.zeros((0, 4))

    def describe_boundaries(self):
        """DataFrame listing every boundary segment (ADCIRC numbering, 1-based nodes)."""
        import pandas as pd
        rows = []
        for b in self.boundaries:
            f, l = b.nodes[0], b.nodes[-1]
            rows.append(dict(segment=b.tag, kind=b.kind, number=b.number, ibtype=b.ibtype, n_nodes=len(b.nodes),
                             first_node=f + 1, first_lon=self.mesh.lon[f], first_lat=self.mesh.lat[f],
                             last_node=l + 1, last_lon=self.mesh.lon[l], last_lat=self.mesh.lat[l]))
        return pd.DataFrame(rows)

    def sync(self, mesh):
        """Replace the mesh (e.g. after editing ``mesh_modified`` boundaries) and redraw.

        The spatial index is only rebuilt if node coordinates or connectivity changed.
        """
        self._set_mesh(_as_meshdata(mesh, cache_dir=self.cache_dir))
        self._build_boundary_artists()
        self.refresh(force=True)

    # ------------------------------------------------------------------ figure
    def _build_figure(self, figsize):
        self.fig = fig = plt.figure(figsize=figsize)
        slot = (0.275, 0.06, 0.715, 0.90)
        self._slot_aspect = (slot[3] * figsize[1]) / (slot[2] * figsize[0])
        self.ax = ax = fig.add_axes(slot)
        ax.set_aspect('equal', adjustable='box')
        ax.set_autoscale_on(False)
        ax.xaxis.set_major_locator(_DegreeLocator('x'))
        ax.yaxis.set_major_locator(_DegreeLocator('y'))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{round(float(merc_to_lonlat(v, 0)[0]), 6):g}°'))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{round(float(merc_to_lonlat(0, v)[1]), 6):g}°'))
        ax.tick_params(labelsize=8)
        ax.grid(True, color='0.5', alpha=0.25, lw=0.5)
        ax.format_coord = self._format_coord
        self._attrib = ax.text(0.995, 0.005, self.tiles.attribution if self.tiles else '', transform=ax.transAxes,
                               ha='right', va='bottom', fontsize=6.5, color='0.15', zorder=20,
                               bbox=dict(fc='white', ec='none', alpha=0.7, pad=1.2))

        # ---- controls
        cax = fig.add_axes([0.01, 0.62, 0.20, 0.34])
        cax.set_title('Layers', fontsize=9, loc='left')
        self._checks = CheckButtons(cax, LAYERS, [self.layers[k] for k in LAYERS])
        self._checks.on_clicked(self._on_layer)
        for lab in self._checks.labels:
            lab.set_fontsize(8.5)

        self._alpha_slider = Slider(fig.add_axes([0.05, 0.575, 0.15, 0.022]), 'α ', 0, 1, valinit=self.bathy_alpha)
        self._alpha_slider.label.set_fontsize(8)
        self._alpha_slider.valtext.set_fontsize(7)
        self._alpha_slider.on_changed(self._on_alpha)

        bax = fig.add_axes([0.03, 0.505, 0.17, 0.016])
        sm = matplotlib.cm.ScalarMappable(self.norm, self.cmap)
        cb = fig.colorbar(sm, cax=bax, orientation='horizontal')
        cb.ax.tick_params(labelsize=7)
        cb.set_label('DP [m], positive down', fontsize=7)

        self._goto_box = TextBox(fig.add_axes([0.07, 0.43, 0.14, 0.035]), 'Go to ', initial='',
                                 textalignment='left')
        self._goto_box.label.set_fontsize(8)
        self._goto_box.on_submit(self._on_goto)
        fig.text(0.01, 0.405, 'n 123 | e 123 | o 1 | l 12 | lon lat [km]', fontsize=6.5, color='0.35')

        self._btn_clear = Button(fig.add_axes([0.01, 0.35, 0.095, 0.035]), 'Clear picks')
        self._btn_clear.label.set_fontsize(8)
        self._btn_clear.on_clicked(lambda _e: self.clear_selection())
        self._btn_home = Button(fig.add_axes([0.115, 0.35, 0.095, 0.035]), 'Full extent')
        self._btn_home.label.set_fontsize(8)
        self._btn_home.on_clicked(lambda _e: self.set_extent(self.mesh.lon.min(), self.mesh.lon.max(),
                                                             self.mesh.lat.min(), self.mesh.lat.max()))

        iax = fig.add_axes([0.01, 0.01, 0.21, 0.32])
        iax.set_axis_off()
        self._info = iax.text(0, 1, 'Click the map to pick a node / element.', va='top', ha='left', fontsize=7.5,
                              family='monospace', transform=iax.transAxes)

        self._build_boundary_artists()

        # ---- events
        ax.callbacks.connect('xlim_changed', lambda _a: self._schedule())
        ax.callbacks.connect('ylim_changed', lambda _a: self._schedule())
        # ipympl: stop the wheel from also scrolling the notebook page while over the canvas
        if hasattr(fig.canvas, 'capture_scroll'):
            fig.canvas.capture_scroll = True
        fig.canvas.mpl_connect('button_press_event', self._on_press)
        fig.canvas.mpl_connect('motion_notify_event', self._on_motion)
        fig.canvas.mpl_connect('button_release_event', self._on_release)
        fig.canvas.mpl_connect('scroll_event', self._on_scroll)
        fig.canvas.mpl_connect('resize_event', lambda _e: self._schedule())
        try:
            self._timer = fig.canvas.new_timer(interval=120)
            self._timer.single_shot = True
            self._timer.add_callback(self.refresh)
        except Exception:
            self._timer = None

    def _build_boundary_artists(self):
        for a in self._static:
            a.remove()
        self._static = []
        by_color = {}
        starts, ends, scol = [], [], []
        for b in self.boundaries:
            xy = np.column_stack((self.mx[b.nodes], self.my[b.nodes]))
            c = _seg_color(b)
            by_color.setdefault(c, []).append(xy)
            starts.append(xy[0]); ends.append(xy[-1]); scol.append(c)
        for c, segs in by_color.items():
            lc = LineCollection(segs, colors=c, linewidths=2.4, zorder=3, capstyle='round')
            self.ax.add_collection(lc, autolim=False)
            self._static.append(lc)
        if starts:
            s = self.ax.scatter(*np.array(starts).T, s=24, c=scol, marker='o', edgecolors='k', linewidths=0.8, zorder=4)
            e = self.ax.scatter(*np.array(ends).T, s=24, c=scol, marker='s', edgecolors='k', linewidths=0.8, zorder=4)
            self._static += [s, e]
        # legend (only types present)
        handles = []
        if self._open:
            handles.append(Line2D([], [], color=_OPEN_COLOR, lw=3, label='open (elevation)'))
        for ib in sorted({b.ibtype for b in self._land}):
            handles.append(Line2D([], [], color=_LAND_COLORS.get(ib, '#444444'), lw=3, label=f'land IBTYPE {ib}'))
        handles.append(Line2D([], [], marker='o', ls='', mfc='w', mec='k', label='segment start'))
        handles.append(Line2D([], [], marker='s', ls='', mfc='w', mec='k', label='segment end'))
        if getattr(self, '_legend', None) is not None:
            self._legend.remove()
        self._legend = self.ax.legend(handles=handles, loc='upper right', fontsize=7, framealpha=0.85)
        self._legend.set_zorder(20)
        self._apply_static_visibility()

    def _apply_static_visibility(self):
        for a in self._static:
            a.set_visible(self.layers['Boundaries'])
        if getattr(self, '_legend', None) is not None:
            self._legend.set_visible(self.layers['Boundaries'])

    # ------------------------------------------------------------------ view control
    def set_extent(self, lon_min, lon_max, lat_min, lat_max, pad=0.03):
        """Zoom to a lon/lat box (padded; the aspect ratio of the axes is respected)."""
        x0, x1 = lonlat_to_merc([lon_min, lon_max], [0, 0])[0]
        y0, y1 = lonlat_to_merc([0, 0], [lat_min, lat_max])[1]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        hw = max((x1 - x0) / 2, 1.0) * (1 + pad)
        hh = max((y1 - y0) / 2, 1.0) * (1 + pad)
        a = self._slot_aspect
        if hh / hw < a:
            hh = hw * a
        else:
            hw = hh / a
        self.ax.set_xlim(cx - hw, cx + hw)
        self.ax.set_ylim(cy - hh, cy + hh)
        self.refresh(force=True)

    def goto(self, lon, lat, width_km=5.0):
        """Center on (lon, lat) with the given ground width."""
        w = width_km * 1000 / np.cos(np.radians(lat))   # Mercator metres
        cx, cy = lonlat_to_merc(lon, lat)
        hw, hh = w / 2, w / 2 * self._slot_aspect
        self.ax.set_xlim(cx - hw, cx + hw)
        self.ax.set_ylim(cy - hh, cy + hh)
        self.refresh(force=True)

    def goto_node(self, node, width_km=3.0, pick=True):
        """Center on an ADCIRC node number (1-based)."""
        i = int(node) - 1
        self.goto(self.mesh.lon[i], self.mesh.lat[i], width_km)
        if pick:
            self._pick_node(i, add=False)

    def goto_element(self, elem, width_km=3.0):
        """Center on an ADCIRC element number (1-based)."""
        t = self.tri[int(elem) - 1]
        self.goto(self.mesh.lon[t].mean(), self.mesh.lat[t].mean(), width_km)
        self._show_info(None, int(elem) - 1)

    def goto_segment(self, kind, number):
        """Zoom to boundary segment: kind 'open' or 'land', number 1-based as in ADCIRC."""
        b = next((b for b in self.boundaries if b.kind == kind and b.number == number), None)
        if b is None:
            raise ValueError(f'No {kind} boundary {number}')
        self.set_extent(self.mesh.lon[b.nodes].min(), self.mesh.lon[b.nodes].max(),
                        self.mesh.lat[b.nodes].min(), self.mesh.lat[b.nodes].max(), pad=0.25)
        self._set_info_text(self._segment_text(self.boundaries.index(b)))

    def _view(self):
        self.ax.apply_aspect()
        x0, x1 = sorted(self.ax.get_xlim())
        y0, y1 = sorted(self.ax.get_ylim())
        return x0, x1, y0, y1

    def _on_scroll(self, ev):
        if ev.inaxes is not self.ax or ev.xdata is None:
            return
        # exponential in the (clamped) wheel step, so trackpads with many small steps stay smooth
        f = self.scroll_zoom ** -float(np.clip(ev.step, -3, 3))
        x0, x1, y0, y1 = self._view()
        self.ax.set_xlim(ev.xdata - (ev.xdata - x0) * f, ev.xdata + (x1 - ev.xdata) * f)
        self.ax.set_ylim(ev.ydata - (ev.ydata - y0) * f, ev.ydata + (y1 - ev.ydata) * f)
        self.fig.canvas.draw_idle()

    def _on_layer(self, label):
        self.layers[label] = not self.layers[label]
        self._apply_static_visibility()
        self.refresh(force=True)

    def _on_alpha(self, val):
        self.bathy_alpha = float(val)
        self.refresh(force=True)

    def _schedule(self):
        if self._dragging and time.monotonic() - self._drag_t > 1.0:   # release event was lost
            self._dragging, self._drag = False, None
        if self._busy or self._dragging:
            return
        if self._timer is None:
            self.refresh()
        else:
            self._timer.stop()
            self._timer.start()

    # ------------------------------------------------------------------ drawing
    def refresh(self, force=False):
        """Redraw the view-dependent layers. Called automatically after pan / zoom."""
        if self._busy:
            return
        self._busy = True
        try:
            self._refresh(force)
        except Exception as e:      # callbacks run inside the GUI loop, where errors are otherwise swallowed
            self._last_state = None  # make the next refresh start from scratch
            traceback.print_exc()
            self._info.set_text(f'Refresh failed: {e!r}\n(see the kernel/console log)')
            self.fig.canvas.draw_idle()
        finally:
            self._busy = False

    def _keep(self, artist):
        """Register a view-dependent artist (tagged so stray copies can always be swept)."""
        artist.set_gid('mv_dyn')
        self._dyn.append(artist)

    def _clear_dyn(self):
        for a in self._dyn:
            try:
                a.remove()
            except Exception:
                pass
        self._dyn = []
        # sweep anything tagged that is still attached (lost handle / failed remove), incl. stale tile images
        for a in list(self.ax.get_children()):
            if a.get_gid() == 'mv_dyn' or (a.get_gid() == 'mv_tile' and a is not self._tile_im):
                try:
                    a.remove()
                except Exception:
                    pass

    def _refresh(self, force):
        x0, x1, y0, y1 = self._view()
        bb = self.ax.get_window_extent()
        wpx, hpx = max(bb.width, 50), max(bb.height, 50)
        state = (x0, x1, y0, y1, round(wpx), round(hpx), tuple(self.layers.values()), self.bathy_alpha, self.mesh_color)
        if not force and state == self._last_state:
            return
        self._last_state = state
        self._clear_dyn()
        L = self.layers
        notes = []

        # -- basemap
        if self.tiles is not None:
            if L['Basemap']:
                zi = self.tiles.ideal_zoom((x1 - x0) / wpx)
                c = self._tile_cover
                covered = (self._tile_im is not None and zi == self._tile_zi
                           and c[0] <= x0 and c[1] >= x1 and c[2] <= y0 and c[3] >= y1)
                if not covered:
                    # fetch a margin of half a view on every side so drags stay filled with map
                    hx, hy = (x1 - x0) / 2, (y1 - y0) / 2
                    img, extent, key = self.tiles.mosaic(x0 - hx, x1 + hx, y0 - hy, y1 + hy, 2 * wpx, max_tiles=96)
                    if self._tile_im is not None:
                        self._tile_im.remove()
                    self._tile_im = self.ax.imshow(img, extent=extent, origin='upper', zorder=0,
                                                   interpolation='bilinear', aspect=self.ax.get_aspect())
                    self._tile_im.set_gid('mv_tile')
                    self._tile_key, self._tile_cover, self._tile_zi = key, extent, zi
                self._tile_im.set_visible(True)
                notes.append(f'tiles z{self._tile_key[0]}')
            elif self._tile_im is not None:
                self._tile_im.set_visible(False)
        self._attrib.set_visible(bool(self.tiles) and L['Basemap'])

        # -- visible elements (bbox test)
        ex0, ex1, ey0, ey1 = self._ebox
        vis = np.flatnonzero((ex1 >= x0) & (ex0 <= x1) & (ey1 >= y0) & (ey0 <= y1))
        nvis = len(vis)
        self._last_nvis = nvis
        notes.append(f'{nvis:,} elements in view')
        hidden = []

        # -- bathymetry
        if L['Bathymetry'] and nvis:
            if nvis <= self.max_tripcolor_elements:
                t = self.tri[vis]
                u, inv = np.unique(t.ravel(), return_inverse=True)
                triang = matplotlib.tri.Triangulation(self.mx[u], self.my[u], inv.reshape(-1, 3))
                pc = self.ax.tripcolor(triang, self.dp[u], shading='gouraud', cmap=self.cmap, norm=self.norm,
                                       alpha=self.bathy_alpha, zorder=1)
                self._keep(pc)
            else:
                self._wait_ready()
                nx, ny = int(min(wpx, 1100)), int(min(hpx, 1100))
                gx = np.linspace(x0, x1, nx)
                gy = np.linspace(y1, y0, ny)
                pts = np.column_stack((np.tile(gx, ny), np.repeat(gy, nx)))
                d, nn = self._tree.query(pts, workers=-1)
                val = np.where(d <= self._hmax[nn], self.dp[nn], np.nan).reshape(ny, nx)
                im = self.ax.imshow(val, extent=(x0, x1, y0, y1), origin='upper', cmap=self.cmap, norm=self.norm,
                                    alpha=self.bathy_alpha, interpolation='nearest', zorder=1,
                                    aspect=self.ax.get_aspect())
                self._keep(im)
                notes.append('bathymetry: raster')

        # -- mesh edges
        if L['Mesh edges'] and nvis:
            if nvis <= self.max_edge_elements:
                t = self.tri[vis]
                e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
                e.sort(axis=1)
                key = np.unique(e[:, 0].astype(np.int64) * len(self.mx) + e[:, 1])
                a, b = key // len(self.mx), key % len(self.mx)
                nan = np.full(len(a), np.nan)       # one polyline with NaN breaks draws far faster
                xs = np.column_stack((self.mx[a], self.mx[b], nan)).ravel()
                ys = np.column_stack((self.my[a], self.my[b], nan)).ravel()
                lw = 0.5 if nvis > 5000 else 0.8
                (ln,) = self.ax.plot(xs, ys, color=self.mesh_color, lw=lw, alpha=0.75, zorder=2,
                                     solid_capstyle='butt', scalex=False, scaley=False)
                self._keep(ln)
            else:
                hidden.append('mesh edges')

        # -- node labels
        if (L['Node #'] or L['Boundary node #']) and nvis > 4 * self.max_labels:
            hidden.append('node #')
        elif L['Node #'] or L['Boundary node #']:
            if L['Node #']:
                nin = np.flatnonzero((self.mx >= x0) & (self.mx <= x1) & (self.my >= y0) & (self.my <= y1))
            else:
                bm = self._bnodes
                nin = bm[(self.mx[bm] >= x0) & (self.mx[bm] <= x1) & (self.my[bm] >= y0) & (self.my[bm] <= y1)]
            if 0 < len(nin) <= self.max_labels:
                isb = np.isin(nin, self._bnodes)
                self._keep(self.ax.scatter(self.mx[nin], self.my[nin], s=np.where(isb, 22, 7),
                                                 c=np.where(isb, '#d7191c', '#222222'), zorder=5, linewidths=0))
                for i, b in zip(nin, isb):
                    self._keep(self.ax.annotate(str(i + 1), (self.mx[i], self.my[i]), xytext=(3, 3),
                                                      textcoords='offset points', fontsize=7,
                                                      color='#b30000' if b else '#111111', zorder=6,
                                                      weight='bold' if b else 'normal', path_effects=_halo,
                                                      annotation_clip=True))
            elif len(nin) > self.max_labels:
                hidden.append(f'node # ({len(nin):,} in view)')

        # -- element labels
        if L['Element #'] and nvis > 4 * self.max_labels:
            hidden.append('element #')
        elif L['Element #'] and nvis:
            t = self.tri[vis]
            cx, cy = self.mx[t].mean(1), self.my[t].mean(1)
            m = (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1)
            if 0 < m.sum() <= self.max_labels:
                for e, x, y in zip(vis[m], cx[m], cy[m]):
                    self._keep(self.ax.text(x, y, str(e + 1), fontsize=7, color='#0a6b0a', ha='center',
                                                  va='center', style='italic', zorder=6, path_effects=_halo,
                                                  clip_on=True))
            elif m.sum() > self.max_labels:
                hidden.append(f'element # ({m.sum():,} in view)')

        # -- segment labels
        if L['Boundaries'] and L['Segment labels'] and len(self._seg_bbox):
            sb = self._seg_bbox
            vs = np.flatnonzero((sb[:, 1] >= x0) & (sb[:, 0] <= x1) & (sb[:, 3] >= y0) & (sb[:, 2] <= y1))
            if 0 < len(vs) <= min(self.max_labels, 120):
                for si in vs:
                    b = self.boundaries[si]
                    x, y = self.mx[b.nodes], self.my[b.nodes]
                    inside = np.flatnonzero((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
                    if not len(inside):
                        continue
                    k = inside[len(inside) // 2]
                    self._keep(self.ax.annotate(
                        f'{b.tag} · type {b.ibtype} · {len(b.nodes)} nodes', (x[k], y[k]), xytext=(0, -11),
                        textcoords='offset points', ha='center', va='top', fontsize=8, weight='bold',
                        color=_seg_color(b), zorder=7, annotation_clip=True,
                        bbox=dict(fc='white', ec=_seg_color(b), alpha=0.85, pad=1.5, lw=0.8)))
            elif len(vs) > 120:
                hidden.append(f'segment labels ({len(vs)} in view)')

        if hidden:
            notes.append('zoom in for ' + ', '.join(hidden))
        self.ax.set_title(' | '.join(notes), fontsize=8, loc='left')
        self.fig.canvas.draw_idle()

    # ------------------------------------------------------------------ picking
    @property
    def selected_nodes(self):
        """ADCIRC node numbers picked so far (click order)."""
        return list(self._selected)

    def clear_selection(self):
        self._selected = []
        for a in self._pick_artists:
            a.remove()
        self._pick_artists = []
        self.last_pick = None
        self._set_info_text('Selection cleared.')

    def _toolbar_active(self):
        tb = getattr(self.fig.canvas, 'toolbar', None)
        mode = getattr(tb, 'mode', '')
        return bool(str(getattr(mode, 'value', mode)))      # a toolbar pan/zoom tool is active

    def _on_press(self, ev):
        if ev.inaxes is not self.ax or ev.button != 1 or ev.xdata is None or self._toolbar_active():
            return
        self._dragging = False
        self._drag_t = time.monotonic()
        self._drag = dict(px=ev.x, py=ev.y, x=ev.xdata, y=ev.ydata, moved=False)

    def _on_motion(self, ev):
        d = self._drag
        if d is None or ev.x is None:
            return
        if not d['moved']:
            if np.hypot(ev.x - d['px'], ev.y - d['py']) < 4:       # still a click
                return
            d['moved'] = self._dragging = True
            if self._last_nvis > 3000:                              # hide heavy overlays while panning
                for a in self._dyn:
                    a.set_visible(False)
        self._drag_t = time.monotonic()
        cx, cy = self.ax.transData.inverted().transform((ev.x, ev.y))
        dx, dy = d['x'] - cx, d['y'] - cy
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        self.ax.set_xlim(x0 + dx, x1 + dx)
        self.ax.set_ylim(y0 + dy, y1 + dy)
        self.fig.canvas.draw_idle()

    def _on_release(self, ev):
        d, self._drag = self._drag, None
        if d is None:
            return
        if d['moved']:
            self._dragging = False
            self.refresh(force=True)
        else:
            self.pick(d['x'], d['y'], from_mercator=True)

    def pick(self, x, y, from_mercator=False, add=True):
        """Pick nearest node + containing element at a point (lon/lat unless from_mercator).

        Returns (node, element) as ADCIRC numbers; element is None outside the mesh.
        """
        if not from_mercator:
            x, y = lonlat_to_merc(x, y)
        x, y = float(x), float(y)
        self._wait_ready()
        _, i = self._tree.query([x, y])
        e = self._find_element(x, y)
        self._pick_node(int(i), add=add, element=e)
        return int(i) + 1, (None if e is None else int(e) + 1)

    def _elements_of(self, node):
        s, t = self._csr_start[node], self._csr_start[node + 1]
        return self._csr_order[s:t] // 3

    def _find_element(self, x, y):
        """Index of the triangle containing (x, y), searched among elements of the 4 nearest nodes."""
        _, nn = self._tree.query([x, y], k=4)
        cand = np.unique(np.concatenate([self._elements_of(int(n)) for n in nn]))
        t = self.tri[cand]
        ax_, ay_ = self.mx[t[:, 0]], self.my[t[:, 0]]
        bx, by = self.mx[t[:, 1]] - ax_, self.my[t[:, 1]] - ay_
        cx, cy = self.mx[t[:, 2]] - ax_, self.my[t[:, 2]] - ay_
        det = bx * cy - by * cx
        with np.errstate(divide='ignore', invalid='ignore'):
            u = ((x - ax_) * cy - (y - ay_) * cx) / det
            v = (bx * (y - ay_) - by * (x - ax_)) / det
        hit = np.flatnonzero((u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9))
        return int(cand[hit[0]]) if len(hit) else None

    def _pick_node(self, i, add=True, element=None):
        self._wait_ready()
        if add:
            self._selected.append(i + 1)
        if element is None:
            element = self._find_element(self.mx[i], self.my[i])
        for a in self._pick_artists:
            a.remove()
        self._pick_artists = []
        if element is not None:
            t = self.tri[element]
            poly = Polygon(np.column_stack((self.mx[t], self.my[t])), closed=True, fill=True, fc='#00bcd4',
                           ec='#00838f', alpha=0.35, lw=1.5, zorder=8)
            self.ax.add_patch(poly)
            self._pick_artists.append(poly)
        if self._selected:
            sel = np.array(self._selected) - 1
            self._pick_artists.append(self.ax.scatter(self.mx[sel], self.my[sel], s=70, facecolors='none',
                                                      edgecolors='#e600e6', linewidths=1.8, zorder=9))
            for n in sel:
                self._pick_artists.append(self.ax.annotate(
                    str(n + 1), (self.mx[n], self.my[n]), xytext=(6, -10), textcoords='offset points', fontsize=8,
                    color='#a000a0', weight='bold', path_effects=_halo, zorder=10))
        self._show_info(i, element)

    def _segment_text(self, si):
        b = self.boundaries[si]
        return (f'{b.tag}: {b.kind} boundary {b.number}, IBTYPE {b.ibtype}\n'
                f'  {len(b.nodes)} nodes, {b.nodes[0] + 1} -> {b.nodes[-1] + 1}')

    def _show_info(self, node, element):
        lines = []
        if node is not None:
            self._wait_ready()
            els = np.sort(self._elements_of(node) + 1)
            lines += [f'NODE {node + 1}', f'  lon {self.mesh.lon[node]:.6f}', f'  lat {self.mesh.lat[node]:.6f}',
                      f'  DP  {self.dp[node]:.3f} m',
                      f'  elements: {", ".join(map(str, els[:10]))}{" ..." if len(els) > 10 else ""}']
            lo, hi = np.searchsorted(self._bn_nodes, [node, node + 1])
            for k in range(lo, hi):
                b = self.boundaries[self._bn_seg[k]]
                lines.append(f'  on {b.tag} (IBTYPE {b.ibtype}) idx {self._bn_pos[k] + 1}/{len(b.nodes)}')
        if element is not None:
            t = self.tri[element]
            lines += [f'ELEMENT {element + 1}', f'  nodes {t[0] + 1} {t[1] + 1} {t[2] + 1}',
                      f'  centroid {self.mesh.lon[t].mean():.5f}, {self.mesh.lat[t].mean():.5f}',
                      f'  mean DP {self.dp[t].mean():.3f} m']
        elif node is not None:
            lines.append('ELEMENT: (point is outside the mesh)')
        if self._selected:
            lines += ['', 'SELECTED (v.selected_nodes):', '  ' + ', '.join(map(str, self._selected[-12:]))
                      + (' ...' if len(self._selected) > 12 else '')]
        self.last_pick = dict(node=None if node is None else node + 1,
                              element=None if element is None else element + 1)
        self._set_info_text('\n'.join(lines))

    def _set_info_text(self, s):
        self._info.set_text(s)
        self.fig.canvas.draw_idle()

    def _format_coord(self, x, y):
        lon, lat = merc_to_lonlat(x, y)
        s = f'lon {float(lon):.5f}  lat {float(lat):.5f}'
        if self._ready.is_set():
            d, i = self._tree.query([x, y])
            s += f'   nearest node {int(i) + 1} (DP {self.dp[i]:.2f} m, {d * np.cos(np.radians(lat)):.0f} m away)'
        return s

    def _on_goto(self, text):
        text = text.strip()
        if not text:
            return
        try:
            parts = text.replace(',', ' ').split()
            kind = parts[0].lower()
            if kind in ('n', 'node'):
                self.goto_node(int(parts[1]))
            elif kind in ('e', 'el', 'elem', 'element'):
                self.goto_element(int(parts[1]))
            elif kind in ('o', 'open'):
                self.goto_segment('open', int(parts[1]))
            elif kind in ('l', 'land'):
                self.goto_segment('land', int(parts[1]))
            else:
                lon, lat = float(parts[0]), float(parts[1])
                self.goto(lon, lat, float(parts[2]) if len(parts) > 2 else 5.0)
        except Exception as e:
            self._set_info_text(f'Could not parse "{text}": {e}')

    def show(self):
        plt.show()


def view_mesh(mesh, **kwargs) -> MeshViewer:
    """Convenience wrapper: ``view_mesh('fort.14').fig``."""
    return MeshViewer(mesh, **kwargs)


def main():
    p = argparse.ArgumentParser(description='Interactive ADCIRC mesh viewer')
    p.add_argument('fort14')
    p.add_argument('--basemap', default='osm', choices=sorted(TILE_PROVIDERS) + ['none'])
    p.add_argument('--extent', type=float, nargs=4, metavar=('LON0', 'LON1', 'LAT0', 'LAT1'))
    a = p.parse_args()
    v = MeshViewer(a.fort14, basemap=None if a.basemap == 'none' else a.basemap, extent=a.extent)
    v.show()


if __name__ == '__main__':
    main()
