"""Browser-based ADCIRC mesh viewer (Leaflet front end, numpy back end).

Same purpose as ``mesh_viewer.py`` but pan / zoom / basemap tiles are handled by the
browser, so interaction stays smooth. Python serves only the data for what is on screen
(mesh edges, labels, a bathymetry image, pick results) from a tiny local HTTP server
that runs in a background thread of your kernel. No packages beyond numpy / scipy /
matplotlib / Pillow / pandas are needed; Leaflet itself is loaded from a CDN (like the
map tiles, this needs internet access in the browser).

Notebook::

    import mesh_viewer_web as mvw
    v = mvw.WebMeshViewer('../../meshes/120m_cut/fort.14')   # or an ADCIRCMesh object
    v.show(height=800)            # last expression in a cell -> embedded; or v.open_browser()
    v.goto(-97.15, 25.96, width_km=10)
    v.selected_nodes              # node numbers you clicked (ADCIRC, 1-based)
    v.sync(mesh_modified)         # push edited boundaries to the open page
    v.describe_boundaries()       # DataFrame of all segments

In the page: click = pick nearest node + containing element (info panel), drag = pan,
wheel = zoom. Layers, basemap, bathymetry opacity, "go to" (``n 123``, ``e 123``,
``o 1``, ``l 12``, ``lon lat [km]``) and a segment jump list are in the left panel.
Everything is numbered the ADCIRC way (1-based nodes / elements / segments).

The server listens on 127.0.0.1 only. If your kernel is remote, forward the port.
"""
from __future__ import annotations

import io
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

import mesh_viewer as _mv
from mesh_viewer import (DEFAULT_CACHE, MeshData, TILE_PROVIDERS, _LAND_COLORS, _OPEN_COLOR, _as_meshdata,
                         lonlat_to_merc)

__all__ = ['WebMeshViewer']


def _seg_color(b) -> str:
    return _OPEN_COLOR if b.kind == 'open' else _LAND_COLORS.get(b.ibtype, '#444444')


# --------------------------------------------------------------------------------------
# Spatial lookups for one mesh
# --------------------------------------------------------------------------------------
class _Prepared:
    """Arrays and indices derived from a MeshData. Heavy parts build in a background thread."""

    def __init__(self, mesh: MeshData, old: '_Prepared | None' = None):
        self.mesh = mesh
        self.lon, self.lat = np.asarray(mesh.lon, float), np.asarray(mesh.lat, float)
        self.dp = np.asarray(mesh.dp, float)
        self.tri = np.ascontiguousarray(mesh.tri, dtype=np.int32)
        same = (old is not None and old.lon.shape == self.lon.shape and old.tri.shape == self.tri.shape
                and np.array_equal(old.lon, self.lon) and np.array_equal(old.lat, self.lat)
                and np.array_equal(old.tri, self.tri))
        self.ready = threading.Event()
        if same:
            def _inherit():              # the old build may still be running: wait, then share its arrays
                old.ready.wait()
                for k in ('mx', 'my', 'ebox', 'tree', 'csr_order', 'csr_start', 'hmax'):
                    setattr(self, k, getattr(old, k))
                self.ready.set()
            threading.Thread(target=_inherit, daemon=True).start()
        else:
            threading.Thread(target=self._build, daemon=True).start()
        self._index_boundaries()

    def _build(self):
        from scipy.spatial import cKDTree
        n = len(self.lon)
        self.mx, self.my = lonlat_to_merc(self.lon, self.lat)
        tx, ty = self.lon[self.tri], self.lat[self.tri]
        self.ebox = (tx.min(1), tx.max(1), ty.min(1), ty.max(1))
        del tx, ty
        self.tree = cKDTree(np.column_stack((self.mx, self.my)), balanced_tree=False, compact_nodes=False)
        flat = self.tri.ravel()
        self.csr_order = np.argsort(flat, kind='stable')
        self.csr_start = np.concatenate([[0], np.cumsum(np.bincount(flat, minlength=n))])
        hmax = np.zeros(n)           # longest incident edge: reach of a node's value in raster mode
        for a, b in ((0, 1), (1, 2), (2, 0)):
            ia, ib = self.tri[:, a], self.tri[:, b]
            L = np.hypot(self.mx[ia] - self.mx[ib], self.my[ia] - self.my[ib])
            np.maximum.at(hmax, ia, L)
            np.maximum.at(hmax, ib, L)
        self.hmax = hmax
        self.ready.set()

    def _index_boundaries(self):
        bnds = self.mesh.boundaries
        self.boundaries = bnds
        if bnds:
            nodes = np.concatenate([b.nodes for b in bnds])
            seg = np.concatenate([np.full(len(b.nodes), i) for i, b in enumerate(bnds)])
            pos = np.concatenate([np.arange(len(b.nodes)) for b in bnds])
            o = np.argsort(nodes, kind='stable')
            self.bn_nodes, self.bn_seg, self.bn_pos = nodes[o], seg[o], pos[o]
            self.bnodes = np.unique(nodes)
        else:
            self.bn_nodes = self.bn_seg = self.bn_pos = np.zeros(0, int)
            self.bnodes = np.zeros(0, int)

    # ---- queries (lon/lat boxes)
    def visible(self, w, e, s, n):
        ex0, ex1, ey0, ey1 = self.ebox
        return np.flatnonzero((ex1 >= w) & (ex0 <= e) & (ey1 >= s) & (ey0 <= n))

    def nodes_in(self, w, e, s, n):
        return np.flatnonzero((self.lon >= w) & (self.lon <= e) & (self.lat >= s) & (self.lat <= n))

    def elements_of(self, node):
        a, b = self.csr_start[node], self.csr_start[node + 1]
        return self.csr_order[a:b] // 3

    def find_element(self, lon, lat):
        _, nn = self.tree.query(lonlat_to_merc(lon, lat), k=4)
        cand = np.unique(np.concatenate([self.elements_of(int(i)) for i in nn]))
        t = self.tri[cand]
        ax_, ay_ = self.lon[t[:, 0]], self.lat[t[:, 0]]
        bx, by = self.lon[t[:, 1]] - ax_, self.lat[t[:, 1]] - ay_
        cx, cy = self.lon[t[:, 2]] - ax_, self.lat[t[:, 2]] - ay_
        det = bx * cy - by * cx
        with np.errstate(divide='ignore', invalid='ignore'):
            u = ((lon - ax_) * cy - (lat - ay_) * cx) / det
            v = (bx * (lat - ay_) - by * (lon - ax_)) / det
        hit = np.flatnonzero((u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9))
        return int(cand[hit[0]]) if len(hit) else None

    def node_info(self, i):
        i = int(i)
        info = dict(node=i + 1, lon=self.lon[i], lat=self.lat[i], dp=self.dp[i],
                    elements=(np.sort(self.elements_of(i)) + 1).tolist(), segments=[])
        lo, hi = np.searchsorted(self.bn_nodes, [i, i + 1])
        for k in range(lo, hi):
            b = self.boundaries[self.bn_seg[k]]
            info['segments'].append(dict(tag=b.tag, ibtype=b.ibtype, index=int(self.bn_pos[k]) + 1, n=len(b.nodes)))
        return info

    def element_info(self, e):
        t = self.tri[e]
        return dict(element=e + 1, nodes=(t + 1).tolist(), clon=self.lon[t].mean(), clat=self.lat[t].mean(),
                    dp=self.dp[t].mean(), poly=[[self.lon[k], self.lat[k]] for k in t])


# --------------------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------------------
PAGE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Mesh viewer</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
 html,body{margin:0;height:100%;font:12px -apple-system,Helvetica,Arial,sans-serif;color:#222}
 #app{display:flex;height:100%} #panel{width:250px;min-width:250px;overflow-y:auto;padding:8px 10px;box-sizing:border-box;
   background:#f6f6f6;border-right:1px solid #ccc} #map{flex:1;background:#dde}
 h4{margin:10px 0 4px;font-size:12px} label{display:block;line-height:1.5;cursor:pointer}
 input[type=text],select,textarea{width:100%;box-sizing:border-box;font:11px monospace}
 button{font-size:11px;margin:2px 2px 2px 0} pre{white-space:pre-wrap;font:11px/1.35 monospace;margin:4px 0}
 #cbar{height:10px;border:1px solid #888;margin-top:3px} #cbl{display:flex;justify-content:space-between;font-size:10px}
 #status{font-size:10.5px;color:#555;margin-top:6px} #coord{position:absolute;left:260px;bottom:4px;z-index:900;
   background:rgba(255,255,255,.8);padding:1px 5px;font:11px monospace;border-radius:3px}
 .nl{font:bold 10px monospace;color:#111;text-shadow:0 0 3px #fff,0 0 3px #fff,0 0 3px #fff;white-space:nowrap}
 .nl.b{color:#b30000} .el{font:italic 10px monospace;color:#0a6b0a;text-shadow:0 0 3px #fff,0 0 3px #fff;white-space:nowrap}
 .sl{font:bold 11px sans-serif;background:rgba(255,255,255,.88);border:1px solid;border-radius:2px;padding:0 3px;
   white-space:nowrap;transform:translate(-50%,10px);display:inline-block}
 .sel{font:bold 11px monospace;color:#a000a0;text-shadow:0 0 3px #fff,0 0 3px #fff;white-space:nowrap}
 .leaflet-container{cursor:crosshair}
</style></head><body>
<div id="app"><div id="panel">
 <h4>Basemap</h4><div id="bm"></div>
 <h4>Layers</h4>
 <label><input type="checkbox" id="edges" checked> Mesh edges</label>
 <label><input type="checkbox" id="bounds" checked> Boundaries</label>
 <label><input type="checkbox" id="seglab" checked> Segment labels</label>
 <label><input type="checkbox" id="nodes" checked> Node #</label>
 <label><input type="checkbox" id="bnodes" checked> Boundary node #</label>
 <label><input type="checkbox" id="elems"> Element #</label>
 <label><input type="checkbox" id="bathy"> Bathymetry</label>
 <div>opacity <input type="range" id="alpha" min="0" max="1" step="0.05" value="0.75" style="width:130px"></div>
 <div id="cbar"></div><div id="cbl"><span id="cb0"></span><span>DP [m], + down</span><span id="cb1"></span></div>
 <h4>Go to</h4>
 <input type="text" id="goto" placeholder="n 123 | e 123 | o 1 | l 12 | lon lat [km]">
 <select id="segsel"><option value="">Jump to segment…</option></select>
 <button id="full">Full extent</button><button id="clear">Clear picks</button>
 <h4>Pick</h4><pre id="info">Click the map to pick a node / element.</pre>
 <h4>Selected nodes</h4><textarea id="sel" rows="3" readonly></textarea>
 <div id="status"></div>
</div><div id="map"></div><div id="coord"></div></div>
<script>
const $ = id => document.getElementById(id);
let META, SEGS, seq = 0, abortCtl = null, timer = null, bathyOv = null, bathyCount = 0;
const map = L.map('map', {zoomSnap: 1, zoomDelta: 1, wheelPxPerZoomLevel: 150, preferCanvas: true, maxZoom: 21});   // integer zoom: sharp tiles, no seams
const dpr = window.devicePixelRatio || 1;
let baseLayer = null;
const lab = L.layerGroup().addTo(map), pickG = L.layerGroup().addTo(map), segG = L.layerGroup().addTo(map),
      segLabG = L.layerGroup().addTo(map);

// ---- canvas layer for mesh edges (Float64Array of lon1,lat1,lon2,lat2 ...) -----------------
const Edges = L.Layer.extend({
  onAdd(m){ this._m = m; this._c = L.DomUtil.create('canvas', 'leaflet-zoom-animated'); this._c.style.pointerEvents='none';
            m.getPane('overlayPane').appendChild(this._c); this._draw(); },
  onRemove(){ L.DomUtil.remove(this._c); },
  getEvents(){ return {moveend: this._draw, resize: this._draw, zoomanim: this._anim}; },
  setData(d){ this._d = d; if (this._m) this._draw(); },
  _anim(e){ const m=this._m, s=m.getZoomScale(e.zoom), o=m._latLngBoundsToNewLayerBounds(m.getBounds(), e.zoom, e.center).min;
            L.DomUtil.setTransform(this._c, o, s); },
  _draw(){
    const m=this._m, c=this._c, sz=m.getSize(); L.DomUtil.setPosition(c, m.containerPointToLayerPoint([0,0]));
    c.width = sz.x*dpr; c.height = sz.y*dpr; c.style.width = sz.x+'px'; c.style.height = sz.y+'px';
    const g = c.getContext('2d'); g.scale(dpr, dpr);
    const d = this._d; if (!d) return;
    const sc = 256*Math.pow(2, m.getZoom()), o = m.getPixelBounds().min, K = 1/(2*Math.PI), R = Math.PI/180;
    const X = lon => (lon+180)/360*sc - o.x, Y = lat => (0.5 - Math.log(Math.tan(Math.PI/4 + lat*R/2))*K)*sc - o.y;
    g.strokeStyle = 'rgba(30,30,30,0.75)'; g.lineWidth = d.length > 80000 ? 0.5 : 0.8; g.beginPath();
    for (let i = 0; i < d.length; i += 4) { g.moveTo(X(d[i]), Y(d[i+1])); g.lineTo(X(d[i+2]), Y(d[i+3])); }
    g.stroke();
  }
});
const edgeLayer = new Edges().addTo(map);

// ---- setup -----------------------------------------------------------------------------
async function init() {
  META = await (await fetch('/api/meta')).json();
  SEGS = await (await fetch('/api/segments')).json();
  const bm = $('bm'); bm.innerHTML = '';
  for (const [k, v] of Object.entries(META.basemaps).concat([['none', null]])) {
    const l = document.createElement('label');
    l.innerHTML = `<input type="radio" name="bm" value="${k}" ${k === META.basemap ? 'checked' : ''}> ${k}`;
    l.firstChild.onchange = () => setBase(k); bm.appendChild(l);
  }
  setBase(META.basemap);
  $('cbar').style.background = `linear-gradient(to right, ${META.colors.join(',')})`;
  $('cb0').textContent = META.clim[0]; $('cb1').textContent = META.clim[1]; $('alpha').value = META.alpha;
  buildSegments();
}
function fillSegSel() {
  const sel = $('segsel'); sel.length = 1;
  META.segments.forEach((s, i) => { const o = document.createElement('option'); o.value = i;
    o.textContent = `${s.tag}  type ${s.ibtype}  (${s.n} nodes)`; sel.appendChild(o); });
}
function setBase(k) {
  if (baseLayer) { map.removeLayer(baseLayer); baseLayer = null; }
  const b = META.basemaps[k]; if (!b) return;
  baseLayer = L.tileLayer(b.url, {attribution: b.attr, maxNativeZoom: b.maxZoom, maxZoom: 21}).addTo(map); baseLayer.setZIndex(0);
}
function buildSegments() {
  fillSegSel();
  segG.clearLayers();
  SEGS.forEach((s, i) => {
    const m = META.segments[i], ll = [];
    for (let k = 0; k < s.c.length; k += 2) ll.push([s.c[k+1], s.c[k]]);
    s.ll = ll;
    L.polyline(ll, {color: m.color, weight: 3, opacity: 0.95}).bindTooltip(`${m.tag} · IBTYPE ${m.ibtype} · ${m.n} nodes`, {sticky: true}).addTo(segG);
    L.circleMarker(ll[0], {radius: 4, color: '#000', weight: 1, fillColor: '#fff', fillOpacity: 1}).addTo(segG);
    L.circleMarker(ll[ll.length-1], {radius: 4, color: '#000', weight: 1, fillColor: '#222', fillOpacity: 1}).addTo(segG);
  });
  if (!$('bounds').checked) map.removeLayer(segG);
}
const st = id => $(id).checked;
['edges','bounds','seglab','nodes','bnodes','elems','bathy'].forEach(id => $(id).onchange = () => {
  if (id === 'bounds') st(id) ? segG.addTo(map) : map.removeLayer(segG);
  schedule(0); });
$('alpha').oninput = e => { if (bathyOv) bathyOv.setOpacity(+e.target.value); };
$('full').onclick = () => map.fitBounds(META.bounds);
$('clear').onclick = async () => { await fetch('/api/select?clear=1'); pickG.clearLayers(); $('sel').value = ''; $('info').textContent = 'Selection cleared.'; };
$('goto').onkeydown = async e => { if (e.key !== 'Enter') return;
  const r = await (await fetch('/api/resolve?q=' + encodeURIComponent(e.target.value))).json(); applyResolve(r); };
$('segsel').onchange = async e => { if (e.target.value === '') return; const m = META.segments[+e.target.value];
  map.fitBounds(m.bounds, {padding: [40, 40]}); e.target.value = ''; };
function applyResolve(r) {
  if (r.error) { $('info').textContent = r.error; return; }
  map.fitBounds(r.bounds, {padding: [20, 20]}); if (r.pick) showPick(r.pick); if (r.text) $('info').textContent = r.text;
}
map.on('mousemove', e => { $('coord').textContent = `lon ${e.latlng.lng.toFixed(5)}  lat ${e.latlng.lat.toFixed(5)}`; });
map.on('click', async e => { showPick(await (await fetch(`/api/pick?lon=${e.latlng.lng}&lat=${e.latlng.lat}&add=1`)).json()); });
map.on('moveend zoomend', () => schedule(150));

function showPick(r) {
  const n = r.node, el = r.element; let t = '';
  t += `NODE ${n.node}\n  lon ${n.lon.toFixed(6)}\n  lat ${n.lat.toFixed(6)}\n  DP  ${n.dp.toFixed(3)} m\n`;
  t += `  elements: ${n.elements.slice(0, 10).join(', ')}${n.elements.length > 10 ? ' ...' : ''}\n`;
  for (const s of n.segments) t += `  on ${s.tag} (IBTYPE ${s.ibtype}) idx ${s.index}/${s.n}\n`;
  t += el ? `ELEMENT ${el.element}\n  nodes ${el.nodes.join(' ')}\n  centroid ${el.clon.toFixed(5)}, ${el.clat.toFixed(5)}\n  mean DP ${el.dp.toFixed(3)} m` : 'ELEMENT: (outside the mesh)';
  $('info').textContent = t;
  pickG.clearLayers();
  if (el) L.polygon(el.poly.map(p => [p[1], p[0]]), {color: '#00838f', fillColor: '#00bcd4', fillOpacity: 0.35, weight: 2, interactive: false}).addTo(pickG);
  for (const s of r.selected) {
    L.circleMarker([s.lat, s.lon], {radius: 8, color: '#e600e6', weight: 2, fill: false, interactive: false}).addTo(pickG);
    L.marker([s.lat, s.lon], {icon: L.divIcon({className: 'sel', html: s.node, iconAnchor: [-8, -4]}), interactive: false}).addTo(pickG);
  }
  $('sel').value = '[' + r.selected.map(s => s.node).join(', ') + ']';
}

// ---- data refresh (debounced) ----------------------------------------------------------
function schedule(ms) { clearTimeout(timer); timer = setTimeout(update, ms); }
async function getBin(url, signal) { const r = await fetch(url, {signal}); return {hidden: r.headers.get('X-Hidden'), count: r.headers.get('X-Count'),
  bounds: r.headers.get('X-Bounds'), mode: r.headers.get('X-Mode'), buf: await r.arrayBuffer()}; }
async function update() {
  if (abortCtl) abortCtl.abort(); abortCtl = new AbortController(); const sig = abortCtl.signal, my = ++seq;
  const b = map.getBounds(), q = `s=${b.getSouth()}&w=${b.getWest()}&n=${b.getNorth()}&e=${b.getEast()}`, sz = map.getSize();
  const notes = [], hidden = []; const jobs = [];
  // edges
  if (st('edges')) jobs.push(getBin(`/api/edges?${q}&pad=0.4`, sig).then(r => { if (my !== seq) return;
    if (r.hidden) { edgeLayer.setData(null); hidden.push('mesh edges'); } else { edgeLayer.setData(new Float64Array(r.buf)); notes.push(`${r.count} elements`); } }));
  else edgeLayer.setData(null);
  // bathymetry image
  if (st('bathy')) jobs.push(getBin(`/api/bathy?${q}&px=${Math.round(sz.x*dpr)}&py=${Math.round(sz.y*dpr)}&pad=0.25`, sig).then(r => { if (my !== seq) return;
    const bb = r.bounds.split(',').map(Number), url = URL.createObjectURL(new Blob([r.buf], {type: 'image/png'}));
    const ov = L.imageOverlay(url, [[bb[0], bb[1]], [bb[2], bb[3]]], {opacity: +$('alpha').value, zIndex: 5});
    ov.once('load', () => { if (bathyOv) { map.removeLayer(bathyOv); URL.revokeObjectURL(bathyOv._url); } bathyOv = ov; }); ov.addTo(map);
    notes.push(`bathymetry: ${r.mode}`); }));
  else if (bathyOv) { map.removeLayer(bathyOv); bathyOv = null; }
  // node / element labels
  lab.clearLayers();
  if (st('nodes') || st('bnodes')) jobs.push(fetch(`/api/nodes?${q}&mode=${st('nodes') ? 'all' : 'boundary'}`, {signal: sig}).then(r => r.json()).then(r => { if (my !== seq) return;
    if (r.hidden) { hidden.push(`node # (${r.count} in view)`); return; }
    r.id.forEach((id, i) => { const bnd = r.b[i];
      L.circleMarker([r.lat[i], r.lon[i]], {radius: bnd ? 3.5 : 2, color: bnd ? '#d7191c' : '#222', weight: 0, fillOpacity: 1, interactive: false}).addTo(lab);
      L.marker([r.lat[i], r.lon[i]], {icon: L.divIcon({className: 'nl' + (bnd ? ' b' : ''), html: id, iconAnchor: [-4, 12]}), interactive: false}).addTo(lab); }); }));
  if (st('elems')) jobs.push(fetch(`/api/elements?${q}`, {signal: sig}).then(r => r.json()).then(r => { if (my !== seq) return;
    if (r.hidden) { hidden.push(`element # (${r.count} in view)`); return; }
    r.id.forEach((id, i) => L.marker([r.lat[i], r.lon[i]], {icon: L.divIcon({className: 'el', html: id, iconAnchor: [10, 6]}), interactive: false}).addTo(lab)); }));
  // segment labels (client side)
  segLabG.clearLayers();
  if (st('bounds') && st('seglab')) {
    const vs = []; META.segments.forEach((m, i) => { const bb = m.bounds; if (bb[1][0] >= b.getSouth() && bb[0][0] <= b.getNorth() && bb[1][1] >= b.getWest() && bb[0][1] <= b.getEast()) vs.push(i); });
    if (vs.length > 80) hidden.push(`segment labels (${vs.length} in view)`);
    else for (const i of vs) { const ll = SEGS[i].ll, ins = []; ll.forEach((p, k) => { if (b.contains(p)) ins.push(k); });
      if (!ins.length) continue; const p = ll[ins[ins.length >> 1]], m = META.segments[i];
      L.marker(p, {icon: L.divIcon({className: '', html: `<span class="sl" style="color:${m.color};border-color:${m.color}">${m.tag} · type ${m.ibtype} · ${m.n} nodes</span>`, iconSize: [0, 0]}), interactive: false}).addTo(segLabG); }
  }
  try { await Promise.all(jobs); } catch (e) { if (e.name !== 'AbortError') $('status').textContent = 'error: ' + e; return; }
  if (my === seq) $('status').textContent = [...notes, hidden.length ? 'zoom in for ' + hidden.join(', ') : ''].filter(Boolean).join(' | ');
}

// ---- commands from Python --------------------------------------------------------------
let ver = null;
setInterval(async () => { try { const r = await (await fetch('/api/poll')).json();
  if (ver !== null && r.version !== ver) { await init2(); } ver = r.version;
  for (const c of r.cmds) { if (c.type === 'goto') applyResolve(c); if (c.type === 'full') map.fitBounds(META.bounds); if (c.type === 'clear') $('clear').onclick(); }
} catch (e) {} }, 700);
async function init2() { META = await (await fetch('/api/meta')).json(); SEGS = await (await fetch('/api/segments')).json(); buildSegments(); schedule(0); }

init().then(() => { map.fitBounds(META.bounds); });
</script></body></html>
"""


# --------------------------------------------------------------------------------------
# HTTP handler
# --------------------------------------------------------------------------------------
class _Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):          # silence per-request logging
        pass

    @property
    def V(self) -> 'WebMeshViewer':
        return self.server.viewer

    def _send(self, body: bytes, ctype: str, headers=None, status=200):
        self.send_response(status)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        for k, v in (headers or {}).items():
            self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status=200):
        def default(o):
            if isinstance(o, np.generic):
                return o.item()
            if isinstance(o, np.ndarray):
                return o.tolist()
            raise TypeError(type(o))
        self._send(json.dumps(obj, separators=(',', ':'), default=default).encode(), 'application/json', status=status)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == '/':
                return self._send(PAGE.encode(), 'text/html; charset=utf-8')
            fn = getattr(self.V, 'api_' + u.path.removeprefix('/api/').replace('/', '_'), None) \
                if u.path.startswith('/api/') else None
            if fn is None:
                return self._send(b'not found', 'text/plain', status=404)
            out = fn(q)
            if isinstance(out, tuple):          # (bytes, content-type, headers)
                return self._send(*out)
            return self._json(out)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            import traceback
            traceback.print_exc()
            try:
                self._json({'error': f'{type(e).__name__}: {e}'}, status=500)
            except Exception:
                pass


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


# --------------------------------------------------------------------------------------
# Public class
# --------------------------------------------------------------------------------------
class WebMeshViewer:
    """Browser-based mesh viewer. See the module docstring."""

    def __init__(self, mesh, basemap='osm', port=0, clim=(-30.0, 30.0), cmap=None, bathy_alpha=0.75,
                 max_labels=400, max_edge_elements=80_000, max_tripcolor_elements=150_000,
                 cache_dir=DEFAULT_CACHE, open_browser=False):
        """
        Parameters
        ----------
        mesh : path to fort.14, an adcircxtools ``ADCIRCMesh``-like object, or ``MeshData``
        basemap : initial basemap: 'osm', 'carto_light', 'esri_imagery', 'esri_topo' or 'none'
        port : TCP port on 127.0.0.1 (0 = pick a free one)
        clim, cmap : bathymetry limits / colormap for DP (positive down). Default follows the notebook
            (``cmocean.cm.topo.reversed()`` if cmocean is installed, else ``terrain_r``).
        max_labels : max node / element labels at once; max_edge_elements : mesh edges are drawn only
            when fewer elements are in view; max_tripcolor_elements : above this, bathymetry is a raster
            of nearest-node values instead of element-accurate shading.
        """
        import matplotlib
        self.cache_dir = Path(cache_dir)
        self.basemap = basemap if basemap in TILE_PROVIDERS else 'none'
        self.clim = tuple(clim)
        self.bathy_alpha = bathy_alpha
        self.max_labels = max_labels
        self.max_edge_elements = max_edge_elements
        self.max_tripcolor_elements = max_tripcolor_elements
        if cmap is None:
            try:
                import cmocean
                cmap = cmocean.cm.topo.reversed()
            except Exception:
                cmap = 'terrain_r'
        self.cmap = (matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap).copy()
        self.cmap.set_bad((0, 0, 0, 0))
        self.norm = matplotlib.colors.Normalize(*self.clim)

        self._lock = threading.Lock()            # serialises matplotlib rendering
        self._selected = []
        self._cmds = []
        self._version = 0
        self.d = _Prepared(_as_meshdata(mesh, cache_dir=self.cache_dir))
        self._server = _Server(('127.0.0.1', port), _Handler)
        self._server.viewer = self
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self.url = f'http://127.0.0.1:{self._server.server_address[1]}/'
        print(f'[mesh_viewer_web] serving {self.url}')
        if open_browser:
            self.open_browser()

    # ------------------------------------------------------------------ user API
    def show(self, height=800, width='100%'):
        """Embed the viewer in a notebook cell (return value of the cell). Falls back: ``open_browser()``."""
        from IPython.display import IFrame
        return IFrame(self.url, width=width, height=height)

    def open_browser(self):
        webbrowser.open(self.url)

    def close(self):
        self._server.shutdown()
        self._server.server_close()

    @property
    def selected_nodes(self):
        """ADCIRC node numbers picked so far (click order)."""
        return list(self._selected)

    def clear_selection(self):
        self._selected = []
        self._push(dict(type='clear'))

    def goto(self, lon, lat, width_km=5.0):
        self._push(dict(type='goto', **self._bounds_around(lon, lat, width_km)))

    def goto_node(self, node, width_km=3.0):
        self._push(dict(type='goto', **self.resolve(f'n {int(node)}', width_km)))

    def goto_element(self, elem, width_km=3.0):
        self._push(dict(type='goto', **self.resolve(f'e {int(elem)}', width_km)))

    def goto_segment(self, kind, number):
        self._push(dict(type='goto', **self.resolve(f'{"o" if kind == "open" else "l"} {int(number)}')))

    def sync(self, mesh):
        """Replace the mesh (e.g. after editing ``mesh_modified`` boundaries); the open page reloads data."""
        self.d = _Prepared(_as_meshdata(mesh, cache_dir=self.cache_dir), old=self.d)
        self._version += 1

    def describe_boundaries(self):
        """DataFrame listing every boundary segment (ADCIRC numbering, 1-based nodes)."""
        import pandas as pd
        d, rows = self.d, []
        for b in d.boundaries:
            f, l = b.nodes[0], b.nodes[-1]
            rows.append(dict(segment=b.tag, kind=b.kind, number=b.number, ibtype=b.ibtype, n_nodes=len(b.nodes),
                             first_node=f + 1, first_lon=d.lon[f], first_lat=d.lat[f],
                             last_node=l + 1, last_lon=d.lon[l], last_lat=d.lat[l]))
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ helpers
    def _push(self, cmd):
        self._cmds.append(cmd)

    @staticmethod
    def _bounds_around(lon, lat, width_km):
        dlon = width_km / 2 / (111.32 * np.cos(np.radians(lat)))
        dlat = width_km * 0.6 / 2 / 111.32
        return dict(bounds=[[lat - dlat, lon - dlon], [lat + dlat, lon + dlon]])

    def resolve(self, q, width_km=3.0):
        """Parse a go-to string into {'bounds': [[s,w],[n,e]], optional 'pick'/'text'} (or {'error'})."""
        d = self.d
        try:
            parts = q.replace(',', ' ').split()
            kind = parts[0].lower()
            if kind in ('n', 'node'):
                i = int(parts[1]) - 1
                if not 0 <= i < len(d.lon):
                    return dict(error=f'No node {parts[1]}')
                out = self._bounds_around(d.lon[i], d.lat[i], width_km)
                out['pick'] = self._pick_payload(d.lon[i], d.lat[i], add=False)
                return out
            if kind in ('e', 'el', 'elem', 'element'):
                e = int(parts[1]) - 1
                if not 0 <= e < len(d.tri):
                    return dict(error=f'No element {parts[1]}')
                t = d.tri[e]
                out = self._bounds_around(d.lon[t].mean(), d.lat[t].mean(), width_km)
                out['pick'] = self._pick_payload(d.lon[t].mean(), d.lat[t].mean(), add=False)
                return out
            if kind in ('o', 'open', 'l', 'land'):
                k = 'open' if kind[0] == 'o' else 'land'
                b = next((b for b in d.boundaries if b.kind == k and b.number == int(parts[1])), None)
                if b is None:
                    return dict(error=f'No {k} boundary {parts[1]}')
                return dict(bounds=self._seg_bounds(b), text=self._seg_text(b))
            lon, lat = float(parts[0]), float(parts[1])
            return self._bounds_around(lon, lat, float(parts[2]) if len(parts) > 2 else 5.0)
        except Exception as e:
            return dict(error=f'Could not parse "{q}": {e}')

    def _seg_bounds(self, b):
        d = self.d
        return [[d.lat[b.nodes].min(), d.lon[b.nodes].min()], [d.lat[b.nodes].max(), d.lon[b.nodes].max()]]

    @staticmethod
    def _seg_text(b):
        return (f'{b.tag}: {b.kind} boundary {b.number}, IBTYPE {b.ibtype}\n'
                f'  {len(b.nodes)} nodes, {b.nodes[0] + 1} -> {b.nodes[-1] + 1}')

    def _pick_payload(self, lon, lat, add=True):
        d = self.d
        d.ready.wait()
        _, i = d.tree.query(lonlat_to_merc(lon, lat))
        e = d.find_element(lon, lat)
        if add:
            self._selected.append(int(i) + 1)
        return dict(node=d.node_info(i), element=None if e is None else d.element_info(e),
                    selected=[dict(node=n, lon=d.lon[n - 1], lat=d.lat[n - 1]) for n in self._selected])

    # ------------------------------------------------------------------ API endpoints (called by the handler)
    def api_meta(self, q):
        d = self.d
        segs = []
        for b in d.boundaries:
            bd = self._seg_bounds(b)
            segs.append(dict(tag=b.tag, kind=b.kind, number=b.number, ibtype=b.ibtype, n=len(b.nodes),
                             color=_seg_color(b), bounds=bd, first=int(b.nodes[0]) + 1, last=int(b.nodes[-1]) + 1))
        colors = [matplotlib_hex(self.cmap(self.norm(v))) for v in np.linspace(*self.clim, 24)]
        return dict(agrid=d.mesh.agrid, np=len(d.lon), ne=len(d.tri), basemap=self.basemap, alpha=self.bathy_alpha,
                    clim=list(self.clim), colors=colors, segments=segs,
                    bounds=[[d.lat.min(), d.lon.min()], [d.lat.max(), d.lon.max()]],
                    basemaps={k: dict(url=v[0], attr=v[1], maxZoom=v[2]) for k, v in TILE_PROVIDERS.items()})

    def api_segments(self, q):
        d = self.d
        return [dict(c=np.column_stack((d.lon[b.nodes], d.lat[b.nodes])).ravel().tolist()) for b in d.boundaries]

    def _box(self, q, pad=0.0):
        s, w, n, e = (float(q[k]) for k in 'swne')
        dy, dx = (n - s) * pad, (e - w) * pad
        return max(s - dy, -85.0), max(w - dx, -180.0), min(n + dy, 85.0), min(e + dx, 180.0)

    def api_edges(self, q):
        d = self.d
        d.ready.wait()
        pad = float(q.get('pad', 0))
        for p in (pad, 0.0):
            s, w, n, e = self._box(q, p)
            vis = d.visible(w, e, s, n)
            if len(vis) <= self.max_edge_elements:
                break
        else:
            return b'', 'application/octet-stream', {'X-Hidden': 1, 'X-Count': f'{len(vis):,}'}
        t = d.tri[vis]
        ed = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        ed.sort(axis=1)
        key = np.unique(ed[:, 0].astype(np.int64) * len(d.lon) + ed[:, 1])
        a, b = key // len(d.lon), key % len(d.lon)
        arr = np.column_stack((d.lon[a], d.lat[a], d.lon[b], d.lat[b]))
        return np.ascontiguousarray(arr, dtype='<f8').tobytes(), 'application/octet-stream', {'X-Count': f'{len(vis):,}'}

    def api_nodes(self, q):
        d = self.d
        d.ready.wait()
        s, w, n, e = self._box(q)
        if q.get('mode') == 'boundary':
            bn = d.bnodes
            idx = bn[(d.lon[bn] >= w) & (d.lon[bn] <= e) & (d.lat[bn] >= s) & (d.lat[bn] <= n)]
        else:
            idx = d.nodes_in(w, e, s, n)
        if len(idx) > self.max_labels:
            return dict(hidden=True, count=f'{len(idx):,}')
        return dict(id=(idx + 1).tolist(), lon=d.lon[idx].tolist(), lat=d.lat[idx].tolist(),
                    b=np.isin(idx, d.bnodes).astype(int).tolist())

    def api_elements(self, q):
        d = self.d
        d.ready.wait()
        s, w, n, e = self._box(q)
        vis = d.visible(w, e, s, n)
        if len(vis) > 4 * self.max_labels:
            return dict(hidden=True, count=f'{len(vis):,}')
        t = d.tri[vis]
        cx, cy = d.lon[t].mean(1), d.lat[t].mean(1)
        m = (cx >= w) & (cx <= e) & (cy >= s) & (cy <= n)
        if m.sum() > self.max_labels:
            return dict(hidden=True, count=f'{int(m.sum()):,}')
        return dict(id=(vis[m] + 1).tolist(), lon=cx[m].tolist(), lat=cy[m].tolist())

    def api_bathy(self, q):
        from PIL import Image
        d = self.d
        d.ready.wait()
        pad = float(q.get('pad', 0.25))
        s, w, n, e = self._box(q, pad)
        W = int(np.clip(float(q['px']) * (1 + 2 * pad), 64, 2000))
        H = int(np.clip(float(q['py']) * (1 + 2 * pad), 64, 2000))
        x0, x1 = lonlat_to_merc([w, e], [0, 0])[0]
        y0, y1 = lonlat_to_merc([0, 0], [s, n])[1]
        vis = d.visible(w, e, s, n)
        if len(vis) == 0:
            rgba = np.zeros((H, W, 4), np.uint8)
            mode = 'empty'
        elif len(vis) <= self.max_tripcolor_elements:
            mode = 'elements'
            with self._lock:
                import matplotlib.tri
                from matplotlib.backends.backend_agg import FigureCanvasAgg
                from matplotlib.figure import Figure
                u, inv = np.unique(d.tri[vis].ravel(), return_inverse=True)
                triang = matplotlib.tri.Triangulation(d.mx[u], d.my[u], inv.reshape(-1, 3))
                fig = Figure(figsize=(W / 100, H / 100), dpi=100)
                FigureCanvasAgg(fig)
                ax = fig.add_axes([0, 0, 1, 1])
                ax.set_axis_off()
                ax.set_xlim(x0, x1)
                ax.set_ylim(y0, y1)
                ax.tripcolor(triang, d.dp[u], shading='gouraud', cmap=self.cmap, norm=self.norm)
                fig.patch.set_alpha(0)
                fig.canvas.draw()
                rgba = np.asarray(fig.canvas.buffer_rgba()).copy()
        else:
            mode = 'raster'
            gx = np.linspace(x0, x1, W, endpoint=False) + (x1 - x0) / W / 2
            gy = np.linspace(y1, y0, H, endpoint=False) - (y1 - y0) / H / 2
            pts = np.column_stack((np.tile(gx, H), np.repeat(gy, W)))
            dist, nn = d.tree.query(pts, workers=-1)
            val = np.where(dist <= d.hmax[nn], d.dp[nn], np.nan).reshape(H, W)
            rgba = (self.cmap(self.norm(np.ma.masked_invalid(val))) * 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(rgba, 'RGBA').save(buf, format='PNG', compress_level=1)
        return buf.getvalue(), 'image/png', {'X-Bounds': f'{s},{w},{n},{e}', 'X-Mode': mode}

    def api_pick(self, q):
        return self._pick_payload(float(q['lon']), float(q['lat']), add=q.get('add', '1') == '1')

    def api_select(self, q):
        if q.get('clear'):
            self._selected = []
        return dict(selected=list(self._selected))

    def api_resolve(self, q):
        return self.resolve(q.get('q', ''))

    def api_poll(self, q):
        cmds, self._cmds = self._cmds, []
        return dict(version=self._version, cmds=cmds)


def matplotlib_hex(rgba):
    import matplotlib.colors
    return matplotlib.colors.to_hex(rgba)


def main():
    import argparse
    import time
    p = argparse.ArgumentParser(description='Browser-based ADCIRC mesh viewer')
    p.add_argument('fort14')
    p.add_argument('--basemap', default='osm', choices=sorted(TILE_PROVIDERS) + ['none'])
    p.add_argument('--port', type=int, default=0)
    a = p.parse_args()
    v = WebMeshViewer(a.fort14, basemap=a.basemap, port=a.port, open_browser=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        v.close()


if __name__ == '__main__':
    main()
