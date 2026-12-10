"""plot_hot_nodes.py

Map the nodes with unrealistically large fort.64 velocities.

    top   : overview of the mesh (bathymetry) with the persistent spike nodes
            marked and the zoom windows boxed
    below : one zoom per cluster of persistent nodes, on local bathymetry and
            element edges, labeled with node number and peak |u|

A "persistent" node exceeds --threshold m/s in at least --min-records output
records; "other" nodes exceed it in fewer records (mostly dry-node flags).

    python plot_hot_nodes.py runs/9days_evap meshes/120m_cut/fort.14 \
        --out plots/9days_evap/hot_nodes_overview.png

The full-mesh scan of fort.64 and the fort.14 parse are cached in --cache, so
rerunning to adjust the figure is fast. Node numbers are 1-based, as in
fort.14. Depth dp follows the ADCIRC convention: positive below datum,
negative above (land).
"""

import argparse
import os
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_u_region import read_layout  # noqa: E402

# Zoom windows: title, 1-based nodes shown, half-width in degrees of latitude.
# Titles are approximate place names; the coordinates are what is certain.
ZOOMS = [
    ('Matagorda ship channel, TX', [1214728, 1245673], 0.012),
    ('Minas Basin, Bay of Fundy', [291684], 0.06),
    ('Passamaquoddy Bay area', [380402, 387283], 0.05),
    ('Outer Bay of Fundy', [470218, 470219, 470234], 0.07),
    ('Bahamas', [1333255], 0.05),
    ('Havana, Cuba', [1491192, 1496411, 1506616], 0.08),
    ('SE Massachusetts', [527495], 0.06),
    ('Cape Cod, MA', [569618], 0.07),
    ('Calcasieu Pass, LA', [1085864, 1085865], 0.03),
]

# Offsets (points) of the zoom letters on the overview, where windows crowd
LABEL_OFFSETS = {'A': (-25, 22), 'B': (30, 12), 'C': (-40, 25), 'D': (38, -28),
                 'E': (18, 26), 'F': (-22, -26), 'G': (-42, -14), 'H': (-42, 18),
                 'I': (-10, 30)}


def load_pal(path, name='TopoBlueGreen'):
    """Matplotlib colormap from an SMS/FigureGen .pal file: a header, a line
    `"name" N`, one more line, then N rows of `fraction R G B`."""
    with open(path) as f:
        lines = [ln.split() for ln in f.read().splitlines() if ln.strip()]
    start = next(i for i, t in enumerate(lines) if t[0].startswith('"'))
    n = int(lines[start][-1])
    rows = np.array([[float(v) for v in t[:4]] for t in lines[start + 2:start + 2 + n]])
    return mcolors.LinearSegmentedColormap.from_list(
        name, [(r[0], tuple(r[1:] / 255.0)) for r in rows])


def load_mesh(path):
    with open(path) as f:
        f.readline()
        ne, nn = map(int, f.readline().split()[:2])
        nodes = np.loadtxt(f, max_rows=nn)
        elems = np.loadtxt(f, max_rows=ne, usecols=(2, 3, 4), dtype=np.int32) - 1
    return nodes[:, 1], nodes[:, 2], nodes[:, 3], elems


def scan_fort64(path, threshold):
    """One sequential pass: peak |u| and number of records above threshold."""
    lay = read_layout(path)
    n = lay['nnode']
    peak = np.zeros(n)
    nexc = np.zeros(n, dtype=np.int32)
    body = np.empty(n * lay['line'], dtype=np.uint8)
    t0 = time.time()
    with open(path, 'rb', buffering=0) as f:
        f.seek(lay['base'])
        for k in range(lay['nrec']):
            f.seek(lay['rec_hdr'], os.SEEK_CUR)
            if f.readinto(body) != body.size:
                raise IOError(f'{path}: truncated record {k}')
            v = np.fromstring(body.tobytes().decode(), sep=' ').reshape(
                n, lay['ncol'] + 1)
            s = np.hypot(v[:, 1], v[:, 2])
            peak = np.maximum(peak, s)
            nexc += s > threshold
            if k % 50 == 0:
                print(f'  record {k}/{lay["nrec"]} ({time.time() - t0:.0f} s)')
    return peak, nexc


def aspect(lat):
    return 1.0 / np.cos(np.radians(lat))


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('run', help='Run directory containing fort.64')
    p.add_argument('fort14', help='fort.14 of the mesh')
    p.add_argument('--out', default='hot_nodes_overview.png')
    p.add_argument('--cache', default='hot_nodes_cache.npz')
    p.add_argument('--palette', default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', 'plots', 'palettes',
        'TopoBlueGreen.pal'), help='SMS .pal color palette for elevation')
    p.add_argument('--threshold', type=float, default=10.0, help='m/s')
    p.add_argument('--min-records', type=int, default=10)
    args = p.parse_args()

    if os.path.exists(args.cache):
        c = np.load(args.cache)
        lon, lat, dp, el = c['lon'], c['lat'], c['dp'], c['el']
        peak, nexc = c['peak'], c['nexc']
        assert c['threshold'] == args.threshold, 'cache used a different threshold'
    else:
        print('reading fort.14 ...')
        lon, lat, dp, el = load_mesh(args.fort14)
        print('scanning fort.64 ...')
        peak, nexc = scan_fort64(os.path.join(args.run, 'fort.64'), args.threshold)
        np.savez(args.cache, lon=lon, lat=lat, dp=dp, el=el, peak=peak,
                 nexc=nexc, threshold=args.threshold)

    persistent = np.where(nexc >= args.min_records)[0]
    other = np.where((peak > args.threshold) & (nexc < args.min_records))[0]
    print(f'{len(persistent)} persistent, {len(other)} other nodes above '
          f'{args.threshold:g} m/s')
    shown = {n - 1 for _, nodes, _ in ZOOMS for n in nodes}
    missing = set(persistent) - shown
    if missing:
        print('persistent nodes without a zoom:', sorted(m + 1 for m in missing))

    # Elevation z = -dp (m): ocean blue, land green, shoreline at the middle
    cmap = load_pal(args.palette)
    norm = mcolors.TwoSlopeNorm(0, vmin=-4000, vmax=300)
    zoom_norm = mcolors.TwoSlopeNorm(0, vmin=-30, vmax=10)
    fig = plt.figure(figsize=(16, 21), constrained_layout=True)
    ncols = 3
    nrows = -(-len(ZOOMS) // ncols)
    gs = fig.add_gridspec(nrows + 1, ncols, height_ratios=[1.45] + [1] * nrows)

    # Overview (two columns wide) with a table of the persistent nodes beside it
    ax = fig.add_subplot(gs[0, :2])
    sub = np.arange(0, len(lon), 6)
    sc = ax.scatter(lon[sub], lat[sub], c=-dp[sub], s=2, cmap=cmap, norm=norm,
                    rasterized=True, linewidths=0)
    ax.scatter(lon[other], lat[other], s=14, facecolors='none',
               edgecolors='0.25', linewidths=0.6,
               label=f'other nodes > {args.threshold:g} m/s ({len(other)}, mostly dry)')
    ax.scatter(lon[persistent], lat[persistent], s=30, c='red', marker='o',
               edgecolors='k', linewidths=0.5,
               label=f'persistent: > {args.threshold:g} m/s in ≥ {args.min_records} '
                     f'records ({len(persistent)})')
    ax.set_aspect(aspect(np.median(lat)))
    ax.set_xlabel('Longitude (°)')
    ax.set_ylabel('Latitude (°)')
    ax.set_title('Nodes with unrealistic fort.64 velocities (9-day run, 3000 s output)')
    ax.legend(loc='lower right', framealpha=0.95)
    fig.colorbar(sc, ax=ax, label='elevation z = −dp (m)', shrink=0.8, pad=0.01)

    # Zooms
    zoom_axes = []
    for i, (title, nodes, half) in enumerate(ZOOMS):
        letter = chr(ord('A') + i)
        idx = np.array(nodes) - 1
        clon, clat = lon[idx].mean(), lat[idx].mean()
        hx = half * aspect(clat)
        # Letter on the overview, offset by hand where windows crowd together
        off = LABEL_OFFSETS.get(letter, (0, 16))
        ax.annotate(letter, (clon, clat), xytext=off, textcoords='offset points',
                    ha='center', va='center', fontsize=12, fontweight='bold',
                    arrowprops=dict(arrowstyle='-', color='k', lw=0.8),
                    bbox=dict(boxstyle='round,pad=0.15', fc='w', ec='k', lw=0.6))

        a = fig.add_subplot(gs[1 + i // ncols, i % ncols])
        zoom_axes.append(a)
        win = ((lon > clon - hx) & (lon < clon + hx)
               & (lat > clat - half) & (lat < clat + half))
        sel = win[el].any(axis=1)
        tri = mtri.Triangulation(lon, lat, el[sel])
        a.tripcolor(tri, -dp, cmap=cmap, norm=zoom_norm, shading='gouraud', rasterized=True)
        if half < 0.03:  # Element edges only when they can be resolved
            a.triplot(tri, c='k', lw=0.25, alpha=0.5)
        o = other[win[other]]
        a.scatter(lon[o], lat[o], s=60, facecolors='none', edgecolors='0.2', lw=1)
        for n in o[np.argsort(-peak[o])][:3]:  # Strongest other nodes only
            a.annotate(f'{n + 1}: {peak[n]:.0f} m/s', (lon[n], lat[n]), xytext=(6, 6),
                       textcoords='offset points', fontsize=7, color='0.15',
                       bbox=dict(boxstyle='round,pad=0.1', fc='w', ec='none', alpha=0.7))
        pn = [n - 1 for n in nodes]
        a.scatter(lon[pn], lat[pn], s=70, facecolors='none', edgecolors='red', lw=1.8)
        # Labels go to different corners, west to east, so neighbors don't overlap
        corners = [(-1, -1), (1, 1), (1, -1), (-1, 1)]
        for k, n in enumerate(sorted(pn, key=lambda m: lon[m])):
            sx, sy = corners[k % 4]
            a.annotate(f'node {n + 1}\npeak {peak[n]:.1f} m/s\n{nexc[n]} rec > {args.threshold:g}\n'
                       f'dp = {dp[n]:.2f} m',
                       (lon[n], lat[n]), xytext=(45 * sx, 45 * sy),
                       textcoords='offset points', fontsize=8,
                       ha='left' if sx > 0 else 'right', va='bottom' if sy > 0 else 'top',
                       arrowprops=dict(arrowstyle='-', color='red', lw=1),
                       bbox=dict(boxstyle='round,pad=0.25', fc='w', ec='red', alpha=0.92))
        a.set_xlim(clon - hx, clon + hx)
        a.set_ylim(clat - half, clat + half)
        a.set_aspect(aspect(clat))
        a.set_title(f'{letter}  {title}  ({clat:.3f}°N, {abs(clon):.3f}°W)', fontsize=10)
        a.tick_params(labelsize=7)
        a.ticklabel_format(useOffset=False, style='plain')

    fig.colorbar(plt.cm.ScalarMappable(norm=zoom_norm, cmap=cmap), ax=zoom_axes,
                 label='elevation z = −dp in zooms (m; green = above datum; '
                 'white = outside the mesh)', shrink=0.5, pad=0.01)

    # Table of persistent nodes
    at = fig.add_subplot(gs[0, 2])
    at.axis('off')
    letter_of = {n - 1: chr(ord('A') + i) for i, (_, nodes, _) in enumerate(ZOOMS) for n in nodes}
    rows = sorted(persistent, key=lambda n: (letter_of.get(n, '?'), -peak[n]))
    lines = ['   node   peak m/s  rec>10    dp m', '-' * 38]
    for n in rows:
        lines.append(f'{letter_of.get(n, "?")}  {n + 1:7d}  {peak[n]:8.1f}  {nexc[n]:6d}  {dp[n]:6.2f}')
    at.text(0, 1, 'Persistent spike nodes\n(> %g m/s in ≥ %d output records)\n\n' %
            (args.threshold, args.min_records) + '\n'.join(lines),
            va='top', family='monospace', fontsize=9, transform=at.transAxes)
    fig.savefig(args.out, dpi=130)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
