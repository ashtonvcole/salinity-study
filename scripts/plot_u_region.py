"""plot_u_region.py

Plot ADCIRC/DGSWEM fort.64 velocity magnitude near a point of interest, one
figure per run:

    left : peak |u| over the whole run at each node (symlog color scale)
    right: regional max and median |u| versus time

With several runs (e.g. different time steps) an overlay of the regional max
|u| is also written, and the map color scale is shared so the maps compare.

    python plot_u_region.py runs/dt1 runs/dt05 runs/dt025 \
        --labels "dt=1 s" "dt=0.5 s" "dt=0.25 s" --outdir plots/dt_sweep

Each run directory must contain fort.64. fort.64 is assumed to be fixed-width
ASCII (as written by ADCIRC/DGSWEM), so records are located by byte offset and
only the nodes in the region are parsed; the layout is read from the header.
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.colors
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INTERP = os.path.join(HERE, '..', 'meshes', '120m_cut', 'texas_coast_interp')


def cpp(lon, lat, lon0, lat0, R):
    """Carte parallelogrammatique projection (degrees in, meters out)."""
    return (R * np.radians(lon - lon0) * np.cos(np.radians(lat0)),
            R * np.radians(lat))


def read_layout(path):
    """Parse the fort.64 header. Returns number of records, nodes, output
    interval (s), columns per node, and byte offsets.
    """
    with open(path, 'rb') as f:
        lines = [f.readline() for _ in range(4)]
    nrec, nnode, dt_out, _, ncol = lines[1].split()[:5]
    layout = dict(nrec=int(nrec), nnode=int(nnode), dt_out=float(dt_out),
                  ncol=int(ncol), base=len(lines[0]) + len(lines[1]),
                  rec_hdr=len(lines[2]), line=len(lines[3]))
    expected = layout['base'] + layout['nrec'] * (
        layout['rec_hdr'] + layout['nnode'] * layout['line'])
    size = os.path.getsize(path)
    if size != expected:
        # A run that did not finish has fewer records; use what is there
        full = (size - layout['base']) // (
            layout['rec_hdr'] + layout['nnode'] * layout['line'])
        print(f'{path}: size implies {full} records, header says '
              f'{layout["nrec"]}; using {full}')
        layout['nrec'] = int(full)
    return layout


def read_region(path, nodes, reader='fixed'):
    """Speed |u| (nrec, len(nodes)) at the given 0-based fort.64 nodes, which
    must be sorted ascending.

    reader='fixed': one sequential pass; each record is read into a reused
        buffer and only the requested fixed-width rows are parsed. No mmap,
        which suits parallel file systems such as Lustre.
    reader='adcircxtools': adcircxtools.io.TimeSeriesBuffer, which parses
        every node of every record (slower) but does not assume fixed width.
    """
    lay = read_layout(path)
    speed = np.empty((lay['nrec'], len(nodes)))
    if reader == 'adcircxtools':
        import adcircxtools as at
        mask = np.zeros(lay['nnode'], dtype=bool)
        mask[nodes] = True
        with at.io.TimeSeriesBuffer(path) as b:
            for k in range(lay['nrec']):
                _, _, dat = b.read_step(mask)
                speed[k] = np.hypot(dat[:, 0], dat[:, 1])
    else:
        body = np.empty(lay['nnode'] * lay['line'], dtype=np.uint8)
        with open(path, 'rb', buffering=0) as f:
            f.seek(lay['base'])
            for k in range(lay['nrec']):
                f.seek(lay['rec_hdr'], os.SEEK_CUR)  # Skip record header
                if f.readinto(body) != body.size:
                    raise IOError(f'{path}: truncated record {k}')
                rows = body.reshape(lay['nnode'], lay['line'])[nodes]
                v = np.fromstring(rows.tobytes().decode(), sep=' ').reshape(
                    len(nodes), lay['ncol'] + 1)  # node number + data columns
                speed[k] = np.hypot(v[:, 1], v[:, 2])
    t_days = (np.arange(lay['nrec']) + 1) * lay['dt_out'] / 86400.0
    return t_days, speed, lay


def plot_run(label, t, speed, x_km, y_km, elems, node_index, n_interp, vmax,
             center_km, radius_km, marks, out_path, fort64):
    peak = np.zeros(n_interp)
    peak[node_index] = speed.max(0)
    tri = mtri.Triangulation(x_km, y_km, elems)

    fig, ax = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    m = ax[0].tripcolor(
        tri, peak, shading='gouraud', cmap='magma',
        norm=matplotlib.colors.SymLogNorm(0.1, vmin=0, vmax=vmax))
    ax[0].set_xlim(center_km[0] - radius_km, center_km[0] + radius_km)
    ax[0].set_ylim(center_km[1] - radius_km, center_km[1] + radius_km)
    ax[0].set_aspect('equal')
    ax[0].set_xlabel('CPP x (km)')
    ax[0].set_ylabel('CPP y (km)')
    ax[0].set_title(f'{label}: peak |u| in time')
    cb = fig.colorbar(m, ax=ax[0], label='m/s')
    ticks = [0, 0.1, 1, 10, 100]
    cb.set_ticks([v for v in ticks if v <= vmax])

    ax[1].plot(t, speed.max(1), c='k', lw=1.2, label='regional max')
    ax[1].plot(t, np.median(speed, 1), c='tab:blue', lw=1, label='regional median')
    for mk in marks:
        ax[1].axvline(mk, c='r', ls='--', lw=0.8)
    ax[1].set_yscale('symlog', linthresh=0.1)
    ax[1].set_ylim(0, max(100, 1.5 * speed.max()))
    ax[1].set_xlabel('t (days)')
    ax[1].set_ylabel('|u| (m/s)')
    ax[1].set_title(f'peak |u| across region')
    ax[1].legend()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('runs', nargs='+', help='Run directories containing fort.64')
    p.add_argument('--labels', nargs='+', help='One label per run (default: directory name)')
    p.add_argument('--outdir', default='.', help='Output directory for PNGs')
    p.add_argument('--interp-dir', default=DEFAULT_INTERP,
                   help='Directory with interp_coordinates/elements/node_map .npy')
    p.add_argument('--center', nargs=2, type=float, default=(-178108.4, 3164354.0),
                   metavar=('X_M', 'Y_M'), help='Region center in CPP meters')
    p.add_argument('--radius-km', type=float, default=15.0)
    p.add_argument('--cpp', nargs=3, type=float, default=(-94.5, 29.0, 6378206.4),
                   metavar=('LON0', 'LAT0', 'R'), help='CPP projection parameters')
    p.add_argument('--reader', choices=('fixed', 'adcircxtools'), default='fixed',
                   help='fort.64 parser: fast fixed-width sequential read, or '
                        'adcircxtools TimeSeriesBuffer (default: fixed)')
    p.add_argument('--vmax', type=float, help='Color scale maximum (default: max over runs)')
    p.add_argument('--mark-days', nargs='*', type=float, default=[],
                   help='Draw vertical lines at these times (days)')
    args = p.parse_args()

    if args.labels and len(args.labels) != len(args.runs):
        p.error('--labels needs one entry per run')
    labels = args.labels or [os.path.basename(os.path.normpath(r)) for r in args.runs]
    os.makedirs(args.outdir, exist_ok=True)

    coords = np.load(os.path.join(args.interp_dir, 'interp_coordinates.npy'))
    elems = np.load(os.path.join(args.interp_dir, 'interp_elements.npy'))
    node_map = np.load(os.path.join(args.interp_dir, 'interp_node_map.npy'))
    x, y = cpp(coords[:, 0], coords[:, 1], *args.cpp)
    in_region = np.hypot(x - args.center[0], y - args.center[1]) < args.radius_km * 1e3
    # node_map[i] = interpolation-mesh index of fort.64 node i, or -1
    fort_nodes = np.where((node_map != -1) & in_region[np.maximum(node_map, 0)])[0]
    node_index = node_map[fort_nodes]
    print(f'{len(fort_nodes)} fort.64 nodes in region')

    results = []
    for run, label in zip(args.runs, labels):
        path = os.path.join(run, 'fort.64')
        print(f'reading {path} ...')
        t, speed, lay = read_region(path, fort_nodes, args.reader)
        print(f'  {label}: {lay["nrec"]} records, peak |u| = {speed.max():.2f} m/s, '
              f'at t = {t[speed.max(1).argmax()]:.2f} d')
        results.append((label, t, speed))

    vmax = args.vmax or max(s.max() for _, _, s in results)
    center_km = (args.center[0] / 1e3, args.center[1] / 1e3)
    for (label, t, speed), run in zip(results, args.runs):
        safe = ''.join(c if c.isalnum() or c in '-_.' else '_' for c in label)
        out = os.path.join(args.outdir, f'u_mag_region_{safe}.png')
        plot_run(label, t, speed, x / 1e3, y / 1e3, elems, node_index, len(coords),
                 vmax, center_km, args.radius_km, args.mark_days, out,
                 os.path.join(run, 'fort.64'))
        print(f'wrote {out}')

    if len(results) > 1:
        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        for label, t, speed in results:
            ax.plot(t, speed.max(1), lw=1.2, label=label)
        ax.set_yscale('symlog', linthresh=0.1)
        ax.set_ylim(0, None)
        ax.set_xlabel('t (days)')
        ax.set_ylabel('|u| (m/s)')
        ax.set_title(f'peak |u| across region')
        ax.legend()
        out = os.path.join(args.outdir, 'u_mag_region_compare.png')
        fig.savefig(out, dpi=150)
        print(f'wrote {out}')


if __name__ == '__main__':
    main()
