"""Run the docs/gps-calibrated-pdr.md test on a Sensor Logger recording.

    .venv/bin/python tools/run_gps_test.py <export.zip | recording folder> [--check | --force]

A zip is unpacked to Data/<zip name>/. pdr_gps.ipynb itself is not modified: a copy is
executed and saved, with its plots, to <recording>/results/. --check only validates.
--force runs a recording that failed the GPS quality check, with looser GPS filters (LOOSE);
its numbers only mean something if GPS speed was checked another way (e.g. against GPS
positions). They go to <recording>/results-forced/.
"""
import argparse, sys, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
NEED = {
    'Accelerometer': ['x', 'y', 'z'],
    'Orientation': ['qx', 'qy', 'qz', 'qw'],
    'Barometer': ['relativeAltitude'],
    'Pedometer': ['steps'],
    'Location': ['latitude', 'longitude', 'speed', 'bearing', 'horizontalAccuracy', 'speedAccuracy'],
}

LOOSE = {  # notebook text -> replacement, --force only
    'speedAccuracy.between(0, 0.5)': 'speedAccuracy.between(0, 2)',
    'bearingAccuracy.between(0, 20)': 'bearingAccuracy.between(0, 90)',
}


def unpack(zp):
    dest = ROOT / 'Data' / zp.stem
    if dest.exists() and any(dest.iterdir()):
        sys.exit(f'{dest} already has files. Pass that folder instead, or rename the zip.')
    with zipfile.ZipFile(zp) as z:
        csvs = [m for m in z.infolist() if m.filename.lower().endswith('.csv') and '__MACOSX' not in m.filename]
        names = [Path(m.filename).name for m in csvs]
        if not csvs or len(set(names)) != len(names):
            sys.exit(f'Expected one recording of CSV files in {zp.name}, found: {[m.filename for m in csvs]}')
        dest.mkdir(parents=True, exist_ok=True)
        for m, n in zip(csvs, names):
            (dest / n).write_bytes(z.read(m))
    return dest


def check(d):
    err, warn, df = [], [], {}
    for name, cols in NEED.items():
        p = d / f'{name}.csv'
        if not p.exists():
            err.append(f'{name}.csv is missing')
            continue
        x = df[name] = pd.read_csv(p)
        miss = [c for c in ['seconds_elapsed', *cols] if c not in x]
        if miss:
            err.append(f'{name}.csv has no column {miss}')
        elif x.empty:
            err.append(f'{name}.csv is empty')
        elif not x.seconds_elapsed.is_monotonic_increasing:
            err.append(f'{name}.csv timestamps go backwards')
        elif x[cols].isna().any().any():
            warn.append(f'{name}.csv has blank values')
    if err:
        return err, warn

    ori, gps = df['Orientation'], df['Location']
    t = ori.seconds_elapsed
    fs, dur = 1 / np.median(np.diff(t)), t.iloc[-1] - t.iloc[0]
    good = (gps.horizontalAccuracy < 15) & gps.speedAccuracy.between(0, 0.5) & (gps.speed >= 0)
    print(f'{dur / 60:.1f} min, {fs:.0f} Hz, {len(gps)} GPS fixes, {good.mean() * 100:.0f} % good, '
          f'longest gap between good fixes {np.diff(gps.seconds_elapsed[good]).max() if good.sum() > 1 else np.nan:.0f} s')
    if good.sum() < 60:
        err.append(f'only {good.sum()} good GPS fixes, too few to calibrate')
    if fs < 45:
        warn.append(f'{fs:.0f} Hz is below the 50-100 Hz in the protocol')
    if dur < 600:
        warn.append('under 10 min: the 600 s duty-cycle row will mean nothing')
    if np.diff(t).max() > 1:
        warn.append(f'motion data has a {np.diff(t).max():.1f} s gap')
    if gps.seconds_elapsed.iloc[0] < t.iloc[0] - 1:
        warn.append('first GPS fix is older than the recording (cached fix)')
    if (d / 'Gravity.csv').exists():
        g = pd.read_csv(d / 'Gravity.csv')
        gi = np.column_stack([np.interp(t, g.seconds_elapsed, g[c]) for c in 'xyz'])
        up = np.median(Rotation.from_quat(ori[['qx', 'qy', 'qz', 'qw']].values).apply(gi)[:, 2])
        if up > 0:
            warn.append('gravity points up: not raw iOS sign, so the notebook will flip the acceleration')
        if not 9 < abs(up) < 10.5:
            warn.append(f'median world-vertical gravity is {up:.2f}, expected about -9.8 m/s^2')
    else:
        warn.append('no Gravity.csv, so acceleration sign and units are unchecked')
    return err, warn


def run(d, force=False):
    import nbformat
    from nbclient import NotebookClient
    from nbconvert import HTMLExporter

    nb = nbformat.read(ROOT / 'pdr_gps.ipynb', as_version=4)
    cells = [c for c in nb.cells if c.cell_type == 'code' and c.source.startswith('DataFolder = ')]
    if len(cells) != 1:
        sys.exit('pdr_gps.ipynb changed: expected one cell starting with "DataFolder = "')
    lines = cells[0].source.split('\n')
    rel = d.relative_to(ROOT) if d.is_relative_to(ROOT) else d   # no home path in reports that get shared
    lines[0] = f'DataFolder = {str(rel) + "/"!r}'
    cells[0].source = '\n'.join(lines)

    if force:
        for old, new in LOOSE.items():
            hits = [c for c in nb.cells if c.cell_type == 'code' and old in c.source]
            if len(hits) != 1:
                sys.exit(f'pdr_gps.ipynb changed: expected one cell with "{old}"')
            hits[0].source = hits[0].source.replace(old, new)
        nb.cells.insert(0, nbformat.v4.new_markdown_cell(
            f'# FORCED RUN: outside the GPS filter in the test doc\nToo few fixes passed the quality check. Read the notes in `docs/` before using these numbers. Loosened filters: `{LOOSE}`'))

    out = d / ('results-forced' if force else 'results')
    out.mkdir(exist_ok=True)
    try:
        NotebookClient(nb, timeout=900, kernel_name='python3', resources={'metadata': {'path': str(ROOT)}}).execute()
    finally:                                            # keep partial results if a cell fails
        nbformat.write(nb, out / 'pdr_gps.ipynb')
        (out / 'pdr_gps.html').write_text(HTMLExporter().from_notebook_node(nb)[0])
    for c in nb.cells:
        for o in c.get('outputs', []):
            if o.output_type == 'stream':
                print(o.text.rstrip())
    print(f'\nplots: {out / "pdr_gps.html"}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('recording', type=Path)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    src = a.recording.expanduser().resolve()
    if not src.exists():
        sys.exit(f'{src} not found')
    d = unpack(src) if src.suffix.lower() == '.zip' else src
    err, warn = check(d)
    for w in warn:
        print('WARN ', w)
    quality_only = all('good GPS fixes' in e for e in err)
    if err and not (a.force and quality_only):
        sys.exit('\n'.join('ERROR ' + e for e in err))
    print('FORCED, outside the GPS filter: ' + '; '.join(err) if err else 'recording OK')
    if not a.check:
        run(d, force=bool(err))
