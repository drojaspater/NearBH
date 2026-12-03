#!/usr/bin/env python3
"""Convert a KHARMA .phdf snapshot (a=0, MKS) into the iharm3d HDF5 format read by igrmonty.

Adapted from convert() in synchrotron/scripts/run-igrmonty-synch.py (feature/synchrotron).
Works for magnetized and unmagnetized snapshots (B is set to zero if the file has no B).
"""
import argparse
from pathlib import Path
import h5py
import numpy as np
import pyharm
from pyharm.io.iharm3d_header import write_hdr


def convert(src, dst):
    dump = pyharm.load_dump(str(src))
    if str(dump['coordinates']).lower() != 'mks' or float(dump['a']) != 0:
        raise ValueError('Only a=0 MKS snapshots are supported')
    shape = np.asarray(dump['RHO']).shape
    try:
        B = np.moveaxis(np.asarray(dump['B']), 0, -1)
    except Exception:
        B = np.zeros(shape + (3,))
    prims = np.concatenate([np.stack([np.asarray(dump[k]) for k in ('RHO', 'UU', 'U1', 'U2', 'U3')], axis=-1), B],
                           axis=-1).astype(np.float64)
    if not np.isfinite(prims).all() or np.any(prims[..., :2] <= 0):
        raise ValueError('Non-finite primitives or non-positive rho/u')
    dump.params.update(n_prim=8, prim_names=['RHO', 'UU', 'U1', 'U2', 'U3', 'B1', 'B2', 'B3'])
    with h5py.File(dst, 'w') as f:
        write_hdr(dump.params, f)
        f['prims'] = prims
        f['t'] = float(dump['t'])
        f['dt'] = float(dump.params.get('dt', .1))
        f['header/has_electrons'] = np.int32(0)
        f['header/has_radiation'] = np.int32(0)
        f.require_group('extras')
    print(f'{src} -> {dst}: grid {shape}, t = {float(dump["t"]):g}, max|B| = {np.abs(B).max():.3g}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phdf', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    convert(a.phdf, a.out)
