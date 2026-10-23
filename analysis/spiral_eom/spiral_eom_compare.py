"""Compare the two spiral-arm particle equations of motion in the R8 short-box runs.

The runs differ only in <orbital_advection> particle_spiral_eom. With the gas form, a
particle born on the background flow v_0 = (v_0x, v_c - q Omega_0 x) stays on it. With
kko2020 (KKO2020 Eq. A9) it keeps its birth v_y, so its velocity along the arm relative
to the local background, w = v_y - (v_c - q Omega_0 x), grows as q Omega_0 v_0x * age.
Measured here, per run and against mass-weighted age (mage, the age kko2020 uses):
  - <w> and <u> = <v_x - v_0x>, with the kko2020 prediction for w,
  - the velocity dispersion of the particles about v_0,
  - the cross-arm position of the particles by age (the arm-potential minimum is x = 0),
  - sink mass and star formation from the history files,
  - a face-on map of gas surface density with the particles over it.

usage: python spiral_eom_compare.py [tmin_stack] [outfile.png]
  tmin_stack: stack the particle snapshots with t >= tmin_stack [default: 100]
"""
import glob
import re
import struct
import sys

import h5py
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = '/scratch/gpfs/EOST/changgoo/tigress_classic'
RUNS = {'kko2020': 'C0', 'gas': 'C3'}
# frame, from athinput.tigress_classic_spiral_short (code units: pc, km/s, pc/(km/s))
OMEGA0, QSHEAR, OMEGA_P, SINI, R0 = 0.028, 1.0, 0.014, 0.1, 8000.0
VC = R0*(OMEGA0 - OMEGA_P)
V0X = VC*SINI
LX = 1024.0
TMYR = 0.9778  # Myr per code time unit


def rundir(eom):
    return f'{BASE}/R8-spiral-short-8pc-hydro-{eom}'


def read_parbin(fname):
    """Return (time, dict of particle columns) of one parbin file."""
    with open(fname, 'rb') as fp:
        fp.readline()
        names = fp.readline().decode()[2:].split(',')[:-1]

        def rd(fmt, n=1):
            v = struct.unpack('<' + n*fmt, fp.read(n*struct.calcsize(fmt)))
            return v[0] if n == 1 else np.array(v)
        nint, nreal = rd('i'), rd('i')
        nbtotal = rd('i')
        rd('i'), rd('d', 3), rd('d', 3), rd('d', 3), rd('d', 3), rd('i', 3), rd('i')
        time = rd('d')
        rd('d'), rd('i')
        ints, reals = [], []
        for _ in range(nbtotal):
            npar, _ = rd('i'), rd('i')
            if npar > 0:
                ints.append(rd('i', npar*nint).reshape(nint, npar))
                reals.append(rd('d', npar*nreal).reshape(nreal, npar))
    cols = {n: np.array([]) for n in names}
    if ints:
        ints, reals = np.concatenate(ints, axis=1), np.concatenate(reals, axis=1)
        cols = {n: ints[i] for i, n in enumerate(names[:nint])}
        cols.update({n: reals[i] for i, n in enumerate(names[nint:])})
    return time, cols


def read_hst(fname):
    names, rows = None, []
    for line in open(fname):
        if line.startswith('# ['):
            names = re.findall(r'\[\d+\]=(\S+)', line)
        elif not line.startswith('#') and line.strip():
            rows.append([float(x) for x in line.split()])
    d = np.array(rows)
    return {n: d[:, i] for i, n in enumerate(names)}


def gas_surface_density(fname):
    """Face-on gas surface density (Msun/pc^2 up to the code density unit) of an athdf."""
    with h5py.File(fname, 'r') as f:
        dvar = list(f.attrs['VariableNames']).index(b'rho')
        rho = f['prim'][dvar]
        loc = f['LogicalLocations'][:]
        nb = f.attrs['MeshBlockSize']
        nx = f.attrs['RootGridSize']
        dz = (f.attrs['RootGridX3'][1] - f.attrs['RootGridX3'][0])/nx[2]
        time = f.attrs['Time']
    sig = np.zeros((nx[1], nx[0]))
    for b in range(rho.shape[0]):
        i0, j0 = loc[b, 0]*nb[0], loc[b, 1]*nb[1]
        sig[j0:j0+nb[1], i0:i0+nb[0]] += rho[b].sum(axis=0)*dz
    return time, sig


def stack(eom, tmin):
    """Particle columns of every snapshot with t >= tmin, with w and u added."""
    out = {k: [] for k in ('x', 'z', 'u', 'w', 'vz', 'mage', 'mass')}
    for fn in sorted(glob.glob(f'{rundir(eom)}/TIGRESS.out3.*.par0.parbin')):
        t, p = read_parbin(fn)
        if t < tmin or len(p['pid']) == 0:
            continue
        out['x'].append(p['x1'])
        out['z'].append(p['x3'])
        out['u'].append(p['v1'] - V0X)
        out['w'].append(p['v2'] - (VC - QSHEAR*OMEGA0*p['x1']))
        out['vz'].append(p['v3'])
        out['mage'].append(p['mage'])
        out['mass'].append(p['mass'])
    return {k: np.concatenate(v) if v else np.array([]) for k, v in out.items()}


def binned(age, y, wgt, edges):
    mean, sig = np.full(len(edges)-1, np.nan), np.full(len(edges)-1, np.nan)
    for i in range(len(edges)-1):
        s = (age >= edges[i]) & (age < edges[i+1])
        if s.sum() > 2:
            mean[i] = np.average(y[s], weights=wgt[s])
            sig[i] = np.sqrt(np.average((y[s]-mean[i])**2, weights=wgt[s]))
    return mean, sig


def main():
    tmin = float(sys.argv[1]) if len(sys.argv) > 1 else 100.0
    outfile = sys.argv[2] if len(sys.argv) > 2 else 'spiral_eom_compare.png'
    data = {eom: stack(eom, tmin) for eom in RUNS}
    agemax = max(np.nanmax(d['mage']) if len(d['mage']) else 1.0 for d in data.values())
    edges = np.linspace(0, agemax, 16)
    ac = 0.5*(edges[1:] + edges[:-1])

    fig, axes = plt.subplots(3, 3, figsize=(15, 13))
    ax = axes[0, 0]
    for eom, c in RUNS.items():
        d = data[eom]
        if len(d['w']) == 0:
            continue
        m, s = binned(d['mage'], d['w'], d['mass'], edges)
        ax.plot(ac, m, 'o-', c=c, label=eom)
        ax.fill_between(ac, m-s, m+s, color=c, alpha=0.15)
    ax.plot(ac, QSHEAR*OMEGA0*V0X*ac, 'k--', label=r'$q\Omega_0 v_{0x}\,$age (kko2020)')
    ax.axhline(0, c='gray', lw=0.5)
    ax.set(xlabel='mass-weighted age [code time]', ylabel=r'$\langle w\rangle$ [km/s]',
           title=r'$w = v_y-(v_c-q\Omega_0 x)$, mass-weighted, $\pm1\sigma$')
    ax.legend()

    ax = axes[0, 1]
    for eom, c in RUNS.items():
        d = data[eom]
        if len(d['u']) == 0:
            continue
        m, s = binned(d['mage'], d['u'], d['mass'], edges)
        ax.plot(ac, m, 'o-', c=c, label=eom)
        ax.fill_between(ac, m-s, m+s, color=c, alpha=0.15)
    ax.axhline(0, c='gray', lw=0.5)
    ax.set(xlabel='mass-weighted age [code time]', ylabel=r'$\langle u\rangle$ [km/s]',
           title=r'$u = v_x - v_{0x}$')
    ax.legend()

    ax = axes[0, 2]
    for eom, c in RUNS.items():
        d = data[eom]
        if len(d['u']) == 0:
            continue
        for key, ls in (('u', '-'), ('w', '--'), ('vz', ':')):
            _, s = binned(d['mage'], d[key], d['mass'], edges)
            ax.plot(ac, s, ls, c=c, label=f'{eom} {key}')
    ax.set(xlabel='mass-weighted age [code time]', ylabel=r'$\sigma$ [km/s]',
           title='velocity dispersion about the mean')
    ax.legend(fontsize=8, ncol=2)

    # cross-arm position by age: the gas crosses the arm at v_0x, so the age gradient
    # across the arm should be the same for both forms unless x itself is affected
    for col, (eom, c) in enumerate(RUNS.items()):
        ax = axes[1, col]
        d = data[eom]
        if len(d['x']):
            h = ax.hist2d(d['x'], d['mage'], bins=[64, 30], weights=d['mass'],
                          cmap='viridis', norm=matplotlib.colors.LogNorm())
            plt.colorbar(h[3], ax=ax, label='mass')
        ax.set(xlabel='x [pc] (arm minimum at x = 0)', ylabel='mass-weighted age',
               title=f'{eom}: particles, t >= {tmin:g}')

    ax = axes[1, 2]
    for eom, c in RUNS.items():
        d = data[eom]
        for (a0, a1), ls in zip(((0, 10), (10, 30), (30, 1e9)), ('-', '--', ':')):
            s = (d['mage'] >= a0) & (d['mage'] < a1)
            if s.sum() < 3:
                continue
            hh, xe = np.histogram(d['x'][s], bins=32, range=(-LX/2, LX/2),
                                  weights=d['mass'][s], density=True)
            ax.step(0.5*(xe[1:]+xe[:-1]), hh, ls, c=c, where='mid',
                    label=f'{eom} age {a0}-{a1 if a1 < 1e9 else "max"}')
    ax.set(xlabel='x [pc]', ylabel='mass pdf', title='cross-arm profile by age')
    ax.legend(fontsize=7)

    ax = axes[2, 0]
    for eom, c in RUNS.items():
        h = read_hst(f'{rundir(eom)}/TIGRESS.hst')
        ax.plot(h['time'], h['msink'], c=c, label=f'{eom} msink')
        ax.plot(h['time'], h['mass'], c=c, ls='--', label=f'{eom} gas mass')
    ax.set(xlabel='time [code]', ylabel='history value', yscale='log',
           title='sink and gas mass (history units)')
    ax.legend(fontsize=8)

    for col, (eom, c) in enumerate(RUNS.items(), start=1):
        ax = axes[2, col]
        fh = sorted(glob.glob(f'{rundir(eom)}/TIGRESS.out2.*.athdf'))
        fp = sorted(glob.glob(f'{rundir(eom)}/TIGRESS.out3.*.par0.parbin'))
        if not fh or not fp:
            continue
        t, sig = gas_surface_density(fh[-1])
        tp, p = read_parbin(fp[-1])
        ax.imshow(sig, origin='lower', extent=(-LX/2, LX/2, -LX/2, LX/2), cmap='Greys',
                  norm=matplotlib.colors.LogNorm(vmin=max(sig.min(), 1e-2*sig.max())))
        if len(p['pid']):
            sc = ax.scatter(p['x1'], p['x2'], s=3+30*(p['mass']/p['mass'].max()),
                            c=p['mage'], cmap='plasma', vmin=0, vmax=agemax, lw=0)
            plt.colorbar(sc, ax=ax, label='mass-weighted age')
        ax.set(xlabel='x [pc]', ylabel='y [pc]',
               title=f'{eom}: t = {t:.1f} (gas), {tp:.1f} (particles)')

    fig.suptitle(f'R8 spiral arm, F = 0.1, no SNe: particle_spiral_eom kko2020 vs gas '
                 f'(v_c = {VC:.0f}, v_0x = {V0X:.1f} km/s; 1 code time = {TMYR} Myr)')
    fig.tight_layout()
    fig.savefig(outfile, dpi=110)
    print(f'wrote {outfile}')

    # numbers for the record
    for eom in RUNS:
        d = data[eom]
        if len(d['w']) == 0:
            print(f'{eom}: no particles at t >= {tmin}')
            continue
        A = np.vstack([d['mage'], np.ones_like(d['mage'])]).T
        sw = np.sqrt(d['mass'])
        slope, icpt = np.linalg.lstsq(A*sw[:, None], d['w']*sw, rcond=None)[0]
        print(f'{eom}: {len(d["w"])} particle-snapshots, dw/dage = {slope:.4f} '
              f'(kko2020 prediction {QSHEAR*OMEGA0*V0X:.4f}), w(0) = {icpt:.2f} km/s')


if __name__ == '__main__':
    main()
