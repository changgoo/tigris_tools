"""Movie of the R8 short-box spiral-arm runs, kko2020 and gas particle equations side by side.

Each frame: face-on gas surface density of both runs with the particles over it (colour:
mass-weighted age, size: mass), and w = v_y - (v_c - q Omega_0 x) against age for both
runs, with the kko2020 prediction q Omega_0 v_0x * age.

usage: python spiral_eom_movie.py [nproc]
  frames -> $BASE/spiral_eom_movie/*.png, movie -> $BASE/spiral_eom_movie.mp4
"""
import glob
import os
import subprocess
import sys
from multiprocessing import Pool

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from spiral_eom_compare import (BASE, LX, OMEGA0, QSHEAR, RUNS, V0X, VC,
                                gas_surface_density, read_parbin, rundir)

OUTDIR = f'{BASE}/spiral_eom_movie'
AGEMAX = 300.0
# initial (uniform) face-on surface density, to normalize the maps
SIG0 = {e: gas_surface_density(f'{rundir(e)}/TIGRESS.out2.00000.athdf')[1].mean()
        for e in RUNS}


def frame(num):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), layout='constrained',
                             gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    for ax, (eom, c) in zip(axes[:2], RUNS.items()):
        t, sig = gas_surface_density(f'{rundir(eom)}/TIGRESS.out2.{num:05d}.athdf')
        sig = sig/SIG0[eom]
        _, p = read_parbin(f'{rundir(eom)}/TIGRESS.out3.{num:05d}.par0.parbin')
        im = ax.imshow(sig, origin='lower', extent=(-LX/2, LX/2, -LX/2, LX/2),
                       cmap='Greys', norm=matplotlib.colors.LogNorm(vmin=1e-2, vmax=10))
        ax.axvline(0, c='C2', lw=0.8, ls='--')
        if len(p['pid']):
            ax.scatter(p['x1'], p['x2'], s=4+40*np.sqrt(p['mass']/1e6), c=p['mage'],
                       cmap='plasma', vmin=0, vmax=AGEMAX, lw=0.3, edgecolors='w')
            w = p['v2'] - (VC - QSHEAR*OMEGA0*p['x1'])
            axes[2].scatter(p['mage'], w, s=6, c=c, alpha=0.6, label=f'{eom} ({len(w)})')
        ax.set(xlabel='x [pc] (arm minimum dashed)', ylabel='y [pc]',
               title=f'particle_spiral_eom = {eom}')
    fig.colorbar(im, ax=axes[1], label=r'$\Sigma_{\rm gas}/\Sigma_{\rm gas}(t=0)$',
                 shrink=0.8, pad=0.01)
    a = np.linspace(0, AGEMAX, 2)
    axes[2].plot(a, QSHEAR*OMEGA0*V0X*a, 'k--', lw=1,
                 label=r'$q\Omega_0 v_{0x}\,$age')
    axes[2].axhline(0, c='gray', lw=0.5)
    axes[2].set(xlim=(0, AGEMAX), ylim=(-60, 120), xlabel='mass-weighted age [code time]',
                ylabel=r'$w = v_y-(v_c-q\Omega_0 x)$ [km/s]',
                title='velocity along the arm relative to the gas background')
    axes[2].legend(loc='upper left', fontsize=9)
    fig.suptitle(f'R8 spiral arm, F = 0.1, no SNe   t = {t:6.1f}  '
                 '(particle colour: age, 0-300)')
    fig.savefig(f'{OUTDIR}/frame.{num:05d}.png', dpi=90)
    plt.close(fig)


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    os.makedirs(OUTDIR, exist_ok=True)
    nums = sorted(set.intersection(*[
        {int(f.split('.')[-2]) for f in glob.glob(f'{rundir(e)}/TIGRESS.out2.*.athdf')}
        for e in RUNS]))
    with Pool(nproc) as pool:
        pool.map(frame, nums)
    out = f'{BASE}/spiral_eom_movie.mp4'
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-r', '15', '-f', 'image2',
                    '-pattern_type', 'glob', '-i', f'{OUTDIR}/frame.*.png',
                    '-pix_fmt', 'yuv420p', '-vcodec', 'libx264',
                    '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2', out], check=True)
    print(f'wrote {out} ({len(nums)} frames)')


if __name__ == '__main__':
    main()
