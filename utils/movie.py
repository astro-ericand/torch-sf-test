import yt
import numpy as np
import matplotlib.pyplot as plt

import argparse
import os
import glob
import re

try:
    from mypy import cmap
except ImportError:
    # Alternative color maps if packadge is not available.
    def cmap(name):
        if name == 'kindlemann':
            return 'viridis'
        elif name == 'coolwarm_s':
            return 'coolwarm'
        else:
            raise ValueError()

parser = argparse.ArgumentParser(
    prog='MovieMaker',
    description='Make movie of Torch run.')
parser.add_argument('dir', help='Simulation directory.')
parser.add_argument('-q', '--quantity', help='Quantity to plot.')
parser.add_argument('-f', '--overwrite',
                    action='store_true',
                    help='Overwrite already exisiting files.')
parser.add_argument('-e', '--extent', nargs=4, default=[10, -10, 10, -10],
                    help='Physical extent of movie frame')
parser.add_argument('-vmi', '--vmin', default=np.nan,
                    help='Minimim of colorbar')
parser.add_argument('-vma', '--vmax', default=np.nan,
                    help='Maximum of colorbar')
parser.add_argument('-ap', '--add_particles',
                    action='store_true',
                    help='Add particles to plot.')


def get_frame(ds, quantity, unit, width=(1.0, "unitary"), res=[512, 512]):
    sl = ds.slice('z', 0.5)
    frb = sl.to_frb(width, res)
    if unit == 'None':
        return np.array(frb[quantity])
    else:
        return np.array(frb[quantity].to(unit))


def get_time_label(ds, unit='Myr'):
    return "${0:4.3}$".format(ds.current_time.to(unit).value)+r"$\,{\rm "+unit+"}$"


class Units:
    mH = 1.6735e-24
    kB = 1.3806452e-16  # J/K


class Parameters:

    def __init__(self, quantity):

        if (quantity == 'density') or (quantity == 'rho'):
            self.name = 'dens'
            self.unit = 'g/cm**3'
            self.conversion = 1.0/Units.mH
            self.label = r'$\log(\rho\ [{\rm cm}^{-3}])$'
            self.cmap = cmap('kindlemann')
            self.log = True
            self.vmin = 0.6
            self.vmax = 3.4
        elif (quantity == 'pressure') or (quantity == 'p'):
            self.name = 'pres'
            self.unit = 'g/(cm*s**2)'
            self.conversion = 1.0/Units.kB
            self.label = r'$\log(P/k_{\rm B}\ [{\rm K\ cm}^{-3}])$'
            self.cmap = cmap('coolheat_s')
            self.log = True
            self.vmin = 2.0
            self.vmax = 6.0
        elif (quantity == 'temperature') or (quantity == 'T'):
            self.name = 'temp'
            self.unit = 'K'
            self.label = r'$\log(T\ [{\rm K}])$'
            self.conversion = 1.0
            self.cmap = cmap('coolheat_s')
            self.log = True
            self.vmin = 1
            self.vmax = 7
        elif ('scalar' in quantity) or ('var' in quantity):
            number = re.findall(r'\d+', quantity)
            if len(number) != 1:
                raise ValueError('Scalar format not valid')

            self.name = 'e{0:03d}'.format(int(number[0]))
            self.unit = 'None'
            self.conversion = 1.0
            self.label = 'Metal fraction'
            self.cmap = 'coolwarm'
            self.log = False
            self.vmin = 0.45
            self.vmax = 0.55
        else:
            raise ValueError("Unknown quantity.")


if __name__ == '__main__':
    args = parser.parse_args()

    if not os.path.isdir(args.dir+'/movie/'):
        os.mkdir(args.dir+'/movie/')

    file_list = sorted(glob.glob(args.dir+'/data/*_hdf5_plt_cnt_*'))

    for filename in file_list:

        filenr = int(filename.split('_')[-1])
        savefile = args.dir+'/movie/'+args.quantity + \
            '_{0:05d}.png'.format(filenr)
        if not args.overwrite:
            if os.path.isfile(savefile):
                continue

        param = Parameters(args.quantity)
        ds = yt.load(filename)

        frame = get_frame(ds, param.name, param.unit)

        if param.log:
            frame = np.log10(frame*param.conversion)
        else:
            frame = frame*param.conversion

        if np.isfinite(args.vmin):
            param.vmin = args.vmin
        if np.isfinite(args.vmax):
            param.vmax = args.vmax

        fig, axs = plt.subplots(ncols=1, sharex=True,
                                sharey=True, figsize=(4.4, 3.8))
        plt.subplots_adjust(left=None, bottom=0.1, right=None,
                            top=None, wspace=0.02, hspace=None)
        axs.axis('off')

        im = axs.imshow(frame, origin='lower', cmap=param.cmap,
                        extent=args.extent, vmin=param.vmin, vmax=param.vmax)

        cbar_ax = fig.add_axes([0.86, 0.101, 0.05, 0.778])
        cbar = fig.colorbar(im, cax=cbar_ax)
        cbar.set_label(param.label)

        axs.text(0.03, 0.97, get_time_label(ds), ha='left',
                 va='top', transform=axs.transAxes, color='w')

        if args.add_particles:
            try:
                ad = ds.all_data()
                xp = ad['all', 'particle_posx'].to('pc').value
                yp = ad['all', 'particle_posy'].to('pc').value
                mp = ad['all', 'particle_mass'].to('Msun').value
                sink = (ad['all', 'particle_type'] == 2.0)
                axs.scatter(xp[sink], yp[sink], c='b',
                            s=100, alpha=1.0, linewidth=0.5, edgecolors='r',
                            marker='o', zorder=8)
                axs.scatter(xp[~sink], yp[~sink], c='r', s=0.1*mp[~sink]**2,
                            marker='*', linewidth=0.5, edgecolors='k', alpha=1, zorder=9)
            except yt.utilities.exceptions.YTFieldNotFound:
                pass

        plt.savefig(savefile, bbox_inches='tight', dpi=200)
        plt.close()
