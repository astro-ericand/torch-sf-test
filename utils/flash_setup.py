import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

import argparse

parser = argparse.ArgumentParser(
    description=
    """ 
    Check resolution dependent setup for flash.par 
    
    example:
    python flash_setup.py --boxlen 20 --lrefine_min 2 --lrefine_max 4
   
    """)

parser.add_argument('-l', '--boxlen', type=float,
                    help="Side length of box [pc]")
parser.add_argument('-lmi', '--lrefine_min', type=int,
                    help="Minimum refinement level")
parser.add_argument('-lma', '--lrefine_max', type=int,
                    help="Maximum refinement level")
parser.add_argument('-jnr', '--jeans_ncells_ref', type=int, default=12,
                    help="Refine if Jeans lenght is not refined by at least this number of cells")
parser.add_argument('-jnd', '--jeans_ncells_deref', type=int, default=24,
                    help="Derefine if Jeans lenght is not refined by more than this number of cells")
parser.add_argument('-c', '--cube', type=int, default=16,
                    help="Block size (number of cells)")

flash_par_str = \
    """        
xmax            =  {0:14.9e}
xmin            = -{0:14.9e}
ymax            =  {0:14.9e}
ymin            = -{0:14.9e}
zmax            =  {0:14.9e}
zmin            = -{0:14.9e}

lrefine_min     = {1:d}
lrefine_max     = {2:d}


jeans_ncells_ref    = {3:3.1f}
jeans_ncells_deref  = {4:3.1f}

sink_density_thresh       = {5:14.8e}
sink_accretion_radius     = {6:14.8e}
sink_softening_radius     = {6:14.8e}

"""


class Units:
    pc = 3.08567758128E+18  # cm
    cm = 1.0/pc            # pc
    mH = 1.6735575e-24     # grams


class FlashSetup:

    units = Units()
    min_sound_speed = 0.2  # km/s  - Sink sound speed (T = 10 K)

    def __init__(self, args):

        # Set up parameters
        self.boxlen = args.boxlen  # pc
        self.lrefine_min = args.lrefine_min
        self.lrefine_max = args.lrefine_max
        self.jeans_ncells_ref = args.jeans_ncells_ref
        self.jeans_ncells_deref = args.jeans_ncells_deref
        self.cube = args.cube

        # Mesh for visual
        self.mesh_density, self.mesh_sound_speed = np.meshgrid(self.density_range(),
                                                               self.sound_speed_range())  # H/cc, km/s
        self.mesh_jeans_length = self.jeans_length(self.mesh_sound_speed,
                                                   self.mesh_density)  # pc

        # Derived parameters
        self.min_refinement_length = self.resolution(self.lrefine_min)  # pc
        self.max_refinement_length = self.resolution(self.lrefine_max)  # pc
        self.sound_speed_at_lrefine_min = self.sound_speed(
            self.min_refinement_length, self.density_range())  # km/s
        self.sound_speed_at_lrefine_max = self.sound_speed(
            self.max_refinement_length, self.density_range())  # km/s
        self.max_sound_speed = np.maximum(self.min_sound_speed(),
                                          self.sound_speed_at_lrefine_max)  # km/s
        self.sink_density_thresh = self.density(self.max_refinement_length,
                                                self.min_sound_speed())  # H/cc
        self.sink_accretion_radius = 2.5 * self.max_refinement_length  # pc

    @staticmethod
    def min_sound_speed():  # km/s
        return 0.2  # Sink sound speed (T = 10 K)

    @staticmethod
    def density_range():  # cm^-3
        return np.logspace(-1.5, 7.9, 100)

    @staticmethod
    def sound_speed_range():  # km/s
        return np.linspace(0.001, 2.1, 100)

    @staticmethod
    def jeans_length(sound_speed, density):  # pc
        return 0.4 * (sound_speed / 0.2) * np.sqrt(1e3/density)

    @staticmethod
    def sound_speed(jeans_lenght, density):  # km/s
        return 0.2 * (jeans_lenght / 0.4) * np.sqrt(density / 1e3)

    @staticmethod
    def density(jeans_length, sound_speed):  # H/cc
        return (0.4 / jeans_length)**2 * (sound_speed / 0.2)**2 * 1e3

    def resolution(self, level):  # pc
        return self.boxlen / (self.cube*2**(level - 1))

    def display(self):
        fig = plt.figure(figsize=[2*3.46, 2*2.6])
        plt.xlabel(r'$n\ [{\rm cm}^{-3}]$')
        plt.ylabel(r'$c_s\ [{\rm km\,s}^{-1}]$')
        plt.xscale('log')
        plt.xlim(3e-1, 2e7)
        plt.ylim(0, 1)
        plt.pcolormesh(self.mesh_density, self.mesh_sound_speed, self.mesh_jeans_length,
                       norm=LogNorm(1e-1, 1e2))
        plt.colorbar(label=r'$\lambda_{\rm J}\ [{\rm pc}]$', pad=0.01)

        plt.fill_between(self.density_range(),
                         y1=np.zeros_like(self.density_range()),
                         y2=self.max_sound_speed,
                         color="none", hatch="x", edgecolor="k", lw=1)

        for level in range(self.lrefine_min, self.lrefine_max+1):

            dx = self.resolution(level)  # pc
            c_s_ncell_ref = self.sound_speed(
                self.jeans_ncells_ref * dx, self.density_range())  # km/s
            c_s_ncell_dx = self.sound_speed(dx, self.density_range())  # km/s

            plt.plot(self.density_range(), c_s_ncell_ref, '--r', lw=1)
            plt.plot(self.density_range(), c_s_ncell_dx, ':r', lw=1)
            plt.fill_between(self.density_range(), y1=c_s_ncell_ref,
                             y2=c_s_ncell_dx, color='r', alpha=0.1)

        plt.axvline(self.sink_density_thresh, color='b', linestyle='-')

        plt.plot([], [], ' ', label='boxlen={0:3.1f}pc'.format(self.boxlen))
        plt.plot([], [], ' ', label='lrefine_min={0:2d} ({1:3.2f}pc)'.format(
            self.lrefine_min, self.min_refinement_length))
        plt.plot([], [], ' ', label='lrefine_max={0:2d} ({1:3.2f}pc)'.format(
            self.lrefine_max, self.max_refinement_length))
        plt.plot([], [], ' ', label='sink_density_thresh={0:3.2e}'.format(
            self.sink_density_thresh)+r'${\rm cm}^{-3}$')
        plt.plot([], [], ' ', label='sink_accretion_radius={0:3.2f}'.format(
            self.sink_accretion_radius)+r'${\rm pc}$')
        plt.plot([], [], ' ', label='jeans_ncells_ref={0:2d}'.format(
            self.jeans_ncells_ref))
        plt.plot([], [], ' ', label='jeans_ncells_deref={0:2d}'.format(
            self.jeans_ncells_deref))

        plt.legend(frameon=False, labelcolor='k',
                   loc='upper left', bbox_to_anchor=(-0.06, 1.0), fontsize=8)

        plt.show()

    def print(self):
        print("Setup parameters for flash.par")
        print(flash_par_str.format(
            self.boxlen*self.units.pc/2,
            self.lrefine_min,
            self.lrefine_max,
            self.jeans_ncells_ref,
            self.jeans_ncells_deref,
            self.sink_density_thresh*self.units.mH,
            self.sink_accretion_radius*self.units.pc))


if __name__ == '__main__':
    args = parser.parse_args()
    setup = FlashSetup(args)
    setup.display()
    setup.print()
