import numpy as np
class Yields:
    def __init__(self, elements, feh=0, rot=0, table_dir = '/home/eandersson/code/torch/yield_tables/'):
        """
        Yields for selected elements are loaded, and class holds functionality
        for interpolating with stellar mass. Using model R yields from Limongi & Chieffi (2018).
        This assumes fall-back and mixing (Umeda & Nomoto, 2002) and direct collapse for stars
        with mass > 25Msun.
        If using this class, please cite Limongi & Chieffi, 2018, ApJS, 237, 13L

        Positional Argument:
            elements - list of elements (abbreviation of name)
        Keyword Arguments:
            feh - iron abundance ([Fe/H]) used for deriving yields
            rot - stellar rotation [km/s] used for deriving yields
            table_dir - Directory where tables are stored.
        """
        
        self.mass = np.array([13,15,20,25,30,40,60,80,120])
        self.elements = elements
        self.feh = feh
        self.rot = rot
        
        if not table_dir[-1] == '/':
            table_dir+='/'
        self.ddir = table_dir
        
        def _metal_parameter(param):
            # Parameter used to indicate [Fe/H] in filename.
            for case,value in zip(['a','b','c','d'],[0,-1,-2,-3]):
                if param==value:
                    return case
        
        self.feh_param = _metal_parameter(self.feh)
        self.filename = self.feh_param+'{0:03d}'.format(self.rot)
        
        
    def read_table(self, filename, return_metals=False):
        """ Read tabulated values (specific format) and saves total yields for relevant elements.
        Positional Argument
            filename - Filename for table to read.
        Keyword Argument
            return_metals - Return yield of metals, i.e., sum of all metals.
        """
        dtype = {'names': ('element', 'Z', '13Msol', '15Msol','20Msol','25Msol',
                           '30Msol','40Msol','60Msol','80Msol','120Msol'),
                 'formats': ('S2', 'i2', *['f']*9)}
        table = np.loadtxt(filename,dtype=dtype)
        if return_metals:
            yields = np.zeros(self.mass.size)
            for arg in range(2,table.shape[0]):
                yields += np.array([table[arg][i+2] for i in range(self.mass.size)])
            return yields

        args = [np.argwhere(table['element']==element)[0][0] for element in np.array(self.elements,dtype='2S')]
        yields = {}
        for element, arg in zip(self.elements,args):
            yields[element] = np.array([table[arg][i+2] for i in range(self.mass.size)])
        return yields
    
    def load_exp_yields(self):
        """ Load total yields [Msol], calculated after explosion process.
        """
        self.exp_yields = self.read_table(self.ddir+'exp_'+self.filename)
        
    def load_sne_yields(self):
        """ Load yields [Msol] for core-collapse sne.
        """
        self.sne_yields = self.read_table(self.ddir+'sne_'+self.filename)

    def load_cumulative_wind_yields(self):
        """ Load yields [Msol] for wind.
        """
        self.wind_cumulative_yields = self.read_table(self.ddir+'wind_'+self.filename)

    def load_wind_yields(self):
        """ Load yield rate [Msol/yr] and mass loss [Msol] for winds, given as function of time [yr]. 
        Also defines self.wind_time [yr] variable 
        """
        with open(self.ddir+'a013r000wnd') as f:
            header = f.readline()[1:].split()
        
        columns = [0,4] # time [yr], mloss [Msol]
        
        if 'Z' in self.elements:
            pass
        else:
            # Load total metallicity anyway.
            columns.append(5)
            
        for ivar,var in enumerate(header):
            if var in self.elements:
                columns.append(ivar)
        
        self.wind_time = []
        self.wind_mloss = []
        self.wind_yields = []
        for mass in self.mass:
            filename = self.feh_param+'{0:03d}r{1:03d}wnd'.format(mass,self.rot)
            table = np.loadtxt(self.ddir+filename,usecols=columns).T
            
            self.wind_time.append(np.insert(table[0],0,0.0))
            self.wind_mloss.append(np.insert(table[1],0,0.0))
        
            yields = {}
            for icol,col in enumerate(columns[2:],start=2):
                yields[header[col]] = np.insert(table[icol],0,0.0)
            self.wind_yields.append(yields)
    
    def interp_wind_yields(self,mass,time):
        """ Selects nearest mass [Msol] in mass range and interpolate in time [yr].
        Keyword Arguments:
            mass - Mass of stars
            time - Time used for interpolation
        """
        
        imass = np.searchsorted(self.mass,[mass],side='right')[0]
        if time > max(self.wind_time[imass]):
            # Outside time range. All yields injected, will return 0
            return [0]*len(self.elements)
        return [np.interp(time,self.wind_time[imass],self.wind_yields[imass][element]) for element in self.elements]
    
    def interp_cumulative_wind_yields(self,mass):
        """ Returns the total yield from winds, interpolated from stellar mass.
        Positional Argument
            mass - Stellar masses for interpolation, can handle list/array of masses.
        """
        try:
            _ = self.wind_cumulative_yields
        except AttributeError:
            self.load_cumulative_wind_yields()
            
        return [np.interp(mass,self.mass,self.wind_cumulative_yields[element]) for element in self.elements]

    def interp_exp_yields(self,mass):
        """ Returns the total yield after explosion processing (SNe II + winds), interpolated from stellar mass.
        Positional Argument
            mass - Stellar masses for interpolation, can handle list/array of masses.
        """
        try:
            _ = self.exp_yields
        except AttributeError:
            self.load_exp_yields()
        
        return [np.interp(mass,self.mass,self.exp_yields[element]) for element in self.elements]

    def interp_sne_yields(self,mass):
        """ Returns the total yield from explosions (SNe II), interpolated from stellar mass.
        Positional Argument
            mass - Stellar masses for interpolation, can handle list/array of masses.
        """
        try:
            _ = self.sne_yields
        except AttributeError:
            self.load_sne_yields()
        
        return [np.interp(mass,self.mass,self.sne_yields[element]) for element in self.elements]

    def append_metallicity(self,force=False):
        """ Append total metallicity (sum of all metals heavier than He) to class element list.
        Keyword Argument:
            force - Reload data, useful if not all yields were loaded before call.
        """

        if 'Z' in self.elements:
            if not force:
                print('Metallicity already in data set. Will return (force=True to override)')
                return
            else:
                pass
        else:
            self.elements = np.append(self.elements,'Z')
        
        try:
            _ = self.wind_cumulative_yields
            self.wind_cumulative_yields['Z'] = self.read_table(self.ddir+'wind_'+self.filename,return_metals=True)
        except AttributeError:
            pass
        
        try:
            _ = self.exp_yields
            self.exp_yields['Z'] = self.read_table(self.ddir+'exp_'+self.filename,return_metals=True)
        except AttributeError:
            pass
        
        try:
            _ = self.sne_yields
            self.sne_yields['Z'] = self.read_table(self.ddir+'sne_'+self.filename,return_metals=True)            
        except AttributeError:
            pass

if __name__=='__main__':
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "serif"

    colors = ['g', 'r', 'b']
    elements = ['H', 'He']
    yields = Yields(elements)
    yields.load_sne_yields()
    yields.load_cumulative_wind_yields()
    yields.load_wind_yields()
    yields.append_metallicity()
    
    # Plot with yields and example interpolation
    fig = plt.figure(figsize=(4.5,3.2))
    plt.xlabel(r"Mass [M$_{\odot}$]")
    plt.ylabel(r"Yield [M$_{\odot}$]")
    plt.yscale('log')
    plt.title('Total yields ejected')
    
    plt.plot([],[],'ok',label="Winds")
    plt.plot([],[],'*k',label="CC SNe",ms=10)
    for element,color in zip(yields.elements,colors):
        plt.plot(yields.mass,yields.wind_cumulative_yields[element],'o',color=color,label=element)
        plt.plot(yields.mass,yields.sne_yields[element],'*',color=color,ms=10)
    
    mass_range = np.arange(13,120,1)
    wind_yields = yields.interp_cumulative_wind_yields(mass_range)
    sne_yields = yields.interp_sne_yields(mass_range)
    for ielement, element in enumerate(yields.elements):
        plt.plot(mass_range,wind_yields[ielement],'-',color=colors[ielement])
        plt.plot(mass_range,sne_yields[ielement],':',color=colors[ielement])
    
    plt.legend()
    plt.show()

    # Example of wind yields, including interpolation
    mass = 18 # Msol
    imass = np.searchsorted(yields.mass,[mass],side='right')[0]

    fig = plt.figure(figsize=(4.5,3.2))
    plt.xlabel(r"Time [Myr]")
    plt.ylabel(r"Yield [M$_{\odot}$]")
    plt.yscale('log')
    plt.ylim(1e-7,1e0)
    plt.title('Yields ejected by winds, {} Msol'.format(yields.mass[imass]))
    
    for element,color in zip(yields.elements,colors):
        plt.plot(yields.wind_time[imass]/1e6,yields.wind_yields[imass][element],'-',color=color,label=element)
    
    for time in np.linspace(0,20,20):
        wind_yields = yields.interp_wind_yields(mass,time*1e6)
        for ielement, element in enumerate(yields.elements):
            plt.plot(time,wind_yields[ielement],'o',color=colors[ielement])
    
    plt.legend()
    plt.show()
