import numpy as np
import src.functions as aux
import src.const as const
import matplotlib.pyplot as plt
import os
import src.Sellmeier as refractiveIndex
from src.plotting import beamExplorer


class LaserPulse:
    def __init__(self, canvas, params:dict) -> None:
        """
        Initialize Wave instance with complex electric field of 1D or cylindrically symmetric 2D pulses.
        Suggested for pulses <10ps.

        Parameters
        ----------
        params : dict
            Dictionary of parameters. Example:

            parameters = {
                "Name":          "seed",
                "Energy":        1e-6,         # [J]
                "Pulse length":  10e-15,       # [s]
                "Diameter":   2e-3,         # [m]
                "Wavelength":    830e-9,       # [m]
                "Polarization":  'o'
            }
        timeAxis: np.ndarray
            Time axis array with reasonable resolution for given pulse lengths and wavelengths.
            Note:
            ! due to the nature of this simulation, timeAxis has to be able to accomodate                   !
            ! the shortest simulated wavelength. It can be easily verified by running Wave.optimizePoints() !

        Attributes
        ----------
        Name          : str   - Identifier for the wave.
        Energy        : float - Energy of the pulse [J].
        Pulse length  : float - Pulse length at FWHM [s].
        Diameter   : float - Diameter at 1/e^2 (13.5%) [m].
        Wavelength    : float - Central wavelength [m].
        Polarization  : str   - Polarization, either 'o' or 'e'.

        Notes
        -----
        - This function generates complex electric field, if "Diameter" > 0 and "Pulse length" > 0 is provided.
        Otherwise, non-zero complex noise is used.
        """
        temperature = 300

        # dictionaries to initialize arrays
        self.canvas = canvas
        self.params = { "Name":   'laser',
        "Energy":       1,   "Pulse length": 1,    "Diameter": 1 ,
        "Wavelength":   1, "Polarization": 'o' ,'angle':0,'order':(1,1,1)    }
        
    
        
        self.params.update(params)

        if canvas['x points'] % 2 != 0 or canvas['z points'] % 2 != 0:
            raise ValueError(f"Number of points must be even")

        x,y,z = aux.CreateAxes(self.canvas)

        # resolution for calculations
        self.x_resolution = x[1]-x[0]
        self.z_resolution = z[1]-z[0]

        self.outputDir = os.path.join(os.path.dirname(os.path.dirname(__file__)),'outputs')

        self.waveHistory = np.array([],dtype=str)
        _tau_val,_tau_unit = aux.ScaleUnits(self.params['Pulse length'])
        _init = f"Init: λ={self.params['Wavelength']*1e9:.3g}nm, {self.params['Polarization']}-pol, τ={_tau_val:.3g}{_tau_unit}s"
        self.waveHistory = np.append(self.waveHistory,_init)


        # self.field = np.zeros(np.shape(canvas.wavelengthAxis)) + 0j




        profile = np.ones((len(x),len(y),len(z)))
        self.field = (profile+1j*profile)/np.sqrt(2)

        if(self.params['Energy']>0): # if not provided, the class acts only as placeholder for a new wave

            diameter = self.params['Diameter']/2
            pulse_length = aux.fwhm2sigma(self.params['Pulse length'])*const.C

            profile = aux.GaussianProfile(x,diameter,y,diameter,z,pulse_length,angle=(self.params['angle'],0,0),order=self.params['order'])
            

            
            
            
            profile[profile<1e-30] = 1e-30
            profile = np.sqrt(profile/np.sum(profile))
            self.field = (profile+1j*profile)/np.sqrt(2)
            self.setEnergy(self.params['Energy'])

        # self.field += aux.PlanckLaw(self.canvas,temperature)

    def setEnergy(self,energy:float)->None:
        """
        Set the beam energy and rescale the electric field accordingly.

        Parameters
        ----------
        energy : float
            Total pulse energy [J].

        """
        self.params['Energy'] = energy
        self.field = self.field/np.sqrt(np.sum(np.abs(self.field)**2))  # set power to 1
        power = energy/self.z_resolution/self.x_resolution**2*const.C        # J/m/m/s
        self.field = self.field*np.sqrt(power/const.C/const.EPS*2)

        _e_val,_e_unit = aux.ScaleUnits(energy)
        _hist = f'Set intensity: E={_e_val:.3}{_e_unit}J'
        self.waveHistory = np.append(self.waveHistory,_hist)


    def show(self,plot=True,**kwargs):

        # phase = np.angle(self.field)
        intensity = np.abs(self.field)**2 *const.C*const.EPS/2

        profile_xy = np.sum(intensity,axis=2)
        energy = np.sum(profile_xy  *self.z_resolution*self.x_resolution**2/const.C)

      
        if plot:

            beamExplorer(self,**kwargs)


            # aux.plot_2D(_x,_y,profile_xy)

            # # self.canvas['resolution'] /= 1/2
            # # x,y,z = aux.CreateAxes(self.canvas)
            # # aux.plot_3D(x,y,z,np.abs(aux.rescaleField(self.field,1/2))**2)
            # # self.canvas['resolution'] *= 1/2


        return energy



    def save(self, filename:str=None)->None:
        """
        Save this Pulse as .npz file. File can be loaded using 'wave = sim.loadWave(filename)'.

        Parameters
        ----------
        filename : str, optional
            Name of the output file (without extension).
            If None, the wave's 'Name' will be used.
        """
        if filename==None:
            filename = self.params['Name']

        filename = filename +'.npz'
        filePath = os.path.join(self.outputDir, os.path.join(self.outputDir, filename))
        os.makedirs(self.outputDir, exist_ok=True)
        np.savez(filePath, **vars(self))
        print('Pulse saved to ',filePath)

    def rescale(self, factor:float)->None:
        """
        factor is either float for x scale, or tuple for both (x scale, z scale)
        """
        if type(factor) is not tuple:
            fx = factor
            fz = 1
        else:
            fx,fz = factor

        # ensure that the new arrays will have even length


        is_even = fx*self.canvas['x points']
        is_even -= is_even%2
        fx = is_even/self.canvas['x points']

        is_even = fz*self.canvas['z points']
        is_even -= is_even%2
        fz = is_even/self.canvas['z points']


        self.field = aux.resizeArray(self.field,(fx,fz))

        shape = np.shape(self.field)
        self.canvas['x points'] = shape[0]
        self.canvas['z points'] = shape[2]
        x,y,z = aux.CreateAxes(self.canvas)
        self.x_resolution = x[1]-x[0]
        self.z_resolution = z[1]-z[0]

    def changeSize(self,factor:float)->None:
        """
        factor is either float for x scale, or tuple for both (x scale, z scale)
        """

        # if type(factor) is not tuple:
        #     fx = factor
        #     fz = 1
        # else:
        #     fx,fz = factor

        fz = factor

        # print(fz*self.canvas['z points'] )

        # # ensure that the new arrays will have even length

        # is_even = fx*self.canvas['x points']
        # is_even -= is_even%2
        # fx = is_even/self.canvas['x points']

        is_even = fz*self.canvas['z points']
        is_even -= is_even%2
        fz = is_even/self.canvas['z points']


        sz,sy,sx = np.array(np.shape(self.field))
        sz *= fz
        self.canvas['z points'] = int(self.canvas['z points']*fz)


        # self.canvas['z'] = self.canvas['z']*fz - self.z_resolution


        background =  np.min(np.abs(self.field))
        self.field = aux.resize_by_padding(self.field,(int(sz),int(sx),int(sx)))
        self.field[np.abs(self.field)==0] = (background+1j*background)/np.sqrt(2)


        print(self.z_resolution)
        x,y,z = aux.CreateAxes(self.canvas)

        print(self.canvas['z'])
        self.canvas['z'] = np.max(z)-np.min(z)+self.z_resolution/2


        print(self.canvas['z'])


        print(z[1]-z[0])


        x,y,z = aux.CreateAxes(self.canvas)

        print(z[1]-z[0])

    def addDispersion(self,gdd,tod=0,fod=0):

        _,_,z = aux.CreateAxes(self.canvas)
        fz = np.fft.fftfreq(len(z),np.abs(z[1]-z[0]))
        fz = fz[None,None,:]
        fz += 1/self.params['Wavelength']

        _omega = 2*np.pi*fz
        _omega0 = _omega[:,:,0]



        gdd = gdd*1e-30*const.C**2 # fs**2
        tod = tod*1e-45*const.C**3 # fs**3
        fod = fod*1e-60*const.C**4 # fs**4
        _phase = 1j*(gdd/2*(_omega-_omega0)**2+tod/6*(_omega-_omega0)**3+fod/24*(_omega-_omega0)**4) 
 
        self.field = np.fft.ifftn(np.fft.fftn(self.field)*np.exp(_phase))

    # def addAngle(self,angle):
    #     angle /= 2
    #     self.propagation_angle += angle
        

    #     x,y,z = aux.CreateAxes(self.canvas)

    #     fz = np.fft.fftfreq(len(z),np.abs(z[1]-z[0]))
    #     fx = np.fft.fftfreq(len(x),np.abs(x[1]-x[0]))

    #     Kz = 2*np.pi*fz[None,None,:]
    #     Kx = 2*np.pi*fx[None,:,None]
        
    #     x = x[None,:,None]
    #     H = np.exp(1j*Kz*np.tan(np.deg2rad(angle))*x)
    #     self.field = np.fft.ifft(np.fft.fft(self.field,axis=2) * H,axis=2)

    #     z = z[None,None,:]
    #     H = np.exp(-1j*Kx*np.tan(np.deg2rad(angle))*z)
    #     self.field = np.fft.ifft(np.fft.fft(self.field,axis=1) * H,axis=1)

    #     # ef = np.fft.fft(self.field,axis=2)

    #     # self.field*=x[:,None,None]

    #     # plt.imshow(distance[:,:,0],aspect='auto')
    #     # plt.show()
    #     # plt.imshow(distance[:,:,1],aspect='auto')
    #     # plt.show()





    def move(self,x=None,y=None,z=None):
        axes = [None,None,None]
        axes[0],axes[1],axes[2] = aux.CreateAxes(self.canvas)
        
        movement = [y,x,z]
        delta = [axes[i][2]-axes[i][1] for i in range(3)]
        delta[0] = -delta[0]
        delta[2] /= const.C

        for i in range(3):
            if movement[i]!=None: 
                self.field = np.roll(self.field,int(movement[i]/delta[i]),axis=i)



    def phasematching(self,material,nc_angle=0,range=(650,1100)):    
        """
        only for uniaxial crystals, eoo interaction. Current wave will be used as e-pol pump.
        """
        # theta = 90
        # phi = 90

        Sellmeier_o,Sellmeier_e = refractiveIndex.get(material)

        pump = self.params['Wavelength']
        nc_angle = np.deg2rad(nc_angle)
        
        def func(signal,idler,theta,phi):
        
            nO_s = Sellmeier_o(signal,theta,phi)
            nO_i = Sellmeier_o(idler,theta,phi)
            nos = nO_s * np.cos(nc_angle)
            noi = nO_i *np.sin(np.arccos(np.sin(nc_angle)*idler/signal) ) 
            
            nepTheta =( nos/signal + noi/idler ) *pump 
            nop = Sellmeier_o(pump,theta,phi)
            nep = Sellmeier_e(pump,theta,phi)
            theta = np.arcsin(nep/nepTheta*np.sqrt((nop**2-nepTheta**2)/(nop**2-nep**2)))
            return np.rad2deg(theta)

        signal = np.linspace(range[0],range[1],300)*1e-9
        idler = 1/(1/pump - 1/signal)
        theta = func(signal,idler,90,90)
        plt.plot(theta,signal*1e9,label='Signal',linewidth=3)

        idler = np.linspace(range[0],range[1],300)*1e-9
        signal = 1/(1/pump - 1/signal)
        theta = func(idler,signal,90,90)
        plt.plot(theta,signal*1e9,label='Idler',linewidth=3)

      
        plt.xlabel('θ [°]',size=18)
        plt.ylabel('Wavelength [nm]',size=18)
        plt.grid(ls = '--', color = 'grey')
        plt.tick_params(axis='both', which='major', labelsize=12)
        plt.legend(fontsize=12)
        plt.tight_layout()
        plt.show()
