import numpy as np
import matplotlib.pyplot as plt
import src.const as const
import src.functions as aux
import src.Sellmeier as refractiveIndex
import src.LaserPulse as LaserPulse
import pyfftw
import time
from src.plotting import beamExplorer

def propagation(pulse, distance, **kwargs):
    """
    for aproximation to work properly:
    2*size*dX/wavelength < distance
    SPM = self-phase modulation, SPM = True executes RK4 solver. any other value applies nonlinear spatial phase
    """
    x,y,z = aux.CreateAxes(pulse.canvas)

    # angle = -np.deg2rad(pulse.params['angle'] )   # tgere is a problem wirh wavwlengthaxis
    # z = (z*np.cos(angle) + x*np.sin(angle))
    # x = (z*np.sin(angle) - x*np.cos(angle))


    fx = np.fft.fftfreq(len(x),np.abs(x[1]-x[0]))
    fy = np.fft.fftfreq(len(y),np.abs(y[1]-y[0]))
    fz = np.fft.fftfreq(len(z),np.abs(z[1]-z[0]))+1/pulse.params['Wavelength']



    fz = fz[None,None,:]
    fy = fy[:,None,None]
    fx = fx[None,:,None]
    # fx,fy,fz = (np.meshgrid(fx,fy,fz))


    # angle = 0#np.deg2rad(pulse.params['angle'] )   # tgere is a problem wirh wavwlengthaxis
    # fz = (fz*np.cos(angle) + fx*np.sin(angle))
    # fx = (fz*np.sin(angle) - fx*np.cos(angle))

    kwargs_local = { 'material': 'Air', 'theta': 90, 'phi': 90, 'SPM':False, 'SPM_steps':20 }
    kwargs_local.update(kwargs)

    Sellmeier_o,Sellmeier_e = refractiveIndex.get(kwargs_local['material'])
        


    if pulse.params['Polarization']=='o':
        n_o = Sellmeier_o(1/fz,kwargs_local['theta'],kwargs_local['phi'])
        n_e = n_o
        n = Sellmeier_o(1/fz,kwargs_local['theta'],kwargs_local['phi'])
    else:
        n_o = Sellmeier_o(1/fz,kwargs_local['theta'],kwargs_local['phi'])
        n_e = Sellmeier_e(1/fz,kwargs_local['theta'],kwargs_local['phi'])
        n = Sellmeier_e(1/fz,kwargs_local['theta'],kwargs_local['phi'])

 


    K  = 2 * np.pi * fz    # for z axis with unit meters is wave vector = angular frequency
    KX = 2 * np.pi * fx
    KY = 2 * np.pi * fy


    
    theta = np.deg2rad(kwargs_local['theta'])
    phi = np.deg2rad(kwargs_local['phi'])
    
    az = np.cos(theta)
    ay = np.sin(theta)*np.cos(phi)
    ax = np.sin(theta)*np.sin(phi)
    A = 1/n**2 #az**2/n_o**2+(1-az**2)/n_e**2
    B = 2*(ax*KX + ay*KY)*az*(1/n_o**2-1/n_e**2)
    C = (KX**2+KY**2)/n_e**2 + (ax*KX + ay*KY)**2 * (1/n_o**2-1/n_e**2) - K**2
    KZ = (-B+np.sqrt(B**2-4*A*C+0j))/2/A



    vg = aux.groupVelocity(K/np.sqrt(A),(fz[0,0,10]-fz[0,0,9]))
    KZ -= 2*np.pi*(fz-1/pulse.params['Wavelength'])/vg[0] 


    if kwargs_local['SPM']:

        if kwargs_local['material'] in refractiveIndex.nonlinear_index:
            n2 = refractiveIndex.nonlinear_index[kwargs_local['material']]
        else:
            n2 = refractiveIndex.nonlinear_index['FusedSilica']
            print('!!! No n2 index found for this material, used Fused Silica !!!')

        fft_plans  =  pyfftw.builders.fftn(np.empty(np.shape(pulse.field), dtype='complex128'))
        ifft_plans = pyfftw.builders.ifftn(np.empty(np.shape(pulse.field), dtype='complex128')) 

        # pulse.field = np.fft.ifftn(np.fft.fftn(pulse.field)/np.sqrt(n))
        
        start = time.time()
        ###########################################

        ef = np.fft.fftn(pulse.field )/np.sqrt(n)
        dz = distance/kwargs_local['SPM_steps']  

        nonlinear_constant = 1j * (K * n2 )*const.C*const.EPS/2 
        linear_constant = np.exp(1j * KZ * dz)
        
        shape = np.shape(ef)
        k = [4,shape[0],shape[1],shape[2]]
        
        def func(spectral_field):
            field = ifft_plans(spectral_field)
            # return  nonlinear_constant * fft_plans( field**2*np.conjugate(field) ) 
            return  nonlinear_constant * fft_plans( np.abs(field)**2*field )

        for _ in range(kwargs_local['SPM_steps']):
            
            ef *= linear_constant
            
            k[0] = func(ef)
            k[1] = func(ef + 0.5 * dz * k[0])
            k[2] = func(ef + 0.5 * dz * k[1])
            k[3] = func(ef + dz * k[2])
            ef += dz/6 * (k[0] + 2*k[1] + 2*k[2] + k[3])

        # pulse.field = np.fft.ifftn(ef)
        ###########################################3
        print(f'Sim time = {time.time()-start} s')

        pulse.field = np.fft.ifftn(ef*np.sqrt(n))

    elif ~kwargs_local['SPM']:
        H = np.exp(1j*KZ*np.abs(distance))
        pulse.field = np.fft.ifftn(np.fft.fftn(pulse.field) * H)
    
    else:

        if kwargs_local['material'] in refractiveIndex.nonlinear_index:
            n2 = refractiveIndex.nonlinear_index[kwargs_local['material']]
        else:
            n2 = refractiveIndex.nonlinear_index['FusedSilica']
            print('!!! No n2 index found for this material, used Fused Silica !!!')

        fft_plans  =  pyfftw.builders.fftn(np.empty(np.shape(pulse.field), dtype='complex128'))
        ifft_plans = pyfftw.builders.ifftn(np.empty(np.shape(pulse.field), dtype='complex128')) 

        pulse.field = np.fft.ifftn(np.fft.fftn(pulse.field)/np.sqrt(n))
        
        start = time.time()
        ###########################################

        dz = distance/kwargs_local['SPM_steps']  

        nonlinear_constant = 1j * (2*np.pi/pulse.params['Wavelength'] * n2 )*const.C*const.EPS/2 * dz
        linear_constant = np.exp(1j * KZ * dz)
        
        field = np.copy(pulse.field )
        
        for _ in range(kwargs_local['SPM_steps']):
            
            field = ifft_plans(fft_plans(field)*linear_constant)
            field *= np.exp(np.abs(field)**2*nonlinear_constant)
            
            
     
        ###########################################3
        print(f'Sim time = {time.time()-start} s')

        pulse.field = np.fft.ifftn(np.fft.fftn(pulse.field)*np.sqrt(n))

def mirror(pulse,radius,aX=0,aY=0,**kwargs):
    kwargs_local = { 'material': 'Vacuum', 'thickness': 0}
    kwargs_local.update(kwargs)
    return lens(pulse,-radius/2,aX,aY,**kwargs_local)

def lens(pulse,focal_length,aX=0,aY=0,**kwargs):
    """
    alpha is angle in x plane
    beta is angle in y plane
    """
    kwargs_local = { 'material': 'FusedSilica', 'thickness': 0e-3}
    kwargs_local.update(kwargs)

    x,y,z = aux.CreateAxes(pulse.canvas)
    x = x[None, :,None]
    y = y[:, None,None]
    # z = z[None,None,:]
    aX = np.deg2rad(aX)
    aY = np.deg2rad(aY)

    fz = np.fft.fftfreq(len(z),np.abs(z[1]-z[0]))#+1/pulse.params['Wavelength']
    K = 2 * np.pi / pulse.params['Wavelength'] #*fz
  
    R_x = focal_length / np.cos(aY)
    R_y = focal_length / np.cos(aX)
    R_xy = (np.tan(aX) * np.tan(aY)) / focal_length

    phase = -( x**2 / R_x + y**2 / R_y + 2 * R_xy * x * y )/ 2
    # plt.imshow(phase)
    # plt.show()
    # phase = np.fft.fftshift(phase)

    pulse.field *= np.exp(1j * K * phase )
    # H = np.exp(1j*phase*K)
    if kwargs_local['thickness']>0: propagation(pulse,kwargs_local['thickness'],**kwargs_local) 
    # pulse.field =np.fft.ifft(np.fft.fft(pulse.field,axis=2)*H,axis=2)
    # it would be nice to make the propagation different length at different x,y with fftn, but it's harder than it seems

def aperture(pulse, diameter=None,duration=None,inverse=False,order=20,plot=False):
    x,y,z = aux.CreateAxes(pulse.canvas)
    aperture = np.ones(np.shape(pulse.field),dtype='complex128')

    

    if diameter!=None:

        z = np.ones(np.shape(pulse.field)[2])

        profile = aux.GaussianProfile(x,diameter,y,diameter,z,2,order=order)
   
        diameter *= diameter/aux.D4sigma(profile[:,len(x)//2,0],x)

        profile = aux.GaussianProfile(x,diameter,y,diameter,z,2,order=order)

        aperture *= np.sqrt(aux.GaussianProfile(x,diameter,y,diameter,z,2,order=order))

        # beamExplorer(aperture,x,y,z)
    if duration!=None:
        z = z[None,None,:]
        aperture *= np.sqrt(aux.GaussianProfile(z,duration*const.C/2,order=order))

    if plot: beamExplorer(aperture,x,y,z)
    
    if inverse: aperture = 1-aperture
    pulse.field = pulse.field * aperture

def telescope(pulse,m1,m2,**kwargs):
    kwargs_local = {'aX1':0,'aY1':0,'aX2':0,'aY2':0}
    kwargs_local.update(kwargs)

    distance = np.abs(np.abs(m2)-np.abs(m1))/2
    mirror(pulse,m1,aX=kwargs_local['aX1'],aY=kwargs_local['aY1'],**kwargs)
    propagation(pulse,distance,**kwargs)
    mirror(pulse,m2,aX=kwargs_local['aX2'],aY=kwargs_local['aY2'],**kwargs)



def spectralFilter(pulse,central_wavelength,bandwidth,inverse=False,order=5) -> None:
    """
    Apply a spectral filter to a time-domain pulse.

    Parameters
    ----------
    pulse : LaserPulse class instance
    filter      : np.ndarray
        Filter profile in spectral domain.
    overwrite   : bool, optional
        Overwrite pulse spectral profile by the this profile,
        useful for overwriting spectra with measured pulse spectra.
    name        : str, optional
        Log the filter name to 'Wave.history()'.
    """
    
    # so far works only in frequency domain, centered on the carrier
    _,_,z = aux.CreateAxes(pulse.canvas)
    fz = np.fft.fftshift(np.fft.fftfreq(len(z),np.abs(z[1]-z[0])))+1/pulse.params['Wavelength']


    aperture = np.ones(np.shape(pulse.field),dtype='complex128')
    
    if bandwidth<1:  # unit is nm
        # find limits in frequency domain
        # limit_blue = 1/(pulse.params['Wavelength'] - bandwidth/2)
        # limit_red  = 1/(pulse.params['Wavelength'] + bandwidth/2)
        # center = (limit_blue-limit_red)/2

        # print(fz[0])
        # print(1/(pulse.params['Wavelength']))
        # print(center)
        fz[fz<1e-8] = 1e-8
        fz = 1/fz

        # print(np.min(fz),np.max(fz))

        fz = fz[None,None,:]
        aperture *= aux.GaussianProfile(fz-central_wavelength,bandwidth/2,order=order)

    # fz = fz[None,None,:]
    # aperture *= aux.GaussianProfile(fz,bandwidth/2,order=order)
    
    if inverse: aperture = 1-aperture

    aperture = np.fft.fftshift(aperture)
    pulse.field = np.fft.ifftn(np.fft.fftn(pulse.field)*aperture)
    # _ef = pulse.canvas.fft(pulse.field)
    # if overwrite: _ef = _ef/(np.abs(_ef))
    # _ef = _ef*np.sqrt(filter)   # electric field
    # pulse.field = pulse.canvas.ifft(_ef)



def OPA(crystal,pump=None,signal=None,idler=None,downsampling=1,missing_wave=0,**kwargs):
    """
    Docstring for OPA
    
    :param crystal: Description
    :param pump: Description
    :param signal: Description
    :param idler: Description
    :param animate: Description

    downsampling<1 => lower resolution

    """
    # for FASTER simulation, but phase is not affected by the OPA process or crystal propagation 
    # phase = np.angle(signal.field)
    # signal.field = np.abs(signal.field)
    # signal.rescale((1,1/4))
    # runOPA
    # signal.rescale((1,4))
    # signal.field *= np.exp(1j*phase)

    
    waves = [pump,signal,idler]
    sz,sy,sx =  0,0,0
    _waveCount = 0
    fields = [3,1,1,1]
    shg_duplicity = 0
    name = 'none'
    for i in range(3):
        if waves[i] != None:
            
            if _waveCount == 0:
                canvas = waves[i].canvas

            # if 2 waves are the same (it can only happen for signal and idler, 
            # otherwise the remaining wave would have 0 frequency), rescale only once
            if waves[i].params['Name'] != name:  
                waves[i].rescale(downsampling)

            fields[i] = waves[i].field
            name = waves[i].params['Name']

            # print(np.shape( fields[i]))
            _waveCount +=1

        else:
            missing_wave = i
    
    sx,sy,sz = np.shape(waves[1].field)
    
    # pyfftw.config.NUM_THREADS = multiprocessing.cpu_count()
    # # pyfftw.config.PLANNER_EFFORT = 'FFTW_MEASURE'
    settings = {'sim_steps':50}
    settings.update(kwargs)

    progressBarStep = int(settings['sim_steps']/20)

    if _waveCount > 1 or progressBarStep == 0: 
        
        if _waveCount==2:
            # _wave,_wavelength,_polarization,_angle = aux.findPhaseMatching(crystal,waves)

            if waves[1].params['Name']=='Kubik' or waves[1].params['Name']=='1030':
                _name = 'shg'
                _polarization = 'e'
            else:
                _name = 'idler'
                _polarization = 'o'


            _wavelength = 0
            if missing_wave == 0:
                _wavelength = 1/(1/waves[1].params['Wavelength']+1/waves[2].params['Wavelength'])
            elif missing_wave == 1:
                _wavelength = 1/(1/waves[0].params['Wavelength']-1/waves[2].params['Wavelength'])
            else:
                _wavelength = 1/(1/waves[0].params['Wavelength']-1/waves[1].params['Wavelength'])

            _name = ['Sum frequency','Signal','Idler']

            newWave = { "Name":   _name[missing_wave],
                "Energy":       0,   "Pulse length": 0,    "Beam radius":  0,
                "Wavelength":   _wavelength, "Polarization": _polarization     }
            newWave = LaserPulse.LaserPulse(canvas,newWave)
            # newWave.propagationAngle = _angle
            waves[missing_wave] = newWave
            # fields[_wave] = waves[_wave].field
            fields[missing_wave] =  np.ones((sx,sy,sz))+1j

            # for i in range(3):
            #     print(np.shape(fields[i]))


        
        # print(newWave.params)
        wavelength = np.zeros(3)
        x,y,z = aux.CreateAxes(canvas)
        
        fz = [3,len(x),len(y),len(z)]
        KZ = [3,len(x),len(y),len(z)]
        n = [3,len(x),len(y),len(z)]
        H = [3,len(x),len(y),len(z)]        
        mixingConstants = [3,len(x),len(y),len(z)]  
        # mixingConstants = np.zeros(3)+0j     
        
        fx = np.fft.fftfreq(len(x),np.abs(x[1]-x[0]))
        fy = np.fft.fftfreq(len(y),np.abs(y[1]-y[0]))
        
        for i in range(3):
            wavelength[i] = waves[i].params['Wavelength']
            tmp = np.fft.fftfreq(len(z),np.abs(z[1]-z[0]))+1/wavelength[i]

            fz[i] = tmp[None,None,:]
        fx = fx[None,:,None]
        fy = fy[:,None,None]
        

        

        for i in range(3):
            pulse = waves[i]
            #########################################################

            Sellmeier_o,Sellmeier_e = refractiveIndex.get(crystal['material'])
            
            
            # angle = -np.deg2rad(pulse.params['angle'] )   # tgere is a problem wirh wavwlengthaxis

            # fz[i] = fz[i]*np.cos(angle) - fx*np.sin(angle)
            # fx = fz[i]*np.sin(angle) + fx*np.cos(angle)

            

            if pulse.params['Polarization']=='o':
                n_o = Sellmeier_o(1/fz[i])
                n_e = n_o
                n[i] = Sellmeier_o(1/fz[i],crystal['theta'],crystal['phi'])
            else:
                n_o = Sellmeier_o(1/fz[i])
                n_e = Sellmeier_e(1/fz[i])
                n[i] = Sellmeier_e(1/fz[i],crystal['theta'],crystal['phi'])

            K  = 2 * np.pi * fz[i]    # for z axis with unit meters is wave vector = angular frequency
            KX = 2 * np.pi * fx
            KY = 2 * np.pi * fy
            
            theta = np.deg2rad(crystal['theta'])
            phi = np.deg2rad(crystal['phi'])
            
            az = np.cos(theta)
            ay = np.sin(theta)*np.cos(phi)
            ax = np.sin(theta)*np.sin(phi)
            A = 1/n[i]**2 #az**2/n_o**2+(1-az**2)/n_e**2
            B = 2*(ax*KX + ay*KY)*az*(1/n_o**2-1/n_e**2)
            C = (KX**2+KY**2)/n_e**2 + (ax*KX + ay*KY)**2 * (1/n_o**2-1/n_e**2) - K**2
            KZ[i] = (-B+np.sqrt(B**2-4*A*C+0j))/2/A

            

            # n[i] = 1/np.sqrt(A)
 

            #########################################################
            
            fields[i] =  fields[i]/np.sqrt(n[i])
                     
            # mixingConstants[i] =  1j*2 * np.pi * fz[i][0,0,0]*crystal['d_eff']/n[i][0,0,0]
            # mixingConstants[i] =  1j*2 * np.pi * fz[i]*crystal['d_eff']/n[i]       # crystal length is no longer *n, is it correct that there is /n?   
            omega = 2 * np.pi * fz[i]
            vg = aux.groupVelocity(2 * np.pi * fz[i]*n[i],(fz[i][0,0,3]-fz[i][0,0,2]))
            mixingConstants[i] =  1j*omega*crystal['d_eff']/n[i]# * vg
        
    #         KZ -= 2*np.pi*(fz - fz[0])/vg[0] 
        vg = aux.groupVelocity(2 * np.pi * fz[1]*n[1],(fz[1][0,0,3]-fz[1][0,0,2]))
        for i in range(3):
            KZ[i] -= 2*np.pi*(fz[1] - 1/waves[1].params['Wavelength'])/vg[0] 
        
        
        fft_plans  = [pyfftw.builders.fftn(np.empty(np.shape(fields[0]), dtype='complex128')) for _ in range(3)]
        ifft_plans = [pyfftw.builders.ifftn(np.empty(np.shape(fields[0]), dtype='complex128')) for _ in range(3)]

        fft_plans_2  = [pyfftw.builders.fftn(np.empty(np.shape(fields[0]), dtype='complex128')) for _ in range(3)]
        ifft_plans_2 = [pyfftw.builders.ifftn(np.empty(np.shape(fields[0]), dtype='complex128')) for _ in range(3)]

    
        def fft_movement(E,H):  # for debugging    
            return [ifft_plans[i](fft_plans[i](E[i])*H[i]) for i in range(3)]
          
        # _wavelength[np.argmax(_wavelength)] = 0
        # _n = crystal.getRefractiveIndex(waves[np.argmax(_wavelength)].wavelength,waves[np.argmax(_wavelength)].polarization)
        # crystalLength = crystal.length/const.C*_n**2 #- self.pulseLength['Pump']
        


        simTime = crystal['length']  #/vg[0] # full range of crystal
        timeStep = simTime/settings['sim_steps']

        H = [np.fft.fftshift(np.exp(1j * np.fft.fftshift(KZ[i] )* timeStep)) for i in range(3)]
        
        
        # for i in range(3):
        #     beamExplorer(np.abs(KZ[i]),x,y,z)
            # beamExplorer(np.abs(np.fft.fftn(fields[i])),x,y,z)
        
        coeffRK = [4,3,sx,sy,sz] 
        tmpField = [3,sx,sy,sz]
        
        
        k = np.zeros(3)
        k[0] = n[0][0,0,0]/wavelength[0]  
        for i in range(2):
            k[i+1] = -n[i+1][0,0,0]/wavelength[i+1]  
        
        # print(k)
        print('------')
        print(np.sum(k))
        print('------')


            # print(KZ[i][0,0,0])
      
        
        def RK4(field2D):
            """4th order runge kutta"""
            def MIXING_EQ(pump,signal,idler):
                """mixing equations"""

                
              
                # d(field_p)/dt = ...
                tmpField[0] = signal*idler
                # d(field_s)/dt = ...
                tmpField[1] = np.conjugate(idler)*pump
                # d(field_i)/dt = ...
                tmpField[2] =   np.conjugate(signal)*pump

                return [ifft_plans_2[j](fft_plans_2[j](tmpField[j])*mixingConstants[j]) for j in range(3)]
                # return [(tmpField[j]*mixingConstants[j]) for j in range(3)]
           
            
            coeffRK[0] = MIXING_EQ(field2D[0],                              field2D[1],                              field2D[2]               )
            coeffRK[1] = MIXING_EQ(field2D[0]+coeffRK[0][0]*timeStep/2,field2D[1]+coeffRK[0][1]*timeStep/2,field2D[2]+coeffRK[0][2]*timeStep/2)
            coeffRK[2] = MIXING_EQ(field2D[0]+coeffRK[1][0]*timeStep/2,field2D[1]+coeffRK[1][1]*timeStep/2,field2D[2]+coeffRK[1][2]*timeStep/2)
            coeffRK[3] = MIXING_EQ(field2D[0]+coeffRK[2][0]*timeStep,  field2D[1]+coeffRK[2][1]*timeStep,  field2D[2]+coeffRK[2][2]*timeStep  )
          
            return [ifft_plans[j](fft_plans[j]( field2D[j]+(coeffRK[0][j]+2*coeffRK[1][j]+2*coeffRK[2][j]+coeffRK[3][j])*timeStep/6) * H[j])  for j in range(3)]
            # return [field2D[j]+(coeffRK[0][j]+2*coeffRK[1][j]+2*coeffRK[2][j]+coeffRK[3][j])*timeStep/6   for j in range(3)]
            # return  [field2D[j]+(coeffRK[0][j]+2*coeffRK[1][j]+2*coeffRK[2][j]+coeffRK[3][j])*timeStep/6 for j in range(3)]
            # coeffRK = MIXING_EQ(field2D[0],field2D[1],field2D[2])
            # return [field2D[j]+(coeffRK[j])*timeStep for j in range(3)]

        # x,y,z = aux.CreateAxes(canvas)
        # x,y = aux.meshgrid(x,y)
        _mr1 = 0
        for i in range(3):
            _mr1 += np.sum(np.abs(fields[i])**2)    # can be improved by calculating energy with radius
        


        # progressBar = '['
        # for i in range(int(settings['sim_steps']/progressBarStep)):
        #     progressBar += '-'
        # progressBar += ']'

        
        # beamExplorer(np.real(fields[0]),x,y,z)
        # beamExplorer(np.real(fields[1]),x,y,z)
        start = time.time()
        simSteps = settings['sim_steps']


        for i in range(settings['sim_steps']):
            
            fields = RK4(fields)

            # beamExplorer(np.real(fields[0]),x,y,z)
            # beamExplorer(np.real(fields[1]),x,y,z)
            

            # fields =  fft_movement(fields,H)
            # fields = [ifft_plans[j](fft_plans[j](fields[j]) * H[j])  for j in range(3)]

            # beamExplorer(np.abs(fields[1])**2,x,y,z)

            if(i%progressBarStep==0):
                progressBar = '#'*(i//progressBarStep)+'-'*((simSteps//progressBarStep)-(i//progressBarStep))
                print(f'[{progressBar}] {(100*i)//simSteps}%',end='\r')
                # beamExplorer(np.abs(fields[1])**2,x,y,z)
        progressBar = '#'*20
        print(f'[{progressBar}] 100%')

        print(f'Sim time = {time.time()-start} s')




        # pulse.field *= _sum/np.sum(np.abs(pulse.field)**2*np.sqrt(np.abs(pulse.spaceAxis*const.C)))   # for the other space dimension

        #######################################################################################
        _mr2 = 0
        for i in range(3):
            _mr2 += np.sum(np.abs(fields[i])**2) 

        print("Manley-Rowe approval rate:", np.round(_mr1/_mr2,6))

        # _beamRadius = np.zeros(3)
        x,y,z = aux.CreateAxes(canvas)
        
        

        # _missingWave = 4
        for i in range(3):

            

            fields[i] =fields[i]*np.sqrt(n[i])  # field outside the material


            waves[i].field = fields[i]
            if type(downsampling) is tuple:
                dx,dz = downsampling
                dx = 1/dx
                dz = 1/dz
            else:
                dz = 1
                
            waves[i].rescale((dx,dz))


        #     _val,_unit = aux.scaleUnits(crystal.length)
        #     _phase = f"OPA: {str(_val)}{_unit}m {crystal.material}, '{crystal.name}'"
        #     waves[i].waveHistory = np.append(waves[i].waveHistory,_phase)


        #     if(self.waves[i].beamRadius>0):
        #         _beamRadius[i] = self.waves[i].beamRadius
        #     else:
        #         _missingWave = i

        
        
        # for i in range(3):
        #     a = np.abs(np.fft.fftshift(np.fft.fft2(waves[i].field)))
        #     a /= np.max(a) 
        #     b = np.abs(np.fft.fftshift(KX))
        #     b /= np.max(b) 
        #     plt.imshow(a+b,aspect='auto')
        #     plt.show()

        
        # waves[_missingWave].beamRadius = np.min(_minRadius[_minRadius>0])
       
        # if _missingWave < 4:
        #     _beamRadius[_missingWave] = np.inf
        #     _referenceWave = self.waves[np.argmin(_beamRadius)]
        #     self.waves[_missingWave].beamRadius = _referenceWave.beamRadius
        #     self.waves[_missingWave].pulseLength = _referenceWave.pulseLength/2/0.85
        #     self.waves[_missingWave].energy = _referenceWave.energy
        if _waveCount==2:
            return newWave
        else:
            return waves[missing_wave]
    else:
        if progressBarStep == 0: print('!!! Not enough steps, sim will fail !!!')
        else:
            print('!!! Missing waves. To run OPA simulation, input 2 or 3 waves. !!!\n' 
                '!!! for SHG use the same wave twice (as signal and idler). !!!')




def LBO_lo(pulse,distance,theta,phi):    # test2, but with k vector
    # walkoff is correct, works only for low index pol. tied to phi
    
    x,y,z = aux.CreateAxes(pulse.canvas)
    fx = np.fft.fftfreq(len(x),np.abs(x[1]-x[0]))
    fy = np.fft.fftfreq(len(y),np.abs(y[1]-y[0]))
    fz = np.fft.fftfreq(len(z),np.abs(z[1]-z[0]))+1/pulse.params['Wavelength']
    fz = fz[None,:,None]
    fy = fy[:,None,None]
    fx = fx[None,None,:]
    wavelength = 1/fz
    # index_x = refractiveIndex.LBO_x(wavelength)
    # index_y = refractiveIndex.LBO_y(wavelength)
    # index_z = refractiveIndex.LBO_z(wavelength)
    # theta = np.deg2rad(theta)
    # phi = np.deg2rad(phi)
    n_x = refractiveIndex.LBO_x(wavelength)
    n_y = refractiveIndex.LBO_y(wavelength)
    n_z = refractiveIndex.LBO_z(wavelength)
    theta = np.deg2rad(phi)
    phi = np.deg2rad(theta)
    
    K  = 2 * np.pi * fz    # for z axis with unit meters is wave vector = angular frequency
    KX = 2 * np.pi * fx
    KY = 2 * np.pi * fy
    # AA = KX*np.cos(theta)*np.cos(phi) - KY*np.cos(theta)*np.sin(phi)
    # BB = -KX*np.sin(theta)*np.cos(phi)+KY*np.sin(theta)*np.sin(phi)

    r11 = np.cos(theta)*np.cos(phi)
    r21 = np.sin(phi)
    r12 = -np.cos(theta)*np.sin(phi)
    r22 = np.cos(phi)
    r13 = np.sin(theta)
    r23 = 0    
    A = (np.sin(phi)**2/n_y**2 + np.cos(phi)**2/n_x**2)*np.sin(theta)**2 + np.cos(theta)**2/n_z**2
    B = -2/n_x**2*np.sin(theta)*np.cos(phi)*(KY*np.sin(phi)+np.cos(theta)*np.cos(phi)*KX) + 2/n_y**2*np.sin(theta)*np.sin(phi)*(KY*np.cos(phi)-np.cos(theta)*np.sin(phi)*KX) + 2/n_z**2*np.sin(theta)*np.cos(theta)*KX
    C = (KX*r11+KY*r21)**2/n_x**2 + (KX*r12+KY*r22)**2/n_y**2 + (KX*r13+KY*r23)**2/n_z**2 - K**2
    KZ = (-B+np.sqrt(B**2-4*A*C+0j))/2/A

    print(1/np.sqrt(A[0]))

    vg = aux.groupVelocity(K/np.sqrt(A),(fz[0,0,3]-fz[0,0,2]))
    KZ -= 2*np.pi*(fz - fz[0])/vg[0] 

    H = np.exp(1j*KZ*np.abs(distance))
  
    pulse.field = np.fft.ifftn(np.fft.fftn(pulse.field) * H)
   



def LBO_hi(pulse,distance,theta,phi):    # test2, but with k vector
    # walkoff is correct, works only for low index pol. tied to phi
    
    x,y,z = aux.CreateAxes(pulse.canvas)
    fx = np.fft.fftfreq(len(x),np.abs(x[1]-x[0]))
    fy = np.fft.fftfreq(len(y),np.abs(y[1]-y[0]))
    fz = np.fft.fftfreq(len(z),np.abs(z[1]-z[0]))+1/pulse.params['Wavelength']
    fz = fz[:,None,None]
    fy = fy[None,:,None]
    fx = fx[None,None,:]
    wavelength = 1/fz
    # index_x = refractiveIndex.LBO_x(wavelength)
    # index_y = refractiveIndex.LBO_y(wavelength)
    # index_z = refractiveIndex.LBO_z(wavelength)
    # theta = np.deg2rad(theta)
    # phi = np.deg2rad(phi)
    n_x = refractiveIndex.LBO_x(wavelength)
    n_y = refractiveIndex.LBO_y(wavelength)
    n_z = refractiveIndex.LBO_z(wavelength)
    theta = np.deg2rad(phi)
    phi = np.deg2rad(theta)
    
    K  = 2 * np.pi * fz    # for z axis with unit meters is wave vector = angular frequency
    KX = 2 * np.pi * fx
    KY = 2 * np.pi * fy
    # AA = KX*np.cos(theta)*np.cos(phi) - KY*np.cos(theta)*np.sin(phi)
    # BB = -KX*np.sin(theta)*np.cos(phi)+KY*np.sin(theta)*np.sin(phi)

    R = np.array(
        [   [np.cos(theta)*np.cos(phi),  -np.cos(theta)*np.sin(phi),  np.sin(theta)],
            [np.sin(phi),                np.cos(phi),                 0            ],
            [-np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi),   np.cos(theta)]
        ])

    # R = np.array(
    #     [   [R[2,0],  R[2,1],  R[2,2]],
    #         [R[1,0],  R[1,1],  R[1,2]],
    #         [-R[0,0],  -R[0,1],  -R[0,2]]
    #     ])
    


    A = R[2,0]**2/n_x**2+R[2,1]**2/n_y**2+R[2,2]**2/n_z**2
    B = 2*KY*(R[1,0]*R[2,0]/n_x**2+R[1,1]*R[2,1]/n_y**2+R[1,2]*R[2,2]/n_z**2) + 2*KX*(R[0,0]*R[2,0]/n_x**2+R[0,1]*R[2,1]/n_y**2+R[0,2]*R[2,2]/n_z**2)
    C = (KX*R[0,0]+KY*R[1,0])**2/n_x**2 + (KX*R[0,1]+KY*R[1,1])**2/n_y**2 + (KX*R[0,2]+KY*R[1,2])**2/n_z**2 - K**2
    KZ = (-B+np.sqrt(B**2-4*A*C+0j))/2/A


    print(1/np.sqrt(A[0]))

    vg = aux.groupVelocity(K/np.sqrt(A),(fz[10,0,0]-fz[9,0,0]))
    KZ -= 2*np.pi*(fz - fz[0])/vg[0] 

    H = np.exp(1j*KZ*np.abs(distance))
  
    pulse.field = np.fft.ifftn(np.fft.fftn(pulse.field) * H)
   