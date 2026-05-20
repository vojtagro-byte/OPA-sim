import numpy as np
import src.functions as aux
import src.const as const
import matplotlib.pyplot as plt
import os
import src.OpticalElements as optics
from src.LaserPulse import LaserPulse

def load_LaserPulse(directory:str,filename:str)->None:
    """
    Load LaserPulse from .npz file and return a new LaserPulse instance.

    Parameters
    ----------
    filename  : str
        Name of the output file (without extension).
    directory : str
        Name of the output directory.

    Example
    -------
    signal = load_LaserPulse()

    """
    # if self.folder:
    #     _folder = os.path.join(self.folder,'waves')
    #     outputDir = os.path.join(os.path.dirname(os.path.dirname(__file__)),_folder)
    # else:
    #     outputDir = os.path.join(os.path.dirname(os.path.dirname(__file__)),'waves')
    filePath = os.path.join(directory, os.path.join(directory, filename+'.npz'))

    data = np.load(filePath, allow_pickle=True)
    obj = LaserPulse.__new__(LaserPulse)

    for key in data:
        setattr(obj, key, data[key])

    obj.canvas = obj.canvas.item()
    obj.params = obj.params.item()
    obj.outputDir = str(obj.outputDir)

    return obj


canvas = { 'x': 20e-3   , 'x points'  : 200,
           'z': 2e-3    , 'z points'  : 100,
           'wavelength'  : 500e-9 }


test = { "Name":   'bb',
    "Energy":      1e-6,   "Pulse length": 3e-12,    "Diameter": 3e-3,
    "Wavelength":  850e-9, "Polarization": 'o'     }
test = LaserPulse(canvas,test)


# with 2.4mm STG1
# 27mJ from Kubik -> 7.0mJ, 16.6mJ | 1.4mJ, 6.3mJ, 8.0mJ
# 24mJ from Kubik -> 5.7mJ, 15.2mJ | 1.1mJ, 5.6mJ, 7.3mJ
# 22mJ from Kubik -> 4.9mJ, 14.1mJ | 0.8mJ, 4.7mJ, 6.2mJ
# with 2.2mm STG1
# 27mJ from Kubik -> 7.0mJ, 16.6mJ | 1.2mJ, 5.7mJ, 7.7mJ
# 24mJ from Kubik -> 5.7mJ, 15.2mJ | 0.8mJ, 4.8mJ, 6.6mJ
# 22mJ from Kubik -> 4.9mJ, 14.1mJ | 0.5mJ, 4.2mJ, 5.5mJ


# without active SHG1 adjustment
# 24mJ from Kubik -> 5.7mJ, 15.2mJ | 1.1mJ, 5.6mJ, 7.3mJ
# 22mJ from Kubik -> 4.9mJ, 14.1mJ | 0.8mJ, 4.7mJ, 6.2mJ
# with active SHG1 adjustment
# 24mJ from Kubik -> 5.7mJ (1.0mm), 15.2mJ | 1.1mJ, 5.6mJ, 7.3mJ
# 22mJ from Kubik -> 5.7mJ (1.1mm), 13.5mJ | 1.0mJ, 4.9mJ, 6.3mJ
# with stg2a no active controll is neecessary

# 24mJ from Kubik -> 5.7mJ, 15.2mJ | 1.1mJ, 5.6mJ, 7.3mJ
# 22mJ from Kubik -> 4.9mJ, 14.1mJ | 0.8mJ, 4.7mJ, 6.2mJ

# 24mJ from Kubik -> 5.7mJ (1.0mm), 15.2mJ | 1.1mJ, 5.6mJ, 7.3mJ
# 22mJ from Kubik -> 4.2mJ (0.9mm), 14.7mJ | 0.5mJ, 4.4mJ, 6.1mJ


# castec LBO 1mm behaves more like 1.2mm in reality




def shg1(plot=True):
    print('=== shg 1 =============================')
    Kubik = { "Name":   'Kubik',
        "Energy":       24e-3/2,   "Pulse length": 2.8e-12,    "Diameter": 2*4.0e-3 ,
        "Wavelength":   1030e-9, "Polarization": 'o'     }
    Kubik = LaserPulse(canvas,Kubik)

    opaStage = {      "Name":   'shg1',
        "material":     "LBO",          "length":        1.0e-3,   "d_eff":  0.828e-12,
        "theta": 13.6+0.85,    "phi": 90,      "non-collinear":    0
    }

    # opaStage = {      "Name":   'shg1',
    #     "material":     "BBO",          "length":        1.0e-3,   "d_eff":  0.828e-12,
    #     "theta": 23.4+0.11,    "phi": 90,      "non-collinear":    0
    # }

    energy = Kubik.show(False)*2
    print('energy in: ',energy)

    # shape = np.shape(Kubik.field)
    # print(shape[0]*shape[1]*shape[2])
    shg1 = optics.OPA(opaStage,None,Kubik,Kubik,downsampling=(1/2,1/2))
    shg1.params['Name'] = 'shg1'
    energy = shg1.show(plot)
    energy += Kubik.show(plot)*2
    print('energy out: ',energy)

    shg1.save()
    Kubik.save()

    print('=======================================')

def shg2(plot=True):
    print('=== shg 2 =============================')
    Kubik = load_LaserPulse(test.outputDir,'Kubik')

    # Kubik.rescale((2,1/4))
    optics.propagation(Kubik, 0.12)
    optics.propagation(Kubik,1e-2,material='FusedSilica')
    optics.propagation(Kubik, 0.27+0.207+0.24)

    # M1 = -1.5*n
    # M2 =  1.0*n
    M1 = -2
    M2 =  1.5
    # Kubik.show()

    n = 2
    Kubik.rescale(n)
    optics.telescope(Kubik,M1,M2)#,ax1=10/2,ax2=12.5/2)
    Kubik.rescale(1/n)
    # optics.propagation(Kubik, 0.25)


    optics.propagation(Kubik,0.325)
    # optics.propagation(Kubik, 0.25)

    # optics.lens(Kubik,-5)

    # Kubik.show()
    # Kubik.rescale((1/2,4))

    # shg1 = load_LaserPulse(test.outputDir,'shg1')
    # shg1.setEnergy(1/100*5e-3)
    # shg1.field = np.roll(shg1.field,10,axis=0)

    # shg1.rescale((2,1/4))
    # OpticalElements.propagation(shg1, 0.12+0.47+0.207+0.24)
    # M1 = -1.5
    # M2 =  1.0
    # OpticalElements.telescope(shg1,M1,M2,10/2,12.5/2)
    # OpticalElements.propagation(shg1,0.325)
    # shg1.rescale((1/2,4))

    opaStage = {      "Name":   'shg2',
        "material":     "LBO",          "length":        3.0e-3,   "d_eff":  0.828e-12,
        "theta": 13.6,    "phi": 90,      "non-collinear":    0
    }
    # opaStage = {      "Name":   'shg2',
    #     "material":     "BBO",          "length":        2e-3,   "d_eff":  0.828e-12,
    #     "theta": 23.4,    "phi": 90,      "non-collinear":    0
    # }


    energy = Kubik.show(False)*2
    print('energy in: ',energy)
    shg2 = optics.OPA(opaStage,None,Kubik,Kubik,downsampling=(1/2,1/2))
    shg2.params['Name'] = 'shg2'
    energy = shg2.show(plot)
    energy += Kubik.show(plot)*2
    print('energy out: ',energy)

    shg2.save()
    print('=======================================')

def stg1(plot=True):
    print('=== stg 1 =============================')
    pump = load_LaserPulse(test.outputDir,'shg1')



    M1 = -0.8
    M2 = 0.5
    pump.rescale((4,1/2))
    optics.propagation(pump, 0.04+0.07+0.05+0.02+0.16)
    optics.telescope(pump,M1,M2)#,15/2,18.5/2)

    optics.propagation(pump,0.25)

    pump.rescale((1/4,2))

    signal = { "Name":   'bb',
    "Energy":      0.5e-6,   "Pulse length": 10e-12,    "Diameter": 3.7e-3,
    "Wavelength":  850e-9, "Polarization": 'o'     }
    signal = LaserPulse(canvas,signal)

    optics.aperture(signal,duration=5e-12,order=1.5)
    signal.setEnergy(signal.params['Energy'])
    # signal = load_LaserPulse(test.outputDir,'bb_seed')
    # signal.setEnergy(0.1e-9)
    # signal.show()
    # pump.addAngle(2.5)

    opaStage = {      "Name":   'stg1',
            "material":     "BBO",          "length":        2.0e-3,   "d_eff":  2.08e-12,
            "theta": 23.04,    "phi": 90,      "non-collinear":    0
        }


    energy = pump.show(plot)
    energy += signal.show(plot)
    print('energy in: ',energy*1e3)
    idler = optics.OPA(opaStage,pump,signal,None,downsampling=(1/2,1/2))
    signal.params['Name'] = 'bb1'
    energy = pump.show(plot)
    energy += signal.show(plot)
    energy += idler.show(0)
    print('energy out: ',energy*1e3)

    signal.save()
    print('=======================================')

def stg2(plot=True):
    print('=== stg 2 =============================')
    pump = load_LaserPulse(test.outputDir,'shg2')
    optics.propagation(pump, 0.46)
    signal = load_LaserPulse(test.outputDir,'bb1')

    # signal.setEnergy(2)

    # signal = load_LaserPulse(test.outputDir,'bb_seed_stg2')
    # signal.setEnergy(0.6e-3)
    # pump.setEnergy(12.3e-3)

    M1 = 0.3
    M2 = -1.2
    # 4x is too much (0.3,1.2) - very square, 7.3mJ, 13.6mJ
    # 3.3x (0.3,1.0) - propably won't fit, 7.27mJ, 13.6mJ
    # 3x is ok (0.4,1.2) - perfect fit, 7.25mJ, 13.6mJ, stg2 is in very deep saturation, but far from second round
    # 2.5x (0.4,1.0) - slightly smaller, 7.13mJ, 13.4mJ
    

    signal.rescale((3,1))

    optics.propagation(signal, 0.67)
    optics.telescope(signal,M1,M2)#,9/2,5/2)
    optics.propagation(signal,0.26)

    signal.rescale((1/3,1))


    opaStage = {      "Name":   'stg2',
            "material":     "BBO",          "length":        2e-3,   "d_eff":  2.08e-12,
            "theta": 23.04,    "phi": 90,      "non-collinear":    0,   "walk-off":np.rad2deg(58.35e-3)     # non-collinear angle is between pump and signal
        }

    energy = pump.show(plot)
    energy += signal.show(plot)
    print('energy in: ',energy*1e3)
    idler = optics.OPA(opaStage,pump,signal,None,downsampling=(1/2,1)) # rescaling with 1/4 gives weird results with spline interpolation
    signal.params['Name'] = 'bb2'
    pump.params['Name'] = 'shg2a'
    energy = pump.show(plot)
    energy += signal.show(plot)
    energy += idler.show(0)
    print('energy out: ',energy*1e3)

    signal.save()
    pump.save()
    print('=======================================')

def stg2a(plot=True):
    print('=== shg 2a ============================')
    pump = load_LaserPulse(test.outputDir,'shg2a')
    optics.propagation(pump, 0.39+0.66+0.36)

    # pump.field = np.roll(pump.field,20,axis=2)



    signal = load_LaserPulse(test.outputDir,'bb2')
    optics.propagation(signal, 0.39+0.66+0.36)


    opaStage = {      "Name":   'stg2a',
            "material":     "BBO",          "length":        1e-3,   "d_eff":  2.08e-12,
            "theta": 23.04,    "phi": 90,      "non-collinear":    0,   "walk-off":np.rad2deg(58.35e-3)     # non-collinear angle is between pump and signal
        }
    
    plot_input = 1


    energy = pump.show(plot_input)
    energy += signal.show(plot_input)
    print('energy in: ',energy)
    idler = optics.OPA(opaStage,pump,signal,None,downsampling=(0.5,0.5),sim_steps=100)
    signal.params['Name'] = 'bb2a'
    energy = pump.show(plot)
    energy += signal.show(plot)
    energy += idler.show(plot)
    print('energy out: ',energy)

    signal.save()
    print('=======================================')

def stg4(plot=True):
    print('=== shg 4 =============================')
    Kuba = { "Name":   'Kuba',
        "Energy":       20e-3,   "Pulse length": 3.2e-12,    "Diameter": 2*3.6e-3 ,
        "Wavelength":   515e-9, "Polarization": 'e'     }
    pump = LaserPulse(canvas,Kuba)
    pump2 = LaserPulse(canvas,Kuba)

    signal = load_LaserPulse(test.outputDir,'bb2a')

    signal.rescale((2,1/4))

    M1 = 0.5
    M2 =-0.8
    OpticalElements.propagation(signal, 0.7)
    OpticalElements.telescope(signal,M1,M2)
    OpticalElements.propagation(signal,2.5)

    signal.rescale((1/2,4))

    opaStage = {      "Name":   'stg4',
        "Material":     "LBO",          "Length":        2e-3,   "d_eff":  0.828e-12,
        "theta": 90,    "phi":16.7,      "non-collinear":    0,   "walk-off":np.rad2deg(58.35e-3)     # non-collinear angle is between pump and signal
    }


    energy = pump.show(plot)
    energy += signal.show(plot)
    print('energy in: ',energy)
    idler = OpticalElements.OPA(opaStage,pump,signal,None,downsampling=1/4)
    signal.params['Name'] = 'bb4'
    energy = pump.show(plot)
    energy += signal.show(plot)
    energy += idler.show(plot)
    print('energy out: ',energy)


    OpticalElements.propagation(signal, const.C*12.5e-9)

    energy = pump2.show(plot)
    energy += signal.show(plot)
    print('energy in: ',energy)
    idler = OpticalElements.OPA(opaStage,pump2,signal,None,downsampling=1/4)
    signal.params['Name'] = 'bb4'
    energy = pump2.show(plot)
    energy += signal.show(plot)
    energy += idler.show(plot)
    print('energy out: ',energy)

    signal.save()
    print('=======================================')



# # print(np.shape(test.field))
# test.rescale((1/2,1/2))
# test.rescale((2,2))
# # print(np.shape(test.field))
# test.show()


# shg1(0)
# shg2()
# stg1()
# stg2()
stg2a()


# a = load_LaserPulse(test.outputDir,'shg2')
# optics.propagation(a,2)
# a.show()