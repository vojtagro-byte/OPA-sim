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


canvas = { 'x': 40e-3   , 'x points'  : 100,
           'z': 1.5    , 'z points'  : 50 }


test = { "Name":   'bb',
    "Energy":      1e-6,   "Pulse length": 1e-9,    "Diameter": 3e-3,
    "Wavelength":  850e-9, "Polarization": 'o'     }
test = LaserPulse(canvas,test)




def stg1(plot=True):
    print('=== stg 1 =============================')

    pump = { "Name":   '515',
    "Energy":       250e-3,   "Pulse length": 2.6e-9,    "Diameter": 1.45*7.5e-3 ,
    "Wavelength":   515e-9, "Polarization": 'e' , 'order':(10,40)    }
    pump = LaserPulse(canvas,pump)

    # pump.show()



    signal = { "Name":   'L2 seed',
    "Energy":      100e-6,   "Pulse length": 1.5e-9,    "Diameter": 7.5e-3,
    "Wavelength":  830e-9, "Polarization": 'o'     }
    signal = LaserPulse(canvas,signal)







    opaStage = {      "Name":   'stg1',
            "material":     "BBO",          "length":        20e-3,   "d_eff":  2.08e-12,
            "theta": 22.936,    "phi": 90,      "non-collinear":    0
        }


    energy = pump.show(plot)
    energy += signal.show(plot)
    print('energy in: ',energy)
    idler = optics.OPA(opaStage,pump,signal,None,downsampling=(1,1))
    signal.params['Name'] = 'L2 stg1'
    energy = pump.show(plot)
    energy += signal.show(plot)
    energy += idler.show(plot)
    print('energy out: ',energy)

    signal.save()
    print('=======================================')

def stg2(plot=True):
    print('=== stg 2 =============================')


    pump = { "Name":   '515',
    "Energy":       250e-3,   "Pulse length": 2.6e-9,    "Diameter": 1.45*7.5e-3 ,
    "Wavelength":   515e-9, "Polarization": 'e' , 'order':  (10,40)  }
    pump = LaserPulse(canvas,pump)


    signal = load_LaserPulse(test.outputDir,'L2 stg1')

    



    opaStage = {      "Name":   'stg2',
            "material":     "BBO",          "length":        6e-3,   "d_eff":  2.08e-12,
            "theta":22.936,    "phi": 90,      "non-collinear":    0
        }


    energy = pump.show(0)
    energy += signal.show(0)
    print('energy in: ',energy)
    idler = optics.OPA(opaStage,pump,signal,None,downsampling=(1,1))
    signal.params['Name'] = 'L2 stg2'
    energy = pump.show(plot)
    energy += signal.show(plot)
    energy += idler.show(plot)
    print('energy out: ',energy)

    signal.save()
    print('=======================================')



def stg3(plot=True):
    print('=== stg 3 =============================')


    pump = { "Name":   '515',
    "Energy":       4,   "Pulse length": 2.6e-9,    "Diameter": 1.45*29e-3 ,
    "Wavelength":   515e-9, "Polarization": 'e' , 'order':(10,20)   }
    pump = LaserPulse(canvas,pump)


    signal = load_LaserPulse(test.outputDir,'L2 stg2')

    signal.move(x=0.5e-3)

    optics.propagation(signal,5)

    optics.lens(signal,5)
    optics.propagation(signal,25)
    optics.lens(signal,20)

    optics.propagation(signal,20)




    opaStage = {      "Name":   'stg3',
            "material":     "LBO",          "length":        25e-3,   "d_eff":   0.828e-12,
            "theta": 12.25,    "phi": 90,      "non-collinear":    0
        }


    energy = pump.show(plot)
    energy += signal.show(plot)
    print('energy in: ',energy)
    idler = optics.OPA(opaStage,pump,signal,None,downsampling=(1,1))
    signal.params['Name'] = 'L2 stg3'
    energy = pump.show(plot)
    energy += signal.show(plot)
    energy += idler.show(plot)
    print('energy out: ',energy)

    signal.save()
    print('=======================================')



def stg4(plot=True):
    print('=== stg 4 =============================')


    pump = { "Name":   '515',
    "Energy":       4,   "Pulse length": 2.6e-9,    "Diameter": 1.45*29e-3 ,
    "Wavelength":   515e-9, "Polarization": 'e' , 'order':(10,20)   }
    pump = LaserPulse(canvas,pump)


    signal = load_LaserPulse(test.outputDir,'L2 stg3')




    opaStage = {      "Name":   'stg4',
            "material":     "LBO",          "length":        13e-3,   "d_eff":   0.828e-12,
            "theta": 12.25,    "phi": 90,      "non-collinear":    0
        }



    energy = pump.show(plot)
    energy += signal.show(plot)
    print('energy in: ',energy)
    idler = optics.OPA(opaStage,pump,signal,None,downsampling=(1,1))
    signal.params['Name'] = 'L2 stg4'
    energy = pump.show(plot)
    energy += signal.show(plot)
    energy += idler.show(plot)
    print('energy out: ',energy)

    signal.save()
    print('=======================================')


# stg1()
# stg2()
# stg3()
stg4()
