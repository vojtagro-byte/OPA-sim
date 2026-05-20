# import numpy as np
# import src.functions as aux
# import src.const as const
# import matplotlib.pyplot as plt
# import os
# import src.OpticalElements as optics
# from src.LaserPulse import LaserPulse


import numpy as np
import matplotlib.pyplot as plt
import os

from src import functions as aux
from src import const
from src.LaserPulse import LaserPulse
from src import OpticalElements as optics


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







canvas = { 'x': 0.5e-3   , 'x points'  : 200,
           'z': 0.5e-3    , 'z points'  : 200}

test = { "Name":   'test',
    "Energy":       50e-3,   "Pulse length": 20e-15,    "Diameter": 0.2e-3 ,
    "Wavelength":   1030e-9, "Polarization": 'o'  , 'angle': 0, 'order': (1,1)  }
test = LaserPulse(canvas,test)
# optics.lens(test,100e-3)

x,_,_ = aux.CreateAxes(test.canvas)


# test.field *= np.exp(1j*x[None,:,None]*1e4)
# optics.propagation(test,5e-3,material='Vacuum')

test.show()
optics.propagation(test,5e-3,material='Vacuum')
test.show()
# 106-69=47