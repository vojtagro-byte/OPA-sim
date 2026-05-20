
import numpy as np
import os
import src.const as const
# import src.const as const
# from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
# for procspec spectral files ->
import shutil
import glob
import xml.etree.ElementTree as ET

import time



def GaussianProfile(x:np.ndarray,rX:float,y:np.ndarray=None,rY:float=None,z:np.ndarray=None,rZ:float=None,angle:float=(0,0,0),order:float=(1,1,1))->np.ndarray:
    """
    Generate a Gaussian intensity profile in 1D, 2D, or 3D, based on input 1D coordinates. 
    
    Parameters
    ----------
    x : ndarray
        1D coordinate array along the x-axis.
    rX : float
        Radius (1/e^2) along the x-axis.

    y : ndarray, optional
        1D coordinate array along the y-axis. If provided, a 2D or 3D
        Gaussian will be generated.
    rY : float, optional
        Radius (1/e^2) along the y-axis.

    z : ndarray, optional
        1D coordinate array along the z-axis. If provided together with
        `x` and `y`, a 3D Gaussian will be generated.
    rZ : float, optional
        Radius (1/e^2) along the z-axis.

    angle : float or tuple of float, optional
        Rotation angles in degrees.
        - If a single value is provided, it represents rotation around
          the z-axis.
        - If a tuple `(ax, ay, az)` is provided, it represents rotations
          around the x, y, and z axes respectively. 

        Rotations follow the right-hand rule.

    order : float or tuple of float, optional
        Order of the super-Gaussian function. 
        Tuple length changes the shape as follows:
        - Single value - ellipsoidal, G = exp( (a+b+c)^o1 ) 
        - Two values   - elliptical,  G = exp( (a+b)^o1 + c^o2 ) 
        - Three values - rectangular, G = exp( a^o1 + b^o2 + c^o3 ) 

    Note: 
    -------
    - The equation is: G = exp( - ( a + b + c ) ), where a = (x/rX)^2*2
    - The function uses broadcasting to avoid meshgrid memory allocation.
    
    Returns
    -------
    ndarray
        Gaussian profile with shape:

        - `(Nx,)` for 1D
        - `(Ny, Nx)` for 2D
        - `(Nz, Ny, Nx)` for 3D
    """

    if type(y) is np.ndarray:       # 2D
        if type(z) is np.ndarray:   # 3D
            X = x[:, None, None]
            Y = y[None, :, None]
            Z = z[None, None, :]
        else:
            X = x[:, None]
            Y = y[None, :]
            Z = 0
            rZ = 1
    else:                           # 1D
        X,Y,Z = x,0,0
        rY,rZ = 1,1

    if type(angle) is tuple:
        ax,ay,az = np.deg2rad(angle)
    else: 
        ax,ay,az = 0,0,np.deg2rad(angle)
    
    if type(order) is tuple:
        if len(order) == 2:
            order_square = (1,1,0)
            order_ellipse = order
            order_sphere = 1
        else:
            order_square = order
            order_ellipse = (1,0)
            order_sphere = 1
    else:
        order_square = (1,1,1)
        order_ellipse = (1,0)
        order_sphere = order

        

    X1 =  np.cos(az)*X - np.sin(az)*Y
    Y1 =  np.sin(az)*X + np.cos(az)*Y
    Z1 =  Z

    X2 =  np.cos(ay)*X1 + np.sin(ay)*Z1
    Y2 =  Y1
    Z2 = -np.sin(ay)*X1 + np.cos(ay)*Z1

    Xr =  X2
    Yr =  np.cos(ax)*Y2 - np.sin(ax)*Z2
    Zr =  np.sin(ax)*Y2 + np.cos(ax)*Z2

    # rX = rX**order_square[0]
    # rY = rY**order_square[1]
    # rZ = rZ**order_square[2]

    # rX *= order_square[0]

    # print(rZ)
    # rZ *= (2/(order_square[2]+order_ellipse[1])*np.log(100/13.5) )**(1/4)
    # print(rZ)

    return np.exp( - ( ( ( (Xr/rX)**2*2 )**order_square[0] 
                        +( (Yr/rY)**2*2 )**order_square[1] )**order_ellipse[0] 
                        +( (Zr/rZ)**2*2 )**(order_square[2]+order_ellipse[1] ) )**order_sphere )

def ScaleUnits(value:float,return_scale:bool=False)->(float,str):
    """
    Scales a numerical value to an appropriate SI unit prefix.

    Parameters
    ----------
    value        : float
        The non-negative numeric value to scale.
    return_scale : bool=False
        Returns the scaling factor.

    Returns
    -------
    tuple
        (scaled_value, prefix, scaling) where:
            scaled_value : float
                Either scaled value or scale (if return_scale is True)
            prefix       : str
                The SI unit prefix ("P","T","G", "M", "k", "m", "u", "n", "p", "f", "a"),
                or an empty string if no scaling is applied.
            scaling      : float
                The appropriate scale.
    """
    _value = np.abs(value)
    _unit = ''
    _scale = 1
    if _value >= 1e15:      _scale,_unit = 1e-15,  "P"
    elif _value >= 1e12:    _scale,_unit = 1e-12,  "T"
    elif _value >= 1e9:     _scale,_unit = 1e-9,   "G"
    elif _value >= 1e6:     _scale,_unit = 1e-6,   "M"
    elif _value >= 1e3:     _scale,_unit = 1e-3,   "k"
    elif _value >= 1e-3:    _scale,_unit = 1e3,    "m"
    elif _value >= 1e-6:    _scale,_unit = 1e6,    "u"
    elif _value >= 1e-9:    _scale,_unit = 1e9,    "n"
    elif _value >= 1e-12:   _scale,_unit = 1e12,   "p"
    elif _value >= 1e-15:   _scale,_unit = 1e15,   "f"
    elif _value >= 1e-18:   _scale,_unit = 1e18,   "a"
    if return_scale:
        return _scale,_unit
    else:
        return _value*_scale,_unit

def CreateAxes(params):
    x_axis = np.linspace(-params['x']/2,params['x']/2,params['x points'],endpoint=False)
    y_axis = np.copy(x_axis)
    z_axis = np.linspace(-params['z']/2,params['z']/2,params['z points'],endpoint=False)
    return x_axis,y_axis,z_axis

def groupVelocity(k,dF):
    tmp = Derivation(k,2*np.pi*dF)
    groupVelocity = 1/tmp
    return groupVelocity

def resize_by_padding(array, new_shape):
    old_shape = array.shape

    result = np.zeros(new_shape, dtype=array.dtype)

    slices_old = []
    slices_new = []

    for o, n in zip(old_shape, new_shape):
        if n >= o:
            # padding
            start_new = (n - o) // 2
            slices_new.append(slice(start_new, start_new + o))
            slices_old.append(slice(None))
        else:
            # cropping
            start_old = (o - n) // 2
            slices_old.append(slice(start_old, start_old + n))
            slices_new.append(slice(None))

    result[tuple(slices_new)] = array[tuple(slices_old)]
    return result


def resizeArray(array:np.ndarray,factor:float)->np.ndarray:  
    """
    conserves energy
    """
    start = time.time()
    
    nx, ny, nz = array.shape

    if type(factor) is tuple:
        new_shape = (int(nx*factor[0]),int(ny*factor[0]),int(nz*factor[1]))
    else:
        new_shape = (int(nx*factor),int(ny*factor),int(nz*factor))


    nx2, ny2, nz2 = new_shape
    
    # FFT
    F = np.fft.fftn(array)
    F = np.fft.fftshift(F)
    
    # Create new frequency grid
    F2 = np.zeros(new_shape, dtype=complex)
    
    # Find min overlap
    nx_min = min(nx, nx2)
    ny_min = min(ny, ny2)
    nz_min = min(nz, nz2)
    
    # Center indices
    cx, cy, cz = nx//2, ny//2, nz//2
    cx2, cy2, cz2 = nx2//2, ny2//2, nz2//2
    
    # Copy central frequencies
    F2[
        cx2 - nx_min//2 : cx2 + nx_min//2,
        cy2 - ny_min//2 : cy2 + ny_min//2,
        cz2 - nz_min//2 : cz2 + nz_min//2
    ] = F[
        cx - nx_min//2 : cx + nx_min//2,
        cy - ny_min//2 : cy + ny_min//2,
        cz - nz_min//2 : cz + nz_min//2
    ]
    
    # Inverse FFT
    F2 = np.fft.ifftshift(F2)
    A2 = np.fft.ifftn(F2)
    
    # Normalize (important!)
    scale = (nx2 * ny2 * nz2) / (nx * ny * nz)
     
    
    print(f'rescale time = {time.time()-start} s')

    return A2 * scale



def GaussianBlur(array:np.ndarray,radius:int)->np.ndarray:
    """
    Apply gaussian blur filter to remove sharp peaks for post-processing.

    Parameters
    ----------
    array  : np.ndarray
        Array to filter.
    radius : int
        Radius of the gaussian profile [points]. More points => stronger effect.
    """
    if array.ndim == 1:
        radius = np.abs(radius)
        _x = np.linspace(-1,1,radius*2+1)
        _sigma = 1
        _kernel = np.exp(-(_x**2) / (2 * _sigma**2))
        _kernel /= np.sum(_kernel)
        blurred = np.copy(array)
        for i in range(2):
            blurred = np.convolve(blurred, _kernel, mode='same')
        return blurred/np.max(blurred)*np.max(array)






def Centroid(data:np.ndarray,time:np.ndarray=None,space:np.ndarray=None)->np.ndarray:
    """
    Get centroid of given 1D or 2D array. If time and space axes are provided, the coordinate will use axes units, otherwise points.

    Parameters
    ----------
    array : np.ndarray
        Data array to analyze.
    time : np.ndarray, optional
        1D array or 2D mesh.
    space : np.ndarray, optional
        1D array or 2D mesh.

    Returns
    -------
    np.ndarray
        Center position of the intensity distribution. Index or coordinate in space-time.
    """

    if len(np.shape(data))==1: # 1D
        _output = 0
        if type(time) is not np.ndarray:
            axis = np.arange(0,len(data))
        else:
            axis = np.copy(time)
        if(np.sum(data)>0):
            _output = np.sum(axis * data) / np.sum(data)
            if type(time) is not np.ndarray:
                _output = int(_output)
        return _output
    else: # 2D
        _output = np.zeros(2)
        if type(time) is not np.ndarray:
            _ax1 = np.arange(0,np.shape(data)[0])
        else:
            _ax0 = np.copy(time[0])
        if type(space) is not np.ndarray:
            _ax0 = np.arange(0,np.shape(data)[1])
        else:
            _ax1 = np.copy(space[:,0])

        axis = np.meshgrid(_ax0,_ax1)

        if np.sum(data)>0:
            # array = np.copy(data)
            # array[array<np.max(np.abs(array))/2] = 0


            for i in range(2):
                _output[i] = np.sum(axis[i]*data)/np.sum(data)

            if type(time) is not np.ndarray:
                for i in range(2):
                    _output[i] = int(_output[i])
        return np.flip(_output)

def FindRangeIndex(array:np.ndarray, threshold:float,axis:int=None)->tuple[int,int]:
    """
    Find the indices of the 'array', where the array value rises above 'threshold' value.
    Useful when searching for values like beam radius or spectral width.

    Parameters
    ----------
    array     : np.ndarray
        The array to search.
    threshold : float
        The threshold value.
    integrate : int, optional
        For 2D array, select which axis to integrate over. The index is relevant to the other axis.

    Returns
    -------
    tuple[int,int]
        The first value to cross the threshold from the beginning and the end of the array.
    """
    if len(np.shape(array))==1:   # 1D sim
        _mask = np.abs(array)>threshold
        _weight = np.linspace(0,1,len(array))
        return np.array([int(np.argmax(np.abs(_mask*np.flip(_weight)))),int(np.argmax(np.abs(_mask*_weight)))])
    else:   # 2D sim
        _mask = np.abs(array)>threshold
        _mask = np.sum(_mask*1,axis=axis)
        _mask = _mask>0
        _weight = np.linspace(0,1,len(_mask))
        return np.array([int(np.argmax(np.abs(_mask*np.flip(_weight)))),int(np.argmax(np.abs(_mask*_weight)))])
    
        # a = np.abs(array)
        # a += np.min(a)
        # a /= np.max(a)
        # a[a<threshold] = 0

      
        # _mask =  np.sum(a,axis=0)>0
        # _weight = np.linspace(0,1,len(_mask))
      
        # return np.array([int(np.argmax(np.abs(np.flip(_weight)*_mask))),int(np.argmax(np.abs(_weight)*_mask))])

def Derivation(array:np.ndarray,step:int,axis:int=None)->np.ndarray:
    if len(np.shape(array))==1:   # 1D sim
        return (array-np.roll(array,1))/step
    else:
        return (array-np.roll(array,1,axis=axis))/step

def fwhm2sigma(fwhm:float)->float:
    """
    Convert Full width at half maximum of gaussian intensity profile to radius.
    """
    return fwhm/(2*np.sqrt(2*np.log(2)))*2

def sigma2fwhm(sigma:float)->float:
    """
    Convert radius of gaussian intensity profile to Full width at half maximum.
    """
    return sigma*(2*np.sqrt(2*np.log(2)))/2




def calculate_walk_off(n_o,n_e,theta):

    return np.arctan(n_o**2/n_e**2*np.tan(theta))-theta
  
def findPhaseMatching(crystal,waves):
    """
    input: waves = [pump,signal,idler]
    all inputs must be Crystal and LaserPulse objects
    propagation angle is in plane, where the crystal angle is not 90° (either theta or phi)
    """
    # load known parameters
    _inputWavelengths = np.zeros(3)
    _inputAngles = np.zeros(3)
    _waveVector = np.zeros((3,4))   # 3 waves, 2 possible wavelengths with 2 possible polarizaitons


    for i in range(3):
        _thetaPropagation = 0
        _phiPropagation = 0

        if(waves[i]):
            _inputWavelengths[i] = waves[i].wavelength
            _inputAngles[i] = waves[i].propagationAngle

            _waveVector[i] = 2*np.pi*crystal.getRefractiveIndex(waves[i].wavelength,waves[i].polarization) / waves[i].wavelength #*np.cos(np.deg2rad(_inputAngles[i])) # the search for pm condition is strictly on time axis
        else:
            _missingWave = i

    # find possible wavelengths
    _missingWavelengths = np.zeros(2)
    _missingWavelengths[0] = np.sum(1/_inputWavelengths[_inputWavelengths!=0])  # this is actually 1/wavelength


    _inputWavelengths[np.argmax(_inputWavelengths)] = -_inputWavelengths[np.argmax(_inputWavelengths)]
    _missingWavelengths[1] = np.sum(1/_inputWavelengths[_inputWavelengths!=0])
    _inputWavelengths = np.abs(_inputWavelengths)
    _missingAngles = np.zeros(2)

    # waves[_missingWave].propagationAngle = np.rad2deg(np.arcsin(np.sin(np.deg2rad(_nonCollinearAngle))*))
    # _angles[_missingWave] = waves[_missingWave].propagationAngle


    for i in range(2):
        if( _missingWavelengths[i]!=0):
            _inputWavelengths[_missingWave] = 0 # important for second wavelength
            _missingWavelengths[i] = np.abs(1/ _missingWavelengths[i])

            # calculate angles

            # print(np.rad2deg(np.arcsin( 2*np.sin(np.deg2rad(_angles[1]-_angles[2])))))
            if _missingWave==2: _missingAngles[i] = _inputAngles[1] - np.rad2deg(np.arcsin( np.sin(np.deg2rad(_inputAngles[1]-_inputAngles[0])) * _missingWavelengths[i] / np.min(_inputWavelengths[_inputWavelengths!=0])  ))
            if _missingWave==1: _missingAngles[i] = _inputAngles[0] + np.rad2deg(np.arcsin( np.sin(np.deg2rad(_inputAngles[0]-_inputAngles[2])) * np.max(_inputWavelengths) / _missingWavelengths[i]  ))
            if _missingWave==0: _missingAngles[i] = _inputAngles[1] + np.rad2deg(np.arcsin( np.sin(np.deg2rad(_inputAngles[1]-_inputAngles[2])) * np.max(_inputWavelengths) / _missingWavelengths[i] ))


            # print( f'{_missingWavelengths[i]*1e9:.4} nm @ { _missingAngles[i]:.4} deg' )




            _waveVector[_missingWave,0+2*i] = 2*np.pi*crystal.getRefractiveIndex(_missingWavelengths[i],'o')/_missingWavelengths[i] #* np.cos(np.deg2rad(_missingAngles)[i])
            _waveVector[_missingWave,1+2*i] = 2*np.pi*crystal.getRefractiveIndex(_missingWavelengths[i],'e')/_missingWavelengths[i] #* np.cos(np.deg2rad(_missingAngles)[i])


            # subtract pump wave vector
            _inputWavelengths[_missingWave] = _missingWavelengths[i]
            _waveVector[np.argmin(_inputWavelengths),0+2*i] *= -1
            _waveVector[np.argmin(_inputWavelengths),1+2*i]  *= -1

    # print(_waveVector)
    # print(np.abs(np.sum(_waveVector,axis=0)))

    _missing = np.argmin(np.abs(np.sum(_waveVector,axis=0)))

    if(_missing==0): _missingWavelength,_missingPolarization,_missingAngle = _missingWavelengths[0],'o',_missingAngles[0]
    if(_missing==1): _missingWavelength,_missingPolarization,_missingAngle = _missingWavelengths[0],'e',_missingAngles[0]
    if(_missing==2): _missingWavelength,_missingPolarization,_missingAngle = _missingWavelengths[1],'o',_missingAngles[1]
    if(_missing==3): _missingWavelength,_missingPolarization,_missingAngle = _missingWavelengths[1],'e',_missingAngles[1]

    return _missingWave,_missingWavelength,_missingPolarization,_missingAngle



def D4sigma(profile,axis):
    return 4*np.sqrt(np.sum(profile*axis**2)/np.sum(profile))


def findNearestIndex(array, value):
    idx = np.argmin(np.abs(array - value))
    return idx

def rescale(newXaxis, oldXaxis, oldYaxis):
    """increase or decrease the lenght of the array"""
    rescaledArray = 1j*np.zeros(len(newXaxis))
    for i in range(len(newXaxis)):
        rescaledArray[i] = oldYaxis[findNearestIndex(oldXaxis,newXaxis[i])]
    return rescaledArray



def step_function(_x,_x0,_fwhm):
    return _fwhm/2>np.abs(_x-_x0)


def tilted_k_2d(speedOfLight,_x, _x0, _y, _y0, alpha,refractiveIndex):
    alpha = np.deg2rad(alpha)
    x_rot = (_x-_x0) * np.cos(alpha) - (_y-_y0) * np.sin(alpha)
    y_rot = (_x-_x0) * np.sin(alpha) + (_y-_y0) * np.cos(alpha)
    return (2*np.pi*x_rot/speedOfLight*refractiveIndex)



def stretch_fft_2d_complex(data, magnification):
    # Step 1: Forward 2D FFT
    old_shape = np.shape(data)
    new_shape = np.array([int(np.round(old_shape[0]*magnification)),old_shape[1]])

    fft_data = np.fft.fft2(data)
    fft_shifted = np.fft.fftshift(fft_data)

    # Step 2: Prepare new complex FFT array (zero-padded or cropped)
    new_fft = np.zeros(new_shape, dtype=np.complex128)

    # Step 3: Calculate center positions
    old_center = np.array(old_shape) // 2
    new_center = np.array(new_shape) // 2


    # Step 4: Compute slice ranges for both axes
    for i in range(2):
        min_len = min(old_shape[i], new_shape[i])
        start_old = old_center[i] - min_len // 2
        end_old = start_old + min_len

        start_new = new_center[i] - min_len // 2
        end_new = start_new + min_len

        if i == 0:
            row_slice_old = slice(start_old, end_old)
            row_slice_new = slice(start_new, end_new)
        else:
            col_slice_old = slice(start_old, end_old)
            col_slice_new = slice(start_new, end_new)

    # Step 5: Copy relevant region
    new_fft[row_slice_new, col_slice_new] = fft_shifted[row_slice_old, col_slice_old]

    stretched = np.fft.ifft2(np.fft.ifftshift(new_fft))
    cut = np.zeros(old_shape, dtype=np.complex128)

    # plt.contourf(np.abs(stretched),levels=20)
    # plt.show()

    shape_adjustment = (new_shape[0]-old_shape[0])//2
    if shape_adjustment>0:
        for i in range(old_shape[0]):
            cut[i] = stretched[i+shape_adjustment]
    else:
        for i in range(new_shape[0]):
            cut[i-shape_adjustment] = stretched[i]


    # im = plt.pcolormesh(np.abs(cut-data))
    # plt.colorbar(im)
    # plt.show()
    # print(np.sum(np.abs(data)))
    # print(np.sum(np.abs(cut)))

    return cut



def resampleX(array,scale_factor):
    from scipy.interpolate import RegularGridInterpolator

    # # Find the center of the beam
    # center = center_of_mass(np.abs(array)

    # Setup data
    old_ny, old_nx = np.shape(array)
    x = np.linspace(0, 1, old_nx)
    y = np.linspace(-1, 1, old_ny)
    X, Y = np.meshgrid(x, y)

    # Create an interpolator
    interp = RegularGridInterpolator((y, x), array)

    # Create a new grid
    new_nx = old_nx
    new_ny = int(old_ny * scale_factor)
    x_new = np.linspace(0, 1, new_nx)
    y_new = np.linspace(-1, 1, new_ny)
    X_new, Y_new = np.meshgrid(x_new, y_new)

    # Output array
    points_new = np.stack((Y_new.ravel(), X_new.ravel()), axis=-1)
    resampled_data = interp(points_new).reshape(new_ny, new_nx)

    # Center and cut to original size
    output = 1j*np.zeros((old_ny,old_nx))
    if new_ny<old_ny:
        output[:new_ny] = np.copy(resampled_data[:new_ny])
        output = np.roll(output,int((old_ny-new_ny) /2),axis=0)
    else:
        resampled_data = np.roll(resampled_data,int((old_ny-new_ny) /2),axis=0)
        output = np.copy(resampled_data[:old_ny])

    # # Plotting
    # fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    # axs[0].imshow(np.abs(array))
    # axs[0].set_title(f'Original: {old_ny} x {old_nx}')
    # axs[1].imshow(np.abs(output))
    # axs[1].set_title(f'Resampled: {new_ny} x {new_nx} (scale={scale_factor})')
    # plt.tight_layout()
    # plt.show()
    return output



def load(name, skprws=0,cols=None,rows=None):
    dirname = os.path.dirname(__file__)
    path = os.path.join(dirname, name)      # load data from local directory
    # print(path)
    data = np.loadtxt(path, skiprows=skprws,max_rows=rows, usecols=cols)            # load text
    return np.transpose(data)


def approx_gaussian_beam(_x,_y,_sigma):
    center = _x[np.argmax(_y)]
    popt, pcov = curve_fit(gaussianBeam2D, _x, np.abs(_y)/np.max(np.abs(_y)), p0=(center,_sigma))
    # print(popt)

    # plt.plot(_x,np.max(_y)*gaussianBeam2D(_x, popt[0], popt[1]),color="red",linestyle='--')
    return popt



def readProcSpecFile(filePath):
    def parseNodeText(node):
        nodeText = node.text
        if 'true' == nodeText or 'false' == nodeText:
            return nodeText == 'true'
        try:
            return int(nodeText)
        except:
            pass
        try:
            return float(nodeText)
        except:
            pass
        return nodeText

    def extractArrayFromNode(node):
        arr = []
        for val in node:
            arr.append(parseNodeText(val))
        if 'double' in node[0].tag:
            dt = np.float32
        elif 'int' in node[0].tag:
            dt = np.int32
        else:
            dt = np.float32
        return np.array(arr,dtype=dt)

    dirName = os.path.dirname(filePath)
    tmpdir = os.path.join(dirName,'tmp')
    os.makedirs(tmpdir, exist_ok=True)
    tmpFile= os.path.join(tmpdir,'tmp.zip')
    shutil.copy(filePath, tmpFile)
    shutil.unpack_archive(tmpFile, tmpdir)
    for f in glob.glob(tmpdir+r'\*.xml'):
        if 'OOISignatures.xml' in f:
            continue
        with open(f,"rb") as fi:
            s = fi.read()
        badChars = [b'\xa0',b'\x89',b'\x80']
        for c in badChars:
            s = s.replace(c,b' ')
        with open(f,"wb") as fi:
            fi.write(s)
        tree = ET.parse(f.encode("utf-8"))
        root = tree.getroot()
        result = []
        for spectra in root[0]:
            s = spectra[0]
            spect = {}
            for node in spectra:
                t = node.tag
                n = parseNodeText(node)
                if t == 'pixelValues':
                    spect[t] = extractArrayFromNode(node)
                elif t == 'channelWavelengths':
                    spect[t] = extractArrayFromNode(node)
                elif t == 'acquisitionTime':
                    times =  {}
                    for val in node:
                        times[val.tag] =  parseNodeText(val)
                    spect[t] = times
                elif t == 'certificates':
                    pass
                elif t == 'channelCoefficients':
                    pass
                else:
                    spect[t] = n
            result.append(spect)
        shutil.rmtree(tmpdir)

        result = result[0]
        # print(spect.keys())
        wavelength = result['channelWavelengths']
        pixelValues = result['pixelValues']
        pixelValues = pixelValues - pixelValues[0]  # offset
        pixelValues[0] = 0
        pixelValues[-1] = 0

        return np.array([wavelength, pixelValues])






