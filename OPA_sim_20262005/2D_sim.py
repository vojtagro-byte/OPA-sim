

filepath = 'C:/Users/vojtech.grossmann/Downloads/HJ-SHG-D-1W-CAM-1_wo_LBO_150mJ.pgm'
import numpy as np
import cv2
import matplotlib.pyplot as plt

def plot_2D(_intensity):
    contour = plt.pcolormesh(x*1e3, y*1e3, _intensity*1e-4*1e-6, cmap='turbo')
    plt.xlabel('x [mm]')
    plt.ylabel('y [mm]')
    cbar = plt.colorbar(contour)
    cbar.set_label('intensity [MW/cm2]')
    plt.show()

def plot_3D(_intensity):
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d') 
    ax.plot_surface(x*1e3, y*1e3, _intensity*1e-4*1e-6,cmap='turbo')             
    ax.set_box_aspect((1,1,1))
    ax.view_init(elev=30,azim=-15)
    ax.set_xlabel('x [mm]')
    ax.set_ylabel('y [mm]')
    ax.set_zlabel('intensity [MW/cm2]')
    plt.show()

C = 3e8
EPS =  8.854*1e-12
BACKGROUND_NOISE = 5e-2 

# change to '3D' for 3D projections
projection='2D'

# Load image in grayscale
beamProfile = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
# cut the image 
beamProfile = beamProfile[200:900,250:950]  

# uncomment to make the beam profile nice
# mask = beamProfile>np.max(beamProfile)/2.5
# beamProfile[mask] = np.max(beamProfile)/2


# set simulation parameter
simSteps = 50

# set beam and crystal parameters
radius = 15e-3
energy = 12 
pulseLength = 6e-9
wavelength = np.array([515,1030,1030])*1e-9 # [pump, signal, idler]
refractiveIndex = np.array([1.6,1.6,1.6])   # [pump, signal, idler]
d_eff = 0.828e-12
crystalThickness = 20e-3
delta_k = 0

# scale the image, so that the radius of the displayed beam is the same as measured
scale = radius/0.65
x = np.linspace(-1,1,np.shape(beamProfile)[0]) *scale
y = np.linspace(-1,1,np.shape(beamProfile)[1]) *scale
dX = x[1]-x[0]
dY = y[1]-y[0]
x,y = np.meshgrid(x,y)

# # uncomment this to calibrate scale
# contour = plt.pcolormesh(x*1e3, y*1e3, np.abs(beamProfile), cmap='turbo')
# plt.colorbar(contour)
# plt.xlabel('x [mm]')
# plt.ylabel('y [mm]')
# plt.show()


# intensity profile -> electric field profile
beamProfile = np.sqrt(beamProfile)
beamProfile = (beamProfile+1j*beamProfile)/np.sqrt(2)

# normalize, so that the sum of the beam profile is 1
beamProfile = beamProfile/np.sqrt(np.sum(np.abs(beamProfile)**2))

# calculate electric field intensity per pixel and 
_power = energy/pulseLength /2 # /2 for SHG!!!
_intensity = _power/dX/dY
_electricFieldIntensity =  np.sqrt(_intensity/C/EPS*2)
beamProfile = beamProfile*_electricFieldIntensity

# calculate optical length and step for simulation
zStep = crystalThickness/simSteps

# calculate input energy and peak intensity
_intensity = np.abs(beamProfile)**2 *C*EPS /2 *2  # *2 for SHG!!!
energy = np.sum(_intensity*pulseLength*dX*dY) 
print(f'input energy = {energy:.4} J')
print(f'peak intensity = {np.max(_intensity)*1e-4*1e-6:.4} MW/cm2')

if projection=='2D':
    plot_2D(_intensity)
else:
    plot_3D(_intensity)


# constant part of mixing equation is calculated outside of the loop to save time
mixingConstants =  1j*(2*np.pi/wavelength/refractiveIndex) * d_eff 


def propagation(beam, distance,wavelength):
    """
    for aproximation to work properly:

    2*size*dX/wavelength < distance 
    
    """
    fx = np.fft.fftfreq(np.shape(beamProfile)[0],dX)
    fy = np.fft.fftfreq(np.shape(beamProfile)[1],dY)
    fx,fy = np.meshgrid(fx,fy)
    K= 2 * np.pi / wavelength
    KX = 2 * np.pi * fx
    KY = 2 * np.pi * fy

    KZ = np.abs(np.sqrt((K**2 - KX**2 - KY**2) + 0j))

    H = np.exp(1j * KZ * np.abs(distance))
    return np.fft.ifft2(np.fft.fft2(beam) * H)


def lens(beam,radius,wavelength,alpha=0,beta=0):
    """
    alpha is angle in x plane
    beta is angle in y plane
    """
    alpha = np.deg2rad(alpha)
    beta = np.deg2rad(beta)
    K = 2 * np.pi / wavelength
  
    R_x = radius / np.cos(beta)
    R_y = radius / np.cos(alpha)

    R_xy = (np.tan(alpha) * np.tan(beta)) / radius

    phase = -( x**2 / R_x + y**2 / R_y + 2 * R_xy * x * y )/ 2
    # plt.imshow(phase)
    # plt.show()

    return beam * np.exp(1j * K * phase )

def runOPA(pump,signal,idler):

    # initialize arrays
    _shape = np.shape(beamProfile)    
    _coeffRK = [4,3,_shape[0],_shape[1]]
    _tmpField = [3,_shape[0],_shape[1]]
    _output = [3,_shape[0],_shape[1]]
    
    # load fields into the crystal
    _output[0] = pump/np.sqrt(refractiveIndex[0])
    _output[1] = signal/np.sqrt(refractiveIndex[1])
    _output[2] = idler/np.sqrt(refractiveIndex[2])  


    def RK4(_output,z):
        """4th order runge kutta"""
        def MIXING_EQ(pump,signal,idler,z):
            """mixing equations"""
            # d(field_p)/dt = ...
            _tmpField[0] = signal*idler*np.exp(-1j*delta_k*z)
            # d(field_s)/dt = ...
            _tmpField[1] = np.conjugate(idler)*pump*np.exp(1j*delta_k*z)
            # d(field_i)/dt = ...
            _tmpField[2] =   np.conjugate(signal)*pump*np.exp(1j*delta_k*z)
            for i in range(3):
                _tmpField[i] = _tmpField[i]*mixingConstants[i]

            return _tmpField
                    
        _coeffRK[0] = MIXING_EQ(_output[0],                       _output[1],                  _output[2],z)
        _coeffRK[1] = MIXING_EQ(_output[0]+_coeffRK[0][0]*zStep/2,_output[1]+_coeffRK[0][1]*zStep/2,_output[2]+_coeffRK[0][2]*zStep/2,z)
        _coeffRK[2] = MIXING_EQ(_output[0]+_coeffRK[1][0]*zStep/2,_output[1]+_coeffRK[1][1]*zStep/2,_output[2]+_coeffRK[1][2]*zStep/2,z)
        _coeffRK[3] = MIXING_EQ(_output[0]+_coeffRK[2][0]*zStep,  _output[1]+_coeffRK[2][1]*zStep,  _output[2]+_coeffRK[2][2]*zStep,z)
        for i in range(3):
            _output[i] = _output[i] + (_coeffRK[0][i]+2*_coeffRK[1][i]+2*_coeffRK[2][i]+_coeffRK[3][i])*zStep/6
            
        return _output
        

    ############################### MAIN SIMULATION LOOP ################################
    progressBarStep = int(simSteps/20)
    mr1 = np.sum(np.abs(_output)**2)

    for j in range(simSteps):
        _output = RK4(_output,z = j*zStep)

        if(j%progressBarStep==0):
            progressBar = '#'*(j//progressBarStep)+'-'*((simSteps//progressBarStep)-(j//progressBarStep))
            print(f'[{progressBar}] {(100*j)//simSteps}%',end='\r')
    
    print(f'[{'#'*20}] 100%')
 
    ######################################## MALEY-ROWE #######################################
    
    # if manley-rowe is far from 1, solution is incorrect
    mr2 = np.sum(np.abs(_output)**2)
    print("Manley-Rowe approval rate:", np.round(mr1/mr2,3))

    # exit the crystal
    for i in range(3):
        _output[i] = _output[i]*np.sqrt(refractiveIndex[i])

    return _output

# beamProfile = propagation(beamProfile,10,1030e-9)
# beamProfile = lens(beamProfile,10,1030e-9)
# beamProfile = propagation(beamProfile,15,1030e-9)
# beamProfile = lens(beamProfile,5,1030e-9)
# _intensity = np.abs(beamProfile)**2 *C*EPS/2
# beamProfile = propagation(beamProfile,5,1030e-9)



# pump is just noise, for shg signal and idler are the same
pump = (np.random.randint(-100,100,np.shape(beamProfile))/200+1j*np.random.randint(-100,100,np.shape(beamProfile))/200 )*BACKGROUND_NOISE
signal = beamProfile
idler = beamProfile

output = runOPA(pump,signal,idler)


_intensity = np.abs(output)**2 *C*EPS/2
energy = np.sum(_intensity[0]*pulseLength*dX*dY)
print(f'converted energy = {energy:.4} J')

if projection=='2D':
    plot_2D(_intensity[0])
else:
    plot_3D(_intensity[0])


# shg => half the remaining energy
energy = np.sum(_intensity[1]*pulseLength*dX*dY)*2 # *2 for SHG!!!
print(f'remaining energy = {energy:.4} J')  

if projection=='2D':
    plot_2D(_intensity[1]*2) # *2 for SHG!!!
else:
    plot_3D(_intensity[1]*2) # *2 for SHG!!!
