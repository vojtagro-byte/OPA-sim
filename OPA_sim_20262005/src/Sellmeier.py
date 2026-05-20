import numpy as np

def Biaxial_o(index_x,index_y,index_z,phi:float=90,theta:float=90,delta:float=90)->any:
    """refractive index as a function of theta (in degrees) for biaxial crystals"""
    # Xin Yin, Shaojun Zhang, Zhaobing Tian, Refractive indices of biaxial crystals evaluated from the refractive indices ellipsoid equation, Optics & Laser Technology, Volume 39, Issue 3, 2007, Pages 510-513, ISSN 0030-3992,https://doi.org/10.1016/j.optlastec.2005.11.004. (https://www.sciencedirect.com/science/article/pii/S0030399205002136)
    theta = np.deg2rad(theta)
    phi = np.deg2rad(phi)
    delta = np.deg2rad(delta)
    # return abs(np.sqrt(1j/(    ((np.cos(phi)**2/index_x**2+np.sin(phi)**2/index_y**2)*np.cos(theta)**2 + np.sin(theta)**2/index_z**2)*np.cos(delta)**2 + (np.sin(phi)**2/index_x**2 + np.cos(phi)**2/index_y**2)*np.sin(delta)**2 - 1/2*(1/index_x**2 - 1/index_y**2)*np.sin(2*phi)*np.cos(theta)*np.sin(2*delta)     )))
    return np.abs(np.sqrt(1j/(    ((np.cos(phi)**2/index_x**2+np.sin(phi)**2/index_y**2)*np.cos(theta)**2 + np.sin(theta)**2/index_z**2)     )))
   
    #        ( (     cos(phi)**2          sin(phi)**2                        sin(theta)**2   )                         sin(phi)**2       cos(phi)**2                                   1            1                                          )
    #   1  / ( (   (  __________    -    __________     ) *cos(theta)**2 +  ___________      ) * cos(delta)**2  +  (  _________     +    ________     ) * sin(delta)**2   -  1/2 * ( _____    -   _____  ) *sin(2*phi)*cos(theta)*sin(2*delta) )
    #        ( (       n_x**2              n_y**2                               n_z**2       )                          n_x**2             n_y**2                                     n_x**2       n_y**2                                      )
def Biaxial_e(index_x,index_y,index_z,phi:float=90,theta:float=90,delta:float=90)->any:
    """refractive index as a function of theta (in degrees) for biaxial crystals"""
    # Xin Yin, Shaojun Zhang, Zhaobing Tian, Refractive indices of biaxial crystals evaluated from the refractive indices ellipsoid equation, Optics & Laser Technology, Volume 39, Issue 3, 2007, Pages 510-513, ISSN 0030-3992,https://doi.org/10.1016/j.optlastec.2005.11.004. (https://www.sciencedirect.com/science/article/pii/S0030399205002136)
    theta = np.deg2rad(theta)
    phi = np.deg2rad(phi)
    delta = np.deg2rad(delta)
    # return abs(np.sqrt(1j/(    ((np.cos(phi)**2/index_x**2+np.sin(phi)**2/index_y**2)*np.cos(theta)**2 + np.sin(theta)**2/index_z**2)*np.sin(delta)**2 + (np.sin(phi)**2/index_x**2 + np.cos(phi)**2/index_y**2)*np.cos(delta)**2 + 1/2*(1/index_x**2 - 1/index_y**2)*np.sin(2*phi)*np.cos(theta)*np.sin(2*delta)     )))
    return np.abs(np.sqrt(1j/(     (np.sin(phi)**2/index_x**2 + np.cos(phi)**2/index_y**2)     )))
    #        ( (     cos(phi)**2          sin(phi)**2                        sin(theta)**2   )                         sin(phi)**2       cos(phi)**2                                   1            1                                          )
    #   1  / ( (   (  __________    +    __________     ) *cos(theta)**2 +  ___________      ) * cos(delta)**2  +  (  _________     +    ________     ) * sin(delta)**2   -  1/2 * ( _____    -   _____  ) *sin(2*phi)*cos(theta)*sin(2*delta) )
    #        ( (       n_x**2              n_y**2                               n_z**2       )                          n_x**2             n_y**2                                     n_x**2       n_y**2                                      )


############################################################################################
####################             Sellmaier equations list               ####################
############################################################################################
####################                    Isotropic                       ####################
############################################################################################
def Vacuum(wavelength:any,theta:float=90,phi:float=90)->np.ndarray:
    """Refractive index 1"""
    limits = [0e-9,10e-9]   # limited to 10e-9 for display purpouses
    if type(wavelength) is np.ndarray:      
        return np.ones(np.shape(wavelength))
    else:
        return 1
############################################################################################
def Air(wavelength:any,theta:float=90,phi:float=90)->np.ndarray:
    """Sellmeier eqation of Air. \n
    Ciddor 1996: n 0.23–1.690 µm"""
    limits = [230e-9,1690e-9]
    wavelength = wavelength*1e6
    return np.abs(np.sqrt(1j*(0.05792105/(238.0185-1/wavelength**2)+0.00167917/(57.362-1/wavelength**2))+1))
############################################################################################
def CVBG(wavelength:any,theta:float=90,phi:float=90)->np.ndarray:
    """Optigrate CVBG for 1030nm, 6ps/nm stretch \n
    1024nm-1034nm"""
    limits = [1026e-9,1036e-9]
    wavelength = wavelength*1e6

    wavelength = np.abs(wavelength)*1e3

    # _center = (limits[0] + (limits[1]-limits[0])/2) *1e9
    _center = 1033 - 3
    y = (1-((wavelength-_center))*5e-3) *2
    y = y + np.sin(wavelength*15)*(wavelength-_center)**4 *2e-6

    return np.abs(y)
############################################################################################
def SF11(wavelength:any,theta:float=90,phi:float=90)->np.ndarray:
    """Sellmeier eqation of SF11. \n
    SCHOTT Zemax catalog 2017-01-20b (obtained from http://www.schott.com), 0.37–2.5 µm"""
    limits = [370e-9,2500e-9]
    wavelength = wavelength*1e6
    return np.abs(np.sqrt(1j*(1+1.73759695*wavelength**2/(wavelength**2-0.013188707)+0.313747346*wavelength**2/(wavelength**2-0.0623068142)+1.89878101*wavelength**2/(wavelength**2-155.23629))))
############################################################################################
def BK7(wavelength:any,theta:float=90,phi:float=90)->np.ndarray:
    """Sellmeier eqation of N-BK7. \n
    SCHOTT Zemax catalog 2017-01-20b (obtained from http://www.schott.com), 0.3–2.5 µm"""
    limits = [300e-9,2500e-9]
    wavelength = wavelength*1e6
    return np.abs(np.sqrt(0j+1+1.03961212*wavelength**2/(wavelength**2-0.00600069867)+0.231792344*wavelength**2/(wavelength**2-0.0200179144)+1.01046945*wavelength**2/(wavelength**2-103.560653)))
############################################################################################   
def FusedSilica(wavelength:any,theta:float=90,phi:float=90)->np.ndarray:
    """Sellmeier eqation of fused silica. \n
    Malitson 1965: n 0.21–3.71 µm, 0.3–2.5 µm"""
    limits = [210e-9,3710e-9]
    wavelength = wavelength*1e6
    return np.abs(np.sqrt(0j+1+0.6961663*wavelength**2/(wavelength**2-0.0684043**2) +0.4079426*wavelength**2/(wavelength**2-0.1162414**2)+0.8974794*wavelength**2/(wavelength**2-9.896161**2)))
############################################################################################   
def YAG(wavelength:any,theta:float=90,phi:float=90)->np.ndarray:
    """Sellmeier eqation of undoped YAG. \n
    David E. Zelmon, David L. Small, and Ralph Page, "Refractive-index measurements of undoped yttrium aluminum garnet from 0.4 to 5.0 μm," Appl. Opt. 37, 4933-4935 (1998) 
    """
    limits = [400e-9,5000e-9]
    wavelength = wavelength*1e6
    A = 2.282
    B = 0.01185
    C = 3.27644
    D = 282.734 
    return np.abs(np.sqrt(0j+1+A*wavelength**2/(wavelength**2-B) + C*wavelength**2/(wavelength**2-D)))





# k**2 = k||**2/n_e**2 + k_|_**2/n_o**2
# k|| = kx sin(alpha) + kz cos(alpha)
# k_|_ + k|| = kz + kx
# => quadratic equation A kz**2 + B kz + C = 0
# A = cos(alpha)**2/n_e**2 + sin(alpha)**2/n_o**2
# B = 2 kx sin(alpha) cos(alpha) (1/n_e**2 - 1/n_o**2)
# C = kx**2 sin(alpha)**2 / n_e**2 + kx**2 cos(alpha)**2/n_o**2 - k**2
# take positive solution k_z = (-B + sqrt(B**2 - 4AC)/2A



############################################################################################
####################                  Birefringent                      ####################
############################################################################################
def BBO_o(wavelength:any,theta:float=90,phi:float=90)->np.ndarray:
    """Sellmeier eqation of BBO for ordinary polarization. \n
    Tamošauskas et al. 2018: n(o),k 0.188–5.2 µm"""
    limits = [188e-9,5200e-9]
    wavelength = wavelength*1e6
    return np.abs(np.sqrt(1j*(2.7359+0.01878/(wavelength**2-0.01822)-0.01471*wavelength**2+0.0006081*wavelength**4-0.00006740*wavelength**6)))
    # """Sellmeier eqation of BBO for ordinary polarization. \n
    # Eimerl et al. 1987: n(o) 0.22–1.06 µm"""
    # limits = [220e-9,1560e-9]
    # wavelength = wavelength*1e6
    # return np.abs(np.sqrt(1j*(2.7405+0.0184/(wavelength**2-0.0179)-0.0155*wavelength**2)))

# def BBO_e90(theta:float=90,phi:float=90,wavelength:any)->np.ndarray:
#         wavelength = wavelength*1e6
#         return np.abs(np.sqrt(1j*(2.3753+0.01224/(wavelength**2-0.01667)-0.01627*wavelength**2+0.0005716*wavelength**4-0.00006305*wavelength**6)))

def BBO_e(wavelength:any,theta:float=90,phi:float=90)->np.ndarray:
    """Sellmeier eqation of BBO for ordinary polarization as a function of theta. \n
    n_e(theta) = (sin(theta)^2 / n_e(90)^2   -   cos(theta)^2 / n_o^2)^-1 \n
    Tamošauskas et al. 2018: n(o),k 0.188–5.2 µm"""
    limits = [188e-9,5200e-9] # nm
    def BBO_e90(wavelength):
        wavelength = wavelength*1e6
        return np.abs(np.sqrt(1j*(2.3753+0.01224/(wavelength**2-0.01667)-0.01627*wavelength**2+0.0005716*wavelength**4-0.00006305*wavelength**6)))
    # """Sellmeier eqation of BBO for ordinary polarization as a function of theta. \n
    # n_e(theta) = (sin(theta)^2 / n_e(90)^2   -   cos(theta)^2 / n_o^2)^-1 \n
    # Eimerl et al. 1987: n(o) 0.22–1.06 µm"""
    # def BBO_e90(wavelength):
    #     wavelength = wavelength*1e6
    #     return np.abs(np.sqrt(1j*(2.373+0.0128/(wavelength**2-0.0156)-0.0044*wavelength**2)))
    # limits = [220e-9,1560e-9]
    print('ok')

    theta = np.deg2rad(theta)
    phi   = np.deg2rad(phi)
    return np.sqrt(1/(np.sin(theta)**2/BBO_e90(wavelength)**2+np.cos(theta)**2/BBO_o(wavelength,theta,phi)**2))
############################################################################################
############################################################################################
def LBO_x(wavelength:any)->np.ndarray:
    wavelength = wavelength*1e6
    return np.abs(np.sqrt(1j*(2.454140+0.011249/ (wavelength**2-0.011350) - 0.014591*wavelength**2 - 6.60e-5 *wavelength**4   )))
def LBO_y(wavelength:any)->np.ndarray:
    wavelength = wavelength*1e6
    return np.abs(np.sqrt(1j*(2.539070+0.012711/ (wavelength**2-0.012523) - 0.018540*wavelength**2 + 2.00e-4 *wavelength**4   )))
def LBO_z(wavelength:any)->np.ndarray:
    wavelength = wavelength*1e6
    return np.abs(np.sqrt(1j*(2.586179+0.013099/ (wavelength**2-0.011893) - 0.017968*wavelength**2 - 2.26e-4 *wavelength**4   )))

def LBO_e(wavelength:any,theta:float=90,phi:float=90)->np.ndarray:
    """Sellmeier eqation of LBO for extraordinary polarization."""
    limits = [188e-9,5200e-9]
    delta = 0
    return Biaxial_e(LBO_x(wavelength),LBO_y(wavelength),LBO_z(wavelength),theta,phi,delta)
def LBO_o(wavelength:any,theta:float=90,phi:float=90)->np.ndarray:
    """Sellmeier eqation of LBO for ordinary polarization."""
    limits = [188e-9,5200e-9]
    delta = 0
    return Biaxial_o(LBO_x(wavelength),LBO_y(wavelength),LBO_z(wavelength),theta,phi,delta,)
############################################################################################
############################################################################################


#     # return sqrt(1/(    ((cos(phi)**2/LBO_x(wavelength)**2+sin(phi)**2/LBO_y(wavelength)**2)*cos(theta)**2 + sin(theta)**2/LBO_z(wavelength)**2)*sin(delta)**2 + (sin(phi)**2/LBO_x(wavelength)**2 + cos(phi)**2/LBO_y(wavelength)**2)*cos(delta)**2 + 1/2*(1/LBO_x(wavelength)**2 - 1/LBO_y(wavelength)**2)*sin(2*phi)*cos(theta)*sin(2*delta)     ))
#     #        ( (     cos(phi)**2          sin(phi)**2                        sin(theta)**2   )                         sin(phi)**2       cos(phi)**2                                   1            1                                          )
#     #   1  / ( (   (  __________    -    __________     ) *cos(theta)**2 +  ___________      ) * cos(delta)**2  +  (  _________     +    ________     ) * sin(delta)**2   -  1/2 * ( _____    -   _____  ) *sin(2*phi)*cos(theta)*sin(2*delta) )
#     #        ( (       n_x**2              n_y**2                               n_z**2       )                          n_x**2             n_y**2                                     n_x**2       n_y**2                                      )
# def Biaxial_e(index_x,index_y,index_z,phi:float=90,theta:float=90,delta:float=90)->any:
#     """refractive index as a function of theta (in degrees) for biaxial crystals"""
#     # Xin Yin, Shaojun Zhang, Zhaobing Tian, Refractive indices of biaxial crystals evaluated from the refractive indices ellipsoid equation, Optics & Laser Technology, Volume 39, Issue 3, 2007, Pages 510-513, ISSN 0030-3992,https://doi.org/10.1016/j.optlastec.2005.11.004. (https://www.sciencedirect.com/science/article/pii/S0030399205002136)
#     return abs(np.sqrt(1j/(    ((np.cos(phi)**2/index_x**2+np.sin(phi)**2/index_y**2)*np.cos(theta)**2 + np.sin(theta)**2/index_z**2)     )))
#     return abs(np.sqrt(1j/(     (np.sin(phi)**2/index_x**2 + np.cos(phi)**2/index_y**2)     )))
#     # return sqrt(1/(    ((cos(phi)**2/LBO_x(wavelength)**2+sin(phi)**2/LBO_y(wavelength)**2)*cos(theta)**2 + sin(theta)**2/LBO_z(wavelength)**2)*cos(delta)**2 + (sin(phi)**2/LBO_x(wavelength)**2 + cos(phi)**2/LBO_y(wavelength)**2)*sin(delta)**2 - 1/2*(1/LBO_x(wavelength)**2 - 1/LBO_y(wavelength)**2)*sin(2*phi)*cos(theta)*sin(2*delta)     ))
#     #        ( (     cos(phi)**2          sin(phi)**2                        sin(theta)**2   )                         sin(phi)**2       cos(phi)**2                                   1            1                                          )
#     #   1  / ( (   (  __________    +    __________     ) *cos(theta)**2 +  ___________      ) * cos(delta)**2  +  (  _________     +    ________     ) * sin(delta)**2   -  1/2 * ( _____    -   _____  ) *sin(2*phi)*cos(theta)*sin(2*delta) )
#     #        ( (       n_x**2              n_y**2                               n_z**2       )                          n_x**2             n_y**2                                     n_x**2       n_y**2                                      )

def test1(wavelength,theta,phi):
    index_x = LBO_x(wavelength)
    index_y = LBO_y(wavelength)
    index_z = LBO_z(wavelength)
    theta = np.deg2rad(theta)
    phi = np.deg2rad(phi)
    return np.abs(np.sqrt(1j/(    ((np.cos(phi)**2/index_x**2+np.sin(phi)**2/index_y**2)*np.cos(theta)**2 + np.sin(theta)**2/index_z**2)     )))
def test2(wavelength,theta,phi):
    index_x = LBO_x(wavelength)
    index_y = LBO_y(wavelength)
    index_z = LBO_z(wavelength)
    theta = np.deg2rad(theta)
    phi = np.deg2rad(phi)
    return np.abs(np.sqrt(1j/(     (np.sin(phi)**2/index_x**2 + np.cos(phi)**2/index_y**2)     )))

# print(test1(850e-9,90,90))
# print(test2(850e-9,90,90))




nonlinear_index = { 'Air': 3e-23, 'YAG': 6.5e-20, 'FusedSilica': 2.7e-20, 'BBO': 3e-20, 'LBO': 1e-20 } # m^2/W


def get(material):
    from sys import modules
    current_file = modules[__name__]
    if callable(getattr(current_file, material, None)):
        Sellmeier_o = getattr(current_file, material)
        Sellmeier_e = Sellmeier_o
    elif callable(getattr(current_file, material+'_o', None)):
        Sellmeier_o = getattr(current_file, material+'_o')
        if callable(getattr(current_file, material+'_e', None)):
            Sellmeier_e = getattr(current_file, material+'_e')
        else:
            Sellmeier_e = Sellmeier_o
            print("!!! No Sellmeier equation found for extraordinary wave, ordinary loaded instead !!!")
    else:
        Sellmeier_o = getattr(current_file, 'Vacuum')
        Sellmeier_e = Sellmeier_o
        print("!!! No Sellmeier equation found, used Vacuum instead !!!")
    return Sellmeier_o,Sellmeier_e