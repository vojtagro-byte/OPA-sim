import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import os
# from LaserPulse import LaserPulse
import src.const as const
import src.functions as aux

from PIL import Image

TEXT_SIZE = 15
TITLE_SIZE = 18

# canvas = { 'x': 20e-3   , 'x points'  : 200,
#            'z': 1e-3    , 'z points'  : 200,
#            'wavelength'  : 500e-9 }
# test = { "Name":   'bb',
#     "Energy":      5e-3,   "Pulse length": 100e-15,    "Diameter": 10e-3,
#     "Wavelength":  1030e-9, "Polarization": 'o'     }
# test = LaserPulse(canvas,test,order=3)

# # test.addDispersion(1e6*const.C)
# # test.field = test.field + np.roll(test.field,70,axis=1) + np.roll(np.roll(test.field,50,axis=2),20,axis=0) #+ np.roll(test.field,20,axis=0)

# # test.field = 2*test.field + np.roll(np.roll(test.field,70,axis=1),40,axis=2)+ np.roll(test.field,20,axis=0)
# # test.field /= 3


# focal_length = 1
# x,y,_ = aux.CreateAxes(test.canvas)
# x = x[None, :]
# y = y[:, None]
# aX = np.deg2rad(0)
# aY = np.deg2rad(20)
# K = 2 * np.pi / test.params['Wavelength']

# R_x = focal_length / np.cos(aY)
# R_y = focal_length / np.cos(aX)
# R_xy = (np.tan(aX) * np.tan(aY)) / focal_length

# phase = -( x**2 / R_x + y**2 / R_y + 2 * R_xy * x * y )/ 2


# phase = phase[:,:,None]
# # test.field *= np.exp(1j*phase*K)



# _,_,z = aux.CreateAxes(test.canvas)
# fz = np.fft.fftfreq(len(z),np.abs(z[1]-z[0]))
# fz = fz[None,None,:]
# fz += 1/test.params['Wavelength']

# _omega = 2*np.pi*fz
# _omega0 = _omega[:,:,0]

# gdd,tod,fod = -5000,0,0

# gdd = gdd*1e-30*const.C**2 # fs**2
# tod = tod*1e-45*const.C**3 # fs**3
# fod = fod*1e-60*const.C**4 # fs**4
# _phase = 1j*(gdd/2*(_omega-_omega0)**2+tod/6*(_omega-_omega0)**3+fod/24*(_omega-_omega0)**4) 


# test.field = np.fft.ifftn(np.fft.fftn(test.field)*np.exp(_phase))

# # intensity = np.abs(test.field)**2



def plot_3D_slicer(matrix):
    if matrix.ndim != 3:
        print("Input must be a 3D NumPy array (Z, Y, X).")
        return

    # 1. Setup Layout
    fig = plt.figure(figsize=(12, 7))
    # Leave room on the right (0.75) and bottom (0.2)
    plt.subplots_adjust(left=0.05, bottom=0.2, right=0.75, top=0.9)

    ax_img = fig.add_subplot(111)
    curr_idx = 0
    
    img = ax_img.imshow(matrix[curr_idx], cmap='viridis', aspect='auto')
    fig.colorbar(img, ax=ax_img)
    ax_img.set_title(f"Matrix Explorer")

    # 2. Setup Information Panel
    ax_info = fig.add_axes([0.78, 0.2, 0.2, 0.7])
    ax_info.axis('off')
    
    # We use two different text objects: one for Slice Stats, one for Hover Data
    stats_text = ax_info.text(0, 1.0, "", transform=ax_info.transAxes, 
                              verticalalignment='top', fontfamily='monospace', fontsize=10)
    
    hover_text = ax_info.text(0, 0.4, "Hover over image...", transform=ax_info.transAxes, 
                              verticalalignment='top', fontfamily='monospace', 
                              fontsize=10, color='blue', fontweight='bold')

    def get_slice_stats(idx):
        data = matrix[idx]
        return (
            f"--- SLICE {idx} ---\n"
            f"Max:    {data.max():.4f}\n"
            f"Min:    {data.min():.4f}\n"
            f"Mean:   {data.mean():.4f}\n"
            f"StdDev: {data.std():.4f}\n\n"
            f"--- GLOBAL ---\n"
            f"Shape: {matrix.shape}"
        )

    # 3. Slider Setup
    ax_slider = fig.add_axes([0.2, 0.08, 0.4, 0.03])
    slider = Slider(ax=ax_slider, label='Z-Index ', valmin=0, 
                    valmax=matrix.shape[0]-1, valinit=0, valfmt='%d')

    # 4. Interactive Events
    def update(val):
        idx = int(slider.val)
        img.set_data(matrix[idx])
        stats_text.set_text(get_slice_stats(idx))
        fig.canvas.draw_idle()

    def on_mouse_move(event):
        if event.inaxes == ax_img:
            # Convert float coordinates to integer indices
            x, y = int(event.xdata + 0.5), int(event.ydata + 0.5)
            z = int(slider.val)
            
            # Boundary check
            if 0 <= x < matrix.shape[2] and 0 <= y < matrix.shape[1]:
                val = matrix[z, y, x]
                hover_text.set_text(
                    f"--- PIXEL INSPECTOR ---\n"
                    f"X:     {x}\n"
                    f"Y:     {y}\n"
                    f"Value: {val:.4f}"
                )
                fig.canvas.draw_idle()

    # Register Events
    slider.on_changed(update)
    fig.canvas.mpl_connect('motion_notify_event', on_mouse_move)
    
    # Initialize display
    stats_text.set_text(get_slice_stats(0))
    ax_img._slider = slider # Prevent garbage collection
    
    plt.show()



def plot_2D(x,y,z1,args=None):

    if args==None:
        args = {'name': None, 'x': 'x', 'y': 'y', 'z': 'intesntiy', 'scale': 'linear', 'uniform_xy': True}
    
    sidebar_size = 0.8
    main_size = 6
    padding = 0.5

    ######## sum ########
    sum_over_y_1 = np.sum(z1, axis=0)
    sum_over_x_1 = np.sum(z1, axis=1)
    sum_over_y_1 /= np.max(sum_over_y_1)
    sum_over_x_1 /= np.max(sum_over_x_1)

    ######## fig ########
    fig = plt.figure(figsize=(8, 6))
    gs = fig.add_gridspec(
        2, 5,
        height_ratios=(sidebar_size, main_size),
        width_ratios=(padding, main_size, sidebar_size, 0.2, padding*2),
        wspace=0.0, hspace=0.0
    )
    ax_top_1   = fig.add_subplot(gs[0, 1])
    ax_main_1  = fig.add_subplot(gs[1, 1], sharex=ax_top_1)
    ax_right_1 = fig.add_subplot(gs[1, 2], sharey=ax_main_1)
    ax_cbar_1  = fig.add_subplot(gs[1, 3])

    ######## ax1 ########
    if args['uniform_xy']:  im = ax_main_1.imshow( z1, aspect='auto', cmap='turbo', extent=[x.min(), x.max(), y.min(), y.max()] ,norm=args['scale'])
    else:                   im = ax_main_1.pcolormesh(x, y, z1, cmap='turbo',norm=args['scale'])
    cbar_1 = fig.colorbar(im, cax=ax_cbar_1)
    cbar_1.ax.yaxis.set_label_coords(6, 0.5)

    ######## top ########
    ax_top_1.plot(x[0], sum_over_y_1)
    ax_top_1.set_axis_off()
    ax_top_1.axhline(1/np.e**2,color='r')

    ####### right #######
    ax_right_1.plot(sum_over_x_1, y[:,0])
    ax_right_1.set_axis_off()
    ax_right_1.axvline(1/np.e**2,color='r')

    fig.suptitle(args['name'],size=TITLE_SIZE)
    ax_main_1.set_xlabel(args['x'],size=TEXT_SIZE)
    ax_main_1.set_ylabel(args['y'],size=TEXT_SIZE)
    cbar_1.set_label(args['z'],size=TEXT_SIZE)

    plt.show()




# explorer = MatrixExplorer(intensity)
# shape = np.shape(intensity)

# x,y = np.meshgrid(x,y)
# plot_2D(x,y,np.sum(intensity,axis=0))










# x = np.linspace(-1,1,np.shape(intensity)[1])
# y = np.linspace(-1,1,np.shape(intensity)[1])
# x,y = np.meshgrid(x,y)

# if __name__ == "__main__":
#     root = tk.Tk()
#     app = BeamExplorer_old(root,intensity,x,y)
#     root.mainloop()


#     # plot_2D(x,y,np.sum(intensity,axis=0))

import tkinter as tk
from tkinter import ttk


import numpy as np
import customtkinter as ctk
import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from mpl_toolkits.axes_grid1.inset_locator import inset_axes




# import auxiliary_functions as aux


class BeamExplorer_old:
    """
    prepare: sums, transposed matrices, 2D and 3D

    bottom: slicer, toolbar, sum button

    main: 3 imshows

    right: menu buttons, information, xy positions
    """
    def __init__(self, root, profile, x=None, y=None, z=None, **kwargs):
        self.root = root
        self.root.title("Beam Explorer")
        self.root.geometry("1100x800")

        # intenxity x energy toggle
        # z axis mm x fs

   

        self.settings = {
            'x_label': 'x', 'y_label': 'y', 'z_label': 'z', 'cbar_label': 'Intensity', 'title': 'Beam profile',
            'line_level': 0.135, 'scale': 'linear', 
            'x_unit': 'a.u.', 'y_unit': 'a.u.', 'z_unit': 'a.u.', 'cbar_unit': 'W/cm²',
            'initial_view':0}
        self.settings.update(kwargs)

        self.profile = profile
        if self.settings['cbar_unit']==None: 
            self.settings['cbar_unit'] = ' [a.u.]'
        else:
            val,unit = aux.ScaleUnits(np.max(np.abs(self.profile))*1e-4)
            self.profile *= val/np.max(np.abs(self.profile))
            self.settings['cbar_unit'] = f'{unit}{self.settings['cbar_unit']}'
        
        self.shape = np.shape(profile)
        self.x = x
        self.y = y
        self.z = z
        if type(self.x) is not np.ndarray: 
            self.x = np.linspace(-1,1,self.shape[2],endpoint=False)
        else:
            val,unit = aux.ScaleUnits(np.max(np.abs(self.x)))
            self.x *= val/np.max(np.abs(self.x))
            if self.settings['x_unit']!='a.u.': self.settings['x_unit'] = f'{unit}'+self.settings['x_unit']
        if type(self.y) is not np.ndarray: 
            self.y = np.linspace(-1,1,self.shape[1],endpoint=False)
            
        else:
            val,unit = aux.ScaleUnits(np.max(np.abs(self.y)))
            self.y *= val/np.max(np.abs(self.y))
            if self.settings['y_unit']!='a.u.': self.settings['y_unit'] = f'{unit}'+self.settings['y_unit']
        if type(self.z) is not np.ndarray: 
            self.z = np.linspace(-1,1,self.shape[0],endpoint=False)            
        else:
            val,unit = aux.ScaleUnits(np.max(np.abs(self.z)))
            self.z *= val/np.max(np.abs(self.z))
            if self.settings['z_unit']!='a.u.': self.settings['z_unit'] = f'{unit}'+self.settings['z_unit']

        # calculate sums along axes
        maximum_intensity = np.max(self.profile)
        self.sum_over_z = np.sum(self.profile, axis=2)   # this is beam profile
        self.sum_over_y = np.rot90( np.sum(self.profile, axis=1),k=-1 )
        self.sum_over_x = np.rot90( np.sum(self.profile, axis=0),k=-1 )

        self.rotated_profile_y = np.rot90(self.profile,axes=(2,0))
        self.rotated_profile_x = np.rot90(self.profile,axes=(1,0))


        self.sum_over_z *= maximum_intensity/np.max(self.sum_over_z)
        self.sum_over_y *= maximum_intensity/np.max(self.sum_over_y)
        self.sum_over_x *= maximum_intensity/np.max(self.sum_over_x)


        # --- LAYOUT STRUCTURE ---
        # Side
        self.sidebar = tk.Frame(root, width=200, bg="#f0f0f0", padx=10, pady=10)
        self.sidebar.pack(side=tk.RIGHT, fill=tk.Y)
        self.sidebar.grid_propagate(False)
        
        # Bottom 
        self.bottom_bar = tk.Frame(root, bg="#e0e0e0")
        self.bottom_bar.pack(side=tk.BOTTOM, fill=tk.X)
        # Main Plot Area (Remaining space)
        self.plot_frame = tk.Frame(root)
        self.plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)



        # self.protocol("WM_DELETE_WINDOW", self.on_close)
        

        


        # self.btn_frame = tk.Frame(root, pady=10)
        # self.btn_frame.pack(side=tk.TOP, fill=tk.X)
        
        # self.plot_frame = tk.Frame(root)
        # self.plot_frame.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True)

        # self.fig, self.ax = plt.subplots(figsize=(6, 4))
        # self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        # self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        self.mode = self.settings['initial_view']
        self.idx0 = self.shape[0]//2
        self.idx1 = self.shape[1]//2
        self.idx2 = self.shape[2]//2

       
        self.current_image = self.sum_over_z
        
        modes = ["Front (XY)", "Top (ZX)", "Side (ZY)"]
        for i in range(3):
            tk.Button( self.sidebar, text=modes[i], command=lambda m=i: self.show_plot(mode=m),
            width=25, padx=0, pady=10,anchor='w').grid(row=i, column=0, padx=0, pady=0, sticky="w")


        sidebar_size = 1.5
        main_size = 10
        sidebar_size /= (sidebar_size+main_size)
        main_size /= (sidebar_size+main_size)

        self.fig = plt.figure(figsize=(8, 6))
        gs = self.fig.add_gridspec(
            2, 4,
            height_ratios=(sidebar_size, main_size),
            width_ratios=( main_size, sidebar_size, 0.02 ,sidebar_size/3),
            wspace=0.001, hspace=0.001
        )
        self.ax_top   = self.fig.add_subplot(gs[0, 0])
        self.ax_main  = self.fig.add_subplot(gs[1, 0], sharex=self.ax_top)
        self.ax_right = self.fig.add_subplot(gs[1, 1], sharey=self.ax_main)
        self.ax_cbar  = self.fig.add_subplot(gs[1, 3])
        self.cbar = None

        self.draw_graphs(self.current_image,self.x,self.y)

        self.ax_main.set_xlabel(self.settings['x_label']+f' [{self.settings['x_unit']}]',size=TEXT_SIZE)
        self.ax_main.set_ylabel(self.settings['y_label']+f' [{self.settings['y_unit']}]',size=TEXT_SIZE)
        self.cbar.set_label(f'Peak {self.settings['cbar_label']} [{self.settings['cbar_unit']}]',size=TEXT_SIZE)

    
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.toolbar = NavigationToolbar2Tk(self.canvas, self.bottom_bar, pack_toolbar=False)
        self.toolbar.set_message = self.display_coords_in_label
        self.toolbar.pack(side=tk.LEFT, padx=5)
        tk.Label(self.sidebar, text="COORDINATES", font=("Arial", 10, "bold"), bg="#f0f0f0").grid(row=3, column=0, padx=0, pady=0, sticky="w")
        self.status_label = tk.Label(self.sidebar, text="Hover over image...", 
                                     fg="blue", font=("Courier", 10), wraplength=180, bg="#f0f0f0")
        self.status_label.grid(row=4, column=0, padx=0, pady=0)
        

        # tk.Label(self.sidebar, text="COORDINATES", font=("Arial", 10, "bold"), bg="#f0f0f0").grid(row=5, column=0, padx=0, pady=0, sticky="w")
        
        
    

        # 4. The Corner Slider
        # We pack this to the RIGHT inside the bottom bar

        self.slider_label = tk.Label(self.bottom_bar, text="Slice:", bg="#e0e0e0")
        self.slider_label.pack(side=tk.LEFT, padx=(20, 0))
        
        self.slider = ttk.Scale(self.bottom_bar, from_=0, to=self.shape[0] - 1, orient=tk.HORIZONTAL, command=self.update_slice)
        self.slider.pack(side=tk.LEFT, padx=10, pady=5, fill=tk.X, expand=True)
        self.slider.set(self.idx0)
        # self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)

        self.show_plot(mode=self.settings['initial_view'])

    def display_coords_in_label(self, s):
        """Hijack the matplotlib coordinate stream."""

        if not s: 
            s = "Outside Axes"
        else:
            
            
            if s[10]=='−':
                x = s[10:15]
                if s[17]=='−':
                    y = s[17:22]
                    i = s[25:-1]
                else:
                    y = ' '+s[17:21]
                    i = s[24:-1]
            else:
                x = ' '+s[10:14]
                if s[16]=='−':
                    y = s[16:21]
                    i = s[24:-1]
                else:
                    y = ' '+s[16:20]
                    i = s[23:-1]

            s  = f'x: {x} {self.settings['x_unit']}\n'    
            s += f'y: {y} {self.settings['y_unit']}\n'    
            s += f'c: {i} {self.settings['cbar_unit']}'     
            
        self.status_label.config(text=s)

        

    def show_plot(self,mode):

        self.mode = mode

        self.ax_top.clear()
        self.ax_main.clear()
        self.ax_right.clear()
        self.ax_cbar.clear()

        if   self.mode == 0:
            self.current_image = self.sum_over_z
            self.draw_graphs(self.current_image,self.x,self.y)
            self.ax_main.set_xlabel(self.settings['x_label']+f' [{self.settings['x_unit']}]',size=TEXT_SIZE)
            self.ax_main.set_ylabel(self.settings['y_label']+f' [{self.settings['y_unit']}]',size=TEXT_SIZE)
            self.cbar.set_label(f'Peak {self.settings['cbar_label']} [{self.settings['cbar_unit']}]',size=TEXT_SIZE)

            self.slider.configure(from_=0, to=self.shape[0])
            self.slider.set(self.idx0)

        elif self.mode == 1:
            self.current_image = self.sum_over_y
            self.draw_graphs(self.current_image,self.z,np.flip(self.x))
            self.ax_main.set_xlabel(self.settings['z_label']+f' [{self.settings['z_unit']}]',size=TEXT_SIZE)
            self.ax_main.set_ylabel(self.settings['x_label']+f' [{self.settings['x_unit']}]',size=TEXT_SIZE)
            self.cbar.set_label(f'Peak {self.settings['cbar_label']} [{self.settings['cbar_unit']}]',size=TEXT_SIZE)

            self.slider.configure(from_=0, to=self.shape[1])
            self.slider.set(self.idx1)

        elif self.mode == 2:
            self.current_image = self.sum_over_x
            self.draw_graphs(self.current_image,self.z,self.y)
            self.ax_main.set_xlabel(self.settings['z_label']+f' [{self.settings['z_unit']}]',size=TEXT_SIZE)
            self.ax_main.set_ylabel(self.settings['y_label']+f' [{self.settings['y_unit']}]',size=TEXT_SIZE)
            self.cbar.set_label(f'Peak {self.settings['cbar_label']} [{self.settings['cbar_unit']}]',size=TEXT_SIZE)

            self.slider.configure(from_=0, to=self.shape[2])
            self.slider.set(self.idx2)  

        # Refresh the canvas
        self.canvas.draw_idle()



    def draw_graphs(self,image,x,y):
        self.im = self.ax_main.imshow( image, aspect='auto', cmap='turbo', extent=[x[0], x[-1], y[0], y[-1]] ,norm=self.settings['scale'])
        self.cbar = self.fig.colorbar(self.im, cax=self.ax_cbar)

        sum_x = np.sum(image,axis=0)
        sum_y = np.sum(image,axis=1)
        sum_x /= np.max(sum_x)
        sum_y /= np.max(sum_y)
        # self.im_x, = self.ax_right.plot( np.flip(sum_y), y)
        # self.im_y, = self.ax_top.plot(x, sum_x)
        self.ax_top.set_axis_off()
        self.ax_top.axhline(self.settings['line_level'],color='r')
        self.ax_top.text(np.min(x)+(np.max(x)-np.min(x))*0.01,self.settings['line_level']+0.05,f'{str(self.settings['line_level']*100)}%',color='r')
        self.ax_right.set_axis_off()
        self.ax_right.axvline(self.settings['line_level'],color='r')
    
    def update_slice(self, value):
        idx = int(float(value))
        if self.mode==0:
            self.idx0 = idx
            self.current_image = self.profile[self.idx0, :, :]
        if self.mode==1:
            self.idx1 = idx
            self.current_image = self.rotated_profile_y[: ,self.idx1, :]
        if self.mode==2:
            self.idx2 = idx
            self.current_image = self.rotated_profile_x[: , :,self.idx2]
        self.update_plots()

    def update_plots(self): 
        self.im.set_data(self.current_image)
        sum_x = np.sum(self.current_image,axis=0)
        sum_y = np.sum(self.current_image,axis=1)
        sum_x /= np.max(sum_x)
        sum_y /= np.max(sum_y)
        # self.im_x.set_xdata(np.flip(sum_y))
        # self.im_y.set_ydata(sum_x)
        self.canvas.draw_idle()


    def on_close(self):
       
        # plt.close(self.fig)
        self.destroy()

def beamExplorer_old(intensity,x=None,y=None,z=None,**kwargs):
    
    root = tk.Tk()
    app = BeamExplorer_old(root,intensity,x,y,z,**kwargs)
    root.mainloop()

# if __name__ == "__main__":

#     x,y,z = aux.CreateAxes(canvas)
#     root = tk.Tk()
#     app = BeamExplorer(root,intensity,x,y,z)
#     root.mainloop()






class BeamExplorer(ctk.CTk):
    def __init__(self, LaserPulse,x=None,y=None,z=None,**kwargs):
        super().__init__()

        self.title("Beam Explorer")
        self.geometry("900x600")

        # self.settings = {
        #     'initial_view':0, 'initial_sum':True, 'initial_fluence': True, 'initial_time_axis':False, 'initial_fft':False, 'initial_phase':False,
        #     'scale':'linear','name':None,
        #     'x_label': 'x', 'x_unit': 'm', 'y_label': 'y', 'y_unit': 'm',
        #     'z_label': 'z', 'z_unit': 'm', 'cbar_label': 'intensity', 'cbar_unit': 'W/cm²', 'fluence_unit': 'J/cm²'
        #     }



        if type(LaserPulse) is np.ndarray:
            data = LaserPulse
            shape = np.shape(data)
            if type(x) is not np.ndarray: x = np.linspace(-1,1,shape[0],endpoint=False)
            if type(y) is not np.ndarray: y = np.linspace(-1,1,shape[1],endpoint=False)
            if type(z) is not np.ndarray: z = np.linspace(-1,1,shape[2],endpoint=False)
            self.name = None
            self.wavelength = 1
            self.polarization = None
        else:
            data = LaserPulse.field
            x,y,z = aux.CreateAxes(LaserPulse.canvas)
            self.name = LaserPulse.params['Name']
            self.wavelength = LaserPulse.params['Wavelength']
            self.polarization = LaserPulse.params['Polarization']

        self.kwargs = {'name':'info','view':0}
        self.kwargs.update(kwargs)
        #########################################################
        # init
        
        self.current_view = self.kwargs['view']
        self.idx = [2,0,1]  # sum over axis 2 (z axis) is shown in the first tab 
        self.show_fft =         False
        self.show_phase =       False
        self.show_marginals =   [True for _ in range(3)]
        self.show_spectrogram =      False
        self.show_peak =        [True for _ in range(3)]    
        self.show_peak[0] = False # fluence in z axis doens't make much sense
        #########################################################        
        # gui settings
        self.true_bg_color = "#ebebeb"
        self.bg_color = "#ffffff"
        self.idle_color = "#b0b0b0"
        self.toolbar_color = 'transparent'
        self.tab_colors = ["#005aa5","#00710c","#bc0700"]
        self.button_color = self.tab_colors[0]
        button_size = 15
        tab_image_size = (35,35)
        self.text_size = 15
        self.slider_color = self.tab_colors[0]
        self.configure(fg_color=self.true_bg_color)
        self.axhline_color = "red"
        self.line_level = 1/np.exp(2)
        #########################################################
        # data 
        self.og_data = data
        self.intensity = np.abs(data)**2 *const.C*const.EPS/2
        # self.phase = np.angle(data)
        # self.spectrum = np.fft.fftshift(np.fft.fftn(data))
        # self.spectral_phase = np.angle(self.spectrum)
        # self.spectrum = np.abs(self.spectrum)**2 *const.C*const.EPS/2
        self.marginal = np.sum(self.intensity, axis=self.idx[self.current_view]) # marginal sum

        self.shape = np.shape(self.intensity)   # shape = [len(x),len(y),len(z)]
        self.slice_index = [self.shape[i]//2 for i in self.idx]

        z /= const.C
 
        scale_x,unit_x = aux.ScaleUnits(np.max(x),return_scale=True)# x and y have the same scale and units
        scale_z,unit_z = aux.ScaleUnits(np.max(z),return_scale=True)
        self.space_labels = [f'x [{unit_x}m]',f'y [{unit_x}m]',f'z [{unit_z}s]']
    
        self.space_axes = [ [x[0]*scale_x,x[-1]*scale_x,np.abs(x[3]-x[2]),unit_x], # min(x), max(x), dx
                            [y[0]*scale_x,y[-1]*scale_x,np.abs(y[3]-y[2]),unit_x], 
                            [z[0]*scale_z,z[-1]*scale_z,np.abs(z[3]-z[2]),unit_z] ]
        
        self.og_space_axes = [x,y,z]
        self.space_axes_scale = [scale_x,scale_x,scale_z]


        frequency = [np.fft.fftshift(np.fft.fftfreq(self.shape[i],self.space_axes[i][2]))*const.C for i in range(3)]
        frequency[2] += const.C/self.wavelength
        scale_x,unit_x = aux.ScaleUnits(np.max(frequency[0]),return_scale=True)# x and y have the same scale and units
        scale_z,unit_z = aux.ScaleUnits(np.max(frequency[2]),return_scale=True)
        self.frequency_axes = [ [frequency[0][0]*scale_x,frequency[0][-1]*scale_x,np.abs(frequency[0][3]-frequency[0][2]),unit_x], # min(x), max(x), dx
                                [frequency[1][0]*scale_x,frequency[1][-1]*scale_x,np.abs(frequency[1][3]-frequency[1][2]),unit_x], 
                                [frequency[2][0]*scale_z,frequency[2][-1]*scale_z,np.abs(frequency[2][3]-frequency[2][2]),unit_z] ]
        self.frequency_labels = [f'fx [{unit_x}Hz]',f'fy [{unit_x}Hz]',f'fz [{unit_z}Hz]']  


        self.og_frequency_axes = frequency
        self.frequency_axes_scale = [scale_x,scale_x,scale_z]
        
        # self.wigner_axes = [    

        #                     ]                      
        # plt.plot(self.frequency_axes[2],np.)
        # plt.show()
        # self.frequency_axes[1] += 1/self.wavelength
        # frequency axes are easy, but what about wavelength?
        self.data = self.intensity
        self.axes = self.space_axes
        self.axis_labels = self.space_labels
        # self.t_axis = [i/const.C for i in self.space_axes[2]]

        # #########################################################
        profile_xy = self.marginal
        profile_yz = np.sum(self.intensity, axis=self.idx[2])

        energy = np.sum(profile_xy  *(z[1]-z[0])*(x[1]-x[0])**2)
        
     
        

        self.cbar_label =  'intensity [a.u.]'
        self.units = ['W/cm²','J/cm²']
        
        
        scale0, unit = aux.ScaleUnits(np.max(self.intensity)*1e-4,return_scale=True)
        self.units[0] = unit+self.units[0]
        scale0 *= 1e-4
        scale1, unit = aux.ScaleUnits(np.max(self.marginal)*self.axes[self.idx[self.current_view]][2]/const.C*1e-4,return_scale=True)
        scale1 *= 1e-4/const.C/scale0
        self.units[1] = unit+self.units[1]

        self.intensity *= scale0
        self.scale = [1,scale1]  # scale is relative to intensity after rescaling

        

        # self.toggle_z_unit()
        #########################################################
        # layout

        self.grid_columnconfigure(0, weight=0)  # slider
        self.grid_columnconfigure(1, weight=10)  # image
        self.grid_columnconfigure(2, weight=3)  # sidebar
        self.grid_rowconfigure(1, weight=10)
        self.grid_rowconfigure(2, weight=10)

        self.slider_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.slider_frame.grid(row=1, rowspan=2, column=0, sticky="ns", padx=5, pady=10)
        self.slider_frame.grid_rowconfigure(1, weight=1)

        self.main_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.main_frame.grid(row=1, rowspan=2, column=1, sticky="nsew", padx=0, pady=0)
        self.main_frame.grid_rowconfigure(1, weight=1)
        self.main_frame.grid_columnconfigure(1, weight=1)

        self.tabs_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.tabs_frame.grid(row=0, column=1, sticky="ews", pady=(10, 0))
        self.tabs_frame.grid_columnconfigure((0, 1, 2), weight=1)

        

        self.sidebar_frame = ctk.CTkFrame(self, fg_color=self.button_color)
        self.sidebar_frame.grid(row=1, column=2, sticky="nsew", padx=(5, 10), pady=0)
        self.sidebar_frame.grid_columnconfigure(0, weight=1)
        self.sidebar_frame.grid_rowconfigure(0, weight=1)

        self.sidebbuttons_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.sidebbuttons_frame.grid(row=2, column=2, sticky="nsew", padx=(5, 10), pady=0)
        self.sidebbuttons_frame.grid_columnconfigure(0, weight=1)
        # self.sidebbuttons_frame.grid_columnconfigure(0, weight=1)

        self.tool_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.tool_frame.grid(row=3, column=1, sticky="ewn", pady=(0,10))
        self.tool_frame.grid_columnconfigure(0, weight=1)

 

        # --- TAB BUTTONS ---
        base_dir = os.path.dirname(os.path.abspath(__file__))
        
        raw_img = Image.open(os.path.join(base_dir, "img/xy.png"))
        self.xy_btn = ctk.CTkButton(self.tabs_frame, text='',
                                      command=lambda: self.select_tab(0),image=ctk.CTkImage(light_image=raw_img,dark_image=raw_img,size=tab_image_size),
                                      corner_radius=0, border_width=0)
        raw_img = Image.open(os.path.join(base_dir, "img/zx.png"))
        self.zx_btn = ctk.CTkButton(self.tabs_frame,  text='',
                                    command=lambda: self.select_tab(1),image=ctk.CTkImage(light_image=raw_img,dark_image=raw_img,size=tab_image_size),
                                    corner_radius=0, border_width=0,hover_color=self.button_color)
        raw_img = Image.open(os.path.join(base_dir, "img/zy.png"))
        self.zy_btn = ctk.CTkButton(self.tabs_frame, text='',
                                     command=lambda: self.select_tab(2),image=ctk.CTkImage(light_image=raw_img,dark_image=raw_img,size=tab_image_size),
                                     corner_radius=0, border_width=0)
        self.xy_btn.grid(row=0, column=0, sticky="nsew", padx=2, pady=0 )
        self.zx_btn.grid(row=0, column=1, sticky="nsew", padx=2, pady=0 )
        self.zy_btn.grid(row=0, column=2, sticky="nsew", padx=2, pady=0 )
        #########################################################
        # main image

        sidebar_size = 0.8
        main_size = 6
        padding = 0.5

        ######## sum ########
        sum_x = np.sum(self.marginal, axis=0)
        sum_y = np.sum(self.marginal, axis=1)
        sum_x /= np.max(sum_x)
        sum_y /= np.max(sum_y)
        


        self.fig, axd = plt.subplot_mosaic(
            [["top", "blank", "blank"],
             ["img", "right", "cbar"]],
            gridspec_kw={
                "height_ratios": [0.8, 6],
                "width_ratios": [6, 0.8, 0.3],
                "hspace": 0.0,
                "wspace": 0.0
            }
        )



        self.ax_top = axd["top"]
        self.ax = axd["img"]
        self.ax_right = axd["right"]
        self.ax_cbar = axd["cbar"]
        

        # Share axes manually
        self.ax_top.sharex(self.ax)
        self.ax_right.sharey(self.ax)
        self.ax_top.set_axis_off()
        self.ax_right.set_axis_off()
        axd["blank"].set_axis_off()


        # Plot
        self.img = self.ax.imshow(np.ones((2,2)),aspect='auto', interpolation='none') 
        self.cbar = self.fig.colorbar(self.img,cax=self.ax_cbar) 

        x_ax = np.linspace(self.axes[0][0],self.axes[0][1],self.shape[0],endpoint=False)
        y_ax = np.linspace(self.axes[1][0],self.axes[1][1],self.shape[1],endpoint=False)

        self.top_img, = self.ax_top.plot(y_ax,sum_y,linewidth=2)
        self.right_img, = self.ax_right.plot(sum_x, x_ax,linewidth=2)
        self.ax_top.axhline(1/np.e**2,color=self.axhline_color,linewidth=1)
        self.ax_right.axvline(1/np.e**2,color=self.axhline_color,linewidth=1)
        self.ax_top.text(np.min(x_ax)+(np.max(x_ax)-np.min(x_ax))*0.01,self.line_level+0.05,f'{self.line_level*100:.3}%',color='r')
        # Clean up
        # plt.setp(self.ax_top.get_xticklabels(), visible=False)
        # plt.setp(self.ax_right.get_yticklabels(), visible=False)


        # self.fig, self.ax = plt.subplots()
        self.fig.patch.set_facecolor(self.bg_color)
        self.ax.set_facecolor(self.bg_color)

        # self.img = self.ax.imshow(np.ones((2,2)),aspect='auto') 
        # self.cbar = self.fig.colorbar(self.img) 


        

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.main_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.grid(row=1, column=1, sticky="nsew", pady=0)

        self.toolbar = NavigationToolbar2Tk(self.canvas, self.tool_frame, pack_toolbar=False)
        self.toolbar.grid(row=0, column=0, sticky="we", padx=0, pady=0)
        # self.toolbar.home = self.toolbar_home
        #########################################################
        # sidebar
        sidebar_padding = 4
        self.header_sidebar_frame = ctk.CTkFrame(self.sidebar_frame, fg_color=self.true_bg_color)
        self.header_sidebar_frame.grid(row=0, column=0, sticky="nsew", padx=sidebar_padding, pady=sidebar_padding)
        self.static_sidebar_frame = ctk.CTkFrame(self.sidebar_frame, fg_color=self.true_bg_color)
        self.static_sidebar_frame.grid(row=1, column=0, sticky="nsew", padx=sidebar_padding, pady=(0,sidebar_padding))
        self.dynamic_sidebar_frame = ctk.CTkFrame(self.sidebar_frame, fg_color=self.true_bg_color)
        self.dynamic_sidebar_frame.grid(row=2, column=0, sticky="nsew", padx=sidebar_padding, pady=(0,sidebar_padding))
        self.header_sidebar_frame.grid_columnconfigure(0, weight=1)
        self.static_sidebar_frame.grid_columnconfigure((0,1,2), weight=1)
        self.dynamic_sidebar_frame.grid_columnconfigure(0, weight=1)

        # self.static_sidebar_frame.grid_rowconfigure(0, weight=1)
        # self.dynamic_sidebar_frame.grid_rowconfigure(0, weight=1)

        padx = 0
        self.static_sidebar_frame_l = ctk.CTkFrame(self.static_sidebar_frame, fg_color=self.true_bg_color)
        self.static_sidebar_frame_l.pack(side=tk.LEFT,fill=tk.BOTH,expand=True)
        # self.static_sidebar_frame_l.grid_columnconfigure(0, weight=1)

        self.static_sidebar_frame_m = ctk.CTkFrame(self.static_sidebar_frame, fg_color=self.true_bg_color)
        self.static_sidebar_frame_m.pack(side=tk.LEFT,fill=tk.BOTH,expand=True)
        
        self.static_sidebar_frame_r = ctk.CTkFrame(self.static_sidebar_frame, fg_color=self.true_bg_color)
        self.static_sidebar_frame_r.pack(side=tk.LEFT,fill=tk.BOTH,expand=True)
        # self.static_sidebar_frame_r.grid_columnconfigure(0, weight=1)

        self.dynamic_sidebar_frame_l = ctk.CTkFrame(self.dynamic_sidebar_frame, fg_color=self.true_bg_color)
        self.dynamic_sidebar_frame_l.pack(side=tk.LEFT,fill=tk.BOTH,expand=True)
        # self.dynamic_sidebar_frame_l.grid_columnconfigure(0, weight=1)
        
        self.dynamic_sidebar_frame_r = ctk.CTkFrame(self.dynamic_sidebar_frame, fg_color=self.true_bg_color)
        self.dynamic_sidebar_frame_r.pack(side=tk.LEFT,fill=tk.BOTH,expand=True)
        # self.dynamic_sidebar_frame_r.grid_columnconfigure(0, weight=1)


        label_pady = 0
        label_padx = 0
        label_font = ("Arial", self.text_size,"bold")
        
        ctk.CTkLabel(self.header_sidebar_frame, text=self.name, font=("Arial", 16, "bold"), 
                    text_color='black').grid(row=0, column=0, pady=(10, 10))

        left = ['Energy','Intensity','D4σ(X)','D4σ(Y)','D4σ(Z)', 'Wavelength', 'Polarisation']
        val,unit = aux.ScaleUnits(energy) 
        right = [f'{val:.4} {unit}J',f'{np.max(self.intensity):.3} {self.units[0]}']
        val,unit = aux.ScaleUnits(aux.D4sigma(profile_xy[len(x)//2],x))
        right.append(f'{val:.4} {unit}m') 
        val,unit = aux.ScaleUnits(aux.D4sigma(profile_xy[:,len(y)//2],y))
        right.append(f'{val:.4} {unit}m') 
        val,unit = aux.ScaleUnits(aux.D4sigma(profile_yz[len(y)//2],z/const.C))
        right.append(f'{val:.4} {unit}s') 
        val,unit = aux.ScaleUnits(self.wavelength)
        right.append(f'{val:.4} {unit}m') 
        right.append(f"'{self.polarization}'")


        print(f'===============================')
        print(f'Energy    | {right[0]}')
        print(f'Intensity | {right[1]}')
        print(f'D4σ(X)    | {right[2]}')
        print(f'D4σ(Y)    | {right[3]}')
        print(f'D4σ(Z)    | {right[4]}')
        print(f'===============================')
        
        for i in range(len(left)):
            ctk.CTkLabel(self.static_sidebar_frame_l, text=left[i], font=label_font, 
                        text_color='black').pack(side=tk.TOP, fill=None, expand=True,anchor='w',padx=(30,0))
            ctk.CTkLabel(self.static_sidebar_frame_m, text='|', font=label_font, 
                        text_color='black').pack(side=tk.TOP, fill=tk.BOTH, expand=True,anchor='w',padx=0)
            ctk.CTkLabel(self.static_sidebar_frame_r, text=right[i], font=label_font, 
                        text_color='black').pack(side=tk.TOP, fill=None,anchor='w')

       
        

        # self.view_label = ctk.CTkLabel(self.dynamic_sidebar_frame_l, text="", text_color='black')
        # self.view_label.grid(row=1, column=0, pady=5)
        # ctk.CTkLabel(self.dynamic_sidebar_frame_l, text="", text_color='black')
        # self.slice_label = ctk.CTkLabel(self.dynamic_sidebar_frame_l, text="", text_color='black')
        # self.slice_label.grid(row=2, column=0, pady=5)

        self.position_label_l = ctk.CTkLabel(self.dynamic_sidebar_frame_l, text='Z position', font=label_font, 
                        text_color='black')
        self.position_label_l.pack(side=tk.TOP, fill=None, expand=True,anchor='w',padx=(25,0))
        self.position_label = ctk.CTkLabel(self.dynamic_sidebar_frame_r, text='blank', font=label_font, 
                        text_color='black')
        self.position_label.pack(side=tk.TOP, fill=None,anchor='w')

        ctk.CTkLabel(self.dynamic_sidebar_frame_l, text='slice', font=label_font, 
                        text_color='black').pack(side=tk.TOP, fill=None, expand=True,anchor='w',padx=(25,0))
        self.slice_label = ctk.CTkLabel(self.dynamic_sidebar_frame_r, text='blank', font=label_font, 
                        text_color='black')
        self.slice_label.pack(side=tk.TOP, fill=None,anchor='w')

        
        # self.shape_label = ctk.CTkLabel(self.static_sidebar_frame, text="", text_color='black')
        # self.shape_label.grid(row=3, column=0, pady=5)

        # self.min_label = ctk.CTkLabel(self.sidebar_frame, text="", text_color='black')
        # self.min_label.grid(row=4, column=0, pady=5)

        # self.max_label = ctk.CTkLabel(self.sidebar_frame, text="", text_color='black')
        # self.max_label.grid(row=5, column=0, pady=5)

        # self.mean_label = ctk.CTkLabel(self.sidebar_frame, text="", text_color='black')
        # self.mean_label.grid(row=6, column=0, pady=5)

        # buttons:
       # FFT, spectrogram, phase, z<->t, I<->F

       
        self.phase_btn = ctk.CTkButton(
            self.sidebbuttons_frame,
            text="Phase", text_color='black', font=("Arial", 20, "bold"),
            width=button_size,
            height=button_size,
            # corner_radius=button_size // 4,
            command=self.toggle_phase, fg_color=self.idle_color 
        )
        self.phase_btn.grid(row=0, column=0, pady=0)
        # self.wigner_btn = ctk.CTkButton(
        #     self.sidebbuttons_frame,
        #     text="Wigner", text_color='black', font=("Arial", 20, "bold"),
        #     width=button_size,
        #     height=button_size,
        #     # corner_radius=button_size // 4,
        #     command=self.toggle_wigner, fg_color=self.idle_color 
        # )
        # self.wigner_btn.grid(row=0, column=1, pady=0)
        self.fft_btn = ctk.CTkButton(
            self.sidebbuttons_frame,
            text="FFT", text_color='black', font=("Arial", 20, "bold"),
            width=button_size,
            height=button_size,
            # corner_radius=button_size // 4,
            command=self.toggle_fft, fg_color=self.idle_color 
        )
        self.fft_btn.grid(row=0, column=2, pady=0)

        # for i in range(len(left)//2):
        #     for j in range(2):
        #         ctk.CTkLabel(self.sidebbuttons_frame, text=left[i+j], font=label_font, 
        #                     text_color='black').grid(row=i, column=j, pady=0)
        #########################################################
        # slider
        self.plus_btn = ctk.CTkButton(
            self.slider_frame,
            text="+", text_color='white', font=("Arial", 20, "bold"),
            width=button_size,
            height=button_size,
            corner_radius=button_size // 4,
            command=self.step_up, fg_color=self.slider_color 
        )
        self.plus_btn.grid(row=0, column=1, pady=0)

        self.slider = ctk.CTkSlider(
            self.slider_frame,from_=0,to=self.shape[self.idx[self.current_view]]-1,
            command=self.update_slice, orientation='vertical', button_length=20,
            button_color=self.slider_color,progress_color=self.idle_color,fg_color=self.idle_color,button_hover_color=self.slider_color
        )
        self.slider.set(self.slice_index[self.current_view])
        self.slider.grid(row=1, column=1, sticky="nsw", padx=10, pady=10)
        self.minus_btn = ctk.CTkButton(
            self.slider_frame,corner_radius=button_size // 4,
            width=button_size,height=button_size,text="-", font=("Arial", 20, "bold"),
            command=self.step_down, fg_color=self.slider_color , text_color='white'
        )
        self.minus_btn.grid(row=2, column=1, pady=0)
        self.sum_btn = ctk.CTkButton(
            self,command=self.toggle_slider_state,
            text="∑", text_color='white', font=("Arial", 25, "bold"),
            width=button_size,height=button_size,
            fg_color=self.button_color, hover_color=self.button_color
        )
        self.sum_btn.grid(row=0, column=0, sticky='nsew', padx=(10,2),pady=(10,0))

        
        self.slider_fig, self.slider_ax = plt.subplots(figsize=(0.3, 10), facecolor=self.true_bg_color)
        self.slider_fig.subplots_adjust(left=0, right=1, top=1, bottom=0)    # remove padding   
        self.slider_canvas = FigureCanvasTkAgg(self.slider_fig, master=self.slider_frame)
        self.slider_graph_widget = self.slider_canvas.get_tk_widget()
        self.slider_graph_widget.grid(row=1, column=0, sticky="nsw", padx=(10,0), pady=30)



        self.protocol("WM_DELETE_WINDOW", self.on_close)

        # if self.settings['initial_spectrum']: self.toggle_fft_state()

        # self.update_data_sums()

        self.third_axis = np.linspace(self.space_axes[2][0],self.space_axes[2][1],self.shape[2])

        self.select_tab(0)
        # self.update_info()
  

    def update(self):
        if self.show_phase:  # phase

            

            if self.show_fft:    # phase, spectrum
                self.axes = self.frequency_axes
                self.axis_labels = self.frequency_labels
                self.data = np.angle(np.fft.fftshift(np.fft.fftn(self.og_data)) ) / np.pi
                self.data -= self.data[self.shape[0]//2,self.shape[1]//2,self.shape[2]//2]

                if self.show_marginals[self.current_view]:    # phase, spectrum, average
                    self.marginal = np.sum(self.data, axis=self.idx[self.current_view])
                    image = self.marginal
                    cbar_min,cbar_max = np.min(self.data),np.max(self.data)

                    self.cbar_label = f'average spectral phase [π]'
                else:                                   # phase, spectrum, slices
                    self.cbar_label = f'spectral phase [π]' 
                    image = self.get_slice()
                    cbar_min,cbar_max = np.min(self.data),np.max(self.data)
            else:                                   # phase, intensity
                self.axes = self.space_axes
                self.axis_labels = self.space_labels
                self.data = (np.angle(self.og_data ))/ np.pi
                self.data -= self.data[self.shape[0]//2,self.shape[1]//2,self.shape[2]//2]

                if self.show_marginals[self.current_view]:    # phase, intensity, average
                    self.cbar_label = f'average phase [π]'
                    self.marginal = np.sum(self.data, axis=self.idx[self.current_view])
                    image = self.marginal/self.shape[self.idx[self.current_view]]
                    cbar_min,cbar_max = np.min(self.data),np.max(self.data)

                else:                                   # phase, intensity, slices
                    self.cbar_label = f'phase [π]' 

                    image = self.get_slice()
                    cbar_min,cbar_max = np.min(self.data),np.max(self.data)
                 
        
        elif self.show_spectrogram: # time on x axis, spectrum on y axis

            # self.axis_labels = self.wigner_labels
            # self.axes = self.wigner_axes
            self.data = np.abs(np.fft.fftshift(np.fft.fft(self.og_data,axis=2)))**2
          
            if self.show_marginals[self.current_view]:  # Wigner marginals
                if self.show_peak[self.current_view]:               # fluence
                    self.cbar_label = f'peak intensity [J/cm2]'
                else:                               # peak intensity
                    self.cbar_label = f' [unit depends on direction]'
            else:                                   # intensity
                self.cbar_label = f'Wigner distribution [J/cm2]' 

        else:
            if self.show_fft:    # spectrum
                self.axis_labels = self.frequency_labels
                self.axes = self.frequency_axes
                self.data = np.abs(np.fft.fftshift(np.fft.fftn(self.og_data)))**2

                if self.show_marginals[self.current_view]:    # spectrum, fluence
                    self.marginal = np.sum(self.data, axis=self.idx[self.current_view])
                    self.cbar_label = f'spectral fluence [J/Hz/cm2]'

                    if self.show_peak[self.current_view]:                # spectrum, peak
                        self.cbar_label = f'peak spectral intensity [J/Hz]'
                        image = self.marginal*np.max(self.data)/np.max(self.marginal)
                        cbar_min,cbar_max = np.min(self.data),np.max(self.data)
                    else:                                # spectrum, fluence
                        self.cbar_label = f'spectral fluence [J/Hz/cm2]'
                        image = self.marginal*self.scale[1]*self.axes[self.idx[self.current_view]][2]
                        cbar_min,cbar_max = np.min(image),np.max(image)
                else:                                    # spectrum, intensity
                    self.cbar_label = f'spectral intensity [J/Hz]' 
                    image = self.get_slice()
                    cbar_min,cbar_max = np.min(self.data),np.max(self.data) 
                    # print('intensity')  
                    
            else:                                   # intensity
                self.data = self.intensity 
                self.axis_labels = self.space_labels
                self.axes = self.space_axes

                if self.show_marginals[self.current_view]:    # fluence
                    self.marginal = np.sum(self.data, axis=self.idx[self.current_view])

                    if self.show_peak[self.current_view]:               # peak 
                        self.cbar_label = f'peak intensity [{self.units[0]}]'
                        image = self.marginal*np.max(self.data)/np.max(self.marginal)
                        cbar_min,cbar_max = np.min(self.data),np.max(self.data)
                    else:                               # fluence
                        self.cbar_label = f'fluence [{self.units[1]}]'
                        image = self.marginal*self.scale[1]*self.axes[self.idx[self.current_view]][2]
                        cbar_min,cbar_max = np.min(image),np.max(image)
                   
                else: # intensity                          
                    image = self.get_slice()
                    cbar_min,cbar_max = np.min(self.data),np.max(self.data)
                    self.cbar_label = f'intensity [{self.units[0]}]' 
        if self.winfo_exists():
            self.draw_image(image)  
            self.img.set_clim(cbar_min,cbar_max)
            self.cbar.mappable.set_clim(cbar_min,cbar_max)
            self.cbar.update_normal(self.img)
        


    def select_tab(self, axis):

        
        self.current_view = axis
        self.button_color = self.tab_colors[axis]
        self.sidebar_frame.configure(fg_color=self.button_color)

        self.third_axis = np.linspace(self.space_axes[self.idx[self.current_view]][0],self.space_axes[self.idx[self.current_view]][1],self.shape[self.idx[self.current_view]])
        
        labels = ['Z position','Y position','X position']
        self.position_label_l.configure(text=labels[self.current_view])

        self.update()
        
        
        ###########################################################
        # reset tab buttons
        for btn in [self.xy_btn, self.zx_btn, self.zy_btn]:
            btn.configure(fg_color=self.idle_color)

        active_btn = { 0: self.xy_btn,  1: self.zx_btn,  2: self.zy_btn }[axis]
        active_btn.configure( fg_color=self.bg_color )
        # ###########################################################
        # update slider
        color = self.button_color
        self.draw_slider_graph()
        
        if self.show_marginals[self.current_view]==True:
            self.sum_btn.configure(fg_color=color,hover_color=color)
            self.disable_slider()   
        else:
            self.sum_btn.configure(fg_color=self.idle_color,hover_color=self.idle_color)
            self.enable_slider()   

        self.slider.configure( to=self.shape[self.idx[self.current_view]]-1 )
        self.slider.set(self.slice_index[self.current_view])
        # ###########################################################
        if self.show_fft: 
            self.fft_btn.configure(fg_color=self.button_color)
        if self.show_phase: 
            self.phase_btn.configure(fg_color=self.button_color)
        # if self.show_spectrogram: 
        #     self.wigner_btn.configure(fg_color=self.button_color)
        
        self.update_info()
        # self.update_graph()

          
    def draw_image(self,image):
        
        
        # self.cbar.remove()
        self.ax.clear()
        self.ax_right.clear()
        self.ax_top.clear()
                
        idx1,idx2 = self.find_axes()
        # extent=[self.axes[idx1][0],self.axes[idx1][1],self.axes[idx2][0],self.axes[idx2][1]] 
        # if self.current_view == 1:  # switched axis
        #     extent[2] = self.axes[idx2][1]
        #     extent[3] = self.axes[idx2][0]

        
        x_ax = np.linspace(self.axes[idx1][0],self.axes[idx1][1],self.shape[idx1],endpoint=False)
        y_ax = np.linspace(self.axes[idx2][0],self.axes[idx2][1],self.shape[idx2],endpoint=False)


        ylim = [np.min(y_ax),np.max(y_ax)]
        s1,s2 = [np.min(x_ax),np.max(x_ax)]

        if self.show_fft:   # ideally not the final state
            
            y_ax = const.C* np.fft.fftshift(np.fft.fftfreq(self.shape[idx2],self.space_axes[idx2][2])) 
            y_ax *= 1e-12

            if self.current_view==0:
                x_ax = const.C* np.fft.fftshift(np.fft.fftfreq(self.shape[idx1],self.space_axes[idx1][2]))
                x_ax *= 1e-12
                # s1,s2 = np.min(x_ax),np.max(x_ax)
            else: 
                x_ax = np.fft.fftshift(np.fft.fftfreq(self.shape[idx1],self.space_axes[idx1][2]))
                x_ax /= const.C # already included in z axis
                x_ax += 1/self.wavelength
                x_ax[x_ax<1e-8] = 1e-8
                x_ax = 1/x_ax

                # x_ax *=const.C

                scale,unit = aux.ScaleUnits(self.wavelength,return_scale=True)
                # scale,unit = aux.ScaleUnits(np.max(x_ax),return_scale=True)
                self.axis_labels[idx1] = f'Lz [{unit}m]'
                x_ax *= scale
                s1 = max(0,np.min(x_ax))
                s2 = min(self.wavelength*scale*2,np.max(x_ax))
                
        xlim = [s1,s2]      
              

        # self.img = self.ax.imshow(image, cmap="turbo", extent=extent ,aspect='auto', interpolation='none') 
        # if self.show_fft:
        #     x,y = np.meshgrid(x_ax,y_ax)
        #     self.img = self.ax.pcolormesh(x, y, image, cmap='turbo')
        # else:
        #     self.img = self.ax.imshow(image, cmap='turbo',aspect='auto',extent=[np.min(x_ax),np.max(x_ax),np.min(y_ax),np.max(y_ax)], interpolation='none')
        x,y = np.meshgrid(x_ax,y_ax)
        self.img = self.ax.pcolormesh(x, y, image, cmap='turbo')
        
        self.ax.set_xlabel(self.axis_labels[idx1],size=self.text_size)
        self.ax.set_ylabel(self.axis_labels[idx2],size=self.text_size)

        # self.ax.set_xlim(self.axes[idx1][0], self.axes[idx1][1])
        # self.ax.set_ylim(self.axes[idx2][0], self.axes[idx2][1])
        self.ax.set_xlim(xlim[0], xlim[1])
        self.ax.set_ylim(ylim[0], ylim[1])




        sum_x = np.sum(image, axis=0)
        sum_y = np.sum(image, axis=1)
        m = np.max(sum_x)
        if m != 0: sum_x /= m 
        m = np.max(sum_y)
        if m != 0: sum_y /= m 

        
        self.top_img, = self.ax_top.plot(x_ax,sum_x,linewidth=2)
        self.right_img, = self.ax_right.plot(sum_y, y_ax,linewidth=2)
        self.ax_top.axhline(1/np.e**2,color='r',linewidth=1)
        self.ax_right.axvline(1/np.e**2,color='r',linewidth=1)
        self.ax_top.text(np.min(x_ax)+(np.max(x_ax)-np.min(x_ax))*0.01,self.line_level+0.05,f'{self.line_level*100:.3}%',color='r')
        self.ax_top.set_axis_off()
        self.ax_right.set_axis_off()

        # self.cbar = self.fig.colorbar(self.img,cax=self.ax_cbar) 

       
        
        self.cbar.update_normal(self.img)

        self.cbar.set_label(self.cbar_label,size=self.text_size)

        self.canvas.draw_idle()
        


    def get_slice(self):
        if self.current_view == 0:
            return self.data[:, :, self.slice_index[0]]
        elif self.current_view == 1:
            return self.data[self.slice_index[1], :, :]
        else:
            return self.data[:, self.slice_index[2], :]


      


    def update_slice(self, value):
        
        self.slice_index[self.current_view] = int(value)
        img = self.get_slice()
        self.img.set_array(img)

        sum_x = np.sum(img, axis=0)
        sum_y = np.sum(img, axis=1)
        m = np.max(sum_x)
        if m != 0: sum_x /= m 
        m = np.max(sum_y)
        if m != 0: sum_y /= m 
        self.top_img.set_ydata(sum_x)
        self.right_img.set_xdata(sum_y)
        self.slider_line.set_ydata([value,value])


        self.canvas.draw_idle()
        self.slider_canvas.draw_idle()
        self.update_info()

        

    def update_info(self):
        # slice_data = self.get_slice()

        unit = 's'
        if self.show_fft:   unit = 'm'
        
        self.slice_label.configure(text=f"{self.slice_index[self.current_view]}")
        position = self.third_axis[self.slice_index[self.current_view]]
        self.position_label.configure(text=f"{position:.4} {self.axes[self.idx[self.current_view]][3]}{unit}")
        # self.shape_label.configure(text=f"Shape: {slice_data.shape}")
        # self.min_label.configure(text=f"Min: {slice_data.min():.3f}")
        # self.max_label.configure(text=f"Max: {slice_data.max():.3f}")
        # self.mean_label.configure(text=f"Mean: {slice_data.mean():.3f}")

    def on_close(self):
        plt.close("all")
        self.quit()
        self.destroy()


    def step_up(self):
        if self.slice_index[self.current_view] < self.shape[self.current_view]:
            # self.slice_index += 1
            self.slider.set(self.slice_index[self.current_view]+1)  # triggers update
            self.update_slice(self.slice_index[self.current_view]+1)

    def step_down(self):
        if self.slice_index[self.current_view] > 0:
            # self.slice_index -= 1
            self.slider.set(self.slice_index[self.current_view]-1)
            self.update_slice(self.slice_index[self.current_view]-1)

    def draw_slider_graph(self):

        if self.current_view == 0:
            idx1,idx2 = 0,0
        elif self.current_view == 1:
            idx1,idx2 = 2,1
        else:
            idx1,idx2 = 0,1
        slider_sum = np.sum(np.sum(self.data, axis=idx1),axis=idx2)
        slider_sum -= np.min(slider_sum)
        m = np.max(slider_sum)
        if m != 0: slider_sum /= m 
 

        self.slider_ax.clear()
        self.slider_ax.set_ymargin(0)   
        self.slider_ax.axis("off") 
        self.slider_ax.set_xlim(-0.1,1.1) 
        self.slider_ax.invert_xaxis()

        self.slider_graph, = self.slider_ax.plot(slider_sum,np.arange(len(slider_sum)),linewidth=3)
        self.slider_line   = self.slider_ax.axhline(self.slice_index[self.current_view],linewidth=3)
        
        self.slider_ax.set_facecolor(self.true_bg_color)

      
        self.slider_canvas.draw_idle()

    def disable_slider(self):
        # disable interaction
        self.slider.configure(state="disabled")
        self.plus_btn.configure(state="disabled")
        self.minus_btn.configure(state="disabled")
        
        # change colors to idle
        self.sum_btn.configure(fg_color=self.button_color,hover_color=self.idle_color)
        self.plus_btn.configure(fg_color=self.idle_color,hover_color=self.idle_color)
        self.slider.configure(button_color=self.idle_color,button_hover_color=self.idle_color)
        self.minus_btn.configure(fg_color=self.idle_color,hover_color=self.idle_color)
        self.slider_graph.set_color(self.idle_color)
        self.slider_line.set_color(self.idle_color)

        self.slider_canvas.draw_idle()

    def enable_slider(self):
        # enable interaction
        self.slider.configure(state="normal")
        self.plus_btn.configure(state="normal")
        self.minus_btn.configure(state="normal")
        
        # restore active colors
        self.sum_btn.configure(fg_color=self.idle_color,hover_color=self.button_color)
        self.plus_btn.configure(fg_color=self.button_color,hover_color=self.button_color)
        self.slider.configure(button_color=self.button_color,button_hover_color=self.button_color)
        self.minus_btn.configure(fg_color=self.button_color,hover_color=self.button_color)
        self.slider_graph.set_color(self.button_color)
        self.slider_line.set_color(self.axhline_color)

        self.slider_canvas.draw_idle()                

    def toggle_slider_state(self):
        self.show_marginals[self.current_view] = not self.show_marginals[self.current_view]
        

        new_view =  (self.ax.get_xlim(), self.ax.get_ylim())    
        self.update()
        self.ax.set_xlim(new_view[0]) # keep the coordinates from toolbar
        self.ax.set_ylim(new_view[1])

        if self.show_marginals[self.current_view] == True:
            self.disable_slider()  
        else:
            self.enable_slider()  

    def find_axes(self):
        if self.current_view == 2:
            idx1,idx2 = 2,1 
        elif self.current_view == 1:
            idx1,idx2 = 2,0 
        else:
            idx1,idx2 = 0,1 
        return idx1, idx2

    def toggle_z_unit(self):

        if self.axis_is_time:
            self.axes[2] = self.t_axis
            self.units[2] = self.t_unit
        else:
            self.axes[2] = self.z_axis
            self.units[2] = self.z_unit

    def toggle_fft(self):
        self.show_fft = not self.show_fft
        self.slice_index[self.current_view] = self.shape[self.idx[self.current_view]]//2
        
        self.select_tab(self.current_view)

        if self.show_fft:
            self.fft_btn.configure(fg_color=self.button_color,hover_color=self.button_color)
        else:
            self.fft_btn.configure(fg_color=self.idle_color,hover_color=self.idle_color)


            


    def toggle_phase(self):
        self.show_phase = not self.show_phase
        
        self.select_tab(self.current_view)
        if self.show_phase:
            self.phase_btn.configure(fg_color=self.button_color,hover_color=self.button_color)
        else:
            self.phase_btn.configure(fg_color=self.idle_color,hover_color=self.idle_color)

    

        
    def update_data_sums(self):
        if self.current_view == 0:
            idx,idx1,idx2 = 2,0,0
        elif self.current_view == 1:
            idx,idx1,idx2 = 0,2,1
        else:
            idx,idx1,idx2 = 1,0,1

        self.slider_sums[self.current_view] = np.sum(np.sum(self.data, axis=idx1),axis=idx2) 
        self.slider_sums[self.current_view] = 1-self.slider_sums[self.current_view]/np.max(self.slider_sums[self.current_view])     


        self.marginal = np.sum(self.data, axis=self.idx[self.current_view])
        
        # self.data_sums[self.current_view] = np.sum(self.data[self.current_view], axis=idx) 
        # self.data_sums[self.current_view] = self.data_sums[self.current_view]*self.dt 

def beamExplorer(LaserPulse,x=None,y=None,z=None,**kwargs):


    # x,y,z = aux.CreateAxes(LaserPulse.canvas)
    app = BeamExplorer(LaserPulse,x,y,z,**kwargs)
    app.mainloop()


def wigner_fft(E, dt):
    """
    Fast Wigner function using FFT

    Parameters:
        E  : complex array (time-domain field)
        dt : time step

    Returns:
        W : real 2D array (t, omega)
        omega : angular frequency axis
    """
    N = len(E)

    # Pad to avoid circular artifacts
    E_padded = np.pad(E, (N//2, N//2), mode='constant')
    Np = len(E_padded)

    # Build matrix of shifted signals
    W = np.zeros((N, Np), dtype=np.complex128)

    for tau in range(-Np//2, Np//2):
        shift = tau // 2

        E1 = np.roll(E_padded, shift)
        E2 = np.roll(E_padded, -shift)

        W[:, tau % Np] = E1[N//2:N//2+N] * np.conj(E2[N//2:N//2+N])

    # FFT over tau → frequency
    W = np.fft.fftshift(np.fft.fft(W, axis=1), axes=1)

    # Trim back to NxN
    W = W[:, Np//2 - N//2 : Np//2 + N//2]

    # Frequency axis
    omega = np.fft.fftshift(np.fft.fftfreq(N, dt)) * 2 * np.pi

    return np.real(W), omega



# if __name__ == "__main__":

#     x,y,z = aux.CreateAxes(test.canvas)

    
#     # t = z/const.C
#     # E = test.field[100,100]
#     # W, omega = wigner_fft(E,(t[1]-t[0]))


#     # plt.imshow(W, extent=[omega[0], omega[-1], t[0], t[-1]], aspect='auto')
#     # plt.show()

#     # app = beamExplorer(intensity,x,y,z)
#     # app = VolumeViewer(intensity)
#     app = beamExplorer_old(np.abs(test.field),x,y,z)
#     app.mainloop()
