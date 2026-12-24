from customtkinter import *
from tkinter import filedialog
from tkinter.filedialog import askopenfilename
import rasterio
from rasterio.plot import show
import pandas as pd
from pathlib import Path
import matplotlib.colors as cl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from re_main import call 
import os
from core.layers import LAYERS
from core.raster import GeoRaster
from core.location import Location

# ======= VARIABLES ======= #
cb_dimension = 18
cb_border = 2

# ======= FUNCTIONS ======= #
def rasterViewing(raster_path:Path, location:Location) -> None:
    '''Creates a popup window for viewing rasters with dropdown to select the specific raster.'''
    if not isinstance(location, Location):
        print("Invalid location argument")
        return

    # Set Popup Title
    rasterView:CTk = CTk()
    rasterView.title(f"{location.province}, {location.city} Raster View")

    # Cleaning strings for valid path
    data_path:Path = raster_path / "OutputRaster" / location.folder
    data_list:list = []

    # Set plot configs
    layers = {layer.label: layer for layer in LAYERS}
    values = list(layers)

    
    # Adds each .tif file in the directory to the data_list
    for file_path in Path(data_path).glob('*.tif'):
        if file_path.is_file():
            data_list.append(file_path)
    
    selected_raster_var = StringVar(value="Aspect")  #changes in place
    def rasterSelected(choice):
        def clean(text):
            return text.lower().replace(' ', '').replace('_', '')

        data = next((p for p in data_list if clean(layers[choice].key) in clean(p.stem)), None)
        if data is None:
            print(f"No .tif file found for {choice}")
            return

        # inside rasterSelected(choice):
        layer = layers[choice]
        key = layer.key
        data = next(Path(data_path).glob(f"*_{key}.tif"), None)

        title = layer.label
        cmap = layer.cmap
        bar_name = layer.bar_name

        tiff = rasterio.open(data)
        fig, ax = plt.subplots(figsize=(8,6), dpi=120)
        ax.set_title(title, 
                        fontsize=14,
                        fontweight='bold',
                        pad=12)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.tick_params(labelsize=9)

        show(tiff, ax=ax, cmap=cmap, norm=layer.norm())        

        cbar = fig.colorbar(ax.images[0],
                        ax=ax,
                        shrink=0.85,
                        pad=0.02)

        cbar.ax.tick_params(labelsize=9)
        cbar.set_label(bar_name, fontsize=11)
        #ax.set_axis_off()

        canvas = FigureCanvasTkAgg(fig, master=rasterView)
        canvas_widget = canvas.get_tk_widget()
        canvas_widget.grid(row=2, column=0, sticky="nsew") 
        
    label = CTkLabel(rasterView, text=f"{location.province}, {location.city} Rasters", font=CTkFont(size=16, weight="bold"))
    optionMenu_s1_1 = CTkOptionMenu(rasterView, values=values, variable=selected_raster_var, command=rasterSelected)

    label.grid(row=0, column=0, padx=10, pady=10)
    optionMenu_s1_1.grid(row=1, column=0, padx=10, pady=10)

    rasterView.mainloop()

def popupDialog(message="Default text") -> None:
    popup = CTkToplevel(root)
    popup.title("Notice")
    popup.geometry("300x150")
    popup.resizable(False, False)

    popup.attributes("-topmost", True)
    popup.grab_set() # Make modal

    frame = CTkFrame(popup, corner_radius=10)
    frame.pack(expand=True, fill="both", padx=10, pady=10)

    label = CTkLabel(frame, text=message, wraplength=300, justify="center", font=CTkFont(size=14))
    label.pack(pady=(25,15))

    ok_button = CTkButton(frame, text="OK", width=100, command=popup.destroy)
    ok_button.pack(pady=(0,20))


############### MAIN INTERFACE ###############
root = CTk()
root.title("Surface Parameter Extractor")
# set_default_color_theme("color/theme.json")
tabview = CTkTabview(master=root, width=450, height=300)
tabview.grid(row=0, column=0, padx=20, pady=20, ipadx=10, ipady=10)

section1 = tabview.add("1")
section2 = tabview.add("2")
section3 = tabview.add("3")
section4 = tabview.add("4")
tabview.set("1")

############### Section 1: Input  DEM ###############
label_s1_1 = CTkLabel(section1, text="1. Input DEM", font=CTkFont(size=20, weight="bold"))

## Creating Radio Buttons (1)
def radio_s1_b1_event():
    custom = radio_s1_b1_var.get() == 2
    button_s1_1.configure(state=NORMAL if custom else DISABLED)
    entry_s1_1.configure(state=NORMAL if custom else DISABLED)
    optionmenu_s1_1.configure(state=DISABLED if custom else NORMAL)

radio_s1_b1_var = IntVar(value=1)
radio_s1_b1_1 = CTkRadioButton(section1, text="Choose from Built-in DEM", command=radio_s1_b1_event, 
                               variable= radio_s1_b1_var, value=1,
                               radiobutton_height=cb_dimension, radiobutton_width=cb_dimension,
                               border_width_checked=cb_border+2, border_width_unchecked=cb_border)
radio_s1_b1_2 = CTkRadioButton(section1, text="Import Custom DEM", command=radio_s1_b1_event, 
                               variable= radio_s1_b1_var, value=2,
                               radiobutton_height=cb_dimension, radiobutton_width=cb_dimension,
                               border_width_checked=cb_border+2, border_width_unchecked=cb_border)

## Creating Option Menu and Button (1)
def optionmenu_s1_1_callback(choice):
    print(f"optionmenu dropdown clicked:", {choice})

optionmenu_s1_1_var = StringVar(value="NASA SRTM 90m (Default)")
optionmenu_s1_1 = CTkOptionMenu(section1, values=["NASA SRTM 90m (Default)"], variable=optionmenu_s1_1_var, command=optionmenu_s1_1_callback)

def button_s1_1_event():
        global dem_path_var, DEM_filename
        # Tk().withdraw()      #if error
        dir = askopenfilename()
        if not dir: return
        
        if not dir.lower().endswith(".asc"):
            popupDialog(f"File is in incorrect file format")
            radio_s1_b1_var.set(1)
            radio_s1_b1_event()
        else:
            DEM_filename = os.path.basename(dir) # Filename with extension
            dem_path_var.set(dir) 

dem_path_var = StringVar()
entry_s1_1 = CTkEntry(section1, placeholder_text="Enter DEM Path", width=300, textvariable=dem_path_var)
button_s1_1 = CTkButton(section1, text="Choose", command=button_s1_1_event, width=50)

# Disable option menu and button at the start
button_s1_1.configure(state=DISABLED)
entry_s1_1.configure(state=DISABLED)

## Placing elements in section 1
label_s1_1.grid(row=0, column=0, columnspan=2, pady=10, padx=10)
radio_s1_b1_1.grid(row=1, column=0, columnspan=2,pady=10, padx=10, sticky="w")
optionmenu_s1_1.grid(row=2, column=0, columnspan=2,pady=(0,10), padx=10)
radio_s1_b1_2.grid(row=3, column=0, columnspan=2,pady=(0,10), padx=10, sticky="w")
entry_s1_1.grid(row=4, column=0, pady=(0,10), padx=(10,2))
button_s1_1.grid(row=4, column=1, pady=(0,10), padx=(2,10))
section1.grid_propagate(False)
section1.grid_rowconfigure(5, weight=1)
section1.grid_columnconfigure(0, weight=1)


############### Section 2: Select City ###############
label_s2_1 = CTkLabel(section2, text="2. Select City", font=CTkFont(size=20, weight="bold"))

## Creating Labels (2)
label_s2_2 = CTkLabel(section2, text="Province")
label_s2_3 = CTkLabel(section2, text="Municipality")

## Creating Option Menu (2)
base_dir = os.getcwd()
city_table = pd.read_csv(f"{base_dir}/data/raw/dependencies/cities/cities.csv")
provinces_list = city_table['NAME_1'].drop_duplicates().tolist()
municipality_list = city_table[city_table['NAME_1'] == provinces_list[0]]['NAME_2'].tolist()

province_var = StringVar(value=provinces_list[0])
municipality_var = StringVar(value=municipality_list[0])

def optionmenu_s2_1_event(choice):
    global province_var, municipality_var, municipality_list, optionmenu_s2_2
    municipality_list = city_table[city_table['NAME_1'] == province_var.get()]['NAME_2'].tolist()

    optionmenu_s2_2.configure(values=municipality_list)
    municipality_var.set(municipality_list[0])

optionmenu_s2_1 = CTkOptionMenu(section2, values=provinces_list, command=optionmenu_s2_1_event, variable=province_var)
optionmenu_s2_2 = CTkOptionMenu(section2, values=municipality_list, variable=municipality_var)

## Pre-select a city (CDO)
# province_var.set(provinces_list[48])
# optionmenu_s2_1_event(provinces_list[48])
# municipality_var.set(municipality_list[4])

## Placing elements in section 2
label_s2_1.grid(row=0, column=0, pady=10, padx=10)
label_s2_2.grid(row=1, column=0, padx=10, sticky="w")
optionmenu_s2_1.grid(row=2, column=0, padx=10)
label_s2_3.grid(row=3, column=0, padx=10, pady=(10,0), sticky="w")
optionmenu_s2_2.grid(row=4, column=0, padx=10, pady=(0,10))
section2.grid_propagate(False)
section2.grid_rowconfigure(5, weight=1)
section2.grid_columnconfigure(0, weight=1)


############### Section 3: Point Extraction Setting ###############
label_s3_1 = CTkLabel(section3, text="3. Point Extraction Setting", font=CTkFont(size=20, weight="bold"))

## Creating Checkbox (3)
def checkbox_s3_1_event():
    choice  = checkbox_s3_1_var.get()
    for widget in [entry_s3_1, button_s3_1, entry_s3_2, button_s3_2]:
            widget.configure(state = NORMAL if choice=="on" else DISABLED)
            root.update_idletasks()

checkbox_s3_1_var = StringVar(value="off")
checkbox_s3_1 = CTkCheckBox(section3, 
                            text="Extract parameters at specified points", 
                            height=10, 
                            variable=checkbox_s3_1_var,
                            checkbox_height=cb_dimension, checkbox_width=cb_dimension, 
                            border_width=cb_border, corner_radius=cb_border,
                            onvalue="on", offvalue="off", command=checkbox_s3_1_event)

## Creating Entry and Buttons (3)
input_points_path_var = StringVar()
entry_s3_1 = CTkEntry(section3, placeholder_text="Input points .csv path", width=300, textvariable=input_points_path_var)
entry_s3_1.configure(state=DISABLED)

def button_s3_1_event():
        global input_points_path_var
        dir = askopenfilename()
        if not dir: return
        if not dir.lower().endswith(".csv"): 
            popupDialog(f"File selected is not CSV")
            input_points_path_var.set("")
            checkbox_s3_1_var.set("off")
            checkbox_s3_1_event()
        else:
             input_points_path_var.set(dir)

button_s3_1 = CTkButton(section3, text="Choose", command=button_s3_1_event, width=50)
button_s3_1.configure(state=DISABLED)

output_points_path_var =StringVar()
entry_s3_2 = CTkEntry(section3, placeholder_text="Output point parameter path", width=300, textvariable=output_points_path_var)
entry_s3_2.configure(state=DISABLED)

def button_s3_2_event():
        global output_points_path_var
        dir = filedialog.askdirectory()
        if not dir: return
        output_points_path_var.set(dir)

button_s3_2 = CTkButton(section3, text="Choose", command=button_s3_2_event, width=50)
button_s3_2.configure(state=DISABLED)

## Placing elements in section 3
label_s3_1.grid(row=0, column=0, columnspan=2, padx=10, pady=10)
checkbox_s3_1.grid(row=1, column=0,columnspan=2, padx=10, pady=10, sticky="w")
entry_s3_1.grid(row=2, column=0, padx=(10,2), pady=(0,10))
button_s3_1.grid(row=2, column=1, padx=(2,10), pady=(0,10))
entry_s3_2.grid(row=3, column=0, padx=(10,2), pady=(0,10))
button_s3_2.grid(row=3, column=1, padx=(2,10), pady=(0,10))

section3.grid_propagate(False)
section3.grid_rowconfigure(5, weight=1)
section3.grid_columnconfigure(0, weight=1)


############### Section 4: Configuration ###############
label_s4_1 = CTkLabel(section4, text="4. Configuration", font=CTkFont(size=20, weight="bold"))

## Creating Checkboxes (4)
checkbox_s4_1_var = StringVar(value="off")
checkbox_s4_1 = CTkCheckBox(section4, 
                            text="Load Previous DEM Configuration if present", 
                            height=10, 
                            variable=checkbox_s4_1_var,
                            checkbox_height=cb_dimension, checkbox_width=cb_dimension, 
                            border_width=cb_border, corner_radius=cb_border,
                            onvalue="on", offvalue="off")
checkbox_s4_2_var = StringVar(value="off")
checkbox_s4_2 = CTkCheckBox(section4, 
                            text="Load Previous Parameters if present", 
                            height=10, 
                            variable=checkbox_s4_2_var,
                            checkbox_height=cb_dimension, checkbox_width=cb_dimension, 
                            border_width=cb_border, corner_radius=cb_border,
                            onvalue="on", offvalue="off")
def checkbox_s4_3_event():
    checked = checkbox_s4_3_var.get()
    entry_s4_1.configure(state= NORMAL if checked == "on" else DISABLED)
    button_s4_1.configure(state= NORMAL if checked == "on" else DISABLED)

checkbox_s4_3_var = StringVar(value="off")
checkbox_s4_3 = CTkCheckBox(section4, 
                            text="Save output rasters", 
                            height=10, 
                            variable=checkbox_s4_3_var,
                            checkbox_height=cb_dimension, checkbox_width=cb_dimension, 
                            border_width=cb_border, corner_radius=cb_border,
                            onvalue="on", offvalue="off", command=checkbox_s4_3_event)

save_path_var = StringVar()
entry_s4_1 = CTkEntry(section4, placeholder_text="Ouput raster path", width=300, textvariable=save_path_var)
entry_s4_1.configure(state=DISABLED)

def button_s4_1_event():
        global save_path_var
        dir = filedialog.askdirectory()
        if not dir: return
        save_path_var.set(dir)

button_s4_1 = CTkButton(section4, text="Choose", command=button_s4_1_event, width=50)
button_s4_1.configure(state=DISABLED)

## Placing elements in section 4
label_s4_1.grid(row=0, column=0, columnspan=2, pady=10, padx=10)
checkbox_s4_1.grid(row=1, column=0,columnspan=2, padx=10, pady=(0,10), sticky="w")
checkbox_s4_2.grid(row=2, column=0,columnspan=2, padx=10, pady=(0,10), sticky="w")
checkbox_s4_3.grid(row=3, column=0, columnspan=2,padx=10, pady=(0,10), sticky="w")
entry_s4_1.grid(row=4, column=0, padx=(10,2), pady=0)
button_s4_1.grid(row=4, column=1, padx=(2,10), pady=0)
section4.grid_propagate(False)
section4.grid_rowconfigure(5, weight=1)
section4.grid_columnconfigure(0, weight=1)

############### FINAL SETUP ###############
dem_path=""
input_csv_path=""
output_csv_path=""
load_config=False
load_params=False
save_raster=False
extract_points=False
load_from_folder=False 
dem_folder = ""
location:Location = None

def button():
        try: 
            if not assignVariables():
                pass
        except Exception as e:
            popupDialog(f"Error assigning variables: {e}")
            return
        print(f"DEM Path: {dem_path}")
        print(f"Load Config: {load_config}")
        print(f"Load Parameters: {load_params}")
        print(f"Save Raster: {save_raster}")
        print(f"Output Raster Path: {save_path_var.get()}")
        print(f"Extract Points: {extract_points}")
        print(f"Input CSV File: {input_csv_path}")
        print(f"Output CSV Path: {output_csv_path}")
        print(f"City: {location.city}")
        print(f"Load from Folder: {load_from_folder}")
        print(f"DEM Folder: {dem_folder}")
        try:
            call(dem_path, load_config, load_params, save_raster, save_path_var.get(), extract_points, 
                    input_csv_path, output_csv_path, location,
                    load_from_folder, dem_folder)
            popupDialog(f"Successfully calculated parameters for {location.city}")
            if save_raster:
                 rasterViewing(Path(save_path_var.get()), location)
        except FileNotFoundError:
             popupDialog("File not Found")
        except ValueError:
             popupDialog("Chosen city is out of bounds to the selected DEM")

def assignVariables():
    ## 1.) Input DEM
    global dem_path, dem_path_var, dem_folder, load_from_folder
    if radio_s1_b1_var.get() == 1:
        if optionmenu_s1_1_var.get() == "NASA SRTM 90m (Default)":
            dem_path = f"{base_dir}/data/raw/dependencies/NASA SRTM"
            dem_folder = dem_path
            load_from_folder = True            
    else:
        load_from_folder = False
        if not os.path.isfile(dem_path_var.get()):
            print(f"{dem_path_var.get()}.....error")
            popupDialog("DEM Path is invalid")
            return False
        else:
            print(f"DEM: {dem_path_var.get()}")
            dem_path = dem_path_var.get()
            print(f"DEM ASS: {dem_path}")

    ## 2.) City Selection
    global location
    location = Location(province_var.get(), municipality_var.get())
 
    ## 3.) Point Extraction Setting
    global input_csv_path, output_csv_path, extract_points
    extract_points = False
    
    if checkbox_s3_1_var.get() == "on":
        extract_points = True
        # Check if input path exists
        if not os.path.isfile(input_points_path_var.get()):
            print(f"Input is not file")
            popupDialog("Points CSV file is invalid")
            return
        # Check if input file is CSV
        elif not input_points_path_var.get().lower().endswith(".csv"):
            print(f"Input is not csv")
            popupDialog("Points CSV file is invalid")
            return
        else:
            input_csv_path = input_points_path_var.get()
        
        #Check if output path exist
        if not os.path.isdir(output_points_path_var.get()):
            popupDialog("Output path for points parameter is invalid")
        else:
            output_csv_path = output_points_path_var.get()

    ## 4.) Configuration
    global load_config, load_params, save_raster, save_path_var
    load_config=True if checkbox_s4_1_var.get()== "on" else False
    load_params=True if checkbox_s4_2_var.get()== "on" else False
    save_raster=True if checkbox_s4_3_var.get()== "on" else False
    if save_raster:
        if not os.path.isdir(save_path_var.get()):
            popupDialog("Output path for rasters is invalid")
            return False

button_ctk = CTkButton(root, text="Run Main Program", command=button)
button_ctk.grid(row=2, column=0, pady=10)

root.mainloop()