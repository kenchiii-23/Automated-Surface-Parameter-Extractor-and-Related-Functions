import os
from pathlib import Path

import numpy as np

import core.sampler as smp
from core.dem_clipper import DEMClipper
from core.layers import LAYERS
from core.location import Location
from core.raster import GeoRaster, save_layers
from core.terrain_analyzer import TerrainAnalyzer


class ParameterCache:
    def __init__(self, root):
        self.root = Path(root)

    def _file(self, location):
        return self.root / location.folder / "parameters.npz"

    def load(self, location):
        file = self._file(location)
        if not file.is_file():
            return None
        with np.load(file) as saved:
            params = dict(saved)
        # Ignore caches saved in an older format
        return params if {l.key for l in LAYERS} <= params.keys() else None

    def save(self, location, params):
        file = self._file(location)
        file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(file, **params)


class Pipeline:
    # (CSV column, layer key), in output order
    CSV_COLUMNS = [
        ("Elevation", "elevation"), ("Slope", "slope"),
        ("Planform", "planCurv"), ("Profile", "profCurv"),
        ("Aspect", "aspect"), ("Relative_Relief", "relativeRelief"),
        ("Flow_Direction", "flowDirection"),
        ("Flow_Accumulation", "flowAccumulation"),
        ("TWI", "TWI"), ("Distance_to_River", "distRiver"),
    ]

    def __init__(self, base=None):
        self.base = Path(base or os.getcwd())
        self.clipper = DEMClipper(self.base)
        self.cache = ParameterCache(self.base / "data/temp")
        self.analyzer = TerrainAnalyzer(self.base)
        self.analyzer.river_path = (self.base / "data/raw/dependencies/river_network"
                                    / "phl_rivl_250k_NAMRIA.shp")

    def load_dem(self, location, dem_path=None, tile_folder=None):
        path = self.clipper.clip(location, dem_path, tile_folder)
        return GeoRaster.open(path), path

    def parameters(self, dem, dem_path, location, use_cache=False):
        params = self.cache.load(location) if use_cache else None
        if params is None:
            params = self.analyzer.analyze(dem, dem_path)
            self.cache.save(location, params)
        return params

    def extract_points(self, dem, params, location, input_csv, output_dir):
        transform = dem.profile["transform"]
        height = dem.data.shape[0]
        header = ["LONG", "LAT"] + [name for name, _ in self.CSV_COLUMNS]
        smp.stack([params[key] for _, key in self.CSV_COLUMNS], header,
                  transform.c, transform.f + transform.e * height, transform.a,
                  input_csv, location.city_slug, height, output_dir)


def call(demPath, loadConfig=False, loadParams=False, saveRaster=False,
         outputRasterPath="", extractPoints=False, inputPointCSV_filepath="",
         outputPointsParameter_filepath="", location:Location=None,
         openFromFolder=False, AsciiFolder=""):
    """Entry point used by the GUI. loadConfig is no longer used."""
    pipe = Pipeline()

    print(f"Clipping DEM for {location.city}...")
    dem, dem_path = pipe.load_dem(location, demPath,
                                  AsciiFolder if openFromFolder else None)

    print("Getting parameters...")
    params = pipe.parameters(dem, dem_path, location, loadParams)

    if extractPoints:
        print("Extracting points...")
        pipe.extract_points(dem, params, location, inputPointCSV_filepath,
                            outputPointsParameter_filepath)

    if saveRaster:
        print("Saving rasters...")
        save_layers(dem, params, outputRasterPath, location)

    print("Done.")


if __name__ == "__main__":
    base = os.getcwd()
    call(demPath=f"{base}/data/raw/dependencies/dem/nasa_srtm/merged/merged.asc",
         saveRaster=True, outputRasterPath=base,
         location=Location("Misamis Oriental", "Cagayan de Oro City"))