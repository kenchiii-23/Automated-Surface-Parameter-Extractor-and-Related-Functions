from pathlib import Path

import numpy as np
import rasterio

NODATA = -9999


class GeoRaster:
    def __init__(self, data, profile):
        self.data = data
        self.profile = dict(profile)

    @classmethod
    def open(cls, path) -> GeoRaster:
        with rasterio.open(path) as src:
            profile = dict(src.profile)
            profile["crs"] = src.crs or "EPSG:4326"
            return cls(src.read(1).astype(float), profile)

    def rowcol(self, x, y) -> int:
        col, row = ~self.profile["transform"] * (x, y)
        row, col = int(np.floor(row)), int(np.floor(col))
        rows, cols = self.data.shape
        if not (0 <= row < rows and 0 <= col < cols):
            raise ValueError(f"Point ({x}, {y}) is outside the raster")
        return row, col

    def save(self, path):
        '''A GeoRaster instance is saved on a given path.'''
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        profile = {**self.profile, "driver": "GTiff", "dtype": "float32",
                   "count": 1, "nodata": NODATA}
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(self.data.astype(np.float32), 1)


def save_layers(template:GeoRaster, arrays:dict, output_dir, location):
    """arrays is a dict of {layer key: 2D array}."""
    folder = (Path(output_dir) / "OutputRaster"
              / location.folder)
    for key, array in arrays.items():
        GeoRaster(array, template.profile).save(
            folder / f"{location.city_slug}_{key}.tif")