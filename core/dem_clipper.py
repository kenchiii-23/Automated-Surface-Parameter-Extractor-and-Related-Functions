from pathlib import Path

import geopandas as gpd
from geopandas import GeoDataFrame
import rasterio
from rasterio.io import MemoryFile
from rasterio.mask import mask
from rasterio.merge import merge

from core.raster import NODATA


class DEMClipper:
    def __init__(self, base):
        self.base = Path(base)
        self.boundaries = self.base / "data/raw/dependencies/cities/cities.shp"

    def clip(self, location, dem_path=None, tile_folder=None) -> Path:
        """Clip one DEM, or the tiles in tile_folder, to the city boundary."""
        city = self._city(location)
        paths = self._tiles(city, tile_folder) if tile_folder else [Path(dem_path)]

        sources = [rasterio.open(p) for p in paths]
        try:
            crs = sources[0].crs or "EPSG:4326"
            shapes = city.to_crs(crs).geometry
            if len(sources) == 1:
                image, transform = mask(sources[0], shapes, crop=True, nodata=NODATA)
                meta = sources[0].meta.copy()
            else:
                image, transform, meta = self._merge_and_mask(sources, shapes, crs)
        finally:
            for src in sources:
                src.close()

        meta.update(driver="AAIGrid", height=image.shape[1], width=image.shape[2],
                    transform=transform, crs=crs, nodata=NODATA)
        out = (self.base / "data/temp" / location.province_slug
               / location.city_slug / "asc" / f"{location.city_slug}.asc")
        out.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out, "w", **meta) as dst:
            dst.write(image)
        return out

    def _city(self, location) -> GeoDataFrame:
        '''Return the GeoDataFrame containing where a city can be found.'''
        shp = gpd.read_file(self.boundaries)
        city = shp[(shp["NAME_1"] == location.province)
                   & (shp["NAME_2"] == location.city)]
        if city.empty:
            raise ValueError(f"City not found: {location.city}, {location.province}")
        return city

    def _tiles(self, city, folder):
        index = gpd.read_file(Path(folder) / "index.geojson")
        area = city.to_crs(index.crs).geometry.iloc[0]
        names = index[index.intersects(area)]["filename"]
        if names.empty:
            raise ValueError("No DEM tiles intersect this city")
        return [Path(n) if Path(n).exists() else Path(folder) / n for n in names]

    def _merge_and_mask(self, sources, shapes, crs):
        mosaic, transform = merge(sources, nodata=NODATA)
        meta = sources[0].meta.copy()
        meta.update(driver="GTiff", height=mosaic.shape[1], width=mosaic.shape[2],
                    transform=transform, crs=crs, nodata=NODATA)
        with MemoryFile() as memfile:
            with memfile.open(**meta) as dataset:
                dataset.write(mosaic)
                image, clipped = mask(dataset, shapes, crop=True, nodata=NODATA)
        return image, clipped, meta