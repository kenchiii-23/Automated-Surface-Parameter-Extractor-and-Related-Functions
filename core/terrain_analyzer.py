from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import core.area_extractor as ae
import core.calc_HydroParams as chp
import core.calc_SurfaceParams as csp
from core.raster import NODATA, GeoRaster


class TerrainAnalyzer:
    def __init__(self, base):
        self.river_path = (Path(base) / "data/raw/dependencies/NAMRIA_RiverNetwork"
                           / "phl_rivl_250k_NAMRIA.shp")

    def analyze(self, dem: GeoRaster, dem_path) -> dict:
        """Returns {layer key: 2D array}, ready for save_layers()."""
        data = dem.data
        transform = dem.profile["transform"]
        cellsize = transform.a
        yll = transform.f + transform.e * data.shape[0]

        dist_x, dist_y = csp.calculateHaversine(data.shape, yll, cellsize)
        slope, prof, plan, aspect, relief = csp.calculateSurface(
            data, self._fill(data), dist_x, dist_y)
        flow_dir, flow_acc, twi = chp.calculateHydroParams(
            data, dem.profile, slope, dist_y)

        return {
            "elevation": data,
            "slope": slope,
            "aspect": aspect,
            "profCurv": prof,
            "planCurv": plan,
            "relativeRelief": relief,
            "flowDirection": np.asarray(flow_dir),
            "flowAccumulation": np.asarray(flow_acc),
            "TWI": np.asarray(twi),
            "distRiver": ae.calcRiverDist(dem_path, self.river_path, dist_x),
        }

    @staticmethod
    def _fill(data):
        """Fill NoData cells that border valid cells."""
        mask = data == NODATA
        dist, idx = ndi.distance_transform_edt(mask, return_indices=True)
        filled = data.copy()
        filled[mask] = data[tuple(i[mask] for i in idx)]
        filled[mask & (dist > np.sqrt(2))] = NODATA
        return filled