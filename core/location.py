from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Location:
    '''Handles relative paths for a given location.'''
    province: str
    city: str

    @property
    def province_slug(self) -> str:
        return self.province.replace(" ", "_")
    @property
    def city_slug(self) -> str:
        return self.city.replace(" ", "_")
    @property
    def folder(self) -> Path:
        """Relative folder for this location"""
        return Path(self.province_slug) / self.city_slug