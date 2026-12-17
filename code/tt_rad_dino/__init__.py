"""RAD-DINO (microsoft/rad-dino) on one Tenstorrent Blackhole p150, with an fp32 CPU reference backend.

`RadDino` and `RadDinoOutput` load on first access, so importing the package (and the server app) imports no torch."""

__version__ = "0.2.0"
PACKAGE_REPO = "1c99/rad-dino-p150"

__all__ = ["RadDino", "RadDinoOutput", "PACKAGE_REPO", "__version__"]


def __getattr__(name: str):
    if name in ("RadDino", "RadDinoOutput"):
        from tt_rad_dino import api

        return getattr(api, name)
    raise AttributeError(f"module 'tt_rad_dino' has no attribute {name!r}")
