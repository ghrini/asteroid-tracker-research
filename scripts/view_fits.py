#!/usr/bin/env python3
"""
View FITS files from the data directory.

Usage:
    python scripts/view_fits.py --list
    python scripts/view_fits.py --save
    python scripts/view_fits.py --file myfile.fits
"""
from asteroid_tracker_agent.utils.fits_viewer import main

if __name__ == "__main__":
    main()
