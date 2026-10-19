#!/usr/bin/env python3
"""
Visualize FITS files from the data/raw directory.

Usage:
    python scripts/view_fits.py                     # View first file
    python scripts/view_fits.py --file myfile.fits  # View specific file
    python scripts/view_fits.py --list              # List all FITS files
    python scripts/view_fits.py --save              # Save as PNG instead of display
"""
import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.visualization import ImageNormalize, ZScaleInterval
from astropy.wcs import WCS


def list_fits_files(data_dir="data/raw"):
    """List all FITS files (plain .fits and fpack-compressed .fits.fz) in the data directory."""
    path = Path(data_dir)
    files = list(path.glob("*.fits")) + list(path.glob("*.fits.fz"))
    return sorted(files)


def first_image_hdu(hdul):
    """First HDU that holds image data.

    Plain ZTF science images keep data in the primary HDU. fpack-compressed files
    (e.g. *scimrefdiffimg.fits.fz difference images) have an empty primary HDU and the
    image in extension 1.
    """
    for hdu in hdul:
        if getattr(hdu, "data", None) is not None and getattr(hdu.data, "ndim", 0) >= 2:
            return hdu
    return None


def visualize_fits(filepath, save=False, output_dir="data/output"):
    """Visualize a single FITS file."""
    print(f"\n[DIR] Opening: {filepath}")
    
    with fits.open(filepath) as hdul:
        # Get the first HDU that actually holds image data
        hdu = first_image_hdu(hdul)
        if hdu is None:
            print("[FAIL] No image data in any HDU")
            return
        data = hdu.data
        header = hdu.header
        
        print(f"   Shape: {data.shape}")
        print(f"   Dtype: {data.dtype}")
        
        # Check for WCS
        try:
            wcs = WCS(header)
            has_wcs = wcs.has_celestial
            if has_wcs:
                print("   WCS: [OK] (RA/Dec projection available)")
        except Exception:
            has_wcs = False
            wcs = None
        
        # Get metadata
        filter_name = header.get('FILTER', header.get('FILTERID', 'Unknown'))
        exptime = header.get('EXPTIME', 'Unknown')
        date_obs = header.get('DATE-OBS', header.get('OBSMJD', 'Unknown'))
        
        print(f"   Filter: {filter_name}")
        print(f"   Exposure: {exptime}s")
        print(f"   Date: {date_obs}")
    
        # Create the visualization
        fig = plt.figure(figsize=(12, 10))
        
        if has_wcs:
            ax = fig.add_subplot(111, projection=wcs)
            ax.set_xlabel('RA')
            ax.set_ylabel('Dec')
        else:
            ax = fig.add_subplot(111)
            ax.set_xlabel('X (pixels)')
            ax.set_ylabel('Y (pixels)')
        
        # Use ZScale normalization (common in astronomy)
        norm = ImageNormalize(data, interval=ZScaleInterval())
        
        im = ax.imshow(data, origin='lower', cmap='gray', norm=norm)
        plt.colorbar(im, ax=ax, label='Counts')
        
        # Title
        filename = Path(filepath).name
        ax.set_title(f"{filename}\nFilter: {filter_name} | Exp: {exptime}s | {date_obs}")
        
        plt.tight_layout()
        
        if save:
            os.makedirs(output_dir, exist_ok=True)
            output_path = Path(output_dir) / f"{Path(filepath).name.split('.fits')[0]}.png"
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"\n[OK] Saved to: {output_path}")
            plt.close()
        else:
            print("\n[PLOT] Displaying image (close window to continue)...")
            plt.show()


def main():
    parser = argparse.ArgumentParser(description="Visualize ZTF FITS files")
    parser.add_argument("--file", "-f", type=str, help="Specific FITS file to view")
    parser.add_argument("--list", "-l", action="store_true", help="List available FITS files")
    parser.add_argument("--save", "-s", action="store_true", help="Save as PNG instead of displaying")
    parser.add_argument("--all", "-a", action="store_true", help="Process all FITS files")
    parser.add_argument("--dir", "-d", type=str, default="data/raw", help="Data directory")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("         FITS Viewer")
    print("=" * 60)
    
    files = list_fits_files(args.dir)
    
    if args.list:
        if not files:
            print(f"\n[FAIL] No FITS files found in {args.dir}/")
        else:
            print(f"\n[DIR] Found {len(files)} FITS file(s):")
            for i, f in enumerate(files):
                size_mb = f.stat().st_size / (1024 * 1024)
                print(f"   [{i}] {f.name} ({size_mb:.1f} MB)")
        return
    
    if not files:
        print(f"\n[FAIL] No FITS files found in {args.dir}/")
        print("   Run test_archive.py with --download to get some images first.")
        return
    
    if args.file:
        filepath = Path(args.dir) / args.file
        if not filepath.exists():
            print(f"\n[FAIL] File not found: {filepath}")
            return
        visualize_fits(filepath, save=args.save)
    elif args.all:
        for f in files:
            visualize_fits(f, save=True)
    else:
        # Default: view first file
        visualize_fits(files[0], save=args.save)
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
