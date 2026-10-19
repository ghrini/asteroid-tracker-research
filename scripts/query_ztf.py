#!/usr/bin/env python3
"""
Test script for the ZTF Archive Interface.

Usage:
    python scripts/query_ztf.py
    python scripts/query_ztf.py --target Ceres --lookback 365
    python scripts/query_ztf.py --recent --lookback 30 --seeing 2.5
"""
import argparse

from asteroid_tracker_agent.interfaces import ZTFInterface


def _fmt(value, spec):
    """Format numbers; show '?' for missing/non-numeric values (MOST rows have no seeing)."""
    try:
        return format(float(value), spec)
    except (TypeError, ValueError):
        return "?"


def main():
    parser = argparse.ArgumentParser(
        description="Test ZTF Archive Interface",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Search for images near Ceres from the last 365 days
  python scripts/query_ztf.py --target Ceres --lookback 365

  # Search for recent general survey images
  python scripts/query_ztf.py --recent --lookback 30 --seeing 2.5 --max 10

  # Download specific images
  python scripts/query_ztf.py --recent --lookback 365 --download 0,1,2
        """
    )
    
    # Query type (mutually exclusive)
    query_group = parser.add_mutually_exclusive_group()
    query_group.add_argument(
        "--target", "-t",
        type=str,
        default="Ceres",
        help="Target name for cone search (e.g., Ceres, Vesta, 2024 YR4). Default: Ceres"
    )
    query_group.add_argument(
        "--recent", "-r",
        action="store_true",
        help="Query general recent survey images instead of a specific target"
    )
    
    # Common parameters
    parser.add_argument(
        "--lookback", "-l",
        type=float,
        default=365.0,
        help="Lookback window in days. Default: 365"
    )
    parser.add_argument(
        "--seeing", "-s",
        type=float,
        default=3.0,
        help="Maximum seeing limit in arcsec. Default: 3.0"
    )
    parser.add_argument(
        "--max", "-m",
        type=int,
        default=10,
        help="Maximum number of results to return. Default: 10"
    )
    parser.add_argument(
        "--download", "-d",
        type=str,
        default=None,
        help="Comma-separated indices to download (e.g., '0,1,2'). If not specified, no download."
    )
    parser.add_argument(
        "--cutout", type=float, default=None,
        help="Download a server-side cutout of this width in arcsec (e.g. 157) centred on the "
             "target instead of the whole ~38 MB frame"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed information for each result"
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("         ZTF Archive Interface Test")
    print("=" * 60)
    
    # 1. Initialize
    print("\n[1] Initializing ZTFInterface...")
    ztf = ZTFInterface()
    
    # 2. Check Login
    print("\n[2] Access check...")
    status = ztf.get_cookie_setup()
    print(f"    [OK] {status}")
    print("    Note: public ZTF images are released ~60 days after observation.")

    # 3. Query
    print("\n[3] Querying ZTF Archive...")
    if args.recent:
        print("    Mode: Recent Survey Images")
        print(f"    Lookback: {args.lookback} days | Seeing limit: {args.seeing}\" | Max results: {args.max}")
        results = ztf.query_recent_data(
            lookback_days=args.lookback,
            seeing_limit=args.seeing,
            max_results=args.max
        )
    else:
        print("    Mode: Target Search")
        print(f"    Target: {args.target} | Lookback: {args.lookback} days | Max results: {args.max}")
        results = ztf.query_target_data(
            target_name=args.target,
            lookback_days=args.lookback,
            max_results=args.max
        )
    
    if not results:
        print("    [FAIL] No results found.")
        print("\n    Suggestions:")
        print("    - Try increasing --lookback (default is 365 days)")
        print("    - Try --recent for general survey images")
        print("    - Try a different target (e.g., --target Vesta)")
        return
    
    print(f"    [OK] Found {len(results)} images!")
    
    # 4. Display Results
    print("\n[4] Results:")
    print("-" * 60)
    
    for i, r in enumerate(results):
        field = r.get("field", "?")
        obsjd = r.get("obsjd", "?")
        seeing = r.get("seeing", "?")
        filt = r.get("filtercode", r.get("fid", "?"))
        
        if args.verbose:
            print(f"    [{i}] Field: {field} | JD: {_fmt(obsjd, '.4f')} | Seeing: {_fmt(seeing, '.2f')}\" | Filter: {filt}")
            if "_target_ra_deg" in r:
                print(f"        Target RA/Dec: {_fmt(r['_target_ra_deg'], '.4f')}, {_fmt(r['_target_dec_deg'], '.4f')}")
        else:
            # Compact view
            seeing_str = f"{seeing:.2f}" if isinstance(seeing, float) else str(seeing)
            print(f"    [{i}] Field={field}, Seeing={seeing_str}\", Filter={filt}")
    
    print("-" * 60)
    
    # 5. Download (if requested)
    if args.download:
        indices = [int(x.strip()) for x in args.download.split(",")]
        valid_indices = [i for i in indices if 0 <= i < len(results)]
        
        if not valid_indices:
            print(f"\n[5] [FAIL] Invalid indices: {indices}. Valid range: 0-{len(results)-1}")
            return
            
        print(f"\n[5] Downloading images: {valid_indices}")
        paths = ztf.download_selected_images(results, file_indices=valid_indices,
                                             cutout_arcsec=args.cutout)
        
        if paths:
            print(f"    [OK] Downloaded {len(paths)} file(s):")
            for p in paths:
                print(f"       [DIR] {p}")
        else:
            print("    [FAIL] Download failed or files already exist in data/raw/")
    else:
        print("\n[5] Skipping download (use --download 0,1,2 to download specific images)")
    
    print("\n" + "=" * 60)
    print("Test Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
