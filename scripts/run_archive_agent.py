#!/usr/bin/env python3
"""
Test script for the Archive Agent (Agno-based).

This tests the full agent pipeline with LLM-powered orchestration.

Usage:
    python scripts/run_archive_agent.py
    python scripts/run_archive_agent.py --prompt "Find images near Vesta from the last 60 days"
"""
import argparse

from asteroid_tracker_agent.agents import ArchiveAgent


def main():
    parser = argparse.ArgumentParser(description="Test the Archive Agent")
    parser.add_argument(
        "--prompt", "-p",
        type=str,
        default="Query for recent ZTF images from the last 365 days with seeing under 2.5 arcsec. Show me 5 results.",
        help="Natural language prompt for the agent"
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("         Archive Agent Test")
    print("=" * 60)
    
    # Initialize
    print("\n[1] Initializing Archive Agent...")
    agent = ArchiveAgent()
    print(f"    [OK] Agent initialized with {agent.model_id}")
    
    # Run the agent
    print("\n[2] Sending prompt to agent:")
    print(f"    \"{args.prompt}\"")
    print("\n" + "-" * 60)
    
    agent.print_response(args.prompt, stream=True)
    
    print("-" * 60)
    print("\n" + "=" * 60)
    print("Test Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
