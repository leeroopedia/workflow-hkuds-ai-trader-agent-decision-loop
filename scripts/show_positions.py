#!/usr/bin/env python3
"""
Display the current portfolio positions for an agent.

Usage:
    python scripts/show_positions.py --signature gpt-4o
    python scripts/show_positions.py --signature gpt-4o --log-path ./data/agent_data
    python scripts/show_positions.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--signature", required=True, help="Agent signature/model name")
    parser.add_argument(
        "--log-path",
        default="./data/agent_data",
        help="Base log path (default: ./data/agent_data)",
    )
    args = parser.parse_args()

    position_file = Path(args.log_path) / args.signature / "position" / "position.jsonl"

    if not position_file.exists():
        logger.error("Position file not found: %s", position_file)
        sys.exit(1)

    records = []
    with open(position_file, "r") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    if not records:
        logger.info("No position records found")
        return

    latest = records[-1]
    positions = latest.get("positions", {})

    print(f"\nAgent: {args.signature}")
    print(f"Latest Date: {latest.get('date')}")
    print(f"Total Records: {len(records)}")
    print(f"Last Action: {latest.get('this_action', {}).get('action', 'initial')}")
    print(f"\nPositions:")
    print(f"  {'Symbol':<15} {'Amount':>12}")
    print(f"  {'-' * 15} {'-' * 12}")

    cash = positions.pop("CASH", 0)
    held = {k: v for k, v in positions.items() if v > 0}

    for symbol, amount in sorted(held.items()):
        print(f"  {symbol:<15} {amount:>12}")

    print(f"  {'CASH':<15} {cash:>12.2f}")
    print()


if __name__ == "__main__":
    main()
