#!/usr/bin/env python3
"""
Analyze and compare the structure of all val.json files.
Reports on common fields, unique fields, and structural differences.
"""

import json
from pathlib import Path
from collections import defaultdict
from typing import Any, Set


def get_all_keys(obj: Any, prefix: str = "") -> Set[str]:
    """
    Recursively extract all key paths from a nested dictionary or list.

    Args:
        obj: The object to extract keys from (dict, list, or primitive)
        prefix: Current key path prefix

    Returns:
        Set of all key paths in dotted notation
    """
    keys = set()

    if isinstance(obj, dict):
        for key, value in obj.items():
            current_path = f"{prefix}.{key}" if prefix else key
            keys.add(current_path)
            keys.update(get_all_keys(value, current_path))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            # Use [*] to indicate it's a list element
            current_path = f"{prefix}[*]" if prefix else "[*]"
            keys.update(get_all_keys(item, current_path))

    return keys


def analyze_json_files(data_dir: Path) -> None:
    """Analyze all JSON files and compare their structures."""

    # Find all val.json files
    json_files = list(data_dir.glob("*/val.json"))

    if not json_files:
        print("No val.json files found")
        return

    print(f"Analyzing {len(json_files)} JSON files...\n")

    # Store structure for each file
    file_structures = {}

    for json_file in json_files:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        keys = get_all_keys(data)
        file_structures[json_file.parent.name] = keys

    # Find common and unique keys
    all_keys = set()
    for keys in file_structures.values():
        all_keys.update(keys)

    # Count occurrences of each key
    key_counts = defaultdict(int)
    for keys in file_structures.values():
        for key in keys:
            key_counts[key] += 1

    # Separate keys by frequency
    common_keys = {k for k, count in key_counts.items() if count == len(json_files)}
    partial_keys = {k: count for k, count in key_counts.items() if count < len(json_files)}

    # Print results
    print("=" * 80)
    print(f"STRUCTURE ANALYSIS")
    print("=" * 80)
    print(f"\nTotal unique field paths: {len(all_keys)}")
    print(f"Fields present in ALL files: {len(common_keys)}")
    print(f"Fields present in SOME files: {len(partial_keys)}")

    if partial_keys:
        print("\n" + "=" * 80)
        print("FIELDS NOT IN ALL FILES (showing count):")
        print("=" * 80)
        for key in sorted(partial_keys.keys()):
            count = partial_keys[key]
            print(f"  [{count}/{len(json_files)}] {key}")

    # Show which files have which unique structures
    print("\n" + "=" * 80)
    print("PER-FILE ANALYSIS:")
    print("=" * 80)

    for filename in sorted(file_structures.keys()):
        keys = file_structures[filename]
        unique_to_this = keys - common_keys
        missing_from_this = common_keys - keys

        print(f"\n{filename}:")
        print(f"  Total fields: {len(keys)}")
        if unique_to_this:
            print(f"  Unique fields (not in all): {len(unique_to_this)}")
        if missing_from_this:
            print(f"  Missing common fields: {len(missing_from_this)}")

    # Check if all files have identical structure
    print("\n" + "=" * 80)
    first_structure = next(iter(file_structures.values()))
    all_identical = all(keys == first_structure for keys in file_structures.values())

    if all_identical:
        print("✓ ALL FILES HAVE IDENTICAL STRUCTURE")
    else:
        print("✗ FILES HAVE DIFFERENT STRUCTURES")
        print("\nDifferences detected - see details above")
    print("=" * 80)


def main():
    """Main entry point."""
    data_dir = Path(__file__).parent / "data"

    if not data_dir.exists():
        print(f"Error: Data directory not found at {data_dir}")
        return

    analyze_json_files(data_dir)


if __name__ == "__main__":
    main()
