#!/usr/bin/env python3
"""
Convert TEI XML files to JSON format.
Processes all val.xml files in the data directory and creates val.json files.
"""

import json
import xmltodict
from pathlib import Path


def convert_xml_to_json(xml_path: Path) -> None:
    """
    Convert a single XML file to JSON format.

    Args:
        xml_path: Path to the XML file to convert
    """
    print(f"Converting {xml_path}...")

    # Read XML file
    with open(xml_path, 'r', encoding='utf-8') as f:
        xml_content = f.read()

    # Convert XML to dictionary
    data_dict = xmltodict.parse(xml_content)

    # Create JSON file path (same name, different extension)
    json_path = xml_path.with_suffix('.json')

    # Write JSON file
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data_dict, f, indent=2, ensure_ascii=False)

    print(f"  ✓ Created {json_path}")


def main():
    """Find and convert all val.xml files in the data directory."""
    # Get the data directory
    data_dir = Path(__file__).parent / "data"

    if not data_dir.exists():
        print(f"Error: Data directory not found at {data_dir}")
        return

    # Find all val.xml files
    xml_files = list(data_dir.glob("*/val.xml"))

    if not xml_files:
        print("No val.xml files found in data directory")
        return

    print(f"Found {len(xml_files)} XML file(s) to convert\n")

    # Convert each file
    for xml_file in xml_files:
        try:
            convert_xml_to_json(xml_file)
        except Exception as e:
            print(f"  ✗ Error converting {xml_file}: {e}")

    print(f"\nConversion complete!")


if __name__ == "__main__":
    main()
