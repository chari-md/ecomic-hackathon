#!/usr/bin/env python3
"""
Extract all taxonomies (controlled vocabularies) from TEI JSON files.
Creates a mapping of taxonomy IDs to their allowed enum values and terms.
"""

import json
from pathlib import Path
from typing import Dict, List, Any
from collections import defaultdict


def extract_categories(category_data: Any) -> List[Dict[str, str]]:
    """
    Extract category information from taxonomy data.
    Handles both single category objects and lists of categories.
    """
    categories = []

    # Normalize to list
    if isinstance(category_data, dict):
        category_list = [category_data]
    elif isinstance(category_data, list):
        category_list = category_data
    else:
        return categories

    for cat in category_list:
        if not isinstance(cat, dict):
            continue

        cat_id = cat.get('@xml:id', 'unknown')

        # Extract term from catDesc
        term = ''
        if 'catDesc' in cat:
            cat_desc = cat['catDesc']
            if isinstance(cat_desc, dict) and 'term' in cat_desc:
                term = cat_desc['term']
            elif isinstance(cat_desc, str):
                term = cat_desc

        categories.append({
            'id': cat_id,
            'term': term
        })

    return categories


def extract_taxonomies_from_file(json_path: Path) -> Dict[str, List[Dict[str, str]]]:
    """
    Extract all taxonomies from a single JSON file.
    Returns a dict mapping taxonomy IDs to their categories.
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    taxonomies = {}

    # Navigate to classDecl
    try:
        class_decl = data['TEI']['teiHeader']['encodingDesc']['classDecl']

        # Handle taxonomy - could be single object or list
        taxonomy_data = class_decl.get('taxonomy')
        if not taxonomy_data:
            return taxonomies

        # Normalize to list
        if isinstance(taxonomy_data, dict):
            taxonomy_list = [taxonomy_data]
        elif isinstance(taxonomy_data, list):
            taxonomy_list = taxonomy_data
        else:
            return taxonomies

        # Process each taxonomy
        for taxonomy in taxonomy_list:
            if not isinstance(taxonomy, dict):
                continue

            tax_id = taxonomy.get('@xml:id', 'unknown')

            # Some taxonomies have nested taxonomies
            if 'taxonomy' in taxonomy:
                nested_tax = taxonomy['taxonomy']
                if isinstance(nested_tax, list):
                    for nested in nested_tax:
                        nested_id = nested.get('@xml:id', 'unknown')
                        categories = extract_categories(nested.get('category', []))
                        if categories:
                            taxonomies[nested_id] = categories
                elif isinstance(nested_tax, dict):
                    nested_id = nested_tax.get('@xml:id', 'unknown')
                    categories = extract_categories(nested_tax.get('category', []))
                    if categories:
                        taxonomies[nested_id] = categories

            # Check for direct categories
            if 'category' in taxonomy:
                categories = extract_categories(taxonomy['category'])
                if categories:
                    taxonomies[tax_id] = categories

    except (KeyError, TypeError) as e:
        print(f"Warning: Could not extract taxonomies from {json_path.name}: {e}")

    return taxonomies


def merge_taxonomies(all_taxonomies: Dict[str, Dict[str, List[Dict[str, str]]]]) -> Dict[str, List[Dict[str, str]]]:
    """
    Merge taxonomies from multiple files, ensuring consistency.
    """
    merged = defaultdict(list)
    taxonomy_sources = defaultdict(set)

    for filename, taxonomies in all_taxonomies.items():
        for tax_id, categories in taxonomies.items():
            # Track which files have this taxonomy
            taxonomy_sources[tax_id].add(filename)

            # Add categories if not already present
            existing_ids = {cat['id'] for cat in merged[tax_id]}
            for category in categories:
                if category['id'] not in existing_ids:
                    merged[tax_id].append(category)
                    existing_ids.add(category['id'])

    return dict(merged)


def main():
    """Main entry point."""
    data_dir = Path(__file__).parent / "data"

    if not data_dir.exists():
        print(f"Error: Data directory not found at {data_dir}")
        return

    # Find all val.json files
    json_files = list(data_dir.glob("*/val.json"))

    if not json_files:
        print("No val.json files found")
        return

    print(f"Extracting taxonomies from {len(json_files)} files...\n")

    # Extract from all files
    all_taxonomies = {}
    for json_file in json_files:
        taxonomies = extract_taxonomies_from_file(json_file)
        if taxonomies:
            all_taxonomies[json_file.parent.name] = taxonomies

    # Merge taxonomies
    merged_taxonomies = merge_taxonomies(all_taxonomies)

    # Save to JSON file
    output_file = Path(__file__).parent / "taxonomies.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(merged_taxonomies, f, indent=2, ensure_ascii=False)

    print(f"✓ Saved taxonomies to {output_file}")
    print(f"\nExtracted {len(merged_taxonomies)} taxonomies:")

    # Print summary
    for tax_id in sorted(merged_taxonomies.keys()):
        categories = merged_taxonomies[tax_id]
        print(f"\n  {tax_id}: {len(categories)} categories")
        for cat in categories[:3]:  # Show first 3
            print(f"    - {cat['id']}: {cat['term']}")
        if len(categories) > 3:
            print(f"    ... and {len(categories) - 3} more")

    # Also create a human-readable markdown file
    md_file = Path(__file__).parent / "taxonomies.md"
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# TEI Manuscript Taxonomies\n\n")
        f.write("Controlled vocabularies extracted from manuscript descriptions.\n\n")
        f.write("---\n\n")

        for tax_id in sorted(merged_taxonomies.keys()):
            categories = merged_taxonomies[tax_id]
            f.write(f"## {tax_id}\n\n")
            f.write(f"**{len(categories)} allowed values:**\n\n")

            for cat in categories:
                f.write(f"- `{cat['id']}`: {cat['term']}\n")

            f.write("\n---\n\n")

    print(f"\n✓ Saved human-readable version to {md_file}")


if __name__ == "__main__":
    main()
