#!/usr/bin/env python3
"""
Build a page-level dataset linking images, transcripts, and manuscript metadata.
Creates a structured dataset for ML training.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional
import re


def extract_page_number(filename: str) -> Optional[int]:
    """Extract page number from filename like '001_name.jpg'."""
    match = re.match(r'^(\d+)_', filename)
    return int(match.group(1)) if match else None


def build_manuscript_page_dataset(manuscript_dir: Path, manuscript_metadata: Dict) -> List[Dict]:
    """
    Build a dataset of pages for a single manuscript.

    Returns a list of page records, each containing:
    - Page number and folio reference
    - Path to image
    - Path to transcript (if available)
    - Inherited manuscript-level metadata
    """

    pages = []

    images_dir = manuscript_dir / "images"
    transcripts_dir = manuscript_dir / "transcripts"

    if not images_dir.exists():
        return pages

    # Get all image files
    image_files = sorted(images_dir.glob("*.jpg"))

    for image_path in image_files:
        page_num = extract_page_number(image_path.name)
        if page_num is None:
            continue

        # Look for corresponding transcript
        transcript_pattern = f"{image_path.stem}.txt"
        transcript_path = transcripts_dir / transcript_pattern
        has_transcript = transcript_path.exists()

        # Build page record
        page_record = {
            # Page identification
            'page_number': page_num,
            'manuscript_id': manuscript_metadata.get('manuscript_id'),
            'source_manuscript': manuscript_dir.name,

            # File paths (relative to data directory)
            'image_path': str(image_path.relative_to(manuscript_dir.parent.parent)),
            'transcript_path': str(transcript_path.relative_to(manuscript_dir.parent.parent)) if has_transcript else None,
            'has_transcript': has_transcript,

            # Inherited manuscript-level features
            'material': manuscript_metadata.get('physical', {}).get('material'),
            'century': manuscript_metadata.get('dating', {}).get('century'),
            'date_from': manuscript_metadata.get('dating', {}).get('date_from'),
            'date_to': manuscript_metadata.get('dating', {}).get('date_to'),
            'region': manuscript_metadata.get('origin', {}).get('region'),
            'settlement': manuscript_metadata.get('origin', {}).get('settlement'),
            'script_description': manuscript_metadata.get('script', {}).get('script_description'),
            'is_palimpsest': manuscript_metadata.get('special', {}).get('is_palimpsest'),

            # Page-level features (to be labeled)
            'labels': {
                # These can be manually labeled or predicted
                'has_decoration': None,
                'has_illumination': None,
                'has_musical_notation': None,
                'has_marginalia': None,
                'readability_score': None,
                'damage_level': None,
            }
        }

        pages.append(page_record)

    return pages


def build_complete_dataset(data_dir: Path) -> Dict:
    """Build a complete page-level dataset from all manuscripts."""

    # Load manuscript-level features
    ml_features_file = data_dir.parent / "ml_features.json"
    if not ml_features_file.exists():
        print("Error: ml_features.json not found. Run extract_ml_features.py first.")
        return {}

    with open(ml_features_file, 'r') as f:
        manuscripts_metadata = json.load(f)

    # Create mapping by source_file
    metadata_map = {m['source_file']: m for m in manuscripts_metadata}

    # Build page dataset
    all_pages = []
    manuscript_stats = {}

    for manuscript_dir in sorted(data_dir.iterdir()):
        if not manuscript_dir.is_dir():
            continue

        manuscript_name = manuscript_dir.name
        metadata = metadata_map.get(manuscript_name, {})

        pages = build_manuscript_page_dataset(manuscript_dir, metadata)

        all_pages.extend(pages)

        manuscript_stats[manuscript_name] = {
            'total_pages': len(pages),
            'pages_with_transcripts': sum(1 for p in pages if p['has_transcript']),
            'pages_without_transcripts': sum(1 for p in pages if not p['has_transcript']),
        }

    dataset = {
        'metadata': {
            'total_manuscripts': len(manuscript_stats),
            'total_pages': len(all_pages),
            'total_transcripts': sum(1 for p in all_pages if p['has_transcript']),
            'manuscripts': manuscript_stats,
        },
        'pages': all_pages
    }

    return dataset


def main():
    """Main entry point."""
    data_dir = Path(__file__).parent / "data"

    if not data_dir.exists():
        print(f"Error: Data directory not found at {data_dir}")
        return

    print("Building page-level dataset...\n")

    dataset = build_complete_dataset(data_dir)

    if not dataset:
        return

    # Save dataset
    output_file = Path(__file__).parent / "page_dataset.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print(f"✓ Saved page dataset to {output_file}\n")

    # Print summary
    meta = dataset['metadata']
    print("=" * 80)
    print("PAGE DATASET SUMMARY")
    print("=" * 80)
    print(f"\nTotal manuscripts: {meta['total_manuscripts']}")
    print(f"Total pages: {meta['total_pages']}")
    print(f"Pages with transcripts: {meta['total_transcripts']} ({meta['total_transcripts']/meta['total_pages']*100:.1f}%)")
    print(f"Pages without transcripts: {meta['total_pages'] - meta['total_transcripts']} ({(1-meta['total_transcripts']/meta['total_pages'])*100:.1f}%)")

    print("\n" + "=" * 80)
    print("PER-MANUSCRIPT BREAKDOWN")
    print("=" * 80)

    for ms_name, stats in meta['manuscripts'].items():
        print(f"\n{ms_name}:")
        print(f"  Total pages: {stats['total_pages']}")
        print(f"  With transcripts: {stats['pages_with_transcripts']}")
        print(f"  Without transcripts: {stats['pages_without_transcripts']}")

    # Show sample page record
    print("\n" + "=" * 80)
    print("SAMPLE PAGE RECORD")
    print("=" * 80)
    if dataset['pages']:
        print(json.dumps(dataset['pages'][0], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
