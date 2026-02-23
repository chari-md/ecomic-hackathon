#!/usr/bin/env python3
"""
Extract machine learning features from TEI JSON files.
These are fields that could potentially be predicted from images and transcripts.
"""

import json
from pathlib import Path
from typing import Dict, List, Any, Optional
from collections import defaultdict


def safe_get(data: Dict, path: str, default: Any = None) -> Any:
    """Safely navigate nested dictionaries using dot notation."""
    keys = path.split('.')
    current = data
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return default
    return current


def extract_features_from_manuscript(data: Dict) -> Dict[str, Any]:
    """
    Extract ML-trainable features from a manuscript JSON.

    Categories:
    1. Physical characteristics (predictable from images)
    2. Script/writing characteristics (predictable from images + transcripts)
    3. Content characteristics (predictable from transcripts)
    4. Dating/origin (predictable from both)
    """

    ms_desc = safe_get(data, 'TEI.teiHeader.fileDesc.sourceDesc.msDesc', {})

    features = {
        'manuscript_id': safe_get(ms_desc, '@xml:id'),

        # === PHYSICAL FEATURES (from images) ===
        'physical': {
            # Material
            'material': None,  # membranaceo, cartaceo, misto, papiraceo
            'material_description': None,

            # Support type
            'support_type': None,  # fascicoli-legati, frammento

            # Dimensions
            'height_mm': None,
            'width_mm': None,

            # Extent/composition
            'folio_count': None,
            'guard_leaves_initial': None,
            'guard_leaves_final': None,

            # Conservation state
            'conservation_state': None,  # pessimo, cattivo, discreto, buono, ottimo
            'has_restoration': False,
            'needs_restoration': False,

            # Binding
            'binding_material': None,  # pergamena, pelle, carta, tessuto
            'binding_date_from': None,
            'binding_date_to': None,
        },

        # === SCRIPT/WRITING FEATURES (from images + transcripts) ===
        'script': {
            # Script type and description
            'script_description': None,  # e.g., "umanistica corsiva", "gotica"
            'number_of_hands': None,  # "una sola mano", "più mani"

            # Ink
            'ink_description': None,

            # Layout
            'layout_type': None,  # "a piena pagina", "a due colonne"
            'ruling_type': None,  # "a piombo", "a inchiostro"
            'lines_per_page': None,

            # Text direction/organization
            'catchwords': None,  # "verticali", "orizzontali"
        },

        # === DECORATION FEATURES (from images) ===
        'decoration': {
            'has_decoration': False,
            'has_illumination': False,
            'has_musical_notation': False,

            # Initial types
            'has_simple_initials': False,
            'has_filigree_initials': False,
            'has_ornate_initials': False,

            # Colors present
            'colors_used': [],  # oro, rosso, blu, verde, etc.

            # Other decorative elements
            'has_rubrication': False,
            'has_illustrations': False,
        },

        # === DATING FEATURES (from paleographic analysis) ===
        'dating': {
            'date_type': None,  # espressa, desumibile, stimata
            'date_from': None,
            'date_to': None,
            'century': None,
            'dating_evidence': None,  # internal, external, conjecture
        },

        # === CONTENT FEATURES (from transcripts) ===
        'content': {
            'text_language': None,  # latino, volgare, etc.
            'text_type': None,  # letterario, giuridico, liturgico, etc.
            'is_autograph': False,

            # Author/work identification
            'has_identified_author': False,
            'has_identified_work': False,

            # Text structure
            'number_of_items': 0,  # number of texts in the manuscript
        },

        # === ORIGIN (geographic/institutional) ===
        'origin': {
            'region': None,
            'country': None,
            'settlement': None,
            'institution': None,
        },

        # === SPECIAL FEATURES ===
        'special': {
            'is_palimpsest': False,
            'is_fragment': False,
            'has_printed_parts': False,
            'is_composite': False,
        }
    }

    # Extract physical features
    phys_desc = safe_get(ms_desc, 'physDesc', {})

    # Material
    support = safe_get(phys_desc, 'objectDesc.supportDesc.support', {})
    material = safe_get(support, 'material', {})
    if isinstance(material, dict):
        mat_ref = safe_get(material, '@ref', '')
        if mat_ref:
            features['physical']['material'] = mat_ref.replace('#', '')

    # Support type
    obj_type = safe_get(support, 'objectType', {})
    if isinstance(obj_type, list):
        obj_type = obj_type[0] if obj_type else {}
    if isinstance(obj_type, dict):
        features['physical']['support_type'] = safe_get(obj_type, '@ref', '').replace('#', '')

    # Dimensions
    extent = safe_get(phys_desc, 'objectDesc.supportDesc.extent', {})
    measures = safe_get(extent, 'measureGrp', [])
    if isinstance(measures, list):
        for measure_grp in measures:
            if safe_get(measure_grp, '@type') == 'dimensioni':
                measure_list = safe_get(measure_grp, 'measure', [])
                if isinstance(measure_list, list):
                    for m in measure_list:
                        if safe_get(m, '@type') == 'altezza':
                            features['physical']['height_mm'] = safe_get(m, '@quantity')
                        elif safe_get(m, '@type') == 'base':
                            features['physical']['width_mm'] = safe_get(m, '@quantity')
            elif safe_get(measure_grp, '@type') == 'consistenza':
                measure_list = safe_get(measure_grp, 'measure', [])
                if isinstance(measure_list, list):
                    for m in measure_list:
                        if safe_get(m, '@type') == 'corpo':
                            features['physical']['folio_count'] = safe_get(m, '@quantity')

    # Conservation
    condition = safe_get(phys_desc, 'objectDesc.supportDesc.condition', {})
    states = safe_get(condition, 'state', [])
    if not isinstance(states, list):
        states = [states]
    for state in states:
        if safe_get(state, '@type') == 'restauro':
            ref = safe_get(state, '@ref', '')
            if 'intervrest' in ref:
                features['physical']['has_restoration'] = True

    # Conservation state description
    cons_desc = safe_get(condition, 'desc')
    if isinstance(cons_desc, dict):
        cons_desc = safe_get(cons_desc, '#text')
    features['physical']['conservation_state'] = cons_desc

    # Binding
    binding = safe_get(phys_desc, 'bindingDesc.binding', {})
    if isinstance(binding, list):
        binding = binding[0] if binding else {}

    # Binding material from decoNote
    deco_notes = safe_get(binding, 'decoNote', [])
    if not isinstance(deco_notes, list):
        deco_notes = [deco_notes]
    for note in deco_notes:
        if safe_get(note, '@type') == 'coperta':
            mat = safe_get(note, 'material', {})
            # Would need to extract from function attribute

    # Script features
    hand_desc = safe_get(phys_desc, 'handDesc.summary', {})
    script_desc = safe_get(hand_desc, 'desc', [])
    if isinstance(script_desc, list):
        for desc in script_desc:
            if safe_get(desc, '@type') == 'paleografico-codicologico':
                if safe_get(desc, '@subtype') == 'scrittura-mani':
                    features['script']['script_description'] = safe_get(desc, '#text')

    # Layout
    layout = safe_get(phys_desc, 'layoutDesc.layout', {})
    layout_descs = safe_get(layout, 'desc', [])
    if not isinstance(layout_descs, list):
        layout_descs = [layout_descs]
    for desc in layout_descs:
        if safe_get(desc, '@subtype') == 'righe':
            features['script']['lines_per_page'] = safe_get(desc, '#text')
        elif safe_get(desc, '@subtype') == 'disposizione-testo':
            features['script']['layout_type'] = safe_get(desc, '#text')

    # Dating
    origin = safe_get(ms_desc, 'history.origin', {})
    orig_date = safe_get(origin, 'origDate', {})
    features['dating']['date_type'] = safe_get(orig_date, '@type')
    features['dating']['dating_evidence'] = safe_get(orig_date, '@evidence')
    features['dating']['date_from'] = safe_get(orig_date, '@from')
    features['dating']['date_to'] = safe_get(orig_date, '@to')

    # Calculate century
    if features['dating']['date_from']:
        try:
            year = int(features['dating']['date_from'])
            features['dating']['century'] = (year // 100) + 1
        except:
            pass

    # Content features
    ms_contents = safe_get(ms_desc, 'msContents', {})
    ms_items = safe_get(ms_contents, 'msItem', [])
    if not isinstance(ms_items, list):
        ms_items = [ms_items] if ms_items else []

    features['content']['number_of_items'] = len(ms_items)

    # Check for authors/works
    for item in ms_items:
        resp_stmts = safe_get(item, 'respStmt', [])
        if not isinstance(resp_stmts, list):
            resp_stmts = [resp_stmts] if resp_stmts else []

        for resp in resp_stmts:
            resp_ref = safe_get(resp, 'resp.@ref', '')
            if 'autore' in resp_ref:
                name_ref = safe_get(resp, 'name.@ref', '')
                if name_ref:
                    features['content']['has_identified_author'] = True

    # Geographic origin
    ms_id = safe_get(ms_desc, 'msIdentifier', {})
    features['origin']['country'] = safe_get(ms_id, 'country.#text')
    features['origin']['region'] = safe_get(ms_id, 'region.#text')
    features['origin']['settlement'] = safe_get(ms_id, 'settlement.#text')
    features['origin']['institution'] = safe_get(ms_id, 'institution.#text')

    # Special features
    # Palimpsest
    palimpsest_ref = safe_get(support, 'objectType', [])
    if isinstance(palimpsest_ref, list):
        for obj in palimpsest_ref:
            if isinstance(obj, dict) and 'palinsesto' in str(safe_get(obj, '@ref', '')):
                features['special']['is_palimpsest'] = True

    return features


def analyze_all_manuscripts(data_dir: Path) -> None:
    """Extract features from all manuscripts and save to JSON."""

    json_files = list(data_dir.glob("*/val.json"))

    if not json_files:
        print("No val.json files found")
        return

    print(f"Extracting ML features from {len(json_files)} manuscripts...\n")

    all_features = []
    feature_coverage = defaultdict(int)

    for json_file in json_files:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        features = extract_features_from_manuscript(data)
        features['source_file'] = json_file.parent.name
        all_features.append(features)

        # Track which features are populated
        def count_populated(obj, prefix=''):
            for key, value in obj.items():
                full_key = f"{prefix}.{key}" if prefix else key
                if isinstance(value, dict):
                    count_populated(value, full_key)
                elif isinstance(value, list):
                    if value:
                        feature_coverage[full_key] += 1
                elif value is not None and value != '' and value != False:
                    feature_coverage[full_key] += 1

        count_populated(features)

    # Save features
    output_file = Path(__file__).parent / "ml_features.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_features, f, indent=2, ensure_ascii=False)

    print(f"✓ Saved ML features to {output_file}\n")

    # Print coverage report
    print("=" * 80)
    print("FEATURE COVERAGE REPORT")
    print("=" * 80)
    print(f"\nTotal manuscripts: {len(all_features)}\n")

    # Group by category
    categories = defaultdict(list)
    for key, count in feature_coverage.items():
        if '.' in key:
            cat = key.split('.')[0]
            categories[cat].append((key, count))

    for category in sorted(categories.keys()):
        features_list = sorted(categories[category], key=lambda x: x[1], reverse=True)
        print(f"\n{category.upper()}:")
        for feature, count in features_list:
            percentage = (count / len(all_features)) * 100
            print(f"  [{count}/{len(all_features)}] {percentage:5.1f}%  {feature}")


def main():
    """Main entry point."""
    data_dir = Path(__file__).parent / "data"

    if not data_dir.exists():
        print(f"Error: Data directory not found at {data_dir}")
        return

    analyze_all_manuscripts(data_dir)


if __name__ == "__main__":
    main()
