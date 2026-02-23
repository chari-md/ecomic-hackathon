import os
from pathlib import Path
import re
import cv2
import numpy as np
from collections import Counter
import json

import gradio as gr
import pandas as pd
from bs4 import BeautifulSoup


# ==========================================
# 1. XML PARSER
# ==========================================

def get_text_safe(element, tag_name, attrs=None):
    if not element: return ""
    found = element.find(tag_name, attrs) if attrs else element.find(tag_name)
    return found.get_text(strip=True) if found else ""

def clean_date(origin_tag):
    if not origin_tag: return ""
    date_tag = origin_tag.find('origDate')
    if not date_tag: return ""
    start = date_tag.get('from') or date_tag.get('notBefore')
    end = date_tag.get('to') or date_tag.get('notAfter')
    if start and end: return f"{start}-{end}"
    text = date_tag.get_text(strip=True)
    if len(text) == 8 and text.isdigit(): return f"{text[:4]}-{text[4:]}"
    return text

def extract_folio_from_cdata(measuregrp):
    if not measuregrp: return ""
    full_text = measuregrp.get_text(strip=True)
    patterns = [r'cc?\.\s*(\d+)', r'carte\s+(\d+)', r'fogli\s+(\d+)', r'(\d+)\s+c\.', r'(\d+)\s+cc\.', r'(\d+)\s+carte']
    for pattern in patterns:
        match = re.search(pattern, full_text, re.IGNORECASE)
        if match: return match.group(1)
    numbers = re.findall(r'\d+', full_text)
    return numbers[0] if numbers else ""

def parse_xml_file(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            soup = BeautifulSoup(f, 'xml')
        
        data = {}
        
        # Dating
        origin = soup.find('origin')
        data['XML_Dating'] = clean_date(origin) or "nd"
        
        # Material
        mat = get_text_safe(soup, 'material') or "nd"
        if mat and "descrizione" in mat.lower():
            mat = mat.replace("descrizione", "").replace("Descrizione", "").strip()
        data['XML_Material'] = mat
        
        # Layout
        layout = soup.find('layoutDesc')
        data['XML_Layout'] = layout.get_text(strip=True) if layout else "nd"
        
        # Decorations / seal notes (fallback to desc type="decorazione")
        deco_notes = [note.get_text(" ", strip=True) for note in soup.find_all('decoNote')]
        if not deco_notes:
            deco_desc = soup.find('desc', {'type': 'decorazione'})
            if deco_desc:
                deco_notes.append(deco_desc.get_text(" ", strip=True))
        data['XML_Decorations'] = "; ".join(deco_notes)[:400] if deco_notes else "nd"
        
        # Authors
        names = []
        standoff = soup.find('standOff')
        if standoff:
            for p in standoff.find_all('person'):
                n = get_text_safe(p, 'name')
                if n: names.append(n)
        if not names:
            for resp in soup.find_all('respStmt'):
                n = get_text_safe(resp, 'name')
                if n: names.append(n)
        data['XML_Authors'] = "; ".join(list(set(names))) if names else "nd"
        
        # Folios
        extent = soup.find('measureGrp', {'type': 'consistenza'})
        if extent:
            # Prefer measure type="corpo" if present
            folio_num = get_text_safe(extent, 'measure', {'type': 'corpo'})
            if not folio_num:
                folio_num = extract_folio_from_cdata(extent)
            data['XML_Folios'] = folio_num if folio_num else "nd"
        else:
            data['XML_Folios'] = "nd"
        
        return data
    except:
        return None


# ==========================================
# 2. CV ANALYSIS FUNCTIONS
# ==========================================

def check_date_feature(folder_path, xml_val):
    """Datazione stile notebook: cerca anni, valuta range GT, restituisce stato e confidenza"""
    txt_dir = os.path.join(folder_path, "transcript")
    found_years = []

    if os.path.exists(txt_dir):
        for f in os.listdir(txt_dir):
            if f.endswith(".txt"):
                try:
                    with open(os.path.join(txt_dir, f), 'r', errors='ignore') as file:
                        content = file.read()
                        # Pattern permissivo: 14xx, 15xx, 16xx, 17xx, 18xx (con o senza word boundary)
                        matches = re.findall(r'(?:^|[^\d])(1[2-8][0-9]{2})(?:[^\d]|$)', content)
                        found_years.extend(matches)
                except:
                    pass

    if found_years:
        year_counts = Counter(found_years)
        most_common_year = year_counts.most_common(1)[0][0]
        confidence = year_counts.most_common(1)[0][1] / max(1, len(found_years))
    else:
        most_common_year = None
        confidence = 0.0

    gt_range = None
    if str(xml_val) != "nd":
        range_years = re.findall(r'\d{4}', str(xml_val))
        if len(range_years) >= 2:
            gt_range = (int(range_years[0]), int(range_years[-1]))
        elif len(range_years) == 1:
            yr = int(range_years[0])
            gt_range = (yr, yr + 100)

    if str(xml_val) == "nd" or not most_common_year:
        status = "ND"
        confidence = 0.0
    elif gt_range:
        year_int = int(most_common_year)
        start, end = gt_range
        year_diff = min(abs(year_int - start), abs(year_int - end))

        if start <= year_int <= end:
            status = "✅ RANGE OK"
            midpoint = (start + end) // 2
            distance_from_mid = abs(year_int - midpoint)
            confidence = min(1.0, confidence * (1 - (distance_from_mid / max(1, (end - start)))))
        elif year_diff < 20:
            status = "✅ VICINO (±20)"
            confidence *= 0.8
        elif year_diff < 50:
            status = "⚠️ RAGIONEVOLE (±50)"
            confidence *= 0.6
        else:
            status = "❌ LONTANO"
            confidence *= 0.3
    else:
        status = "❓ ERRORE"

    confidence = float(max(0.0, min(1.0, confidence)))
    return f"{most_common_year or 'Nessuna'}", status, confidence

def check_layout_feature(folder_path, xml_val):
    """Analyze layout and mise en page averaging up to 3 pages to reduce error"""
    img_dir = os.path.join(folder_path, "images")
    if not os.path.exists(img_dir):
        return "Nessuna immagine", "N/A", 0.0
    
    images = sorted([f for f in os.listdir(img_dir) if f.lower().endswith('.jpg')])
    if not images:
        return "Nessuna immagine", "N/A", 0.0

    # Sample first, middle, last to stabilise columns detection
    sample_idxs = {0, len(images)//2, len(images)-1}
    sample_paths = [os.path.join(img_dir, images[i]) for i in sample_idxs if 0 <= i < len(images)]

    def analyze_single(img_path):
        img = cv2.imread(img_path)
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.medianBlur(gray, 3)
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        h, w = img.shape[:2]
        v_proj = cv2.reduce(thresh, 0, cv2.REDUCE_SUM, dtype=cv2.CV_32S).flatten() / max(h, 1)
        threshold_v = np.max(v_proj) * 0.12  # più permissivo per colonne sottili
        is_column = v_proj > threshold_v

        column_count = 0
        in_column = False
        run_width = 0
        min_run = int(w * 0.04)  # ignora run troppo sottili
        for val in is_column:
            if val:
                run_width += 1
                if not in_column:
                    in_column = True
            else:
                if in_column and run_width >= min_run:
                    column_count += 1
                run_width = 0
                in_column = False
        if in_column and run_width >= min_run:
            column_count += 1

        text_pixels = cv2.countNonZero(thresh)
        text_coverage = text_pixels / (h * w)

        ys, xs = np.nonzero(thresh)
        if len(xs) == 0 or len(ys) == 0:
            return None
        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()
        margin_left = x_min / max(w, 1)
        margin_right = (w - x_max) / max(w, 1)
        margin_top = y_min / max(h, 1)
        margin_bottom = (h - y_max) / max(h, 1)
        avg_margin = np.mean([margin_left, margin_right, margin_top, margin_bottom])

        return column_count, text_coverage, avg_margin

    cols, covs, margins = [], [], []
    for p in sample_paths:
        res = analyze_single(p)
        if res:
            c, cov, mar = res
            cols.append(c)
            covs.append(cov)
            margins.append(mar)

    if not cols:
        return "Testo non rilevato", "N/A", 0.0

    # Aggregate
    col_mode = Counter(cols).most_common(1)[0][0]
    coverage_avg = float(np.mean(covs)) if covs else 0.0
    margin_avg = float(np.mean(margins)) if margins else 0.0

    if col_mode <= 1:
        col_desc = "Colonna unica"
        confidence = 0.82
    elif col_mode == 2:
        col_desc = "Due colonne"
        confidence = 0.90
    else:
        col_desc = f"{col_mode} colonne"
        confidence = 0.78

    if margin_avg > 0.22 or coverage_avg < 0.22:
        margin_desc = "Margini ampi"
    elif coverage_avg > 0.50:
        margin_desc = "Pagina fitta"
    else:
        margin_desc = "Margini regolari"

    layout_type = f"{col_desc}, {margin_desc}, copertura testo ~{int(coverage_avg*100)}%"

    # Check against XML
    pred_lower = layout_type.lower()
    xml_lower = str(xml_val).lower()

    if str(xml_val).lower() == "nd":
        status = "ND"
    elif ("2" in pred_lower and "2" in xml_lower) or ("due" in pred_lower and "due" in xml_lower):
        status = "✅ Coerente"
    elif ("unica" in pred_lower or "single" in pred_lower) and ("unica" in xml_lower or "single" in xml_lower or "una colonna" in xml_lower):
        status = "✅ Coerente"
    elif ("colonne" in pred_lower and "colonne" in xml_lower):
        status = "✅ Coerente"
    else:
        status = "⚠️ Da verificare"

    return layout_type, status, confidence
        
    
    

def check_material_feature(folder_path, xml_val):
    """Analyze material using HSV color analysis"""
    img_dir = os.path.join(folder_path, "images")
    if not os.path.exists(img_dir):
        return "Nessuna immagine", "N/A", 0.0
    
    images = [f for f in os.listdir(img_dir) if f.lower().endswith('.jpg')]
    if not images:
        return "Nessuna immagine", "N/A", 0.0
    
    target = images[len(images)//2]
    
    try:
        img = cv2.imread(os.path.join(img_dir, target))
        if img is None:
            return "Errore", "N/A", 0.0
        
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        sat_mean = float(hsv[:, :, 1].mean())
        val_mean = float(hsv[:, :, 2].mean())
        hue_mean = float(hsv[:, :, 0].mean())

        if sat_mean > 40 and 10 <= hue_mean <= 35:
            material_hint = "Probabile pergamena (tono caldo)"
        elif val_mean > 190 and sat_mean < 35:
            material_hint = "Probabile carta chiara"
        elif val_mean < 120:
            material_hint = "Supporto scuro/alterato"
        else:
            material_hint = "Probabile carta"
        
        confidence = 0.65
        
        xml_lower = str(xml_val).lower()
        if str(xml_val).lower() == "nd":
            status = "ND"
        elif ("carta" in xml_lower and "carta" in material_hint.lower()) or \
             ("pergamena" in xml_lower and "pergamena" in material_hint.lower()):
            status = "✅ In linea"
        else:
            status = "⚠️ Controllare"
        
        return material_hint, status, confidence
        
    except:
        return "Errore", "N/A", 0.0


def check_decorations_feature(folder_path, xml_val):
    """Detect colored decorations (red/blue) hinting rubrication or seals"""
    img_dir = os.path.join(folder_path, "images")
    if not os.path.exists(img_dir):
        return "Nessuna immagine", "N/A", 0.0
    images = [f for f in os.listdir(img_dir) if f.lower().endswith('.jpg')]
    if not images:
        return "Nessuna immagine", "N/A", 0.0

    target = images[len(images)//2]
    try:
        img = cv2.imread(os.path.join(img_dir, target))
        if img is None:
            return "Errore", "N/A", 0.0
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # Red and blue masks to catch rubrication/inks
        red_mask1 = cv2.inRange(hsv, (0, 80, 60), (10, 255, 255))
        red_mask2 = cv2.inRange(hsv, (170, 80, 60), (180, 255, 255))
        blue_mask = cv2.inRange(hsv, (100, 80, 60), (140, 255, 255))
        mask = cv2.bitwise_or(red_mask1, red_mask2)
        mask = cv2.bitwise_or(mask, blue_mask)

        colored_pixels = cv2.countNonZero(mask)
        ratio = colored_pixels / max(1, mask.size)

        if ratio > 0.01:
            desc = "Decorazioni cromatiche evidenti (rosso/blu)"
            confidence = 0.82
        elif ratio > 0.003:
            desc = "Possibili rubriche o iniziali colorate"
            confidence = 0.65
        else:
            desc = "Nessuna decorazione cromatica evidente"
            confidence = 0.45

        xml_lower = str(xml_val).lower()
        deco_keywords = ["decor", "sigill", "rubric", "inizial", "ornament", "camicia"]
        if str(xml_val).lower() == "nd":
            status = "ND"
        elif any(k in xml_lower for k in deco_keywords) and "nessuna" not in desc.lower():
            status = "✅ In linea"
        elif any(k in xml_lower for k in deco_keywords) and "nessuna" in desc.lower():
            status = "❌ Non rilevato"
        elif "nessuna" not in desc.lower():
            status = "⚠️ Nuovo elemento"
        else:
            status = "⚠️ Verificare"

        return desc, status, confidence

    except:
        return "Errore", "N/A", 0.0

def check_authors_feature(folder_path, xml_val):
    """Estrae NOMI/AUTORI dal testo OCR con strategie multiple (pattern, frequenza, nomi storici)"""
    txt_dir = os.path.join(folder_path, "transcript")
    if not os.path.exists(txt_dir):
        return "Nessuno", "N/A", 0.0
    
    full_text = ""
    words_capitalized = []
    
    for f in sorted(os.listdir(txt_dir)):
        if f.endswith(".txt"):
            try:
                with open(os.path.join(txt_dir, f), 'r', errors='ignore') as file:
                    content = file.read()
                    full_text += content + " "
                    words = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', content)
                    words_capitalized.extend(words)
            except: 
                pass
    
    if not full_text:
        return "Nessuno", "N/A", 0.0
    
    found_names = []
    confidence_map = {}
    
    # STRATEGIA 1: Pattern dedicati (scritto da, opera di, ecc.)
    intro_patterns = [
        r'(?:scritto|composit|scritto|fatto|fatto per)\s+(?:da\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
        r'(?:opera di|autore|scrittore)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
        r'(?:dominus|magister|doctor)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
    ]
    
    for pattern in intro_patterns:
        matches = re.findall(pattern, full_text, re.IGNORECASE)
        for match in matches:
            clean_name = match.strip()
            if len(clean_name) > 3 and clean_name not in found_names:
                found_names.append(clean_name)
                confidence_map[clean_name] = 0.85
    
    # STRATEGIA 2: Parole capitalize FREQUENTI (compaiono 2+ volte = probabili nomi)
    cap_counter = Counter(words_capitalized)
    stopwords_caps = {'The', 'And', 'Or', 'In', 'On', 'At', 'De', 'La', 'Le', 'Et', 'Est', 'Qui', 'Que', 'Per', 'Da', 'Di', 'Do', 'A', 'E'}
    
    for word, count in cap_counter.most_common(10):
        if word not in stopwords_caps and len(word) > 3:
            if count >= 2 and word not in found_names:
                found_names.append(word)
                conf = min(0.90, 0.5 + (count * 0.1))
                confidence_map[word] = conf
    
    # STRATEGIA 3: Nomi storici medievali/rinascimentali
    medieval_names = ['Cicero', 'Virgil', 'Ovidius', 'Seneca', 'Livy', 'Salust', 
                      'Horace', 'Lucretius', 'Martial', 'Pliny', 'Quintilian',
                      'Augustine', 'Jerome', 'Gregory', 'Ambrose', 'Boethius',
                      'Alberto', 'Pio', 'Ludovico', 'Isabella', 'Francesco', 'Leonardi']
    
    for historic_name in medieval_names:
        if historic_name.lower() in full_text.lower():
            if historic_name not in found_names:
                found_names.append(historic_name)
                confidence_map[historic_name] = 0.65
    
    if found_names:
        sorted_names = sorted(found_names, key=lambda n: confidence_map.get(n, 0.5), reverse=True)
        top_names = sorted_names[:3]
        avg_confidence = sum(confidence_map.get(n, 0.5) for n in top_names) / len(top_names)
        
        predicted = " | ".join([f"{n} ({confidence_map.get(n, 0.5):.0%})" for n in top_names])
        
        # Check contro XML
        xml_words = set(w.lower() for w in str(xml_val).split() if len(w) > 3)
        pred_words = set(w.lower() for w in " ".join(top_names).split() if len(w) > 3)
        
        if xml_words & pred_words:
            status = "✅ Coerente"
        else:
            status = "❌ Divergente"
    else:
        predicted = "Nessuno"
        avg_confidence = 0.0
        status = "N/A"
    
    return predicted, status, avg_confidence

def check_folios_feature(folder_path, xml_val):
    """Conteggio fogli stile notebook: distingue full page/detail/blank/folder e divide per 2"""
    img_dir = os.path.join(folder_path, "images")
    if not os.path.exists(img_dir):
        return "No Img", "N/A", 0.0

    image_files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith('.jpg')])
    if not image_files:
        return "No Img", "N/A", 0.0

    def analyze_image_content(img_path):
        try:
            img = cv2.imread(img_path)
            if img is None:
                return "ERROR", 0.0, 0.0
            h, w = img.shape[:2]
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

            avg_s = hsv[:, :, 1].mean()
            if avg_s > 50:
                return "FOLDER", 0.0, 0.95

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            total_pixels = h * w
            text_pixels = cv2.countNonZero(thresh)
            text_coverage = text_pixels / total_pixels

            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            significant_blobs = [c for c in contours if cv2.contourArea(c) > (total_pixels * 0.001)]

            if text_coverage < 0.01:
                return "BLANK", text_coverage, 0.95
            elif len(significant_blobs) <= 2 and text_coverage < 0.04:
                return "DETAIL", text_coverage, 0.85
            elif 0.04 <= text_coverage <= 0.60:
                return "FULL_PAGE", text_coverage, min(0.95, 0.6 + (len(significant_blobs) * 0.05))
            else:
                return "FULL_PAGE", text_coverage, 0.90
        except:
            return "ERROR", 0.0, 0.0

    full_pages = details = blanks = folders = 0
    page_confidences = []

    for img_file in image_files:
        img_path = os.path.join(img_dir, img_file)
        img_type, coverage, conf = analyze_image_content(img_path)
        if img_type == "FULL_PAGE":
            full_pages += 1
            page_confidences.append(conf)
        elif img_type == "DETAIL":
            details += 1
        elif img_type == "BLANK":
            blanks += 1
        elif img_type == "FOLDER":
            folders += 1

    estimated_folios = max(1, full_pages // 2)

    if page_confidences:
        avg_confidence = sum(page_confidences) / len(page_confidences)
    else:
        avg_confidence = 0.5
    if details > 0 or folders > 0:
        avg_confidence = min(1.0, avg_confidence + 0.15)

    result_str = f"{estimated_folios} fogli [{len(image_files)} img: {full_pages} full + {details} detail + {blanks} blank + {folders} folder] (÷2)"

    try:
        xml_num = 0
        if str(xml_val).isdigit():
            xml_num = int(xml_val)
        else:
            found = re.findall(r'\d+', str(xml_val))
            if found:
                xml_num = int(found[0])

        diff = abs(estimated_folios - xml_num)
        if str(xml_val) == "nd":
            status = "ND"
        elif xml_num == 0:
            status = "❓ Errore"
        elif diff == 0:
            status = "✅ Perfetto"
        elif diff <= 2:
            status = "✅ Vicino (±2)"
        elif diff <= 5:
            status = "⚠️ Ragionevole (±5)"
        else:
            status = "❌ Divergente"
    except:
        status = "❓ Errore"

    return result_str, status, float(avg_confidence)


def generate_corrected_xml(original_xml_path, corrections, ai_data):
    """Genera XML corretto integrando le correzioni approvate (dove XML era 'nd')"""
    try:
        with open(original_xml_path, 'r', encoding='utf-8') as f:
            soup = BeautifulSoup(f, 'xml')
        
        # Aggiorna Dating se accettato
        if corrections.get("Datazione"):
            origin = soup.find('origin')
            if origin:
                origDate = origin.find('origDate')
                if origDate:
                    origDate.string = ai_data.get("Datazione", "")
        
        # Aggiorna Layout se accettato
        if corrections.get("Mise en page / Layout"):
            layout = soup.find('layoutDesc')
            if layout:
                layout.string = ai_data.get("Mise en page / Layout", "")
        
        # Aggiorna Material se accettato
        if corrections.get("Materiale"):
            material = soup.find('material')
            if material:
                material.string = ai_data.get("Materiale", "")
        
        # Aggiorna Autori se accettato
        if corrections.get("Autori"):
            standoff = soup.find('standOff')
            if standoff:
                authors_text = ai_data.get("Autori", "")
                standoff.string = authors_text
        
        # Salva XML corretto
        output_path = original_xml_path.replace('.xml', '_CORRECTED.xml')
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(soup.prettify())
        
        return output_path
    except Exception as e:
        print(f"Errore nella generazione XML: {e}")
        return None


def process_folder(folder_path, corrections_json=""):
    """Main processing function with optional corrections"""
    if not folder_path or not os.path.exists(folder_path):
        return pd.DataFrame({"Error": ["Invalid folder path"]})
    
    folder = Path(folder_path)
    xml_files = list(folder.glob("*.xml"))
    
    if not xml_files:
        return pd.DataFrame({"Error": ["No XML file found"]})
    
    xml_file_path = str(xml_files[0])
    xml_data = parse_xml_file(xml_file_path) or {}
    
    # Perform CV analysis
    results = []
    
    date_ai, date_check, date_conf = check_date_feature(folder_path, xml_data.get("XML_Dating", "nd"))
    layout_ai, layout_check, layout_conf = check_layout_feature(folder_path, xml_data.get("XML_Layout", "nd"))
    material_ai, material_check, material_conf = check_material_feature(folder_path, xml_data.get("XML_Material", "nd"))
    decorations_ai, decorations_check, decorations_conf = check_decorations_feature(folder_path, xml_data.get("XML_Decorations", "nd"))
    authors_ai, authors_check, authors_conf = check_authors_feature(folder_path, xml_data.get("XML_Authors", "nd"))
    folios_ai, folios_check, folios_conf = check_folios_feature(folder_path, xml_data.get("XML_Folios", "nd"))
    
    # Store AI data for potential corrections
    ai_data = {
        "Datazione": date_ai,
        "Mise en page / Layout": layout_ai,
        "Materiale": material_ai,
        "Decorazioni": decorations_ai,
        "Autori": authors_ai,
        "Numero di carte": folios_ai
    }
    
    results.append({
        "Caratteristica": "Datazione",
        "Valore XML": xml_data.get("XML_Dating", "nd"),
        "Stima CV": date_ai,
        "Esito": date_check,
        "Confidenza": f"{date_conf:.0%}",
        "Accetta": False
    })
    
    results.append({
        "Caratteristica": "Mise en page / Layout",
        "Valore XML": xml_data.get("XML_Layout", "nd"),
        "Stima CV": layout_ai,
        "Esito": layout_check,
        "Confidenza": f"{layout_conf:.0%}",
        "Accetta": False
    })
    
    results.append({
        "Caratteristica": "Materiale",
        "Valore XML": xml_data.get("XML_Material", "nd"),
        "Stima CV": material_ai,
        "Esito": material_check,
        "Confidenza": f"{material_conf:.0%}",
        "Accetta": False
    })
    
    results.append({
        "Caratteristica": "Decorazioni",
        "Valore XML": xml_data.get("XML_Decorations", "nd"),
        "Stima CV": decorations_ai,
        "Esito": decorations_check,
        "Confidenza": f"{decorations_conf:.0%}",
        "Accetta": False
    })
    
    results.append({
        "Caratteristica": "Autori",
        "Valore XML": xml_data.get("XML_Authors", "nd"),
        "Stima CV": authors_ai,
        "Esito": authors_check,
        "Confidenza": f"{authors_conf:.0%}",
        "Accetta": False
    })
    
    results.append({
        "Caratteristica": "Numero di carte",
        "Valore XML": xml_data.get("XML_Folios", "nd"),
        "Stima CV": folios_ai,
        "Esito": folios_check,
        "Confidenza": f"{folios_conf:.0%}",
        "Accetta": False
    })
    
    df = pd.DataFrame(results)
    
    # Se ci sono correzioni approvate, genera XML corretto
    if corrections_json and isinstance(corrections_json, str) and corrections_json.strip():
        try:
            import json
            corrections = json.loads(corrections_json)
            generate_corrected_xml(xml_file_path, corrections, ai_data)
            df["Info"] = "XML corretto salvato come *_CORRECTED.xml"
        except:
            pass
    
    # Store AI data globally for XML generation
    global _last_ai_data
    _last_ai_data = ai_data
    
    return df


# Global storage for AI data from last analysis
_last_ai_data = {}


def generate_corrected_xml_from_table(folder_path, table_data):
    """Handler per generare XML corretto leggendo le checkbox dalla tabella Gradio"""
    try:
        folder = Path(folder_path)
        if not folder.exists() or not folder.is_dir():
            return "❌ Cartella non trovata"
        
        xml_files = list(folder.glob("*.xml"))
        if not xml_files:
            return "❌ File XML non trovato"
        
        xml_path = str(xml_files[0])
        
        # Converti table_data (Dataframe) in correzioni
        if table_data is None or len(table_data) == 0:
            return "❌ Nessun dato nella tabella"
        
        # Estrai le righe dove Accetta=True
        corrections = {}
        for row in table_data.values:
            if len(row) >= 6 and row[5] == True:  # Colonna "Accetta" è l'indice 5
                feature_name = row[0]  # Colonna "Caratteristica"
                corrections[feature_name] = True
        
        if not corrections:
            return "⚠️ Nessuna correzione selezionata. Spunta almeno una casella 'Accetta'."
        
        # Usa i dati AI memorizzati dall'ultima analisi
        output_file = generate_corrected_xml(xml_path, corrections, _last_ai_data)
        return f"✅ XML corretto generato: {Path(output_file).name}\n🔍 Correzioni applicate: {', '.join(corrections.keys())}" if output_file else "❌ Errore nella generazione"
    
    except Exception as e:
        return f"❌ Errore: {str(e)}"


# ==========================================
# GRADIO INTERFACE
# ==========================================

custom_theme = gr.themes.Base(
    primary_hue=gr.themes.Color("#D784E3", "#D784E3", "#D784E3", "#D784E3", "#D784E3", "#D784E3", "#D784E3", "#D784E3", "#D784E3", "#D784E3", "#D784E3"),
).set(
    body_background_fill="#492E4B",
    block_background_fill="#492E4B",
    button_primary_background_fill="#D784E3",
    button_primary_background_fill_hover="#E89FF0",
)

with gr.Blocks() as demo:
    gr.Markdown("# 📜 Validatore XML vs CV per manoscritti")
    gr.Markdown("Confronta i dati XML con l'estrazione locale via Computer Vision (offline, nessuna API)")
    
    with gr.Row():
        with gr.Column(scale=4):
            folder_path = gr.Textbox(
                label="Percorso cartella",
                placeholder="es. c:\\Users\\dilet\\Desktop\\hackaton_v1\\Modena_LettereAntiche.II.9",
                lines=1,
            )
        with gr.Column(scale=1):
            submit_button = gr.Button("Analizza", variant="primary", size="lg")
    
    results_table = gr.Dataframe(
        label="Confronto XML vs CV (spunta Accetta per le correzioni desiderate)",
        interactive=True,
        wrap=True,
        datatype=["str", "str", "str", "str", "str", "bool"],
        column_widths=["15%", "20%", "25%", "15%", "10%", "15%"],
    )
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 📝 Genera XML Corretto")
            gr.Markdown("Spunta le caselle 'Accetta' nella tabella sopra, poi clicca il pulsante per generare l'XML corretto.")
        generate_button = gr.Button("Genera XML Corretto con le correzioni selezionate", variant="primary", size="lg")
    
    output_message = gr.Textbox(
        label="Risultato",
        interactive=False,
    )
    
    submit_button.click(
        fn=lambda fp: process_folder(fp, ""),
        inputs=[folder_path],
        outputs=results_table,
    )
    
    generate_button.click(
        fn=lambda fp, table: generate_corrected_xml_from_table(fp, table),
        inputs=[folder_path, results_table],
        outputs=output_message,
    )

if __name__ == "__main__":
    demo.launch(
        theme=custom_theme,
        css="footer {display: none !important;}",
        footer_links=[],
    )
