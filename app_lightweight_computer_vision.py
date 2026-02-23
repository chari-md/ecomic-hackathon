# app_cv.py
import os
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

# Global storage for AI data from last analysis
_last_ai_data = {}
_last_xml_file = None

# ==========================================
# 1. XML PARSER HELPERS
# ==========================================


def get_text_safe(element, tag_name, attrs=None):
    if not element:
        return ""
    found = element.find(tag_name, attrs) if attrs else element.find(tag_name)
    return found.get_text(strip=True) if found else ""


def clean_date(origin_tag):
    if not origin_tag:
        return ""
    date_tag = origin_tag.find("origDate")
    if not date_tag:
        return ""
    start = date_tag.get("from") or date_tag.get("notBefore")
    end = date_tag.get("to") or date_tag.get("notAfter")
    if start and end:
        return f"{start}-{end}"
    text = date_tag.get_text(strip=True)
    if len(text) == 8 and text.isdigit():
        return f"{text[:4]}-{text[4:]}"
    return text


def extract_folio_from_cdata(measuregrp):
    if not measuregrp:
        return ""
    full_text = measuregrp.get_text(strip=True)
    patterns = [
        r"cc?\.\s*(\d+)",
        r"carte\s+(\d+)",
        r"fogli\s+(\d+)",
        r"(\d+)\s+c\.",
        r"(\d+)\s+cc\.",
        r"(\d+)\s+carte",
    ]
    for pattern in patterns:
        match = re.search(pattern, full_text, re.IGNORECASE)
        if match:
            return match.group(1)
    numbers = re.findall(r"\d+", full_text)
    return numbers[0] if numbers else ""


def parse_xml_file(filepath):
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            soup = BeautifulSoup(f, "xml")

        data = {}
        # Dating
        origin = soup.find("origin")
        data["XML_Dating"] = clean_date(origin) or "nd"
        # Material
        mat = get_text_safe(soup, "material") or "nd"
        if mat and "descrizione" in mat.lower():
            mat = mat.replace("descrizione", "").replace("Descrizione", "").strip()
        data["XML_Material"] = mat
        # Layout
        layout = soup.find("layoutDesc")
        data["XML_Layout"] = layout.get_text(strip=True) if layout else "nd"
        # Decorations
        deco_notes = [
            note.get_text(" ", strip=True) for note in soup.find_all("decoNote")
        ]
        if not deco_notes:
            deco_desc = soup.find("desc", {"type": "decorazione"})
            if deco_desc:
                deco_notes.append(deco_desc.get_text(" ", strip=True))
        data["XML_Decorations"] = "; ".join(deco_notes)[:400] if deco_notes else "nd"
        # Authors
        names = []
        standoff = soup.find("standOff")
        if standoff:
            for p in standoff.find_all("person"):
                n = get_text_safe(p, "name")
                if n:
                    names.append(n)
        if not names:
            for resp in soup.find_all("respStmt"):
                n = get_text_safe(resp, "name")
                if n:
                    names.append(n)
        data["XML_Authors"] = "; ".join(list(set(names))) if names else "nd"
        # Folios
        extent = soup.find("measureGrp", {"type": "consistenza"})
        if extent:
            folio_num = get_text_safe(extent, "measure", {"type": "corpo"})
            if not folio_num:
                folio_num = extract_folio_from_cdata(extent)
            data["XML_Folios"] = folio_num if folio_num else "nd"
        else:
            data["XML_Folios"] = "nd"
        
        # Incipit & Explicit
        incipits = []
        explicits = []
        for item in soup.find_all("msItem"):
            incipit = get_text_safe(item, "incipit")
            explicit = get_text_safe(item, "explicit")
            if incipit:
                incipits.append(incipit)
            if explicit:
                explicits.append(explicit)
        data["XML_Incipit"] = " || ".join(incipits) if incipits else "nd"
        data["XML_Explicit"] = " || ".join(explicits) if explicits else "nd"
        
        return data
    except:
        return None


# ==========================================
# 2. CV ANALYSIS FUNCTIONS
# ==========================================


def find_images_dir(folder_path):
    """
    Trova la directory contenente le immagini .jpg
    Controlla prima in images/, poi nella folder stessa
    """
    print(f"[DEBUG] find_images_dir: folder_path = {folder_path}")
    print(f"[DEBUG] folder_path exists: {os.path.exists(folder_path)}")

    # List all files in the folder_path to debug
    if os.path.exists(folder_path):
        all_files = os.listdir(folder_path)
        print(f"[DEBUG] All files/dirs in folder_path: {all_files}")

    # Prova prima la subdirectory "images"
    img_dir = os.path.join(folder_path, "images")
    print(f"[DEBUG] Checking img_dir: {img_dir}")
    if os.path.exists(img_dir):
        all_in_img_dir = os.listdir(img_dir)
        print(f"[DEBUG] All files in img_dir: {all_in_img_dir}")
        images = [f for f in all_in_img_dir if f.lower().endswith(".jpg")]
        print(f"[DEBUG] Found {len(images)} .jpg images in {img_dir}")
        if images:
            return img_dir, images

    # Se non trovato, prova direttamente nella folder principale
    if os.path.exists(folder_path):
        images = [f for f in os.listdir(folder_path) if f.lower().endswith(".jpg")]
        print(f"[DEBUG] Found {len(images)} .jpg images in {folder_path}")
        if images:
            return folder_path, images

    print(f"[DEBUG] No images found!")
    return None, []


def find_transcript_dir(folder_path):
    """
    Trova la directory contenente i file di trascrizione .txt
    Controlla prima in transcript/, poi nella folder stessa
    """
    # Prova prima la subdirectory "transcript"
    txt_dir = os.path.join(folder_path, "transcript")
    if os.path.exists(txt_dir):
        transcripts = [f for f in os.listdir(txt_dir) if f.lower().endswith(".txt")]
        if transcripts:
            return txt_dir

    # Se non trovato, prova direttamente nella folder principale
    if os.path.exists(folder_path):
        transcripts = [f for f in os.listdir(folder_path) if f.lower().endswith(".txt")]
        if transcripts:
            return folder_path

    return None


def check_date_feature(folder_path, xml_val):
    txt_dir = find_transcript_dir(folder_path)
    found_years = []

    if txt_dir:
        for f in os.listdir(txt_dir):
            if f.endswith(".txt"):
                try:
                    with open(os.path.join(txt_dir, f), "r", errors="ignore") as file:
                        content = file.read()
                        matches = re.findall(
                            r"(?:^|[^\d])(1[2-8][0-9]{2})(?:[^\d]|$)", content
                        )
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
        range_years = re.findall(r"\d{4}", str(xml_val))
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
            confidence = min(
                1.0,
                confidence * (1 - (abs(year_int - midpoint) / max(1, (end - start)))),
            )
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
    return (
        f"{most_common_year or 'Nessuna'}",
        status,
        float(max(0.0, min(1.0, confidence))),
    )


def check_layout_feature(folder_path, xml_val):
    img_dir, images = find_images_dir(folder_path)
    if not img_dir or not images:
        return "Nessuna immagine", "N/A", 0.0
    images = sorted(images)

    sample_idxs = {0, len(images) // 2, len(images) - 1}
    sample_paths = [
        os.path.join(img_dir, images[i]) for i in sample_idxs if 0 <= i < len(images)
    ]

    def analyze_single(img_path):
        img = cv2.imread(img_path)
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.medianBlur(gray, 3)
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        h, w = img.shape[:2]
        v_proj = cv2.reduce(
            thresh, 0, cv2.REDUCE_SUM, dtype=cv2.CV_32S
        ).flatten() / max(h, 1)
        is_column = v_proj > (np.max(v_proj) * 0.12)
        column_count = 0
        in_column = False
        run_width = 0
        min_run = int(w * 0.04)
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
        if len(xs) == 0:
            return None
        avg_margin = np.mean(
            [
                xs.min() / max(w, 1),
                (w - xs.max()) / max(w, 1),
                ys.min() / max(h, 1),
                (h - ys.max()) / max(h, 1),
            ]
        )
        return column_count, text_coverage, avg_margin

    cols, covs, margins = [], [], []
    for p in sample_paths:
        res = analyze_single(p)
        if res:
            cols.append(res[0])
            covs.append(res[1])
            margins.append(res[2])

    if not cols:
        return "Testo non rilevato", "N/A", 0.0
    col_mode = Counter(cols).most_common(1)[0][0]
    coverage_avg = float(np.mean(covs))
    margin_avg = float(np.mean(margins))

    if col_mode <= 1:
        col_desc, conf = "Colonna unica", 0.82
    elif col_mode == 2:
        col_desc, conf = "Due colonne", 0.90
    else:
        col_desc, conf = f"{col_mode} colonne", 0.78

    if margin_avg > 0.22 or coverage_avg < 0.22:
        margin_desc = "Margini ampi"
    elif coverage_avg > 0.50:
        margin_desc = "Pagina fitta"
    else:
        margin_desc = "Margini regolari"

    layout_type = (
        f"{col_desc}, {margin_desc}, copertura testo ~{int(coverage_avg * 100)}%"
    )
    pred_lower = layout_type.lower()
    xml_lower = str(xml_val).lower()
    if str(xml_val).lower() == "nd":
        status = "ND"
    elif ("2" in pred_lower and "2" in xml_lower) or (
        "due" in pred_lower and "due" in xml_lower
    ):
        status = "✅ Coerente"
    elif ("unica" in pred_lower or "single" in pred_lower) and (
        "unica" in xml_lower or "single" in xml_lower
    ):
        status = "✅ Coerente"
    elif "colonne" in pred_lower and "colonne" in xml_lower:
        status = "✅ Coerente"
    else:
        status = "⚠️ Da verificare"
    return layout_type, status, conf


def check_material_feature(folder_path, xml_val):
    img_dir, images = find_images_dir(folder_path)
    if not img_dir or not images:
        return "Nessuna immagine", "N/A", 0.0
    try:
        img = cv2.imread(os.path.join(img_dir, images[len(images) // 2]))
        if img is None:
            return "Errore", "N/A", 0.0
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        sat_mean = float(hsv[:, :, 1].mean())
        val_mean = float(hsv[:, :, 2].mean())
        hue_mean = float(hsv[:, :, 0].mean())
        if sat_mean > 40 and 10 <= hue_mean <= 35:
            mat_hint = "Probabile pergamena (tono caldo)"
        elif val_mean > 190 and sat_mean < 35:
            mat_hint = "Probabile carta chiara"
        elif val_mean < 120:
            mat_hint = "Supporto scuro/alterato"
        else:
            mat_hint = "Probabile carta"

        confidence = 0.65
        xml_lower = str(xml_val).lower()
        if str(xml_val).lower() == "nd":
            status = "ND"
        elif ("carta" in xml_lower and "carta" in mat_hint.lower()) or (
            "pergamena" in xml_lower and "pergamena" in mat_hint.lower()
        ):
            status = "✅ In linea"
        else:
            status = "⚠️ Controllare"
        return mat_hint, status, confidence
    except:
        return "Errore", "N/A", 0.0


def check_decorations_feature(folder_path, xml_val):
    img_dir, images = find_images_dir(folder_path)
    if not img_dir or not images:
        return "Nessuna immagine", "N/A", 0.0
    try:
        img = cv2.imread(os.path.join(img_dir, images[len(images) // 2]))
        if img is None:
            return "Errore", "N/A", 0.0
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = cv2.bitwise_or(
            cv2.bitwise_or(
                cv2.inRange(hsv, (0, 80, 60), (10, 255, 255)),
                cv2.inRange(hsv, (170, 80, 60), (180, 255, 255)),
            ),
            cv2.inRange(hsv, (100, 80, 60), (140, 255, 255)),
        )
        ratio = cv2.countNonZero(mask) / max(1, mask.size)
        if ratio > 0.01:
            desc, conf = "Decorazioni cromatiche evidenti (rosso/blu)", 0.82
        elif ratio > 0.003:
            desc, conf = "Possibili rubriche o iniziali colorate", 0.65
        else:
            desc, conf = "Nessuna decorazione cromatica evidente", 0.45

        xml_lower = str(xml_val).lower()
        deco_keywords = ["decor", "sigill", "rubric", "inizial", "ornament", "camicia"]
        if str(xml_val).lower() == "nd":
            status = "ND"
        elif (
            any(k in xml_lower for k in deco_keywords) and "nessuna" not in desc.lower()
        ):
            status = "✅ In linea"
        elif any(k in xml_lower for k in deco_keywords) and "nessuna" in desc.lower():
            status = "❌ Non rilevato"
        elif "nessuna" not in desc.lower():
            status = "⚠️ Nuovo elemento"
        else:
            status = "⚠️ Verificare"
        return desc, status, conf
    except:
        return "Errore", "N/A", 0.0


def check_authors_feature(folder_path, xml_val):
    txt_dir = find_transcript_dir(folder_path)
    if not txt_dir:
        return "Nessuno", "N/A", 0.0
    full_text = ""
    words_capitalized = []
    for f in sorted(os.listdir(txt_dir)):
        if f.endswith(".txt"):
            try:
                with open(os.path.join(txt_dir, f), "r", errors="ignore") as file:
                    content = file.read()
                    full_text += content + " "
                    words_capitalized.extend(
                        re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", content)
                    )
            except:
                pass
    if not full_text:
        return "Nessuno", "N/A", 0.0
    found_names = []
    confidence_map = {}

    patterns = [
        r"(?:scritto|composit|scritto|fatto|fatto per)\s+(?:da\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)",
        r"(?:opera di|autore|scrittore)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)",
        r"(?:dominus|magister|doctor)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)",
    ]
    for p in patterns:
        for m in re.findall(p, full_text, re.IGNORECASE):
            cn = m.strip()
            if len(cn) > 3 and cn not in found_names:
                found_names.append(cn)
                confidence_map[cn] = 0.85

    stops = {
        "The",
        "And",
        "Or",
        "In",
        "On",
        "At",
        "De",
        "La",
        "Le",
        "Et",
        "Est",
        "Qui",
        "Que",
        "Per",
        "Da",
        "Di",
        "Do",
        "A",
        "E",
    }
    for w, count in Counter(words_capitalized).most_common(10):
        if w not in stops and len(w) > 3:
            if count >= 2 and w not in found_names:
                found_names.append(w)
                confidence_map[w] = min(0.90, 0.5 + (count * 0.1))

    medievals = [
        "Cicero",
        "Virgil",
        "Ovidius",
        "Seneca",
        "Livy",
        "Salust",
        "Horace",
        "Lucretius",
        "Martial",
        "Pliny",
        "Quintilian",
        "Augustine",
        "Jerome",
        "Gregory",
        "Ambrose",
        "Boethius",
        "Alberto",
        "Pio",
        "Ludovico",
        "Isabella",
        "Francesco",
        "Leonardi",
    ]
    for hn in medievals:
        if hn.lower() in full_text.lower() and hn not in found_names:
            found_names.append(hn)
            confidence_map[hn] = 0.65

    if found_names:
        top_names = sorted(
            found_names, key=lambda n: confidence_map.get(n, 0.5), reverse=True
        )[:3]
        avg_confidence = sum(confidence_map.get(n, 0.5) for n in top_names) / len(
            top_names
        )
        predicted = " | ".join(
            [f"{n} ({confidence_map.get(n, 0.5):.0%})" for n in top_names]
        )
        xml_words = set(w.lower() for w in str(xml_val).split() if len(w) > 3)
        pred_words = set(w.lower() for w in " ".join(top_names).split() if len(w) > 3)
        status = "✅ Coerente" if xml_words & pred_words else "❌ Divergente"
    else:
        predicted = "Nessuno"
        avg_confidence = 0.0
        status = "N/A"
    return predicted, status, avg_confidence


def check_folios_feature(folder_path, xml_val):
    img_dir, images = find_images_dir(folder_path)
    if not img_dir or not images:
        return "No Img", "N/A", 0.0
    images = sorted(images)
    fp, dets, blks, folds, confs = 0, 0, 0, 0, []
    for img_file in images:
        try:
            img = cv2.imread(os.path.join(img_dir, img_file))
            if img is None:
                continue
            h, w = img.shape[:2]
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            if hsv[:, :, 1].mean() > 50:
                folds += 1
            else:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                _, thresh = cv2.threshold(
                    gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
                )
                cov = cv2.countNonZero(thresh) / (h * w)
                cnts, _ = cv2.findContours(
                    thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                blobs = [c for c in cnts if cv2.contourArea(c) > (h * w * 0.001)]
                if cov < 0.01:
                    blks += 1
                elif len(blobs) <= 2 and cov < 0.04:
                    dets += 1
                else:
                    fp += 1
                    confs.append(min(0.95, 0.6 + (len(blobs) * 0.05)))
        except:
            pass
    est_folios = max(1, fp // 2)
    avg_conf = sum(confs) / len(confs) if confs else 0.5
    if dets > 0 or folds > 0:
        avg_conf = min(1.0, avg_conf + 0.15)
    result_str = f"{est_folios} fogli [{len(images)} img: {fp} full + {dets} detail + {blks} blank + {folds} folder] (÷2)"
    try:
        xml_num = 0
        if str(xml_val).isdigit():
            xml_num = int(xml_val)
        else:
            found = re.findall(r"\d+", str(xml_val))
            if found:
                xml_num = int(found[0])
        diff = abs(est_folios - xml_num)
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
    return result_str, status, float(avg_conf)


# ==========================================
# FILE-BASED CHECK FUNCTIONS (for Gradio uploads)
# ==========================================

def check_date_feature_from_files(file_data, xml_val):
    """Check date feature from file list"""
    txt_files = file_data.get("txt_files", [])
    found_years = []

    for txt_file in txt_files:
        try:
            with open(txt_file, "r", errors="ignore") as f:
                content = f.read()
                matches = re.findall(r"(?:^|[^\d])(1[2-8][0-9]{2})(?:[^\d]|$)", content)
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
        range_years = re.findall(r"\d{4}", str(xml_val))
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
            confidence = min(1.0, confidence * (1 - (abs(year_int - midpoint) / max(1, (end - start)))))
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

    return f"{most_common_year or 'Nessuna'}", status, float(max(0.0, min(1.0, confidence)))


def check_layout_feature_from_files(file_data, xml_val):
    """Check layout feature from file list"""
    jpg_files = file_data.get("jpg_files", [])
    if not jpg_files:
        return "Nessuna immagine", "N/A", 0.0

    jpg_files = sorted(jpg_files, key=lambda x: x.name)
    sample_idxs = {0, len(jpg_files) // 2, len(jpg_files) - 1}
    sample_paths = [jpg_files[i] for i in sample_idxs if 0 <= i < len(jpg_files)]

    def analyze_single(img_path):
        img = cv2.imread(str(img_path))
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.medianBlur(gray, 3)
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        h, w = img.shape[:2]
        v_proj = cv2.reduce(thresh, 0, cv2.REDUCE_SUM, dtype=cv2.CV_32S).flatten() / max(h, 1)
        is_column = v_proj > (np.max(v_proj) * 0.12)
        column_count = 0
        in_column = False
        run_width = 0
        min_run = int(w * 0.04)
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
        if len(xs) == 0:
            return None
        avg_margin = np.mean([xs.min() / max(w, 1), (w - xs.max()) / max(w, 1),
                             ys.min() / max(h, 1), (h - ys.max()) / max(h, 1)])
        return column_count, text_coverage, avg_margin

    cols, covs, margins = [], [], []
    for p in sample_paths:
        res = analyze_single(p)
        if res:
            cols.append(res[0])
            covs.append(res[1])
            margins.append(res[2])

    if not cols:
        return "Testo non rilevato", "N/A", 0.0

    col_mode = Counter(cols).most_common(1)[0][0]
    coverage_avg = float(np.mean(covs))
    margin_avg = float(np.mean(margins))

    if col_mode <= 1:
        col_desc, conf = "Colonna unica", 0.82
    elif col_mode == 2:
        col_desc, conf = "Due colonne", 0.90
    else:
        col_desc, conf = f"{col_mode} colonne", 0.78

    if margin_avg > 0.22 or coverage_avg < 0.22:
        margin_desc = "Margini ampi"
    elif coverage_avg > 0.50:
        margin_desc = "Pagina fitta"
    else:
        margin_desc = "Margini regolari"

    layout_type = f"{col_desc}, {margin_desc}, copertura testo ~{int(coverage_avg * 100)}%"
    pred_lower = layout_type.lower()
    xml_lower = str(xml_val).lower()

    if str(xml_val).lower() == "nd":
        status = "ND"
    elif ("2" in pred_lower and "2" in xml_lower) or ("due" in pred_lower and "due" in xml_lower):
        status = "✅ Coerente"
    elif ("unica" in pred_lower or "single" in pred_lower) and ("unica" in xml_lower or "single" in xml_lower):
        status = "✅ Coerente"
    elif "colonne" in pred_lower and "colonne" in xml_lower:
        status = "✅ Coerente"
    else:
        status = "⚠️ Da verificare"

    return layout_type, status, conf


def check_material_feature_from_files(file_data, xml_val):
    """Check material feature from file list"""
    jpg_files = file_data.get("jpg_files", [])
    if not jpg_files:
        return "Nessuna immagine", "N/A", 0.0

    try:
        mid_idx = len(jpg_files) // 2
        img = cv2.imread(str(jpg_files[mid_idx]))
        if img is None:
            return "Errore", "N/A", 0.0

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        sat_mean = float(hsv[:, :, 1].mean())
        val_mean = float(hsv[:, :, 2].mean())
        hue_mean = float(hsv[:, :, 0].mean())

        if sat_mean > 40 and 10 <= hue_mean <= 35:
            mat_hint = "Probabile pergamena (tono caldo)"
        elif val_mean > 190 and sat_mean < 35:
            mat_hint = "Probabile carta chiara"
        elif val_mean < 120:
            mat_hint = "Supporto scuro/alterato"
        else:
            mat_hint = "Probabile carta"

        confidence = 0.65
        xml_lower = str(xml_val).lower()

        if str(xml_val).lower() == "nd":
            status = "ND"
        elif ("carta" in xml_lower and "carta" in mat_hint.lower()) or ("pergamena" in xml_lower and "pergamena" in mat_hint.lower()):
            status = "✅ In linea"
        else:
            status = "⚠️ Controllare"

        return mat_hint, status, confidence
    except:
        return "Errore", "N/A", 0.0


def check_decorations_feature_from_files(file_data, xml_val):
    """Check decorations feature from file list"""
    jpg_files = file_data.get("jpg_files", [])
    if not jpg_files:
        return "Nessuna immagine", "N/A", 0.0

    try:
        mid_idx = len(jpg_files) // 2
        img = cv2.imread(str(jpg_files[mid_idx]))
        if img is None:
            return "Errore", "N/A", 0.0

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = cv2.bitwise_or(
            cv2.bitwise_or(
                cv2.inRange(hsv, (0, 80, 60), (10, 255, 255)),
                cv2.inRange(hsv, (170, 80, 60), (180, 255, 255)),
            ),
            cv2.inRange(hsv, (100, 80, 60), (140, 255, 255)),
        )
        ratio = cv2.countNonZero(mask) / max(1, mask.size)

        if ratio > 0.01:
            desc, conf = "Decorazioni cromatiche evidenti (rosso/blu)", 0.82
        elif ratio > 0.003:
            desc, conf = "Possibili rubriche o iniziali colorate", 0.65
        else:
            desc, conf = "Nessuna decorazione cromatica evidente", 0.45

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

        return desc, status, conf
    except:
        return "Errore", "N/A", 0.0


def check_authors_feature_from_files(file_data, xml_val):
    """Check authors feature from file list"""
    txt_files = file_data.get("txt_files", [])
    if not txt_files:
        return "Nessuno", "N/A", 0.0

    full_text = ""
    words_capitalized = []

    for txt_file in sorted(txt_files, key=lambda x: x.name):
        try:
            with open(txt_file, "r", errors="ignore") as f:
                content = f.read()
                full_text += content + " "
                words_capitalized.extend(re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", content))
        except:
            pass

    if not full_text:
        return "Nessuno", "N/A", 0.0

    found_names = []
    confidence_map = {}

    patterns = [
        r"(?:scritto|composit|scritto|fatto|fatto per)\s+(?:da\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)",
        r"(?:opera di|autore|scrittore)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)",
        r"(?:dominus|magister|doctor)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)",
    ]
    for p in patterns:
        for m in re.findall(p, full_text, re.IGNORECASE):
            cn = m.strip()
            if len(cn) > 3 and cn not in found_names:
                found_names.append(cn)
                confidence_map[cn] = 0.85

    stops = {"The", "And", "Or", "In", "On", "At", "De", "La", "Le", "Et", "Est", "Qui", "Que", "Per", "Da", "Di", "Do", "A", "E"}
    for w, count in Counter(words_capitalized).most_common(10):
        if w not in stops and len(w) > 3:
            if count >= 2 and w not in found_names:
                found_names.append(w)
                confidence_map[w] = min(0.90, 0.5 + (count * 0.1))

    medievals = ["Cicero", "Virgil", "Ovidius", "Seneca", "Livy", "Salust", "Horace", "Lucretius",
                 "Martial", "Pliny", "Quintilian", "Augustine", "Jerome", "Gregory", "Ambrose",
                 "Boethius", "Alberto", "Pio", "Ludovico", "Isabella", "Francesco", "Leonardi"]
    for hn in medievals:
        if hn.lower() in full_text.lower() and hn not in found_names:
            found_names.append(hn)
            confidence_map[hn] = 0.65

    if found_names:
        top_names = sorted(found_names, key=lambda n: confidence_map.get(n, 0.5), reverse=True)[:3]
        avg_confidence = sum(confidence_map.get(n, 0.5) for n in top_names) / len(top_names)
        predicted = " | ".join([f"{n} ({confidence_map.get(n, 0.5):.0%})" for n in top_names])
        xml_words = set(w.lower() for w in str(xml_val).split() if len(w) > 3)
        pred_words = set(w.lower() for w in " ".join(top_names).split() if len(w) > 3)
        status = "✅ Coerente" if xml_words & pred_words else "❌ Divergente"
    else:
        predicted = "Nessuno"
        avg_confidence = 0.0
        status = "N/A"

    return predicted, status, avg_confidence


def check_folios_feature_from_files(file_data, xml_val):
    """Check folios feature from file list"""
    jpg_files = file_data.get("jpg_files", [])
    if not jpg_files:
        return "No Img", "N/A", 0.0

    jpg_files = sorted(jpg_files, key=lambda x: x.name)
    fp, dets, blks, folds, confs = 0, 0, 0, 0, []

    for img_file in jpg_files:
        try:
            img = cv2.imread(str(img_file))
            if img is None:
                continue
            h, w = img.shape[:2]
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            if hsv[:, :, 1].mean() > 50:
                folds += 1
            else:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                cov = cv2.countNonZero(thresh) / (h * w)
                cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                blobs = [c for c in cnts if cv2.contourArea(c) > (h * w * 0.001)]
                if cov < 0.01:
                    blks += 1
                elif len(blobs) <= 2 and cov < 0.04:
                    dets += 1
                else:
                    fp += 1
                    confs.append(min(0.95, 0.6 + (len(blobs) * 0.05)))
        except:
            pass

    est_folios = max(1, fp // 2)
    avg_conf = sum(confs) / len(confs) if confs else 0.5
    if dets > 0 or folds > 0:
        avg_conf = min(1.0, avg_conf + 0.15)

    result_str = f"{est_folios} fogli [{len(jpg_files)} img: {fp} full + {dets} detail + {blks} blank + {folds} folder] (÷2)"

    try:
        xml_num = 0
        if str(xml_val).isdigit():
            xml_num = int(xml_val)
        else:
            found = re.findall(r"\d+", str(xml_val))
            if found:
                xml_num = int(found[0])
        diff = abs(est_folios - xml_num)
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

    return result_str, status, float(avg_conf)


def check_incipit_feature_from_files(file_data, xml_val):
    """Check incipit feature from file list"""
    txt_files = file_data.get("txt_files", [])
    if not txt_files:
        return "Nessuna trascrizione", "N/A", 0.0

    full_text = ""
    for txt_file in sorted(txt_files, key=lambda x: x.name):
        try:
            with open(txt_file, "r", errors="ignore") as f:
                full_text += f.read() + " "
        except:
            pass

    if not full_text:
        return "Nessuna trascrizione", "N/A", 0.0

    words = full_text.split()
    if len(words) < 30:
        return "Testo troppo breve", "N/A", 0.2

    incipit_words = [w for w in words[:40] if len(w) > 1]
    incipit_ai = " ".join(incipit_words[:30])

    xml_lower = str(xml_val).lower()
    confidence = 0.5

    if str(xml_val) == "nd":
        status = "ND"
    else:
        ai_words = set(incipit_ai.lower().split())
        xml_words = set(xml_lower.split())
        matches = ai_words & xml_words

        if len(matches) > 5:
            status = "✅ Coerente"
            confidence = min(0.9, 0.5 + (len(matches) * 0.05))
        elif len(matches) > 2:
            status = "⚠️ Parziale"
            confidence = 0.6
        else:
            status = "❌ Divergente"
            confidence = 0.3

    return incipit_ai + "...", status, confidence


def check_explicit_feature_from_files(file_data, xml_val):
    """Check explicit feature from file list"""
    txt_files = file_data.get("txt_files", [])
    if not txt_files:
        return "Nessuna trascrizione", "N/A", 0.0

    full_text = ""
    for txt_file in sorted(txt_files, key=lambda x: x.name):
        try:
            with open(txt_file, "r", errors="ignore") as f:
                full_text += f.read() + " "
        except:
            pass

    if not full_text:
        return "Nessuna trascrizione", "N/A", 0.0

    words = full_text.split()
    if len(words) < 30:
        return "Testo troppo breve", "N/A", 0.2

    explicit_words = [w for w in words[-40:] if len(w) > 1]
    explicit_ai = " ".join(explicit_words[-30:])

    xml_lower = str(xml_val).lower()
    confidence = 0.5

    if str(xml_val) == "nd":
        status = "ND"
    else:
        ai_words = set(explicit_ai.lower().split())
        xml_words = set(xml_lower.split())
        matches = ai_words & xml_words

        if len(matches) > 5:
            status = "✅ Coerente"
            confidence = min(0.9, 0.5 + (len(matches) * 0.05))
        elif len(matches) > 2:
            status = "⚠️ Parziale"
            confidence = 0.6
        else:
            status = "❌ Divergente"
            confidence = 0.3

    return "..." + explicit_ai, status, confidence


# ==========================================
# UTILITY FUNCTIONS
# ==========================================

def clean_ai_value(value):
    """Pulisce valori AI strani e rimuove caratteri non validi"""
    if not value or value == "nd":
        return "nd"
    # Rimuovi caratteri strani e normalizza
    cleaned = str(value).strip()
    # Rimuovi caratteri non stampabili
    cleaned = ''.join(char for char in cleaned if char.isprintable())
    # Limita lunghezza eccessiva
    if len(cleaned) > 500:
        cleaned = cleaned[:500] + "..."
    return cleaned if cleaned else "nd"


def get_transcript_text(folder_path):
    """Recupera il testo completo dalle trascrizioni"""
    txt_dir = find_transcript_dir(folder_path)
    if not txt_dir:
        return ""

    full_text = ""
    for f in sorted(os.listdir(txt_dir)):
        if f.endswith(".txt"):
            try:
                with open(os.path.join(txt_dir, f), "r", errors="ignore") as file:
                    content = file.read()
                    full_text += content + " "
            except:
                pass
    return full_text


def check_incipit_feature(folder_path, xml_val):
    """Verifica incipit dalle trascrizioni"""
    full_text = get_transcript_text(folder_path)
    
    if not full_text:
        return "Nessuna trascrizione", "N/A", 0.0
    
    words = full_text.split()
    if len(words) < 30:
        return "Testo troppo breve", "N/A", 0.2
    
    # Prime 30 parole come incipit
    incipit_words = [w for w in words[:40] if len(w) > 1]
    incipit_ai = " ".join(incipit_words[:30])
    
    # Confronta con XML
    xml_lower = str(xml_val).lower()
    confidence = 0.5
    
    if str(xml_val) == "nd":
        status = "ND"
    else:
        # Verifica se alcune parole chiave dell'AI appaiono nell'XML
        ai_words = set(incipit_ai.lower().split())
        xml_words = set(xml_lower.split())
        matches = ai_words & xml_words
        
        if len(matches) > 5:
            status = "✅ Coerente"
            confidence = min(0.9, 0.5 + (len(matches) * 0.05))
        elif len(matches) > 2:
            status = "⚠️ Parziale"
            confidence = 0.6
        else:
            status = "❌ Divergente"
            confidence = 0.3
    
    return incipit_ai + "...", status, confidence


def check_explicit_feature(folder_path, xml_val):
    """Verifica explicit dalle trascrizioni"""
    full_text = get_transcript_text(folder_path)
    
    if not full_text:
        return "Nessuna trascrizione", "N/A", 0.0
    
    words = full_text.split()
    if len(words) < 30:
        return "Testo troppo breve", "N/A", 0.2
    
    # Ultime 30 parole come explicit
    explicit_words = [w for w in words[-40:] if len(w) > 1]
    explicit_ai = " ".join(explicit_words[-30:])
    
    # Confronta con XML
    xml_lower = str(xml_val).lower()
    confidence = 0.5
    
    if str(xml_val) == "nd":
        status = "ND"
    else:
        # Verifica se alcune parole chiave dell'AI appaiono nell'XML
        ai_words = set(explicit_ai.lower().split())
        xml_words = set(xml_lower.split())
        matches = ai_words & xml_words
        
        if len(matches) > 5:
            status = "✅ Coerente"
            confidence = min(0.9, 0.5 + (len(matches) * 0.05))
        elif len(matches) > 2:
            status = "⚠️ Parziale"
            confidence = 0.6
        else:
            status = "❌ Divergente"
            confidence = 0.3
    
    return "..." + explicit_ai, status, confidence


# ==========================================
# 3. MAIN LOGIC HANDLERS
# ==========================================


def generate_corrected_xml(original_xml_path, corrections, ai_data):
    try:
        with open(original_xml_path, "r", encoding="utf-8") as f:
            soup = BeautifulSoup(f, "xml")
        if corrections.get("Datazione"):
            origin = soup.find("origin")
            if origin and origin.find("origDate"):
                origin.find("origDate").string = ai_data.get("Datazione", "")
        if corrections.get("Mise en page / Layout"):
            layout = soup.find("layoutDesc")
            if layout:
                layout.string = ai_data.get("Mise en page / Layout", "")
        if corrections.get("Materiale"):
            mat = soup.find("material")
            if mat:
                mat.string = ai_data.get("Materiale", "")
        if corrections.get("Autori"):
            standoff = soup.find("standOff")
            if standoff:
                standoff.string = ai_data.get("Autori", "")
        if corrections.get("Incipit"):
            # Aggiorna il primo msItem trovato con incipit
            msitem = soup.find("msItem")
            if msitem:
                inc_text = ai_data.get("Incipit", "").strip().rstrip("...")
                if msitem.find("incipit"):
                    msitem.find("incipit").string = inc_text
        if corrections.get("Explicit"):
            # Aggiorna il primo msItem trovato con explicit
            msitem = soup.find("msItem")
            if msitem:
                exp_text = ai_data.get("Explicit", "").strip().lstrip("...")
                if msitem.find("explicit"):
                    msitem.find("explicit").string = exp_text
        # Restituisci il contenuto XML come stringa
        return soup.prettify()
    except Exception as e:
        print(f"Errore nella generazione XML: {e}")
        return None


def process_folder_cv_from_files(uploaded_files):
    """Process CV/XML validation from a list of uploaded file paths"""
    global _last_xml_file

    print(f"[DEBUG] process_folder_cv_from_files called with {len(uploaded_files)} files")

    # Separate files by type
    xml_file = None
    jpg_files = []
    txt_files = []

    for file_path in uploaded_files:
        path = Path(file_path)
        if path.suffix.lower() == ".xml":
            xml_file = path
        elif path.suffix.lower() == ".jpg":
            jpg_files.append(path)
        elif path.suffix.lower() == ".txt":
            txt_files.append(path)

    print(f"[DEBUG] Found: XML={xml_file}, JPGs={len(jpg_files)}, TXTs={len(txt_files)}")

    if not xml_file:
        return pd.DataFrame({"Error": ["No XML file found"]})

    # Store XML file path globally for XML generation
    _last_xml_file = str(xml_file)

    # Parse XML
    xml_data = parse_xml_file(str(xml_file)) or {}

    # For CV analysis, we need to pass the file lists to the check functions
    # Create a temporary structure that the functions can use
    file_data = {
        "xml_file": xml_file,
        "jpg_files": jpg_files,
        "txt_files": txt_files
    }

    # Call check functions with file data
    d_ai, d_chk, d_cnf = check_date_feature_from_files(file_data, xml_data.get("XML_Dating", "nd"))
    l_ai, l_chk, l_cnf = check_layout_feature_from_files(file_data, xml_data.get("XML_Layout", "nd"))
    m_ai, m_chk, m_cnf = check_material_feature_from_files(file_data, xml_data.get("XML_Material", "nd"))
    dec_ai, dec_chk, dec_cnf = check_decorations_feature_from_files(file_data, xml_data.get("XML_Decorations", "nd"))
    a_ai, a_chk, a_cnf = check_authors_feature_from_files(file_data, xml_data.get("XML_Authors", "nd"))
    f_ai, f_chk, f_cnf = check_folios_feature_from_files(file_data, xml_data.get("XML_Folios", "nd"))
    inc_ai, inc_chk, inc_cnf = check_incipit_feature_from_files(file_data, xml_data.get("XML_Incipit", "nd"))
    exp_ai, exp_chk, exp_cnf = check_explicit_feature_from_files(file_data, xml_data.get("XML_Explicit", "nd"))

    # Clean AI values
    d_ai = clean_ai_value(d_ai)
    l_ai = clean_ai_value(l_ai)
    m_ai = clean_ai_value(m_ai)
    dec_ai = clean_ai_value(dec_ai)
    a_ai = clean_ai_value(a_ai)
    f_ai = clean_ai_value(f_ai)
    inc_ai = clean_ai_value(inc_ai)
    exp_ai = clean_ai_value(exp_ai)

    ai_data = {
        "Datazione": d_ai,
        "Mise en page / Layout": l_ai,
        "Materiale": m_ai,
        "Decorazioni": dec_ai,
        "Autori": a_ai,
        "Numero di carte": f_ai,
        "Incipit": inc_ai,
        "Explicit": exp_ai,
    }

    # Update global state
    global _last_ai_data
    _last_ai_data = ai_data

    results = [
        {
            "Caratteristica": "Datazione",
            "Valore XML": xml_data.get("XML_Dating", "nd"),
            "Stima CV": d_ai,
            "Esito": d_chk,
            "Confidenza": f"{d_cnf:.0%}",
            "Accetta": False,
        },
        {
            "Caratteristica": "Mise en page / Layout",
            "Valore XML": xml_data.get("XML_Layout", "nd"),
            "Stima CV": l_ai,
            "Esito": l_chk,
            "Confidenza": f"{l_cnf:.0%}",
            "Accetta": False,
        },
        {
            "Caratteristica": "Materiale",
            "Valore XML": xml_data.get("XML_Material", "nd"),
            "Stima CV": m_ai,
            "Esito": m_chk,
            "Confidenza": f"{m_cnf:.0%}",
            "Accetta": False,
        },
        {
            "Caratteristica": "Decorazioni",
            "Valore XML": xml_data.get("XML_Decorations", "nd"),
            "Stima CV": dec_ai,
            "Esito": dec_chk,
            "Confidenza": f"{dec_cnf:.0%}",
            "Accetta": False,
        },
        {
            "Caratteristica": "Autori",
            "Valore XML": xml_data.get("XML_Authors", "nd"),
            "Stima CV": a_ai,
            "Esito": a_chk,
            "Confidenza": f"{a_cnf:.0%}",
            "Accetta": False,
        },
        {
            "Caratteristica": "Numero di carte",
            "Valore XML": xml_data.get("XML_Folios", "nd"),
            "Stima CV": f_ai,
            "Esito": f_chk,
            "Confidenza": f"{f_cnf:.0%}",
            "Accetta": False,
        },
        {
            "Caratteristica": "Incipit",
            "Valore XML": xml_data.get("XML_Incipit", "nd"),
            "Stima CV": inc_ai,
            "Esito": inc_chk,
            "Confidenza": f"{inc_cnf:.0%}",
            "Accetta": False,
        },
        {
            "Caratteristica": "Explicit",
            "Valore XML": xml_data.get("XML_Explicit", "nd"),
            "Stima CV": exp_ai,
            "Esito": exp_chk,
            "Confidenza": f"{exp_cnf:.0%}",
            "Accetta": False,
        },
    ]
    return pd.DataFrame(results)


def process_folder_cv(folder_path):
    """Main processing function for CV/XML validation"""
    print(f"[DEBUG] process_folder_cv called with folder_path: {folder_path}")

    if not folder_path or not os.path.exists(folder_path):
        print(f"[DEBUG] Invalid folder path!")
        return pd.DataFrame({"Error": ["Invalid folder path"]})

    folder = Path(folder_path)
    xml_files = list(folder.glob("*.xml"))
    print(f"[DEBUG] Found {len(xml_files)} XML files")

    if not xml_files:
        return pd.DataFrame({"Error": ["No XML file found"]})

    xml_file_path = str(xml_files[0])
    xml_data = parse_xml_file(xml_file_path) or {}

    d_ai, d_chk, d_cnf = check_date_feature(
        folder_path, xml_data.get("XML_Dating", "nd")
    )
    l_ai, l_chk, l_cnf = check_layout_feature(
        folder_path, xml_data.get("XML_Layout", "nd")
    )
    m_ai, m_chk, m_cnf = check_material_feature(
        folder_path, xml_data.get("XML_Material", "nd")
    )
    dec_ai, dec_chk, dec_cnf = check_decorations_feature(
        folder_path, xml_data.get("XML_Decorations", "nd")
    )
    a_ai, a_chk, a_cnf = check_authors_feature(
        folder_path, xml_data.get("XML_Authors", "nd")
    )
    f_ai, f_chk, f_cnf = check_folios_feature(
        folder_path, xml_data.get("XML_Folios", "nd")
    )
    inc_ai, inc_chk, inc_cnf = check_incipit_feature(
        folder_path, xml_data.get("XML_Incipit", "nd")
    )
    exp_ai, exp_chk, exp_cnf = check_explicit_feature(
        folder_path, xml_data.get("XML_Explicit", "nd")
    )

    # Pulisci tutti i valori AI
    d_ai = clean_ai_value(d_ai)
    l_ai = clean_ai_value(l_ai)
    m_ai = clean_ai_value(m_ai)
    dec_ai = clean_ai_value(dec_ai)
    a_ai = clean_ai_value(a_ai)
    f_ai = clean_ai_value(f_ai)
    inc_ai = clean_ai_value(inc_ai)
    exp_ai = clean_ai_value(exp_ai)

    ai_data = {
        "Datazione": d_ai,
        "Mise en page / Layout": l_ai,
        "Materiale": m_ai,
        "Decorazioni": dec_ai,
        "Autori": a_ai,
        "Numero di carte": f_ai,
        "Incipit": inc_ai,
        "Explicit": exp_ai,
    }

    # Update global state for this run
    global _last_ai_data
    _last_ai_data = ai_data

    results = [
        {
            "Caratteristica": "Datazione",
            "Valore XML": xml_data.get("XML_Dating", "nd"),
            "Stima CV": d_ai,
            "Esito": d_chk,
            "Confidenza": f"{d_cnf:.0%}",
            "Accetta": False,
        },
        {
            "Caratteristica": "Mise en page / Layout",
            "Valore XML": xml_data.get("XML_Layout", "nd"),
            "Stima CV": l_ai,
            "Esito": l_chk,
            "Confidenza": f"{l_cnf:.0%}",
            "Accetta": False,
        },
        {
            "Caratteristica": "Materiale",
            "Valore XML": xml_data.get("XML_Material", "nd"),
            "Stima CV": m_ai,
            "Esito": m_chk,
            "Confidenza": f"{m_cnf:.0%}",
            "Accetta": False,
        },
        {
            "Caratteristica": "Decorazioni",
            "Valore XML": xml_data.get("XML_Decorations", "nd"),
            "Stima CV": dec_ai,
            "Esito": dec_chk,
            "Confidenza": f"{dec_cnf:.0%}",
            "Accetta": False,
        },
        {
            "Caratteristica": "Autori",
            "Valore XML": xml_data.get("XML_Authors", "nd"),
            "Stima CV": a_ai,
            "Esito": a_chk,
            "Confidenza": f"{a_cnf:.0%}",
            "Accetta": False,
        },
        {
            "Caratteristica": "Numero di carte",
            "Valore XML": xml_data.get("XML_Folios", "nd"),
            "Stima CV": f_ai,
            "Esito": f_chk,
            "Confidenza": f"{f_cnf:.0%}",
            "Accetta": False,
        },
        {
            "Caratteristica": "Incipit",
            "Valore XML": xml_data.get("XML_Incipit", "nd"),
            "Stima CV": inc_ai,
            "Esito": inc_chk,
            "Confidenza": f"{inc_cnf:.0%}",
            "Accetta": False,
        },
        {
            "Caratteristica": "Explicit",
            "Valore XML": xml_data.get("XML_Explicit", "nd"),
            "Stima CV": exp_ai,
            "Esito": exp_chk,
            "Confidenza": f"{exp_cnf:.0%}",
            "Accetta": False,
        },
    ]
    return pd.DataFrame(results)


def generate_corrected_xml_from_table(folder_path, table_data):
    global _last_xml_file

    try:
        # Use the stored XML file path if available
        if _last_xml_file and os.path.exists(_last_xml_file):
            xml_file_path = _last_xml_file
        else:
            # Fallback to folder-based approach
            folder = Path(folder_path)
            if not folder.exists() or not folder.is_dir():
                return "❌ Cartella non trovata", None
            xml_files = list(folder.glob("*.xml"))
            if not xml_files:
                return "❌ File XML non trovato", None
            xml_file_path = str(xml_files[0])

        if table_data is None or len(table_data) == 0:
            return "❌ Nessun dato", None

        corrections = {}
        # Gradio DF: rows are lists. Index 5 is 'Accetta' (bool)
        for row in table_data.values:
            if len(row) >= 6 and row[5] == True:
                corrections[row[0]] = True

        if not corrections:
            return "⚠️ Nessuna selezione.", None

        xml_content = generate_corrected_xml(
            xml_file_path, corrections, _last_ai_data
        )
        if xml_content:
            # Restituisci messaggio e contenuto XML per download
            return "✅ XML corretto pronto per il download!", xml_content
        else:
            return "❌ Errore nella generazione", None
    except Exception as e:
        return f"❌ Errore: {str(e)}", None
