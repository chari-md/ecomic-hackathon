import base64
import os
from io import BytesIO
from pathlib import Path

import gradio as gr
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image

# Carica variabili d'ambiente dal file .env
load_dotenv()

# IMPORTO LE FUNZIONI DAL FILE app_cv.py
# (Assicurati che app_cv.py sia nella stessa cartella)
import app_cv
import s3_utils

# Global storage for local model to avoid reloading
_local_model = None
_local_processor = None

# Global storage for AI analysis folder path
_ai_folder_path = None


class LocalQwenClient:
    def __init__(self, model_id="Qwen/Qwen3-VL-8B-Instruct"):
        self.model_id = model_id

    @property
    def chat(self):
        return self

    @property
    def completions(self):
        return self

    def create(self, model, messages, **kwargs):
        global _local_model, _local_processor
        from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
        import torch

        if _local_model is None:
            _local_model = Qwen3VLForConditionalGeneration.from_pretrained(
                self.model_id, torch_dtype="auto", device_map="auto"
            )
            _local_processor = AutoProcessor.from_pretrained(self.model_id)

        # Convert OpenAI-style messages to Qwen3-VL format
        formatted_messages = []
        for msg in messages:
            content = msg["content"]
            if isinstance(content, str):
                formatted_messages.append(msg)
            else:
                # Handle list of content parts (text and image)
                new_content = []
                for part in content:
                    if part["type"] == "text":
                        new_content.append({"type": "text", "text": part["text"]})
                    elif part["type"] == "image_url":
                        url = part["image_url"]["url"]
                        if url.startswith("data:image"):
                            # Extract base64 and convert to PIL
                            import base64
                            from io import BytesIO
                            from PIL import Image

                            header, encoded = url.split(",", 1)
                            image_data = base64.b64decode(encoded)
                            image = Image.open(BytesIO(image_data)).convert("RGB")
                            new_content.append({"type": "image", "image": image})
                        else:
                            new_content.append({"type": "image", "image": url})
                formatted_messages.append({"role": msg["role"], "content": new_content})

        # Preparation for inference
        inputs = _local_processor.apply_chat_template(
            formatted_messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(_local_model.device)

        # Inference
        with torch.no_grad():
            generated_ids = _local_model.generate(**inputs, max_new_tokens=1024)

        generated_ids_trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = _local_processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        # Mock the OpenAI response structure
        class MockChoice:
            def __init__(self, text):
                class MockMessage:
                    def __init__(self, t):
                        self.content = t

                self.message = MockMessage(text)

        class MockCompletion:
            def __init__(self, text):
                self.choices = [MockChoice(text)]

        return MockCompletion(output_text)


def get_client(token=None):
    use_local = os.environ.get("USE_LOCAL_MODEL", "true").lower() == "true"
    if use_local:
        return LocalQwenClient(
            model_id=os.environ.get("LOCAL_MODEL_ID", "Qwen/Qwen3-VL-8B-Instruct")
        )

    api_key = (
        token
        if token
        else os.environ.get("HF_TOKEN")
    )
    if not api_key and not use_local:
        raise ValueError("HF_TOKEN environment variable is not set and use_local is false.")

    return OpenAI(
        base_url="https://nv0emc11gi1j6c5y.us-east-1.aws.endpoints.huggingface.cloud/v1/",
        api_key=api_key,
    )


def create_document_summary(pages, details):
    if not pages and not details:
        return "## Riepilogo Manoscritto\n*Nessun dato elaborato*"

    all_items = pages + details
    dates = [
        item.get("Date", "")
        for item in all_items
        if item.get("Date") and item.get("Date") != "none"
    ]
    date_range = "Unknown"
    if dates:
        unique_dates = sorted(set(d for d in dates if d))
        if len(unique_dates) == 1:
            date_range = unique_dates[0]
        elif len(unique_dates) > 1:
            date_range = f"{unique_dates[0]} - {unique_dates[-1]}"

    materials = [item.get("Material", "") for item in all_items if item.get("Material")]
    primary_material = (
        max(set(materials), key=materials.count) if materials else "Unknown"
    )

    dimensions_list = [
        item.get("Dimensions", "")
        for item in all_items
        if item.get("Dimensions")
        and item.get("Dimensions") != "none"
        and "x" in item.get("Dimensions")
    ]
    avg_dimensions = f"~{dimensions_list[0]}" if dimensions_list else "Unknown"

    authors = [
        item.get("Author", "")
        for item in all_items
        if item.get("Author") and item.get("Author") != "none"
    ]
    primary_author = max(set(authors), key=authors.count) if authors else "Unknown"

    conditions = [
        item.get("Condition", "") for item in all_items if item.get("Condition")
    ]
    overall_condition = conditions[0] if conditions else "Unknown"

    work_types = [
        item.get("Work Type", "") for item in all_items if item.get("Work Type")
    ]
    work_type = max(set(work_types), key=work_types.count) if work_types else "Unknown"

    summary = f"""## Riepilogo Manoscritto
**Datazione:** {date_range} | **Materiale:** {primary_material} | **Totale Pagine:** {len(all_items)}
**Autore Principale:** {primary_author} | **Tipo di Opera:** {work_type}
**Condizione Generale:** {overall_condition} | **Dimensioni:** {avg_dimensions}"""
    return summary


# ==========================
# S3 HELPER FUNCTIONS
# ==========================


def toggle_upload_source_val(choice):
    """Toggle between local and S3 upload for CV mode"""
    if choice == "Carica da computer":
        return gr.update(visible=True), gr.update(visible=False)
    else:
        return gr.update(visible=False), gr.update(visible=True)


def toggle_upload_source_ai(choice):
    """Toggle between local and S3 upload for AI mode"""
    if choice == "Carica da computer":
        return gr.update(visible=True), gr.update(visible=False)
    else:
        return gr.update(visible=False), gr.update(visible=True)


def load_s3_folders():
    """Load S3 folders and return dropdown choices for both modes"""
    try:
        bucket = os.environ.get("AWS_S3_BUCKET")
        prefix = os.environ.get("AWS_S3_PREFIX")
        folders = s3_utils.list_s3_folders(bucket, prefix)
        # Return same update for both CV and AI dropdowns
        update = gr.update(choices=folders, value=None)
        return update, update
    except Exception as e:
        print(f"Error loading S3 folders: {e}")
        empty_update = gr.update(choices=[], value=None)
        return empty_update, empty_update


def refresh_s3_folders_single():
    """Refresh S3 folders for a single dropdown"""
    try:
        bucket = os.environ.get("AWS_S3_BUCKET")
        prefix = os.environ.get("AWS_S3_PREFIX")
        folders = s3_utils.list_s3_folders(bucket, prefix)
        return gr.update(choices=folders, value=None)
    except Exception as e:
        print(f"Error loading S3 folders: {e}")
        return gr.update(choices=[], value=None)


def download_s3_files(folder_name, progress=gr.Progress()):
    """Download selected S3 folder to temp"""
    try:
        bucket = os.environ.get("AWS_S3_BUCKET")
        prefix = os.environ.get("AWS_S3_PREFIX")

        def progress_callback(current, total):
            progress(current / total, desc=f"Download {current}/{total} file")

        files = s3_utils.download_s3_folder_to_temp(
            bucket, prefix, folder_name, progress_callback
        )
        return files
    except Exception as e:
        print(f"Error downloading S3 files: {e}")
        return None


def process_folder_ai(uploaded_files, progress=gr.Progress()):
    global _ai_folder_path

    # Handle directory upload - extract folder path from uploaded files
    if not uploaded_files:
        return (
            pd.DataFrame({"Errore": ["Caricare una cartella"]}),
            pd.DataFrame(),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            "Errore: Nessuna cartella caricata",
        )

    # Convert to list if not already
    if not isinstance(uploaded_files, list):
        uploaded_files = [uploaded_files]

    # Determine the folder path
    xml_file = None
    for file_path in uploaded_files:
        if Path(file_path).suffix.lower() == ".xml":
            xml_file = Path(file_path)
            break

    if xml_file:
        _ai_folder_path = str(xml_file.parent)
    else:
        first_file = Path(uploaded_files[0])
        folder_path = first_file.parent
        if folder_path.name in ["images", "transcript", "transcripts"]:
            folder_path = folder_path.parent
        _ai_folder_path = str(folder_path)

    # Separate image and transcript files from uploaded files
    image_files = []
    transcript_map = {}

    for file_path in uploaded_files:
        path = Path(file_path)
        if path.suffix.lower() == ".jpg":
            image_files.append(path)
        elif path.suffix.lower() == ".txt":
            # Map transcript by base name (without extension)
            transcript_map[path.stem] = path

    image_files = sorted(image_files)

    if not image_files:
        return (
            pd.DataFrame({"Errore": ["Nessun file .jpg trovato"]}),
            pd.DataFrame(),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            "Errore: Nessun .jpg",
        )

    results, pages, details = [], [], []

    try:
        client = get_client()
    except Exception as e:
        return (
            pd.DataFrame({"Errore": ["Errore Inizializzazione Client"]}),
            pd.DataFrame(),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            f"Errore: {str(e)}",
        )

    for img_path in progress.tqdm(image_files, desc="Elaborazione immagini"):
        try:
            base_name = img_path.stem
            transcript = ""
            has_transcript = "No"

            # Check if there's a matching transcript file
            if base_name in transcript_map:
                transcript_path = transcript_map[base_name]
                with open(transcript_path, "r", encoding="utf-8") as f:
                    transcript = f.read().strip()
                has_transcript = "Yes"

            image = Image.open(img_path)
            buffered = BytesIO()
            image.save(buffered, format="JPEG")
            img_base64 = base64.b64encode(buffered.getvalue()).decode()

            base_prompt = """Analyze this manuscript page. Extract the following information and RESPOND IN ITALIAN:
1. Description
2. Lines (count)
3. Text coverage (0-100)
4. Material
5. Dimensions
6. Condition
7. Layout
8. Script
9. Decorations
10. Date
11. Author
12. Incipit
13. Explicit
14. Names
15. Work type

Format EXACTLY as (keep field names in English, but values in Italian):
Description: [text in Italian]
Lines: [number]
Text coverage: [number]
Material: [type in Italian]
Dimensions: [size]
Condition: [state in Italian]
Layout: [description in Italian]
Script: [type in Italian]
Decorations: [list in Italian]
Date: [date or none]
Author: [name or none]
Incipit: [words or none]
Explicit: [words or none]
Names: [list or none]
Work type: [genre in Italian]"""

            if transcript:
                base_prompt = f"Transcription: {transcript}\n\n{base_prompt}"

            completion = client.chat.completions.create(
                model="Qwen/Qwen3-VL-8B-Instruct",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": base_prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{img_base64}"
                                },
                            },
                        ],
                    }
                ],
            )
            response = completion.choices[0].message.content

            parsed = {}
            keys = [
                "Description",
                "Lines",
                "Text coverage",
                "Material",
                "Dimensions",
                "Condition",
                "Layout",
                "Script",
                "Decorations",
                "Date",
                "Author",
                "Incipit",
                "Explicit",
                "Names",
                "Work type",
            ]
            for k in keys:
                parsed[k] = ""

            for line in response.split("\n"):
                for key in parsed:
                    if line.startswith(f"{key}:"):
                        parsed[key] = line.split(":", 1)[1].strip()

            item = {k: parsed.get(k, "") for k in keys}
            # Rename for display
            item["Text Coverage"] = item.pop("Text coverage")
            item["Work Type"] = item.pop("Work type")

            if has_transcript == "Yes":
                pages.append(item)
            else:
                # For details, exclude text-specific fields
                detail_item = {
                    k: v
                    for k, v in item.items()
                    if k not in ["Date", "Author", "Incipit", "Explicit", "Names"]
                }
                details.append(detail_item)

        except Exception as e:
            details.append({"Description": f"ERRORE: {str(e)}"})

    pages_df = pd.DataFrame(pages)
    if not pages_df.empty:
        pages_df.insert(0, "Pagina", range(1, len(pages_df) + 1))

    details_df = pd.DataFrame(details)
    if not details_df.empty:
        details_df.insert(0, "Dettaglio", range(1, len(details_df) + 1))

    summary = create_document_summary(pages, details)
    return (
        pages_df,
        details_df,
        gr.update(visible=True),
        gr.update(value=summary, visible=True),
        gr.update(visible=True),  # XML generation button
        "Completato",
    )


def process_folder_cv_wrapper(uploaded_files):
    """Wrapper to handle directory upload for CV processing"""
    print(f"[DEBUG] ===== process_folder_cv_wrapper CALLED =====")

    if not uploaded_files:
        return pd.DataFrame({"Errore": ["Caricare una cartella"]})

    # Convert to list if not already
    if not isinstance(uploaded_files, list):
        uploaded_files = [uploaded_files]

    print(f"[DEBUG] {len(uploaded_files)} files uploaded")

    # Gradio uploads each file to a separate temp directory
    # We need to pass the actual file paths, not a folder path
    return app_cv.process_folder_cv_from_files(uploaded_files)


def generate_xml_from_ai(pages_df, details_df):
    """Generate XML from AI analysis dataframes"""
    global _ai_folder_path

    if not _ai_folder_path or not os.path.exists(_ai_folder_path):
        return "Errore: Percorso cartella non trovato", gr.update(visible=False)

    folder = Path(_ai_folder_path)
    xml_files = list(folder.glob("*.xml"))
    if not xml_files:
        return "Errore: File XML non trovato nella cartella", gr.update(visible=False)

    # Extract data from dataframes
    ai_data = {}

    # Process pages dataframe
    if pages_df is not None and len(pages_df) > 0:
        # Convert to pandas DataFrame if it's not already
        if not isinstance(pages_df, pd.DataFrame):
            pages_df = pd.DataFrame(pages_df)

        # Extract most common values or first occurrence
        if "Date" in pages_df.columns:
            dates = [d for d in pages_df["Date"].dropna() if d and d != "none"]
            ai_data["Datazione"] = dates[0] if dates else "nd"

        if "Material" in pages_df.columns:
            materials = [m for m in pages_df["Material"].dropna() if m]
            ai_data["Materiale"] = materials[0] if materials else "nd"

        if "Layout" in pages_df.columns:
            layouts = [l for l in pages_df["Layout"].dropna() if l]
            ai_data["Mise en page / Layout"] = layouts[0] if layouts else "nd"

        if "Decorations" in pages_df.columns:
            decorations = [d for d in pages_df["Decorations"].dropna() if d]
            ai_data["Decorazioni"] = decorations[0] if decorations else "nd"

        if "Author" in pages_df.columns:
            authors = [a for a in pages_df["Author"].dropna() if a and a != "none"]
            ai_data["Autori"] = " | ".join(set(authors)) if authors else "nd"

        if "Incipit" in pages_df.columns:
            incipits = [i for i in pages_df["Incipit"].dropna() if i and i != "none"]
            ai_data["Incipit"] = incipits[0] if incipits else "nd"

        if "Explicit" in pages_df.columns:
            explicits = [e for e in pages_df["Explicit"].dropna() if e and e != "none"]
            ai_data["Explicit"] = explicits[0] if explicits else "nd"

    # Generate corrected XML
    corrections = {k: True for k in ai_data.keys()}

    try:
        xml_content = app_cv.generate_corrected_xml(str(xml_files[0]), corrections, ai_data)
        if xml_content:
            import tempfile

            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".xml", delete=False, encoding="utf-8"
            ) as f:
                f.write(xml_content)
                temp_path = f.name
            return (
                "✅ XML generato con successo dall'analisi AI!",
                gr.update(value=temp_path, visible=True),
            )
        else:
            return "❌ Errore nella generazione XML", gr.update(visible=False)
    except Exception as e:
        return f"❌ Errore: {str(e)}", gr.update(visible=False)


# ==========================
# S3 PROCESSING WRAPPERS
# ==========================


def process_cv_with_source(upload_source, local_files, s3_folder, progress=gr.Progress()):
    """Process CV analysis from local or S3 source"""
    temp_dir = None
    try:
        if upload_source == "Seleziona da S3":
            if not s3_folder:
                return pd.DataFrame({"Errore": ["Seleziona una cartella S3"]})

            progress(0, desc="Download da S3...")
            files = download_s3_files(s3_folder, progress)
            if files:
                temp_dir = Path(files[0]).parent.parent

            if not files:
                return pd.DataFrame({"Errore": ["Errore download S3"]})
        else:
            if not local_files:
                return pd.DataFrame({"Errore": ["Caricare una cartella"]})
            files = local_files

        progress(0.3, desc="Analisi in corso...")
        result = process_folder_cv_wrapper(files)
        return result
    except Exception as e:
        return pd.DataFrame({"Errore": [f"Errore: {str(e)}"]})
    finally:
        if temp_dir and upload_source == "Seleziona da S3":
            s3_utils.cleanup_temp_directory(temp_dir)


def process_ai_with_source(upload_source, local_files, s3_folder, progress=gr.Progress()):
    """Process AI analysis from local or S3 source"""
    temp_dir = None
    try:
        if upload_source == "Seleziona da S3":
            if not s3_folder:
                return (
                    pd.DataFrame({"Errore": ["Seleziona una cartella S3"]}),
                    pd.DataFrame(),
                    gr.update(visible=False),
                    gr.update(visible=False),
                    gr.update(visible=False),
                    "Errore: Nessuna cartella S3 selezionata"
                )

            progress(0, desc="Download da S3...")
            files = download_s3_files(s3_folder, progress)
            if files:
                temp_dir = Path(files[0]).parent.parent

            if not files:
                return (
                    pd.DataFrame({"Errore": ["Errore download S3"]}),
                    pd.DataFrame(),
                    gr.update(visible=False),
                    gr.update(visible=False),
                    gr.update(visible=False),
                    "Errore download S3"
                )
        else:
            files = local_files

        progress(0.3, desc="Analisi AI in corso...")
        return process_folder_ai(files, progress)
    except Exception as e:
        return (
            pd.DataFrame({"Errore": [f"Errore: {str(e)}"]}),
            pd.DataFrame(),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            f"Errore: {str(e)}"
        )
    finally:
        if temp_dir and upload_source == "Seleziona da S3":
            s3_utils.cleanup_temp_directory(temp_dir)


def generate_xml_wrapper(uploaded_files, table_data):
    """Wrapper to handle directory upload for XML generation"""
    if not uploaded_files:
        return "Errore: Nessuna cartella caricata", gr.update(visible=False)

    # Convert to list if not already
    if not isinstance(uploaded_files, list):
        uploaded_files = [uploaded_files]

    # Find the root folder by looking for the XML file
    xml_file = None
    for file_path in uploaded_files:
        if Path(file_path).suffix.lower() == ".xml":
            xml_file = Path(file_path)
            break

    if xml_file:
        # Root folder is where the XML file is located
        folder_path = xml_file.parent
    else:
        # Fallback: find common parent and check for subdirectories
        first_file = Path(uploaded_files[0])
        folder_path = first_file.parent

        # Check if we're inside a subdirectory like images/ or transcript/
        # If so, go up one level to get the root folder
        if folder_path.name in ["images", "transcript", "transcripts"]:
            folder_path = folder_path.parent

    msg, xml_content = app_cv.generate_corrected_xml_from_table(
        str(folder_path), table_data
    )
    if xml_content:
        import tempfile

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".xml", delete=False, encoding="utf-8"
        ) as f:
            f.write(xml_content)
            temp_path = f.name
        return msg, gr.update(value=temp_path, visible=True)
    else:
        return msg, gr.update(visible=False)


# ==========================================
# 2. INTERFACCIA GRADIO
# ==========================================

custom_theme = gr.themes.Base(
    primary_hue=gr.themes.Color(
        "#D784E3",
        "#D784E3",
        "#D784E3",
        "#D784E3",
        "#D784E3",
        "#D784E3",
        "#D784E3",
        "#D784E3",
        "#D784E3",
        "#D784E3",
        "#D784E3",
    ),
)

with gr.Blocks(title="Clarch Suite", fill_height=True) as demo:
    # --- SELEZIONE MODALITÀ ---
    gr.Markdown("### Scegli la modalità operativa")
    with gr.Row():
        btn_validator = gr.Button(
            "Estrazione Immediata", variant="secondary", size="lg"
        )
        btn_ai = gr.Button("Ricerca Profonda", variant="primary", size="lg")

    # ==========================
    # MODALITÀ 1: VALIDATORE XML
    # ==========================
    with gr.Group(visible=True) as group_validator:
        # Upload source selector
        upload_source_val = gr.Radio(
            choices=["Carica da computer", "Seleziona da S3"],
            value="Carica da computer",
            label="Origine caricamento"
        )

        # Local upload (visible by default)
        folder_val = gr.File(
            label="Carica cartella manoscritto",
            file_count="directory",
            visible=True
        )

        # S3 selection (hidden by default)
        with gr.Row(visible=False) as s3_controls_val:
            s3_folder_dropdown_val = gr.Dropdown(
                choices=[],
                label="Seleziona cartella S3",
                interactive=True
            )
            refresh_s3_val = gr.Button("Aggiorna", size="sm")

        with gr.Row():
            submit_val = gr.Button("Avvia Analisi", variant="primary")

        table_val = gr.Dataframe(
            label="Risultati (Spunta 'Accetta' per correggere)",
            interactive=True,
            wrap=True,
            datatype=["str", "str", "str", "str", "str", "bool"],
            column_widths=["15%", "20%", "25%", "15%", "10%", "15%"],
            row_count=(
                8,
                "fixed",
            ),  # Mostra sempre 8 righe (incipit ed explicit separati)
        )

        with gr.Row():
            gen_xml_btn = gr.Button("Genera XML Corretto", variant="secondary")

        out_msg_val = gr.Textbox(label="Output", interactive=False)
        xml_download = gr.File(label="Scarica XML", interactive=False, visible=False)

        # Callbacks Validator
        submit_val.click(
            fn=process_cv_with_source,
            inputs=[upload_source_val, folder_val, s3_folder_dropdown_val],
            outputs=table_val
        )

        gen_xml_btn.click(
            fn=generate_xml_wrapper,
            inputs=[folder_val, table_val],
            outputs=[out_msg_val, xml_download],
        )

    # ==========================
    # MODALITÀ 2: AI ANALYZER
    # ==========================
    with gr.Group(visible=False) as group_ai:
        # Upload source selector
        upload_source_ai = gr.Radio(
            choices=["Carica da computer", "Seleziona da S3"],
            value="Carica da computer",
            label="Origine caricamento"
        )

        # Local upload (visible by default)
        folder_ai = gr.File(
            label="Carica cartella manoscritto",
            file_count="directory",
            visible=True
        )

        # S3 selection (hidden by default)
        with gr.Row(visible=False) as s3_controls_ai:
            s3_folder_dropdown_ai = gr.Dropdown(
                choices=[],
                label="Seleziona cartella S3",
                interactive=True
            )
            refresh_s3_ai = gr.Button("Aggiorna", size="sm")

        with gr.Row():
            submit_ai = gr.Button("Avvia Analisi", variant="primary")

        status_ai = gr.Textbox(label="Stato", value="Pronto", interactive=False)
        summary_ai = gr.Markdown(value="## Riepilogo\n*In attesa...*", visible=False)

        with gr.Tabs(visible=False) as tabs_ai:
            with gr.Tab("Pagine"):
                df_pages_ai = gr.Dataframe(
                    label="Analisi Pagine", wrap=True, interactive=True
                )
            with gr.Tab("Dettagli"):
                df_details_ai = gr.Dataframe(
                    label="Elementi Non Testuali", wrap=True, interactive=True
                )

        with gr.Row():
            gen_xml_ai_btn = gr.Button("Genera XML da Analisi AI", variant="secondary", visible=False)

        out_msg_ai = gr.Textbox(label="Output", interactive=False, visible=False)
        xml_download_ai = gr.File(label="Scarica XML", interactive=False, visible=False)

        # Callbacks AI
        def start_ai():
            return (
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                "Elaborazione in corso...",
            )

        submit_ai.click(fn=start_ai, outputs=[tabs_ai, summary_ai, gen_xml_ai_btn, status_ai]).then(
            fn=process_ai_with_source,
            inputs=[upload_source_ai, folder_ai, s3_folder_dropdown_ai],
            outputs=[df_pages_ai, df_details_ai, tabs_ai, summary_ai, gen_xml_ai_btn, status_ai],
        )

        gen_xml_ai_btn.click(
            fn=generate_xml_from_ai,
            inputs=[df_pages_ai, df_details_ai],
            outputs=[out_msg_ai, xml_download_ai],
        )

    # --- NAVIGAZIONE ---
    def show_validator():
        return gr.update(visible=True), gr.update(visible=False)

    def show_ai():
        return gr.update(visible=False), gr.update(visible=True)

    btn_validator.click(show_validator, outputs=[group_validator, group_ai])
    btn_ai.click(show_ai, outputs=[group_validator, group_ai])

    # --- S3 EVENT HANDLERS ---
    # CV mode - toggle upload source
    upload_source_val.change(
        fn=toggle_upload_source_val,
        inputs=upload_source_val,
        outputs=[folder_val, s3_controls_val]
    )

    # CV mode - refresh S3 folders
    refresh_s3_val.click(
        fn=refresh_s3_folders_single,
        outputs=s3_folder_dropdown_val
    )

    # AI mode - toggle upload source
    upload_source_ai.change(
        fn=toggle_upload_source_ai,
        inputs=upload_source_ai,
        outputs=[folder_ai, s3_controls_ai]
    )

    # AI mode - refresh S3 folders
    refresh_s3_ai.click(
        fn=refresh_s3_folders_single,
        outputs=s3_folder_dropdown_ai
    )

    # Load S3 folders on app startup
    demo.load(
        fn=load_s3_folders,
        outputs=[s3_folder_dropdown_val, s3_folder_dropdown_ai]
    )

if __name__ == "__main__":
    # Get configuration from environment variables
    server_name = os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0")
    server_port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    share_enabled = os.environ.get("GRADIO_SHARE", "false").lower() == "true"

    demo.launch(
        server_name=server_name,
        server_port=server_port,
        share=share_enabled,
        theme=custom_theme,
        css="footer {display: none !important;}",
        footer_links=[],
        favicon_path=None,
        ssl_verify=False,
    )
