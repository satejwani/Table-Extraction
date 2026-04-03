from table_creator.table_extractor import TableExtraction
import streamlit as st
import base64
from PIL import Image
import os
import cv2
import numpy as np
import tempfile
import traceback
import pandas as pd
from datetime import datetime
from pathlib import Path

def convert_pdf_to_images(pdf_path: str, dpi: int = 200) -> list:
    """
    Convert every page of a PDF to a PIL Image.
    Tries pdf2image (poppler) first; falls back to PyMuPDF (fitz) if unavailable.

    Args:
        pdf_path: Path to the PDF file
        dpi: Resolution for rasterisation (higher = better OCR, slower)

    Returns:
        List of PIL Images, one per page
    """
    # ── Attempt 1: pdf2image (requires poppler) ──────────────────────────────
    try:
        from pdf2image import convert_from_path
        images = convert_from_path(pdf_path, dpi=dpi)
        return images
    except Exception:
        pass

    # ── Attempt 2: PyMuPDF ───────────────────────────────────────────────────
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(pdf_path)
        images = []
        zoom = dpi / 72  # 72 is PDF default DPI
        mat = fitz.Matrix(zoom, zoom)
        for page in doc:
            pix = page.get_pixmap(matrix=mat, alpha=False)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            images.append(img)
        doc.close()
        return images
    except Exception:
        pass

    raise RuntimeError(
        "Cannot convert PDF — please install pdf2image+poppler or PyMuPDF.\n"
        "  pip install pdf2image pymupdf"
    )


# Load models only once
if 'tab_ext' not in st.session_state:
    st.session_state.tab_ext = TableExtraction()
    print('Models loaded.')


def process_image(imgpath):
    return st.session_state.tab_ext.detect(imgpath)


def save_tables_to_excel(table_data: list, source_filename: str) -> str:
    """
    Automatically save all extracted tables to an Excel file in the project outputs directory.
    Each table gets two sheets: Raw Data and Enhanced Data.

    Args:
        table_data: List of (raw_df, enhanced_df) tuples from the extractor
        source_filename: Original uploaded filename (used to name the output file)

    Returns:
        Full path to the saved Excel file
    """
    # Create outputs directory next to this script
    outputs_dir = Path(__file__).parent / "outputs"
    outputs_dir.mkdir(exist_ok=True)

    # Use the source image filename as the Excel filename
    base_name = Path(source_filename).stem
    excel_path = outputs_dir / f"{base_name}.xlsx"

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        for idx, (raw_df, enhanced_df) in enumerate(table_data):
            table_num = idx + 1

            # Drop internal coordinate columns before saving
            coord_cols = ["row_min_x", "row_max_x", "row_min_y", "row_max_y"]

            raw_export = raw_df.drop(
                columns=[c for c in coord_cols if c in raw_df.columns],
                errors="ignore"
            )
            enhanced_export = enhanced_df.drop(
                columns=[c for c in coord_cols if c in enhanced_df.columns],
                errors="ignore"
            )

            raw_export.to_excel(writer, sheet_name=f"Table{table_num}_Raw", index=False)
            enhanced_export.to_excel(writer, sheet_name=f"Table{table_num}_Enhanced", index=False)

    return str(excel_path)

def draw_bounding_boxes(image, bboxes):
    """Draw multiple bounding boxes on the image with labels"""
    img_array = np.array(image)
    if len(img_array.shape) == 3:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    # Different colors for different tables
    colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
    
    for idx, bbox in enumerate(bboxes):
        x_min, y_min, x_max, y_max = bbox
        color = colors[idx % len(colors)]
        
        # Draw rectangle
        cv2.rectangle(img_array, (x_min, y_min), (x_max, y_max), color, 3)
        
        # Add label
        label = f"Table {idx + 1}"
        font_scale = 0.8
        thickness = 2
        (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        
        # Draw label background
        cv2.rectangle(img_array, (x_min, y_min - text_height - 10), (x_min + text_width + 10, y_min), color, -1)
        cv2.putText(img_array, label, (x_min + 5, y_min - 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
    
    if len(img_array.shape) == 3:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
    
    return Image.fromarray(img_array)


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Advanced Table Detection and OCR",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Dark minimal CSS
st.markdown("""
    <style>
        /* ── Global dark background ── */
        .stApp {
            background-color: #0e1117;
            color: #fafafa;
        }

        /* ── Hide default Streamlit header/footer ── */
        #MainMenu, footer, header { visibility: hidden; }

        /* ── Main content padding ── */
        .block-container {
            padding-top: 3rem;
            padding-bottom: 3rem;
            max-width: 760px;
        }

        /* ── Title ── */
        .app-title {
            font-size: 2.2rem;
            font-weight: 700;
            color: #ffffff;
            margin-bottom: 0.25rem;
            line-height: 1.2;
        }

        /* ── Section headers ── */
        .section-header {
            font-size: 1rem;
            font-weight: 600;
            color: #a0aec0;
            margin: 1.5rem 0 0.75rem 0;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        /* ── File uploader ── */
        [data-testid="stFileUploader"] {
            background-color: #1a1f2e;
            border: 1.5px dashed #2d3748;
            border-radius: 10px;
            padding: 0.5rem;
        }
        [data-testid="stFileUploader"]:hover {
            border-color: #4a5568;
        }

        /* ── Info / success / warning boxes ── */
        [data-testid="stAlert"] {
            background-color: #1a1f2e;
            border-radius: 8px;
            border: 1px solid #2d3748;
        }

        /* ── Dataframe ── */
        [data-testid="stDataFrame"] {
            border-radius: 8px;
            overflow: hidden;
        }

        /* ── Tabs ── */
        .stTabs [data-baseweb="tab-list"] {
            background-color: #1a1f2e;
            border-radius: 8px;
            padding: 4px;
            gap: 4px;
        }
        .stTabs [data-baseweb="tab"] {
            color: #a0aec0;
            border-radius: 6px;
            padding: 6px 20px;
            font-weight: 500;
        }
        .stTabs [data-baseweb="tab"][aria-selected="true"] {
            background-color: #2d3748;
            color: #ffffff;
        }

        /* ── Buttons ── */
        .stDownloadButton > button {
            background-color: #1a1f2e;
            border: 1px solid #2d3748;
            color: #e2e8f0;
            border-radius: 8px;
            font-weight: 500;
            width: 100%;
        }
        .stDownloadButton > button:hover {
            background-color: #2d3748;
            border-color: #4a5568;
        }

        /* ── Selectbox ── */
        [data-testid="stSelectbox"] > div > div {
            background-color: #1a1f2e;
            border: 1px solid #2d3748;
            border-radius: 8px;
            color: #e2e8f0;
        }

        /* ── Spinner ── */
        .stSpinner > div {
            border-top-color: #63b3ed !important;
        }

        /* ── Divider ── */
        hr {
            border-color: #2d3748;
        }

        /* ── Code blocks ── */
        .stCode {
            background-color: #1a1f2e !important;
        }
    </style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
if 'is_expanded' not in st.session_state:
    st.session_state.is_expanded = False
if 'selected_table_idx' not in st.session_state:
    st.session_state.selected_table_idx = 0
if 'upscale' not in st.session_state:
    st.session_state.upscale = True
if 'target_dpi' not in st.session_state:
    st.session_state.target_dpi = 300
if 'preprocess' not in st.session_state:
    st.session_state.preprocess = True

# ── Title ─────────────────────────────────────────────────────────────────────
st.markdown('<p class="app-title">Advanced Table Detection and OCR</p>', unsafe_allow_html=True)

# ── File upload ───────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload an image or PDF containing table(s)",
    type=['png', 'jpg', 'jpeg', 'pdf']
)

# Process the uploaded file
if uploaded_file is not None:
    is_pdf = uploaded_file.name.lower().endswith('.pdf')

    with st.spinner('🔄 Processing your document...'):
        # ── Save upload to a temp file ────────────────────────────────────────
        suffix = '.pdf' if is_pdf else '.jpg'
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            temp_path = tmp_file.name

        try:
            # ── Convert PDF pages → temp image files ─────────────────────────
            if is_pdf:
                st.info("📄 PDF detected — converting pages to images...")
                pdf_page_images = convert_pdf_to_images(temp_path, dpi=200)
                num_pages = len(pdf_page_images)
                st.info(f"📑 Found {num_pages} page(s). Scanning for tables...")

                # Save each page as a temp jpg and run detection
                page_temp_paths = []
                for i, page_img in enumerate(pdf_page_images):
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as pf:
                        page_img.save(pf.name, 'JPEG', quality=95)
                        page_temp_paths.append(pf.name)

                # Collect results from all pages
                all_table_data = []
                all_bboxes     = []
                page_images    = []  # PIL image per page that had tables
                page_indices   = []  # which page number each result came from

                for page_idx, (page_path, page_img) in enumerate(
                    zip(page_temp_paths, pdf_page_images)
                ):
                    td, bx = process_image(page_path)
                    if td:
                        all_table_data.extend(td)
                        all_bboxes.extend(bx)
                        page_images.append(page_img)
                        page_indices.extend([page_idx + 1] * len(td))

                # Cleanup page temp files
                for p in page_temp_paths:
                    try: os.unlink(p)
                    except: pass

                # Use first page with tables for the preview image
                preview_image = page_images[0] if page_images else pdf_page_images[0]
                table_data = all_table_data
                bboxes = all_bboxes

            else:
                # ── Standard image path ───────────────────────────────────────
                preview_image = Image.open(uploaded_file)
                table_data, bboxes = process_image(temp_path)
                page_indices = [1] * len(table_data)

            # ── Display results ───────────────────────────────────────────────
            if not table_data or len(table_data) == 0:
                st.error("❌ No tables detected. Please upload a document containing tables.")
            else:
                num_tables = len(table_data)
                st.success(f"✅ Successfully detected {num_tables} table(s)!")

                # AUTO-SAVE TO EXCEL
                try:
                    saved_path = save_tables_to_excel(table_data, uploaded_file.name)
                    st.info(
                        f"💾 **Auto-saved to Excel:** `{saved_path}`  \n"
                        f"Each table has a *Raw* sheet and an *Enhanced* sheet."
                    )
                except Exception as save_err:
                    st.warning(f"⚠️ Could not auto-save Excel file: {save_err}")

                # Store state
                st.session_state.all_tables = table_data
                st.session_state.bboxes     = bboxes

                # Draw bounding boxes on preview image
                marked_image = draw_bounding_boxes(preview_image, bboxes if not is_pdf else
                    [bboxes[i] for i, pi in enumerate(page_indices) if pi == page_indices[0]])
                st.session_state.marked_image = marked_image

                st.divider()
                st.markdown("**📍 Detected Tables**")
                st.image(marked_image, use_container_width=True)

                # Table selector
                st.divider()
                if num_tables > 1:
                    st.markdown("**🔍 Select Table to View**")
                    label_fn = (
                        (lambda x: f"Table {x+1} (Page {page_indices[x]})")
                        if is_pdf else
                        (lambda x: f"Table {x+1}")
                    )
                    selected_table = st.selectbox(
                        "Choose a table:",
                        options=list(range(num_tables)),
                        format_func=label_fn,
                        key="table_selector"
                    )
                    st.session_state.selected_table_idx = selected_table
                else:
                    st.session_state.selected_table_idx = 0

                raw_df, cleaned_df = table_data[st.session_state.selected_table_idx]

                st.divider()
                st.markdown(f"**📄 Table {st.session_state.selected_table_idx + 1} — Extracted Data**")

                tabs = st.tabs(["🔢 Raw Data", "✨ Enhanced Data"])

                with tabs[0]:
                    st.dataframe(raw_df, use_container_width=True, height=400)
                    st.markdown("**Copy HTML**")
                    html_raw = raw_df.to_html(index=False)
                    st.code(html_raw, language="html")

                with tabs[1]:
                    st.caption("Enhanced version with improved formatting and structure.")
                    st.dataframe(cleaned_df, use_container_width=True, height=400)
                    st.markdown("**Copy HTML**")
                    html_enhanced = cleaned_df.to_html(index=False)
                    st.code(html_enhanced, language="html")

                # Download single table
                st.divider()
                st.markdown(f"**💾 Download Table {st.session_state.selected_table_idx + 1}**")
                download_cols = st.columns([1, 0.1, 1])

                with download_cols[0]:
                    csv = raw_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Raw Data",
                        data=csv,
                        file_name=f"table_{st.session_state.selected_table_idx + 1}_raw_data.csv",
                        mime="text/csv",
                        use_container_width=True,
                        key=f"raw_download_{st.session_state.selected_table_idx}"
                    )

                with download_cols[2]:
                    csv = cleaned_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Enhanced Data ⭐",
                        data=csv,
                        file_name=f"table_{st.session_state.selected_table_idx + 1}_enhanced_data.csv",
                        mime="text/csv",
                        use_container_width=True,
                        key=f"enhanced_download_{st.session_state.selected_table_idx}"
                    )

                # Download all tables
                if num_tables > 1:
                    st.divider()
                    st.markdown("**📦 Download All Tables**")

                    all_tables_raw, all_tables_enhanced = [], []
                    for idx, (raw, enhanced) in enumerate(table_data):
                        raw_copy      = raw.copy()
                        enhanced_copy = enhanced.copy()
                        label = f"Table {idx+1} (Page {page_indices[idx]})" if is_pdf else f"Table {idx+1}"
                        raw_copy.insert(0, 'Table_Number', label)
                        enhanced_copy.insert(0, 'Table_Number', label)
                        all_tables_raw.append(raw_copy)
                        all_tables_enhanced.append(enhanced_copy)

                    combined_raw      = pd.concat(all_tables_raw,      ignore_index=True)
                    combined_enhanced = pd.concat(all_tables_enhanced,  ignore_index=True)

                    download_all_cols = st.columns([1, 0.1, 1])
                    with download_all_cols[0]:
                        st.download_button(
                            label=f"📥 Download All {num_tables} Tables (Raw)",
                            data=combined_raw.to_csv(index=False),
                            file_name="all_tables_raw_data.csv",
                            mime="text/csv",
                            use_container_width=True,
                            key="all_raw_download"
                        )
                    with download_all_cols[2]:
                        st.download_button(
                            label=f"📥 Download All {num_tables} Tables (Enhanced) ⭐",
                            data=combined_enhanced.to_csv(index=False),
                            file_name="all_tables_enhanced_data.csv",
                            mime="text/csv",
                            use_container_width=True,
                            key="all_enhanced_download"
                        )

        except Exception as e:
            st.error(f"❌ Error processing document: {str(e)}")
            st.error(f"Details: {traceback.format_exc()}")

        finally:
            try: os.unlink(temp_path)
            except: pass
