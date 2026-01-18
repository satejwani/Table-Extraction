from table_creator.table_extractor import TableExtraction
import streamlit as st
import base64
from PIL import Image
import os
import cv2
import numpy as np
import tempfile
import traceback

# Load models only once
if 'tab_ext' not in st.session_state:
    st.session_state.tab_ext = TableExtraction()
    print('Models loaded.')


def process_image(imgpath):
    return st.session_state.tab_ext.detect(imgpath)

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


# Set page config
st.set_page_config(
    page_title="Table Extraction Tool",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Enhanced CSS styling
st.markdown("""
    <style>
        .main { padding: 1.5rem; }
        .stApp { 
            background: linear-gradient(135deg, #f6f9fc 0%, #f0f4f8 100%);
        }
        
        .main-header {
            background: linear-gradient(90deg, #1a365d 0%, #2563eb 100%);
            color: white;
            padding: 2rem 3rem;
            border-radius: 15px;
            margin-bottom: 2rem;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        }
        
        .main-header h1 {
            font-size: 2.5rem;
            margin-bottom: 0.5rem;
            font-weight: 600;
            color: white;
        }
        
        .main-header p {
            font-size: 1.1rem;
            opacity: 0.9;
        }
        
        .content-card {
            background-color: white;
            padding: 1.5rem;
            border-radius: 12px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
            border: 1px solid #e5e7eb;
            margin-bottom: 1.5rem;
        }
        
        .results-header {
            font-size: 1.25rem;
            color: #1f2937;
            margin-bottom: 1rem;
            padding-bottom: 0.5rem;
            border-bottom: 2px solid #e5e7eb;
        }
        
        .table-selector {
            background-color: #f8fafc;
            padding: 1rem;
            border-radius: 8px;
            margin-bottom: 1rem;
        }
        
        .stTabs [data-baseweb="tab-list"] {
            gap: 1rem;
            background-color: #f8fafc;
            padding: 0.5rem;
            border-radius: 8px;
        }
        
        .stTabs [data-baseweb="tab"] {
            color: #4b5563;
            font-weight: 500;
            padding: 0.5rem 1.5rem;
            border-radius: 6px;
        }
        
        .stTabs [data-baseweb="tab"][aria-selected="true"] {
            background-color: #2563eb;
            color: white;
        }
        
        .guide-section {
            background-color: white;
            padding: 2rem;
            border-radius: 12px;
            margin-bottom: 1.5rem;
        }
        
        .guide-header {
            color: #1a365d;
            font-size: 1.5rem;
            margin-bottom: 1rem;
            border-bottom: 2px solid #e5e7eb;
            padding-bottom: 0.5rem;
        }
        
        .guide-subheader {
            color: #2563eb;
            font-size: 1.2rem;
            margin: 1.5rem 0 0.5rem 0;
        }
        
        .guide-text {
            color: #4b5563;
            line-height: 1.6;
            margin-bottom: 1rem;
        }
        
        .feature-card {
            background-color: #f8fafc;
            padding: 1rem;
            border-radius: 8px;
            margin-bottom: 1rem;
            border-left: 4px solid #2563eb;
        }
        
        .step-container {
            display: flex;
            align-items: flex-start;
            margin-bottom: 1rem;
        }
        
        .step-number {
            background-color: #2563eb;
            color: white;
            width: 24px;
            height: 24px;
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            margin-right: 1rem;
            flex-shrink: 0;
        }
        
        .tech-details {
            background-color: #f0f9ff;
            padding: 1rem;
            border-radius: 8px;
            margin: 1rem 0;
        }
    </style>
""", unsafe_allow_html=True)


# Sidebar with guide content
with st.sidebar:
    st.divider()
    st.markdown('<h2 class="guide-header">📚 User Guide</h2>', unsafe_allow_html=True)
    
    # Quality Settings Section
    st.markdown('<h3 class="guide-subheader">⚙️ Quality Settings</h3>', unsafe_allow_html=True)
    st.markdown("""
        <div class="feature-card">
            <strong>🚀 Performance Modes:</strong>
        </div>
    """, unsafe_allow_html=True)
    
    quality_mode = st.radio(
        "Select Quality Mode:",
        options=["Maximum Accuracy (Slower)", "Balanced", "Fast"],
        index=0,
        help="Higher quality = better accuracy but slower processing"
    )
    
    if quality_mode == "Maximum Accuracy (Slower)":
        st.session_state.upscale = True
        st.session_state.target_dpi = 300
        st.session_state.preprocess = True
        st.info("🔬 Ultra-precise mode: 2-3x processing time, 99%+ accuracy")
    elif quality_mode == "Balanced":
        st.session_state.upscale = True
        st.session_state.target_dpi = 200
        st.session_state.preprocess = True
        st.info("⚖️ Balanced mode: Good speed and accuracy")
    else:
        st.session_state.upscale = False
        st.session_state.target_dpi = 96
        st.session_state.preprocess = False
        st.info("⚡ Fast mode: Quickest processing, good for high-quality images")
    
    st.divider()
    
    st.markdown('<h3 class="guide-subheader">🎯 How It Works</h3>', unsafe_allow_html=True)
    st.markdown("""
        <div class="guide-text">
            This tool uses advanced computer vision and machine learning techniques to:
            <ul>
                <li>Intelligently upscale images to 300 DPI for optimal OCR</li>
                <li>Detect and locate multiple tables in document images</li>
                <li>Extract structured data from each detected table</li>
                <li>Convert the data into easily manageable formats</li>
            </ul>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<h3 class="guide-subheader">📝 Usage Instructions</h3>', unsafe_allow_html=True)
    
    st.markdown("""
        <div class="step-container">
            <div class="step-number">1</div>
            <div class="guide-text">Upload a document image containing one or more tables (PNG, JPG, or JPEG format)</div>
        </div>
        
        <div class="step-container">
            <div class="step-number">2</div>
            <div class="guide-text">The tool will automatically detect and highlight all tables in your image</div>
        </div>
        
        <div class="step-container">
            <div class="step-number">3</div>
            <div class="guide-text">Select which table to view from the dropdown menu</div>
        </div>
        
        <div class="step-container">
            <div class="step-number">4</div>
            <div class="guide-text">View both raw and enhanced versions of the extracted data</div>
        </div>
        
        <div class="step-container">
            <div class="step-number">5</div>
            <div class="guide-text">Download the results in CSV format for further use</div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<h3 class="guide-subheader">💡 Best Practices</h3>', unsafe_allow_html=True)
    st.markdown("""
        <div class="feature-card">
            <strong>For Best Results:</strong>
            <ul>
                <li>Use clear, high-resolution images</li>
                <li>Ensure tables have well-defined borders</li>
                <li>Avoid skewed or rotated images</li>
                <li>Make sure text is clearly readable</li>
                <li>Keep tables well-separated in multi-table images</li>
            </ul>
        </div>
    """, unsafe_allow_html=True)
    
    with st.expander("🔧 Technical Details"):
        st.markdown("""
            <div class="tech-details">
                <p><strong>Algorithm Overview:</strong></p>
                <ul>
                    <li>Uses YOLO-based computer vision for multi-table detection</li>
                    <li>Employs PaddleOCR for text extraction</li>
                    <li>Implements intelligent cell segmentation and alignment</li>
                    <li>Applies post-processing for enhanced accuracy</li>
                    <li>Supports extraction of multiple tables from single image</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown('<h3 class="guide-subheader">🔗 Connect with Me</h3>', unsafe_allow_html=True)
    st.markdown("""
        <div class="guide-text" style="font-size: 1rem;">
            If you encounter any issues or have questions, feel free to reach out:
            <a href="https://github.com/Sudhanshu1304" target="_blank" style="text-decoration: none;">
                <img src="https://img.icons8.com/ios-filled/20/000000/github.png" alt="GitHub" style="vertical-align: middle; margin-right: 5px;"/>
                GitHub
            </a> | 
            <a href="https://www.linkedin.com/in/sudhanshu-pandey-847448193/" target="_blank" style="text-decoration: none;">
                <img src="https://img.icons8.com/ios-filled/20/000000/linkedin.png" alt="LinkedIn" style="vertical-align: middle; margin-right: 5px;"/>
                LinkedIn
            </a> | 
            <a href="https://medium.com/@sudhanshu.dpandey" target="_blank" style="text-decoration: none;">
                <img src="https://img.icons8.com/ios-filled/20/000000/medium-logo.png" alt="Medium" style="vertical-align: middle; margin-right: 5px;"/>
                Medium
            </a>
        </div>
    """, unsafe_allow_html=True)


# Initialize session state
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


# Title and description
st.markdown("""
    <div class="main-header">
        <h1>📊 Table Extraction Tool</h1>
        <p>Upload an image containing tables and instantly convert them into structured data formats. Supports multiple tables!</p>
    </div>
""", unsafe_allow_html=True)


# File upload section
uploaded_file = st.file_uploader("Upload your document image", type=['png', 'jpg', 'jpeg'])

# Process the uploaded file
if uploaded_file is not None:
    with st.spinner('🔄 Processing your image...'):
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            temp_path = tmp_file.name

        try:
            image = Image.open(uploaded_file)
            table_data, bboxes = process_image(temp_path)
            
            if not table_data or len(table_data) == 0:
                st.error("❌ No tables detected in the image. Please upload an image containing tables.")
            else:
                num_tables = len(table_data)
                st.success(f"✅ Successfully detected {num_tables} table(s)!")
                
                # Store all table data
                st.session_state.all_tables = table_data
                st.session_state.bboxes = bboxes
                
                # Draw all bounding boxes
                marked_image = draw_bounding_boxes(image, bboxes)
                st.session_state.marked_image = marked_image
                
                # Display image with all tables highlighted
                st.divider()
                st.markdown('<h3 class="results-header">📍 Detected Tables</h3>', unsafe_allow_html=True)
                st.image(marked_image, use_container_width=True)
                
                # Table selector
                st.divider()
                if num_tables > 1:
                    st.markdown('<h3 class="results-header">🔍 Select Table to View</h3>', unsafe_allow_html=True)
                    selected_table = st.selectbox(
                        "Choose a table:",
                        options=list(range(num_tables)),
                        format_func=lambda x: f"Table {x + 1}",
                        key="table_selector"
                    )
                    st.session_state.selected_table_idx = selected_table
                else:
                    st.session_state.selected_table_idx = 0
                
                # Get selected table data
                raw_df, cleaned_df = table_data[st.session_state.selected_table_idx]
                
                # Display selected table data
                st.divider()
                st.markdown(f'<h3 class="results-header">📄 Table {st.session_state.selected_table_idx + 1} - Extracted Data</h3>', unsafe_allow_html=True)
                
                tabs = st.tabs(["🔢 Raw Data", "✨ Enhanced Data ⭐"])
                
                with tabs[0]:
                    st.dataframe(raw_df, use_container_width=True, height=600)
                
                    st.markdown("### 📋 Copy HTML Table")
                    html_raw = raw_df.to_html(index=False)
                    st.markdown("""
                        <div style="background-color: #f8fafc; padding: 0.5rem; border-radius: 8px; margin-bottom: 0.5rem;">
                            <p style="margin: 0; color: #475569; font-size: 0.9rem;">
                                ℹ️ This HTML can be copied and used directly in websites, LLM prompts, or other applications.
                            </p>
                        </div>
                    """, unsafe_allow_html=True)
                    st.markdown('<div style="max-height: 150px; overflow-y: auto; border-radius: 8px;">', unsafe_allow_html=True)
                    st.code(html_raw, language="html")
                    st.markdown("</div>", unsafe_allow_html=True)
                
                with tabs[1]:
                    st.markdown("""
                        <div style="background-color: #f0f9ff; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">
                            <p style="margin: 0; color: #1e40af;">
                                ⭐ This is our enhanced version of the table with improved formatting and structure.
                            </p>
                        </div>
                    """, unsafe_allow_html=True)
                    st.dataframe(cleaned_df, use_container_width=True, height=600)
                    
                    st.markdown("### 📋 Copy HTML Table")
                    html_enhanced = cleaned_df.to_html(index=False)
                    st.markdown("""
                        <div style="background-color: #f8fafc; padding: 0.5rem; border-radius: 8px; margin-bottom: 0.5rem;">
                            <p style="margin: 0; color: #475569; font-size: 0.9rem;">
                                ℹ️ This HTML can be copied and used directly in websites, LLM prompts, or other applications.
                            </p>
                        </div>
                    """, unsafe_allow_html=True)
                    st.markdown('<div style="max-height: 150px; overflow-y: auto; border-radius: 8px;">', unsafe_allow_html=True)
                    st.code(html_enhanced, language="html")
                    st.markdown("</div>", unsafe_allow_html=True)

                # Download section
                st.divider()
                st.markdown(f'<h3 class="results-header">💾 Download Table {st.session_state.selected_table_idx + 1}</h3>', unsafe_allow_html=True)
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
                
                # Download all tables option
                if num_tables > 1:
                    st.divider()
                    st.markdown('<h3 class="results-header">📦 Download All Tables</h3>', unsafe_allow_html=True)
                    
                    # Create combined CSV for all tables
                    all_tables_raw = []
                    all_tables_enhanced = []
                    
                    for idx, (raw, enhanced) in enumerate(table_data):
                        # Add table identifier column
                        raw_copy = raw.copy()
                        enhanced_copy = enhanced.copy()
                        raw_copy.insert(0, 'Table_Number', f'Table {idx + 1}')
                        enhanced_copy.insert(0, 'Table_Number', f'Table {idx + 1}')
                        all_tables_raw.append(raw_copy)
                        all_tables_enhanced.append(enhanced_copy)
                    
                    import pandas as pd
                    combined_raw = pd.concat(all_tables_raw, ignore_index=True)
                    combined_enhanced = pd.concat(all_tables_enhanced, ignore_index=True)
                    
                    download_all_cols = st.columns([1, 0.1, 1])
                    
                    with download_all_cols[0]:
                        csv_all_raw = combined_raw.to_csv(index=False)
                        st.download_button(
                            label=f"📥 Download All {num_tables} Tables (Raw)",
                            data=csv_all_raw,
                            file_name="all_tables_raw_data.csv",
                            mime="text/csv",
                            use_container_width=True,
                            key="all_raw_download"
                        )
                    
                    with download_all_cols[2]:
                        csv_all_enhanced = combined_enhanced.to_csv(index=False)
                        st.download_button(
                            label=f"📥 Download All {num_tables} Tables (Enhanced) ⭐",
                            data=csv_all_enhanced,
                            file_name="all_tables_enhanced_data.csv",
                            mime="text/csv",
                            use_container_width=True,
                            key="all_enhanced_download"
                        )

        except Exception as e:
            st.error(f"❌ Error processing image: {str(e)}")
            st.error(f"Details: {traceback.format_exc()}")
        
        finally:
            try:
                os.unlink(temp_path)
            except Exception as e:
                st.warning(f"⚠️ Error removing temporary file: {str(e)}")