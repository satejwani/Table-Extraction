from models.table_detector import TableDetector
from models.text_recognizer import TextRecognizer
from table_creator.data_structures import TableStructure
import pandas as pd
import re
import numpy as np

class TableExtraction:
    def __init__(self) -> None:
        self._table_detection = TableDetector()
        self._document_ocr = TextRecognizer()
        self._linklist = TableStructure()

    def _merge_words(self, prev_obj, word, word_bb):
        """Merge the current word with the previous one if they overlap significantly."""
        merged_text = prev_obj[0] + ' ' + word
        merged_bb = [
            min(prev_obj[1][0], word_bb[0]), 
            min(prev_obj[1][1], word_bb[1]), 
            max(prev_obj[1][2], word_bb[2]), 
            max(prev_obj[1][3], word_bb[3])
        ]
        return (merged_text, merged_bb)

    def _calculate_horizontal_overlap(self, box1, box2):
        """Calculate horizontal overlap between two boxes."""
        x_left = max(box1[0], box2[0])
        x_right = min(box1[2], box2[2])
        
        if x_right <= x_left:
            return 0.0
        
        overlap = x_right - x_left
        box1_width = box1[2] - box1[0]
        box2_width = box2[2] - box2[0]
        min_width = min(box1_width, box2_width)
        
        return (overlap / min_width * 100) if min_width > 0 else 0

    def _calculate_vertical_distance(self, box1, box2):
        """Calculate vertical distance between two boxes."""
        # Distance between bottom of box1 and top of box2
        return abs(box1[3] - box2[1])

    def _is_same_line(self, box1, box2, threshold=10):
        """Check if two boxes are on the same line."""
        center_y1 = (box1[1] + box1[3]) / 2
        center_y2 = (box2[1] + box2[3]) / 2
        height1 = box1[3] - box1[1]
        height2 = box2[3] - box2[1]
        avg_height = (height1 + height2) / 2
        
        return abs(center_y1 - center_y2) < (avg_height * 0.5)

    def _assign_to_column(self, word, word_bb, columns, df, debug=False):
        """Assign a word to the correct column based on bounding box overlap."""
        best_match = None
        best_overlap = 0
        
        for key, col_bb in columns.items():
            # Calculate horizontal overlap
            h_overlap = self._calculate_horizontal_overlap(word_bb, col_bb)
            
            # Also check if word center is within column bounds
            word_center_x = (word_bb[0] + word_bb[2]) / 2
            col_left = col_bb[0]
            col_right = col_bb[2]
            
            # Extended column bounds with 10% margin
            margin = (col_right - col_left) * 0.1
            extended_left = col_left - margin
            extended_right = col_right + margin
            
            in_column = extended_left <= word_center_x <= extended_right
            
            if h_overlap > best_overlap or (in_column and h_overlap > 0):
                best_overlap = h_overlap
                best_match = key
        
        # IMPROVED: Accept match if overlap > 3% OR word center is in column
        if best_match and (best_overlap > 3 or 
                          (extended_left <= word_center_x <= extended_right)):
            key = best_match
            col_bb = columns[key]
            
            if len(df[key]) > 0:
                prev_obj = df[key][-1]
                
                # Check if on same line and close horizontally
                same_line = self._is_same_line(prev_obj[1], word_bb)
                h_distance = word_bb[0] - prev_obj[1][2]
                avg_char_width = (word_bb[2] - word_bb[0]) / max(len(word), 1)
                
                # Merge if on same line and close together (within 3 character widths)
                if same_line and 0 <= h_distance <= avg_char_width * 3:
                    word, word_bb = self._merge_words(prev_obj, word, word_bb)
                    df[key][-1] = (word, word_bb)
                else:
                    df[key].append((word, word_bb))
            else:
                df[key].append((word, word_bb))
            
            # Dynamically expand column bounds
            columns[key] = [
                min(word_bb[0], col_bb[0]), 
                col_bb[1],
                max(word_bb[2], col_bb[2]), 
                col_bb[3]
            ]
            return True
        
        return False
    
    def _detect_columns_from_words(self, df_word):
        """Automatically detect column boundaries from word positions."""
        if df_word.empty:
            return {}
        
        # Get all word bounding boxes
        bboxes = [list(map(int, row['boundingBox'])) for _, row in df_word.iterrows()]
        
        # Sort by x-coordinate (left edge)
        sorted_by_x = sorted(enumerate(bboxes), key=lambda x: x[1][0])
        
        columns = {}
        col_idx = 0
        
        for i, (word_idx, bbox) in enumerate(sorted_by_x):
            word = df_word.iloc[word_idx]['text']
            assigned = False
            
            # Try to assign to existing column
            for col_name, col_bb in columns.items():
                h_overlap = self._calculate_horizontal_overlap(bbox, col_bb)
                if h_overlap > 5:
                    # Expand column bounds
                    columns[col_name] = [
                        min(bbox[0], col_bb[0]),
                        min(bbox[1], col_bb[1]),
                        max(bbox[2], col_bb[2]),
                        max(bbox[3], col_bb[3])
                    ]
                    assigned = True
                    break
            
            # Create new column if not assigned
            if not assigned:
                col_name = f"col_{col_idx}"
                columns[col_name] = bbox.copy()
                col_idx += 1
        
        return columns

    def get_words_in_column(self, cords: dict, df_word: pd.DataFrame, merge=True, debug=False):
        """Distribute words into their respective columns based on bounding box coordinates."""
        
        # IMPROVED: Auto-detect columns if not provided
        if not cords:
            cords = self._detect_columns_from_words(df_word)
        
        df = {key: [] for key in cords}
        unknown_columns = {}
        unknown_data = {}

        for index, row in df_word.iterrows():
            word = str(row['text'])
            word_bb = list(map(int, row['boundingBox']))
            
            if debug:
                print(f"\nProcessing word: '{word}' at {word_bb}")

            if not self._assign_to_column(word, word_bb, cords, df, debug):
                # Handle words that do not match any known column
                matched_unknown = False
                best_unknown = None
                best_unknown_overlap = 0
                
                for key, val in unknown_columns.items():
                    h_overlap = self._calculate_horizontal_overlap(word_bb, val)
                    
                    if h_overlap > best_unknown_overlap:
                        best_unknown_overlap = h_overlap
                        best_unknown = key
                
                if best_unknown and best_unknown_overlap > 5:
                    key = best_unknown
                    val = unknown_columns[key]
                    prev_obj = unknown_data[key][-1]
                    
                    # Check if should merge
                    same_line = self._is_same_line(prev_obj[1], word_bb)
                    h_distance = word_bb[0] - prev_obj[1][2]
                    avg_char_width = (word_bb[2] - word_bb[0]) / max(len(word), 1)
                    
                    if same_line and 0 <= h_distance <= avg_char_width * 3:
                        word, word_bb = self._merge_words(prev_obj, word, word_bb)
                        unknown_data[key][-1] = (word, word_bb)
                    else:
                        unknown_data[key].append((word, word_bb))
                    
                    # Expand unknown column bounds
                    unknown_columns[key] = [
                        min(word_bb[0], val[0]),
                        min(word_bb[1], val[1]),
                        max(word_bb[2], val[2]),
                        max(word_bb[3], val[3])
                    ]
                    matched_unknown = True
                
                if not matched_unknown:
                    # Create a new unknown column
                    unknown_key = f'{word}__{index}__'
                    unknown_columns[unknown_key] = word_bb
                    unknown_data[unknown_key] = [(word, word_bb)]

        if merge:
            df.update(unknown_data)

        # Convert lists to DataFrames
        df = {key: pd.DataFrame(val, columns=['text', 'boundingBox']) for key, val in df.items() if val}
        return df, unknown_data, unknown_columns

    def postprocess(self, parsed_df: pd.DataFrame, columns=None):
        """Post-process the parsed DataFrame to merge columns and clean data."""
        try:
            # Replace empty strings with NaN for processing
            parsed_df = parsed_df.replace('', pd.NA)
            
            # Only drop completely empty rows
            parsed_df = parsed_df.dropna(how='all').reset_index(drop=True)
            
            # Fill remaining NaN with empty string
            parsed_df = parsed_df.fillna('')
            
            new_df = pd.DataFrame()
            
            # Merge adjacent empty header columns
            if len(parsed_df) > 0:
                empty_columns = []
                for col in parsed_df.columns:
                    if parsed_df[col].iloc[0] == '' or pd.isna(parsed_df[col].iloc[0]):
                        empty_columns.append(col)
                
                for col in empty_columns[::-1]:
                    col_idx = list(parsed_df.columns).index(col)
                    if col_idx > 0:
                        prev_col = parsed_df.iloc[:, col_idx - 1].astype(str)
                        curr_col = parsed_df.iloc[:, col_idx].astype(str)
                        parsed_df.iloc[:, col_idx - 1] = (prev_col + ' ' + curr_col).str.strip()
                
                parsed_df = parsed_df.drop(columns=empty_columns)

            if not columns:
                # Clean up column names
                parsed_df.columns = [re.sub(r'__\d+__', '', str(col)).strip() for col in parsed_df.columns]
                return parsed_df

            used_indices = set()
            for header in columns:
                match_indices = [i for i, col in enumerate(parsed_df.columns) if header in col]
                if match_indices:
                    used_indices.update(match_indices)
                    new_df[header] = parsed_df.iloc[:, match_indices].apply(
                        lambda x: ' '.join(x.astype(str).str.strip()).strip(), axis=1
                    )

            # Include unused columns
            unused_columns = [col for i, col in enumerate(parsed_df.columns) if i not in used_indices]
            new_df = pd.concat([new_df, parsed_df[unused_columns]], axis=1)
            
            # Clean up whitespace
            for col in new_df.columns:
                new_df[col] = new_df[col].astype(str).str.replace(r'\s+', ' ', regex=True).str.strip()
                # Replace 'nan' strings with empty
                new_df[col] = new_df[col].replace('nan', '')

            return new_df
        except Exception as e:
            print(f"Error in postprocess: {e}")
            import traceback
            traceback.print_exc()
            return parsed_df

    def detect(self, image_path: str):
        """Detect tables in an image and extract their data."""
        cords = self._table_detection.detect(image_path)
        
        # Handle case when no tables detected
        if not cords or len(cords) == 0:
            return [], []
        
        all_table_df = self._document_ocr.recognize(image_path, cords)
        
        table_data = []
        for idx, table in enumerate(all_table_df):
            print(f"Processing table {idx + 1}/{len(all_table_df)}")
            
            # Auto-detect columns instead of starting with empty dict
            column_data, _, _ = self.get_words_in_column({}, table, merge=True, debug=False)
            
            if not column_data:
                print(f"No columns detected in table {idx + 1}, skipping...")
                continue
            
            # Sort columns by leftmost position
            ordered_columns = sorted(column_data.keys(), 
                                    key=lambda x: column_data[x].iloc[0]['boundingBox'][0] if len(column_data[x]) > 0 else 0)
            
            dictword = {col: column_data[col] for col in ordered_columns}

            # Build structure
            df = self._linklist.build_structure(dictword)
            
            # Reorder columns
            df = df[[col for col in ordered_columns if col in df.columns] + 
                   [col for col in df.columns if col not in ordered_columns and col not in ['row_min_x', 'row_max_x', 'row_min_y', 'row_max_y']]]
            
            # Clean column names
            df = df.rename(columns=lambda col: re.sub(r'__\d+__', '', str(col)).strip() if col not in ['row_min_x', 'row_max_x', 'row_min_y', 'row_max_y'] else col)
            
            # Fill NaN before post-processing
            df = df.fillna('')
            df_postp = self.postprocess(df.copy())

            # Assign generic column names to raw df
            non_coord_cols = [col for col in df.columns if col not in ['row_min_x', 'row_max_x', 'row_min_y', 'row_max_y']]
            col_rename = {col: f"column {i+1}" for i, col in enumerate(non_coord_cols)}
            df = df.rename(columns=col_rename)
            
            table_data.append((df, df_postp))

        return table_data, cords