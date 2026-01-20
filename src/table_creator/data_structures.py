from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np

@dataclass
class TableCell:
    """
    Represents a cell in a table with its value and position.
    
    Attributes:
        value: The text content of the cell
        bbox: Bounding box coordinates [x1, y1, x2, y2]
        column_name: Name of the column this cell belongs to
    """
    value: str
    bbox: List[int]
    column_name: str

@dataclass
class TableRow:
    """
    Represents a row in a table with its cells and boundaries.
    
    Attributes:
        cells: Dictionary of column name to TableCell
        min_x: Minimum x coordinate of the row
        max_x: Maximum x coordinate of the row
        min_y: Minimum y coordinate of the row
        max_y: Maximum y coordinate of the row
    """
    cells: Dict[str, TableCell]
    min_x: float
    max_x: float
    min_y: float
    max_y: float

class TableStructure:
    """
    Maintains the structure of a table using a linked list representation.
    """
    
    def __init__(self, debug: bool = False) -> None:
        """
        Initialize the table structure.
        
        Args:
            debug: Enable debug logging
        """
        self.rows: List[TableRow] = []
        self.debug = debug

    def build_structure(self, dataframes: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Build table structure from column-wise dataframes.
        
        Args:
            dataframes: Dictionary of column name to DataFrame containing text and positions
            
        Returns:
            DataFrame with structured table data
        """
        if not dataframes:
            return pd.DataFrame()

        # Initialize with first column
        first_col = list(dataframes.keys())[0]
        self._initialize_rows(first_col, dataframes[first_col])
        
        # Process remaining columns
        for col_name in list(dataframes.keys())[1:]:
            self._process_column(col_name, dataframes[col_name])
            
        return self._to_dataframe(dataframes.keys())

    def _initialize_rows(self, column_name: str, df: pd.DataFrame) -> None:
        """Initialize rows with the first column's data."""
        for _, row in df.iterrows():
            bbox = row['boundingBox']
            self.rows.append(TableRow(
                cells={column_name: TableCell(str(row['text']), bbox, column_name)},
                min_x=bbox[0],
                max_x=bbox[2],
                min_y=bbox[1],
                max_y=bbox[3]
            ))

    def _calculate_vertical_overlap(self, bbox, table_row):
        """Calculate vertical overlap percentage between bbox and table row."""
        y_top = max(bbox[1], table_row.min_y)
        y_bottom = min(bbox[3], table_row.max_y)
        
        if y_bottom <= y_top:
            return 0.0
        
        overlap = y_bottom - y_top
        bbox_height = bbox[3] - bbox[1]
        row_height = table_row.max_y - table_row.min_y
        min_height = min(bbox_height, row_height)
        
        return (overlap / min_height * 100) if min_height > 0 else 0

    def _is_vertically_aligned(self, bbox, table_row, threshold=0.5):
        """Check if bbox is vertically aligned with table row - IMPROVED"""
        bbox_center_y = (bbox[1] + bbox[3]) / 2
        row_center_y = (table_row.min_y + table_row.max_y) / 2
        
        bbox_height = bbox[3] - bbox[1]
        row_height = table_row.max_y - table_row.min_y
        avg_height = (bbox_height + row_height) / 2
        
        # More lenient alignment check
        return abs(bbox_center_y - row_center_y) < (avg_height * threshold)

    def _is_within_row_bounds(self, bbox, table_row, expansion_factor=0.8):
        """Check if bbox falls within expanded row bounds - NEW METHOD"""
        row_height = table_row.max_y - table_row.min_y
        expansion = row_height * expansion_factor
        
        # Expand row bounds
        expanded_min_y = table_row.min_y - expansion
        expanded_max_y = table_row.max_y + expansion
        
        # Check if bbox center is within expanded bounds
        bbox_center_y = (bbox[1] + bbox[3]) / 2
        return expanded_min_y <= bbox_center_y <= expanded_max_y

    def _process_column(self, column_name: str, df: pd.DataFrame) -> None:
        """Process additional columns and align with existing rows - IMPROVED"""
        for _, row in df.iterrows():
            text = str(row['text'])
            bbox = row['boundingBox']
            
            best_match = None
            best_score = 0
            
            # Find best matching row
            for idx, table_row in enumerate(self.rows):
                score = 0
                
                # Calculate vertical overlap
                v_overlap = self._calculate_vertical_overlap(bbox, table_row)
                score += v_overlap * 2  # Weight overlap heavily
                
                # Check vertical alignment
                if self._is_vertically_aligned(bbox, table_row):
                    score += 60  # High bonus for alignment
                
                # Check if within expanded row bounds
                if self._is_within_row_bounds(bbox, table_row):
                    score += 40  # Bonus for being within bounds
                
                # Check proximity to existing row
                bbox_center_y = (bbox[1] + bbox[3]) / 2
                row_center_y = (table_row.min_y + table_row.max_y) / 2
                row_height = table_row.max_y - table_row.min_y
                
                vertical_distance = abs(bbox_center_y - row_center_y)
                if vertical_distance < row_height * 0.3:
                    score += 50  # Very close vertically
                elif vertical_distance < row_height * 0.6:
                    score += 30  # Moderately close
                elif vertical_distance < row_height:
                    score += 15  # Within one row height
                
                # Penalize if bbox is far below or above
                if bbox[1] > table_row.max_y + row_height:
                    score -= 20
                elif bbox[3] < table_row.min_y - row_height:
                    score -= 20
                
                if score > best_score:
                    best_score = score
                    best_match = idx
            
            # IMPROVED: More lenient matching threshold - reduced from 3 to allow more matches
            if best_match is not None and best_score > 10:
                self._update_row(best_match, column_name, text, bbox)
            elif bbox[1] < self.rows[0].min_y:
                # Before first row
                self._insert_row(0, column_name, text, bbox)
            elif bbox[1] >= self.rows[-1].max_y:
                # After last row
                self._append_row(column_name, text, bbox)
            else:
                # Insert in middle - find correct position by vertical center
                bbox_center_y = (bbox[1] + bbox[3]) / 2
                insert_idx = len(self.rows)
                
                for idx, table_row in enumerate(self.rows):
                    row_center_y = (table_row.min_y + table_row.max_y) / 2
                    if bbox_center_y < row_center_y:
                        insert_idx = idx
                        break
                
                self._insert_row(insert_idx, column_name, text, bbox)

    def _calculate_overlap(self, rect1: List[int], rect2: List[int]) -> float:
        """Calculate percentage overlap between two rectangles."""
        x_left = max(rect1[0], rect2[0])
        y_top = max(rect1[1], rect2[1])
        x_right = min(rect1[2], rect2[2])
        y_bottom = min(rect1[3], rect2[3])

        if x_right < x_left or y_bottom < y_top:
            return 0.0

        intersection = (x_right - x_left) * (y_bottom - y_top)
        min_area = min(
            (rect1[2] - rect1[0]) * (rect1[3] - rect1[1]),
            (rect2[2] - rect2[0]) * (rect2[3] - rect2[1])
        )
        
        return (intersection / min_area * 100) if min_area > 0 else 0

    def _update_row(self, idx: int, column_name: str, text: str, bbox: List[int]) -> None:
        """Update existing row with new cell data - IMPROVED to handle multi-line cells"""
        # Check if this column already has data in this row
        if column_name in self.rows[idx].cells:
            # Append to existing cell (multi-line handling)
            existing_cell = self.rows[idx].cells[column_name]
            self.rows[idx].cells[column_name] = TableCell(
                existing_cell.value + ' ' + text,
                [
                    min(existing_cell.bbox[0], bbox[0]),
                    min(existing_cell.bbox[1], bbox[1]),
                    max(existing_cell.bbox[2], bbox[2]),
                    max(existing_cell.bbox[3], bbox[3])
                ],
                column_name
            )
        else:
            self.rows[idx].cells[column_name] = TableCell(text, bbox, column_name)
        
        # Update row bounds
        self.rows[idx].min_x = min(self.rows[idx].min_x, bbox[0])
        self.rows[idx].max_x = max(self.rows[idx].max_x, bbox[2])
        self.rows[idx].min_y = min(self.rows[idx].min_y, bbox[1])
        self.rows[idx].max_y = max(self.rows[idx].max_y, bbox[3])

    def _insert_row(self, idx: int, column_name: str, text: str, bbox: List[int]) -> None:
        """Insert new row at specified index."""
        self.rows.insert(idx, TableRow(
            cells={column_name: TableCell(text, bbox, column_name)},
            min_x=bbox[0],
            max_x=bbox[2],
            min_y=bbox[1],
            max_y=bbox[3]
        ))

    def _append_row(self, column_name: str, text: str, bbox: List[int]) -> None:
        """Append new row at the end."""
        self.rows.append(TableRow(
            cells={column_name: TableCell(text, bbox, column_name)},
            min_x=bbox[0],
            max_x=bbox[2],
            min_y=bbox[1],
            max_y=bbox[3]
        ))

    def _to_dataframe(self, columns: List[str]) -> pd.DataFrame:
        """Convert table structure to DataFrame."""
        data = []
        for row in self.rows:
            row_data = {
                col: row.cells[col].value if col in row.cells else ''
                for col in columns
            }
            row_data.update({
                'row_min_x': row.min_x,
                'row_max_x': row.max_x,
                'row_min_y': row.min_y,
                'row_max_y': row.max_y
            })
            data.append(row_data)
        
        return pd.DataFrame(data)