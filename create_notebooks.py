"""
Script untuk mengonversi file Python (.py) ke Jupyter Notebook (.ipynb)
dengan pemisahan cell berdasarkan komentar section.
"""

import nbformat as nbf
import re

def py_to_ipynb(py_path, ipynb_path):
    """Convert Python file to Jupyter Notebook with cell separation."""
    
    with open(py_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Split content into cells based on section comments (# ===== ...)
    # and function/class definitions
    lines = content.split('\n')
    cells = []
    current_cell = []
    
    for line in lines:
        # Detect section headers (lines with # ===== or # ----)
        if line.strip().startswith('# ===') or line.strip().startswith('# ----'):
            if current_cell:
                cells.append('\n'.join(current_cell))
                current_cell = []
            current_cell.append(line)
        elif line.strip().startswith('# ') and len(line.strip()) > 10 and not line.strip().startswith('# ==='):
            # New section comment - start new cell
            if current_cell:
                cells.append('\n'.join(current_cell))
                current_cell = []
            current_cell.append(line)
        else:
            current_cell.append(line)
    
    if current_cell:
        cells.append('\n'.join(current_cell))
    
    # Create notebook
    nb = nbf.v4.new_notebook()
    nb.cells = []
    
    for i, cell_source in enumerate(cells):
        cell_source = cell_source.strip()
        if not cell_source:
            continue
        
        # Determine cell type
        if cell_source.startswith('# ') and not cell_source.startswith('# ==='):
            # Markdown cell - remove leading # 
            md_source = cell_source.lstrip('# ').strip()
            # Keep # for section headers
            nb.cells.append(nbf.v4.new_markdown_cell(md_source))
        else:
            # Code cell - remove leading comment markers from pure comment lines
            nb.cells.append(nbf.v4.new_code_cell(cell_source))
    
    # Write notebook
    nbf.write(nb, ipynb_path)
    print(f"Created: {ipynb_path} ({len(nb.cells)} cells)")

# Convert both files
py_to_ipynb('cdc_diabetes_ann.py', 'cdc_diabetes_ann.ipynb')
py_to_ipynb('obesity_levels_ann.py', 'obesity_levels_ann.ipynb')

print("\nSemua notebook berhasil dibuat!")