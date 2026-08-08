"""Merge every PDF in a directory (sorted by modification time) into one file."""

import os

from PyPDF2 import PdfMerger


def merge_pdfs_in_directory(directory, output_filename):
    """
    Merge all .pdf files in `directory`, oldest-modified first, into a single
    PDF named `output_filename` inside that same directory (cells 97-100).
    """
    file_list = os.listdir(directory)
    file_list_sorted = sorted(file_list, key=lambda x: os.path.getmtime(os.path.join(directory, x)))
    pdf_files = [f for f in file_list_sorted if f.lower().endswith(".pdf")]

    merger = PdfMerger()
    for filename in pdf_files:
        merger.append(os.path.join(directory, filename))

    output_path = os.path.join(directory, output_filename)
    with open(output_path, "wb") as f_out:
        merger.write(f_out)
    merger.close()

    print(f"Merged PDF saved to: {output_path}")
    return output_path
