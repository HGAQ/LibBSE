"""Memory-efficient reader for sparse ELSI binary eigenvector files."""

import os
import struct

import numpy as np


def _read_layout(file):
    header_bytes = file.read(128)
    if len(header_bytes) != 128:
        raise ValueError("Invalid ELSI file: truncated 128-byte header.")

    for endian in ("<", ">"):
        header = struct.unpack(f"{endian}16q", header_bytes)
        if header[0] == 170915 and header[2] in (0, 1):
            break
    else:
        raise ValueError("Invalid or unsupported ELSI header.")

    is_complex = bool(header[2])
    n_basis = header[3]
    nnz_total = header[5]
    if n_basis <= 0 or nnz_total < 0:
        raise ValueError("Invalid ELSI dimensions.")

    value_size = 16 if is_complex else 8
    offset_row_idx = 128 + n_basis * 8
    offset_values = offset_row_idx + nnz_total * 4
    if os.fstat(file.fileno()).st_size != offset_values + nnz_total * value_size:
        raise ValueError("Invalid ELSI file size.")

    col_ptr = np.frombuffer(file.read(n_basis * 8), dtype=f"{endian}i8")
    if (col_ptr.size != n_basis or col_ptr[0] != 1 or
            np.any(col_ptr < 1) or np.any(col_ptr > nnz_total + 1) or
            np.any(col_ptr[1:] < col_ptr[:-1])):
        raise ValueError("Invalid ELSI column pointers.")
    return endian, is_complex, n_basis, nnz_total, col_ptr, offset_row_idx, offset_values


def _read_rows(file, count, endian, n_basis):
    rows = np.frombuffer(file.read(count * 4), dtype=f"{endian}i4").astype(np.int64)
    if (rows.size != count or np.any(rows < 1) or np.any(rows > n_basis) or
            np.unique(rows).size != count):
        raise ValueError("Invalid or duplicate ELSI row indices.")
    return rows - 1


def _read_values(file, count, endian, is_complex):
    parts = 2 if is_complex else 1
    raw = np.frombuffer(file.read(count * parts * 8), dtype=f"{endian}f8")
    if raw.size != count * parts:
        raise ValueError("Invalid ELSI values.")
    values = raw.copy() if not is_complex else raw[0::2] + 1j * raw[1::2]
    if not np.all(np.isfinite(values)):
        raise ValueError("Invalid ELSI values.")
    return values


def read_elsi_state(filename, state_index):
    """Read one zero-based state column from an ELSI CSC file."""
    from scipy.sparse import csc_matrix

    with open(filename, "rb") as file:
        endian, is_complex, n_basis, nnz_total, col_ptr, row_offset, value_offset = (
            _read_layout(file)
        )
        if state_index < 0 or state_index >= n_basis:
            raise ValueError(f"State index {state_index} out of bounds [0, {n_basis}).")

        start = int(col_ptr[state_index]) - 1
        end = int(col_ptr[state_index + 1]) - 1 if state_index + 1 < n_basis else nnz_total
        count = end - start
        if count == 0:
            return csc_matrix((n_basis, 1), dtype=complex if is_complex else float)

        file.seek(row_offset + start * 4)
        rows = _read_rows(file, count, endian, n_basis)
        file.seek(value_offset + start * (16 if is_complex else 8))
        values = _read_values(file, count, endian, is_complex)

    return csc_matrix(
        (values, rows, np.array([0, count])), shape=(n_basis, 1)
    )


def read_elsi_state_norms(filename):
    """Validate every CSC column and return all state norms in one pass."""
    with open(filename, "rb") as file:
        endian, is_complex, n_basis, nnz_total, col_ptr, row_offset, value_offset = (
            _read_layout(file)
        )
        counts = np.diff(np.append(col_ptr, nnz_total + 1)).astype(np.int64)

        file.seek(row_offset)
        for count in counts:
            _read_rows(file, int(count), endian, n_basis)

        norms = np.empty(n_basis)
        file.seek(value_offset)
        for index, count in enumerate(counts):
            values = _read_values(file, int(count), endian, is_complex)
            norms[index] = np.sqrt(np.vdot(values, values).real)
    return norms
