# Re-export the public file readers so callers can import them from exciview.io.
from .elsi import read_elsi_dimension, read_elsi_state, read_elsi_state_dense
from .aims_parser import (
    parse_bse_transition_dipoles,
    parse_control_for_cubes,
    parse_mulliken_file,
    parse_snippet_for_mapping,
)

__all__ = [
    "read_elsi_dimension", "read_elsi_state", "read_elsi_state_dense",
    "parse_bse_transition_dipoles", "parse_control_for_cubes",
    "parse_mulliken_file", "parse_snippet_for_mapping", "read_cube_grid",
    "safe_read_cube", "read_cube_data", "write_cube", "read_cube_origin_fast", "read_cube_grid_fast",
    "write_bvk_cube",
]


def __getattr__(name):
    if name in {"read_cube_grid", "safe_read_cube", "read_cube_data", "write_cube",
                "read_cube_origin_fast", "read_cube_grid_fast", "write_bvk_cube"}:
        from . import cube_tools

        return getattr(cube_tools, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
