"""Dispatch batch commands or collect their arguments interactively."""

import argparse
import shlex
import sys
from importlib import import_module
from pathlib import Path

from . import __version__, batch
from ._constants import LIBBSE_CHANNELS
from .cli import add_producer_options, producer_options
from ._load import detect_source, load_conditional_state


_COMMANDS = {
    "inspect": "batch", "stage": "batch", "report": "report_cli",
    "mulliken": "batch", "average": "batch", "conditional": "conditional_cli",
    "nto": "nto_cli", "dto": "dto_cli", "import": "io.libbse",
    "spectrum": "spectrum_cli", "validate": "validate",
}


def main(argv=None):
    """Forward a batch command or start the interactive menu."""
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in _COMMANDS:
        command = argv[0]
        prog = f"exciview {command}"
        if command in ("mulliken", "average"):
            return batch.density(argv[1:], prog=prog, command=command)
        if command in ("inspect", "stage"):
            return getattr(batch, command)(argv[1:], prog=prog)
        module = import_module(f"exciview.{_COMMANDS[command]}")
        return module.main(argv[1:], prog=prog)
    try:
        return _interactive(argv)
    except EOFError:
        print()
        return 0
    except (OSError, ValueError, KeyError) as error:
        print(f"[Error] {error}", file=sys.stderr)
        return 1


def _ask(flag, prompt, *, multiple=False):
    value = input(prompt + ": ").strip()
    return [flag, *(value.split() if multiple else [value])] if value else []


def _conditional(state, source):
    directory = state.run_metadata.directory
    orbitals = input(f"Orbital cube directory [{directory}]: ").strip() or directory
    flags = _ask("--fix", "Fixed particle [hole/electron, default hole]")
    position = input("Fixed position X Y Z in Å or one-based atom index: ").split()
    if len(position) == 1:
        flags += ["--atom", *position] + _ask("--offset", "Offset DX DY DZ in Å [0 0 0]", multiple=True)
    else:
        flags += ["--position", *position]
    default = f"conditional_density_state_{state.id}"
    flags += ["--output-prefix", input(f"Output prefix [{default}]: ").strip() or default]
    if input("Write a cube [y/N]: ").strip().lower() in ("y", "yes"):
        flags.append("--write-cube")
    states = []
    if input("Configure advanced options (source_root/cube_unit/crop/geometry/states)? [y/N]: ").strip().lower() in ("y", "yes"):
        flags += _ask("--source-root", "Source root [auto]") + _ask("--cube-unit", "Orbital cube unit [angstrom^-3/2]")
        flags += _ask("--crop-cells", "Cube crop cells CX CY CZ [full]", multiple=True)
        flags += _ask("--geometry", "Geometry [auto]")
        states = _ask("--states", f"Zero-based states [{state.id}]", multiple=True)
    return ["conditional", "run", *source, *(states or ["--state", state.id]), "--orbitals", orbitals, *flags]


def _action(opt, state, source, fmt):
    selected = [*source, "--state", state.id]
    if opt in ("1", "3"):
        mass = float(input("Retained probability mass %: ")) / 100
        return ["mulliken" if opt == "1" else "average", "prepare", *selected, "--retained-mass", mass]
    if opt == "2":
        if fmt == "aims":
            files = input("Directory or glob [bandmlk*.out]: ").strip() or "bandmlk*.out"
            flags = _ask("--offset", "First file number") if "{" in files else []
            return ["mulliken", "run", *selected, "--files", files, *flags]
        return ["mulliken", "run", *selected, "--pbands", input("pbands1.xml path: ").strip(),
                "--stru-out", input("stru_out.txt path: ").strip(), "--band-out", input("band_out path: ").strip()]
    if opt == "4":
        flags = ["--orbital-format", fmt, "--orbitals", input("Orbital directory or pattern: ").strip()]
        if fmt == "abacus-nao":
            flags += _ask("--stru", "STRU path") + _ask("--grid", "Grid NX NY NZ", multiple=True)
            flags += _ask("--nao-source", "NAO source [auto]")
        elif fmt == "abacus":
            flags += _ask("--stru-out", "stru_out.txt path") + _ask("--binding-manifest", "Binding manifest [none]")
        unit = "Input unit (bohr^-3 or angstrom^-3, required)" if fmt == "aims" else "Output unit [bohr^-3]"
        return ["average", "run", *selected, *flags, *_ask("--cube-unit", unit)]
    if opt == "5":
        return ["inspect", *selected]
    if opt == "6":
        default = state.run_metadata.directory / "geometry.in"
        return ["conditional", "prepare", "--geometry", input(f"Geometry [{default}]: ").strip() or default,
                "--kmesh", *state.nk_grid, "--nv", state.nv, "--nc", state.nc,
                "--v-start", state.v_start, "--c-start", state.c_start,
                *_ask("--grid", "Cube grid [24 24 24]", multiple=True), *_ask("--charge", "Cell charge [0]")]
    return _conditional(state, source)


def _interactive(argv):
    parser = argparse.ArgumentParser(
        prog="exciview", description="Open the interactive menu with exciview [run_directory].",
        epilog="Batch commands: exciview <command> ...\n  " + ", ".join(_COMMANDS)
               + "\nRun exciview <command> --help for details.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("run_directory", nargs="?", help="FHI-aims, LibBSE or ABACUS LR run or LibBSE NPZ")
    parser.add_argument("--orbital-format", choices=("aims", "abacus", "abacus-nao"), default="aims")
    add_producer_options(parser)
    parser.add_argument("--spin", choices=LIBBSE_CHANNELS)
    parser.add_argument("--bse-mode", choices=("tda", "full"))
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)
    root = Path(args.run_directory or input("Run directory or LibBSE NPZ [.]: ").strip() or ".").expanduser()
    kind = detect_source(root)
    index = int(input("State Index (zero-based): "))
    options = dict(spin=args.spin, bse_mode=args.bse_mode, **producer_options(args))
    if kind == "libbse" and root.is_dir():
        options["spin"] = args.spin or input("LibBSE channel [singlet]: ").strip() or None
        options["bse_mode"] = args.bse_mode or input("LibBSE approximation [tda]: ").strip() or None
        band = input("First conduction band [auto]: ").strip()
        options["c_start"] = int(band) if band else None
    state = load_conditional_state(root, index, **options)
    batch.print_summary(state)
    source = ["--source", root]
    for name, value in options.items():
        if value is not None and value != "auto":
            source += ["--" + name.replace("_", "-"), *(value if isinstance(value, list) else [value])]
    fmt = args.orbital_format
    if kind == "abacus-lr" and fmt == "aims":
        fmt = "abacus"
    choices = {
        "1": "[Mulliken] Generate Inputs", "2": "[Mulliken] Analyze Output",
        "3": "[Volumetric] Generate Inputs (Avg)", "4": "[Volumetric] Average Density",
        "5": "[Reciprocal] Band/BZ Analysis", "6": "[Conditional] Generate Orbital Cube Inputs",
        "7": "[Conditional] Calculate Conditional Density", "0": "Exit",
    }
    while True:
        print("\n--- Menu ---")
        allowed = choices if fmt == "aims" else ("2", "4", "5", "0")
        for key in allowed:
            print(f"{key}. {choices[key]}")
        opt = input("Select: ").strip()
        if opt == "0":
            return 0
        try:
            if opt not in allowed:
                raise ValueError("Unknown menu option.")
            if (fmt != "aims" and kind != "abacus-lr" and opt in ("2", "4")
                    and getattr(state.run_metadata, "input_format", None) != "librpa"):
                raise ValueError("ABACUS projections and densities require LibRPA inputs.")
            if state.bse_approximation == "full" and opt in "12345":
                print("Full-BSE: unrelaxed difference (attachment/detachment) densities, normalized by N+.")
            command = list(map(str, _action(opt, state, source, fmt)))
            print("Running: exciview " + shlex.join(command))
            main(command)
        except SystemExit:
            continue  # argparse already printed the diagnostic
        except ValueError as error:
            print(f"[Error] {error}")


if __name__ == "__main__":
    raise SystemExit(main())
