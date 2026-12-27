"""Shared command-line options for state and orbital inputs."""

from pathlib import Path

from ._load import open_orbitals


def add_producer_options(parser):
    parser.add_argument("--producer", choices=("auto", "fhiaims", "libbse", "abacus-lr"), default="auto")
    parser.add_argument("--lr-layout", help="Row-major BLACS layout JSON (nprows, npcols, nb)")
    parser.add_argument("--lr-step", type=int)
    parser.add_argument("--ks-dir", help="Bind native ABACUS KS data and convert internal BSE TDA")
    parser.add_argument("--kmesh", nargs=3, type=int, help="Expected ABACUS LR mesh")


def producer_options(args):
    return dict(producer=args.producer, lr_layout=args.lr_layout, lr_step=args.lr_step,
                ks_dir=args.ks_dir, kmesh=args.kmesh)


def add_orbital_options(run, *, abacus=None):
    run.add_argument("--orbital-format", "--format", choices=("aims", "abacus", "abacus-nao"), default="aims")
    run = abacus or run
    run.add_argument("--stru-out")
    run.add_argument("--binding-manifest")
    run.add_argument("--stru")
    run.add_argument("--grid", type=int, nargs=3)
    run.add_argument("--band-out")
    run.add_argument("--orb", nargs=2, action="append", metavar=("SPECIES", "FILE"))
    run.add_argument("--nao-source", choices=("ks", "dat", "txt", "gamma-dat", "gamma-txt"))
    run.add_argument("--overlaps", help="Ordered k-resolved AO overlaps (.npy)")


def orbital_provider(args, metadata=None, inputs=()):
    """Translate CLI options into provider inputs for all field commands."""
    if args.orbital_format != "aims" and getattr(args, "allow_unverified_gauge", False):
        raise ValueError("ABACUS providers exclude gauge overrides.")
    options = {}
    if args.orbital_format == "abacus-nao":
        overrides = dict(args.orb or ())
        if len(overrides) != len(args.orb or ()):
            raise ValueError("Duplicate --orb species.")
        options = dict(stru=args.stru, grid=args.grid, band_out=args.band_out, orbitals=overrides,
                       source=args.nao_source, overlaps=args.overlaps, mesh=args.kmesh)
    elif any((args.stru, args.grid, args.band_out, args.orb, args.nao_source, args.overlaps)):
        raise ValueError("NAO inputs require --orbital-format abacus-nao.")
    if args.orbital_format == "aims" and metadata is None:
        if args.stru_out or args.binding_manifest:
            raise ValueError("--stru-out and --binding-manifest require --orbital-format abacus.")
        # Conditional analysis resolves geometry after checking provenance.
        return args.orbitals
    return open_orbitals(
        args.orbitals, metadata, orbital_format=args.orbital_format, inputs=inputs,
        geometry=getattr(args, "geometry", None), source_root=args.source_root,
        cube_unit=args.cube_unit, stru_out=args.stru_out, binding_manifest=args.binding_manifest,
        **options,
    )


def snippet_path(output, force):
    path = Path(output).expanduser()
    if not force and (path.exists() or path.is_symlink()):
        raise ValueError(f"Snippet already exists: {path}. Use --force to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
