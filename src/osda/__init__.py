"""Top-k Lazy FCA project package."""


def main() -> None:
    """Run the extended two-dataset experiment from the repository root."""
    from argparse import ArgumentParser
    from pathlib import Path

    from .data import EPL_CSV
    from .excellent import run_study

    parser = ArgumentParser(description=main.__doc__)
    parser.add_argument("--data", type=Path, default=EPL_CSV, help="EPL source CSV")
    parser.add_argument("--output", type=Path, default=Path("outputs/excellent"), help="CSV output directory")
    args = parser.parse_args()
    run_study(args.data, args.output)
