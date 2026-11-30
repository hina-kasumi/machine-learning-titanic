"""Tải dữ liệu competition từ Kaggle qua kagglehub."""

import argparse
from collections.abc import Sequence
from pathlib import Path

import kagglehub

DEFAULT_COMPETITION = "titanic"
DEFAULT_OUTPUT_DIR = Path("data")


def download_data(
    competition: str = DEFAULT_COMPETITION,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    force_download: bool = False,
) -> Path:
    """Tải competition từ Kaggle về thư mục chỉ định."""
    
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    path = kagglehub.competition_download(
        competition,
        force_download=force_download,
        output_dir=str(target_dir),
    )
    return Path(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tải dữ liệu Kaggle bằng kagglehub.")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Thư mục lưu dữ liệu (mặc định: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Tải lại kể cả khi đã có file",
    )
    args = parser.parse_args(argv)

    path = download_data(
        output_dir=args.output_dir,
        force_download=args.force,
    )
    print(f"Path to competition files: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
