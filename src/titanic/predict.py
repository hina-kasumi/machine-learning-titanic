"""Nạp mô hình đã huấn luyện (ID3 hoặc Categorical Naive Bayes), dự đoán tập test và xuất submission."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from titanic.data import DEFAULT_DATA_DIR, ID_COLUMN, TARGET_COLUMN, load_test_data
from titanic.train import DEFAULT_MODEL_PATH, DEFAULT_NB_MODEL_PATH

DEFAULT_SUBMISSION_PATH = Path("reports/submission_decision_tree.csv")
DEFAULT_NB_SUBMISSION_PATH = Path("reports/submission_naive_bayes.csv")
SUBMISSION_COLUMNS: tuple[str, str] = (ID_COLUMN, TARGET_COLUMN)


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Nạp Pipeline đã lưu từ file joblib."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file mô hình: {path}")
    return joblib.load(path)


def generate_predictions(
    model: Pipeline,
    X_test: pd.DataFrame,
    passenger_ids: pd.Series,
) -> pd.DataFrame:
    """Dự đoán nhãn sống sót (0/1) và tạo DataFrame đúng định dạng submission."""
    raw_preds = model.predict(X_test)
    if len(raw_preds) != len(passenger_ids):
        raise ValueError(
            f"Số lượng dự đoán ({len(raw_preds)}) không khớp số hành khách ({len(passenger_ids)})"
        )

    survived = pd.Series(raw_preds, index=passenger_ids.index).astype(int)
    invalid = set(survived.unique().tolist()) - {0, 1}
    if invalid:
        raise ValueError(
            f"Giá trị dự đoán không hợp lệ cho Survived: {sorted(invalid)}"
        )

    return pd.DataFrame(
        {
            ID_COLUMN: passenger_ids.astype(int),
            TARGET_COLUMN: survived,
        }
    ).loc[:, list(SUBMISSION_COLUMNS)]


def validate_submission(
    submission: pd.DataFrame,
    reference_path: str | Path | None = None,
) -> None:
    """Kiểm tra định dạng file submission (2 cột, không NaN, giá trị 0/1, khớp PassengerId)."""
    if list(submission.columns) != list(SUBMISSION_COLUMNS):
        raise ValueError(
            f"Sai cấu trúc cột submission: nhận {list(submission.columns)}, "
            f"kỳ vọng {list(SUBMISSION_COLUMNS)}"
        )
    if submission.isna().any().any():
        raise ValueError("File submission không được chứa giá trị NaN")

    invalid = set(submission[TARGET_COLUMN].unique().tolist()) - {0, 1}
    if invalid:
        raise ValueError(f"Cột Survived chứa giá trị ngoài {{0, 1}}: {sorted(invalid)}")

    if reference_path is not None:
        ref_file = Path(reference_path)
        if not ref_file.is_file():
            raise FileNotFoundError(
                f"Không tìm thấy file tham chiếu submission: {ref_file}"
            )
        ref_df = pd.read_csv(ref_file)
        if len(submission) != len(ref_df):
            raise ValueError(
                f"Số dòng submission ({len(submission)}) không khớp file mẫu ({len(ref_df)})"
            )
        if (
            not submission[ID_COLUMN]
            .reset_index(drop=True)
            .equals(ref_df[ID_COLUMN].astype(int).reset_index(drop=True))
        ):
            raise ValueError("Thứ tự hoặc giá trị PassengerId không khớp với file mẫu")


def run_prediction(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    output_path: str | Path = DEFAULT_SUBMISSION_PATH,
    validate_with_sample: bool = True,
) -> pd.DataFrame:
    """Chạy dự đoán trên test.csv và lưu kết quả ra file CSV."""
    model = load_model(model_path)
    X_test, passenger_ids = load_test_data(data_dir=data_dir)
    submission = generate_predictions(model, X_test, passenger_ids)

    ref_path = (
        Path(data_dir) / "gender_submission.csv" if validate_with_sample else None
    )
    validate_submission(submission, reference_path=ref_path)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(out_file, index=False)
    return submission


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Nạp mô hình Titanic đã huấn luyện và xuất file submission."
    )
    parser.add_argument(
        "--model",
        choices=("id3", "naive_bayes"),
        default="id3",
        help="Chọn mô hình mặc định cần nạp (mặc định: id3).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Thư mục chứa test.csv và gender_submission.csv.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Đường dẫn file mô hình .joblib.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Đường dẫn file CSV đầu ra.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point CLI tạo file submission từ mô hình đã huấn luyện."""
    args = _parse_args(argv)
    default_model = (
        DEFAULT_NB_MODEL_PATH if args.model == "naive_bayes" else DEFAULT_MODEL_PATH
    )
    default_output = (
        DEFAULT_NB_SUBMISSION_PATH
        if args.model == "naive_bayes"
        else DEFAULT_SUBMISSION_PATH
    )
    model_path = args.model_path if args.model_path is not None else default_model
    output_path = args.output if args.output is not None else default_output

    submission = run_prediction(
        data_dir=args.data_dir,
        model_path=model_path,
        output_path=output_path,
    )
    survived_count = int(submission[TARGET_COLUMN].sum())
    print(
        f"Đã tạo {output_path} ({len(submission)} dòng, "
        f"{survived_count} dự đoán sống sót)."
    )


if __name__ == "__main__":
    main()
