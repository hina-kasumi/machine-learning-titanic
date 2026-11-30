"""Unit tests for titanic.dataset."""

from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from titanic.dataset import download_data, main


class TestDataset(unittest.TestCase):
    def test_download_data_calls_kagglehub(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "data"
            with patch("titanic.dataset.kagglehub.competition_download", return_value=str(out_dir)) as mock_dl:
                result = download_data("titanic", out_dir, force_download=True)

            self.assertEqual(result, out_dir)
            self.assertTrue(out_dir.is_dir())
            mock_dl.assert_called_once_with(
                "titanic",
                force_download=True,
                output_dir=str(out_dir),
            )

    def test_main_downloads_titanic_competition(self) -> None:
        stdout = io.StringIO()
        with (
            patch("titanic.dataset.download_data", return_value=Path("data")) as mock_dl,
            redirect_stdout(stdout),
        ):
            code = main(["-o", "data", "-f"])

        self.assertEqual(code, 0)
        mock_dl.assert_called_once_with(
            output_dir=Path("data"),
            force_download=True,
        )
        self.assertIn("Path to competition files: data", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
