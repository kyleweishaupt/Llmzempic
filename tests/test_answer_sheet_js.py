import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_answer_sheet_rows_match_image_files():
	result = subprocess.run(
		["node", str(ROOT / "tests" / "js" / "answer_sheet_check.mjs"), str(ROOT / "llmzempic" / "web" / "js" / "answer-sheet.js")],
		capture_output=True, text=True,
	)
	assert result.returncode == 0, result.stdout + result.stderr
