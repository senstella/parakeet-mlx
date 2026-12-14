import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from parakeet_mlx import AlignedResult, AlignedSentence, AlignedToken
from parakeet_mlx.cli import transcribe


class OutputTemplateTests(unittest.TestCase):
    @patch("parakeet_mlx.cli.from_pretrained")
    def test_relative_parent_is_created_under_output_dir(self, load):
        token = AlignedToken(id=1, text="Hello", start=0, duration=1)
        sentence = AlignedSentence(text="Hello", tokens=[token])
        load.return_value.transcribe.return_value = AlignedResult("Hello", [sentence])

        with TemporaryDirectory() as directory:
            transcribe(
                [Path("episode/clip.wav")],
                output_dir=Path(directory),
                output_template="{parent}/{filename}",
                output_format="all",
            )

            for ext in ("txt", "srt", "vtt", "json"):
                output = Path(directory) / "episode" / f"clip.{ext}"
                with self.subTest(ext=ext):
                    self.assertIn("Hello", output.read_text(encoding="utf-8"))
