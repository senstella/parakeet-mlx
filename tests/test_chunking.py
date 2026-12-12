import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from parakeet_mlx import AlignedResult, BaseParakeet


class ChunkingTest(unittest.TestCase):
    def test_stop_after_first_chunk_that_reaches_eof(self):
        model = SimpleNamespace(
            preprocessor_config=SimpleNamespace(sample_rate=10, hop_length=1),
            generate=Mock(return_value=[AlignedResult("", [])]),
        )
        progress = []
        # With a 3s stride, [0, 4) and [3, 7) cover the entire recording.
        with (
            patch("parakeet_mlx.parakeet.load_audio", return_value=range(70)),
            patch("parakeet_mlx.parakeet.get_logmel", side_effect=lambda x, _: x),
        ):
            BaseParakeet.transcribe(
                model,
                "audio.wav",
                chunk_duration=4,
                overlap_duration=1,
                chunk_callback=lambda end, total: progress.append((end, total)),
            )

        chunks = [call.args[0] for call in model.generate.call_args_list]
        self.assertEqual(chunks, [range(40), range(30, 70)])
        self.assertEqual(progress, [(40, 70), (70, 70)])
