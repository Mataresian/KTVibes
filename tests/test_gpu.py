"""The GPU server and its client over real HTTP, with the two models stubbed out."""
import os
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import uvicorn

from ktvibes import gpu_client, gpu_server, separate


def fake_separate(source, destination, progress=None):
    assert source.read_bytes() == b"song"
    progress(0.5)
    for name in ("vocals", "no_vocals"):
        (destination / f"{name}.opus").write_bytes(name.encode())
    return 1.5, 2.0


def fake_align(lines, samples, rate, progress=None):
    lines[1]["units"] = [["b", 1.0, len(samples) / rate]]
    return {1}


class GpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        cls.url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        cls.server = uvicorn.Server(uvicorn.Config(gpu_server.app, lifespan="off", log_level="critical"))
        cls.thread = threading.Thread(target=cls.server.run, kwargs={"sockets": [sock]}, daemon=True)
        cls.thread.start()
        deadline = time.monotonic() + 10
        while not cls.server.started and time.monotonic() < deadline:
            time.sleep(0.01)

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(10)

    def setUp(self):
        env = patch.dict(os.environ, {"KTVIBES_GPU_URL": self.url + "/", "KTVIBES_GPU_TOKEN": "secret",
                                      "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"})
        env.start()
        self.addCleanup(env.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        (self.folder / "audio.m4a").write_bytes(b"song")

    def test_separation_runs_on_the_server_and_the_stems_come_back(self):
        seen = []
        with patch.object(separate, "separate", fake_separate):
            self.assertEqual(gpu_client.separate(self.folder / "audio.m4a", self.folder, seen.append), (1.5, 2.0))
        self.assertEqual((self.folder / "vocals.opus").read_bytes(), b"vocals")
        self.assertEqual((self.folder / "no_vocals.opus").read_bytes(), b"no_vocals")
        self.assertEqual(seen[-1], 0.5)
        self.assertEqual(gpu_server.jobs, {})

    def test_alignment_sets_units_on_the_lines_the_server_placed(self):
        vocals = self.folder / "vocals.wav"
        sf.write(vocals, np.zeros(16000, dtype="float32"), 8000)
        lines = [{"t": 0, "text": "a"}, {"t": 1, "text": "b"}]
        with patch.object(gpu_server.align, "align", fake_align):
            self.assertEqual(gpu_client.align(lines, vocals), {1})
        self.assertNotIn("units", lines[0])
        self.assertEqual(lines[1]["units"], [["b", 1.0, 2.0]])

    def test_a_failure_on_the_server_is_reported(self):
        with patch.object(separate, "separate", side_effect=RuntimeError("out of memory")), \
             self.assertLogs(gpu_server.log), self.assertRaisesRegex(RuntimeError, "out of memory"):
            gpu_client.separate(self.folder / "audio.m4a", self.folder)
        self.assertFalse((self.folder / "vocals.opus").exists())

    def test_a_wrong_token_is_refused(self):
        with patch.object(gpu_server, "token", return_value="other"), \
             self.assertRaisesRegex(RuntimeError, "refused the token"):
            gpu_client.check()

    def test_an_unreachable_server_says_so(self):
        with patch.dict(os.environ, {"KTVIBES_GPU_URL": "http://127.0.0.1:1"}), \
             self.assertRaisesRegex(RuntimeError, "Can't reach the GPU server"):
            gpu_client.check()

    def test_the_server_will_not_open_to_the_network_without_a_token(self):
        with patch.dict(os.environ, {"KTVIBES_GPU_TOKEN": ""}), self.assertRaises(SystemExit):
            gpu_server.run()


if __name__ == "__main__":
    unittest.main()
