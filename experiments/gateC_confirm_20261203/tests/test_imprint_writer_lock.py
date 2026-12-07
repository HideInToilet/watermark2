import importlib.util
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch


HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import gateC_core as core


def load_runner(root):
    spec = importlib.util.spec_from_file_location("gatec_lock_test_runner", HERE / "stageC1_confirm100_runner.py")
    runner = importlib.util.module_from_spec(spec)
    with patch.object(core, "get_host_paths", return_value={
        name: root for name in ("gatec_root", "proto", "manifest", "projs", "covers", "sembind_dir",
                                "sembind_code", "sd21", "sd15_hub", "sscd")
    }):
        spec.loader.exec_module(runner)
    return runner


class TestImprintWriterLock(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.runner = load_runner(self.root)
        self.arm = "tripwire_full_sscd_128"
        self.fcntl = SimpleNamespace(LOCK_EX=2, LOCK_NB=4, flock=Mock())
        fake_module = patch.dict(sys.modules, {"fcntl": self.fcntl})
        fake_module.start()
        self.addCleanup(fake_module.stop)

    def test_split_blocks_have_disjoint_locks_in_canonical_order(self):
        lock_dir = self.root / "locks"
        for blocks in ((1, 0), (4, 2, 3)):
            handles = []
            self.fcntl.flock.side_effect = lambda handle, flags: handles.append(handle)
            with self.runner.lock_imprint_strata(lock_dir, [self.arm], blocks, ("sibling_imprint", "cross_imprint")):
                self.assertTrue(all(not handle.closed for handle in handles))
                self.assertEqual([Path(handle.name).name for handle in handles], [
                    f"{self.arm}.block_{bid}.{stratum}.lock"
                    for bid in sorted(blocks) for stratum in ("cross_imprint", "sibling_imprint")
                ])
        self.assertEqual(len(list(lock_dir.iterdir())), 10)

    def test_contended_lock_blocks_and_remains_held_through_worker_failure(self):
        calls = []

        def flock(handle, mode):
            calls.append((handle, mode))
            if mode & self.fcntl.LOCK_NB:
                raise BlockingIOError

        def worker(*args):
            self.assertEqual([mode for _, mode in calls], [6, 2])
            self.assertIs(calls[0][0], calls[1][0])
            self.assertFalse(calls[1][0].closed)
            raise RuntimeError("synthetic worker failure")

        self.fcntl.flock.side_effect = flock
        with patch.object(self.runner, "_run_confirm_imprint", side_effect=worker), redirect_stdout(StringIO()):
            with self.assertRaisesRegex(RuntimeError, "synthetic worker failure"):
                self.runner.cmd_run_confirm_imprint([self.arm], blocks=[1], strata=["cross_imprint"])
        self.assertTrue(calls[1][0].closed)
        self.assertTrue(next((self.runner.OUT_C1 / ".imprint_locks").iterdir()).is_file())

    def test_invalid_scope_fails_before_acquiring_or_writing(self):
        lock_dir = self.root / "locks"
        with self.assertRaisesRegex(ValueError, "Invalid Imprint lock scope"):
            with self.runner.lock_imprint_strata(lock_dir, [self.arm], [5], ["cross_imprint"]):
                self.fail("Invalid Imprint scope acquired a lock")
        self.fcntl.flock.assert_not_called()
        self.assertFalse(lock_dir.exists())


class TestGPUAuthorization(TestCase):
    def test_server196_only_allows_gpu0_through_gpu3(self):
        expected = {
            0: "GPU-71ab6141-d73f-bb46-c691-043588feffa4",
            1: "GPU-de8df596-f835-cf49-ff24-97ac7e6e2a09",
            2: "GPU-a2e11b2f-60b2-0ac3-4053-97aafc75e2de",
            3: "GPU-3caee5f7-b7d6-3e8e-88ed-e4947765f745",
        }
        self.assertEqual(core.SERVER196_AUTHORIZED_UUIDS, expected)
        with patch.object(core, "bind_gpu_by_uuid", side_effect=lambda uuid: uuid) as bind, patch.dict("os.environ"):
            for host, slots in (("196", (4, 5, 6, 7)), ("249", (0, 1, 2, 3, 6))):
                for slot in slots:
                    with self.subTest(host=host, slot=slot), self.assertRaises(AssertionError):
                        core.bind_authorized_gpu(slot, host=host)
            bind.assert_not_called()
            for slot, uuid in expected.items():
                self.assertEqual(core.bind_authorized_gpu(slot, host="196"), uuid)
