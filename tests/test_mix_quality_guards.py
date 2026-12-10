import os
import subprocess
import tempfile
import unittest
from pathlib import Path


class TestMixQualityGuards(unittest.TestCase):
    def test_compile_and_run_cpp_quality_guards(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        cpp_source = repo_root / "tests" / "test_mix_quality_guards.cpp"
        self.assertTrue(cpp_source.is_file(), f"Missing C++ test source: {cpp_source}")

        with tempfile.TemporaryDirectory() as tmpdir:
            binary_path = os.path.join(tmpdir, "test_mix_quality_guards")
            compile_cmd = [
                "g++",
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                f"-I{repo_root}",
                str(cpp_source),
                "-o",
                binary_path,
            ]
            compile_proc = subprocess.run(
                compile_cmd,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                compile_proc.returncode,
                0,
                f"Compilation failed:\nSTDOUT:\n{compile_proc.stdout}\nSTDERR:\n{compile_proc.stderr}",
            )
            self.assertEqual(
                compile_proc.stderr.strip(),
                "",
                f"Expected zero compiler warnings, got:\n{compile_proc.stderr}",
            )

            run_proc = subprocess.run(
                [binary_path],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                run_proc.returncode,
                0,
                f"C++ tests failed:\nSTDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}",
            )
            self.assertIn("ALL TRACK 3 QUALITY GUARD TESTS PASSED", run_proc.stdout)


if __name__ == "__main__":
    unittest.main()
