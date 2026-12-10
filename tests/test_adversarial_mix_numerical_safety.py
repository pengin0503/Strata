import os
import subprocess
import tempfile
import unittest
from pathlib import Path


def _compiler_supports_sanitizers() -> bool:
    with tempfile.TemporaryDirectory() as tmpdir:
        binary = os.path.join(tmpdir, "san_probe")
        proc = subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                "-x",
                "c++",
                "-",
                "-o",
                binary,
            ],
            input="int main() { return 0; }\n",
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return False
        run = subprocess.run([binary], capture_output=True, text=True, check=False)
        return run.returncode == 0


class TestAdversarialMixNumericalSafety(unittest.TestCase):
    def _compile_and_run(self, extra_flags: list[str], label: str) -> None:
        test_dir = Path(__file__).resolve().parent
        repo_root = test_dir.parent
        cpp_src = test_dir / "test_adversarial_mix_numerical_safety.cpp"
        self.assertTrue(cpp_src.is_file(), f"Missing C++ test source: {cpp_src}")

        with tempfile.TemporaryDirectory() as tmpdir:
            binary = os.path.join(tmpdir, f"test_adv_mix_{label}")
            compile_cmd = [
                "g++",
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                *extra_flags,
                f"-I{repo_root}",
                str(cpp_src),
                "-o",
                binary,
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
                f"[{label}] g++ compilation failed:\nSTDOUT:\n{compile_proc.stdout}\nSTDERR:\n{compile_proc.stderr}",
            )
            self.assertEqual(
                compile_proc.stderr.strip(),
                "",
                f"[{label}] Expected zero compiler warnings, got:\n{compile_proc.stderr}",
            )

            run_proc = subprocess.run(
                [binary],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                run_proc.returncode,
                0,
                f"[{label}] C++ test binary failed:\nSTDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}",
            )
            self.assertIn(
                "ALL ADVERSARIAL MIX NUMERICAL SAFETY TESTS PASSED",
                run_proc.stdout,
            )
            print(f"[{label}]\n{run_proc.stdout}", end="")

    def test_release_strict_werror(self) -> None:
        self._compile_and_run([], "release_O2_Werror")

    def test_asan_ubsan(self) -> None:
        if not _compiler_supports_sanitizers():
            self.skipTest("g++ on this host does not support -fsanitize=address,undefined")
        self._compile_and_run(
            ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"],
            "asan_ubsan",
        )


if __name__ == "__main__":
    unittest.main()
