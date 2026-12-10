import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch

from serve.runtime import environment, install

ROOT = Path(__file__).resolve().parents[2]


class RuntimeTests(unittest.TestCase):
    def test_environment_preserves_existing_loader_paths(self):
        original = {"PATH": "/bin", "LD_LIBRARY_PATH": "/driver"}
        env = environment("/runtime/llama", original)
        self.assertEqual(env["LD_LIBRARY_PATH"], str(Path("/runtime/llama")) + ":/driver")
        self.assertEqual(original["LD_LIBRARY_PATH"], "/driver")

    def test_crlf_is_rejected_before_running_a_command(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("pinned.sh", "install_llamacpp.sh", "run_local.sh"):
                (root / name).write_bytes(b"#!/bin/bash\r\n")
            with patch("serve.runtime.subprocess.run") as run:
                with self.assertRaisesRegex(RuntimeError, "Windows line endings"):
                    install(root, root / "bin", root / "log")
                run.assert_not_called()

    def test_t4_is_rejected_before_installing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("pinned.sh", "install_llamacpp.sh", "run_local.sh"):
                (root / name).write_bytes(b"#!/bin/bash\n")
            with patch("serve.runtime.subprocess.run", return_value=types.SimpleNamespace(returncode=0, stdout="Tesla T4", stderr="")) as run:
                with self.assertRaisesRegex(RuntimeError, "requires A100"):
                    install(root, root / "bin", root / "log")
                self.assertEqual(run.call_count, 1)

    def test_installer_error_is_saved_and_shown(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("pinned.sh", "install_llamacpp.sh", "run_local.sh"):
                (root / name).write_bytes(b"#!/bin/bash\n")
            def failed(command, **kwargs):
                kwargs["stdout"].write("actual loader failure\n")
                return types.SimpleNamespace(returncode=2)
            with patch("serve.runtime.subprocess.run", side_effect=failed):
                with self.assertRaisesRegex(RuntimeError, "actual loader failure"):
                    install(root, root / "bin", root / "log", require_a100=False)
            self.assertIn("actual loader failure", (root / "log").read_text())


@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "Linux Bash integration")
class ShellTests(unittest.TestCase):
    def fixture(self, root, output, exit_code=0):
        source = root / "serving"
        source.mkdir(exist_ok=True)
        shutil.copy2(ROOT / "serve/pinned.sh", source / "pinned.sh")
        (source / "models.json").write_text('{"llama_cpp":{"build":"b12020"}}')
        binary = root / "llama folder"
        binary.mkdir(exist_ok=True)
        script = binary / "llama-server"
        script.write_text("#!/bin/bash\nprintf '%s\\n' " + __import__('shlex').quote(output) + f"\nexit {exit_code}\n")
        script.chmod(0o755)
        return source, binary

    def test_supported_version_formats_and_wrong_build(self):
        for output, valid in [("version: 0.8.0-dev (build 12020, commit 0ec4027a2)", True),
                              ("version: 12020 (0ec4027a2)", True),
                              ("version: b12020-0ec4027a2", True),
                              ("version: 0.8.0", False), ("version: 12021 (other)", False)]:
            with self.subTest(output=output), tempfile.TemporaryDirectory() as temporary:
                source, binary = self.fixture(Path(temporary), output)
                result = subprocess.run(["bash", "-c", 'source ./pinned.sh; require_llama_build llama-server'],
                                        cwd=source, env={**os.environ, "LLAMA_CPP_DIR": str(binary)}, capture_output=True, text=True)
                self.assertEqual(result.returncode == 0, valid, result.stderr)

    def test_binary_loader_failure_is_not_accepted_as_a_version(self):
        with tempfile.TemporaryDirectory() as temporary:
            source, binary = self.fixture(Path(temporary), "libllama.so: cannot open shared object file", 127)
            result = subprocess.run(["bash", "-c", 'source ./pinned.sh; require_llama_build llama-server'],
                                    cwd=source, env={**os.environ, "LLAMA_CPP_DIR": str(binary)}, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("shared libraries", result.stderr)

    def test_all_deployed_shell_scripts_pass_bash_syntax(self):
        for directory in ("serve", "convert"):
            for path in (ROOT / directory).rglob("*.sh"):
                if {"vendor", ".venv"} & set(path.parts):
                    continue
                self.assertNotIn(b"\r", path.read_bytes(), str(path))
                subprocess.run(["bash", "-n", str(path)], check=True)

    def test_real_cached_cuda_installer_without_preexisting_ld_library_path(self):
        binary = Path("/home/grcbench/grc-bench-cache/llama.cpp/b12020-cuda")
        if not (binary / "llama-server").exists():
            self.skipTest("No cached pinned native binary")
        env = dict(os.environ, LLAMA_CPP_DIR=str(binary), VARIANT="cuda")
        env.pop("LD_LIBRARY_PATH", None)
        result = subprocess.run(["bash", str(ROOT / "serve/install_llamacpp.sh")], env=env,
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("already installed", result.stdout)

    def test_native_binary_accepts_all_production_serving_flags(self):
        import json
        binary = Path("/home/grcbench/grc-bench-cache/llama.cpp/b12020-cuda")
        if not (binary / "llama-server").exists():
            self.skipTest("No cached pinned native binary")
        config = json.loads((ROOT / "serve/models.json").read_text())
        args = config["server_args"] + config["models"]["nanbeige42"]["extra_args"]
        args += ["--chat-template-file", str(ROOT / "serve/templates/nanbeige42.jinja"), "--help"]
        result = subprocess.run([str(binary / "llama-server"), *args], env=environment(binary),
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
