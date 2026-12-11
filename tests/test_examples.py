"""Validate runnable SDK examples in examples/."""
import ast, pathlib, shutil, subprocess, pytest

EXAMPLES_DIR = pathlib.Path(__file__).resolve().parent.parent / "examples"
EXPECTED = ["README.md", "openai_chat.py", "anthropic_messages.py", "openai_chat.mjs", "anthropic_messages.mjs"]

def test_example_files_exist():
    for name in EXPECTED:
        p = EXAMPLES_DIR / name
        assert p.is_file() and p.read_text(encoding="utf-8").strip()

@pytest.mark.parametrize("filename", ["openai_chat.py", "anthropic_messages.py"])
def test_python_examples(filename):
    src = (EXAMPLES_DIR / filename).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=filename)
    assert any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body)
    assert "http://127.0.0.1:8080" in src and "\"kllm\"" in src

@pytest.mark.parametrize("filename", ["openai_chat.mjs", "anthropic_messages.mjs"])
def test_node_examples(filename):
    p = EXAMPLES_DIR / filename
    src = p.read_text(encoding="utf-8")
    assert "http://127.0.0.1:8080" in src and "\"kllm\"" in src
    assert "text_stream" not in src      # Python SDK API; the Node MessageStream streams via .on("text") / events
    if shutil.which("node"):
        res = subprocess.run(["node", "--check", str(p)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
