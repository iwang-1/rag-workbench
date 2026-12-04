"""Every notebook must be valid JSON whose code cells parse (IPython magics and shell lines are skipped)."""
import glob
import json

import pytest

NOTEBOOKS = sorted(glob.glob("notebooks/**/*.ipynb", recursive=True))


def _python_only(source) -> str:
    """Blank out shell/magic lines, including backslash continuations of a shell line."""
    out, shell = [], False
    for line in "".join(source).splitlines():
        shell = shell or line.lstrip().startswith(("!", "%", "?"))
        out.append("" if shell else line)
        shell = shell and line.rstrip().endswith("\\")
    return "\n".join(out)


def test_notebooks_found():
    assert len(NOTEBOOKS) >= 15


@pytest.mark.parametrize("path", NOTEBOOKS)
def test_notebook_code_parses(path):
    nb = json.load(open(path))
    for n, cell in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
        compile(_python_only(cell["source"]), f"{path}[{n}]", "exec")
