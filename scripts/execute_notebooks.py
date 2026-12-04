"""Build, execute top-to-bottom, and export HTML for all 6 RetailPulse Jupyter notebooks."""

from __future__ import annotations

from pathlib import Path
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

from scripts.build_notebooks import build_all_notebooks
from src.config import NOTEBOOKS_HTML_DIR, ROOT_DIR, ensure_directories


def execute_and_export_notebooks() -> None:
    """Create, execute top-to-bottom, save outputs, and export HTML for all notebooks."""
    ensure_directories()
    nb_paths = build_all_notebooks()
    html_exporter = HTMLExporter()

    for nb_path in nb_paths:
        print(f"Executing {nb_path.name}...", flush=True)
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)

        client = NotebookClient(
            nb,
            timeout=300,
            kernel_name="python3",
            resources={"metadata": {"path": str(ROOT_DIR)}},
        )
        client.execute()

        with open(nb_path, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)

        body, _ = html_exporter.from_notebook_node(nb)
        html_path = NOTEBOOKS_HTML_DIR / f"{nb_path.stem}.html"
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(body)
        print(f"  Saved executed notebook & HTML -> {html_path.name}", flush=True)


if __name__ == "__main__":
    execute_and_export_notebooks()
