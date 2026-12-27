"""Execution of the results notebook on the stored outputs."""

import nbformat
from nbclient import NotebookClient

from bank_clustering import config


def main() -> None:
    """Run the notebook in place, without execution times so that equal outputs give equal files."""
    notebook = nbformat.read(config.NOTEBOOK, as_version=4)
    NotebookClient(notebook, kernel_name="python3", record_timing=False,
                   resources={"metadata": {"path": str(config.NOTEBOOK.parent)}}).execute()
    nbformat.write(notebook, config.NOTEBOOK)
