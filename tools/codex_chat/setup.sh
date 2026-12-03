#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
tool_dir=$PWD
python_bin=${PYTHON:-python3}
if [[ -z "${PYTHON:-}" ]] && command -v python >/dev/null; then
    python_bin=python
fi

command -v codex >/dev/null || { echo "Codex CLI is missing from PATH." >&2; exit 1; }
"$python_bin" -c 'import ipykernel'
jupyter_data=${JUPYTER_DATA_DIR:-$("$python_bin" -m jupyter --data-dir)}
if ! PYTHONPATH="$tool_dir/.deps" "$python_bin" -c \
    'import ipywidgets, markdown_it; assert ipywidgets.__version__.startswith("8.")' 2>/dev/null ||
    [[ ! -f .deps/share/jupyter/labextensions/@jupyter-widgets/jupyterlab-manager/package.json ]]; then
    packages=('ipywidgets==8.1.8' 'jupyterlab-widgets==3.0.16' 'markdown-it-py==4.0.0')
    if command -v uv >/dev/null; then
        uv pip install --no-cache --link-mode copy --python "$python_bin" --target "$tool_dir/.deps" "${packages[@]}"
    else
        "$python_bin" -m pip install --target "$tool_dir/.deps" "${packages[@]}"
    fi
fi

extension="$jupyter_data/labextensions/@jupyter-widgets/jupyterlab-manager"
if [[ ! -e "$extension/package.json" ]]; then
    mkdir -p -- "$extension"
    # JupyterLab only serves assets that are physically inside a static root.
    cp -R -- "$tool_dir/.deps/share/jupyter/labextensions/@jupyter-widgets/jupyterlab-manager/." "$extension/"
fi

echo "Refresh JupyterLab, open Codex_Chat.ipynb next to setup.sh, and run the launch cell."
