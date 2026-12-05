#!/usr/bin/env bash
set -euo pipefail

POLICYRAG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$POLICYRAG_DIR"
export PATH="$HOME/.local/bin:$PATH:/opt/homebrew/bin:/usr/local/bin"

if [ ! -x .venv/bin/python ]; then
  if ! command -v uv >/dev/null; then
    echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/"
    exit 1
  fi
  uv venv --python 3.12 .venv
fi

if ! .venv/bin/python -c 'from importlib.util import find_spec; assert all(find_spec(name) for name in ("streamlit", "faiss", "sentence_transformers", "langchain_community", "langchain_huggingface", "langchain_text_splitters", "pypdf", "reportlab", "requests"))' >/dev/null 2>&1; then
  if ! command -v uv >/dev/null; then
    echo "Install uv to complete the PolicyRAG dependencies."
    exit 1
  fi
  uv pip install --python .venv/bin/python -r requirements.txt
fi

if ! compgen -G 'data/mock_policies/*.pdf' >/dev/null; then
  .venv/bin/python scripts/create_mock_pdfs.py
fi
if [ ! -f indexes/faiss_policy_index/index.faiss ] || [ ! -f indexes/faiss_policy_index/index.pkl ]; then
  .venv/bin/python scripts/build_index.py
fi

.venv/bin/python scripts/configure_streamlit.py
echo "PolicyRAG is available at http://127.0.0.1:8502"
exec .venv/bin/python -m streamlit run demo_app.py --server.address 127.0.0.1 --server.port 8502 --server.headless true
