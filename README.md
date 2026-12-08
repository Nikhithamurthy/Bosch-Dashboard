# Unified Dashboard

Cross-system log-anomaly correlation, prediction, and advisor dashboard (HDFS, BGL, OpenStack -> Agent 4 -> Advisor -> Streamlit). Runs 100% locally with no paid APIs, cloud services, or API keys.

## Quick Start (Windows PowerShell)

1. **Install dependencies** (Python 3.10+):
   ```powershell
   pip install -r requirements.txt
   ```

2. **Generate demo anomaly events (`events.json`)**:
   ```powershell
   python make_fake_events.py
   ```

3. **Launch the Unified Dashboard**:
   ```powershell
   streamlit run app.py
   ```

> **Optional local LLM**: If [Ollama](https://ollama.com/) is running locally (`http://127.0.0.1:11434`), enable **"Use local LLM (Ollama) for advice"** in the sidebar. If Ollama is not installed or unavailable, the Advisor automatically falls back to its built-in template engine.
