# Docmind

A private document Q&A app. Upload a PDF, CSV, or TXT file and ask questions about it in a chat window. Answers are grounded only in the file you uploaded — if the answer isn't in there, it says so instead of guessing. Everything runs locally via [Ollama](https://ollama.com); your files never leave your computer.

## Run it

1. Install [Python](https://www.python.org/downloads/) and [Ollama](https://ollama.com).
2. Pull the two models Docmind uses:
   ```
   ollama pull llama3.1:8b
   ollama pull nomic-embed-text
   ```
3. Install dependencies and run:
   ```
   pip install -r requirements.txt
   streamlit run app.py
   ```
4. Your browser opens to the app. Upload a file in the sidebar, then ask a question.

## Limitations

- Can't answer aggregate questions (averages, counts, totals) — it only ever looks at a few matching chunks per question, never the whole file at once.
- Large CSVs take a while to process the first time. Measured: 54,062 rows took ~11 minutes end to end (~80 rows/sec) — speed depends on your machine. Re-uploading the same unchanged file is instant.
- CSVs over 100,000 rows are truncated to the first 100,000, with a warning shown.
- Only searches the currently uploaded file, not multiple files at once.
- Built and tested against an 8GB GPU. Works without one, just slower.
