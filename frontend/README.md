# IntelliDoc AI frontend

The Streamlit interface talks only to the FastAPI service. Start the backend and UI in two PowerShell terminals from the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload
```

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend\app.py
```

The backend defaults to `http://127.0.0.1:8000`. Set `INTELLIDOC_API_URL` if it is running elsewhere. Chat also needs `GEMINI_API_KEY` set in the project `.env`, followed by an API restart.
