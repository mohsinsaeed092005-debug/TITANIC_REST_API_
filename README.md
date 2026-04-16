# Titanic FastAPI Run Guide

This project runs the Titanic survival prediction model using FastAPI.

## Files
- API file: `name.py`
- Dataset (place in same folder): `train.csv` or `sample-data.csv`
- Local wheels (offline install): `*.whl`
- Extracted local packages: `_deps/`

## Start Server (Browser)
1. Open PowerShell and go to project folder:
   ```powershell
   cd "C:\Users\Ahsan Op\Desktop\semister 5\Ai(artificial intelligence\project titanic\Titanic Passenger Survival Prediction System using Train-Test Split Approach"
   ```
2. Run the server:
   ```powershell
   $env:PYTHONPATH="$PWD\_deps"; python -m uvicorn name:app --host 127.0.0.1 --port 8000
   ```
3. Open in browser:
   ```
   http://127.0.0.1:8000/docs
   ```

## If Port 8000 Is Busy
Run with a new port:
```powershell
$env:PYTHONPATH="$PWD\_deps"; python -m uvicorn name:app --host 127.0.0.1 --port 8001
```
Then open:
```
http://127.0.0.1:8001/docs
```

## Notes
- If model is slow the first time, it is training on first run.
- Keep CSV and `name.py` in the same folder.
