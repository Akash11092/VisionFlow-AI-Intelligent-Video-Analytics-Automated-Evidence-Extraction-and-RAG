@echo off
cd /d %~dp0
if not exist .venv (py -3.11 -m venv .venv || exit /b 1)
call .venv\Scripts\activate
pip install -q -r requirements.txt || (pause & exit /b 1)
streamlit run frontend/app.py --server.maxUploadSize 200
pause
