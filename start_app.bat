@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --browser.serverAddress localhost --browser.gatherUsageStats false
if errorlevel 1 pause

