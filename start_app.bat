@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Dang khoi dong giao dien Streamlit...
python -m streamlit run app.py
pause
