@echo off
REM One-click offline demo for NeuroFence (Windows)
cd /d %~dp0
python -m neurofence demo --prompts 2000
echo.
echo Open the forensic reports in any browser:
echo   reports\neurofence_clean.html
echo   reports\neurofence_poisoned.html
pause
