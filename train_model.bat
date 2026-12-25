@echo off
echo ========================================================
echo   Starting / Resuming 40-Class YOLO Training
echo ========================================================
echo.
echo Device: NVIDIA RTX 4050 GPU
echo Model : YOLO11m (40 Classes)
echo.
.\venv\Scripts\python.exe train_quickpick_40.py
pause

