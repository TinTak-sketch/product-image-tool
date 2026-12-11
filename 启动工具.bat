@echo off
chcp 65001 >nul
pushd "%~dp0"
set "PY=%~dp0py\pythonw.exe"
if not exist "%PY%" (
  echo [ERROR] 找不到自带运行环境 py\pythonw.exe，请确认压缩包完整解压。
  pause
  popd
  exit /b 1
)
if not exist "%~dp0可视化.py" (
  echo [ERROR] 找不到 可视化.py，请确认压缩包完整解压。
  pause
  popd
  exit /b 1
)
start "" /D "%~dp0" "%PY%" "%~dp0可视化.py"
popd
