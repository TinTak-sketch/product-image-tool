@echo off
chcp 65001 >nul
title 产品图精修 · 本地网页版
pushd "%~dp0"
set "PY=%~dp0py\python.exe"
if not exist "%PY%" (
  echo [ERROR] 找不到自带运行环境 py\python.exe
  pause
  popd
  exit /b 1
)
if not exist "%~dp0web_server.py" (
  echo [ERROR] 找不到 web_server.py
  pause
  popd
  exit /b 1
)
"%PY%" "%~dp0web_server.py" %*
popd
pause
