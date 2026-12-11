@echo off
chcp 65001 >nul
pushd "%~dp0"
set "PY=%~dp0py\python.exe"
if not exist "%PY%" (
  echo [ERROR] 找不到自带运行环境 py\python.exe，请确认压缩包完整解压。
  pause
  popd
  exit /b 1
)
"%PY%" retouch.py %*
echo.
echo 处理完成。成品在 output 文件夹。
pause
popd
