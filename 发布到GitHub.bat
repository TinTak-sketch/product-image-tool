@echo off
chcp 65001 >nul
pushd "%~dp0"

git add -A
if errorlevel 1 goto failed

git diff --cached --quiet
if errorlevel 1 goto commit

echo 没有需要发布的新修改。
goto end

:commit
git commit -m "自动发布 %date% %time%"
if errorlevel 1 goto failed

git push origin main
if errorlevel 1 goto failed

echo.
echo 已发布到 GitHub。
goto end

:failed
echo.
echo 发布失败，请检查上方错误信息。

:end
popd
pause
