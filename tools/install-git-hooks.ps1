$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
$hooks = Join-Path $repo '.git\hooks'
$hook = Join-Path $hooks 'post-commit'

if (-not (Test-Path $hooks)) {
    throw "找不到 Git hooks 目录：$hooks"
}

$content = @'
#!/bin/sh
# 提交后自动推送到 GitHub；推送失败不阻断本地提交。
branch="$(git symbolic-ref --short HEAD 2>/dev/null)" || exit 0
if [ "$branch" = "main" ]; then
  git push origin main || echo "[auto-push] push failed, run: git push origin main"
fi
'@

[IO.File]::WriteAllText(
    $hook,
    $content.Replace("`r`n", "`n"),
    (New-Object Text.UTF8Encoding($false))
)

Write-Host "已安装 post-commit 自动推送钩子：$hook"
