$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
$hooks = Join-Path $repo '.git\hooks'
$hook = Join-Path $hooks 'post-commit'

if (-not (Test-Path $hooks)) {
    throw "Git hooks directory not found: $hooks"
}

$content = @'
#!/bin/sh
# Auto-push after commit; a failed push does not block the local commit.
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

Write-Host "Installed post-commit hook: $hook"
