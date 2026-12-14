# Installs Hasta on Windows:
#   powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/thrishankkuntimaddi/hasta/main/install.ps1 | iex"
$ErrorActionPreference = "Stop"
$Repo = if ($env:HASTA_REPO) { $env:HASTA_REPO } else { "https://github.com/thrishankkuntimaddi/hasta" }

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  Write-Host "Getting uv (a small Python installer)..." -ForegroundColor Yellow
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

Write-Host "Installing Hasta..." -ForegroundColor Yellow
uv tool install --force --python 3.12 "hasta[all] @ git+$Repo"
uv tool update-shell | Out-Null

Write-Host "Setting up..." -ForegroundColor Yellow
$bin = (uv tool dir --bin)
& "$bin\hasta.exe" setup
Write-Host "Done. Start Hasta with: hasta   (open a new terminal if the command isn't found)" -ForegroundColor Yellow
