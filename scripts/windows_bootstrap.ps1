[CmdletBinding()]
param(
    [switch]$CheckOnly,
    [switch]$NoLaunch,
    [switch]$CreateShortcut,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ForwardArgs
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $ProjectRoot

Write-Host ''
Write-Host '============================================================' -ForegroundColor Cyan
Write-Host '  Information Diet Manager · 本地运行环境一键自举向导' -ForegroundColor Cyan
Write-Host '  Manage the information you take in every day like your diet.' -ForegroundColor DarkCyan
Write-Host '============================================================' -ForegroundColor Cyan

function Find-Python312 {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        try {
            $ver = & py -3.12 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
            if ($LASTEXITCODE -eq 0 -and "$ver".Trim() -eq '3.12') {
                return @('py', '-3.12')
            }
        } catch {}
    }
    foreach ($candidate in @('python', 'python3')) {
        if (Get-Command $candidate -ErrorAction SilentlyContinue) {
            try {
                $ver = & $candidate -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
                if ($LASTEXITCODE -eq 0 -and "$ver".Trim() -eq '3.12') {
                    return @($candidate)
                }
            } catch {}
        }
    }
    $localPrograms = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
    if (Test-Path -LiteralPath $localPrograms) {
        return @($localPrograms)
    }
    return $null
}

# 1. Portable embedded runtime fast-path
$PortablePyW = Join-Path $ProjectRoot 'runtime\python\pythonw.exe'
$PortablePy = Join-Path $ProjectRoot 'runtime\python\python.exe'
if (Test-Path -LiteralPath $PortablePy) {
    Write-Host '[1/3] 检测到内置免安装 Python 3.12 运行时。' -ForegroundColor Green
    if ($CheckOnly) {
        & $PortablePy 'scripts\run_desktop.py' --headless-check
        exit $LASTEXITCODE
    }
    if (-not $NoLaunch) {
        if (Test-Path -LiteralPath $PortablePyW) {
            Start-Process -FilePath $PortablePyW -ArgumentList (@('scripts\run_desktop.py') + $ForwardArgs) -WorkingDirectory $ProjectRoot
        } else {
            & $PortablePy 'scripts\run_desktop.py' @ForwardArgs
        }
    }
    exit 0
}

# 2. Ensure CPython 3.12 is available
$PyCmd = Find-Python312
if (-not $PyCmd) {
    Write-Host '[提示] 未在系统中检测到 Python 3.12（64 位）。' -ForegroundColor Yellow
    if ((Get-Command winget -ErrorAction SilentlyContinue) -and -not $CheckOnly) {
        $ans = Read-Host '是否通过 Windows 官方 winget 自动安装 Python 3.12？[Y/n]'
        if ([string]::IsNullOrWhiteSpace($ans) -or $ans -match '^[Yy]') {
            & winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
            $PyCmd = Find-Python312
        }
    }
    if (-not $PyCmd) {
        Write-Host '请先安装 Python 3.12 (Windows x64)：https://www.python.org/downloads/' -ForegroundColor Red
        exit 1
    }
}

$VenvPy = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$VenvPyW = Join-Path $ProjectRoot '.venv\Scripts\pythonw.exe'

if (-not (Test-Path -LiteralPath $VenvPy)) {
    Write-Host '[1/4] 正在创建本地隔离虚拟环境 (.venv)...' -ForegroundColor Cyan
    if ($PyCmd.Count -gt 1) {
        & $PyCmd[0] $PyCmd[1] -m venv (Join-Path $ProjectRoot '.venv')
    } else {
        & $PyCmd[0] -m venv (Join-Path $ProjectRoot '.venv')
    }
    if ($LASTEXITCODE -ne 0) { throw '创建 .venv 失败。' }
}

# Check if runtime dependencies (uvicorn + fastapi) are already installed
$DepsReady = $false
try {
    & $VenvPy -c "import fastapi, uvicorn, pydantic, multipart" 2>$null
    if ($LASTEXITCODE -eq 0) { $DepsReady = $true }
} catch {}

if (-not $DepsReady) {
    Write-Host '[2/4] 正在从 SHA-256 锁定清单安装最小运行时依赖...' -ForegroundColor Cyan
    & $VenvPy -m pip --isolated install --disable-pip-version-check --index-url https://pypi.org/simple --only-binary=:all: --require-hashes -r requirements/locks/installer.txt
    if ($LASTEXITCODE -ne 0) { throw '安装 installer.txt 失败。' }
    & $VenvPy -m pip --isolated install --disable-pip-version-check --index-url https://pypi.org/simple --only-binary=:all: --require-hashes -r requirements/locks/runtime-windows-py312.txt
    if ($LASTEXITCODE -ne 0) { throw '安装 runtime-windows-py312.txt 失败。' }
} else {
    Write-Host '[2/4] 本地 Python 运行时依赖已就绪。' -ForegroundColor Green
}

# 3. Ensure compiled frontend static bundle exists
$DistIndex = Join-Path $ProjectRoot 'frontend\dist\index.html'
if (-not (Test-Path -LiteralPath $DistIndex)) {
    Write-Host '[3/4] 首次运行：正在编译前端液态玻璃工作台静态产物...' -ForegroundColor Cyan
    if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
        Write-Host '缺少 frontend/dist 且未检测到 Node.js/npm，请安装 Node.js LTS 或使用免安装便携包。' -ForegroundColor Red
        exit 1
    }
    if (-not (Test-Path -LiteralPath (Join-Path $ProjectRoot 'frontend\node_modules'))) {
        & npm --prefix (Join-Path $ProjectRoot 'frontend') ci
        if ($LASTEXITCODE -ne 0) { throw '前端依赖安装失败。' }
    }
    & npm --prefix (Join-Path $ProjectRoot 'frontend') run build
    if ($LASTEXITCODE -ne 0) { throw '前端静态构建失败。' }
} else {
    Write-Host '[3/4] 前端工作台静态产物已就绪。' -ForegroundColor Green
}

# 4. Run headless self-check to guarantee healthy loopback startup
Write-Host '[4/4] 正在执行本机回环与免密握手自检...' -ForegroundColor Cyan
& $VenvPy 'scripts\run_desktop.py' --headless-check
if ($LASTEXITCODE -ne 0) {
    Write-Host '本机启动自检未通过，请检查端口或目录权限。' -ForegroundColor Red
    exit $LASTEXITCODE
}

if ($CreateShortcut) {
    & $VenvPy -c "from scripts.run_desktop import create_windows_desktop_shortcut; create_windows_desktop_shortcut()" | Out-Null
}

if ($CheckOnly -or $NoLaunch) {
    Write-Host '自举与健康检查全部通过！' -ForegroundColor Green
    exit 0
}

Write-Host '正在启动系统托盘与信息饮食工作台...' -ForegroundColor Green
if (Test-Path -LiteralPath $VenvPyW) {
    Start-Process -FilePath $VenvPyW -ArgumentList (@('scripts\run_desktop.py') + $ForwardArgs) -WorkingDirectory $ProjectRoot
} else {
    & $VenvPy 'scripts\run_desktop.py' @ForwardArgs
}
exit 0
