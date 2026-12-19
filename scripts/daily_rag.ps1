# Ежедневный добор ответов LLM (шаг 4) в рамках бесплатного лимита OpenRouter.
# Запускается Планировщиком заданий Windows (задача «ru-rag-sberquad daily RAG»),
# но можно запустить и руками:  powershell -ExecutionPolicy Bypass -File scripts\daily_rag.ps1
#
# Скрипт ничего не коммитит и не пушит — только дописывает ответы
# в results/predictions/ и пишет лог в logs/.

$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot          # корень проекта (папка над scripts/)
Set-Location $root

$logDir = Join-Path $root "logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$log = Join-Path $logDir ("daily_rag_{0}.log" -f (Get-Date -Format "yyyy-MM-dd_HH-mm"))

# UTF-8 — чтобы русский текст в логе не превратился в «кракозябры»;
# unbuffered — чтобы строки попадали в лог сразу, а не в конце.
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
# Python пишет в UTF-8, а Windows PowerShell 5.1 по умолчанию читает вывод
# программ в консольной кодировке CP866 — без этой строки лог будет нечитаем.
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)

"=== Старт: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" | Out-File $log -Encoding utf8
& "$root\.venv\Scripts\python.exe" "$root\src\evaluate_rag.py" *>&1 |
    ForEach-Object { "$_" } |
    # Прогресс-бары и служебные строки PowerShell в логе не нужны.
    Where-Object { $_ -notmatch "Batches:|Loading weights|it/s\]|RemoteException" } |
    Out-File $log -Append -Encoding utf8
"=== Конец: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), код выхода $LASTEXITCODE ===" | Out-File $log -Append -Encoding utf8
