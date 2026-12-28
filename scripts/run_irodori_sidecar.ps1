# ──────────────────────────────────────────────────────────────
# Lab Lounge — Irodori-TTS サイドカー起動スクリプト
# ──────────────────────────────────────────────────────────────
# irodori-tts の HTTP サイドカー (sidecar/irodori_server.py) を irodori 専用の
# uv venv で起動する。L2 本体 (lab-lounge の venv) とは別環境で torch + CUDA を
# 使うため、--directory で irodori リポを指定して uv run する。
#
# 【前提】
#   - irodori-tts が、動かす版のフォルダに clone + uv sync 済み
#     (CUDA バックエンド extra で同期されていること。手順は sidecar/README.md)
#   - weights が HF_HOME (既定 T:\irodori-tts\hf-cache) に DL 済み
#   - GPU (CUDA) が利用可能
#
# 【使い方】
#   .\scripts\run_irodori_sidecar.ps1                       # v5 を 18080 で起動
#   .\scripts\run_irodori_sidecar.ps1 -Models vd            # ひとつ前の版で起動（声を戻すとき）
#   .\scripts\run_irodori_sidecar.ps1 -Port 50081
#   .\scripts\run_irodori_sidecar.ps1 -AllowDownload        # 初回だけ。weights を取得する
#
# 【環境変数による上書き (任意)】
#   L2_IRODORI_V5_REPO  : v5 の irodori リポのパス (既定 T:\irodori-tts\Irodori-TTS-v5)
#   L2_IRODORI_REPO     : vd の irodori リポのパス (既定 T:\irodori-tts\Irodori-TTS)
#   L2_IRODORI_HF_HOME  : weights キャッシュ (既定 T:\irodori-tts\hf-cache。どちらの版も同じ場所)
#
# 通常は aibyss-workspace の start-services.ps1 (-Irodori) から別ウィンドウで起動される。
# ──────────────────────────────────────────────────────────────

param(
    [int]$Port = 18080,
    [ValidateSet("v5", "vd")]
    [string]$Models = "v5",
    [switch]$AllowDownload
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot                    # aibyss-lab-lounge
$SidecarScript = Join-Path $RepoRoot "sidecar\irodori_server.py"

# irodori リポ / HF キャッシュは環境変数で上書き可。未設定なら既定パス。
if ($Models -eq "v5") {
    $RepoVariable = "L2_IRODORI_V5_REPO"
    $IrodoriRepo = if ($env:L2_IRODORI_V5_REPO) { $env:L2_IRODORI_V5_REPO } else { "T:\irodori-tts\Irodori-TTS-v5" }
} else {
    $RepoVariable = "L2_IRODORI_REPO"
    $IrodoriRepo = if ($env:L2_IRODORI_REPO) { $env:L2_IRODORI_REPO } else { "T:\irodori-tts\Irodori-TTS" }
}
$HfHome = if ($env:L2_IRODORI_HF_HOME) { $env:L2_IRODORI_HF_HOME } else { "T:\irodori-tts\hf-cache" }
# 相対パスは、いまのフォルダから見た絶対パスに直す (uv run --directory で、基準のフォルダが変わるため)。
$IrodoriRepo = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($IrodoriRepo)
$HfHome = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($HfHome)

# ── 事前チェック (第三者が立ち上げやすいよう、失敗時に原因を明示) ──
if (-not (Test-Path $SidecarScript)) {
    Write-Error "サイドカースクリプトが見つかりません: $SidecarScript"
    exit 1
}
if (-not (Test-Path $IrodoriRepo)) {
    Write-Error "$Models の irodori リポが見つかりません: $IrodoriRepo ($RepoVariable で上書き可。用意のしかたは sidecar/README.md)"
    exit 1
}
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Error "uv が PATH にありません。https://docs.astral.sh/uv/ を参照してください。"
    exit 1
}

# weights キャッシュの場所。本体の場所は、環境変数ではなく引数 (--repo) で渡す。
# WHY: ここで入れた環境変数は、同じ窓に残る。L2_IRODORI_REPO に v5 の場所を入れると、次に同じ窓で
#      vd を起動したときに v5 の本体を使ってしまう。
$env:HF_HOME = $HfHome
# WHY: 起動時に上流の更新を無言で取り込むと、調整済みの声が変わる。既定では取得済みの weights だけを使い、
#      取得するときは -AllowDownload で明示する。
$env:HF_HUB_OFFLINE = if ($AllowDownload) { "0" } else { "1" }

Write-Host ""
Write-Host "════════════════════════════════════════════════════════════" -ForegroundColor Cyan
Write-Host " Irodori-TTS サイドカー起動" -ForegroundColor Cyan
Write-Host "════════════════════════════════════════════════════════════" -ForegroundColor Cyan
Write-Host "  models       : $Models"
Write-Host "  irodori repo : $IrodoriRepo"
Write-Host "  HF_HOME      : $HfHome"
Write-Host "  port         : $Port"
Write-Host "  weights 取得 : $(if ($AllowDownload) { '許可' } else { 'しない（取得済みのみ）' })"
Write-Host ""
Write-Host "  モデルロードに数十秒かかります。'起動完了' ログが出るまでお待ちください。" -ForegroundColor Yellow
Write-Host ""

# irodori の venv で起動。--no-sync で CUDA バックエンド extra を維持したまま実行する
# (uv run のデフォルト同期は backend extra を落としてしまうため。bench と同じ流儀)。
uv run --directory $IrodoriRepo --no-sync python $SidecarScript --port $Port --models $Models --repo $IrodoriRepo
