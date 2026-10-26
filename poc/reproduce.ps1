# TokenTrail PoC - end-to-end reproduction (Windows PowerShell 5.1+, run from poc\)
# Needs: Docker with an Ollama container, git, Python 3.11+. Installs nothing system-wide.
param(
    [string]$Container = "boring_greider",
    [string]$LlamaTag = "b11793"
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# 1. Model: qwen3:4b out of Ollama as a plain GGUF
New-Item -ItemType Directory -Force models, third_party, work | Out-Null
if (-not (Test-Path models\qwen3-4b.gguf)) {
    docker exec $Container ollama pull qwen3:4b
    $from = (docker exec $Container ollama show qwen3:4b --modelfile | Select-String '^FROM ').ToString().Substring(5).Trim()
    docker cp "${Container}:$from" models\qwen3-4b.gguf
}
(Get-FileHash models\qwen3-4b.gguf -Algorithm SHA256).Hash

# 2. Pinned llama.cpp release binary + matching source (for gguf-py and reference)
$zip = "third_party\llama-$LlamaTag-bin-win-cpu-x64.zip"
if (-not (Test-Path third_party\llama-bin\llama-server.exe)) {
    Invoke-WebRequest "https://github.com/ggml-org/llama.cpp/releases/download/$LlamaTag/llama-$LlamaTag-bin-win-cpu-x64.zip" -OutFile $zip
    Expand-Archive $zip third_party\llama-bin -Force
}
if (-not (Test-Path third_party\llama.cpp-src)) {
    git clone --depth 1 --branch $LlamaTag https://github.com/ggml-org/llama.cpp.git third_party\llama.cpp-src
}

# 3. Local virtualenv
if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\python -m pip install -q -r requirements.txt .\third_party\llama.cpp-src\gguf-py
$py = ".\.venv\Scripts\python"

# 4. Layer-0 vocabulary tables (~10 s)
& $py -c "import sys; sys.path.insert(0, 'src'); import tt_common as t; t.build_tables(t.Model('models/qwen3-4b.gguf'), 'work/qwen3-4b_l0_tables.npz')"

# 5. Acquire: scripted conversations + slot saves (about 5-8 min per config on a 16-core CPU)
& $py src\run_conversations.py --config fa_off_c4096     --fa off --ctx 4096
& $py src\run_conversations.py --config fa_on_c4096      --fa on  --ctx 4096
& $py src\run_conversations.py --config fa_off_c16384    --fa off --ctx 16384
& $py src\run_conversations.py --config fa_on_c4096_q8_0 --fa on  --ctx 4096 --ctk q8_0 --ctv q8_0

# 6. Analyse: E1 + E2 for every slot file -> results\results.md, results\results.json
& $py src\evaluate.py
