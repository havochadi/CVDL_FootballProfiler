<#
Build the model archive and run the football detector on TorchServe, on the local NVIDIA GPU.

Needs Docker Desktop with GPU support (WSL 2 backend) and the exported model
(python deploy/export_models.py --only torchscript).

  .\deploy\torchserve\serve.ps1            # archive, build the image, start the server
  .\deploy\torchserve\serve.ps1 -Stop      # stop and remove the container

Then: http://127.0.0.1:8090/ping, and python deploy/torchserve/client.py <image>
#>
param([switch]$Stop, [string]$Weights = '')
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$deploy = Split-Path $here
if ($Stop) { docker rm -f pitchprofile-torchserve | Out-Null; 'stopped'; return }

if (-not $Weights) {
    $data = (Get-Content (Join-Path (Split-Path $deploy) '.data-location') -Raw).Trim()
    $Weights = Join-Path (Split-Path $data) 'weights\deploy'
}
$model = Join-Path $Weights 'yolo26x_1280x736_fp16.torchscript'
if (-not (Test-Path $model)) { throw "Missing $model; run python deploy/export_models.py --only torchscript" }
$store = Join-Path $Weights 'model-store'
New-Item -ItemType Directory -Force $store | Out-Null

# 1. Model archive (.mar): the TorchScript weights, the handler and the shared pre/post-processing.
docker run --rm -v "${Weights}:/w" -v "${deploy}:/src:ro" --entrypoint torch-model-archiver pytorch/torchserve:latest-gpu `
    --model-name football_detector --version 1.0 `
    --serialized-file /w/yolo26x_1280x736_fp16.torchscript `
    --handler /src/torchserve/yolo_handler.py --extra-files "/src/detector_core.py,/src/torch_detector.py" `
    --export-path /w/model-store --force
if ($LASTEXITCODE) { throw 'torch-model-archiver failed' }

# 2. Image and server.
docker build -t pitchprofile-torchserve $here
if ($LASTEXITCODE) { throw 'docker build failed' }
docker rm -f pitchprofile-torchserve 2>$null | Out-Null
docker run -d --name pitchprofile-torchserve --gpus all -p 127.0.0.1:8090:8080 -p 127.0.0.1:8091:8081 -p 127.0.0.1:8092:8082 `
    -v "${store}:/home/model-server/model-store" pitchprofile-torchserve
if ($LASTEXITCODE) { throw 'docker run failed' }

for ($i = 0; $i -lt 60; $i++) {
    try { if ((Invoke-RestMethod http://127.0.0.1:8090/ping).status -eq 'Healthy') { 'TorchServe is up: http://127.0.0.1:8090/predictions/football_detector'; return } } catch {}
    Start-Sleep 2
}
throw 'TorchServe did not become healthy; see: docker logs pitchprofile-torchserve'
