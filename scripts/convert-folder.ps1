param(
  [Parameter(Mandatory = $true)]
  [string[]]$Inputs,
  [string]$Title = "",
  [string]$OutFile = "",
  [string]$HomrUrl = "http://localhost:8100",
  [string]$Token = ""
)

$ErrorActionPreference = "Stop"

$files = New-Object System.Collections.Generic.List[System.IO.FileInfo]
$allowed = @(".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".pdf")

foreach ($item in $Inputs) {
  $resolved = Resolve-Path $item
  foreach ($r in $resolved) {
    $p = $r.Path
    if (Test-Path $p -PathType Container) {
      Get-ChildItem -Path $p -File |
        Where-Object { $allowed -contains $_.Extension.ToLowerInvariant() } |
        Sort-Object { [regex]::Replace($_.Name, '\d+', { param($m) $m.Value.PadLeft(10, '0') }) } |
        ForEach-Object { $files.Add($_) }
    } elseif (Test-Path $p -PathType Leaf) {
      $files.Add((Get-Item $p))
    }
  }
}

if ($files.Count -eq 0) {
  throw "No sheet music images or PDFs found in the provided input(s)."
}

Write-Host "Sending $($files.Count) file(s) to $HomrUrl/convert ..." -ForegroundColor Cyan
$files | ForEach-Object { Write-Host "  - $($_.Name)" -ForegroundColor Gray }

Add-Type -AssemblyName System.Net.Http
$handler = New-Object System.Net.Http.HttpClientHandler
$client = New-Object System.Net.Http.HttpClient($handler)
$client.Timeout = [TimeSpan]::FromMinutes(10)

$content = New-Object System.Net.Http.MultipartFormDataContent
$streams = New-Object System.Collections.Generic.List[System.IO.Stream]

try {
  if ($Token) {
    $client.DefaultRequestHeaders.Add("X-OMR-Token", $Token)
  }
  if ($Title) {
    $content.Add((New-Object System.Net.Http.StringContent($Title)), "title")
  }
  foreach ($f in $files) {
    $fs = [System.IO.File]::OpenRead($f.FullName)
    $streams.Add($fs)
    $sc = New-Object System.Net.Http.StreamContent($fs)
    $content.Add($sc, "files", $f.Name)
  }

  $resp = $client.PostAsync("$($HomrUrl.TrimEnd('/'))/convert", $content).GetAwaiter().GetResult()
  $body = $resp.Content.ReadAsStringAsync().GetAwaiter().GetResult()
  if (-not $resp.IsSuccessStatusCode) {
    throw "HOMR request failed ($([int]$resp.StatusCode)): $body"
  }

  $json = $body | ConvertFrom-Json
  $destPath = if ($OutFile) {
    $OutFile
  } else {
    Join-Path $files[0].DirectoryName $json.filename
  }

  [System.IO.File]::WriteAllText($destPath, $json.musicxml, [System.Text.UTF8Encoding]::new($false))
  $mode = if ($json.cuda_used) { "CUDA GPU" } else { "CPU" }
  Write-Host "Saved $($json.page_count)-page score ($mode, $($json.elapsed_sec)s): $destPath" -ForegroundColor Green
} finally {
  foreach ($s in $streams) { $s.Dispose() }
  $content.Dispose()
  $client.Dispose()
}
