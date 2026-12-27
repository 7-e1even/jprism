$ErrorActionPreference = "Stop"

$Repo = "7-e1even/jprism"
$BinName = "jprism.exe"
$Target = "x86_64-pc-windows-msvc"
$Archive = "jprism-$Target.zip"
$InstallDir = if ($env:JPRISM_INSTALL_DIR) { $env:JPRISM_INSTALL_DIR } else { Join-Path $HOME ".local\bin" }
$Version = if ($env:JPRISM_VERSION) { $env:JPRISM_VERSION } else { "latest" }

if ($Version -eq "latest") {
    $BaseUrl = "https://github.com/$Repo/releases/latest/download"
} else {
    $Tag = if ($Version.StartsWith("v")) { $Version } else { "v$Version" }
    $BaseUrl = "https://github.com/$Repo/releases/download/$Tag"
}

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("jprism-install-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TmpDir | Out-Null

try {
    Write-Host "Installing jprism ($Version, $Target)..."
    $ArchivePath = Join-Path $TmpDir $Archive
    $ChecksumsPath = Join-Path $TmpDir "checksums.txt"

    Invoke-WebRequest -Uri "$BaseUrl/$Archive" -OutFile $ArchivePath -UseBasicParsing
    Invoke-WebRequest -Uri "$BaseUrl/checksums.txt" -OutFile $ChecksumsPath -UseBasicParsing

    $ExpectedHash = $null
    foreach ($line in Get-Content $ChecksumsPath) {
        $parts = $line -split '\s+'
        if ($parts.Length -ge 2 -and $parts[1].TrimStart('*') -eq $Archive) {
            $ExpectedHash = $parts[0].ToLowerInvariant()
            break
        }
    }
    if (-not $ExpectedHash) {
        throw "Could not find checksum entry for $Archive in checksums.txt"
    }

    $ActualHash = (Get-FileHash -Path $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($ActualHash -ne $ExpectedHash) {
        throw "Checksum mismatch for $Archive (expected $ExpectedHash, got $ActualHash)"
    }

    $ExtractDir = Join-Path $TmpDir "extract"
    Expand-Archive -Path $ArchivePath -DestinationPath $ExtractDir -Force

    $BinSrc = Join-Path $ExtractDir $BinName
    if (-not (Test-Path $BinSrc)) {
        throw "Archive did not contain expected binary '$BinName'"
    }

    New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
    $BinDst = Join-Path $InstallDir $BinName
    Move-Item -Path $BinSrc -Destination $BinDst -Force

    Write-Host "Installed jprism to $BinDst"
    & $BinDst --version

    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $PathEntries = if ($UserPath) { $UserPath -split ';' } else { @() }
    if ($PathEntries -notcontains $InstallDir) {
        $NewPath = if ($UserPath) { "$UserPath;$InstallDir" } else { $InstallDir }
        [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
        $env:Path = "$env:Path;$InstallDir"
        Write-Host "Added '$InstallDir' to your User PATH. Restart your terminal if needed."
    }
} finally {
    Remove-Item -Path $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
