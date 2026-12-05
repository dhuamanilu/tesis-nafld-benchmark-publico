[CmdletBinding()]
param(
    [string]$DestinationRoot = (Join-Path $PSScriptRoot 'raw'),

    [ValidateSet('all', 'byra_2018', 'lus_7seg', 'rad23_0341_quant_us', 'stedib_2026')]
    [string]$DatasetId = 'all',

    [double]$HeadroomGiB = 2,

    [switch]$DryRun,

    [switch]$RestartPartial
)

$ErrorActionPreference = 'Stop'

$objects = @(
    [pscustomobject]@{
        dataset_id = 'byra_2018'
        filename = 'dataset_liver_bmodes_steatosis_assessment_IJCARS.mat'
        bytes = [int64]52388549
        algorithm = 'MD5'
        hash = 'c87da28a498eae0f0874408c7ac92524'
        url = 'https://zenodo.org/api/records/1009146/files/dataset_liver_bmodes_steatosis_assessment_IJCARS.mat/content'
    },
    [pscustomobject]@{
        dataset_id = 'lus_7seg'
        filename = 'LUS-7Seg_Data.zip'
        bytes = [int64]870117373
        algorithm = 'SHA256'
        hash = 'edde42182d385da431dbe71d863e1a69520b10ec8b0efcdcbf07888cc0deda40'
        url = 'https://data.mendeley.com/public-files/datasets/cwc37g672d/files/a14dbc9c-7193-4434-ba5f-41fe541a7828/file_downloaded'
    },
    [pscustomobject]@{
        dataset_id = 'rad23_0341_quant_us'
        filename = 'RAD23-0341_kuroda.xlsx'
        bytes = [int64]47528
        algorithm = 'MD5'
        hash = 'b50cef286eab156e41b2f43970bdfcb5'
        url = 'https://ndownloader.figshare.com/files/41976333'
    },
    [pscustomobject]@{
        dataset_id = 'stedib_2026'
        filename = 'STEDIB_public_source_data.xlsx'
        bytes = [int64]23940
        algorithm = 'MD5'
        hash = '93a3de6ea63ab529802dd283045f365f'
        url = 'https://zenodo.org/api/records/22097482/files/STEDIB_public_source_data.xlsx/content'
    }
)

if ($DatasetId -ne 'all') {
    $objects = @($objects | Where-Object dataset_id -eq $DatasetId)
}

function Test-Object($Object, [string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    if ((Get-Item -LiteralPath $Path).Length -ne $Object.bytes) { return $false }
    $actual = (Get-FileHash -LiteralPath $Path -Algorithm $Object.algorithm).Hash.ToLowerInvariant()
    return $actual -eq $Object.hash
}

$destinationFullPath = [System.IO.Path]::GetFullPath($DestinationRoot)
$driveRoot = [System.IO.Path]::GetPathRoot($destinationFullPath)
if (-not $driveRoot) { throw "Could not resolve destination drive: $DestinationRoot" }
$drive = [System.IO.DriveInfo]::new($driveRoot)
if (-not $drive.IsReady) { throw "Destination drive is not ready: $driveRoot" }

$pending = @()
foreach ($object in $objects) {
    $path = Join-Path $destinationFullPath (Join-Path $object.dataset_id $object.filename)
    if (-not (Test-Object $object $path)) { $pending += $object }
}

$pendingBytes = [int64](($pending | Measure-Object bytes -Sum).Sum)
$requiredBytes = $pendingBytes + [int64]($HeadroomGiB * 1GB)
[pscustomobject]@{
    selected_objects = $objects.Count
    pending_objects = $pending.Count
    pending_bytes = $pendingBytes
    required_free_bytes = $requiredBytes
    available_free_bytes = $drive.AvailableFreeSpace
    destination = $destinationFullPath
    enough_space = $drive.AvailableFreeSpace -ge $requiredBytes
} | Format-List

if ($pending.Count -eq 0) {
    Write-Host 'All selected core datasets are present and verified.'
    exit 0
}
if ($drive.AvailableFreeSpace -lt $requiredBytes) {
    throw 'Insufficient free space for the selected core datasets and headroom.'
}
if ($DryRun) {
    Write-Host 'Dry run complete. No files were written.'
    exit 0
}
if (-not (Get-Command curl.exe -ErrorAction SilentlyContinue)) {
    throw 'curl.exe is required for resumable downloads.'
}

New-Item -ItemType Directory -Force -Path $destinationFullPath | Out-Null
$receiptPath = Join-Path $destinationFullPath 'bootstrap_receipts.csv'

foreach ($object in $pending) {
    $directory = Join-Path $destinationFullPath $object.dataset_id
    $final = Join-Path $directory $object.filename
    $partial = $final + '.partial'
    New-Item -ItemType Directory -Force -Path $directory | Out-Null

    if ((Test-Path -LiteralPath $final) -and -not (Test-Object $object $final)) {
        throw "Invalid final file exists; quarantine it before retrying: $final"
    }
    if ($RestartPartial -and (Test-Path -LiteralPath $partial)) {
        Remove-Item -LiteralPath $partial -Force
    }

    & curl.exe --location --fail --show-error --retry 5 --retry-all-errors `
        --connect-timeout 30 --continue-at - --output $partial $object.url
    if ($LASTEXITCODE -ne 0) {
        throw "Download failed; partial file preserved: $partial"
    }
    if (-not (Test-Object $object $partial)) {
        throw "Hash or size verification failed; partial file preserved: $partial"
    }

    Move-Item -LiteralPath $partial -Destination $final
    $receipt = [pscustomobject]@{
        completed_at_utc = [DateTime]::UtcNow.ToString('o')
        dataset_id = $object.dataset_id
        relative_path = "$($object.dataset_id)/$($object.filename)"
        bytes = $object.bytes
        algorithm = $object.algorithm
        expected_hash = $object.hash
        source_url = $object.url
    }
    if (Test-Path -LiteralPath $receiptPath) {
        $receipt | Export-Csv -LiteralPath $receiptPath -Append -NoTypeInformation -Encoding UTF8
    }
    else {
        $receipt | Export-Csv -LiteralPath $receiptPath -NoTypeInformation -Encoding UTF8
    }
}

Write-Host "Completed and verified $($pending.Count) core dataset object(s)."
