# Export the v1.1 report from Word to PDF. Reads the last saved docx and never changes it. Needs Word on Windows.
param([int]$MaxPages = 8)
$ErrorActionPreference = 'Stop'
$folder = Join-Path (Split-Path $PSScriptRoot) 'submission\v1.1'
$docx = Join-Path $folder 'I2RS_2627F_TermProject_b_v1.1.docx'
$pdf = [IO.Path]::ChangeExtension($docx, '.pdf')
$word = New-Object -ComObject Word.Application
try {
    $word.DisplayAlerts = 0
    $doc = $word.Documents.Open($docx, $false, $true, $false)
    $pages = $doc.ComputeStatistics(2)
    $doc.ExportAsFixedFormat($pdf, 17)
    $doc.Close(0)
} finally {
    $word.Quit()
    [void][Runtime.InteropServices.Marshal]::ReleaseComObject($word)
}
"PDF: $pdf"
"Pages: $pages (limit $MaxPages)"
if ($pages -gt $MaxPages) { "TOO LONG: shorten the text in Word, save, and run this again."; exit 1 }
