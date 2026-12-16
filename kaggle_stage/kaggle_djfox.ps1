# Run the Kaggle CLI as the fourth account (djfox007) without touching the default login. Usage:
#   powershell -File kaggle_djfox.ps1 kernels status djfox007/<slug>
$h = "C:\Users\USWE\kaggle_djfox_home"
$env:USERPROFILE = $h; $env:HOME = $h; $env:KAGGLE_CONFIG_DIR = "$h\.kaggle"
& E:\music\.venv\Scripts\kaggle.exe @args
