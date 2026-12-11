# Run the Kaggle CLI as the second account (arnabbiswas4444) without touching the default login
# (joytu4, whose access_token in ~/.kaggle would otherwise take precedence). Usage:
#   powershell -File kaggle_arnab.ps1 kernels status arnabbiswas4444/<slug>
$h = "C:\Users\USWE\kaggle_arnab_home"
$env:USERPROFILE = $h; $env:HOME = $h; $env:KAGGLE_CONFIG_DIR = "$h\.kaggle"
& E:\music\.venv\Scripts\kaggle.exe @args
