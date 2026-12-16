# Run the Kaggle CLI as the third account (soumyamallikarka) without touching the default login. Usage:
#   powershell -File kaggle_soumya.ps1 kernels status soumyamallikarka/<slug>
$h = "C:\Users\USWE\kaggle_soumya_home"
$env:USERPROFILE = $h; $env:HOME = $h; $env:KAGGLE_CONFIG_DIR = "$h\.kaggle"
& E:\music\.venv\Scripts\kaggle.exe @args
