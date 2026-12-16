#!/usr/bin/env bash
FPY=E:/music/external/figaro/.venv/Scripts/python.exe
G=E:/music/tahc/scripts/external/figaro_generate.py
for stem in cases cases_confirm; do
  echo "[$(date '+%F %T')] figaro no-chords $stem"
  $FPY $G --work C:/tahc_work/figaro_nochord/$stem --batch 12 --no_chords
done
echo "[$(date '+%F %T')] FIGARO NOCHORD DONE"
