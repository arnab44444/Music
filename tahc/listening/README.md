# TAHC listening study

Pre-registration: `docs/research_design.md`, entry 2026-12-12. Do not change stimuli, questions
or analysis after the first listener has taken part; log any change there with a date.

## Files

| File | Purpose |
|---|---|
| `select_stimuli.py` | Picks cases and conditions (fixed seed), writes canonical MIDI to `midi/` and `stimuli.json`. Main venv. |
| `render_stimuli.py` | Renders MP3 clips to `site/audio/`, writes `site/manifest.js` and `key.json`. Runs in `E:/music/external/render_venv` (symusic 0.5.8, numpy<2; symusic 0.6.0's synthesizer is broken). |
| `site/` | The study website (static: `index.html`, `app.js`, `style.css`, `config.js`, `manifest.js`, `audio/`). English/Bangla. |
| `site/_autotest.html` | Automated end-to-end test (fake audio). Not for participants; delete before deploying if you like. |
| `apps_script.gs` | Optional Google Apps Script that stores submissions in a Google Sheet. |
| `analyze_listening.py` | Pre-registered analysis. `--simulate 30` checks the pipeline on synthetic listeners; `--power_reps 40` estimates power. |
| `key.json`, `salt.txt` | Anonymous clip id → condition. **Never upload these with the site**, and keep them out of any public repository until data collection ends, or listeners could unblind. |

## Running it

1. Optional, to receive answers automatically: create a Google Sheet. Open Extensions > Apps Script and paste `apps_script.gs`. Deploy it as a web app (Execute as: Me; Access: Anyone) and put the URL in `site/config.js` → `ENDPOINT`. Without an endpoint, each listener downloads a JSON file at the end and sends it to you.
2. Host the `site/` folder on any static host, for example GitHub Pages from a separate repository that contains only `site/`. Upload only `site/`.
3. Test it once yourself on a phone and on a laptop. The browser remembers progress, so use a private window or clear site data before you share the link.
4. Share the link. The target is 40 listeners.
5. Collect the answers. Put the downloaded JSON files, or the Sheet exported as CSV, into `listening/responses/`. Then run:
   `E:\music\.venv\Scripts\python.exe listening\analyze_listening.py`
   Tables are written to `outputs/tables/listening_*.csv`.

## Ethics

There is no name, e-mail or IP logging in the site. Google Apps Script does not pass the IP to the script. The consent text says the anonymous answers may be published. Check whether your institution requires ethics or IRB approval for an anonymous online listening test before you recruit; many journals ask for it.
