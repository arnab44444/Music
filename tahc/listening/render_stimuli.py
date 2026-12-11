"""Render the listening-test clips to MP3 (run with E:/music/external/render_venv; symusic 0.5.8).

Every clip: canonical MIDI -> bars [bar0, bar1) -> MuseScore General SF3 at 44.1 kHz stereo ->
1.5 s release tail with 0.5 s fade-out -> loudness-normalised to -20 LUFS (peak <= -1 dBFS).
File names are anonymous (hash of id + secret salt) so the URL cannot reveal the system.
Writes site/audio/*.mp3, site/manifest.js (what the browser needs, no conditions) and
key.json (anon -> condition; NOT deployed).
"""
import hashlib
import json
import secrets
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from symusic import Score, Synthesizer

HERE = Path(__file__).parent
SF = "C:/Users/USWE/AppData/Local/symusic/soundfont/MuseScore_General.sf3"
SR, LUFS, TAIL, FADE = 44100, -20.0, 1.5, 0.5
SPB = 16  # ticks per bar at tpq 4


def render(clip, synth):
    s = Score(clip["midi"])
    assert s.tpq == 4
    t0, t1 = clip["bar0"] * SPB, clip["bar1"] * SPB
    if "silence_from" in clip:
        t1_notes = (clip["bar0"] + clip["silence_from"]) * SPB
    else:
        t1_notes = t1
    s = s.clip(t0, t1_notes, clip_end=True).shift_time(-t0)
    dur = (t1 - t0) / 4 * 60.0 / clip["tempo"]          # seconds of the 8-bar window
    n = int(round((dur + TAIL) * SR))
    a = np.asarray(synth.render(s, stereo=True), np.float32).T  # (samples, 2)
    out = np.zeros((n, 2), np.float32)
    out[:min(n, len(a))] = a[:n]
    f = int(FADE * SR)
    out[-f:] *= np.linspace(1, 0, f)[:, None]
    meter = pyln.Meter(SR)
    lo = meter.integrated_loudness(out)
    out = pyln.normalize.loudness(out, lo, LUFS)
    pk = np.abs(out).max()
    if pk > 10 ** (-1 / 20):
        out *= 10 ** (-1 / 20) / pk
    return out, dur, lo


def main():
    st = json.load(open(HERE / "stimuli.json"))
    salt_f = HERE / "salt.txt"
    if not salt_f.exists():
        salt_f.write_text(secrets.token_hex(16))
    salt = salt_f.read_text().strip()
    anon = {c["id"]: hashlib.sha256((salt + c["id"]).encode()).hexdigest()[:12] for c in st["clips"]}
    assert len(set(anon.values())) == len(anon)
    aud = HERE / "site/audio"
    aud.mkdir(parents=True, exist_ok=True)
    synth = Synthesizer(sf_path=SF, sample_rate=SR)
    key = {}
    for k, c in enumerate(st["clips"]):
        y, dur, lo = render(c, synth)
        sf.write(aud / f"{anon[c['id']]}.mp3", y, SR, format="MP3")
        key[anon[c["id"]]] = {**{x: c[x] for x in c if x not in ("midi", "source")},
                              "seconds": round(dur, 2), "lufs_before": round(float(lo), 1)}
        print(f"{k + 1}/{len(st['clips'])} {c['id']} {dur:.1f}s", flush=True)
    clip_dur = {anon[c["id"]]: key[anon[c["id"]]]["seconds"] for c in st["clips"]}
    man = {
        "task_a": [{"item": it["item"], "clips": [anon[x] for x in it["clips"]]} for it in st["task_a"]],
        # task B: 4 clips per item (one per system); the browser shows ONE of them per item,
        # chosen by a Latin square on the listener's group, so each listener hears each system 4x.
        "task_b": [{"item": it["item"], "clips": [anon[it["clips"][c]] for c in
                                                   ["lookahead", "cfg_w2", "section", "figaro"]]}
                   for it in st["task_b"]],
        "catch": [anon[x] for x in st["catch"]],
        "dur": clip_dur,
    }
    (HERE / "site/manifest.js").write_text("window.MANIFEST = " + json.dumps(man) + ";\n")
    json.dump(key, open(HERE / "key.json", "w"), indent=1)
    print("done:", len(key), "clips")


if __name__ == "__main__":
    main()
