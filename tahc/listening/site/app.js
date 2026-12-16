/* Listening study client. No personal data is collected: a random id, coarse background
   questions and the ratings. Progress is kept in localStorage so a reload does not lose work.
   The assignment logic (groups, Latin square, page sampling) is unchanged from v1 and is
   mirrored by analyze_listening.py --simulate. */
(function () {
  "use strict";
  const M = window.MANIFEST, C = window.CONFIG, KEY = C.STUDY;

  // ---------- icons ----------
  const I = {
    play: '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M8 5.5v13a1 1 0 0 0 1.5.86l10.5-6.5a1 1 0 0 0 0-1.72L9.5 4.64A1 1 0 0 0 8 5.5z"/></svg>',
    stop: '<svg viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>',
    clock: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
    phones: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 15v-3a8 8 0 0 1 16 0v3"/><rect x="3" y="14" width="5" height="7" rx="2"/><rect x="16" y="14" width="5" height="7" rx="2"/></svg>',
    layers: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3 3 8l9 5 9-5-9-5z"/><path d="m3 13 9 5 9-5"/></svg>',
    check: '<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4"><path d="m5 12.5 4.5 4.5L19 7.5"/></svg>',
    arrow: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4"><path d="M5 12h14m-6-6 6 6-6 6"/></svg>',
    down: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4"><path d="M12 4v12m-6-6 6 6 6-6M5 20h14"/></svg>',
  };

  // ---------- text (English / Bangla) ----------
  const T = {
    en: {
      title: "Music listening study", lang: "বাংলা", next: "Continue", start: "Start", back_top: "",
      steps: ["About you", "Part 1", "Part 2", "Finish"],
      welcome_eyebrow: "Research study", welcome_h: "Help us judge computer-generated music",
      welcome: "You will listen to short music clips, some written by people and some by computer programs, and answer a few simple questions about each. There are no right or wrong answers about taste; we want your honest impression.",
      tile1: ["20–25 minutes", "in one sitting"], tile2: ["Headphones", "in a quiet place"], tile3: ["Two short parts", "18 clips, then 10 pages"],
      consent_h: "Before you begin",
      consent: ["Taking part is voluntary. You can stop at any time by closing the page; nothing is sent until you press Submit at the end.",
        "We do not ask for your name, e-mail or anything that identifies you. Only your answers, a random id and four background questions are stored.",
        "The anonymous answers will be analysed for a research paper and may be shared as an open dataset.",
        "You must be 18 or older."],
      agree: "I am 18 or older, I have read the information above and I agree to take part.",
      need_agree: "Tick the box to continue.",
      demo_h: "A little about you", demo_sub: "Four quick questions. They help us understand the results.",
      age: "Age group", train: "Years of formal music training (instrument, singing or theory)",
      listen: "What are you listening with?", hearing: "Do you have a known hearing problem?",
      opt_age: ["18–24", "25–34", "35–44", "45–54", "55+"],
      opt_train: ["None", "1–2 years", "3–5 years", "6–10 years", "10+ years"],
      opt_listen: ["Headphones", "Earphones", "Laptop / phone speaker", "External speakers"],
      opt_hearing: ["No", "Yes", "Prefer not to say"],
      fill_all: "Please answer all four questions.",
      vol_h: "Set your volume",
      vol: "Play this example and adjust your volume until it is comfortable. Please keep it the same for the rest of the study.",
      vol_hint: "Play the example once, then continue.",
      b_eyebrow: "Part 1 of 2", b_intro_h: "Does the music change?",
      b_intro: ["Each clip has a <b>first half</b> and a <b>second half</b>; an orange line marks the middle.",
        "Listen to the whole clip, then say how <b>busy</b> the second half is compared with the first: are more notes played, fewer, or about the same?",
        "18 clips. You can replay a clip as often as you like."],
      b_keys: "Shortcuts: <kbd>Space</kbd> play / stop · <kbd>1</kbd>–<kbd>5</kbd> answer · <kbd>Enter</kbd> continue",
      b_q: "Compared with the first half, the second half is…",
      b_opts: ["Much sparser", "A bit sparser", "About the same", "A bit busier", "Much busier"],
      b_sub: ["far fewer notes", "fewer notes", "", "more notes", "far more notes"],
      first: "first half", second: "second half", clip: "Clip",
      a_eyebrow: "Part 2 of 2", a_intro_h: "How good is the music?",
      a_intro: ["Each page has <b>5 versions</b> of the same musical passage, in random order. Some are written by people, some by computer programs.",
        "Listen to <b>every version to the end</b>, then rate each on two scales. Compare the versions with each other and use the whole range of the scale.",
        "10 pages. The music is played with the same simple instrument sounds for every version, so judge the <b>music</b>, not the sound quality."],
      a_q1: "Overall musical quality", a_q2: "Coherence (does it flow naturally?)",
      a_lo: "bad", a_hi: "excellent", a_lo2: "incoherent", a_hi2: "fully coherent",
      version: "Version", page: "Page", not_rated: "–",
      heard_no: "not heard yet", heard_yes: "heard",
      must_play: "Listen to the clip to the end to answer.", must_play_all: "Listen to every version to the end.",
      must_rate: "Rate every version on both scales (click or drag a slider).", must_choose: "Choose an answer.",
      ready: "All done on this page.",
      final_h: "Almost finished", comments: "Anything you would like to tell us? (optional)",
      submit: "Submit answers", sending: "Sending…",
      done_h: "Thank you!",
      done_ok: "Your answers have been received. You can close this page.",
      done_local: "Please download your answers and send the file to the researcher who shared this link.",
      done_fail: "Sending did not work. Please download your answers and send the file to the researcher who shared this link.",
      download: "Download my answers", code: "Your completion code",
    },
    bn: {
      title: "সঙ্গীত শ্রবণ গবেষণা", lang: "English", next: "এগিয়ে যান", start: "শুরু করুন",
      steps: ["আপনার তথ্য", "অংশ ১", "অংশ ২", "শেষ"],
      welcome_eyebrow: "গবেষণা", welcome_h: "কম্পিউটারে তৈরি সঙ্গীত বিচারে আমাদের সাহায্য করুন",
      welcome: "আপনি ছোট ছোট সঙ্গীতাংশ শুনবেন, কিছু মানুষের লেখা আর কিছু কম্পিউটার প্রোগ্রামের তৈরি, এবং প্রতিটি নিয়ে কয়েকটি সহজ প্রশ্নের উত্তর দেবেন। রুচির কোনো সঠিক বা ভুল উত্তর নেই; আপনার সৎ মতামতই আমরা চাই।",
      tile1: ["২০–২৫ মিনিট", "একবারে শেষ করুন"], tile2: ["হেডফোন", "নিরিবিলি জায়গায়"], tile3: ["দুটি ছোট অংশ", "১৮টি ক্লিপ, তারপর ১০ পৃষ্ঠা"],
      consent_h: "শুরুর আগে",
      consent: ["অংশগ্রহণ স্বেচ্ছামূলক। যেকোনো সময় পেজ বন্ধ করে থামতে পারেন; শেষে ‘জমা দিন’ চাপার আগে কিছুই পাঠানো হয় না।",
        "আপনার নাম, ই-মেইল বা পরিচয় প্রকাশ করে এমন কিছু নেওয়া হয় না। শুধু আপনার উত্তর, একটি এলোমেলো আইডি ও চারটি সাধারণ প্রশ্নের উত্তর সংরক্ষিত হয়।",
        "নাম-পরিচয়হীন উত্তরগুলো গবেষণাপত্রের জন্য বিশ্লেষণ করা হবে এবং উন্মুক্ত ডেটাসেট হিসেবে শেয়ার করা হতে পারে।",
        "আপনার বয়স ১৮ বা তার বেশি হতে হবে।"],
      agree: "আমার বয়স ১৮ বা তার বেশি, আমি উপরের তথ্য পড়েছি এবং অংশ নিতে সম্মত।",
      need_agree: "এগোতে বাক্সে টিক দিন।",
      demo_h: "আপনার সম্পর্কে একটু", demo_sub: "চারটি ছোট প্রশ্ন। এগুলো ফলাফল বুঝতে সাহায্য করে।",
      age: "বয়সসীমা", train: "আনুষ্ঠানিক সঙ্গীত শিক্ষা (বাদ্যযন্ত্র, গান বা তত্ত্ব) কত বছরের",
      listen: "আপনি কী দিয়ে শুনছেন?", hearing: "আপনার কি শ্রবণে কোনো জানা সমস্যা আছে?",
      opt_age: ["১৮–২৪", "২৫–৩৪", "৩৫–৪৪", "৪৫–৫৪", "৫৫+"],
      opt_train: ["নেই", "১–২ বছর", "৩–৫ বছর", "৬–১০ বছর", "১০+ বছর"],
      opt_listen: ["হেডফোন", "ইয়ারফোন", "ল্যাপটপ / ফোনের স্পিকার", "আলাদা স্পিকার"],
      opt_hearing: ["না", "হ্যাঁ", "বলতে চাই না"],
      fill_all: "অনুগ্রহ করে চারটি প্রশ্নেরই উত্তর দিন।",
      vol_h: "ভলিউম ঠিক করুন",
      vol: "উদাহরণটি বাজিয়ে আরামদায়ক ভলিউম ঠিক করুন। বাকি পরীক্ষায় ভলিউম আর বদলাবেন না।",
      vol_hint: "উদাহরণটি একবার বাজিয়ে তারপর এগোন।",
      b_eyebrow: "অংশ ১ (মোট ২)", b_intro_h: "সঙ্গীত কি বদলায়?",
      b_intro: ["প্রতিটি ক্লিপের একটি <b>প্রথম অর্ধেক</b> ও একটি <b>দ্বিতীয় অর্ধেক</b> আছে; কমলা দাগ মাঝখান দেখায়।",
        "পুরো ক্লিপ শুনে বলুন, প্রথম অর্ধেকের তুলনায় দ্বিতীয় অর্ধেক কতটা <b>ঘন</b>: বেশি নোট বাজছে, কম, নাকি প্রায় একই?",
        "মোট ১৮টি ক্লিপ। যতবার খুশি আবার শুনতে পারেন।"],
      b_keys: "শর্টকাট: <kbd>Space</kbd> বাজান / থামান · <kbd>1</kbd>–<kbd>5</kbd> উত্তর · <kbd>Enter</kbd> এগোন",
      b_q: "প্রথম অর্ধেকের তুলনায় দ্বিতীয় অর্ধেক…",
      b_opts: ["অনেক হালকা", "একটু হালকা", "প্রায় একই", "একটু ঘন", "অনেক ঘন"],
      b_sub: ["অনেক কম নোট", "কম নোট", "", "বেশি নোট", "অনেক বেশি নোট"],
      first: "প্রথম অর্ধেক", second: "দ্বিতীয় অর্ধেক", clip: "ক্লিপ",
      a_eyebrow: "অংশ ২ (মোট ২)", a_intro_h: "সঙ্গীত কতটা ভালো?",
      a_intro: ["প্রতিটি পৃষ্ঠায় একই সঙ্গীতাংশের <b>৫টি সংস্করণ</b> এলোমেলো ক্রমে থাকবে। কিছু মানুষের লেখা, কিছু কম্পিউটার প্রোগ্রামের।",
        "<b>প্রতিটি সংস্করণ শেষ পর্যন্ত</b> শুনে দুটি মাপকাঠিতে নম্বর দিন। সংস্করণগুলো একে অপরের সাথে তুলনা করুন এবং পুরো স্কেল ব্যবহার করুন।",
        "মোট ১০ পৃষ্ঠা। সব সংস্করণ একই সাধারণ বাদ্যযন্ত্রের শব্দে বাজানো হয়েছে, তাই শব্দের মান নয়, <b>সঙ্গীতটি</b> বিচার করুন।"],
      a_q1: "সামগ্রিক সঙ্গীতগুণ", a_q2: "সুসংগতি (স্বাভাবিকভাবে এগোয় কি?)",
      a_lo: "খারাপ", a_hi: "চমৎকার", a_lo2: "অসংলগ্ন", a_hi2: "সম্পূর্ণ সুসংগত",
      version: "সংস্করণ", page: "পৃষ্ঠা", not_rated: "–",
      heard_no: "এখনো শোনা হয়নি", heard_yes: "শোনা হয়েছে",
      must_play: "উত্তর দিতে ক্লিপটি শেষ পর্যন্ত শুনুন।", must_play_all: "প্রতিটি সংস্করণ শেষ পর্যন্ত শুনুন।",
      must_rate: "প্রতিটি সংস্করণকে দুটি স্কেলেই নম্বর দিন (স্লাইডারে ক্লিক বা টানুন)।", must_choose: "একটি উত্তর বাছাই করুন।",
      ready: "এই পৃষ্ঠার কাজ শেষ।",
      final_h: "প্রায় শেষ", comments: "আমাদের কিছু জানাতে চান? (ঐচ্ছিক)",
      submit: "উত্তর জমা দিন", sending: "পাঠানো হচ্ছে…",
      done_h: "ধন্যবাদ!",
      done_ok: "আপনার উত্তর পৌঁছেছে। এখন পেজটি বন্ধ করতে পারেন।",
      done_local: "অনুগ্রহ করে আপনার উত্তর ডাউনলোড করে ফাইলটি সেই গবেষকের কাছে পাঠান যিনি আপনাকে এই লিংক দিয়েছেন।",
      done_fail: "পাঠানো যায়নি। অনুগ্রহ করে উত্তর ডাউনলোড করে ফাইলটি সেই গবেষকের কাছে পাঠান যিনি আপনাকে এই লিংক দিয়েছেন।",
      download: "আমার উত্তর ডাউনলোড করুন", code: "আপনার সমাপ্তি কোড",
    },
  };

  // ---------- state (unchanged assignment logic) ----------
  function rid() { const a = new Uint8Array(8); crypto.getRandomValues(a); return Array.from(a, (x) => x.toString(16).padStart(2, "0")).join(""); }
  function rng(seedStr) {
    let h = 1779033703 ^ seedStr.length;
    for (let i = 0; i < seedStr.length; i++) { h = Math.imul(h ^ seedStr.charCodeAt(i), 3432918353); h = (h << 13) | (h >>> 19); }
    let s = h >>> 0;
    return () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  function shuffle(arr, r) { const a = arr.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
  function newState() {
    const pid = rid(), r = rng(pid), group = Math.floor(r() * 4);
    const b = M.task_b.map((it, j) => ({ item: it.item, clip: it.clips[(j + group) % 4], catch: false }));
    const c = M.catch.map((clip, j) => ({ item: "catch_" + j, clip, catch: true }));
    const seqB = shuffle(b.concat(c), r);
    const order = shuffle(M.task_a.map((_, i) => i), r);
    const seqA = order.slice(0, C.N_TASK_A).map((i) => ({ item: M.task_a[i].item, clips: shuffle(M.task_a[i].clips, r) }));
    const volClip = M.task_a[order[order.length - 1]].clips[0];
    const lang = (navigator.language || "").toLowerCase().startsWith("bn") ? "bn" : "en";
    return { study: C.STUDY, pid, group, lang, step: "welcome", idx: 0, seqB, seqA, volClip,
             demo: {}, B: [], A: [], comments: "", t_start: new Date().toISOString(), ua: navigator.userAgent };
  }
  let S = null;
  try { S = JSON.parse(localStorage.getItem(KEY) || "null"); } catch (e) { S = null; }
  if (!S || S.study !== C.STUDY) S = newState();
  const save = () => { try { localStorage.setItem(KEY, JSON.stringify(S)); } catch (e) { /* private mode */ } };
  const t = (k) => T[S.lang][k];
  const $ = (id) => document.getElementById(id);
  const app = $("app");
  function el(html) { const d = document.createElement("div"); d.innerHTML = html.trim(); return d.firstElementChild; }

  // ---------- progress pattern ----------
  // Deliberately NOT the real waveform: amplitude would let listeners see where the music gets
  // denser (Task B answer) or goes silent (catch trials). Every clip shows the same neutral pattern.
  const PATTERN = {};
  function getPeaks(clip, n) {
    if (!PATTERN[n]) PATTERN[n] = Array.from({ length: n }, (_, i) =>
      0.45 + 0.22 * Math.sin(i * 0.9) * Math.sin(i * 0.23 + 1) + 0.12 * Math.sin(i * 2.7));
    return Promise.resolve(PATTERN[n]);
  }
  function drawWave(cv, pk, frac) {
    const dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
    if (!w) return;
    if (cv.width !== Math.round(w * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
    const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
    const n = pk ? pk.length : 80, bw = w / n, css = getComputedStyle(document.documentElement);
    const on = css.getPropertyValue("--acc").trim(), off = css.getPropertyValue("--wave").trim();
    for (let i = 0; i < n; i++) {
      const v = pk ? pk[i] : 0.25, bh = Math.max(2, v * (h - 4));
      g.fillStyle = (i + 0.5) / n <= frac ? on : off;
      const x = i * bw + bw * 0.18, ww = Math.max(1, bw * 0.64);
      g.beginPath(); (g.roundRect || g.rect).call(g, x, (h - bh) / 2, ww, bh, Math.min(2, ww / 2)); g.fill();
    }
  }

  // ---------- player ----------
  let cur = null;
  function stopAll() { if (cur) { const c = cur; cur = null; c.stop(); } }
  function player(clip, opts, onEnd) {
    const small = !!opts.small;
    const node = el(`<div><div class="player">
      <button class="play ${small ? "small" : ""}" type="button" aria-label="play">${I.play}</button>
      <div class="wavebox ${small ? "small" : ""}"><canvas></canvas>${opts.half ? '<div class="half"></div>' : ""}</div>
      ${opts.badge ? `<span class="heard">${t("heard_no")}</span>` : ""}
    </div>${opts.half ? `<div class="halflabels"><span>${t("first")}</span><span>${t("second")}</span></div>` : ""}</div>`);
    const btn = node.querySelector(".play"), cv = node.querySelector("canvas"), badge = node.querySelector(".heard");
    const audio = new Audio("audio/" + clip + ".mp3"); audio.preload = "auto";
    const music = M.dur[clip];
    let plays = 0, raf = 0, pk = null, heard = !!opts.heard;
    const frac = () => Math.min(1, (audio.currentTime || 0) / music);
    const draw = () => drawWave(cv, pk, cur && cur.audio === audio ? frac() : (heard ? 1 : 0));
    const setHeard = () => { if (badge) { badge.textContent = heard ? t("heard_yes") : t("heard_no"); badge.classList.toggle("yes", heard); } };
    setHeard();
    getPeaks(clip, small ? 110 : 150).then((p) => { pk = p; draw(); });
    requestAnimationFrame(draw);
    window.addEventListener("resize", draw);
    const tick = () => { draw(); if (cur && cur.audio === audio) raf = requestAnimationFrame(tick); };
    const ctl = {
      audio,
      stop() { audio.pause(); audio.currentTime = 0; btn.innerHTML = I.play; cancelAnimationFrame(raf); opts.onState && opts.onState(false); draw(); },
    };
    function toggle() {
      if (cur && cur.audio === audio) { stopAll(); return; }
      stopAll(); audio.currentTime = 0;
      const p = audio.play(); if (p && p.catch) p.catch(() => {});
      plays++; cur = ctl; btn.innerHTML = I.stop; opts.onState && opts.onState(true); tick();
    }
    btn.onclick = toggle;
    audio.onended = () => { if (cur === ctl) cur = null; btn.innerHTML = I.play; cancelAnimationFrame(raf);
      heard = true; setHeard(); opts.onState && opts.onState(false); draw(); onEnd && onEnd(plays); };
    node.plays = () => plays; node.toggle = toggle;
    return node;
  }

  // ---------- chrome: steps, progress, action bar ----------
  const PHASE = { welcome: 0, consent: 0, demo: 0, volume: 0, b_intro: 1, b: 1, a_intro: 2, a: 2, final: 3, done: 3 };
  function chrome() {
    $("title").textContent = t("title"); $("lang").textContent = t("lang"); document.documentElement.lang = S.lang;
    $("lang").style.visibility = S.step === "a" || S.step === "b" ? "hidden" : "";   // avoid losing an unfinished page
    const ph = PHASE[S.step];
    $("steps").innerHTML = t("steps").map((s, i) => `<span class="${i === ph ? "on" : i < ph ? "done" : ""}">${i < ph ? "✓ " : ""}${s}</span>`).join("");
    const total = 4 + S.seqB.length + 1 + S.seqA.length + 1;
    const k = { welcome: 0, consent: 1, demo: 2, volume: 3, b_intro: 4, b: 5 + S.idx, a_intro: 5 + S.seqB.length,
                a: 6 + S.seqB.length + S.idx, final: total - 0.5, done: total }[S.step];
    $("bar").style.width = (100 * k) / total + "%";
  }
  let nextFn = null;
  function actions(label, fn, icon = I.arrow) {
    const b = el(`<button class="btn" id="next" type="button">${label} ${icon}</button>`);
    b.onclick = () => { if (!b.disabled) fn(); };
    $("act").innerHTML = ""; $("act").append(b); nextFn = () => b.click();
    return b;
  }
  function hint(text, warn) { $("hint").innerHTML = text || ""; $("hint").className = "hint" + (warn ? " warn" : ""); }
  function go(step, idx = 0) { stopAll(); S.step = step; S.idx = idx; save(); render(); window.scrollTo({ top: 0 }); }

  // ---------- screens ----------
  const screens = {
    welcome() {
      app.append(el(`<section class="panel"><div class="eyebrow">${t("welcome_eyebrow")}</div><h1>${t("welcome_h")}</h1>
        <p class="lead">${t("welcome")}</p>
        <div class="tiles">
          <div class="tile"><div class="ic">${I.clock}</div><b>${t("tile1")[0]}</b><span>${t("tile1")[1]}</span></div>
          <div class="tile"><div class="ic">${I.phones}</div><b>${t("tile2")[0]}</b><span>${t("tile2")[1]}</span></div>
          <div class="tile"><div class="ic">${I.layers}</div><b>${t("tile3")[0]}</b><span>${t("tile3")[1]}</span></div>
        </div></section>`));
      hint(""); actions(t("next"), () => go("consent"));
    },
    consent() {
      const p = el(`<section class="panel"><h2>${t("consent_h")}</h2><ul class="clean">${t("consent").map((x) => `<li>${x}</li>`).join("")}</ul>
        <label class="check"><input type="checkbox" id="ag" ${S.consent ? "checked" : ""}><span>${t("agree")}</span></label></section>`);
      app.append(p);
      const b = actions(t("next"), () => { S.consent = S.consent || new Date().toISOString(); go("demo"); });
      const upd = () => { const on = p.querySelector("#ag").checked; b.disabled = !on; hint(on ? "" : t("need_agree")); if (!on) S.consent = null; };
      p.querySelector("#ag").onchange = upd; upd();
    },
    demo() {
      const v = Object.assign({}, S.demo);
      const q = (name, opts) => `<div class="field"><label>${t(name)}</label><div class="opts" data-q="${name}">` +
        opts.map((o, i) => `<button type="button" class="opt ${v[name] === String(i) ? "sel" : ""}" data-v="${i}">${o}</button>`).join("") + "</div></div>";
      const p = el(`<section class="panel"><h2>${t("demo_h")}</h2><p class="muted">${t("demo_sub")}</p>
        ${q("age", t("opt_age"))}${q("train", t("opt_train"))}${q("listen", t("opt_listen"))}${q("hearing", t("opt_hearing"))}</section>`);
      app.append(p);
      const b = actions(t("next"), () => { S.demo = v; go("volume"); });
      const upd = () => { const ok = ["age", "train", "listen", "hearing"].every((k) => v[k] !== undefined); b.disabled = !ok; hint(ok ? "" : t("fill_all")); };
      p.querySelectorAll(".opts").forEach((g) => g.querySelectorAll(".opt").forEach((o) => (o.onclick = () => {
        g.querySelectorAll(".opt").forEach((x) => x.classList.remove("sel")); o.classList.add("sel"); v[g.dataset.q] = o.dataset.v; upd();
      })));
      upd();
    },
    volume() {
      const p = el(`<section class="panel"><h2>${t("vol_h")}</h2><p>${t("vol")}</p></section>`);
      const b = actions(t("next"), () => go("b_intro"));
      const pl = player(S.volClip, {}, () => {});
      pl.querySelector(".play").addEventListener("click", () => { b.disabled = false; hint(""); });
      p.append(pl); app.append(p); b.disabled = true; hint(t("vol_hint"));
    },
    b_intro() {
      app.append(el(`<section class="panel"><div class="eyebrow">${t("b_eyebrow")}</div><h1>${t("b_intro_h")}</h1>
        <ul class="clean">${t("b_intro").map((x) => `<li>${x}</li>`).join("")}</ul>
        <p class="muted" style="margin-top:14px">${t("b_keys")}</p></section>`));
      hint(""); actions(t("start"), () => go("b", 0));
    },
    b() {
      const tr = S.seqB[S.idx], prev = S.B.find((x) => x.k === S.idx);
      let heard = !!prev, choice = prev ? prev.rating : null;
      const p = el(`<section class="panel"><div class="trial-head"><div class="eyebrow">${t("b_eyebrow")}</div>
        <div class="counter">${t("clip")} ${S.idx + 1} / ${S.seqB.length}</div></div></section>`);
      const pl = player(tr.clip, { half: true, heard }, () => { heard = true; upd(); });
      p.append(pl);
      const sc = el(`<div><div class="q">${t("b_q")}</div><div class="scale5">` + t("b_opts").map((o, i) => {
        const hts = [[22, 18, 14], [18, 14, 10], [12, 12, 12], [10, 14, 18], [14, 18, 22]][i];
        return `<button type="button" data-v="${i - 2}" class="${choice === i - 2 ? "sel" : ""}">
          <span class="dots">${hts.map((hh) => `<i style="height:${hh}px"></i>`).join("")}</span>
          <span>${o}${t("b_sub")[i] ? `<br><span class="muted" style="font-size:.76rem">${t("b_sub")[i]}</span>` : ""}</span><span class="k">${i + 1}</span></button>`;
      }).join("") + "</div></div>");
      p.append(sc); app.append(p);
      const btns = [...sc.querySelectorAll("button")];
      btns.forEach((x) => (x.onclick = () => { if (!heard) return; choice = +x.dataset.v; btns.forEach((y) => y.classList.toggle("sel", y === x)); upd(); }));
      const b = actions(S.idx + 1 < S.seqB.length ? t("next") : t("next"), () => {
        S.B = S.B.filter((x) => x.k !== S.idx);
        S.B.push({ k: S.idx, item: tr.item, clip: tr.clip, catch: tr.catch, rating: choice, plays: (prev ? prev.plays : 0) + pl.plays(), t: new Date().toISOString() });
        S.idx + 1 < S.seqB.length ? go("b", S.idx + 1) : go("a_intro");
      });
      function upd() {
        btns.forEach((x) => (x.disabled = !heard));
        b.disabled = !(heard && choice !== null);
        hint(!heard ? t("must_play") : choice === null ? t("must_choose") : "", false);
      }
      keyHandler = (e) => {
        if (e.key === " ") { e.preventDefault(); pl.toggle(); }
        else if (/^[1-5]$/.test(e.key) && heard) btns[+e.key - 1].click();
        else if (e.key === "Enter" && !b.disabled) nextFn();
      };
      upd();
    },
    a_intro() {
      app.append(el(`<section class="panel"><div class="eyebrow">${t("a_eyebrow")}</div><h1>${t("a_intro_h")}</h1>
        <ul class="clean">${t("a_intro").map((x) => `<li>${x}</li>`).join("")}</ul></section>`));
      hint(""); actions(t("start"), () => go("a", 0));
    },
    a() {
      const pg = S.seqA[S.idx], prev = S.A.filter((x) => x.k === S.idx);
      const p = el(`<section class="panel"><div class="trial-head"><div class="eyebrow">${t("a_eyebrow")}</div>
        <div class="counter">${t("page")} ${S.idx + 1} / ${S.seqA.length}</div></div><div class="versions"></div></section>`);
      const box = p.querySelector(".versions");
      const heard = {}, val = {}, players = {};
      pg.clips.forEach((clip, j) => {
        const pv = prev.find((x) => x.clip === clip);
        if (pv) { heard[clip] = true; val[clip] = { q1: pv.q1, q2: pv.q2 }; } else val[clip] = {};
        const card = el(`<div class="ver" data-clip="${clip}"><div class="ver-head"><span class="badge">${String.fromCharCode(65 + j)}</span></div><div class="sliders"></div></div>`);
        players[clip] = player(clip, { small: true, badge: true, heard: !!pv, onState: (on) => card.classList.toggle("playing", on) },
          () => { heard[clip] = true; upd(); });
        players[clip].style.flex = "1";
        card.querySelector(".ver-head").append(players[clip]);
        for (const [q, lo, hi] of [["q1", "a_lo", "a_hi"], ["q2", "a_lo2", "a_hi2"]]) {
          const has = val[clip][q] !== undefined;
          const s = el(`<div class="sl ${has ? "" : "untouched"}"><label><span>${t("a_" + q)}</span><span class="val">${has ? val[clip][q] : t("not_rated")}</span></label>
            <input type="range" min="0" max="100" step="1" value="${has ? val[clip][q] : 50}" aria-label="${t("a_" + q)}">
            <div class="ends"><span>${t(lo)}</span><span>${t(hi)}</span></div></div>`);
          const inp = s.querySelector("input");
          const set = () => { val[clip][q] = +inp.value; s.classList.remove("untouched"); s.querySelector(".val").textContent = inp.value; upd(); };
          inp.addEventListener("input", set); inp.addEventListener("change", set); inp.addEventListener("pointerup", set);
          card.querySelector(".sliders").append(s);
        }
        box.append(card);
      });
      app.append(p);
      const b = actions(t("next"), () => {
        S.A = S.A.filter((x) => x.k !== S.idx);
        pg.clips.forEach((clip, j) => {
          const pv = prev.find((x) => x.clip === clip);
          S.A.push({ k: S.idx, item: pg.item, clip, pos: j, q1: val[clip].q1, q2: val[clip].q2,
                     plays: (pv ? pv.plays : 0) + players[clip].plays(), t: new Date().toISOString() });
        });
        S.idx + 1 < S.seqA.length ? go("a", S.idx + 1) : go("final");
      });
      function upd() {
        const allHeard = pg.clips.every((c) => heard[c]);
        const allRated = pg.clips.every((c) => val[c].q1 !== undefined && val[c].q2 !== undefined);
        b.disabled = !(allHeard && allRated);
        const nh = pg.clips.filter((c) => heard[c]).length;
        hint(!allHeard ? `${t("must_play_all")} (${nh}/5)` : !allRated ? t("must_rate") : t("ready"));
      }
      keyHandler = (e) => { if (e.key === "Enter" && !b.disabled && e.target.tagName !== "TEXTAREA") nextFn(); };
      upd();
    },
    final() {
      const p = el(`<section class="panel"><h2>${t("final_h")}</h2><div class="field"><label for="cm">${t("comments")}</label>
        <textarea id="cm" rows="5" maxlength="2000">${S.comments || ""}</textarea></div></section>`);
      app.append(p); hint("");
      const b = actions(t("submit"), async () => {
        S.comments = p.querySelector("#cm").value.slice(0, 2000); S.t_end = new Date().toISOString();
        b.disabled = true; b.innerHTML = t("sending");
        S.sent = "local";
        if (C.ENDPOINT) {
          try { await fetch(C.ENDPOINT, { method: "POST", mode: "no-cors", body: JSON.stringify(payload()) }); S.sent = "ok"; }
          catch (e) { S.sent = "fail"; }
        }
        go("done");
      });
    },
    done() {
      const msg = { ok: t("done_ok"), local: t("done_local"), fail: t("done_fail") }[S.sent || "local"];
      app.append(el(`<section class="panel center"><div class="bigcheck">${I.check}</div><h1>${t("done_h")}</h1>
        <p class="lead">${msg}</p><div class="muted">${t("code")}</div><div class="code">${S.pid.slice(0, 8).toUpperCase()}</div></section>`));
      hint("");
      const b = actions(t("download"), () => {
        const blob = new Blob([JSON.stringify(payload(), null, 1)], { type: "application/json" });
        const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = `listening_${S.pid}.json`;
        document.body.append(a); a.click(); a.remove();
      }, I.down);
      if (S.sent === "ok") b.classList.add("ghost");
    },
  };
  function payload() {
    const { study, pid, group, lang, demo, B, A, comments, t_start, t_end, consent, ua, seqA, seqB } = S;
    return { study, pid, group, lang, demo, consent, t_start, t_end, ua, comments, B, A,
             seqA: seqA.map((p) => p.item), seqB: seqB.map((x) => x.clip) };
  }
  let keyHandler = null;
  document.addEventListener("keydown", (e) => { if (keyHandler && !e.repeat && e.target.tagName !== "TEXTAREA") keyHandler(e); });
  function render() { app.innerHTML = ""; keyHandler = null; nextFn = null; chrome(); screens[S.step](); }
  $("lang").onclick = () => {
    S.lang = S.lang === "en" ? "bn" : "en"; save();
    stopAll();
    render();
  };
  window.addEventListener("beforeunload", (e) => { if (!["welcome", "done"].includes(S.step)) { e.preventDefault(); e.returnValue = ""; } });
  render();
})();
