/* Listening study client. No personal data is collected: a random id, coarse background
   questions and the ratings. Progress is kept in localStorage so a reload does not lose work. */
(function () {
  "use strict";
  const M = window.MANIFEST, C = window.CONFIG, KEY = C.STUDY;

  // ---------- text (English / Bangla) ----------
  const T = {
    en: {
      title: "Music listening study", lang: "বাংলা", next: "Continue", start: "Start",
      welcome_h: "Welcome",
      welcome: `<p>In this study you will listen to short computer-made and human-made music clips (8–28 seconds each) and answer simple questions about them. It takes about <b>20–25 minutes</b>.</p>
        <p>Please use <b>headphones</b> in a quiet place, and do it in one sitting. There are no right or wrong answers about taste: we want your honest impression.</p>`,
      consent_h: "Consent",
      consent: `<ul><li>Taking part is voluntary. You can stop at any time by closing the page; nothing is then sent.</li>
        <li>We do not ask for your name, e-mail or any identifying information. Only your answers, a random id and a few background questions are stored.</li>
        <li>The anonymous answers will be analysed and may be published in a research paper and shared as an open dataset.</li>
        <li>You must be 18 or older.</li></ul>`,
      agree: "I am 18 or older, I have read the above and I agree to take part.",
      demo_h: "About you",
      age: "Age group", train: "Years of formal music training (instrument, singing or theory)",
      listen: "How are you listening?", hearing: "Do you have any known hearing problem?",
      opt_age: ["18–24", "25–34", "35–44", "45–54", "55+"],
      opt_train: ["None", "1–2 years", "3–5 years", "6–10 years", "More than 10 years"],
      opt_listen: ["Over-ear / on-ear headphones", "In-ear earphones", "Laptop / phone speakers", "External speakers"],
      opt_hearing: ["No", "Yes", "Prefer not to say"],
      choose: "— choose —", fill_all: "Please answer every question.",
      vol_h: "Set the volume",
      vol: "Play this example and set your volume to a comfortable level. Do not change it during the study.",
      b_intro_h: "Part 1 of 2: changes in the music",
      b_intro: `<p>Each clip has two halves. The red line on the progress bar marks the middle.</p>
        <p>Listen to the whole clip and judge how <b>busy</b> the music is (how many notes are played) in the <b>second half compared with the first half</b>.</p>
        <p>There are 18 clips. You may replay a clip.</p>`,
      b_q: "Compared with the first half, the second half is…",
      b_opts: ["much sparser (fewer notes)", "a bit sparser", "about the same", "a bit busier", "much busier (more notes)"],
      a_intro_h: "Part 2 of 2: musical quality",
      a_intro: `<p>On each page you will hear <b>5 versions</b> of a musical passage. Some are written by people, some by computer programs, in random order.</p>
        <p>Listen to every version to the end, then rate each one on two scales. Compare the versions on the page with each other, and use the whole range of the scale.</p>`,
      a_q1: "Overall musical quality", a_q2: "Coherence: does the music flow naturally over time, including any changes?",
      a_lo: "bad", a_hi: "excellent", a_lo2: "incoherent", a_hi2: "fully coherent",
      version: "Version", play: "Play", stop: "Stop",
      must_play: "Please listen to every clip to the end before continuing.",
      must_rate: "Please move every slider (you can leave it at the middle by moving it away and back).",
      final_h: "Almost done", comments: "Any comments? (optional)", submit: "Submit",
      sending: "Sending…",
      done_h: "Thank you!",
      done_ok: "Your answers have been sent. You can close this page.",
      done_local: "Please download your answers and send the file to the researcher.",
      done_fail: "Sending failed. Please download your answers and send the file to the researcher.",
      download: "Download my answers", code: "Your completion code:",
      page: "Page", clip: "Clip",
    },
    bn: {
      title: "সঙ্গীত শ্রবণ গবেষণা", lang: "English", next: "এগিয়ে যান", start: "শুরু করুন",
      welcome_h: "স্বাগতম",
      welcome: `<p>এই গবেষণায় আপনি কম্পিউটারে তৈরি ও মানুষের লেখা ছোট ছোট সঙ্গীতাংশ (প্রতিটি ৮–২৮ সেকেন্ড) শুনবেন এবং সহজ কিছু প্রশ্নের উত্তর দেবেন। মোট সময় লাগবে প্রায় <b>২০–২৫ মিনিট</b>।</p>
        <p>অনুগ্রহ করে নিরিবিলি জায়গায় <b>হেডফোন</b> ব্যবহার করুন এবং একবারে শেষ করুন। রুচির কোনো সঠিক বা ভুল উত্তর নেই, আপনার সৎ মতামতই আমরা চাই।</p>`,
      consent_h: "সম্মতি",
      consent: `<ul><li>অংশগ্রহণ সম্পূর্ণ স্বেচ্ছামূলক। যেকোনো সময় পেজ বন্ধ করে থামতে পারেন; তখন কিছুই পাঠানো হবে না।</li>
        <li>আপনার নাম, ই-মেইল বা পরিচয় প্রকাশ করে এমন কোনো তথ্য নেওয়া হয় না। শুধু আপনার উত্তর, একটি এলোমেলো আইডি ও কয়েকটি সাধারণ প্রশ্নের উত্তর সংরক্ষিত হয়।</li>
        <li>নাম-পরিচয়হীন উত্তরগুলো বিশ্লেষণ করে গবেষণাপত্রে প্রকাশ এবং উন্মুক্ত ডেটাসেট হিসেবে শেয়ার করা হতে পারে।</li>
        <li>আপনার বয়স ১৮ বা তার বেশি হতে হবে।</li></ul>`,
      agree: "আমার বয়স ১৮ বা তার বেশি, আমি উপরের তথ্য পড়েছি এবং অংশ নিতে সম্মত।",
      demo_h: "আপনার সম্পর্কে",
      age: "বয়সসীমা", train: "আনুষ্ঠানিক সঙ্গীত শিক্ষা (বাদ্যযন্ত্র, গান বা তত্ত্ব) কত বছরের",
      listen: "আপনি কীভাবে শুনছেন?", hearing: "আপনার কি শ্রবণে কোনো জানা সমস্যা আছে?",
      opt_age: ["১৮–২৪", "২৫–৩৪", "৩৫–৪৪", "৪৫–৫৪", "৫৫+"],
      opt_train: ["নেই", "১–২ বছর", "৩–৫ বছর", "৬–১০ বছর", "১০ বছরের বেশি"],
      opt_listen: ["কান-ঢাকা হেডফোন", "ইয়ারফোন", "ল্যাপটপ / ফোনের স্পিকার", "আলাদা স্পিকার"],
      opt_hearing: ["না", "হ্যাঁ", "বলতে চাই না"],
      choose: "— বাছাই করুন —", fill_all: "অনুগ্রহ করে সব প্রশ্নের উত্তর দিন।",
      vol_h: "ভলিউম ঠিক করুন",
      vol: "এই উদাহরণটি বাজিয়ে আরামদায়ক ভলিউম ঠিক করুন। পরীক্ষার মাঝে আর বদলাবেন না।",
      b_intro_h: "অংশ ১ (মোট ২): সঙ্গীতের পরিবর্তন",
      b_intro: `<p>প্রতিটি ক্লিপের দুটি অর্ধেক আছে। প্রোগ্রেস বারের লাল দাগটি মাঝখান নির্দেশ করে।</p>
        <p>পুরো ক্লিপ শুনে বিচার করুন, <b>প্রথম অর্ধেকের তুলনায় দ্বিতীয় অর্ধেকে</b> সঙ্গীত কতটা <b>ঘন</b> (কত বেশি নোট বাজছে)।</p>
        <p>মোট ১৮টি ক্লিপ। চাইলে আবার শুনতে পারেন।</p>`,
      b_q: "প্রথম অর্ধেকের তুলনায় দ্বিতীয় অর্ধেক…",
      b_opts: ["অনেক হালকা (কম নোট)", "একটু হালকা", "প্রায় একই", "একটু ঘন", "অনেক ঘন (বেশি নোট)"],
      a_intro_h: "অংশ ২ (মোট ২): সঙ্গীতের মান",
      a_intro: `<p>প্রতিটি পৃষ্ঠায় একই সঙ্গীতাংশের <b>৫টি সংস্করণ</b> শুনবেন। কিছু মানুষের লেখা, কিছু কম্পিউটার প্রোগ্রামের, এলোমেলো ক্রমে।</p>
        <p>প্রতিটি সংস্করণ শেষ পর্যন্ত শুনে দুটি মাপকাঠিতে নম্বর দিন। পৃষ্ঠার সংস্করণগুলো একে অপরের সাথে তুলনা করুন এবং পুরো স্কেল ব্যবহার করুন।</p>`,
      a_q1: "সামগ্রিক সঙ্গীতগুণ", a_q2: "সুসংগতি: সময়ের সাথে সঙ্গীত কি স্বাভাবিকভাবে এগোয়, পরিবর্তনসহ?",
      a_lo: "খারাপ", a_hi: "চমৎকার", a_lo2: "অসংলগ্ন", a_hi2: "সম্পূর্ণ সুসংগত",
      version: "সংস্করণ", play: "বাজান", stop: "থামান",
      must_play: "এগোনোর আগে প্রতিটি ক্লিপ শেষ পর্যন্ত শুনুন।",
      must_rate: "প্রতিটি স্লাইডার নাড়ান (মাঝখানে রাখতে চাইলে সরিয়ে আবার ফিরিয়ে আনুন)।",
      final_h: "প্রায় শেষ", comments: "কোনো মন্তব্য? (ঐচ্ছিক)", submit: "জমা দিন",
      sending: "পাঠানো হচ্ছে…",
      done_h: "ধন্যবাদ!",
      done_ok: "আপনার উত্তর পাঠানো হয়েছে। এখন পেজটি বন্ধ করতে পারেন।",
      done_local: "অনুগ্রহ করে আপনার উত্তর ডাউনলোড করে ফাইলটি গবেষকের কাছে পাঠান।",
      done_fail: "পাঠানো যায়নি। অনুগ্রহ করে উত্তর ডাউনলোড করে ফাইলটি গবেষকের কাছে পাঠান।",
      download: "আমার উত্তর ডাউনলোড করুন", code: "আপনার সমাপ্তি কোড:",
      page: "পৃষ্ঠা", clip: "ক্লিপ",
    },
  };

  // ---------- state ----------
  function rid() {
    const a = new Uint8Array(8); crypto.getRandomValues(a);
    return Array.from(a, (x) => x.toString(16).padStart(2, "0")).join("");
  }
  function rng(seedStr) {           // mulberry32 seeded from a string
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
    const volClip = M.task_a[order[order.length - 1]].clips[0];   // an item this listener does not rate
    return { study: C.STUDY, pid, group, lang: "en", step: "welcome", idx: 0, seqB, seqA, volClip,
             demo: {}, B: [], A: [], comments: "", t_start: new Date().toISOString(), ua: navigator.userAgent };
  }
  let S = null;
  try { S = JSON.parse(localStorage.getItem(KEY) || "null"); } catch (e) { S = null; }
  if (!S || S.study !== C.STUDY) S = newState();
  const save = () => localStorage.setItem(KEY, JSON.stringify(S));
  const t = (k) => T[S.lang][k];
  const app = document.getElementById("app");

  // ---------- audio ----------
  let cur = null;
  function stopAll() { if (cur) { cur.audio.pause(); cur.audio.currentTime = 0; cur.btn.textContent = t("play"); cur = null; } }
  function player(clipId, opts, onEnd) {
    const wrap = el(`<div class="player"><button type="button" class="secondary">${t("play")}</button>
      <div class="track"><div class="fill"></div>${opts.mid ? '<div class="mid"></div>' : ""}</div></div>`);
    const btn = wrap.querySelector("button"), fill = wrap.querySelector(".fill");
    const audio = new Audio("audio/" + clipId + ".mp3"); audio.preload = "auto";
    const music = M.dur[clipId];                       // seconds of music (rest = release tail)
    let plays = 0;
    btn.onclick = () => {
      if (cur && cur.audio === audio) { stopAll(); return; }
      stopAll(); audio.currentTime = 0; audio.play(); plays++; cur = { audio, btn }; btn.textContent = t("stop");
    };
    audio.ontimeupdate = () => { fill.style.width = Math.min(100, (100 * audio.currentTime) / music) + "%"; };
    audio.onended = () => { btn.textContent = t("play"); cur = null; onEnd && onEnd(plays); };
    wrap.plays = () => plays;
    return wrap;
  }

  // ---------- helpers ----------
  function el(html) { const d = document.createElement("div"); d.innerHTML = html.trim(); return d.firstChild; }
  function progress() {
    const total = 4 + S.seqB.length + 1 + S.seqA.length + 1;
    let k = { welcome: 0, consent: 1, demo: 2, volume: 3, b_intro: 4, b: 5 + S.idx, a_intro: 5 + S.seqB.length,
              a: 6 + S.seqB.length + S.idx, final: total, done: total }[S.step];
    document.getElementById("bar").style.width = (100 * k) / total + "%";
  }
  function go(step, idx = 0) { stopAll(); S.step = step; S.idx = idx; save(); render(); window.scrollTo(0, 0); }
  function nextBtn(label, fn) { const b = el(`<button type="button">${label}</button>`); b.onclick = fn; return b; }
  function select(name, opts) {
    return `<label class="block">${t(name)}</label><select id="${name}"><option value="">${t("choose")}</option>` +
      opts.map((o, i) => `<option value="${i}" ${S.demo[name] == String(i) ? "selected" : ""}>${o}</option>`).join("") + "</select>";
  }

  // ---------- screens ----------
  const screens = {
    welcome() { app.append(el(`<div><h2>${t("welcome_h")}</h2>${t("welcome")}</div>`), nextBtn(t("next"), () => go("consent"))); },
    consent() {
      const box = el(`<div><h2>${t("consent_h")}</h2>${t("consent")}<label class="row"><input type="checkbox" id="ag"> ${t("agree")}</label></div>`);
      const b = nextBtn(t("next"), () => { S.consent = new Date().toISOString(); go("demo"); });
      b.disabled = true; box.querySelector("#ag").onchange = (e) => (b.disabled = !e.target.checked);
      app.append(box, el("<p></p>"), b);
    },
    demo() {
      const box = el(`<div><h2>${t("demo_h")}</h2>${select("age", t("opt_age"))}${select("train", t("opt_train"))}
        ${select("listen", t("opt_listen"))}${select("hearing", t("opt_hearing"))}<p class="warn" id="w"></p></div>`);
      app.append(box, nextBtn(t("next"), () => {
        const v = {}; for (const k of ["age", "train", "listen", "hearing"]) v[k] = box.querySelector("#" + k).value;
        if (Object.values(v).some((x) => x === "")) { box.querySelector("#w").textContent = t("fill_all"); return; }
        S.demo = v; go("volume");
      }));
    },
    volume() {
      app.append(el(`<div><h2>${t("vol_h")}</h2><p>${t("vol")}</p></div>`), player(S.volClip, {}), nextBtn(t("next"), () => go("b_intro")));
    },
    b_intro() { app.append(el(`<div><h2>${t("b_intro_h")}</h2>${t("b_intro")}</div>`), nextBtn(t("start"), () => go("b", 0))); },
    b() {
      const tr = S.seqB[S.idx], prev = S.B.find((x) => x.k === S.idx);
      let heard = !!prev;
      const card = el(`<div class="card"><div class="muted">${t("clip")} ${S.idx + 1} / ${S.seqB.length}</div></div>`);
      const p = player(tr.clip, { mid: true }, () => { heard = true; upd(); });
      const ch = el(`<div><p><b>${t("b_q")}</b></p><div class="choices">` + t("b_opts").map((o, i) =>
        `<label><input type="radio" name="r" value="${i - 2}" ${prev && prev.rating === i - 2 ? "checked" : ""}><span>${o}</span></label>`).join("") + "</div></div>");
      const w = el(`<p class="warn"></p>`);
      const b = nextBtn(t("next"), () => {
        const r = ch.querySelector("input:checked");
        S.B = S.B.filter((x) => x.k !== S.idx);
        S.B.push({ k: S.idx, item: tr.item, clip: tr.clip, catch: tr.catch, rating: +r.value, plays: (prev ? prev.plays : 0) + p.plays(), t: new Date().toISOString() });
        S.idx + 1 < S.seqB.length ? go("b", S.idx + 1) : go("a_intro");
      });
      function upd() { const r = ch.querySelector("input:checked"); b.disabled = !(heard && r); w.textContent = heard ? "" : t("must_play"); }
      ch.onchange = upd; card.append(p, ch); app.append(card, w, b); upd();
    },
    a_intro() { app.append(el(`<div><h2>${t("a_intro_h")}</h2>${t("a_intro")}</div>`), nextBtn(t("start"), () => go("a", 0))); },
    a() {
      const pg = S.seqA[S.idx], prev = S.A.filter((x) => x.k === S.idx);
      app.append(el(`<div class="muted">${t("page")} ${S.idx + 1} / ${S.seqA.length}</div>`));
      const heard = {}, moved = {}, players = {};
      pg.clips.forEach((clip, j) => {
        const pv = prev.find((x) => x.clip === clip);
        if (pv) { heard[clip] = true; moved[clip + "q1"] = moved[clip + "q2"] = true; }
        const card = el(`<div class="card"><b>${t("version")} ${String.fromCharCode(65 + j)}</b></div>`);
        players[clip] = player(clip, {}, () => { heard[clip] = true; upd(); });
        const sl = (q, lo, hi, v) => el(`<div class="slider"><label>${t(q)}: <b data-v>${v}</b></label>
          <input type="range" min="0" max="100" value="${v}" data-q="${q}"><div class="ends"><span>${t(lo)}</span><span>${t(hi)}</span></div></div>`);
        const s1 = sl("a_q1", "a_lo", "a_hi", pv ? pv.q1 : 50), s2 = sl("a_q2", "a_lo2", "a_hi2", pv ? pv.q2 : 50);
        for (const [s, q] of [[s1, "q1"], [s2, "q2"]]) {
          const inp = s.querySelector("input");
          inp.oninput = () => { s.querySelector("[data-v]").textContent = inp.value; moved[clip + q] = true; upd(); };
        }
        card.append(players[clip], s1, s2); card.dataset.clip = clip; app.append(card);
      });
      const w = el(`<p class="warn"></p>`);
      const b = nextBtn(t("next"), () => {
        S.A = S.A.filter((x) => x.k !== S.idx);
        app.querySelectorAll(".card").forEach((card, j) => {
          const clip = card.dataset.clip, [i1, i2] = card.querySelectorAll("input");
          const pv = prev.find((x) => x.clip === clip);
          S.A.push({ k: S.idx, item: pg.item, clip, pos: j, q1: +i1.value, q2: +i2.value,
                     plays: (pv ? pv.plays : 0) + players[clip].plays(), t: new Date().toISOString() });
        });
        S.idx + 1 < S.seqA.length ? go("a", S.idx + 1) : go("final");
      });
      function upd() {
        const allHeard = pg.clips.every((c) => heard[c]), allMoved = pg.clips.every((c) => moved[c + "q1"] && moved[c + "q2"]);
        b.disabled = !(allHeard && allMoved); w.textContent = !allHeard ? t("must_play") : !allMoved ? t("must_rate") : "";
      }
      app.append(w, b); upd();
    },
    final() {
      const box = el(`<div><h2>${t("final_h")}</h2><label class="block">${t("comments")}</label><textarea id="cm" rows="4"></textarea></div>`);
      const b = nextBtn(t("submit"), async () => {
        S.comments = box.querySelector("#cm").value.slice(0, 2000); S.t_end = new Date().toISOString();
        b.disabled = true; b.textContent = t("sending");
        S.sent = "local";
        if (C.ENDPOINT) {
          try { await fetch(C.ENDPOINT, { method: "POST", mode: "no-cors", body: JSON.stringify(payload()) }); S.sent = "ok"; }
          catch (e) { S.sent = "fail"; }
        }
        go("done");
      });
      app.append(box, b);
    },
    done() {
      const msg = { ok: t("done_ok"), local: t("done_local"), fail: t("done_fail") }[S.sent || "local"];
      const box = el(`<div><h2>${t("done_h")}</h2><p>${msg}</p><p>${t("code")} <span class="code">${S.pid.slice(0, 8).toUpperCase()}</span></p></div>`);
      const d = nextBtn(t("download"), () => {
        const blob = new Blob([JSON.stringify(payload(), null, 1)], { type: "application/json" });
        const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = `listening_${S.pid}.json`; a.click();
      });
      if (S.sent === "ok") d.className = "secondary";
      app.append(box, d);
    },
  };
  function payload() {
    const { study, pid, group, lang, demo, B, A, comments, t_start, t_end, consent, ua, seqA, seqB } = S;
    return { study, pid, group, lang, demo, consent, t_start, t_end, ua, comments, B, A,
             seqA: seqA.map((p) => p.item), seqB: seqB.map((x) => x.clip) };
  }
  function render() {
    app.innerHTML = ""; document.getElementById("title").textContent = t("title");
    document.getElementById("lang").textContent = t("lang"); document.documentElement.lang = S.lang;
    progress(); screens[S.step]();
  }
  document.getElementById("lang").onclick = () => { S.lang = S.lang === "en" ? "bn" : "en"; save(); stopAll(); render(); };
  render();
})();
