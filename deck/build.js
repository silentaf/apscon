// PulseLex pitch deck (10 slides). All numbers come from ../results/numbers.json.
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const N = JSON.parse(fs.readFileSync(path.join(__dirname, "../results/numbers.json")));
const FIG = (f) => path.join(__dirname, "../figures", f);
const f3 = (v) => v.toFixed(3);
const pct = (v) => Math.round(v * 100) + "%";

const THEME = {
  name: "PulseLex", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "15193A", lt1: "FFFFFF", dk2: "334155", lt2: "F1F5F9",
    accent1: "E11D48", accent2: "0F766E", accent3: "2563EB", accent4: "D97706",
    accent5: "64748B", accent6: "FDA4AF", hlink: "2563EB", folHlink: "7C3AED" },
};
const HEX = { ink: "15193A", rose: "E11D48", teal: "0F766E", slate: "64748B", light: "F1F5F9", white: "FFFFFF", blue: "2563EB" };

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.author = "Aman Gupta"; pres.title = "PulseLex: Heartbeats as Tokens";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "DARK", background: { color: HEX.ink },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.55, w: 8.8, h: 1.0, fontSize: 44, bold: true, color: C.background1, fontFace: "Cambria" }, text: "" } }],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: HEX.white },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.28, w: 9.0, h: 0.62, fontSize: 26, bold: true, color: C.text1, fontFace: "Cambria", valign: "top", margin: 0 }, text: "" } },
    { text: { text: "PulseLex · IEEE APSCON 2027 Big Idea Pitch · PS2", options: { x: 0.5, y: 5.25, w: 6, h: 0.25, fontSize: 9, color: C.accent5, margin: 0 } } },
  ],
  slideNumber: { x: 9.1, y: 5.25, w: 0.4, h: 0.25, fontSize: 9, color: C.accent5 },
});

const T = (s, text, o) => s.addText(text, Object.assign({ isTextBox: true, margin: 0, fontFace: "Calibri", color: HEX.ink, fontSize: 14, valign: "top" }, o));
function card(s, x, y, w, h, fill, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill }, objectName: name });
}
function stat(s, x, y, w, big, small, color, name) {
  T(s, big, { x, y, w, h: 0.62, fontSize: 30, bold: true, color, fontFace: "Cambria", objectName: name + "-big" });
  T(s, small, { x, y: y + 0.64, w, h: 0.55, fontSize: 11.5, color: HEX.slate, objectName: name + "-label" });
}
const F = N.final, E = N.edge.tiny_k4, ESP = N.esp32, RND = N.random_k4, SS = N.sup_scratch, FT = N.sup_ft, R = N.robust;
const pm = (k) => `${f3(F[k].mean)} ± ${f3(F[k].sd)}`;

// 1 ─ Title
pres.addSection({ title: "Opening" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Opening" });
s.addText("PulseLex", { placeholder: "title" });
T(s, "Heartbeats as tokens: one tiny encoder shared across ECG devices, many lightweight tasks", { x: 0.6, y: 2.5, w: 8.6, h: 0.8, fontSize: 20, color: "CBD5E1", fontFace: "Calibri" });
s.addImage({ path: FIG("strip.png"), x: 0.3, y: 3.35, w: 9.4, h: 1.5, objectName: "ecg-strip" });
T(s, "Aman Gupta · B.Tech Electronics & VLSI (3rd year), SVNIT Surat", { x: 0.6, y: 0.55, w: 8.8, h: 0.35, fontSize: 13, color: "FDA4AF" });
T(s, "IEEE APSCON 2027 · Big Idea Pitch · Problem Statement 2: AI for Sensing", { x: 0.6, y: 0.9, w: 8.8, h: 0.35, fontSize: 12, color: "94A3B8" });
T(s, "Shaded windows = beat tokens found by the PulseLex tokenizer (real MIT-BIH Holter ECG, including a premature ventricular beat)", { x: 0.6, y: 4.95, w: 8.8, h: 0.3, fontSize: 10, color: "94A3B8", italic: true });
s.addNotes("Transformers work because language has tokens and an encoder reused by every task. ECG has no agreed tokens. PulseLex makes the heartbeat the token and builds one small encoder that every ECG device and every downstream task can reuse, and it runs on a microcontroller.");

// 2 ─ Problem
pres.addSection({ title: "Problem" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem" });
s.addText("Every ECG task is rebuilt from scratch, for every device", { placeholder: "title" });
T(s, [
  { text: "Cardiovascular disease is the leading cause of death worldwide; screening must move to low-cost wearables.", options: { bullet: true, breakLine: true } },
  { text: "Today each detector (AF, beat type, MI, anomaly) is a separate model, trained on its own labels and its own device.", options: { bullet: true, breakLine: true } },
  { text: "Raw ECG is streamed to the cloud: radio power dominates a wearable's battery, and raw signals leave the body.", options: { bullet: true } },
], { x: 0.5, y: 1.15, w: 4.6, h: 3.6, fontSize: 15, paraSpaceAfter: 10, color: HEX.ink });
const probs = [["1–12", "leads, depending on the device"], ["128–500 Hz", "sampling rates across ECG devices"], ["KB · mW", "memory and power on a wearable MCU"]];
probs.forEach(([b, l], i) => { card(s, 5.5, 1.15 + i * 1.3, 4.0, 1.15, HEX.light, "prob-card-" + i); stat(s, 5.75, 1.25 + i * 1.3, 3.6, b, l, HEX.rose, "prob-" + i); });
s.addNotes("The same physiology is measured by very different devices, and each new task needs new labels. We want to separate the signal space from the task space.");

// 3 ─ Why hard
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem" });
s.addText("Why a reusable ECG signal space is hard", { placeholder: "title" });
const hard = [
  ["No vocabulary", "Unlike words, a signal has no agreed units; fixed-length patches cut through heartbeats."],
  ["Device variability", "Lead set, electrode placement, gain and sampling rate all change the waveform."],
  ["Noise and drift", "Electrode motion, muscle artefact and baseline wander are worst on ambulatory devices."],
  ["Edge budget", "The encoder must fit a few hundred KB and run in real time on a microcontroller."],
];
hard.forEach(([h, d], i) => {
  const x = 0.5 + (i % 2) * 4.6, y = 1.15 + Math.floor(i / 2) * 1.95;
  card(s, x, y, 4.35, 1.75, HEX.light, "hard-card-" + i);
  s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: y + 0.25, w: 0.42, h: 0.42, fill: { color: HEX.rose }, line: { color: HEX.rose }, objectName: "hard-dot-" + i });
  T(s, String(i + 1), { x: x + 0.25, y: y + 0.25, w: 0.42, h: 0.42, fontSize: 14, bold: true, color: HEX.white, align: "center", valign: "middle" });
  T(s, h, { x: x + 0.85, y: y + 0.27, w: 3.3, h: 0.4, fontSize: 17, bold: true, fontFace: "Cambria" });
  T(s, d, { x: x + 0.25, y: y + 0.82, w: 3.9, h: 0.85, fontSize: 13, color: "334155" });
});

// 4 ─ Core idea
pres.addSection({ title: "Method" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("Core idea: heartbeats are the tokens", { placeholder: "title" });
T(s, [
  { text: "Words = beats. ", options: { bold: true } }, { text: "A streaming R-peak tokenizer cuts each lead into 0.7 s P-QRS-T windows.", options: { breakLine: true } },
  { text: "Grammar = rhythm. ", options: { bold: true } }, { text: "Each token carries RR-interval features and its real time stamp.", options: { breakLine: true } },
  { text: "Sentence = record. ", options: { bold: true } }, { text: "Context over beats gives beat embeddings and one 128-D record embedding.", options: { breakLine: true } },
  { text: `Tokenizer: ${(N.tokenizer.Se * 100).toFixed(1)}% sensitivity, ${(N.tokenizer.PPV * 100).toFixed(1)}% PPV on ${N.tokenizer.beats.toLocaleString("en-US")} MIT-BIH beats.`, options: { italic: true, color: HEX.teal } },
], { x: 0.5, y: 1.1, w: 3.6, h: 3.9, fontSize: 14, paraSpaceAfter: 9 });
s.addImage({ path: FIG("vocab.png"), x: 4.3, y: 1.25, w: 5.3, h: 1.73, objectName: "vocab-fig" });
T(s, `The learned vocabulary on Holter data never seen in training (64 k-means tokens, median beat each). Normal beats form clean tokens; ventricular and supraventricular beats are only partly separated (${Math.round(100 * N.vocab.minority_capture.V)}% / ${Math.round(100 * N.vocab.minority_capture.S)}% captured) and fusion beats not at all (NMI ${N.vocab.nmi.toFixed(2)}).`, { x: 4.3, y: 3.15, w: 5.3, h: 0.8, fontSize: 11.5, color: HEX.slate });
s.addNotes("This answers the challenge's question of meaningful reusable signal units: the heartbeat is the physiological unit shared by every ECG device.");

// 5 ─ Architecture
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("Architecture: one edge encoder, many tiny heads", { placeholder: "title" });
s.addImage({ path: FIG("arch.png"), x: 0.5, y: 1.0, w: 9.0, h: 3.02, objectName: "arch-fig" });
const arch = [["Any lead subset", "shared beat CNN + lead embedding + 4-head attention over the available leads"], ["Rhythm-aware", "RR features and continuous-time positions in a 2-layer transformer"], [`${Math.round(E.params / 1000)}k params`, `${E.window_1lead_mmac} MMAC per 10 s single-lead window`]];
arch.forEach(([h, d], i) => { T(s, h, { x: 0.5 + i * 3.05, y: 4.15, w: 2.85, h: 0.35, fontSize: 15, bold: true, color: HEX.rose, fontFace: "Cambria" }); T(s, d, { x: 0.5 + i * 3.05, y: 4.5, w: 2.85, h: 0.6, fontSize: 11.5, color: "334155" }); });

// 6 ─ Training & data
pres.addSection({ title: "Training" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Training" });
s.addText("Label-free pretraining, tested on unseen devices", { placeholder: "title" });
card(s, 0.5, 1.1, 4.35, 3.4, HEX.light, "ssl-card");
T(s, "No labels: two objectives", { x: 0.75, y: 1.25, w: 4.0, h: 0.4, fontSize: 16, bold: true, fontFace: "Cambria" });
T(s, [
  { text: "Masked-beat modelling: hide 40% of beats, rebuild the clean waveform of all available leads", options: { bullet: true, breakLine: true } },
  { text: "VICReg: two corrupted views of a record must embed alike", options: { bullet: true, breakLine: true } },
  { text: "Corruptions: real electrode-motion, muscle and baseline noise (NSTDB), gain drift, lead dropout, crops", options: { bullet: true } },
], { x: 0.75, y: 1.75, w: 3.9, h: 3.2, fontSize: 13.5, paraSpaceAfter: 8, color: "334155" });
stat(s, 5.2, 1.1, 2.0, "87,768", "unlabelled 10-s 12-lead ECG windows, DE · CN · US", HEX.teal, "pre");
stat(s, 7.5, 1.1, 2.0, "4", "device types: cart, 2- and 12-lead Holter, handheld", HEX.teal, "dev");
T(s, [
  { text: "Unseen in pretraining: ", options: { bold: true } },
  { text: "MIT-BIH, INCART, SVDB Holter (2–12 leads, 128–360 Hz) and CinC 2017 AliveCor single-lead (300 Hz).", options: { breakLine: true } },
  { text: "Compute: ", options: { bold: true } },
  { text: "one RTX 5060 laptop GPU; corpus kept in GPU memory; one 40-epoch run ≈ 30 min. Final recipe picked on validation data only; 3 seeds." },
], { x: 5.2, y: 2.55, w: 4.3, h: 2.4, fontSize: 13, paraSpaceAfter: 8, color: "334155" });

// 7 ─ Results
pres.addSection({ title: "Results" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("One frozen encoder, many tasks, many devices", { placeholder: "title" });
const res = [
  [f3(F.ptbxl.mean), `PTB-XL 5-class diagnosis, macro-AUROC, frozen encoder + linear head, 3 seeds ±${f3(F.ptbxl.sd)} (untrained: ${f3(RND.ptbxl)})`],
  [f3(F.mit_f1.mean), `inter-patient MIT-BIH beat-class macro-F1, unseen Holter (untrained: ${f3(RND.mit_f1)})`],
  [f3(F.cinc.mean), `single-lead AF screening, CinC 2017 F1, unseen handheld (untrained: ${f3(RND.cinc)})`],
  [f3(F.incart.mean), `cross-database beat macro-F1, unseen 12-lead INCART (untrained: ${f3(RND.incart)})`],
  [f3(F.anomaly.mean), `per-patient anomaly AUROC with zero labels, MIT-BIH (untrained: ${f3(RND.anomaly)})`],
  [f3(FT["1.0"].mean), `same ${Math.round(E.params / 1000)}k-param network fine-tuned (3 seeds): matches the 0.928 of a far larger xresnet1d101`],
];
res.forEach(([b, l], i) => {
  const x = 0.5 + (i % 3) * 3.05, y = 1.1 + Math.floor(i / 3) * 2.0;
  card(s, x, y, 2.85, 1.8, i === 5 ? "ECFDF5" : HEX.light, "res-card-" + i);
  T(s, b, { x: x + 0.2, y: y + 0.15, w: 2.5, h: 0.65, fontSize: 30, bold: true, color: i === 5 ? HEX.teal : HEX.rose, fontFace: "Cambria" });
  T(s, l, { x: x + 0.2, y: y + 0.85, w: 2.5, h: 0.9, fontSize: 11.5, color: "334155" });
});
s.addNotes("All tasks use the same frozen encoder; only small heads change (logistic regression, an 8.5k-parameter MLP for AF). Weak spots: cross-database INCART and CinC vary across seeds, and on SVDB an untrained encoder does as well.");

// 8 ─ Robustness and label efficiency
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Robustness, ablations and honest gaps", { placeholder: "title" });
s.addImage({ path: FIG("results.png"), x: 0.5, y: 1.05, w: 9.0, h: 2.38, objectName: "results-fig" });
const dP = R.noise.clean.pulselex - R.noise["6"].pulselex, dS = R.noise.clean.supervised - R.noise["6"].supervised;
const L = R.leads, AB = N.ablations;
T(s, [
  { text: `Noise (real NSTDB, R-peaks re-detected): clean to 6 dB, the frozen embedding goes ${f3(R.noise.clean.pulselex)} → ${f3(R.noise["6"].pulselex)} AUROC, a same-size supervised model ${f3(R.noise.clean.supervised)} → ${f3(R.noise["6"].supervised)}; the supervised model stays more accurate at every noise level.`, options: { bullet: true, breakLine: true } },
  { text: `Missing leads (head refitted): PulseLex beats the 12-lead supervised model on lead I (${f3(L["1_I"].pulselex_refit_head)} vs ${f3(L["1_I"].supervised)}) and lead II, ties on limb leads, loses on I/II/V2.`, options: { bullet: true, breakLine: true } },
  { text: `Ablations: no masked-beat modelling drops PTB-XL to ${f3(AB.abl_no_mbm.ptbxl)}; fixed patches instead of beats drop INCART ${f3(AB.abl_full_half.incart)} → ${f3(AB.abl_patch.incart)}. Pretraining helps most with 1% labels: ${f3(FT["0.01"].mean)} vs ${f3(SS["0.01"].mean)} from scratch.`, options: { bullet: true } },
], { x: 0.5, y: 3.55, w: 9.0, h: 1.6, fontSize: 13, paraSpaceAfter: 6, color: "334155" });

// 9 ─ On-device
pres.addSection({ title: "Deployment" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Deployment" });
s.addText("Measured on a ₹250-class ESP32, not simulated", { placeholder: "title" });
const dev = [
  [`${ESP.beat_ms.toFixed(1)} ms`, "per new beat on ESP32-WROOM-32E (240 MHz, no PSRAM, 1 core)"],
  [`${Math.round(E.params / 1000)}k`, `parameters, 303 KB int8 weights; firmware ${Math.round(ESP.flash_bytes / 1000)} KB flash, ${Math.round(ESP.min_free_heap / 1000)} KB heap left free`],
  [ESP.cosine_vs_pytorch.toFixed(5), "on-device embedding vs PyTorch (cosine)"],
  [`${N.edge.bandwidth.reduction_12lead}×`, "less uplink: 128-byte embedding vs raw 12-lead ECG"],
];
dev.forEach(([b, l], i) => { const x = 0.5 + (i % 2) * 4.6, y = 1.1 + Math.floor(i / 2) * 1.55; card(s, x, y, 4.35, 1.4, HEX.light, "dev-card-" + i); stat(s, x + 0.25, y + 0.15, 3.9, b, l, HEX.rose, "dev-" + i); });
T(s, `Streaming: each beat is encoded once on arrival and a ${(ESP.context_ms).toFixed(0)} ms context update follows, about ${Math.round(125 * (ESP.beat_ms + ESP.context_ms) / 1000)}% of one core for a single-lead wearable at 75 bpm. int8 weights cost no accuracy (PTB-XL ${f3(N.quant.fp32_auc)} fp32 vs ${f3(N.quant.int8_weights_auc)} int8).`, { x: 0.5, y: 4.3, w: 9.0, h: 0.8, fontSize: 13, color: "334155" });

// 10 ─ Impact, roadmap, ask
pres.addSection({ title: "Impact" });
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Impact" });
T(s, "Impact and roadmap", { x: 0.6, y: 0.4, w: 8.8, h: 0.6, fontSize: 30, bold: true, color: HEX.white, fontFace: "Cambria" });
const imp = [
  ["Health", "Low-cost single-lead screening where cardiologists and labelled data are scarce"],
  ["Industry", "One certified ECG front end reused across patches, Holters and watches; new tasks ship as KB-size heads"],
  ["Privacy and power", `Raw ECG stays on the body; ${N.edge.bandwidth.reduction_12lead}× less uplink than raw 12-lead ECG`],
];
imp.forEach(([h, d], i) => { T(s, h, { x: 0.6 + i * 3.05, y: 1.25, w: 2.8, h: 0.4, fontSize: 17, bold: true, color: "FDA4AF", fontFace: "Cambria" }); T(s, d, { x: 0.6 + i * 3.05, y: 1.7, w: 2.8, h: 1.1, fontSize: 13, color: "E2E8F0" }); });
T(s, [
  { text: "Next: ", options: { bold: true, color: HEX.white } },
  { text: "scale pretraining to >1M ECGs (Icentia11k, CODE-15%, MIMIC-IV-ECG) and distil into the edge encoder · int8 kernels on ESP32-S3 with an AD8232 front end · extend the vocabulary approach to PPG and EMG · clinical validation.", options: { color: "CBD5E1" } },
], { x: 0.6, y: 3.15, w: 8.8, h: 1.0, fontSize: 13.5 });
T(s, "Code, data pipeline and firmware: github.com/silentaf/apscon", { x: 0.6, y: 4.45, w: 8.8, h: 0.4, fontSize: 14, bold: true, color: "FDA4AF" });
T(s, "Aman Gupta · SVNIT Surat", { x: 0.6, y: 4.85, w: 8.8, h: 0.35, fontSize: 12, color: "94A3B8" });

(async () => {
  const out = path.join(__dirname, "PulseLex_pitch.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
