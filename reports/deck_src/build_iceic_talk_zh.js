// ICEIC 2027 會議口頭報告(中文版):12 分鐘報告 + 3 分鐘問答,12 頁正文 + 1 頁備用。
// 內容只取論文 V5(含修改後的摘要與 Discussion);備用頁是投稿後補充實驗,問答時才用。
// 格式:16:9、每頁有頁碼、不用斜體、中文標點全形、縮寫第一次出現時寫出全名、字少、圖表上標數字;講稿放在備忘稿。
//   NODE_PATH=<pptxgenjs 所在的 node_modules> node build_iceic_talk_zh.js out.pptx
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require(process.env.APPLY_THEME || "/root/.claude/skills/synced/9c2c4fb7-9911-4e7c-a212-1bd5071b37ce_e3c3c317-72b7-40a6-8ca4-a5e39d1971db/pptx/scripts/apply_theme.js");

const OUT = process.argv[2] || "ICEIC2027_talk_zh.pptx";
const FONT = "Microsoft JhengHei";
const THEME = {
  name: "XAD-TTS ICEIC 2027",
  headFontFace: FONT,
  bodyFontFace: FONT,
  colors: {
    dk1: "1B2333", lt1: "FFFFFF", dk2: "1F2A44", lt2: "F2F4F7",
    accent1: "B5262C", accent2: "3A7D44", accent3: "8C96A3",
    accent4: "4E6A9E", accent5: "C98A1B", accent6: "6B4C8A",
    hlink: "4E6A9E", folHlink: "6B4C8A",
  },
};
// 系統顏色(圖表只能用 hex,與主題一致;與先前的簡報相同)
const COL = { base: "8C96A3", x: "6B4C8A", ad: "3A7D44", addp: "2A8C8C", xad_nodp: "C98A1B", xad: "B5262C", full: "4E6A9E", nat: "1F2A44",
              sixian: "4E6A9E", hailu: "3A7D44" };
const HEX = { text: "1B2333", muted: "5A6372", grid: "E3E6EB", navy: "1F2A44", red: "B5262C", light: "F2F4F7" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "XAD-TTS：ICEIC 2027 會議報告（中文版）";
pres.author = "Chien-Chih Fang";
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };
const C = pres.SchemeColor;
const NUM = { x: 12.2, y: 7.02, w: 0.5, h: 0.3, fontSize: 11, align: "right" };
const FOOT = "ICEIC 2027｜XAD-TTS：一小時目標腔資料的客語語音合成";

// ---------- 版面 ----------
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.0, w: 11.7, h: 2.0, fontSize: 36, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.2, w: 11.7, h: 0.95, fontSize: 16, color: C.background2, valign: "top", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "meta", type: "body", x: 0.8, y: 4.65, w: 11.7, h: 1.9, fontSize: 15, color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
  slideNumber: { ...NUM, color: C.accent3 },
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.4, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.3, w: 12.1, h: 0.8, fontSize: 30, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "lead", type: "body", x: 0.6, y: 1.1, w: 12.1, h: 0.55, fontSize: 17, color: C.accent1, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: FOOT, options: { x: 0.6, y: 7.02, w: 8, h: 0.3, fontSize: 11, color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { ...NUM, color: C.accent3 },
});
pres.defineSlideMaster({
  title: "CLOSING_DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.3, w: 12.1, h: 0.8, fontSize: 30, bold: true, color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: FOOT, options: { x: 0.6, y: 7.02, w: 8, h: 0.3, fontSize: 11, color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { ...NUM, color: C.accent3 },
});

// ---------- 小工具 ----------
async function iconPng(Icon, color = "#FFFFFF") {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Icon, { color, size: 256 }));
  const buf = await sharp(Buffer.from(svg)).resize(256, 256).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}
async function iconCircle(slide, Icon, x, y, d, fill, name) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: `${name} circle` });
  const p = d * 0.26;
  slide.addImage({ data: await iconPng(Icon), x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p, altText: name, objectName: `${name} icon` });
}
function card(slide, x, y, w, h, name, fill = C.background2) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.1, fill: { color: fill }, line: { color: fill }, objectName: name });
}
function box(slide, text, x, y, w, h, name, { fill = C.background2, color = C.text1, bold = false, size = 14 } = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill }, objectName: name });
  slide.addText(text, { x: x + 0.08, y, w: w - 0.16, h, isTextBox: true, margin: 0, fontSize: size, bold, color, align: "center", valign: "middle", objectName: `${name} text` });
}
function label(slide, text, x, y, w, h, opts = {}) {
  slide.addText(text, { x, y, w, h, isTextBox: true, margin: 0, fontSize: 14, color: C.text1, valign: "middle", ...opts });
}
function arrow(slide, x, y, w, h, name, color = C.text2) {
  slide.addShape(pres.shapes.LINE, { x, y, w, h, line: { color, width: 2, endArrowType: "triangle" }, objectName: name });
}
function chip(slide, text, x, y, w, color, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.34, rectRadius: 0.08, fill: { color }, line: { color }, objectName: name });
  label(slide, text, x, y, w, 0.34, { fontSize: 13, bold: true, color: C.background1, align: "center" });
}
function stat(slide, big, small, x, y, w, color, name) {
  label(slide, big, x, y, w, 0.75, { fontSize: 32, bold: true, color, objectName: `${name} value` });
  label(slide, small, x, y + 0.75, w, 0.6, { fontSize: 13, color: HEX.muted, valign: "top", objectName: `${name} label` });
}
const head = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.navy } } });
const TABLE = { fontFace: FONT, color: HEX.text, border: { type: "solid", pt: 0.75, color: HEX.grid }, valign: "middle", margin: 0.05 };
function chartOpts(title, extra = {}) {
  return {
    showTitle: true, title, titleFontFace: "+mn-lt", titleFontSize: 14, titleColor: HEX.navy,
    catAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 12, catAxisLabelColor: HEX.text,
    valAxisLabelFontFace: "+mn-lt", valAxisLabelFontSize: 11, valAxisLabelColor: HEX.muted,
    valGridLine: { color: HEX.grid, size: 0.75 }, catGridLine: { style: "none" },
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontFace: "+mn-lt", dataLabelFontSize: 11, dataLabelColor: HEX.text,
    dataLabelFormatCode: "0.0", valAxisLabelFormatCode: "0",
    showLegend: true, legendPos: "b", legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: HEX.text,
    barDir: "col", barGrouping: "clustered", barGapWidthPct: 55, ...extra,
  };
}
function note(slide, text) {
  label(slide, text, 0.6, 6.5, 12.1, 0.42, { fontSize: 11, color: HEX.muted, valign: "top" });
}
// 森林圖:每列一個點與 95% 信賴區間
function forest(slide, rows, { x, y, w, rowH, lo, hi, step, labelW, valueW, name }) {
  const px = x + labelW, pw = w - labelW - valueW;
  const sx = (v) => px + ((v - lo) / (hi - lo)) * pw;
  const h = rows.length * rowH;
  for (let t = lo; t <= hi + 1e-9; t += step) {
    slide.addShape(pres.shapes.LINE, { x: sx(t), y, w: 0, h, line: { color: t === 0 ? HEX.muted : HEX.grid, width: t === 0 ? 1.25 : 0.75, dashType: t === 0 ? "dash" : "solid" }, objectName: `${name} grid ${t}` });
    label(slide, (t > 0 ? "+" : t < 0 ? "−" : "") + Math.abs(t), sx(t) - 0.3, y + h + 0.05, 0.6, 0.28, { fontSize: 11, color: HEX.muted, align: "center" });
  }
  rows.forEach((r, i) => {
    const cy = y + (i + 0.5) * rowH;
    label(slide, r.label, x, cy - rowH / 2, labelW - 0.1, rowH, { fontSize: 13, bold: !!r.bold, color: r.color });
    slide.addShape(pres.shapes.LINE, { x: sx(r.ci[0]), y: cy, w: sx(r.ci[1]) - sx(r.ci[0]), h: 0, line: { color: r.color, width: 2.5 }, objectName: `${name} ci ${i + 1}` });
    const d = 0.17;
    slide.addShape(pres.shapes.OVAL, { x: sx(r.v) - d / 2, y: cy - d / 2, w: d, h: d, fill: { color: r.color }, line: { color: r.color }, objectName: `${name} point ${i + 1}` });
    label(slide, r.text, px + pw + 0.1, cy - rowH / 2, valueW - 0.1, rowH, { fontSize: 12, color: HEX.text, bold: !!r.bold });
  });
}

(async () => {
  let s;
  // ===== 1. 封面 =====
  pres.addSection({ title: "封面" });
  s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "封面" });
  s.addText("跨腔初始化與對齊監督時長建模：\n以一小時目標腔資料訓練的客語語音合成", { placeholder: "title" });
  s.addText("Cross-Variety Initialization and Alignment-Supervised Duration Modeling for Hakka Text-to-Speech with One Hour of Target-Variety Training Data", { placeholder: "body" });
  s.addText([
    { text: "Chien-Chih Fang、I Elizabeth Cha＊、Shin-Shin Kao", options: { bold: true, breakLine: true } },
    { text: "中原大學 智慧運算與大數據碩士學位學程／應用數學系（＊通訊作者）", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "ICEIC 2027（International Conference on Electronics, Information, and Communication）", options: { color: C.accent3, breakLine: true } },
    { text: "日本福岡｜2027 年 1 月 24～27 日", options: { color: C.accent3 } },
  ], { placeholder: "meta" });
  s.addNotes("各位好，我是中原大學的 Chien-Chih Fang。今天報告的題目是跨腔初始化與對齊監督時長建模，研究的是：臺灣客語每個腔調只有一小時語音時，怎麼讓語音合成的時長，特別是入聲的時長，更準確。");

  // ===== 2. 研究背景 =====
  pres.addSection({ title: "背景與問題" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "背景與問題" });
  s.addText("研究背景：客語各腔調的錄音很少", { placeholder: "title" });
  s.addText("本研究：每個目標腔調只用 1 小時語音訓練語音合成模型", { placeholder: "lead" });
  s.addChart(pres.charts.BAR, [
    { name: "訓練語音（小時）", labels: ["四縣（完整）", "海陸（完整）", "本研究的目標腔"], values: [48.0, 47.2, 1.0] },
  ], { x: 0.6, y: 1.85, w: 6.4, h: 4.55, chartColors: [COL.full, COL.hailu, COL.xad], valAxisMinVal: 0, valAxisMaxVal: 55, valAxisMajorUnit: 10,
       objectName: "hours chart", ...chartOpts("HAT 語料每個腔調的語音合成訓練資料（小時）", { showLegend: false, varyColors: true }) });
  const bg = [
    [fa.FaLanguage, C.accent4, "客語：有聲調的漢語", "四縣與海陸是臺灣兩大腔調：子音、母音多數相同，聲調系統不同"],
    [fa.FaDatabase, C.accent5, "錄音資源有限", "大埔、饒平、詔安等腔調的錄音更少，很難各自收集幾十小時"],
    [fa.FaQuestion, C.accent1, "研究問題", "只有 1 小時目標腔語音時，TTS（Text-to-Speech，文字轉語音）的時長能學得多準？"],
  ];
  for (let i = 0; i < 3; i++) {
    const [Icon, col, h, t] = bg[i];
    const y = 1.85 + i * 1.55;
    card(s, 7.3, y, 5.4, 1.4, `background card ${i + 1}`);
    await iconCircle(s, Icon, 7.5, y + 0.3, 0.8, col, `background ${i + 1}`);
    label(s, h, 8.5, y + 0.12, 4.0, 0.45, { fontSize: 16, bold: true, color: C.text2 });
    label(s, t, 8.5, y + 0.57, 4.0, 0.75, { fontSize: 13, valign: "top" });
  }
  note(s, "HAT：Hakka Across Taiwan 語料庫（客家委員會／ACLCLP 發行），四縣與海陸各有一位女聲、一位男聲專業朗讀");
  s.addNotes("客語是有聲調的漢語，臺灣最主要的兩個腔調是四縣和海陸，子音母音大多相同，但聲調系統不同。我們用的 HAT 語料庫，四縣和海陸各有將近 48 小時的語音，但其他腔調，例如大埔、饒平、詔安，錄音更少。所以我們問：如果每個目標腔只有 1 小時語音，語音合成能做到多好？本研究的每個目標模型都只用 1 小時目標腔語音訓練。");

  // ===== 3. 問題:時長與入聲 =====
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "背景與問題" });
  s.addText("問題：時長預測決定節奏、聲調與入聲", { placeholder: "title" });
  s.addText("只有 1 小時資料時，模型自己學出的對齊不可靠，錯誤會傳給時長預測器", { placeholder: "lead" });
  const pipe = ["輸入符號", "時長預測器", "依時長展開", "解碼器\n（梅爾頻譜）", "聲碼器\n（波形）"];
  pipe.forEach((t, i) => {
    const x = 0.6 + i * 2.5;
    box(s, t, x, 1.95, 2.0, 0.95, `pipeline ${i + 1}`, i === 1 ? { fill: C.accent1, color: C.background1, bold: true, size: 15 } : { size: 15 });
    if (i < 4) arrow(s, x + 2.05, 2.42, 0.4, 0, `pipeline arrow ${i + 1}`, C.accent3);
  });
  label(s, "非自迴歸 TTS（例如 Matcha-TTS）：先決定每個符號佔幾個音框，解碼器只能照這個時間配置生成", 0.6, 3.0, 12.1, 0.4, { fontSize: 13, color: HEX.muted });
  // 入聲音節示意
  card(s, 0.6, 3.6, 6.0, 2.75, "checked syllable card");
  label(s, "入聲（checked syllable）", 0.85, 3.72, 5.5, 0.45, { fontSize: 16, bold: true, color: C.text2 });
  box(s, "聲母", 0.9, 4.3, 1.35, 0.75, "syllable onset", { fill: C.accent3, color: C.background1, bold: true, size: 15 });
  box(s, "短母音", 2.3, 4.3, 1.55, 0.75, "syllable vowel", { fill: C.accent1, color: C.background1, bold: true, size: 15 });
  box(s, "-b/-d/-g", 3.9, 4.3, 2.4, 0.75, "syllable coda", { fill: C.accent4, color: C.background1, bold: true, size: 15 });
  label(s, "以不除阻的塞音結尾、母音通常較短：母音長度是辨認入聲與聲調的線索之一", 0.85, 5.2, 5.5, 1.0, { fontSize: 13, valign: "top" });
  card(s, 6.9, 3.6, 5.8, 2.75, "mas card");
  await iconCircle(s, fa.FaExclamationTriangle, 7.15, 3.85, 0.8, C.accent1, "mas problem");
  label(s, "訓練時的對齊從哪裡來", 8.15, 3.85, 4.3, 0.45, { fontSize: 16, bold: true, color: C.text2 });
  label(s, "Matcha-TTS 用 MAS（Monotonic Alignment Search，單調對齊搜尋）自己估「符號 ↔ 音框」的對齊，時長預測器再學這些對齊", 8.15, 4.32, 4.35, 1.05, { fontSize: 13, valign: "top" });
  label(s, "只有 1 小時：聲學模型與對齊都從很少的資料學，對齊錯誤直接變成時長的訓練目標", 8.15, 5.38, 4.35, 0.85, { fontSize: 13, bold: true, color: C.accent1, valign: "top" });
  s.addNotes("像 Matcha-TTS 這類非自迴歸的語音合成，會先由時長預測器決定每個輸入符號佔幾個音框，解碼器只能照這個時間配置生成，所以時長預測錯了，後面很難修正。時長在客語特別重要：聲調靠母音上的音高曲線，母音多長決定曲線能展開多久；入聲字以不除阻的塞音 -b、-d、-g 結尾，母音通常較短。問題是，Matcha-TTS 訓練時用 MAS 讓模型自己找對齊，只有一小時資料時，對齊也學不穩，錯誤會直接變成時長預測器的訓練目標。");

  // ===== 4. 方法 =====
  pres.addSection({ title: "方法與實驗" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "方法與實驗" });
  s.addText("方法：XAD-TTS", { placeholder: "title" });
  s.addText("XAD：跨腔初始化（Cross-variety initialization）+ 對齊監督時長（Alignment-supervised Durations）", { placeholder: "lead" });
  // 流程圖(論文 Fig. 1)
  const r1 = 1.95, r2 = 3.55, r3 = 5.05, bw = 2.15, bh = 0.85;
  const cx = [0.6, 2.95, 5.3];
  box(s, "來源腔模型\n（47.2／48.0 h）", cx[0], r1, bw, bh, "fig source", { size: 13 });
  box(s, "MFA 強制對齊\n→ 音素時長標籤", cx[1], r1, bw, bh, "fig mfa", { size: 13 });
  box(s, "目標腔訓練資料\n（1 h 語音與文字）", cx[2], r1, bw, bh, "fig data", { size: 13 });
  box(s, "目標腔 Matcha-TTS + 加大的時長預測器", 0.6, r2, 6.85, 0.8, "fig model", { fill: C.text2, color: C.background1, bold: true, size: 15 });
  [["X 初始化", cx[0]], ["AD 時長監督", cx[1]], ["模型訓練", cx[2]]].forEach(([t, x], i) => {
    arrow(s, x + bw / 2, r1 + bh + 0.02, 0, r2 - r1 - bh - 0.06, `fig down ${i + 1}`, i < 2 ? C.accent1 : C.accent3);
    label(s, t, x + bw / 2 + 0.1, r1 + bh + 0.08, 1.4, 0.4, { fontSize: 12, bold: true, color: i < 2 ? C.accent1 : HEX.muted });
  });
  box(s, "測試文字", cx[0], r3, bw, 0.75, "fig text", { size: 14 });
  box(s, "合成語音", cx[1], r3, bw, 0.75, "fig speech", { size: 14 });
  box(s, "評估：時長、MCD、\n聲調、ASR", cx[2], r3, bw, 0.75, "fig eval", { size: 13 });
  arrow(s, cx[1] + bw / 2, r2 + 0.82, 0, r3 - r2 - 0.86, "fig synth down", C.accent3);
  arrow(s, cx[0] + bw + 0.02, r3 + 0.375, cx[1] - cx[0] - bw - 0.06, 0, "fig text to speech", C.accent3);
  arrow(s, cx[1] + bw + 0.02, r3 + 0.375, cx[2] - cx[1] - bw - 0.06, 0, "fig speech to eval", C.accent3);
  label(s, "合成時不需要 MFA；MFA 只用在訓練（時長標籤）與評估（量測）", 0.6, 5.95, 6.85, 0.4, { fontSize: 12, color: HEX.muted });
  const comp = [
    ["X", C.accent6, "跨腔初始化", "從另一腔的完整資料模型複製同名同形狀的參數；語者嵌入重新初始化，不凍結參數"],
    ["AD", C.accent2, "對齊監督時長", "MFA（Montreal Forced Aligner，蒙特婁強制對齊器）的音素時長取代 MAS 對齊"],
    ["DP", C.accent5, "加大時長預測器", "DP（Duration Predictor）：卷積核 3→5、通道 256→512，一次看到 9 個相鄰符號"],
  ];
  comp.forEach(([k, col, h, t], i) => {
    const y = 1.95 + i * 1.5;
    card(s, 7.8, y, 4.9, 1.35, `component card ${i + 1}`);
    chip(s, k, 8.0, y + 0.15, 0.75, col, `component chip ${i + 1}`);
    label(s, h, 8.9, y + 0.12, 3.6, 0.4, { fontSize: 16, bold: true, color: C.text2 });
    label(s, t, 8.0, y + 0.58, 4.5, 0.72, { fontSize: 12.5, valign: "top" });
  });
  s.addNotes("我們提出 XAD-TTS，是 Matcha-TTS 的一種訓練做法，結合兩種外部資源。第一是 X，跨腔初始化：目標模型不從零開始，而是從另一個腔調、用完整資料訓練的模型複製參數。第二是 AD，對齊監督時長：用 MFA 強制對齊器對同樣的 1 小時資料做對齊，得到的音素時長取代 MAS，來訓練時長預測器。另外把時長預測器的卷積核從 3 加大到 5、通道從 256 加到 512。這些成分過去都被分別用過，我們的貢獻是把它們結合在兩個相近的客語腔調上，並量測對音段時長的影響。合成時不需要 MFA，推論流程和原本的 Matcha-TTS 一樣。");

  // ===== 5. 實驗設定 =====
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "方法與實驗" });
  s.addText("實驗設定", { placeholder: "title" });
  s.addText("同樣資料、同樣步數、三個訓練種子，只改變要比較的成分", { placeholder: "lead" });
  s.addTable([
    [head("系統"), head("時長來源"), head("初始化"), head("時長預測器")],
    ["Base（原始 Matcha-TTS）", "MAS", "從零", "原尺寸"],
    ["+AD", "MFA", "從零", "原尺寸"],
    [{ text: "XAD（完整方法）", options: { bold: true, color: HEX.red } }, "MFA", "跨腔初始化", "加大"],
    ["完整資料 Base（參考）", "MAS", "從零", "原尺寸"],
  ], { x: 0.6, y: 1.9, w: 6.7, colW: [2.5, 1.2, 1.7, 1.3], fontSize: 13, rowH: 0.5, ...TABLE, align: "center", objectName: "systems table" });
  card(s, 0.6, 4.6, 6.7, 1.75, "training card");
  s.addText([
    { text: "1 h 訓練子集：男女語者各半；驗證與測試句不出現在同腔訓練", options: { bullet: true, breakLine: true } },
    { text: "Adam、學習率 10⁻⁴、batch 16，固定 40,000 步", options: { bullet: true, breakLine: true } },
    { text: "三個訓練種子（1234、123、2026）；每腔 100 句測試句", options: { bullet: true } },
  ], { x: 0.85, y: 4.75, w: 6.3, h: 1.45, isTextBox: true, margin: 0, fontSize: 13.5, color: C.text1, valign: "middle", paraSpaceAfter: 6 });
  const ev = [
    [fa.FaRulerHorizontal, C.accent1, "音段時長", "主要指標：合成語音再用同一個 MFA 對齊，母音核與真人相差 ±30 ms 內的比例"],
    [fa.FaWaveSquare, C.accent4, "MCD", "Mel-Cepstral Distortion，梅爾倒頻譜失真，越低越接近真人"],
    [fa.FaMusic, C.accent6, "客觀聲調分類", "只用真人語音訓練的分類器：F0（基頻）曲線、時長、相鄰音節"],
    [fa.FaComments, C.accent2, "ASR 檢查", "Automatic Speech Recognition，自動語音辨識：合成與真人的轉寫比較"],
  ];
  for (let i = 0; i < 4; i++) {
    const [Icon, col, h, t] = ev[i];
    const x = 7.6 + (i % 2) * 2.6, y = 1.9 + Math.floor(i / 2) * 2.25;
    card(s, x, y, 2.45, 2.1, `evaluation card ${i + 1}`);
    await iconCircle(s, Icon, x + 0.2, y + 0.2, 0.6, col, `evaluation ${i + 1}`);
    label(s, h, x + 0.9, y + 0.2, 1.45, 0.6, { fontSize: 13.5, bold: true, color: C.text2 });
    label(s, t, x + 0.2, y + 0.9, 2.1, 1.15, { fontSize: 11.5, valign: "top" });
  }
  note(s, "95％ CI（Confidence Interval，信賴區間）以測試句重抽 5,000 次；多個種子時每個種子用同一組重抽句子");
  s.addNotes("我們比較三個系統：Base 是原始的 Matcha-TTS；+AD 只把時長換成 MFA；XAD 是完整方法。另外用 48 小時和 47.2 小時的完整資料 Base 當參考。所有 1 小時系統都固定訓練 40,000 步、三個訓練種子。評估有四種：主要指標是音段時長，把合成語音再用同一個 MFA 對齊，看每個母音核和真人錄音差在 ±30 毫秒內的比例；另外有 MCD、客觀聲調分類，以及語音辨識檢查。");

  // ===== 6. 主結果:入聲時長 =====
  pres.addSection({ title: "結果" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "結果" });
  s.addText("結果一：入聲時長準確度", { placeholder: "title" });
  s.addText("只用 1 小時目標腔資料，XAD 的入聲時長準確度接近完整資料 Base", { placeholder: "lead" });
  s.addChart(pres.charts.BAR, [
    { name: "Base（1 h）", labels: ["四縣", "海陸"], values: [71.0, 69.4] },
    { name: "+AD（1 h）", labels: ["四縣", "海陸"], values: [77.0, 77.7] },
    { name: "XAD（1 h）", labels: ["四縣", "海陸"], values: [81.3, 82.2] },
    { name: "完整資料 Base", labels: ["四縣", "海陸"], values: [81.1, 83.0] },
  ], { x: 0.6, y: 1.85, w: 7.3, h: 4.6, chartColors: [COL.base, COL.ad, COL.xad, COL.full], valAxisMinVal: 60, valAxisMaxVal: 90, valAxisMajorUnit: 10,
       objectName: "checked accuracy chart", ...chartOpts("入聲母音時長與真人相差 ±30 ms 內的比例（％）") });
  card(s, 8.2, 1.85, 4.5, 4.6, "main stats card");
  stat(s, "+10.3／+12.8", "XAD 比 Base（百分點，四縣／海陸）\n95％ CI：6.9～13.9／9.1～16.5", 8.45, 2.0, 4.1, COL.xad, "gain stat");
  stat(s, "0.74／0.74", "入聲時長相關 ρ（Base 0.54／0.58，完整資料 0.77／0.80）", 8.45, 3.5, 4.1, C.accent4, "rho stat");
  stat(s, "+10.3／+11.0", "舒聲也進步（百分點）：不只入聲變準", 8.45, 5.0, 4.1, C.accent2, "unchecked stat");
  s.addNotes("這是主要結果。只把時長換成 MFA 的 +AD，入聲命中率就提高 6.0 和 8.3 個百分點；XAD 再多 4.3 和 4.5，四縣達到 81.3％、海陸 82.2％，和用 48 小時資料訓練的 Base 的 81.1％ 與 83.0％ 很接近。XAD 比 Base 多 10.3 和 12.8 個百分點，信賴區間都不含 0。入聲時長的相關係數也從 0.54、0.58 提高到 0.74，但仍低於完整資料模型。舒聲字也有相近的進步。不過要注意，XAD 還用了另一腔的來源模型，所以這不代表整個系統只用到 1 小時的客語語音。");

  // ===== 7. 頻譜與聲調 =====
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "結果" });
  s.addText("結果二：頻譜失真與聲調", { placeholder: "title" });
  s.addText("XAD 的 MCD 降幅是 +AD 的 2～3 倍，聲調分類準確率接近真人錄音", { placeholder: "lead" });
  s.addChart(pres.charts.BAR, [
    { name: "+AD（1 h）", labels: ["四縣", "海陸"], values: [-0.12, -0.10] },
    { name: "XAD（1 h）", labels: ["四縣", "海陸"], values: [-0.33, -0.24] },
  ], { x: 0.6, y: 1.85, w: 5.9, h: 4.55, chartColors: [COL.ad, COL.xad], valAxisMinVal: -0.4, valAxisMaxVal: 0, valAxisMajorUnit: 0.1,
       objectName: "mcd chart", ...chartOpts("與 Base 的 MCD 差（dB，越低越好）", { dataLabelFormatCode: "0.00", valAxisLabelFormatCode: "0.0" }) });
  s.addChart(pres.charts.BAR, [
    { name: "Base", labels: ["四縣", "海陸"], values: [64.3, 62.1] },
    { name: "+AD", labels: ["四縣", "海陸"], values: [69.0, 64.2] },
    { name: "XAD", labels: ["四縣", "海陸"], values: [73.0, 67.3] },
    { name: "真人錄音", labels: ["四縣", "海陸"], values: [71.5, 67.1] },
  ], { x: 6.8, y: 1.85, w: 5.9, h: 4.55, chartColors: [COL.base, COL.ad, COL.xad, COL.nat], valAxisMinVal: 50, valAxisMaxVal: 80, valAxisMajorUnit: 10,
       objectName: "tone chart", ...chartOpts("客觀聲調分類準確率（％）") });
  note(s, "XAD 比 Base：MCD −0.33／−0.24 dB（三個種子都下降）；聲調 +8.8／+5.3 個百分點。分類器也用到母音時長，部分提升可能來自時長變準");
  s.addNotes("左圖是和 Base 相比的 MCD 差，越低越好。+AD 降 0.12 和 0.10 dB，XAD 降 0.33 和 0.24 dB，是 +AD 的二到三倍，三個種子都下降。右圖是客觀聲調分類的準確率，XAD 比 Base 高 8.8 和 5.3 個百分點，接近分類器在真人錄音上的準確率。要說明兩點：分類器也用到母音時長，所以聲調的提升有一部分可能來自時長變準；準確率接近真人，也不代表合成的聲調比真人更自然。");

  // ===== 8. 成分分析 =====
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "結果" });
  s.addText("結果三：成分分析", { placeholder: "title" });
  s.addText("跨腔初始化與對齊監督時長互補；加大的時長預測器貢獻較小", { placeholder: "lead" });
  const sysL = ["Base", "X", "+AD", "AD+DP", "X+AD", "XAD"];
  s.addChart(pres.charts.BAR, [
    { name: "四縣", labels: sysL, values: [71.0, 76.1, 77.0, 79.4, 79.4, 81.3] },
    { name: "海陸", labels: sysL, values: [69.4, 78.1, 77.7, 74.7, 80.5, 82.2] },
  ], { x: 0.6, y: 1.85, w: 7.4, h: 4.6, chartColors: [COL.sixian, COL.hailu], valAxisMinVal: 60, valAxisMaxVal: 90, valAxisMajorUnit: 10,
       objectName: "ablation chart", ...chartOpts("入聲母音 ±30 ms 命中率（％，三個種子平均）", { barGapWidthPct: 45 }) });
  const finds = [
    ["單獨有效", "X：+5.1／+8.7；+AD：+6.0／+8.3 個百分點（四縣／海陸）"],
    ["互補", "X+AD 比 +AD 多 2.4／2.8，比 X 多 3.3／2.4，信賴區間都不含 0"],
    ["分工", "MCD 與聲調主要來自 X（−0.31／−0.25 dB）；時長主要來自 AD"],
    ["加大預測器", "有初始化：+2.0／+1.7\n沒有初始化：+2.4／−3.0（不一致）"],
  ];
  finds.forEach(([h, t], i) => {
    const y = 1.85 + i * 1.17;
    card(s, 8.3, y, 4.4, 1.05, `finding card ${i + 1}`);
    label(s, h, 8.5, y + 0.08, 4.0, 0.38, { fontSize: 15, bold: true, color: C.text2 });
    label(s, t, 8.5, y + 0.46, 4.0, 0.55, { fontSize: 12.5, valign: "top" });
  });
  s.addNotes("為了看每個成分的貢獻，我們另外訓練了只做初始化的 X，以及加大預測器但沒有初始化的 AD+DP。X 和 +AD 單獨都有效。兩者互補：X+AD 比只有 +AD 多 2.4 和 2.8 個百分點，比只有 X 多 3.3 和 2.4，信賴區間都不含 0。頻譜和聲調的進步主要來自初始化，時長則主要來自對齊監督。加大的時長預測器貢獻較小，而且只有在有初始化時才穩定有幫助；沒有初始化時，四縣變好、海陸變差。");

  // ===== 9. 資料量 =====
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "結果" });
  s.addText("結果四：資料量的影響", { placeholder: "title" });
  s.addText("資料越少，XAD 的幫助越大；10 小時時差距縮小", { placeholder: "lead" });
  const sizeChart = (name, vals, x, full) => s.addChart(pres.charts.BAR, [
    { name: "Base", labels: ["1 h", "10 h"], values: vals[0] },
    { name: "+AD", labels: ["1 h", "10 h"], values: vals[1] },
    { name: "XAD", labels: ["1 h", "10 h"], values: vals[2] },
  ], { x, y: 1.85, w: 5.9, h: 4.3, chartColors: [COL.base, COL.ad, COL.xad], valAxisMinVal: 60, valAxisMaxVal: 90, valAxisMajorUnit: 10,
       objectName: `${name} size chart`, ...chartOpts(`${name}（完整資料 Base：${full}）`) });
  sizeChart("四縣", [[71.0, 78.8], [77.0, 79.4], [81.3, 80.8]], 0.6, "81.1");
  sizeChart("海陸", [[69.4, 78.1], [77.7, 81.0], [82.2, 81.6]], 6.8, "83.0");
  note(s, "10 h：XAD 比 Base 多 2.0／3.5 個百分點，MCD 降 0.24／0.16 dB；+AD 的 MCD 不再下降（+0.04／+0.03 dB）。1 h 與完整資料的 95％ CI 約 ±4 個百分點");
  s.addNotes("這張圖比較 1 小時和 10 小時的目標腔資料。資料越少，XAD 相對 Base 的幫助越大：1 小時時多 10 到 13 個百分點，10 小時時只多 2.0 和 3.5。10 小時時 XAD 仍然讓 MCD 下降 0.24 和 0.16 dB，但只有 +AD 時 MCD 已經不再下降。所以這個方法最適合資料極少的情況。");

  // ===== 10. ASR 檢查 =====
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "結果" });
  s.addText("結果五：語音辨識檢查", { placeholder: "title" });
  s.addText("整體字元錯誤率相近，但入聲韻尾與聲調記號更接近真人", { placeholder: "lead" });
  s.addTable([
    [head("系統"), head("CER（％）↓"), head("入聲保留（％）↑"), head("入聲差距 ↑"), head("聲調記號（％）↑")],
    ["Base（1 h）", "22.2", "77.8", "−4.1", "73.9"],
    ["+AD（1 h）", "21.8", "81.5", "−1.5", "76.7"],
    [{ text: "XAD（1 h）", options: { bold: true, color: HEX.red } }, "21.7", { text: "82.6", options: { bold: true } }, { text: "−0.5", options: { bold: true } }, "77.1"],
    ["完整資料 Base", "19.6", "80.1", "−3.7", "77.2"],
    [{ text: "Copy-synthesis（參考）", options: { color: HEX.muted } }, "9.8", "89.4", "+0.2", "88.9"],
  ], { x: 0.6, y: 1.9, w: 7.3, colW: [2.3, 1.15, 1.35, 1.2, 1.3], fontSize: 13, rowH: 0.6, ...TABLE, align: "center", objectName: "asr table" });
  label(s, "CER：Character Error Rate，字元錯誤率（合成 vs 同句真人的辨識結果）；入聲差距 = 入聲字與其他字的相似度差；Copy-synthesis：真人梅爾頻譜直接過同一個聲碼器", 0.6, 5.65, 7.3, 0.75, { fontSize: 11.5, color: HEX.muted, valign: "top" });
  label(s, "XAD 與 Base 的差（百分點，95％ CI）", 8.2, 1.85, 4.5, 0.4, { fontSize: 14, bold: true, color: C.text2 });
  forest(s, [
    { label: "CER", v: -0.5, ci: [-2.7, 1.9], text: "−0.5（不顯著）", color: COL.base },
    { label: "入聲保留", v: 4.8, ci: [1.6, 8.0], text: "+4.8", color: COL.xad, bold: true },
    { label: "入聲差距", v: 3.6, ci: [1.2, 6.0], text: "+3.6", color: COL.xad, bold: true },
    { label: "聲調記號", v: 3.2, ci: [1.9, 4.4], text: "+3.2", color: COL.xad, bold: true },
  ], { x: 8.2, y: 2.35, w: 4.5, rowH: 0.72, lo: -5, hi: 10, step: 5, labelW: 1.2, valueW: 1.35, name: "asr forest" });
  label(s, "只有 +AD 就縮小入聲差距（+2.6），完整資料 Base 沒有（+0.4）：改善與對齊時長有關，不只是資料量", 8.2, 5.65, 4.5, 0.8, { fontSize: 12, valign: "top" });
  note(s, "Omnilingual ASR（1B，設為客語）；兩腔合併 180 句");
  s.addNotes("最後一個評估不依賴 MFA：用 Omnilingual ASR 分別轉寫真人錄音和合成語音，比較兩者的辨識結果。整體字元錯誤率，XAD 和 Base 差不多，差 −0.5，不顯著。但入聲韻尾保留率多了 4.8 個百分點，入聲字相對其他字的劣勢從 −4.1 縮小到 −0.5，聲調記號一致率多 3.2 個百分點。只加 +AD 就能縮小入聲劣勢，但完整資料的 Base 沒有，這表示改善和對齊時長有關，不只是資料量。");

  // ===== 11. 穩健性與限制 =====
  pres.addSection({ title: "討論與結論" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "討論與結論" });
  s.addText("補充檢查與限制", { placeholder: "title" });
  s.addText("換掉評估用的對齊器、排除重疊文本，結論不變；但還沒有做聽測", { placeholder: "lead" });
  label(s, "XAD 比 Base 的入聲命中率差（百分點，95％ CI）", 0.6, 1.85, 6.4, 0.4, { fontSize: 14, bold: true, color: C.text2 });
  forest(s, [
    { label: "四縣 主結果", v: 10.3, ci: [6.9, 13.9], text: "+10.3", color: COL.sixian },
    { label: "四縣 重新對齊", v: 10.0, ci: [6.6, 13.5], text: "+10.0", color: COL.sixian, bold: true },
    { label: "海陸 主結果", v: 12.8, ci: [9.1, 16.5], text: "+12.8", color: COL.hailu },
    { label: "海陸 重新對齊", v: 11.3, ci: [7.6, 15.1], text: "+11.3", color: COL.hailu, bold: true },
  ], { x: 0.6, y: 2.35, w: 6.4, rowH: 0.6, lo: 0, hi: 20, step: 5, labelW: 1.9, valueW: 1.0, name: "robust forest" });
  label(s, "重新對齊：改用「只在訓練資料上訓練」的 MFA 重新量測真人與合成語音（真人母音時長平均只變 5.8／5.3 ms，r = 0.98／0.99）", 0.6, 5.0, 6.4, 0.75, { fontSize: 12, valign: "top" });
  label(s, "排除與另一腔訓練文本重疊的測試句：差異變化 ≤ 0.2 個百分點；±20 與 ±50 ms 的系統排名相同", 0.6, 5.75, 6.4, 0.65, { fontSize: 12, valign: "top" });
  card(s, 7.3, 1.85, 5.4, 4.55, "limitations card");
  await iconCircle(s, fa.FaInfo, 7.55, 2.05, 0.65, C.accent5, "limitations");
  label(s, "限制", 8.35, 2.05, 3.0, 0.65, { fontSize: 18, bold: true, color: C.text2 });
  s.addText([
    { text: "MFA 用了該腔全部錄音訓練，比 TTS 的 1 h 多", options: { bullet: true, breakLine: true } },
    { text: "完整資料 Base 只有一個訓練種子", options: { bullet: true, breakLine: true } },
    { text: "ASR 與聲調分類器不完美（真人錄音的聲調準確率 71.5％／67.1％）", options: { bullet: true, breakLine: true } },
    { text: "尚未做聽測：還不知道聽者能否察覺入聲時長的改善，或覺得更自然", options: { bullet: true, bold: true, color: HEX.red } },
  ], { x: 7.55, y: 2.85, w: 4.95, h: 2.4, isTextBox: true, margin: 0, fontSize: 13.5, color: C.text1, valign: "top", paraSpaceAfter: 8 });
  label(s, "負面結果：推論時縮放母音、提高 dropout、預訓練時長預測器、重播來源資料、三種子時長平均，都沒有穩定優於 XAD", 7.55, 5.35, 4.95, 0.9, { fontSize: 11.5, color: HEX.muted, valign: "top" });
  s.addNotes("我們做了幾項補充檢查。因為 MFA 同時用來產生訓練時長和評估，我們改用只在訓練資料上訓練的 MFA 重新量測，XAD 比 Base 的差距是 10.0 和 11.3 個百分點，和主結果幾乎一樣。排除和另一腔訓練文本重疊的測試句，差異也只變 0.2 個百分點以內。限制方面：MFA 用了該腔全部錄音訓練，比 TTS 的 1 小時多；完整資料 Base 只有一個種子；ASR 和聲調分類器都不完美；最重要的是，我們還沒有做聽測，所以還不知道聽者能不能察覺入聲時長的改善。另外，我們也試了幾種加法，都沒有穩定優於 XAD。");

  // ===== 12. 結論 =====
  s = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: "討論與結論" });
  s.addText("結論", { placeholder: "title" });
  const concl = [
    ["1", "接近完整資料", "只用 1 小時目標腔語音，入聲時長命中率提高 10.3／12.8 個百分點，接近完整資料 Base"],
    ["2", "兩個成分互補", "跨腔初始化主要改善頻譜與聲調，對齊監督時長主要改善時長；兩者合用最好"],
    ["3", "獨立檢查一致", "語音辨識顯示入聲韻尾與聲調記號更接近真人；換對齊器、排除重疊文本後結論不變"],
  ];
  concl.forEach(([n, h, t], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.5, 3.85, 2.0, `conclusion card ${i + 1}`, C.background1);
    chip(s, n, x + 0.25, 1.75, 0.5, C.accent1, `conclusion chip ${i + 1}`);
    label(s, h, x + 0.9, 1.72, 2.8, 0.42, { fontSize: 17, bold: true, color: C.text2 });
    label(s, t, x + 0.25, 2.3, 3.35, 1.1, { fontSize: 15, valign: "top" });
  });
  label(s, "未來工作", 0.6, 4.0, 3.0, 0.45, { fontSize: 17, bold: true, color: C.background1 });
  label(s, "聽測｜只用 1 小時目標腔資料訓練對齊器｜應用到大埔、饒平、詔安等錄音更少的腔調", 0.6, 4.5, 12.1, 0.5, { fontSize: 16, color: C.background2 });
  label(s, "謝謝聆聽，歡迎提問", 0.6, 5.55, 12.1, 0.6, { fontSize: 22, bold: true, color: C.background1 });
  s.addNotes("總結三點。第一，只用 1 小時目標腔語音，XAD-TTS 讓入聲時長命中率提高 10.3 和 12.8 個百分點，接近完整資料的 Base。第二，兩個成分互補：跨腔初始化主要改善頻譜和聲調，對齊監督時長主要改善時長。第三，語音辨識這個獨立檢查也得到一致的結果。未來我們會做聽測、只用 1 小時資料訓練對齊器，並應用到大埔、饒平、詔安等錄音更少的腔調。謝謝大家，歡迎提問。");

  // ===== 13. 備用:問答用 =====
  pres.addSection({ title: "備用" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "備用" });
  s.addText("備用：對齊器也只用 1 小時資料", { placeholder: "title" });
  s.addText("投稿後補充實驗（論文未收錄）：MFA 也只用同一份 1 小時資料訓練，XAD＊ 仍明顯優於 Base", { placeholder: "lead" });
  s.addChart(pres.charts.BAR, [
    { name: "Base（1 h）", labels: ["四縣", "海陸"], values: [71.0, 69.4] },
    { name: "XAD＊（MFA 也只用 1 h）", labels: ["四縣", "海陸"], values: [79.1, 82.4] },
    { name: "XAD（論文）", labels: ["四縣", "海陸"], values: [81.3, 82.2] },
    { name: "完整資料 Base", labels: ["四縣", "海陸"], values: [81.1, 83.0] },
  ], { x: 0.6, y: 1.85, w: 7.6, h: 4.55, chartColors: [COL.base, COL.xad_nodp, COL.xad, COL.full], valAxisMinVal: 60, valAxisMaxVal: 90, valAxisMajorUnit: 10,
       objectName: "x4 chart", ...chartOpts("入聲母音 ±30 ms 命中率（％，三個種子）") });
  card(s, 8.5, 1.85, 4.2, 4.55, "x4 card");
  stat(s, "+8.0／+13.0", "XAD＊ 比 Base（百分點，四縣／海陸）", 8.75, 2.05, 3.8, COL.xad, "x4 gain");
  stat(s, "−2.3／+0.2", "XAD＊ 比 XAD：四縣略低，海陸相同\n（四縣 95％ CI：−4.3～−0.3）", 8.75, 3.55, 3.8, COL.xad_nodp, "x4 vs xad");
  label(s, "回應「MFA 用了更多目標腔語音」這個限制：就算對齊器也只用 1 小時，大部分的改善仍然保留", 8.75, 5.05, 3.75, 1.2, { fontSize: 13, valign: "top" });
  s.addNotes("這頁是問答備用。如果被問到 MFA 用了比 1 小時更多的目標腔語音，可以用這頁回答：投稿之後，我們讓 MFA 也只用同一份 1 小時資料訓練，叫做 XAD＊。XAD＊ 比 Base 仍然多 8.0 和 13.0 個百分點；和論文的 XAD 比，四縣低 2.3 個百分點，海陸幾乎一樣。所以就算對齊器也只用 1 小時，大部分的改善都還在。");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})().catch((e) => { console.error(e); process.exit(1); });
