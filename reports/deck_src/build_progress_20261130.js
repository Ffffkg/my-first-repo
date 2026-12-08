// 研究進度報告(2026 年 11 月 30 日):VITS 診斷(V3)、第三種架構 Raon-OpenTTS、ICEIC 準備。
// 樣式沿用 build_progress_202611.js;標點全形、不用斜體、每頁有頁碼、縮寫第一次出現時寫出全名。
//   NODE_PATH=<pptxgenjs 所在的 node_modules> node build_progress_20261123.js out.pptx
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require(process.env.APPLY_THEME || "/root/.claude/skills/synced/9c2c4fb7-9911-4e7c-a212-1bd5071b37ce_e3c3c317-72b7-40a6-8ca4-a5e39d1971db/pptx/scripts/apply_theme.js");

const OUT = process.argv[2] || "progress_20261130.pptx";
const FONT = "Microsoft JhengHei";
const THEME = {
  name: "Hakka TTS Progress",
  headFontFace: FONT,
  bodyFontFace: FONT,
  colors: {
    dk1: "1B2333", lt1: "FFFFFF", dk2: "1F2A44", lt2: "F2F4F7",
    accent1: "B5262C", accent2: "3A7D44", accent3: "8C96A3",
    accent4: "4E6A9E", accent5: "C98A1B", accent6: "6B4C8A",
    hlink: "4E6A9E", folHlink: "6B4C8A",
  },
};
const HEX = { sixian: "4E6A9E", hailu: "3A7D44", matcha: "4E6A9E", vits: "C98A1B", ok: "3A7D44", run: "C98A1B", plan: "8C96A3",
              red: "B5262C", text: "1B2333", muted: "5A6372", grid: "E3E6EB", navy: "1F2A44" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "研究進度報告 2026-11-30";
pres.author = "Chien-Chih Fang";
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };
const C = pres.SchemeColor;
const NUM = { x: 12.2, y: 7.02, w: 0.5, h: 0.3, fontSize: 11, align: "right" };

// ---------- 版面 ----------
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.6, w: 11.7, h: 1.5, fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.3, w: 11.7, h: 1.0, fontSize: 20, color: C.background2, valign: "top", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "meta", type: "body", x: 0.8, y: 5.2, w: 11.7, h: 1.5, fontSize: 14, color: C.accent3, valign: "top", margin: 0 }, text: "" } },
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
    { text: { text: "客語語音合成進度報告｜2026 年 11 月 30 日", options: { x: 0.6, y: 7.02, w: 6, h: 0.3, fontSize: 11, color: C.accent3, margin: 0 } } },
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
function label(slide, text, x, y, w, h, opts = {}) {
  slide.addText(text, { x, y, w, h, isTextBox: true, margin: 0, fontSize: 14, color: C.text1, valign: "middle", ...opts });
}
function arrow(slide, x, y, w, h, name, color = C.text2) {
  slide.addShape(pres.shapes.LINE, { x, y, w, h, line: { color, width: 2, endArrowType: "triangle" }, objectName: name });
}
function chip(slide, text, x, y, w, color, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.32, rectRadius: 0.08, fill: { color }, line: { color }, objectName: name });
  label(slide, text, x, y, w, 0.32, { fontSize: 12, bold: true, color: C.background1, align: "center" });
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
    barGapWidthPct: 55, ...extra,
  };
}
function note2(slide, text) {
  label(slide, text, 0.6, 6.45, 12.1, 0.45, { fontSize: 10, color: HEX.muted, valign: "top" });
}
// 森林圖:每列一個點與 95% 信賴區間(用圖形畫,PowerPoint 長條圖沒有可用的誤差線)
function forest(slide, rows, { x, y, w, rowH, lo, hi, labelW, valueW, name, step = 5 }) {
  const px = x + labelW, pw = w - labelW - valueW;
  const sx = (v) => px + ((v - lo) / (hi - lo)) * pw;
  const h = rows.length * rowH;
  for (let t = Math.ceil(lo / step) * step; t <= hi; t += step) {
    slide.addShape(pres.shapes.LINE, { x: sx(t), y, w: 0, h, line: { color: t === 0 ? HEX.muted : HEX.grid, width: t === 0 ? 1.25 : 0.75, dashType: t === 0 ? "dash" : "solid" }, objectName: `${name} grid ${t}` });
    label(slide, (t > 0 ? "+" : t < 0 ? "−" : "") + Math.abs(t), sx(t) - 0.3, y + h + 0.05, 0.6, 0.28, { fontSize: 11, color: HEX.muted, align: "center" });
  }
  rows.forEach((r, i) => {
    const cy = y + (i + 0.5) * rowH;
    label(slide, r.label, x, cy - rowH / 2, labelW - 0.1, rowH, { fontSize: 13, bold: !!r.bold, color: r.color });
    if (r.ci) {
      slide.addShape(pres.shapes.LINE, { x: sx(r.ci[0]), y: cy, w: sx(r.ci[1]) - sx(r.ci[0]), h: 0, line: { color: r.color, width: 2.5 }, objectName: `${name} ci ${i + 1}` });
    }
    const d = 0.17;
    slide.addShape(pres.shapes.OVAL, { x: sx(r.v) - d / 2, y: cy - d / 2, w: d, h: d, fill: { color: r.color }, line: { color: r.color }, objectName: `${name} point ${i + 1}` });
    label(slide, r.text, px + pw + 0.1, cy - rowH / 2, valueW - 0.1, rowH, { fontSize: 12, color: HEX.text, bold: !!r.bold });
  });
}

(async () => {
  let s;
  const SYS = { base: "8C96A3", xad: "B5262C", vits: "C98A1B", vxad: "E0B25C", raon: "6B4C8A", raonO: "A58FC0" };

  // ===== 1. 封面 =====
  pres.addSection({ title: "封面" });
  s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "封面" });
  s.addText("研究進度報告", { placeholder: "title" });
  s.addText("VITS 為什麼比較差、第三種架構 Raon-OpenTTS、ICEIC 準備", { placeholder: "body" });
  s.addText([
    { text: "Chien-Chih Fang｜中原大學 智慧運算與大數據碩士學位學程", options: { breakLine: true } },
    { text: "報告期間：2026 年 11 月 23 日至 11 月 30 日" },
  ], { placeholder: "meta" });
  s.addNotes("這週有三件事：第一，深入分析 VITS 為什麼比 Matcha-TTS 差，以及 VITS 在海陸加上 MFA 時長反而變差的原因；第二，依老師的要求加入第三種架構 Raon-OpenTTS，完成三種架構的比較；第三，ICEIC 論文的修改與會議簡報。");

  // ===== 2. VITS 為什麼比較差 =====
  pres.addSection({ title: "VITS 診斷" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "VITS 診斷" });
  s.addText("VITS 為什麼比 Matcha-TTS 差", { placeholder: "title" });
  s.addText("同樣是 XAD：時長預測與發音忠實度各輸一點，累加後入聲命中率少 7～8 點", { placeholder: "lead" });
  s.addChart(pres.charts.BAR, [
    { name: "Matcha-TTS XAD", labels: ["四縣", "海陸"], values: [81.3, 82.2] },
    { name: "VITS XAD", labels: ["四縣", "海陸"], values: [74.8, 73.8] },
  ], { x: 0.6, y: 1.8, w: 5.2, h: 4.5, barDir: "col", chartColors: [HEX.matcha, HEX.vits], valAxisMinVal: 60, valAxisMaxVal: 90,
       ...chartOpts("入聲命中率（％，三個種子）"), objectName: "arch hit chart" });
  label(s, "把入聲命中率拆成兩步（測試集入聲母音，三個種子平均）", 6.1, 1.8, 6.6, 0.4, { fontSize: 13, bold: true, color: C.text2 });
  s.addTable([
    [head("步驟"), head("指標"), head("四縣 Matcha → VITS"), head("海陸 Matcha → VITS")],
    [{ text: "① 時長預測", options: { bold: true } }, "預測誤差（ms）", "20.3 → 22.1", "22.2 → 25.9"],
    ["", "預測 ρ", "0.688 → 0.648", "0.727 → 0.685"],
    [{ text: "② 照預測發音", options: { bold: true } }, "波形與預測相差（ms）", "7.5 → 10.1", "5.8 → 8.3"],
    ["", "波形與預測 r", { text: "0.917 → 0.868", options: { bold: true, color: HEX.red } }, "0.985 → 0.965"],
  ], { x: 6.1, y: 2.25, w: 6.6, colW: [1.5, 1.9, 1.6, 1.6], fontSize: 12, rowH: 0.48, ...TABLE, align: "center", objectName: "v3a table" });
  card(s, 6.1, 4.85, 6.6, 1.45, "v3a takeaway");
  s.addText([
    { text: "① VITS 的編碼器含的時長資訊可能較少（推測）", options: { bullet: true, breakLine: true } },
    { text: "② VITS 直接生成波形，比「頻譜 + 固定聲碼器」較不照預測的時長發音", options: { bullet: true, breakLine: true } },
    { text: "VITS 也沒有預訓練好的聲碼器，音質（MCD）較差", options: { bullet: true } },
  ], { x: 6.3, y: 4.92, w: 6.25, h: 1.3, isTextBox: true, margin: 0, fontSize: 12.5, color: C.text1, valign: "middle", paraSpaceAfter: 4 });
  note2(s, "ρ：Pearson 相關係數；r：同一批音節「波形量到的母音長度」與「模型自己預測的長度」的相關；MCD：梅爾倒頻譜失真（Mel-Cepstral Distortion）");
  s.addNotes("把入聲命中率拆成兩步：第一步是時長預測器預測得準不準，第二步是聲學部分有沒有照著預測的時長發音。VITS 在兩步都輸一點：預測誤差多 2 到 4 毫秒，波形和預測相差多 2 到 3 毫秒，相關也較低。兩步加起來，入聲命中率就少了 7 到 8 點。沒有單一的主因。");

  // ===== 3. VITS 海陸 +AD =====
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "VITS 診斷" });
  s.addText("VITS 海陸加上 MFA 時長為什麼變差", { placeholder: "title" });
  s.addText("原本的假設「VITS 和 MFA 衝突」不成立：是 VITS Base 在海陸本來就特別好", { placeholder: "lead" });
  s.addChart(pres.charts.BAR, [
    { name: "Matcha-TTS Base", labels: ["四縣", "海陸"], values: [71.0, 69.4] },
    { name: "VITS Base", labels: ["四縣", "海陸"], values: [68.3, 75.3] },
    { name: "VITS +AD", labels: ["四縣", "海陸"], values: [70.6, 67.6] },
  ], { x: 0.6, y: 1.8, w: 6.0, h: 4.5, barDir: "col", chartColors: [HEX.matcha, HEX.vits, SYS.vxad], valAxisMinVal: 60, valAxisMaxVal: 80, valAxisMajorUnit: 5,
       ...chartOpts("入聲命中率（％，三個種子）"), objectName: "vits ad chart" });
  label(s, "模型自己找的對齊（MAS）和 MFA 的一致程度", 6.9, 1.8, 5.8, 0.4, { fontSize: 13, bold: true, color: C.text2 });
  s.addTable([
    [head("Base 模型"), head("四縣 ρ"), head("海陸 ρ")],
    ["Matcha-TTS", "0.532", "0.614"],
    ["VITS", "0.628", { text: "0.709（最一致）", options: { bold: true, color: HEX.ok } }],
  ], { x: 6.9, y: 2.25, w: 5.8, colW: [2.2, 1.6, 2.0], fontSize: 12.5, rowH: 0.45, ...TABLE, align: "center", objectName: "v3b table" });
  card(s, 6.9, 3.85, 5.8, 2.45, "v3b takeaway");
  s.addText([
    { text: "VITS 在海陸自己找的時長，反而最接近 MFA", options: { bullet: true, breakLine: true } },
    { text: "VITS +AD 在兩腔差不多（波形 ρ 0.57～0.60）；差在 VITS Base 海陸特別強（ρ 0.641）", options: { bullet: true, breakLine: true } },
    { text: "MAS 把約 49％ 的音框分給 blank，MFA 只有 13～15％：+AD 不只換標籤，也換了時長切法", options: { bullet: true, breakLine: true } },
    { text: "海陸 +AD 只少 2 句訓練資料，不是資料問題", options: { bullet: true } },
  ], { x: 7.1, y: 3.95, w: 5.45, h: 2.25, isTextBox: true, margin: 0, fontSize: 12.5, color: C.text1, valign: "middle", paraSpaceAfter: 4 });
  note2(s, "MAS：Monotonic Alignment Search，單調對齊搜尋；MFA：Montreal Forced Aligner，蒙特婁強制對齊器；blank：Matcha-TTS 插在符號之間的空白符號");
  s.addNotes("原本以為 VITS 在海陸和 MFA 的時長切法衝突，所以加上 MFA 時長會變差。但比對發現，VITS 在海陸自己找出的對齊，反而是四組裡最接近 MFA 的，所以這個假設不成立。真正的原因是 VITS Base 在海陸本來就特別好，命中率 75.3，比 Matcha Base 還高；換成 MFA 時長後，就降到和四縣 +AD 差不多的水準。另外，MAS 和 MFA 分給 blank 的音框比例差很多，所以加上 AD 也改變了整個時長的切法。為什麼 VITS Base 在海陸特別好，目前還沒有直接證據。");

  // ===== 4. 第三種架構 =====
  pres.addSection({ title: "第三種架構" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "第三種架構" });
  s.addText("第三種架構：Raon-OpenTTS", { placeholder: "title" });
  s.addText("DiTTo-TTS 沒有公開程式碼；改用同一團隊（KRAFTON）開源、同樣沒有時長預測器的 Raon-OpenTTS", { placeholder: "lead" });
  s.addTable([
    [head(""), head("Matcha-TTS"), head("VITS"), head("Raon-OpenTTS")],
    [{ text: "生成方式", options: { bold: true } }, "流匹配 + 聲碼器", "端到端生成波形", "擴散 Transformer（DiT）"],
    [{ text: "時長", options: { bold: true } }, "時長預測器", "時長預測器", { text: "沒有，只給整句總長", options: { bold: true, color: HEX.red } }],
    [{ text: "參數量", options: { bold: true } }, "2,090～2,240 萬", "—", "3.36 億"],
    [{ text: "訓練", options: { bold: true } }, "1 h 從頭訓練", "1 h 從頭訓練", "51 萬小時英文預訓練 → 1 h 微調"],
    [{ text: "取樣率", options: { bold: true } }, "22.05 kHz", "22.05 kHz", "16 kHz"],
  ], { x: 0.6, y: 1.85, w: 7.2, colW: [1.2, 1.85, 1.85, 2.3], fontSize: 12.5, rowH: 0.62, ...TABLE, align: "center", objectName: "arch table" });
  const setup = [
    [fa.FaBalanceScale, C.accent4, "公平比較", "同一份 1 h 訓練清單、三個種子、同一批測試句、同一套 MFA 量測"],
    [fa.FaUserAlt, C.accent2, "語者", "沒有語者編號：用同一位語者的一句訓練句當聲音提示"],
    [fa.FaRulerHorizontal, C.accent1, "整句總長", "依語者語速估（主要結果）；另外給真人總長當診斷"],
    [fa.FaFont, C.accent6, "文字", "客語拼音的字母與數字，沿用英文預訓練的字元嵌入"],
  ];
  for (let i = 0; i < 4; i++) {
    const [Icon, col, h, t] = setup[i];
    const y = 1.85 + i * 1.12;
    card(s, 8.1, y, 4.6, 1.0, `setup card ${i + 1}`);
    await iconCircle(s, Icon, 8.25, y + 0.2, 0.6, col, `setup ${i + 1}`);
    label(s, h, 9.0, y + 0.06, 3.6, 0.38, { fontSize: 14, bold: true, color: C.text2 });
    label(s, t, 9.0, y + 0.44, 3.6, 0.52, { fontSize: 11.5, valign: "top" });
  }
  note2(s, "DiT：Diffusion Transformer；官方詞表比權重多 4 個字元，已確認客語拼音用到的字元（英數）編號一致，並用英文合成聽覺檢查");
  s.addNotes("老師要求加入第三種架構做比較。原本考慮 DiTTo-TTS，但它沒有公開程式碼和權重，所以改用同一個團隊 KRAFTON 後來完整開源的 Raon-OpenTTS。它和 DiTTo-TTS 一樣是擴散 Transformer，沒有逐音素的時長預測器，只給整句總長，每個音多長由模型自己決定。因為 1 小時資料從頭訓練學不起來，所以從官方的英文預訓練權重微調。其他條件都和前兩種架構相同。語者用同一位語者的一句訓練句當聲音提示；整句總長依語速估，另外也給真人長度當診斷。");

  // ===== 5. Raon 訓練步數 =====
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "第三種架構" });
  s.addText("Raon-OpenTTS：延長訓練到 4 萬步", { placeholder: "title" });
  s.addText("驗證集在 3～4 萬步趨於平穩；給真人整句總長幾乎沒有幫助", { placeholder: "lead" });
  const steps = ["5k", "10k", "20k", "30k", "40k"];
  s.addChart(pres.charts.LINE, [
    { name: "四縣", labels: steps, values: [62.1, 64.6, 68.9, 69.2, 69.8] },
    { name: "海陸", labels: steps, values: [52.4, 57.4, 59.4, 62.4, 61.8] },
  ], { x: 0.6, y: 1.8, w: 5.9, h: 4.5, chartColors: [HEX.sixian, HEX.hailu], valAxisMinVal: 45, valAxisMaxVal: 75, lineSize: 2.5, lineDataSymbolSize: 7,
       ...chartOpts("驗證集全部母音命中率（％，三個種子平均）", { dataLabelPosition: "t" }), objectName: "val curve chart" });
  s.addChart(pres.charts.BAR, [
    { name: "2 萬步", labels: ["四縣", "海陸"], values: [73.1, 72.8] },
    { name: "4 萬步", labels: ["四縣", "海陸"], values: [75.0, 77.1] },
    { name: "4 萬步，給真人總長", labels: ["四縣", "海陸"], values: [74.8, 77.5] },
  ], { x: 6.8, y: 1.8, w: 5.9, h: 4.5, barDir: "col", chartColors: [SYS.raonO, SYS.raon, HEX.navy], valAxisMinVal: 60, valAxisMaxVal: 85,
       ...chartOpts("測試集入聲命中率（％）"), objectName: "raon test chart" });
  note2(s, "每個種子在驗證集上選步數（3 萬或 4 萬步）；語速估的整句總長平均差 8.5％／11.2％；給對總長入聲仍不準 → 誤差在模型內部的時間分配（與 S1 一致）");
  s.addNotes("2 萬步時驗證集曲線還在上升，所以延長到 4 萬步。左圖是驗證集曲線，3 萬到 4 萬步之間只差一兩點，已經接近平穩，再延長也不會差太多。右圖是測試集，4 萬步比 2 萬步多 2 到 4 點。給真人的整句總長幾乎沒有幫助，代表就算總長對了，模型內部怎麼把時間分給每個音仍然不準，這和上週 S1 的發現一致。");

  // ===== 6. 三種架構比較 =====
  pres.addSection({ title: "三種架構比較" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "三種架構比較" });
  s.addText("三種架構比較：時長與音質", { placeholder: "title" });
  s.addText("Matcha-TTS + XAD 的入聲時長與音質都最好；大型預訓練模型沒有贏過 XAD", { placeholder: "lead" });
  const sys5 = ["Matcha Base", "Matcha XAD", "VITS Base", "VITS XAD", "Raon"];
  s.addChart(pres.charts.BAR, [
    { name: "四縣", labels: sys5, values: [71.0, 81.3, 68.3, 74.8, 75.0] },
    { name: "海陸", labels: sys5, values: [69.4, 82.2, 75.3, 73.8, 77.1] },
  ], { x: 0.6, y: 1.8, w: 6.6, h: 4.5, barDir: "col", chartColors: [HEX.sixian, HEX.hailu], valAxisMinVal: 60, valAxisMaxVal: 90,
       ...chartOpts("入聲命中率（％，三個種子）", { barGapWidthPct: 45 }), objectName: "three arch hit chart" });
  const sys4 = ["Matcha XAD", "VITS Base", "VITS XAD", "Raon"];
  s.addChart(pres.charts.BAR, [
    { name: "四縣", labels: sys4, values: [-0.33, 0.04, 0.11, 0.66] },
    { name: "海陸", labels: sys4, values: [-0.25, 0.03, -0.03, 0.67] },
  ], { x: 7.5, y: 1.8, w: 5.2, h: 4.5, barDir: "col", chartColors: [HEX.sixian, HEX.hailu], valAxisMinVal: -0.4, valAxisMaxVal: 0.8,
       ...chartOpts("MCD 與 Matcha Base 的差（dB）", { dataLabelFormatCode: "0.00", valAxisLabelFormatCode: "0.0" }), objectName: "three arch mcd chart" });
  note2(s, "Raon 為 4 萬步、語速估總長。MCD 一律在 8 kHz 以下比較：Raon 是 16 kHz，全頻帶 MCD 會被近乎無聲的 8～11 kHz 主導，不可比");
  s.addNotes("左圖是入聲命中率。Matcha-TTS 加 XAD 最好，四縣 81.3、海陸 82.2。Raon 用了 51 萬小時英文預訓練、3 億多參數，入聲命中率是 75.0 和 77.1，比 Base 好一些，但仍比 XAD 低 5 到 6 點。右圖是音質，MCD 越低越好。為了公平，所有系統都只比 8 kHz 以下。XAD 最好；Raon 反而是最差的，多了約 0.66 dB。");

  // ===== 7. ASR =====
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "三種架構比較" });
  s.addText("三種架構比較：語音辨識檢查", { placeholder: "title" });
  s.addText("Raon 整體最清楚，但入聲字沒有改善；XAD 是專門改善入聲的方法", { placeholder: "lead" });
  const asrRows = (k) => ({
    cer: [
      { label: "Matcha XAD", v: -0.5, ci: [-2.7, 1.9], text: "−0.5", color: SYS.xad },
      { label: "VITS Base", v: 4.3, ci: [3.0, 5.6], text: "+4.3", color: SYS.vits },
      { label: "VITS XAD", v: 3.5, ci: [1.9, 5.3], text: "+3.5", color: SYS.vits },
      { label: "Raon", v: -1.7, ci: [-3.3, 0.2], text: "−1.7", color: SYS.raon, bold: true },
    ],
    et: [
      { label: "Matcha XAD", v: 4.8, ci: [1.6, 8.0], text: "+4.8", color: SYS.xad, bold: true },
      { label: "VITS Base", v: -3.0, ci: [-6.1, 0.3], text: "−3.0", color: SYS.vits },
      { label: "VITS XAD", v: -2.7, ci: [-6.8, 1.5], text: "−2.7", color: SYS.vits },
      { label: "Raon", v: -0.1, ci: [-3.6, 3.4], text: "−0.1", color: SYS.raon },
    ],
  })[k];
  label(s, "整體字元錯誤率 CER 的差（越負越清楚）", 0.6, 1.8, 5.9, 0.4, { fontSize: 13, bold: true, color: C.text2 });
  forest(s, asrRows("cer"), { x: 0.6, y: 2.3, w: 5.9, rowH: 0.75, lo: -5, hi: 10, labelW: 1.6, valueW: 0.8, name: "cer forest" });
  label(s, "入聲保留率的差（越正越好）", 6.8, 1.8, 5.9, 0.4, { fontSize: 13, bold: true, color: C.text2 });
  forest(s, asrRows("et"), { x: 6.8, y: 2.3, w: 5.9, rowH: 0.75, lo: -10, hi: 10, labelW: 1.6, valueW: 0.8, name: "et forest" });
  card(s, 0.6, 5.65, 12.1, 0.7, "asr takeaway");
  label(s, "大量預訓練帶來的是整體清晰度，不是入聲時長；明確的 MFA 時長監督（XAD）才讓入聲字更接近真人", 0.85, 5.65, 11.6, 0.7, { fontSize: 14, bold: true, color: C.text2 });
  note2(s, "與 Matcha Base 的差（百分點，95％ 信賴區間，兩腔合併）；CER：Character Error Rate；ASR：Automatic Speech Recognition，Omnilingual ASR（與論文 Table IV 相同）");
  s.addNotes("這是不依賴 MFA 的語音辨識檢查，數字是和 Matcha Base 的差。左邊是整體字元錯誤率，越負越清楚：Raon 最清楚，VITS 兩個都變差。右邊是入聲保留率：只有 Matcha XAD 顯著提高 4.8 點，Raon 和 Base 一樣。也就是說，大量預訓練讓整體發音更清楚，但沒有改善入聲；入聲要靠明確的時長監督。");

  // ===== 8. ICEIC 與下一步 =====
  pres.addSection({ title: "ICEIC 與下一步" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "ICEIC 與下一步" });
  s.addText("ICEIC 準備與下一步", { placeholder: "title" });
  s.addText("論文依審查意見修改三處；中文版會議簡報完成", { placeholder: "lead" });
  const rev = [
    ["摘要", "說清楚「1 小時」的範圍：每個目標腔的 TTS 模型用 1 小時語音訓練（MFA 用了較多資料）"],
    ["討論第一段", "改寫成分分析：同樣預測器大小下，兩個成分合用比只有 AD 多 2.4／2.8 點"],
    ["討論的限制", "加一句：尚未做聽測，還不知道聽者能否察覺入聲時長的改善"],
    ["會議簡報", "中文版 12 頁 + 1 頁問答備用（12 分鐘報告 + 3 分鐘問答），講稿在備忘稿"],
  ];
  rev.forEach(([h, t], i) => {
    const y = 1.85 + i * 1.12;
    card(s, 0.6, y, 7.4, 1.0, `revision card ${i + 1}`);
    chip(s, "完成", 0.8, y + 0.33, 0.8, HEX.ok, `revision chip ${i + 1}`);
    label(s, h, 1.8, y + 0.08, 6.0, 0.38, { fontSize: 14, bold: true, color: C.text2 });
    label(s, t, 1.8, y + 0.46, 6.0, 0.5, { fontSize: 12, valign: "top" });
  });
  card(s, 8.3, 1.85, 4.4, 4.36, "next card");
  label(s, "下一步", 8.55, 1.98, 3.9, 0.45, { fontSize: 16, bold: true, color: C.text2 });
  s.addText([
    { text: "ICEIC 英文版簡報（會議用）", options: { bullet: true, breakLine: true } },
    { text: "三種架構比較寫入碩論", options: { bullet: true, breakLine: true } },
    { text: "倫理程序確認後進行聽測", options: { bullet: true, breakLine: true } },
    { text: "實驗全部完成後，開始客語語音助理（RAG，Retrieval-Augmented Generation，檢索增強生成）", options: { bullet: true } },
  ], { x: 8.55, y: 2.5, w: 3.95, h: 3.5, isTextBox: true, margin: 0, fontSize: 13, color: C.text1, valign: "top", paraSpaceAfter: 8 });
  s.addNotes("ICEIC 論文依審查意見改了三處：摘要說清楚 1 小時指的是 TTS 的訓練資料；討論第一段改寫成分分析；並明確寫出還沒有做聽測。中文版會議簡報已經完成，依照 ICEIC 的 12 分鐘報告加 3 分鐘問答設計。接下來做英文版簡報、把三種架構的比較寫進碩論，聽測等倫理程序確認後再做，最後開始客語語音助理。");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})().catch((e) => { console.error(e); process.exit(1); });
