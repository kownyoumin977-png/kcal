import express from "express";
import path from "path";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = process.env.PORT || 3000;
const GEMINI_API_KEY = process.env.GEMINI_API_KEY;

let cachedAvailableModels = null;
let cachedAt = 0;

app.use((req, res, next) => {
  res.header("Access-Control-Allow-Origin", "*");
  res.header("Access-Control-Allow-Methods", "GET,POST,OPTIONS");
  res.header("Access-Control-Allow-Headers", "Content-Type");
  if (req.method === "OPTIONS") {
    return res.sendStatus(204);
  }
  next();
});

app.use(express.json({ limit: "8mb" }));
app.use(express.static(__dirname));

function parseJsonObject(text) {
  const cleaned = String(text || "")
    .replace(/^```(?:json)?\s*/i, "")
    .replace(/\s*```$/i, "")
    .trim();
  return JSON.parse(cleaned);
}

function isTextCapableModel(modelId) {
  const lower = String(modelId || "").toLowerCase();
  if (!lower.startsWith("gemini-")) return false;
  const blockedTokens = ["-tts", "tts-", "imagen", "veo", "embedding", "live", "-audio", "aqa", "robotics", "computer-use"];
  return !blockedTokens.some((token) => lower.includes(token));
}

function getSpeedRank(modelId) {
  const lower = modelId.toLowerCase();
  if (lower.includes("lite")) return 0;
  if (lower.includes("flash")) return 1;
  return 2;
}

async function getSupportedModels() {
  const now = Date.now();
  if (cachedAvailableModels && now - cachedAt < 15 * 60 * 1000) {
    return cachedAvailableModels;
  }

  const listUrl = `https://generativelanguage.googleapis.com/v1beta/models?key=${encodeURIComponent(GEMINI_API_KEY)}`;
  const res = await fetch(listUrl);
  if (!res.ok) {
    const errText = await res.text();
    const err = new Error(`모델 목록 조회 실패 (${res.status}): ${errText.slice(0, 140)}`);
    err.statusCode = res.status;
    throw err;
  }

  const data = await res.json();
  const models = Array.isArray(data.models) ? data.models : [];

  const supported = models
    .filter((m) => Array.isArray(m.supportedGenerationMethods) && m.supportedGenerationMethods.includes("generateContent"))
    .map((m) => String(m.name || "").replace(/^models\//, ""))
    .filter(isTextCapableModel)
    .sort((a, b) => getSpeedRank(a) - getSpeedRank(b));

  const ordered = [];
  if (process.env.GEMINI_MODEL && isTextCapableModel(process.env.GEMINI_MODEL.trim())) {
    ordered.push(process.env.GEMINI_MODEL.trim());
  }
  ordered.push(...supported);

  cachedAvailableModels = [...new Set(ordered)].slice(0, 3);
  cachedAt = now;
  return cachedAvailableModels;
}

async function callGemini(parts, { maxOutputTokens = 160, timeoutMs = 12000 } = {}) {
  if (!GEMINI_API_KEY) {
    const err = new Error("GEMINI_API_KEY 환경변수가 설정되지 않았습니다.");
    err.statusCode = 500;
    throw err;
  }

  const modelCandidates = await getSupportedModels();
  if (!modelCandidates.length) {
    const err = new Error("이 API 키로 텍스트 생성을 지원하는 모델이 없습니다.");
    err.statusCode = 502;
    throw err;
  }

  let lastError = null;
  const retryableStatuses = new Set([400, 404, 429, 500, 502, 503, 504]);

  for (const modelId of modelCandidates) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), timeoutMs);

    try {
      const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(modelId)}:generateContent?key=${encodeURIComponent(GEMINI_API_KEY)}`;
      const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          contents: [{ parts }],
          generationConfig: {
            responseMimeType: "application/json",
            temperature: 0,
            maxOutputTokens
          }
        })
      });

      if (response.ok) {
        const data = await response.json();
        const rawText = data?.candidates?.[0]?.content?.parts?.[0]?.text || "";
        return parseJsonObject(rawText);
      }

      const errText = await response.text();
      lastError = new Error(`[${modelId}] API 오류 (${response.status}): ${errText.slice(0, 120)}`);
      lastError.statusCode = retryableStatuses.has(response.status) ? 502 : response.status;

      if (!retryableStatuses.has(response.status)) {
        throw lastError;
      }
    } catch (err) {
      lastError = err.name === "AbortError" ? new Error(`[${modelId}] 응답 시간 초과`) : err;
      lastError.statusCode = lastError.statusCode || 502;
    } finally {
      clearTimeout(timeout);
    }
  }

  throw lastError || new Error("사용 가능한 모델 호출에 실패했습니다.");
}

app.post("/api/estimate-nutrition", async (req, res) => {
  const foodName = String(req.body?.foodName || "").trim().slice(0, 100);
  const portion = Math.max(0.2, Math.min(10, Number(req.body?.portion) || 1));

  if (!foodName) {
    return res.status(400).json({ error: "음식·제품명을 입력해 주세요." });
  }

  try {
    const prompt = [
      "한국 식품·음식 1회 제공량(1인분/1개/1봉지) 영양성분 추정.",
      "시판 제품이면 공식 영양성분 기준, 일반 음식이거나 모르면 한국 평균 1인분 기준.",
      `메뉴: "${foodName}"`,
      'JSON만 출력: {"kcal":숫자,"carb":숫자,"protein":숫자,"fat":숫자,"note":"짧은 기준"}'
    ].join("\n");

    const parsed = await callGemini([{ text: prompt }], { maxOutputTokens: 180, timeoutMs: 10000 });
    return res.json({
      kcal: Number(parsed.kcal) || 0,
      carb: Number(parsed.carb) || 0,
      protein: Number(parsed.protein) || 0,
      fat: Number(parsed.fat) || 0,
      note: String(parsed.note || "1회 제공량 기준").slice(0, 120),
      portion
    });
  } catch (err) {
    return res.status(err.statusCode || 500).json({ error: `서버 처리 중 오류: ${err.message}` });
  }
});

app.post("/api/estimate-from-image", async (req, res) => {
  const imageBase64 = String(req.body?.imageBase64 || "").trim();
  const mimeType = String(req.body?.mimeType || "image/jpeg").trim();
  const hintName = String(req.body?.foodName || "").trim().slice(0, 80);
  const portion = Math.max(0.2, Math.min(10, Number(req.body?.portion) || 1));

  if (!imageBase64) {
    return res.status(400).json({ error: "이미지 데이터가 필요합니다." });
  }

  try {
    const prompt = [
      "당신은 한국 식품 영양 분석 도우미입니다. 이미지를 분석해 음식·제품명과 영양성분을 추출하세요.",
      "1) 영양성분표(영양정보)가 선명하게 보이면 표의 수치를 최우선으로 반영하고, 1회 제공량 기준인지 100g/총량 기준인지 note에 명시하세요.",
      "2) 음식·가공식품 사진이면 브랜드명·제품명·구체적인 메뉴명을 한국어로 정확히 적고, 한국 평균 1인분/1개/1봉지 기준으로 kcal, carb(g), protein(g), fat(g)을 추정하세요.",
      "3) 1인분 기준이 아닌 표 수치(예: 100g 기준)를 읽었다면 임의로 바꾸지 말고 note에 기준을 명확히 적어 사용자가 배율(portion)로 조절할 수 있게 하세요.",
      hintName ? `사용자 입력 힌트: "${hintName}" (사진과 다르면 사진의 실제 내용·표 수치를 우선)` : "",
      '반드시 JSON만 출력: {"name":"구체적인 이름","kcal":숫자,"carb":숫자,"protein":숫자,"fat":숫자,"note":"기준 및 추정 근거(80자 이내)"}'
    ]
      .filter(Boolean)
      .join("\n");

    const parsed = await callGemini(
      [
        {
          inlineData: {
            mimeType,
            data: imageBase64
          }
        },
        { text: prompt }
      ],
      { maxOutputTokens: 280, timeoutMs: 15000 }
    );

    return res.json({
      name: String(parsed.name || hintName || "스캔 인식 식사").trim().slice(0, 80),
      kcal: Number(parsed.kcal) || 0,
      carb: Number(parsed.carb) || 0,
      protein: Number(parsed.protein) || 0,
      fat: Number(parsed.fat) || 0,
      note: String(parsed.note || "사진 기준 1인분").slice(0, 120),
      portion
    });
  } catch (err) {
    return res.status(err.statusCode || 500).json({ error: `이미지 분석 오류: ${err.message}` });
  }
});

app.post("/api/recommend-meals", async (req, res) => {
  const {
    remainingKcal = 0,
    remainingCarb = 0,
    remainingProtein = 0,
    remainingFat = 0,
    perMealKcal = 0,
    perMealCarb = 0,
    perMealProtein = 0,
    perMealFat = 0,
    remainingMeals = 1,
    goalLabel = "체지방 감량",
    phase = "eating",
    recentMeals = [],
    category = "all"
  } = req.body || {};

  const CATEGORY_GUIDE = {
    all: "편의점, 간편식, 배달, 집밥 중에서 현재 남은 영양소와 어울리는 메뉴를 다양하게 3가지",
    convenience: "한국 편의점(CU/GS25/세븐일레븐 등)에서 바로 사 먹을 수 있는 조합·도시락·닭가슴살·삼각김밥·음료 위주로 3가지",
    simple: "조리 거의 없이 전자레인지·뜨거운 물로 해결하는 즉석밥·냉동식품·컵밥·밀키트 등 간편식 위주로 3가지",
    delivery: "배달 앱으로 쉽게 시켜 먹을 수 있는 실제 외식/배달 메뉴(포케, 샐러드, 덮밥, 국밥, 찜닭, 구이 등) 위주로 3가지",
    homecook: "집에서 직접 조리해 먹을 수 있는 현실적인 집밥·요리 레시피 메뉴 위주로 3가지"
  };

  const CATEGORY_LABEL = {
    all: "전체",
    convenience: "편의점",
    simple: "간편식",
    delivery: "배달",
    homecook: "집밥·요리"
  };

  const selectedGuide = CATEGORY_GUIDE[category] || CATEGORY_GUIDE.all;
  const selectedLabel = CATEGORY_LABEL[category] || "전체";

  try {
    const mealSummary = Array.isArray(recentMeals) && recentMeals.length
      ? recentMeals.slice(0, 5).map((m) => `${m.name}(${m.kcal}kcal)`).join(", ")
      : "없음";

    const prompt = [
      "당신은 한국 식단 및 간헐적 단식 코치입니다.",
      `사용자가 선택한 식사 스타일 카테고리: "${selectedLabel}"`,
      `추천 규칙: ${selectedGuide} 추천하세요.`,
      `목표: ${goalLabel}, 현재 구간: ${phase === "fasting" ? "공복" : "식사 가능"}, 남은 끼니: ${remainingMeals}끼`,
      `오늘 남은 영양소: ${remainingKcal}kcal, 탄 ${remainingCarb}g, 단 ${remainingProtein}g, 지 ${remainingFat}g`,
      `한 끼 권장 기준: 약 ${perMealKcal}kcal, 탄 ${perMealCarb}g, 단 ${perMealProtein}g, 지 ${perMealFat}g`,
      `오늘 먹은 메뉴: ${mealSummary}`,
      '반드시 JSON만 반환하세요: {"recommendations":[{"title":"구체적인 메뉴명","tag":"카테고리 태그","kcal":숫자,"carb":숫자,"protein":숫자,"fat":숫자,"reason":"선택한 식사 스타일과 남은 영양소를 고려한 1문장 이유"}]}'
    ].join("\n");

    const parsed = await callGemini([{ text: prompt }], { maxOutputTokens: 600, timeoutMs: 12000 });
    const list = Array.isArray(parsed?.recommendations) ? parsed.recommendations.slice(0, 3) : [];
    if (!list.length) {
      throw new Error("추천 목록이 비어 있습니다.");
    }

    const normalized = list.map((item, idx) => ({
      id: `rec-${Date.now()}-${idx}`,
      title: String(item.title || "균형 맞춤 식단").slice(0, 90),
      tag: String(item.tag || selectedLabel).slice(0, 20),
      kcal: Math.max(50, Math.round(Number(item.kcal) || perMealKcal || 450)),
      carb: Math.max(0, Math.round((Number(item.carb) || 0) * 10) / 10),
      protein: Math.max(0, Math.round((Number(item.protein) || 0) * 10) / 10),
      fat: Math.max(0, Math.round((Number(item.fat) || 0) * 10) / 10),
      reason: String(item.reason || "남은 칼로리와 탄단지 균형을 고려한 추천입니다.").slice(0, 150)
    }));

    return res.json({ recommendations: normalized, category: selectedLabel });
  } catch (err) {
    return res.status(err.statusCode || 500).json({ error: `맞춤 식단 추천 오류: ${err.message}` });
  }
});

app.listen(PORT, () => {
  console.log(`단식·식단 코치 서버 실행 중: http://localhost:${PORT}`);
});
```[cite: 1]

---

### 2. `index.html` 전체 코드

```html
<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
  <title>간헐적 단식 & 식단·탄단지 코치</title>
  <link rel="manifest" href="./manifest.json" />
  <meta name="theme-color" content="#0f766e" />
  <style>
    :root {
      --bg: #f1f6f4;
      --card: #ffffff;
      --card-sub: #f6faf8;
      --text: #16221e;
      --muted: #556862;
      --line: #d8e6e0;
      --primary: #0f766e;
      --primary-soft: #e2f3ef;
      --carb: #2563eb;
      --protein: #0d9488;
      --fat: #ea580c;
      --danger: #dc2626;
      --radius: 16px;
      --shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
      --nav-h: 64px;
    }

    body:not([data-theme="dark"])[data-accent="emerald"] {
      --bg: #f1f6f4;
      --card: #ffffff;
      --card-sub: #f6faf8;
      --line: #d8e6e0;
      --primary: #0f766e;
      --primary-soft: #e2f3ef;
    }

    body:not([data-theme="dark"])[data-accent="cobalt"] {
      --bg: #edf3fa;
      --card: #ffffff;
      --card-sub: #f4f8fd;
      --line: #d2e0f0;
      --primary: #2563eb;
      --primary-soft: #e6effe;
    }

    body:not([data-theme="dark"])[data-accent="violet"] {
      --bg: #f4f1fa;
      --card: #ffffff;
      --card-sub: #f8f6fd;
      --line: #e0d8f0;
      --primary: #7c3aed;
      --primary-soft: #ede7fe;
    }

    body:not([data-theme="dark"])[data-accent="amber"] {
      --bg: #f8f3ea;
      --card: #fffdf9;
      --card-sub: #fcf7ee;
      --line: #eadcc5;
      --primary: #d97706;
      --primary-soft: #fef0d6;
    }

    body[data-theme="dark"] {
      --bg: #0b1412;
      --card: #12201d;
      --card-sub: #182925;
      --text: #eef6f4;
      --muted: #93aba5;
      --line: #233b35;
      --primary: #14b8a6;
      --primary-soft: rgba(20, 184, 166, 0.16);
      --carb: #3b82f6;
      --protein: #2dd4bf;
      --fat: #fb923c;
      --danger: #ef4444;
      --shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    }

    body[data-theme="dark"][data-accent="cobalt"] {
      --bg: #0a111c;
      --card: #111b2c;
      --card-sub: #17243a;
      --line: #223554;
      --primary: #3b82f6;
      --primary-soft: rgba(59, 130, 246, 0.18);
    }

    body[data-theme="dark"][data-accent="violet"] {
      --bg: #110d1d;
      --card: #1a142c;
      --card-sub: #231b3a;
      --line: #322752;
      --primary: #a78bfa;
      --primary-soft: rgba(167, 139, 250, 0.18);
    }

    body[data-theme="dark"][data-accent="amber"] {
      --bg: #16110a;
      --card: #221a10;
      --card-sub: #2d2215;
      --line: #40301d;
      --primary: #fbbf24;
      --primary-soft: rgba(251, 191, 36, 0.16);
    }

    * {
      box-sizing: border-box;
      -webkit-tap-highlight-color: transparent;
    }

    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "Noto Sans KR", "Malgun Gothic", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.4;
      padding: 10px 10px calc(var(--nav-h) + env(safe-area-inset-bottom) + 14px);
      transition: background-color 0.2s ease, color 0.2s ease;
    }

    .container {
      max-width: 680px;
      margin: 0 auto;
    }

    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-bottom: 10px;
      padding: 2px 2px 0;
    }

    header h1 {
      margin: 0;
      font-size: 1.15rem;
      letter-spacing: -0.02em;
    }

    header p {
      margin: 2px 0 0;
      color: var(--muted);
      font-size: 0.76rem;
    }

    .header-actions {
      display: flex;
      gap: 6px;
      align-items: center;
      flex-shrink: 0;
    }

    .theme-grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 8px;
    }

    .theme-option {
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 12px;
      border-radius: 12px;
      border: 1px solid var(--line);
      background: var(--card-sub);
      text-align: left;
    }

    .theme-option.active {
      border-color: var(--primary);
      background: var(--primary-soft);
      color: var(--text);
    }

    .swatch {
      width: 22px;
      height: 22px;
      border-radius: 999px;
      flex-shrink: 0;
      border: 2px solid rgba(255, 255, 255, 0.75);
      box-shadow: 0 2px 6px rgba(0, 0, 0, 0.14);
    }

    .swatch-emerald { background: linear-gradient(135deg, #0f766e, #d8e6e0); }
    .swatch-cobalt { background: linear-gradient(135deg, #2563eb, #d2e0f0); }
    .swatch-violet { background: linear-gradient(135deg, #7c3aed, #e0d8f0); }
    .swatch-amber { background: linear-gradient(135deg, #d97706, #eadcc5); }

    .theme-option-title {
      font-size: 0.86rem;
      font-weight: 800;
      display: block;
    }

    .theme-option-desc {
      font-size: 0.73rem;
      color: var(--muted);
      display: block;
    }

    .setting-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      padding: 12px;
      border-radius: 12px;
      border: 1px solid var(--line);
      background: var(--card-sub);
    }

    .tab-panel {
      display: none;
    }

    .tab-panel.active {
      display: block;
      animation: fadeIn 0.16s ease;
    }

    @keyframes fadeIn {
      from { opacity: 0; transform: translateY(4px); }
      to { opacity: 1; transform: translateY(0); }
    }

    .card {
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 13px;
      box-shadow: var(--shadow);
      margin-bottom: 10px;
    }

    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-bottom: 10px;
      flex-wrap: wrap;
    }

    .card-title {
      margin: 0;
      font-size: 1rem;
      font-weight: 800;
    }

    .badge {
      display: inline-flex;
      align-items: center;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 700;
      white-space: nowrap;
    }

    .badge-fast { background: rgba(225, 29, 72, 0.14); color: #f43f5e; }
    .badge-eat { background: var(--primary-soft); color: var(--primary); }
    .badge-info { background: rgba(37, 99, 235, 0.14); color: #60a5fa; }

    body:not([data-theme="dark"]) .badge-fast { background: #fee2e2; color: #991b1b; }
    body:not([data-theme="dark"]) .badge-info { background: #eff6ff; color: #1d4ed8; }

    .seg-group {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-bottom: 10px;
    }

    button {
      font-family: inherit;
      cursor: pointer;
      border-radius: 10px;
      border: 1px solid var(--line);
      background: var(--card);
      color: var(--text);
      padding: 8px 11px;
      font-size: 0.84rem;
      font-weight: 600;
      transition: all 0.15s ease;
    }

    button:disabled {
      opacity: 0.5;
      cursor: not-allowed;
    }

    button:active:not(:disabled) {
      transform: scale(0.98);
    }

    button.active {
      background: var(--primary);
      border-color: var(--primary);
      color: #fff;
    }

    body[data-theme="dark"] button.active {
      color: #090d16;
    }

    button.btn-primary {
      background: var(--primary);
      border-color: var(--primary);
      color: #fff;
    }

    body[data-theme="dark"] button.btn-primary {
      color: #090d16;
    }

    button.btn-ai {
      background: #1d4ed8;
      border-color: #1d4ed8;
      color: #fff;
    }

    button.btn-photo {
      background: var(--primary);
      border-color: var(--primary);
      color: #fff;
    }

    body[data-theme="dark"] button.btn-photo {
      color: #090d16;
    }

    button.btn-stop {
      background: #dc2626;
      border-color: #dc2626;
      color: #fff;
    }

    button.btn-danger-outline {
      color: var(--danger);
      border-color: rgba(220, 38, 38, 0.35);
      background: var(--card);
    }

    .btn-sm {
      padding: 6px 9px;
      font-size: 0.75rem;
      border-radius: 8px;
    }

    .timer-box {
      background: var(--card-sub);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 16px 12px;
      text-align: center;
      margin-bottom: 10px;
    }

    .timer-clock {
      font-size: 2.2rem;
      font-weight: 800;
      font-variant-numeric: tabular-nums;
      letter-spacing: 0.02em;
      margin: 6px 0;
    }

    .timer-meta {
      font-size: 0.8rem;
      color: var(--muted);
    }

    .progress-track {
      width: 100%;
      height: 9px;
      background: var(--line);
      border-radius: 999px;
      overflow: hidden;
      margin: 8px 0 4px;
    }

    .progress-fill {
      height: 100%;
      background: var(--primary);
      width: 0%;
      transition: width 0.25s ease;
    }

    .progress-fill.fast {
      background: #e11d48;
    }

    .ring-wrap {
      display: none;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      position: relative;
      width: 200px;
      height: 200px;
      margin: 8px auto 10px;
    }

    .ring-wrap svg {
      width: 200px;
      height: 200px;
      transform: rotate(-90deg);
    }

    .ring-bg {
      fill: none;
      stroke: var(--line);
      stroke-width: 12;
    }

    .ring-fg {
      fill: none;
      stroke: var(--primary);
      stroke-width: 12;
      stroke-linecap: round;
      transition: stroke-dashoffset 0.3s ease;
    }

    .ring-fg.fast {
      stroke: #f43f5e;
    }

    .ring-center {
      position: absolute;
      inset: 0;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      pointer-events: none;
    }

    .ring-center .timer-clock {
      font-size: 1.6rem;
      margin: 2px 0;
    }

    .timer-box.skin-ring .classic-only {
      display: none;
    }

    .timer-box.skin-ring .ring-wrap {
      display: flex;
    }

    .timer-box.skin-neon {
      background: #090d16;
      border: 1px solid #1e293b;
      box-shadow: inset 0 0 24px rgba(20, 184, 166, 0.12);
    }

    .timer-box.skin-neon .timer-clock {
      color: var(--primary);
    }

    .timer-box.skin-neon.is-fast .timer-clock {
      color: #fb7185;
      text-shadow: 0 0 16px rgba(251, 113, 133, 0.35);
    }

    .timer-box.skin-neon .progress-track {
      height: 6px;
      background: #1e293b;
    }

    .timer-actions {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
      margin-top: 10px;
    }

    .timer-actions .btn-primary {
      grid-column: 1 / -1;
    }

    .alarm-bar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      background: var(--card-sub);
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 10px 12px;
      margin-bottom: 10px;
      flex-wrap: wrap;
    }

    .form-grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 8px;
    }

    .form-grid .full {
      grid-column: 1 / -1;
    }

    .auto-row {
      display: flex;
      gap: 8px;
      align-items: flex-end;
      margin-bottom: 8px;
    }

    .auto-row > label:first-child {
      flex: 1 1 auto;
      min-width: 0;
    }

    .portion-label {
      flex: 0 0 84px;
    }

    .helper-box {
      background: var(--card-sub);
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 7px 10px;
      font-size: 0.74rem;
      color: var(--muted);
      margin-bottom: 8px;
    }

    .history-chips {
      display: flex;
      flex-wrap: wrap;
      gap: 5px;
      margin-bottom: 6px;
    }

    .history-chip {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 3px 8px;
      border-radius: 999px;
      border: 1px solid var(--line);
      background: var(--card-sub);
      font-size: 0.73rem;
      color: var(--text);
    }

    .history-chip button {
      border: none;
      background: transparent;
      padding: 0 2px;
      font-size: 0.76rem;
      line-height: 1;
      color: var(--muted);
    }

    .photo-preview-wrap {
      display: none;
      align-items: center;
      gap: 10px;
      background: var(--card-sub);
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 7px 9px;
      margin-bottom: 8px;
    }

    .photo-preview-wrap.show {
      display: flex;
    }

    .photo-preview-wrap img {
      width: 48px;
      height: 48px;
      object-fit: cover;
      border-radius: 8px;
      border: 1px solid var(--line);
    }

    label {
      display: flex;
      flex-direction: column;
      gap: 3px;
      font-size: 0.76rem;
      font-weight: 600;
      color: var(--muted);
    }

    input, select {
      font-family: inherit;
      padding: 8px 10px;
      border: 1px solid var(--line);
      border-radius: 9px;
      font-size: 0.9rem;
      color: var(--text);
      background: var(--card);
      width: 100%;
    }

    input:focus, select:focus {
      outline: 2px solid var(--primary-soft);
      border-color: var(--primary);
    }

    .calc-summary {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 6px;
      background: var(--card-sub);
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 10px 6px;
      margin-bottom: 10px;
      text-align: center;
    }

    .calc-summary .num {
      font-size: 0.95rem;
      font-weight: 800;
    }

    .calc-summary .lbl {
      font-size: 0.72rem;
      color: var(--muted);
    }

    .macro-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
      margin: 8px 0 10px;
    }

    .macro-box {
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 9px 10px;
      background: var(--card-sub);
    }

    .macro-head {
      display: flex;
      justify-content: space-between;
      font-size: 0.78rem;
      font-weight: 700;
      gap: 4px;
    }

    .macro-sub {
      font-size: 0.73rem;
      color: var(--muted);
      margin-top: 2px;
    }

    .split-banner {
      background: var(--primary-soft);
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 10px 12px;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }

    .rec-grid {
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    .rec-card {
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 12px;
      background: var(--card);
      display: flex;
      flex-direction: column;
      gap: 6px;
    }

    .rec-card.top-pick {
      border-color: var(--primary);
      background: var(--primary-soft);
    }

    .rec-title {
      font-weight: 800;
      font-size: 0.92rem;
      margin: 4px 0 2px;
    }

    .rec-reason {
      font-size: 0.78rem;
      color: var(--muted);
      margin: 0;
    }

    .rec-macros {
      font-size: 0.76rem;
      font-weight: 600;
      background: var(--card-sub);
      border: 1px solid var(--line);
      padding: 5px 8px;
      border-radius: 8px;
    }

    .fav-section {
      margin-bottom: 8px;
    }

    .fav-title {
      font-size: 0.74rem;
      font-weight: 700;
      color: var(--muted);
      margin-bottom: 4px;
    }

    .meal-list {
      list-style: none;
      padding: 0;
      margin: 10px 0 0;
      display: flex;
      flex-direction: column;
      gap: 7px;
    }

    .meal-item {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      padding: 9px 11px;
      border: 1px solid var(--line);
      border-radius: 11px;
      background: var(--card);
    }

    .meal-name {
      font-weight: 700;
      font-size: 0.88rem;
    }

    .meal-detail {
      font-size: 0.76rem;
      color: var(--muted);
    }

    .item-actions {
      display: flex;
      gap: 4px;
      flex-shrink: 0;
    }

    .empty-msg {
      color: var(--muted);
      font-size: 0.82rem;
      text-align: center;
      padding: 12px 8px;
      border: 1px dashed var(--line);
      border-radius: 10px;
      margin-top: 8px;
    }

    .bottom-nav {
      position: fixed;
      left: 0;
      right: 0;
      bottom: 0;
      background: var(--card);
      border-top: 1px solid var(--line);
      display: grid;
      grid-template-columns: repeat(5, 1fr);
      height: calc(var(--nav-h) + env(safe-area-inset-bottom));
      padding: 6px 4px calc(6px + env(safe-area-inset-bottom));
      z-index: 100;
    }

    .nav-btn {
      border: none;
      background: transparent;
      border-radius: 12px;
      padding: 4px 2px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 2px;
      font-size: 0.68rem;
      font-weight: 600;
      color: var(--muted);
    }

    .nav-btn .icon {
      font-size: 1.1rem;
      line-height: 1.1;
    }

    .nav-btn.active {
      background: var(--primary-soft);
      color: var(--primary);
      font-weight: 800;
    }

    .toast {
      position: fixed;
      top: 12px;
      left: 50%;
      transform: translateX(-50%) translateY(-10px);
      background: #0f172a;
      color: #fff;
      padding: 8px 14px;
      border-radius: 999px;
      font-size: 0.8rem;
      opacity: 0;
      transition: all 0.2s ease;
      pointer-events: none;
      z-index: 999;
      white-space: nowrap;
      max-width: 92vw;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .toast.show {
      opacity: 1;
      transform: translateX(-50%) translateY(0);
    }

    @media (max-width: 480px) {
      .auto-row {
        gap: 6px;
      }
      .portion-label {
        flex: 0 0 74px;
      }
      input, select {
        padding: 7px 8px;
        font-size: 0.86rem;
      }
      button {
        padding: 7px 9px;
        font-size: 0.8rem;
      }
    }

    @media (min-width: 720px) {
      .macro-grid {
        grid-template-columns: repeat(4, 1fr);
      }
      .form-grid.cols-3 {
        grid-template-columns: repeat(3, 1fr);
      }
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>단식 & 식단 코치</h1>
        <p id="headerSubText">16:8 · 목표 1,800 kcal</p>
      </div>
      <div class="header-actions">
        <button type="button" class="btn-sm" id="themeToggleBtn">🌙 다크</button>
      </div>
    </header>

    <section class="tab-panel active" id="tab-timer">
      <div class="card">
        <div class="card-header">
          <h2 class="card-title">간헐적 단식 타이머</h2>
          <span class="badge badge-eat" id="phaseBadge">식사 가능 시간</span>
        </div>

        <div class="seg-group" id="skinButtons" aria-label="타이머 디자인 선택">
          <button type="button" class="btn-sm" data-skin="classic">클래식 카드</button>
          <button type="button" class="btn-sm" data-skin="ring">원형 링 게이지</button>
          <button type="button" class="btn-sm" data-skin="neon">네온 미니멀</button>
        </div>

        <div class="seg-group" id="modeButtons" aria-label="단식 비율 선택">
          <button type="button" data-mode="16:8">16:8</button>
          <button type="button" data-mode="14:10">14:10</button>
          <button type="button" data-mode="12:12">12:12</button>
          <button type="button" data-mode="20:4">20:4</button>
        </div>

        <div class="timer-box" id="timerBox">
          <div class="timer-meta" id="phaseLabel">현재 식사 창 진행 중</div>

          <div class="ring-wrap" id="ringWrap">
            <svg viewBox="0 0 210 210" aria-hidden="true">
              <circle class="ring-bg" cx="105" cy="105" r="88" />
              <circle class="ring-fg" id="ringFg" cx="105" cy="105" r="88" stroke-dasharray="552.92" stroke-dashoffset="0" />
            </svg>
            <div class="ring-center">
              <div class="timer-clock" id="ringClock">00:00:00</div>
              <div class="timer-meta" id="ringPercentText">0% 완료</div>
            </div>
          </div>

          <div class="classic-only">
            <div class="timer-clock" id="timerClock">00:00:00</div>
            <div class="progress-track">
              <div class="progress-fill" id="timerProgress"></div>
            </div>
            <div class="timer-meta" id="progressPercentText">0% 완료</div>
          </div>

          <div class="timer-meta" id="endTimeText" style="margin-top:6px;">종료 예정 시각 계산 중...</div>

          <div class="timer-actions">
            <button type="button" class="btn-primary" id="togglePhaseBtn">공복 모드로 전환</button>
            <button type="button" id="pauseResumeBtn">시작</button>
            <button type="button" id="resetPhaseBtn">구간 초기화</button>
          </div>
        </div>

        <div class="alarm-bar">
          <div>
            <div style="font-size:0.84rem;font-weight:700;">🔔 식사 시간 종료 알람</div>
            <div class="meal-detail" id="alarmStatusText">공복 타이머가 끝나면 식사 시간 알람이 울립니다.</div>
          </div>
          <div style="display:flex;gap:6px;">
            <button type="button" class="btn-sm" id="toggleAlarmBtn">알람 켜짐</button>
            <button type="button" class="btn-sm" id="testAlarmBtn">소리 테스트</button>
          </div>
        </div>

        <div class="card-header" style="margin-bottom:6px;">
          <span style="font-size:0.86rem;font-weight:700;">남은 식사 분배 기준</span>
          <div class="seg-group" style="margin-bottom:0;" id="mealSplitButtons">
            <button type="button" class="btn-sm" data-splits="1">1끼 남음</button>
            <button type="button" class="btn-sm" data-splits="2">2끼로 나눔</button>
          </div>
        </div>
        <p class="meal-detail" style="margin:0;">선택한 횟수에 맞춰 <strong>현황·추천</strong> 탭의 한 끼 기준과 맞춤 식단 추천이 계산됩니다.</p>
      </div>
    </section>

    <section class="tab-panel" id="tab-goal">
      <div class="card">
        <div class="card-header">
          <h2 class="card-title">내 신체 정보 · 유지 목표</h2>
          <span class="badge badge-info" id="goalBadge">체지방 감량</span>
        </div>

        <div class="form-grid cols-3">
          <label>
            성별
            <select id="genderInput">
              <option value="male">남성</option>
              <option value="female">여성</option>
            </select>
          </label>
          <label>
            나이 (세)
            <input type="number" id="ageInput" min="14" max="100" value="32" />
          </label>
          <label>
            키 (cm)
            <input type="number" id="heightInput" min="120" max="230" value="174" />
          </label>
          <label>
            몸무게 (kg)
            <input type="number" id="weightInput" min="35" max="220" value="74" step="0.1" />
          </label>
          <label class="full">
            활동량
            <select id="activityInput">
              <option value="1.2">좌식 위주 (1.2)</option>
              <option value="1.375">가벼운 활동·주 1~2회 (1.375)</option>
              <option value="1.55" selected>보통 활동·주 3~4회 (1.55)</option>
              <option value="1.725">활동적·주 5회 이상 (1.725)</option>
            </select>
          </label>
          <label class="full">
            목표
            <select id="goalInput">
              <option value="cut">체지방 감량 (-400 kcal)</option>
              <option value="maintain">체중 유지 (0 kcal)</option>
              <option value="bulk">근육 증가 (+250 kcal)</option>
            </select>
          </label>
        </div>

        <div class="calc-summary">
          <div>
            <div class="lbl">기초대사량</div>
            <div class="num" id="bmrVal">0 kcal</div>
          </div>
          <div>
            <div class="lbl">유지열량</div>
            <div class="num" id="tdeeVal">0 kcal</div>
          </div>
          <div>
            <div class="lbl">유지 목표</div>
            <div class="num" id="calcTargetVal" style="color:var(--primary);">0 kcal</div>
          </div>
        </div>

        <p class="meal-detail" id="calcMacroPreview" style="margin:0;text-align:center;">
          탄수화물 0g · 단백질 0g · 지방 0g (입력값이 자동 저장되어 계속 유지됩니다)
        </p>
      </div>
    </section>

    <section class="tab-panel" id="tab-status">
      <div class="card">
        <div class="card-header">
          <h2 class="card-title">오늘 섭취 현황</h2>
          <span class="badge badge-info" id="deficitFocusBadge">균형 맞춤</span>
        </div>

        <div class="macro-grid">
          <div class="macro-box">
            <div class="macro-head">
              <span>칼로리</span>
              <span id="kcalRatioText">0/0</span>
            </div>
            <div class="progress-track">
              <div class="progress-fill" id="kcalBar" style="background:var(--primary);"></div>
            </div>
            <div class="macro-sub" id="kcalRemainText">남음: 0 kcal</div>
          </div>

          <div class="macro-box">
            <div class="macro-head">
              <span>탄수화물</span>
              <span id="carbRatioText">0/0g</span>
            </div>
            <div class="progress-track">
              <div class="progress-fill" id="carbBar" style="background:var(--carb);"></div>
            </div>
            <div class="macro-sub" id="carbRemainText">남음: 0g</div>
          </div>

          <div class="macro-box">
            <div class="macro-head">
              <span>단백질</span>
              <span id="proteinRatioText">0/0g</span>
            </div>
            <div class="progress-track">
              <div class="progress-fill" id="proteinBar" style="background:var(--protein);"></div>
            </div>
            <div class="macro-sub" id="proteinRemainText">남음: 0g</div>
          </div>

          <div class="macro-box">
            <div class="macro-head">
              <span>지방</span>
              <span id="fatRatioText">0/0g</span>
            </div>
            <div class="progress-track">
              <div class="progress-fill" id="fatBar" style="background:var(--fat);"></div>
            </div>
            <div class="macro-sub" id="fatRemainText">남음: 0g</div>
          </div>
        </div>

        <div class="split-banner">
          <strong style="font-size:0.88rem;">남은 식사 기준 한 끼 권장 분배량</strong>
          <div class="meal-detail" id="perMealText" style="color:var(--text);">계산 중...</div>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <h2 class="card-title">현황 기반 다음 식사 추천</h2>
          <button type="button" class="btn-sm btn-ai" id="aiRecommendBtn">맞춤 식단 추천</button>
        </div>

        <div class="seg-group" id="recCategoryButtons" aria-label="식사 스타일 카테고리">
          <button type="button" class="btn-sm active" data-cat="all">전체</button>
          <button type="button" class="btn-sm" data-cat="convenience">편의점</button>
          <button type="button" class="btn-sm" data-cat="simple">간편식</button>
          <button type="button" class="btn-sm" data-cat="delivery">배달</button>
          <button type="button" class="btn-sm" data-cat="homecook">집밥·요리</button>
        </div>

        <div class="helper-box" id="recommendStatusBox">
          카테고리 선택 후 <strong>맞춤 식단 추천</strong>을 누르면 남은 영양소 기준으로 추천합니다.
        </div>
        <div class="rec-grid" id="recommendationsGrid"></div>
      </div>
    </section>

    <section class="tab-panel" id="tab-meals">
      <div class="card">
        <div class="card-header">
          <h2 class="card-title">오늘 식사 기록</h2>
          <span class="meal-detail" id="dbCountText" style="display:none;"></span>
        </div>

        <div class="seg-group" id="presetButtons"></div>

        <div class="fav-section" id="favoritesSection" style="display:none;">
          <div class="fav-title">★ 즐겨찾기 식단</div>
          <div class="seg-group" id="favoriteButtons" style="margin-bottom:0;"></div>
        </div>

        <div id="searchHistoryBar" style="display:none;margin-bottom:8px;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
            <span class="fav-title" style="margin-bottom:0;">저장된 검색·분석 메뉴</span>
            <button type="button" class="btn-sm btn-danger-outline" id="clearAllSearchHistoryBtn" style="padding:2px 7px;font-size:0.7rem;">전체 삭제</button>
          </div>
          <div class="history-chips" id="searchHistoryChips"></div>
        </div>

        <form id="mealForm">
          <div class="auto-row">
            <label>
              음식·제품명
              <input type="text" id="mealNameInput" list="foodDatalist" placeholder="예: 참치마요 삼각김밥, 닭가슴살" required />
              <datalist id="foodDatalist"></datalist>
            </label>
            <label class="portion-label">
              분량(배율)
              <input type="number" id="portionInput" min="0.2" max="10" step="0.1" value="1" />
            </label>
          </div>

          <input type="file" id="foodPhotoInput" accept="image/*" style="display:none;" />

          <div class="seg-group" style="margin-bottom:8px;">
            <button type="button" class="btn-sm btn-ai" id="aiEstimateBtn">영양 스마트 분석</button>
            <button type="button" class="btn-sm btn-photo" id="photoEstimateBtn">📷 사진 스캔</button>
          </div>

          <div class="photo-preview-wrap" id="photoPreviewWrap">
            <img id="photoPreviewImg" alt="선택한 음식 사진 미리보기" />
            <div style="flex:1;min-width:0;">
              <div style="font-size:0.78rem;font-weight:700;" id="photoFileName">사진 선택됨</div>
              <div class="meal-detail">영양성분표·음식 스캔 결과 확인 후 추가하세요.</div>
            </div>
            <button type="button" class="btn-sm" id="clearPhotoBtn">지우기</button>
          </div>

          <div class="helper-box" id="estimateStatusBox">
            메뉴명 입력 후 <strong>영양 스마트 분석</strong> 또는 <strong>📷 사진 스캔</strong>을 누르세요.
          </div>

          <div class="form-grid">
            <label>
              칼로리 (kcal)
              <input type="number" id="mealKcalInput" min="1" max="4000" placeholder="550" required />
            </label>
            <label>
              탄수화물 (g)
              <input type="number" id="mealCarbInput" min="0" max="500" step="0.1" placeholder="55" required />
            </label>
            <label>
              단백질 (g)
              <input type="number" id="mealProteinInput" min="0" max="300" step="0.1" placeholder="42" required />
            </label>
            <label>
              지방 (g)
              <input type="number" id="mealFatInput" min="0" max="250" step="0.1" placeholder="14" required />
            </label>
            <button type="submit" class="btn-primary full">식사 추가</button>
          </div>
        </form>

        <ul class="meal-list" id="mealList"></ul>
      </div>
    </section>

    <section class="tab-panel" id="tab-settings">
      <div class="card">
        <div class="card-header">
          <h2 class="card-title">컬러 테마 설정</h2>
          <span class="badge badge-eat" id="currentThemeBadge">에메랄드 계열</span>
        </div>
        <p class="meal-detail" style="margin:0 0 12px;">
          색상을 선택하면 버튼·강조색과 함께 전체 배경 및 카드 톤이 비슷한 계열로 자동 바뀝니다. 라이트/다크 모드도 함께 반영됩니다.
        </p>

        <div class="theme-grid" id="accentPicker">
          <button type="button" class="theme-option active" data-accent="emerald">
            <span class="swatch swatch-emerald"></span>
            <span>
              <span class="theme-option-title">에메랄드</span>
              <span class="theme-option-desc">청량한 그린·민트 계열</span>
            </span>
          </button>

          <button type="button" class="theme-option" data-accent="cobalt">
            <span class="swatch swatch-cobalt"></span>
            <span>
              <span class="theme-option-title">코발트 블루</span>
              <span class="theme-option-desc">차분한 블루·스카이 계열</span>
            </span>
          </button>

          <button type="button" class="theme-option" data-accent="violet">
            <span class="swatch swatch-violet"></span>
            <span>
              <span class="theme-option-title">바이올렛</span>
              <span class="theme-option-desc">부드러운 퍼플·라벤더 계열</span>
            </span>
          </button>

          <button type="button" class="theme-option" data-accent="amber">
            <span class="swatch swatch-amber"></span>
            <span>
              <span class="theme-option-title">앰버</span>
              <span class="theme-option-desc">따뜻한 웜톤·크림 계열</span>
            </span>
          </button>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <h2 class="card-title">데이터 관리</h2>
        </div>
        <div class="setting-row">
          <div>
            <div style="font-size:0.86rem;font-weight:700;">오늘 타이머·식사 기록 초기화</div>
            <div class="meal-detail">신체 정보와 목표 열량은 그대로 유지됩니다.</div>
          </div>
          <button type="button" class="btn-sm btn-danger-outline" id="resetAllBtn">초기화</button>
        </div>
      </div>
    </section>
  </div>

  <nav class="bottom-nav" aria-label="메인 메뉴">
    <button type="button" class="nav-btn active" data-tab="timer">
      <span class="icon">⏱️</span>
      <span>타이머</span>
    </button>
    <button type="button" class="nav-btn" data-tab="goal">
      <span class="icon">🎯</span>
      <span>목표</span>
    </button>
    <button type="button" class="nav-btn" data-tab="status">
      <span class="icon">📊</span>
      <span>현황·추천</span>
    </button>
    <button type="button" class="nav-btn" data-tab="meals">
      <span class="icon">📝</span>
      <span>기록</span>
    </button>
    <button type="button" class="nav-btn" data-tab="settings">
      <span class="icon">⚙️</span>
      <span>설정</span>
    </button>
  </nav>

  <div class="toast" id="toast"></div>

  <script>
    const SERVER_BASE_URL = "https://kcal-2xkv.onrender.com";
    const API_PATHS = {
      estimateNutrition: "/api/estimate-nutrition",
      estimateFromImage: "/api/estimate-from-image",
      recommendMeals: "/api/recommend-meals"
    };

    const apiUrl = (path) => `${SERVER_BASE_URL.replace(/\/+$/, "")}${path}`;

    const ESTIMATE_ENDPOINT = apiUrl(API_PATHS.estimateNutrition);
    const IMAGE_SCAN_ENDPOINT = apiUrl(API_PATHS.estimateFromImage);
    const RECOMMEND_ENDPOINT = apiUrl(API_PATHS.recommendMeals);

    const STORAGE_KEY = "if_nutrition_coach_v9";
    const PROFILE_PERSIST_KEY = "if_persistent_profile_v1";
    const CUSTOM_DB_KEY = "if_custom_food_db_v1";
    const FAVORITES_KEY = "if_favorite_meals_v1";

    const ACCENT_LABELS = {
      emerald: "에메랄드 계열",
      cobalt: "코발트 블루 계열",
      violet: "바이올렛 계열",
      amber: "앰버 계열"
    };

    const MODE_CONFIG = {
      "16:8": { fastHours: 16, eatHours: 8, label: "16:8" },
      "14:10": { fastHours: 14, eatHours: 10, label: "14:10" },
      "12:12": { fastHours: 12, eatHours: 12, label: "12:12" },
      "20:4": { fastHours: 20, eatHours: 4, label: "20:4" }
    };

    const GOAL_CONFIG = {
      cut: { label: "체지방 감량", delta: -400, ratios: { carb: 0.35, protein: 0.35, fat: 0.30 } },
      maintain: { label: "체중 유지", delta: 0, ratios: { carb: 0.45, protein: 0.28, fat: 0.27 } },
      bulk: { label: "근육 증가", delta: 250, ratios: { carb: 0.48, protein: 0.28, fat: 0.24 } }
    };

    const FOOD_DB = [
      { keywords: ["닭가슴살", "수비드 닭가슴살"], label: "닭가슴살 (100g)", kcal: 110, carb: 0, protein: 23, fat: 1.5 },
      { keywords: ["계란", "달걀", "삶은계란"], label: "계란 (1개)", kcal: 72, carb: 0.4, protein: 6.3, fat: 4.8 },
      { keywords: ["삼각김밥", "참치마요"], label: "참치마요 삼각김밥 (1개)", kcal: 210, carb: 33, protein: 5.5, fat: 6.2 },
      { keywords: ["현미밥", "흰밥", "공기밥"], label: "밥 1공기 (약 210g)", kcal: 300, carb: 65, protein: 5.5, fat: 0.8 },
      { keywords: ["고구마", "군고구마", "찐고구마"], label: "고구마 (150g)", kcal: 190, carb: 44, protein: 2.3, fat: 0.3 },
      { keywords: ["그릭요거트", "요거트"], label: "무가당 그릭요거트 (150g)", kcal: 120, carb: 6, protein: 14, fat: 4 },
      { keywords: ["프로틴", "단백질 쉐이크"], label: "단백질 쉐이크 (1스쿱)", kcal: 130, carb: 4, protein: 24, fat: 1.8 }
    ];

    const PRESET_MEALS = [
      { name: "닭가슴살 샐러드 & 고구마", kcal: 480, carb: 44, protein: 42, fat: 12 },
      { name: "연어 포케볼", kcal: 620, carb: 58, protein: 36, fat: 25 },
      { name: "소고기 불고기 & 현미밥 반공기", kcal: 660, carb: 55, protein: 44, fat: 26 },
      { name: "계란 3알 & 그릭요거트·견과류", kcal: 430, carb: 14, protein: 28, fat: 28 }
    ];

    const FALLBACK_BY_CATEGORY = {
      all: [
        {
          id: "fb-conv-1",
          title: "편의점 수비드 닭가슴살 1팩 + 즉석 현미밥 150g",
          kcal: 430, carb: 46, protein: 42, fat: 8,
          tag: "편의점",
          reason: "전자레인지 2분이면 끝나고 단백질이 높아 간편하게 챙기기 좋습니다."
        },
        {
          id: "fb-del-1",
          title: "배달 연어/닭가슴살 포케볼 (소스 절반만)",
          kcal: 580, carb: 54, protein: 36, fat: 22,
          tag: "배달",
          reason: "배달로 시키기 편하면서도 탄단지 비율이 무너지지 않습니다."
        },
        {
          id: "fb-home-1",
          title: "닭가슴살·계란·양배추 덮밥 (현미밥 150g)",
          kcal: 510, carb: 48, protein: 44, fat: 14,
          tag: "집밥·요리",
          reason: "직접 조리할 때 적은 재료로 단백질을 든든하게 채울 수 있습니다."
        }
      ],
      convenience: [
        {
          id: "fb-c-1",
          title: "편의점 훈제 닭가슴살 + 참치마요 삼각김밥 1개",
          kcal: 340, carb: 34, protein: 29, fat: 9,
          tag: "편의점",
          reason: "어디서나 바로 사서 조합할 수 있는 고단백·저부담 한 끼입니다."
        },
        {
          id: "fb-c-2",
          title: "무가당 그릭요거트 + 단백질 음료 + 삶은계란 2알",
          kcal: 380, carb: 16, protein: 40, fat: 14,
          tag: "편의점",
          reason: "조리나 설거지 없이 단백질만 확실하게 보충하기 좋습니다."
        },
        {
          id: "fb-c-3",
          title: "편의점 샐러드 + 닭가슴살 바 + 컵누들(우동맛)",
          kcal: 410, carb: 38, protein: 30, fat: 11,
          tag: "편의점",
          reason: "포만감을 챙기면서 칼로리는 낮게 조절할 수 있는 조합입니다."
        }
      ],
      simple: [
        {
          id: "fb-s-1",
          title: "즉석 컵밥(닭가슴살/불고기) + 계란 1~2알 추가",
          kcal: 470, carb: 56, protein: 26, fat: 14,
          tag: "간편식",
          reason: "전자레인지로 빠르게 해결하면서 부족한 단백질을 채웁니다."
        },
        {
          id: "fb-s-2",
          title: "냉동 닭가슴살 볶음밥 1팩 + 프로틴 쉐이크",
          kcal: 490, carb: 52, protein: 40, fat: 12,
          tag: "간편식",
          reason: "간단히 데워 먹고 탄단지 밸런스도 맞추기 좋은 구성입니다."
        },
        {
          id: "fb-s-3",
          title: "오트밀 40g + 무가당 두유 + 프로틴 1스쿱",
          kcal: 330, carb: 32, protein: 30, fat: 7,
          tag: "간편식",
          reason: "바쁜 날 1분 만에 준비할 수 있는 가벼운 식사입니다."
        }
      ],
      delivery: [
        {
          id: "fb-d-1",
          title: "배달 연어/닭가슴살 포케볼 (소스 절반만)",
          kcal: 580, carb: 54, protein: 36, fat: 22,
          tag: "배달",
          reason: "탄수화물·단백질·지방이 고르게 들어간 대표적인 배달 식단입니다."
        },
        {
          id: "fb-d-2",
          title: "배달 순대국/돼지국밥 (밥 절반, 건더기 위주)",
          kcal: 560, carb: 42, protein: 34, fat: 26,
          tag: "배달",
          reason: "국물과 밥 양만 조절하면 든든한 단백질 보충식이 됩니다."
        },
        {
          id: "fb-d-3",
          title: "배달 구이 치킨(오븐구이) 가슴살·다리살 위주 1/2마리",
          kcal: 620, carb: 18, protein: 56, fat: 34,
          tag: "배달",
          reason: "튀김옷이 없는 구이 메뉴로 고단백을 챙기기 좋습니다."
        }
      ],
      homecook: [
        {
          id: "fb-h-1",
          title: "수비드 닭가슴살 + 채소 볶음 + 현미밥 150g",
          kcal: 520, carb: 48, protein: 48, fat: 12,
          tag: "집밥·요리",
          reason: "간과 지방을 조절해 체성분 관리에 유리한 기본 집밥입니다."
        },
        {
          id: "fb-h-2",
          title: "소고기 우둔살 구이 + 고구마 180g + 시금치나물",
          kcal: 610, carb: 64, protein: 42, fat: 18,
          tag: "집밥·요리",
          reason: "활동 에너지와 단백질을 균형 있게 채우는 집밥 구성입니다."
        },
        {
          id: "fb-h-3",
          title: "두부·계란 스크램블 + 올리브오일 샐러드",
          kcal: 450, carb: 16, protein: 30, fat: 28,
          tag: "집밥·요리",
          reason: "저탄수·고포만감으로 단식 전 저녁에 잘 어울립니다."
        }
      ]
    };

    function loadCustomFoodDB() {
      try {
        const raw = localStorage.getItem(CUSTOM_DB_KEY);
        const list = raw ? JSON.parse(raw) : [];
        return Array.isArray(list) ? list : [];
      } catch {
        return [];
      }
    }

    function loadFavorites() {
      try {
        const raw = localStorage.getItem(FAVORITES_KEY);
        const list = raw ? JSON.parse(raw) : [];
        return Array.isArray(list) ? list : [];
      } catch {
        return [];
      }
    }

    function computeTargetsFromProfile(profile) {
      const w = Math.max(35, Number(profile.weightKg) || 70);
      const h = Math.max(120, Number(profile.heightCm) || 170);
      const a = Math.max(14, Number(profile.age) || 30);
      const factor = Number(profile.activityFactor) || 1.375;
      const goalCfg = GOAL_CONFIG[profile.goal] || GOAL_CONFIG.cut;

      const sexOffset = profile.gender === "female" ? -161 : 5;
      const bmr = Math.round(10 * w + 6.25 * h - 5 * a + sexOffset);
      const tdee = Math.round(bmr * factor);
      const targetKcal = Math.max(1200, tdee + goalCfg.delta);

      return {
        bmr, tdee, targetKcal,
        carbG: Math.round((targetKcal * goalCfg.ratios.carb) / 4),
        proteinG: Math.round((targetKcal * goalCfg.ratios.protein) / 4),
        fatG: Math.round((targetKcal * goalCfg.ratios.fat) / 9)
      };
    }

    function loadPersistentProfile() {
      const fallbackProfile = {
        gender: "male", age: 32, heightCm: 174, weightKg: 74, activityFactor: 1.55, goal: "cut"
      };
      try {
        const raw = localStorage.getItem(PROFILE_PERSIST_KEY);
        const parsed = raw ? JSON.parse(raw) : {};
        const profile = { ...fallbackProfile, ...parsed };
        const calc = computeTargetsFromProfile(profile);
        return {
          profile,
          targets: {
            kcal: calc.targetKcal,
            carbG: calc.carbG,
            proteinG: calc.proteinG,
            fatG: calc.fatG
          }
        };
      } catch {
        const calc = computeTargetsFromProfile(fallbackProfile);
        return {
          profile: fallbackProfile,
          targets: {
            kcal: calc.targetKcal,
            carbG: calc.carbG,
            proteinG: calc.proteinG,
            fatG: calc.fatG
          }
        };
      }
    }

    function savePersistentProfile(profile) {
      try {
        localStorage.setItem(PROFILE_PERSIST_KEY, JSON.stringify(profile));
      } catch {}
    }

    let customFoodDB = loadCustomFoodDB();
    let favoriteMeals = loadFavorites();
    let aiRecommendations = [...FALLBACK_BY_CATEGORY.all];
    let activeEstimateController = null;
    let activeEstimateKind = null;

    function saveCustomFoodDB() {
      try { localStorage.setItem(CUSTOM_DB_KEY, JSON.stringify(customFoodDB)); } catch {}
    }

    function saveFavorites() {
      try { localStorage.setItem(FAVORITES_KEY, JSON.stringify(favoriteMeals)); } catch {}
    }

    function toggleFavoriteMeal(meal) {
      const idx = favoriteMeals.findIndex((f) => f.name === meal.name);
      if (idx >= 0) {
        favoriteMeals.splice(idx, 1);
        showToast("즐겨찾기에서 해제되었습니다.");
      } else {
        favoriteMeals.unshift({
          name: meal.name,
          kcal: Number(meal.kcal) || 0,
          carb: Number(meal.carb) || 0,
          protein: Number(meal.protein) || 0,
          fat: Number(meal.fat) || 0
        });
        favoriteMeals = favoriteMeals.slice(0, 12);
        showToast("즐겨찾기에 추가되었습니다.");
      }
      saveFavorites();
      renderFavorites();
      renderMeals();
    }

    function renderFavorites() {
      const section = document.getElementById("favoritesSection");
      const wrap = document.getElementById("favoriteButtons");
      if (!favoriteMeals.length) {
        section.style.display = "none";
        wrap.innerHTML = "";
        return;
      }
      section.style.display = "block";
      wrap.innerHTML = favoriteMeals
        .map(
          (f, i) => `<button type="button" class="btn-sm" data-fav-idx="${i}">★ ${f.name} (${f.kcal})</button>`
        )
        .join("");

      wrap.querySelectorAll("button[data-fav-idx]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const fav = favoriteMeals[Number(btn.dataset.favIdx)];
          if (!fav) return;
          const mult = Math.max(0.2, Number(document.getElementById("portionInput").value) || 1);
          document.getElementById("mealNameInput").value = fav.name;
          fillNutritionInputs(fav, mult);
          showToast(`'${fav.name}' 입력칸에 채워졌습니다.`);
        });
      });
    }

    function renderSearchHistory() {
      const bar = document.getElementById("searchHistoryBar");
      const wrap = document.getElementById("searchHistoryChips");
      if (!customFoodDB.length) {
        bar.style.display = "none";
        wrap.innerHTML = "";
        return;
      }
      bar.style.display = "block";
      wrap.innerHTML = customFoodDB
        .map((item, idx) => {
          const name = item.keywords?.[0] || item.label || "메뉴";
          return `<span class="history-chip">
            <span data-fill-history="${idx}" style="cursor:pointer;">${name} (${item.kcal})</span>
            <button type="button" data-del-history="${idx}" aria-label="${name} 삭제">×</button>
          </span>`;
        })
        .join("");

      wrap.querySelectorAll("[data-fill-history]").forEach((el) => {
        el.addEventListener("click", () => {
          const item = customFoodDB[Number(el.dataset.fillHistory)];
          if (!item) return;
          const mult = Math.max(0.2, Number(document.getElementById("portionInput").value) || 1);
          document.getElementById("mealNameInput").value = item.keywords?.[0] || "";
          fillNutritionInputs(item, mult);
        });
      });

      wrap.querySelectorAll("[data-del-history]").forEach((btn) => {
        btn.addEventListener("click", (e) => {
          e.stopPropagation();
          const idx = Number(btn.dataset.delHistory);
          customFoodDB.splice(idx, 1);
          saveCustomFoodDB();
          renderPresetsAndDatalist();
          renderSearchHistory();
          showToast("저장된 검색·분석 기록이 삭제되었습니다.");
        });
      });
    }

    function upsertLocalFood({ name, kcal, carb, protein, fat }) {
      const cleanName = String(name || "").trim();
      if (!cleanName) return;
      const entry = {
        keywords: [cleanName],
        label: `${cleanName} (1배율)`,
        kcal: Math.max(1, Math.round(Number(kcal) || 0)),
        carb: Math.max(0, Math.round((Number(carb) || 0) * 10) / 10),
        protein: Math.max(0, Math.round((Number(protein) || 0) * 10) / 10),
        fat: Math.max(0, Math.round((Number(fat) || 0) * 10) / 10),
        isCustom: true
      };
      const lower = cleanName.toLowerCase();
      const idx = customFoodDB.findIndex((item) => (item.keywords?.[0] || "").toLowerCase() === lower);
      if (idx >= 0) customFoodDB[idx] = entry;
      else customFoodDB.unshift(entry);
      customFoodDB = customFoodDB.slice(0, 20);
      saveCustomFoodDB();
      renderPresetsAndDatalist();
      renderSearchHistory();
    }

    function findFoodInDB(query) {
      const q = String(query || "").trim().toLowerCase();
      if (!q) return null;
      const combined = [...customFoodDB, ...FOOD_DB];
      return (
        combined.find((item) =>
          (item.keywords || []).some((kw) => q.includes(kw.toLowerCase()) || kw.toLowerCase().includes(q))
        ) || null
      );
    }

    function defaultState() {
      const persisted = loadPersistentProfile();
      return {
        theme: "light",
        accentColor: "emerald",
        timerSkin: "classic",
        recCategory: "all",
        mode: "16:8",
        phase: "eating",
        secondsRemaining: 0,
        isRunning: false,
        alarmEnabled: true,
        remainingMeals: 1,
        profile: persisted.profile,
        targets: persisted.targets,
        meals: []
      };
    }

    function loadState() {
      const persisted = loadPersistentProfile();
      try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (!raw) return defaultState();
        const parsed = JSON.parse(raw);
        const base = defaultState();
        const mergedProfile = { ...base.profile, ...(parsed.profile || {}), ...persisted.profile };
        const calc = computeTargetsFromProfile(mergedProfile);
        const validCats = ["all", "convenience", "simple", "delivery", "homecook"];
        const validAccents = ["emerald", "cobalt", "violet", "amber"];
        return {
          ...base,
          ...parsed,
          theme: parsed.theme === "dark" ? "dark" : "light",
          accentColor: validAccents.includes(parsed.accentColor) ? parsed.accentColor : "emerald",
          timerSkin: ["classic", "ring", "neon"].includes(parsed.timerSkin) ? parsed.timerSkin : "classic",
          recCategory: validCats.includes(parsed.recCategory) ? parsed.recCategory : "all",
          isRunning: typeof parsed.isRunning === "boolean" ? parsed.isRunning : false,
          alarmEnabled: typeof parsed.alarmEnabled === "boolean" ? parsed.alarmEnabled : true,
          profile: mergedProfile,
          targets: {
            kcal: calc.targetKcal,
            carbG: calc.carbG,
            proteinG: calc.proteinG,
            fatG: calc.fatG
          },
          meals: Array.isArray(parsed.meals) ? parsed.meals : []
        };
      } catch {
        return defaultState();
      }
    }

    let state = loadState();
    aiRecommendations = [...(FALLBACK_BY_CATEGORY[state.recCategory] || FALLBACK_BY_CATEGORY.all)];
    let audioCtx = null;

    function saveState() {
      try { localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); } catch {}
    }

    function applyTheme() {
      if (state.theme === "dark") {
        document.body.setAttribute("data-theme", "dark");
        document.getElementById("themeToggleBtn").textContent = "☀️ 라이트";
      } else {
        document.body.removeAttribute("data-theme");
        document.getElementById("themeToggleBtn").textContent = "🌙 다크";
      }

      const accent = state.accentColor || "emerald";
      document.body.setAttribute("data-accent", accent);
      document.querySelectorAll("#accentPicker .theme-option").forEach((opt) => {
        opt.classList.toggle("active", opt.dataset.accent === accent);
      });
      const badge = document.getElementById("currentThemeBadge");
      if (badge) badge.textContent = ACCENT_LABELS[accent] || "에메랄드 계열";
    }

    function renderCategoryButtons() {
      document.querySelectorAll("#recCategoryButtons button").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.cat === state.recCategory);
      });
    }

    function showToast(msg) {
      const el = document.getElementById("toast");
      el.textContent = msg;
      el.classList.add("show");
      clearTimeout(showToast._t);
      showToast._t = setTimeout(() => el.classList.remove("show"), 3200);
    }

    function ensureAudioContext() {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return null;
      if (!audioCtx) audioCtx = new Ctx();
      if (audioCtx.state === "suspended") {
        audioCtx.resume().catch(() => {});
      }
      return audioCtx;
    }

    function playMealAlarmSound() {
      if (!state.alarmEnabled) return;
      const ctx = ensureAudioContext();
      if (!ctx) return;

      const notes = [523.25, 659.25, 783.99, 1046.5];
      notes.forEach((freq, idx) => {
        const start = ctx.currentTime + idx * 0.16;
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "triangle";
        osc.frequency.setValueAtTime(freq, start);

        gain.gain.setValueAtTime(0.001, start);
        gain.gain.exponentialRampToValueAtTime(0.18, start + 0.03);
        gain.gain.exponentialRampToValueAtTime(0.001, start + 0.28);

        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(start);
        osc.stop(start + 0.3);
      });
    }

    function requestAndTriggerMealNotification() {
      const title = "식사 시간 시작 알람!";
      const body = "공복 시간이 끝났습니다. 목표 탄단지에 맞춰 식사해 보세요.";
      showToast("🍽️ 공복 종료! 식사 시간 알람이 울렸습니다.");

      if ("Notification" in window) {
        if (Notification.permission === "granted") {
          try { new Notification(title, { body }); } catch {}
        } else if (Notification.permission === "default") {
          Notification.requestPermission().then((perm) => {
            if (perm === "granted") {
              try { new Notification(title, { body }); } catch {}
            }
          }).catch(() => {});
        }
      }
    }

    function triggerMealTimeAlarm() {
      playMealAlarmSound();
      requestAndTriggerMealNotification();
    }

    function setEstimateStatus(msg) {
      document.getElementById("estimateStatusBox").innerHTML = msg;
    }

    function setRecommendStatus(msg) {
      document.getElementById("recommendStatusBox").innerHTML = msg;
    }

    function fillNutritionInputs({ kcal, carb, protein, fat }, mult = 1) {
      const r1 = (v) => Math.max(0, Math.round((Number(v) || 0) * mult * 10) / 10);
      document.getElementById("mealKcalInput").value = Math.max(1, Math.round((Number(kcal) || 0) * mult));
      document.getElementById("mealCarbInput").value = r1(carb);
      document.getElementById("mealProteinInput").value = r1(protein);
      document.getElementById("mealFatInput").value = r1(fat);
    }

    function cancelActiveEstimate() {
      if (activeEstimateController) {
        activeEstimateController.abort();
        activeEstimateController = null;
      }
    }

    function setEstimateButtonsState(mode) {
      const aiBtn = document.getElementById("aiEstimateBtn");
      const photoBtn = document.getElementById("photoEstimateBtn");
      const recBtn = document.getElementById("aiRecommendBtn");

      aiBtn.classList.remove("btn-stop");
      photoBtn.classList.remove("btn-stop");
      recBtn.classList.remove("btn-stop");

      if (mode === "idle") {
        aiBtn.disabled = false;
        aiBtn.textContent = "영양 스마트 분석";
        photoBtn.disabled = false;
        photoBtn.textContent = "📷 사진 스캔";
        recBtn.disabled = false;
        recBtn.textContent = "맞춤 식단 추천";
      } else if (mode === "name") {
        aiBtn.disabled = false;
        aiBtn.textContent = "⏹ 분석 중지";
        aiBtn.classList.add("btn-stop");
        photoBtn.disabled = true;
        photoBtn.textContent = "📷 사진 스캔";
        recBtn.disabled = true;
      } else if (mode === "photo") {
        aiBtn.disabled = true;
        aiBtn.textContent = "영양 스마트 분석";
        photoBtn.disabled = false;
        photoBtn.textContent = "⏹ 스캔 중지";
        photoBtn.classList.add("btn-stop");
        recBtn.disabled = true;
      } else if (mode === "recommend") {
        aiBtn.disabled = true;
        photoBtn.disabled = true;
        recBtn.disabled = false;
        recBtn.textContent = "⏹ 추천 중지";
        recBtn.classList.add("btn-stop");
      }
    }

    function compressImageToBase64(file, maxWidth = 1400, quality = 0.86) {
      return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => {
          const img = new Image();
          img.onload = () => {
            const scale = img.width > maxWidth ? maxWidth / img.width : 1;
            const canvas = document.createElement("canvas");
            canvas.width = Math.max(1, Math.round(img.width * scale));
            canvas.height = Math.max(1, Math.round(img.height * scale));
            const ctx = canvas.getContext("2d");
            ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
            const dataUrl = canvas.toDataURL("image/jpeg", quality);
            const base64 = dataUrl.split(",")[1] || "";
            resolve({ imageBase64: base64, mimeType: "image/jpeg", previewUrl: dataUrl });
          };
          img.onerror = () => reject(new Error("이미지를 읽을 수 없습니다."));
          img.src = reader.result;
        };
        reader.onerror = () => reject(new Error("파일을 열 수 없습니다."));
        reader.readAsDataURL(file);
      });
    }

    function clearPhotoSelection() {
      document.getElementById("foodPhotoInput").value = "";
      document.getElementById("photoPreviewWrap").classList.remove("show");
      document.getElementById("photoPreviewImg").removeAttribute("src");
    }

    async function handlePhotoSelected(file) {
      if (!file) return;
      if (activeEstimateKind === "photo") {
        cancelActiveEstimate();
        return;
      }
      if (activeEstimateKind) return;

      const portion = Math.max(0.2, Math.min(10, Number(document.getElementById("portionInput").value) || 1));
      const hintName = document.getElementById("mealNameInput").value.trim();

      activeEstimateKind = "photo";
      activeEstimateController = new AbortController();
      setEstimateButtonsState("photo");
      setEstimateStatus(`'${file.name}' 압축 및 스캔 중... (중지: <strong>⏹ 스캔 중지</strong>)`);

      try {
        const { imageBase64, mimeType, previewUrl } = await compressImageToBase64(file, 1400, 0.86);
        if (activeEstimateController.signal.aborted) {
          throw new DOMException("Aborted", "AbortError");
        }

        document.getElementById("photoPreviewImg").src = previewUrl;
        document.getElementById("photoFileName").textContent = file.name || "업로드 사진";
        document.getElementById("photoPreviewWrap").classList.add("show");
        setEstimateStatus(`'${file.name}' 영양 분석 중...`);

        const res = await fetch(IMAGE_SCAN_ENDPOINT, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ imageBase64, mimeType, foodName: hintName, portion }),
          signal: activeEstimateController.signal
        });

        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.error || `요청 실패 (${res.status})`);
        }

        if (data.name) {
          document.getElementById("mealNameInput").value = data.name;
        }

        upsertLocalFood({
          name: data.name || hintName || "스캔 인식 식사",
          kcal: data.kcal,
          carb: data.carb,
          protein: data.protein,
          fat: data.fat
        });

        fillNutritionInputs(data, portion);
        setEstimateStatus(
          `<strong>스캔 완료</strong> (${data.name || "식사"} × ${portion}) · ${data.note || "1인분 기준"}`
        );
        showToast("사진 영양성분 스캔 완료!");
      } catch (err) {
        if (err.name === "AbortError") {
          setEstimateStatus("사진 스캔을 중지했습니다.");
          showToast("사진 스캔이 중지되었습니다.");
        } else {
          setEstimateStatus(`사진 스캔 오류: ${err.message}`);
          showToast("사진 스캔에 실패했습니다.");
        }
      } finally {
        activeEstimateController = null;
        activeEstimateKind = null;
        setEstimateButtonsState("idle");
      }
    }

    async function handleAIEstimate() {
      if (activeEstimateKind === "name") {
        cancelActiveEstimate();
        return;
      }
      if (activeEstimateKind) return;

      const foodName = document.getElementById("mealNameInput").value.trim();
      const portion = Math.max(0.2, Math.min(10, Number(document.getElementById("portionInput").value) || 1));

      if (!foodName) {
        showToast("음식·제품명을 먼저 입력해 주세요.");
        return;
      }

      const matched = findFoodInDB(foodName);
      if (matched) {
        fillNutritionInputs(matched, portion);
        setEstimateStatus(
          `<strong>저장 메뉴 반영</strong> (${matched.label} × ${portion})`
        );
        showToast("저장된 메뉴에서 즉시 불러왔습니다!");
        return;
      }

      activeEstimateKind = "name";
      activeEstimateController = new AbortController();
      setEstimateButtonsState("name");
      setEstimateStatus(`'${foodName}' 영양 분석 중...`);

      try {
        const res = await fetch(ESTIMATE_ENDPOINT, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ foodName, portion }),
          signal: activeEstimateController.signal
        });

        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.error || `요청 실패 (${res.status})`);
        }

        const baseKcal = Number(data.kcal) || 0;
        const baseCarb = Number(data.carb) || 0;
        const baseProtein = Number(data.protein) || 0;
        const baseFat = Number(data.fat) || 0;

        upsertLocalFood({
          name: foodName,
          kcal: baseKcal,
          carb: baseCarb,
          protein: baseProtein,
          fat: baseFat
        });

        fillNutritionInputs({ kcal: baseKcal, carb: baseCarb, protein: baseProtein, fat: baseFat }, portion);
        setEstimateStatus(
          `<strong>분석 완료</strong> ('${foodName}' × ${portion}) · ${data.note || "1회 제공량 기준"}`
        );
        showToast("영양성분이 입력칸에 채워졌습니다.");
      } catch (err) {
        if (err.name === "AbortError") {
          setEstimateStatus("영양 분석을 중지했습니다.");
          showToast("영양 분석이 중지되었습니다.");
        } else {
          setEstimateStatus(`영양 분석 오류: ${err.message}`);
          showToast("영양 분석에 실패했습니다.");
        }
      } finally {
        activeEstimateController = null;
        activeEstimateKind = null;
        setEstimateButtonsState("idle");
      }
    }

    async function handleAIRecommend() {
      if (activeEstimateKind === "recommend") {
        cancelActiveEstimate();
        return;
      }
      if (activeEstimateKind) return;

      const consumed = getConsumedTotals();
      const t = state.targets;
      const splits = Math.max(1, Number(state.remainingMeals) || 1);
      const remKcal = Math.round(t.kcal - consumed.kcal);
      const remCarb = Math.round((t.carbG - consumed.carb) * 10) / 10;
      const remProtein = Math.round((t.proteinG - consumed.protein) * 10) / 10;
      const remFat = Math.round((t.fatG - consumed.fat) * 10) / 10;

      const perMealKcal = Math.max(0, Math.round(remKcal / splits));
      const perMealCarb = Math.max(0, Math.round((remCarb / splits) * 10) / 10);
      const perMealProtein = Math.max(0, Math.round((remProtein / splits) * 10) / 10);
      const perMealFat = Math.max(0, Math.round((remFat / splits) * 10) / 10);

      activeEstimateKind = "recommend";
      activeEstimateController = new AbortController();
      setEstimateButtonsState("recommend");
      setRecommendStatus(
        `남은 ${remKcal} kcal · 탄 ${remCarb}g · 단 ${remProtein}g · 지 ${remFat}g 기준 추천 생성 중...`
      );

      try {
        const res = await fetch(RECOMMEND_ENDPOINT, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            remainingKcal: remKcal,
            remainingCarb: remCarb,
            remainingProtein: remProtein,
            remainingFat: remFat,
            perMealKcal,
            perMealCarb,
            perMealProtein,
            perMealFat,
            remainingMeals: splits,
            goalLabel: (GOAL_CONFIG[state.profile.goal] || GOAL_CONFIG.cut).label,
            phase: state.phase,
            recentMeals: state.meals.slice(0, 5),
            category: state.recCategory || "all"
          }),
          signal: activeEstimateController.signal
        });

        const data = await res.json();
        if (!res.ok || !Array.isArray(data.recommendations) || !data.recommendations.length) {
          throw new Error(data.error || "추천 응답이 올바르지 않습니다.");
        }

        aiRecommendations = data.recommendations;
        renderRecommendationCards();
        setRecommendStatus(
          `<strong>추천 완료</strong> (${data.category || "전체"} · 남은 ${remKcal} kcal)`
        );
        showToast("현황 기반 맞춤 식단이 업데이트되었습니다.");
      } catch (err) {
        if (err.name === "AbortError") {
          setRecommendStatus("맞춤 식단 추천을 중지했습니다.");
          showToast("식단 추천이 중지되었습니다.");
        } else {
          setRecommendStatus(`추천 오류(${err.message})로 기본 식단을 표시합니다.`);
          renderRecommendationCards();
          showToast("맞춤 식단을 불러오지 못해 기본 추천을 표시합니다.");
        }
      } finally {
        activeEstimateController = null;
        activeEstimateKind = null;
        setEstimateButtonsState("idle");
      }
    }

    function switchTab(tabName) {
      document.querySelectorAll(".tab-panel").forEach((panel) => {
        panel.classList.toggle("active", panel.id === `tab-${tabName}`);
      });
      document.querySelectorAll(".bottom-nav .nav-btn").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.tab === tabName);
      });
      window.scrollTo({ top: 0, behavior: "smooth" });
    }

    function formatHMS(totalSec) {
      const s = Math.max(0, Math.floor(totalSec));
      const h = String(Math.floor(s / 3600)).padStart(2, "0");
      const m = String(Math.floor((s % 3600) / 60)).padStart(2, "0");
      const sec = String(s % 60).padStart(2, "0");
      return `${h}:${m}:${sec}`;
    }

    function getPhaseTotalSeconds() {
      const cfg = MODE_CONFIG[state.mode] || MODE_CONFIG["16:8"];
      return (state.phase === "fasting" ? cfg.fastHours : cfg.eatHours) * 3600;
    }

    function renderTimer() {
      const totalSec = getPhaseTotalSeconds();
      const rem = Math.max(0, state.secondsRemaining);
      const elapsed = rem > 0 ? Math.min(totalSec, Math.max(0, totalSec - rem)) : 0;
      const pct = totalSec > 0 ? Math.min(100, Math.round((elapsed / totalSec) * 100)) : 0;

      const isFast = state.phase === "fasting";
      const badge = document.getElementById("phaseBadge");
      badge.textContent = isFast ? "공복 진행 중" : "식사 가능 시간";
      badge.className = `badge ${isFast ? "badge-fast" : "badge-eat"}`;

      const timerBox = document.getElementById("timerBox");
      timerBox.classList.remove("skin-classic", "skin-ring", "skin-neon", "is-fast");
      timerBox.classList.add(`skin-${state.timerSkin}`);
      if (isFast) timerBox.classList.add("is-fast");

      const hms = formatHMS(rem);
      document.getElementById("headerSubText").textContent =
        `${state.mode} · 목표 ${state.targets.kcal.toLocaleString()} kcal`;
      document.getElementById("phaseLabel").textContent =
        `${state.mode} 모드 · ${isFast ? "공복" : "식사 창"}${rem === 0 ? " (대기 중)" : state.isRunning ? " 진행 중" : " (일시정지)"}`;
      document.getElementById("timerClock").textContent = hms;
      document.getElementById("ringClock").textContent = hms;

      if (rem > 0 && state.isRunning) {
        const endDate = new Date(Date.now() + rem * 1000);
        const hh = String(endDate.getHours()).padStart(2, "0");
        const mm = String(endDate.getMinutes()).padStart(2, "0");
        document.getElementById("endTimeText").textContent =
          `${isFast ? "식사 시작" : "공복 전환"} 예정: ${hh}:${mm}`;
      } else if (rem > 0) {
        document.getElementById("endTimeText").textContent = "일시정지됨 (재개를 누르면 이어갑니다)";
      } else {
        document.getElementById("endTimeText").textContent = "00:00:00 대기 중 (시작 버튼을 누르면 출발합니다)";
      }

      const bar = document.getElementById("timerProgress");
      bar.style.width = `${pct}%`;
      bar.className = `progress-fill ${isFast ? "fast" : ""}`;
      document.getElementById("progressPercentText").textContent = `${pct}% 완료`;
      document.getElementById("ringPercentText").textContent = `${pct}% 완료`;

      const circumference = 2 * Math.PI * 88;
      const ringFg = document.getElementById("ringFg");
      ringFg.setAttribute("stroke-dasharray", String(circumference));
      ringFg.setAttribute("stroke-dashoffset", String(circumference * (1 - pct / 100)));
      ringFg.classList.toggle("fast", isFast);

      document.getElementById("togglePhaseBtn").textContent =
        isFast ? "식사 모드로 전환" : "공복 모드로 전환";
      document.getElementById("pauseResumeBtn").textContent =
        state.isRunning ? "일시정지" : (rem === 0 ? "시작" : "재개");

      const alarmBtn = document.getElementById("toggleAlarmBtn");
      alarmBtn.textContent = state.alarmEnabled ? "알람 켜짐" : "알람 꺼짐";
      alarmBtn.classList.toggle("active", Boolean(state.alarmEnabled));
      document.getElementById("alarmStatusText").textContent = state.alarmEnabled
        ? "공복이 끝나 식사 시간이 되면 소리와 알림이 울립니다."
        : "알람이 꺼져 있습니다. 켜짐으로 바꾸면 식사 시간에 알립니다.";

      document.querySelectorAll("#skinButtons button").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.skin === state.timerSkin);
      });
      document.querySelectorAll("#modeButtons button").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.mode === state.mode);
      });
      document.querySelectorAll("#mealSplitButtons button").forEach((btn) => {
        btn.classList.toggle("active", Number(btn.dataset.splits) === Number(state.remainingMeals));
      });
    }

    function syncProfileInputs() {
      document.getElementById("genderInput").value = state.profile.gender;
      document.getElementById("ageInput").value = state.profile.age;
      document.getElementById("heightInput").value = state.profile.heightCm;
      document.getElementById("weightInput").value = state.profile.weightKg;
      document.getElementById("activityInput").value = String(state.profile.activityFactor);
      document.getElementById("goalInput").value = state.profile.goal;
    }

    function renderProfileCalculator() {
      const calc = computeTargetsFromProfile(state.profile);
      const goalCfg = GOAL_CONFIG[state.profile.goal] || GOAL_CONFIG.cut;

      document.getElementById("goalBadge").textContent = goalCfg.label;
      document.getElementById("bmrVal").textContent = `${calc.bmr.toLocaleString()} kcal`;
      document.getElementById("tdeeVal").textContent = `${calc.tdee.toLocaleString()} kcal`;
      document.getElementById("calcTargetVal").textContent = `${calc.targetKcal.toLocaleString()} kcal`;
      document.getElementById("calcMacroPreview").textContent =
        `탄수화물 ${calc.carbG}g · 단백질 ${calc.proteinG}g · 지방 ${calc.fatG}g (자동 유지 중)`;
    }

    function persistProfileChanges({ notify = false } = {}) {
      const calc = computeTargetsFromProfile(state.profile);
      state.targets = {
        kcal: calc.targetKcal,
        carbG: calc.carbG,
        proteinG: calc.proteinG,
        fatG: calc.fatG
      };
      savePersistentProfile(state.profile);
      saveState();
      renderProfileCalculator();
      renderTimer();
      renderNutritionStatus();
      if (notify) {
        showToast(`신체 정보·목표(${calc.targetKcal.toLocaleString()} kcal)가 저장되어 계속 유지됩니다.`);
      }
    }

    function getConsumedTotals() {
      return state.meals.reduce(
        (acc, m) => {
          acc.kcal += Number(m.kcal) || 0;
          acc.carb += Number(m.carb) || 0;
          acc.protein += Number(m.protein) || 0;
          acc.fat += Number(m.fat) || 0;
          return acc;
        },
        { kcal: 0, carb: 0, protein: 0, fat: 0 }
      );
    }

    function renderRecommendationCards() {
      const grid = document.getElementById("recommendationsGrid");
      grid.innerHTML = aiRecommendations
        .map(
          (rec, idx) => `
          <article class="rec-card ${idx === 0 ? "top-pick" : ""}">
            <div>
              <span class="badge ${idx === 0 ? "badge-eat" : "badge-info"}">${idx === 0 ? "추천 1순위 · " : ""}${rec.tag}</span>
              <h3 class="rec-title">${rec.title}</h3>
              <p class="rec-reason">${rec.reason}</p>
            </div>
            <div class="rec-macros">${rec.kcal} kcal · 탄 ${rec.carb}g · 단 ${rec.protein}g · 지 ${rec.fat}g</div>
            <button type="button" class="btn-primary btn-sm" style="width:100%;" data-rec-id="${rec.id}">
              이 식단으로 기록하기
            </button>
          </article>
        `
        )
        .join("");

      grid.querySelectorAll("button[data-rec-id]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const chosen = aiRecommendations.find((m) => m.id === btn.dataset.recId);
          if (!chosen) return;
          addMealRecord({
            name: chosen.title, kcal: chosen.kcal, carb: chosen.carb, protein: chosen.protein, fat: chosen.fat
          });
        });
      });
    }

    function renderNutritionStatus() {
      const consumed = getConsumedTotals();
      const t = state.targets;

      const remKcal = Math.round(t.kcal - consumed.kcal);
      const remCarb = Math.round((t.carbG - consumed.carb) * 10) / 10;
      const remProtein = Math.round((t.proteinG - consumed.protein) * 10) / 10;
      const remFat = Math.round((t.fatG - consumed.fat) * 10) / 10;

      const setBar = (barId, ratioId, remId, cur, target, unit) => {
        const pct = target > 0 ? Math.min(100, Math.round((cur / target) * 100)) : 0;
        const diff = Math.round((target - cur) * 10) / 10;
        document.getElementById(barId).style.width = `${pct}%`;
        document.getElementById(ratioId).textContent = `${Math.round(cur)}/${Math.round(target)}${unit === "kcal" ? "" : unit}`;
        document.getElementById(remId).textContent =
          diff >= 0 ? `남음: ${diff.toLocaleString()} ${unit}` : `${Math.abs(diff).toLocaleString()} ${unit} 초과`;
      };

      setBar("kcalBar", "kcalRatioText", "kcalRemainText", consumed.kcal, t.kcal, "kcal");
      setBar("carbBar", "carbRatioText", "carbRemainText", consumed.carb, t.carbG, "g");
      setBar("proteinBar", "proteinRatioText", "proteinRemainText", consumed.protein, t.proteinG, "g");
      setBar("fatBar", "fatRatioText", "fatRemainText", consumed.fat, t.fatG, "g");

      const splits = Math.max(1, Number(state.remainingMeals) || 1);
      const perKcal = Math.max(0, Math.round(remKcal / splits));
      const perCarb = Math.max(0, Math.round((remCarb / splits) * 10) / 10);
      const perProtein = Math.max(0, Math.round((remProtein / splits) * 10) / 10);
      const perFat = Math.max(0, Math.round((remFat / splits) * 10) / 10);

      document.getElementById("perMealText").textContent =
        `${splits}끼 기준 한 끼: ${perKcal.toLocaleString()} kcal · 탄 ${perCarb}g / 단 ${perProtein}g / 지 ${perFat}g`;

      const proteinDefRatio = t.proteinG > 0 ? remProtein / t.proteinG : 0;
      const carbDefRatio = t.carbG > 0 ? remCarb / t.carbG : 0;
      const fatDefRatio = t.fatG > 0 ? remFat / t.fatG : 0;

      let focusLabel = "균형 맞춤";
      if (remKcal <= 350 || (state.phase === "eating" && state.secondsRemaining > 0 && state.secondsRemaining <= 3600)) {
        focusLabel = "가벼운 마무리";
      } else if (proteinDefRatio >= Math.max(carbDefRatio, fatDefRatio) && proteinDefRatio > 0.2) {
        focusLabel = "단백질 우선";
      } else if (carbDefRatio >= fatDefRatio && carbDefRatio > 0.25) {
        focusLabel = "탄수화물 우선";
      } else if (fatDefRatio > 0.25) {
        focusLabel = "지방·포만감 우선";
      }

      document.getElementById("deficitFocusBadge").textContent = focusLabel;
    }

    function addMealRecord({ name, kcal, carb, protein, fat }) {
      const now = new Date();
      const time = `${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}`;
      state.meals.unshift({
        id: `meal-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        name: String(name).trim(),
        kcal: Number(kcal) || 0,
        carb: Number(carb) || 0,
        protein: Number(protein) || 0,
        fat: Number(fat) || 0,
        time
      });
      saveState();
      renderMeals();
      renderNutritionStatus();
      showToast(`'${name}' 기록 완료`);
    }

    function renderMeals() {
      const list = document.getElementById("mealList");
      if (!state.meals.length) {
        list.innerHTML = `<div class="empty-msg">오늘 기록된 식사가 없습니다.</div>`;
        return;
      }

      list.innerHTML = state.meals
        .map((m) => {
          const isFav = favoriteMeals.some((f) => f.name === m.name);
          return `
          <li class="meal-item">
            <div>
              <div class="meal-name">${m.name}</div>
              <div class="meal-detail">${m.time} · <strong>${m.kcal} kcal</strong> · 탄 ${m.carb}g · 단 ${m.protein}g · 지 ${m.fat}g</div>
            </div>
            <div class="item-actions">
              <button type="button" class="btn-sm" data-fav-id="${m.id}">${isFav ? "★" : "☆"}</button>
              <button type="button" class="btn-sm btn-danger-outline" data-del-id="${m.id}">삭제</button>
            </div>
          </li>
        `;
        })
        .join("");

      list.querySelectorAll("button[data-fav-id]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const meal = state.meals.find((m) => m.id === btn.dataset.favId);
          if (meal) toggleFavoriteMeal(meal);
        });
      });

      list.querySelectorAll("button[data-del-id]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.meals = state.meals.filter((m) => m.id !== btn.dataset.delId);
          saveState();
          renderMeals();
          renderNutritionStatus();
          showToast("식사 기록 삭제됨");
        });
      });
    }

    function renderPresetsAndDatalist() {
      const wrap = document.getElementById("presetButtons");
      wrap.innerHTML = PRESET_MEALS.map(
        (p, i) => `<button type="button" class="btn-sm" data-preset-idx="${i}">+${p.name.split(" ")[0]} (${p.kcal})</button>`
      ).join("");

      wrap.querySelectorAll("button[data-preset-idx]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const p = PRESET_MEALS[Number(btn.dataset.presetIdx)];
          if (p) addMealRecord(p);
        });
      });

      const combined = [...customFoodDB, ...FOOD_DB];
      const dl = document.getElementById("foodDatalist");
      dl.innerHTML = combined
        .map((f) => `<option value="${f.keywords[0]}">${f.label} (${f.kcal}kcal)</option>`)
        .join("");
    }

    function bindEvents() {
      document.querySelectorAll("#accentPicker .theme-option").forEach((opt) => {
        opt.addEventListener("click", () => {
          state.accentColor = opt.dataset.accent || "emerald";
          saveState();
          applyTheme();
          showToast(`테마 적용: ${ACCENT_LABELS[state.accentColor] || "에메랄드 계열"}`);
        });
      });

      document.getElementById("themeToggleBtn").addEventListener("click", () => {
        state.theme = state.theme === "dark" ? "light" : "dark";
        saveState();
        applyTheme();
        showToast(state.theme === "dark" ? "다크 테마 적용" : "라이트 테마 적용");
      });

      document.querySelectorAll("#skinButtons button").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.timerSkin = btn.dataset.skin;
          saveState();
          renderTimer();
          showToast(`타이머 디자인 변경: ${btn.textContent}`);
        });
      });

      document.querySelectorAll("#recCategoryButtons button").forEach((btn) => {
        btn.addEventListener("click", () => {
          const cat = btn.dataset.cat || "all";
          state.recCategory = cat;
          saveState();
          renderCategoryButtons();
          aiRecommendations = [...(FALLBACK_BY_CATEGORY[cat] || FALLBACK_BY_CATEGORY.all)];
          renderRecommendationCards();
          showToast(`추천 카테고리: ${btn.textContent}`);
        });
      });

      document.querySelectorAll(".bottom-nav .nav-btn").forEach((btn) => {
        btn.addEventListener("click", () => switchTab(btn.dataset.tab));
      });

      document.querySelectorAll("#modeButtons button").forEach((btn) => {
        btn.addEventListener("click", () => {
          ensureAudioContext();
          state.mode = btn.dataset.mode;
          state.secondsRemaining = 0;
          state.isRunning = false;
          saveState();
          renderTimer();
          showToast(`${state.mode} 모드 선택됨 (시작 버튼을 눌러 출발)`);
        });
      });

      document.getElementById("togglePhaseBtn").addEventListener("click", () => {
        ensureAudioContext();
        if ("Notification" in window && Notification.permission === "default") {
          Notification.requestPermission().catch(() => {});
        }
        state.phase = state.phase === "fasting" ? "eating" : "fasting";
        state.secondsRemaining = getPhaseTotalSeconds();
        state.isRunning = true;
        saveState();
        renderTimer();
        renderNutritionStatus();
        showToast(state.phase === "fasting" ? "공복 타이머 시작" : "식사 타이머 시작");
      });

      document.getElementById("pauseResumeBtn").addEventListener("click", () => {
        ensureAudioContext();
        if (!state.isRunning && state.secondsRemaining <= 0) {
          state.secondsRemaining = getPhaseTotalSeconds();
          state.isRunning = true;
          showToast(state.phase === "fasting" ? "공복 타이머를 시작합니다." : "식사 타이머를 시작합니다.");
        } else {
          state.isRunning = !state.isRunning;
        }
        saveState();
        renderTimer();
      });

      document.getElementById("resetPhaseBtn").addEventListener("click", () => {
        ensureAudioContext();
        state.secondsRemaining = 0;
        state.isRunning = false;
        saveState();
        renderTimer();
        showToast("구간 타이머 00:00:00 정지 (시작을 누르면 출발)");
      });

      document.getElementById("toggleAlarmBtn").addEventListener("click", () => {
        ensureAudioContext();
        state.alarmEnabled = !state.alarmEnabled;
        if (state.alarmEnabled && "Notification" in window && Notification.permission === "default") {
          Notification.requestPermission().catch(() => {});
        }
        saveState();
        renderTimer();
        showToast(state.alarmEnabled ? "식사 시간 알람이 켜졌습니다." : "식사 시간 알람이 꺼졌습니다.");
      });

      document.getElementById("testAlarmBtn").addEventListener("click", () => {
        ensureAudioContext();
        playMealAlarmSound();
        showToast("🔔 식사 시간 알람 소리 테스트");
      });

      document.querySelectorAll("#mealSplitButtons button").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.remainingMeals = Number(btn.dataset.splits);
          saveState();
          renderTimer();
          renderNutritionStatus();
        });
      });

      ["genderInput", "ageInput", "heightInput", "weightInput", "activityInput", "goalInput"].forEach((id) => {
        document.getElementById(id).addEventListener("change", () => {
          state.profile.gender = document.getElementById("genderInput").value;
          state.profile.age = Number(document.getElementById("ageInput").value) || 30;
          state.profile.heightCm = Number(document.getElementById("heightInput").value) || 170;
          state.profile.weightKg = Number(document.getElementById("weightInput").value) || 70;
          state.profile.activityFactor = Number(document.getElementById("activityInput").value) || 1.375;
          state.profile.goal = document.getElementById("goalInput").value;
          persistProfileChanges({ notify: true });
        });
      });

      document.getElementById("clearAllSearchHistoryBtn").addEventListener("click", () => {
        customFoodDB = [];
        saveCustomFoodDB();
        renderPresetsAndDatalist();
        renderSearchHistory();
        showToast("저장된 검색·분석 기록이 모두 삭제되었습니다.");
      });

      document.getElementById("aiRecommendBtn").addEventListener("click", handleAIRecommend);
      document.getElementById("aiEstimateBtn").addEventListener("click", handleAIEstimate);
      document.getElementById("photoEstimateBtn").addEventListener("click", () => {
        if (activeEstimateKind === "photo") {
          cancelActiveEstimate();
          return;
        }
        document.getElementById("foodPhotoInput").click();
      });
      document.getElementById("foodPhotoInput").addEventListener("change", (e) => {
        const file = e.target.files?.[0];
        if (file) handlePhotoSelected(file);
      });
      document.getElementById("clearPhotoBtn").addEventListener("click", clearPhotoSelection);

      document.getElementById("mealForm").addEventListener("submit", (e) => {
        e.preventDefault();
        const nameEl = document.getElementById("mealNameInput");
        const kcalEl = document.getElementById("mealKcalInput");
        const carbEl = document.getElementById("mealCarbInput");
        const protEl = document.getElementById("mealProteinInput");
        const fatEl = document.getElementById("mealFatInput");

        addMealRecord({
          name: nameEl.value, kcal: kcalEl.value, carb: carbEl.value, protein: protEl.value, fat: fatEl.value
        });

        nameEl.value = ""; kcalEl.value = ""; carbEl.value = ""; protEl.value = ""; fatEl.value = "";
        document.getElementById("portionInput").value = "1";
        clearPhotoSelection();
      });

      document.getElementById("resetAllBtn").addEventListener("click", () => {
        const currentProfile = { ...state.profile };
        localStorage.removeItem(STORAGE_KEY);
        state = defaultState();
        state.profile = currentProfile;
        const calc = computeTargetsFromProfile(currentProfile);
        state.targets = {
          kcal: calc.targetKcal,
          carbG: calc.carbG,
          proteinG: calc.proteinG,
          fatG: calc.fatG
        };
        saveState();
        applyTheme();
        renderCategoryButtons();
        syncProfileInputs();
        aiRecommendations = [...(FALLBACK_BY_CATEGORY[state.recCategory] || FALLBACK_BY_CATEGORY.all)];
        renderAll();
        showToast("오늘 타이머·식사 기록 초기화 완료 (신체 정보·목표는 유지됨)");
      });
    }

    function renderAll() {
      applyTheme();
      renderCategoryButtons();
      renderTimer();
      renderProfileCalculator();
      renderNutritionStatus();
      renderRecommendationCards();
      renderFavorites();
      renderSearchHistory();
      renderMeals();
    }

    syncProfileInputs();
    renderPresetsAndDatalist();
    bindEvents();
    renderAll();

    setInterval(() => {
      if (!state.isRunning || state.secondsRemaining <= 0) return;

      state.secondsRemaining -= 1;

      if (state.secondsRemaining === 0) {
        if (state.phase === "fasting") {
          state.phase = "eating";
          state.secondsRemaining = getPhaseTotalSeconds();
          renderNutritionStatus();
          triggerMealTimeAlarm();
        } else {
          state.phase = "fasting";
          state.secondsRemaining = getPhaseTotalSeconds();
          renderNutritionStatus();
          showToast("식사 창이 종료되어 공복 타이머가 시작되었습니다.");
        }
      }

      renderTimer();
      if (state.secondsRemaining % 5 === 0) saveState();
    }, 1000);
  </script>
</body>
</html>
```[cite: 5]

### 주요 반영 내용
* **사진 인식 정확도·속도:** 이미지 리사이징을 `1400px`·품질 `0.86`으로 상향해 영양성분표 글자 가독성을 높이고, `/api/estimate-from-image` 프롬프트에 영양성분표 기준 표기(`1회 제공량` vs `100g/총량`)와 메뉴명 우선 반영 규칙 및 `15000ms` 타임아웃을 적용했습니다[cite: 1, 5].
* **검색·분석 기록 삭제:** 기록 탭에 `저장된 검색·분석 메뉴` 칩 목록을 추가해 항목별 `×` 삭제 또는 `전체 삭제`로 자동완성(`#foodDatalist`) 및 저장 기록에서 바로 지울 수 있습니다[cite: 5].
* **모바일 키보드 가림 완화:** 카드·안내 박스·입력 폼의 세로 여백과 높이를 줄여 스마트폰에서 입력창을 눌렀을 때 키보드 위 공간이 더 확보되도록 조정했습니다[cite: 5].

Render에 `server.js`와 `index.html`을 반영해 배포한 뒤 테스트해 보시고, 추가로 손보고 싶은 부분이 있으면 바로 말씀해 주세요[cite: 1, 5].
