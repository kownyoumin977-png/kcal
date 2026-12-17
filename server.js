import express from "express";
import fs from "fs/promises";
import path from "path";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = process.env.PORT || 3000;
const GEMINI_API_KEY = process.env.GEMINI_API_KEY;
const SHARED_DB_PATH = path.join(__dirname, "shared-food-db.json");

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

async function readSharedFoodDB() {
  try {
    const raw = await fs.readFile(SHARED_DB_PATH, "utf-8");
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

async function writeSharedFoodDB(list) {
  await fs.writeFile(SHARED_DB_PATH, JSON.stringify(list.slice(0, 500), null, 2), "utf-8");
}

function normalizeFoodEntry({ name, kcal, carb, protein, fat, note = "" }) {
  const cleanName = String(name || "").trim().slice(0, 80);
  if (!cleanName) return null;
  return {
    keywords: [cleanName],
    label: `${cleanName} (공유 DB 1배율)`,
    kcal: Math.max(1, Math.round(Number(kcal) || 0)),
    carb: Math.max(0, Math.round((Number(carb) || 0) * 10) / 10),
    protein: Math.max(0, Math.round((Number(protein) || 0) * 10) / 10),
    fat: Math.max(0, Math.round((Number(fat) || 0) * 10) / 10),
    note: String(note || "").slice(0, 120),
    isShared: true
  };
}

async function saveToSharedFoodDB(entry) {
  if (!entry) return;
  const current = await readSharedFoodDB();
  const targetLower = entry.keywords[0].toLowerCase();
  const idx = current.findIndex((item) => (item.keywords?.[0] || "").toLowerCase() === targetLower);
  if (idx >= 0) {
    current[idx] = entry;
  } else {
    current.unshift(entry);
  }
  await writeSharedFoodDB(current);
}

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

async function callGemini(parts, { maxOutputTokens = 160 } = {}) {
  if (!GEMINI_API_KEY) {
    const err = new Error("GEMINI_API_KEY 환경변수가 설정되지 않았습니다.");
    err.statusCode = 500;
    throw err;
  }

  const modelCandidates = await getSupportedModels();
  if (!modelCandidates.length) {
    const err = new Error("이 API 키로 텍스트 생성을 지원하는 Gemini 모델이 없습니다.");
    err.statusCode = 502;
    throw err;
  }

  let lastError = null;
  const retryableStatuses = new Set([400, 404, 429, 500, 502, 503, 504]);

  for (const modelId of modelCandidates) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 8000);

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
      lastError = new Error(`[${modelId}] Gemini API 오류 (${response.status}): ${errText.slice(0, 120)}`);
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

  throw lastError || new Error("사용 가능한 Gemini 모델 호출에 실패했습니다.");
}

app.get("/api/food-db", async (req, res) => {
  try {
    const items = await readSharedFoodDB();
    res.json({ items });
  } catch {
    res.status(500).json({ error: "공유 DB를 불러오지 못했습니다." });
  }
});

app.post("/api/food-db", async (req, res) => {
  try {
    const entry = normalizeFoodEntry(req.body || {});
    if (!entry) {
      return res.status(400).json({ error: "음식명이 필요합니다." });
    }
    await saveToSharedFoodDB(entry);
    res.json({ ok: true, item: entry });
  } catch {
    res.status(500).json({ error: "공유 DB 저장 중 오류가 발생했습니다." });
  }
});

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

    const parsed = await callGemini([{ text: prompt }], { maxOutputTokens: 160 });
    const baseResult = {
      kcal: Number(parsed.kcal) || 0,
      carb: Number(parsed.carb) || 0,
      protein: Number(parsed.protein) || 0,
      fat: Number(parsed.fat) || 0,
      note: String(parsed.note || "1회 제공량 기준").slice(0, 120)
    };

    const sharedEntry = normalizeFoodEntry({ name: foodName, ...baseResult });
    await saveToSharedFoodDB(sharedEntry);

    return res.json({
      ...baseResult,
      portion,
      savedToSharedDB: true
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
      "영양성분표면 표 수치, 음식·제품 사진이면 1인분/1개 기준 영양성분을 추출.",
      hintName ? `힌트: "${hintName}"` : "",
      'JSON만 출력: {"name":"이름","kcal":숫자,"carb":숫자,"protein":숫자,"fat":숫자,"note":"짧은 기준"}'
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
      { maxOutputTokens: 180 }
    );

    const resolvedName = String(parsed.name || hintName || "사진 인식 식사").trim().slice(0, 80);
    const baseResult = {
      name: resolvedName,
      kcal: Number(parsed.kcal) || 0,
      carb: Number(parsed.carb) || 0,
      protein: Number(parsed.protein) || 0,
      fat: Number(parsed.fat) || 0,
      note: String(parsed.note || "사진 기준 1인분").slice(0, 120)
    };

    const sharedEntry = normalizeFoodEntry(baseResult);
    await saveToSharedFoodDB(sharedEntry);

    return res.json({
      ...baseResult,
      portion,
      savedToSharedDB: true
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

    const parsed = await callGemini([{ text: prompt }], { maxOutputTokens: 600 });
    const list = Array.isArray(parsed?.recommendations) ? parsed.recommendations.slice(0, 3) : [];
    if (!list.length) {
      throw new Error("추천 목록이 비어 있습니다.");
    }

    const normalized = list.map((item, idx) => ({
      id: `ai-rec-${Date.now()}-${idx}`,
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
    return res.status(err.statusCode || 500).json({ error: `AI 식단 추천 오류: ${err.message}` });
  }
});

app.listen(PORT, () => {
  console.log(`단식·식단 코치 서버 실행 중: http://localhost:${PORT}`);
});
