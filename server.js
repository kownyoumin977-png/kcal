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
    note: String(note || "").slice(0, 140),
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

async function getSupportedModels() {
  const now = Date.now();
  if (cachedAvailableModels && now - cachedAt < 10 * 60 * 1000) {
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
    .filter(isTextCapableModel);

  if (process.env.GEMINI_MODEL && isTextCapableModel(process.env.GEMINI_MODEL.trim())) {
    supported.unshift(process.env.GEMINI_MODEL.trim());
  }

  cachedAvailableModels = [...new Set(supported)];
  cachedAt = now;
  return cachedAvailableModels;
}

async function callGemini(parts) {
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
    for (let attempt = 1; attempt <= 2; attempt++) {
      const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(modelId)}:generateContent?key=${encodeURIComponent(GEMINI_API_KEY)}`;
      const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          contents: [{ parts }],
          generationConfig: {
            responseMimeType: "application/json",
            temperature: 0.1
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

      if ((response.status === 503 || response.status === 429) && attempt < 2) {
        await new Promise((r) => setTimeout(r, 1200));
      } else {
        break;
      }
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
      "당신은 한국 식단 및 시판 가공식품 영양 분석 도우미입니다.",
      "다음 음식/제품의 1회 제공량(1봉지·1컵·1개·1인분) 기준 칼로리와 탄수화물·단백질·지방(g)을 추정하세요.",
      "1) 브랜드나 편의점·제조사명이 포함된 시판 제품인 경우, 일반 식당이나 집밥 평균치가 아니라 해당 시판 제품의 공식 영양성분표를 최우선 기준으로 맞추세요.",
      "2) 브랜드가 없는 일반 음식은 한국의 일반적인 1인분/1개 기준으로 추정하세요.",
      `입력 음식명: "${foodName}"`,
      '반드시 아래 JSON 형식만 반환하세요: {"kcal": 숫자, "carb": 숫자, "protein": 숫자, "fat": 숫자, "note": "1문장 기준 설명(용량이나 제품 형태 포함)"}'
    ].join("\n");

    const parsed = await callGemini([{ text: prompt }]);
    const baseResult = {
      kcal: Number(parsed.kcal) || 0,
      carb: Number(parsed.carb) || 0,
      protein: Number(parsed.protein) || 0,
      fat: Number(parsed.fat) || 0,
      note: String(parsed.note || "1회 제공량 기준 추정치입니다.").slice(0, 160)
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
      "당신은 한국 식단 및 식품 영양성분표 분석 도우미입니다.",
      "첨부된 사진이 영양성분표(포장지 뒷면)라면 표에 적힌 1회 제공량(또는 1총량) 기준 열량과 탄수화물·단백질·지방(g)을 정확히 읽으세요.",
      "첨부된 사진이 음식 또는 제품 앞면이라면 메뉴/제품명을 파악하고 1인분(또는 1개) 기준 칼로리와 탄수화물·단백질·지방(g)을 추정하세요.",
      hintName ? `사용자가 함께 적은 힌트 이름: "${hintName}"` : "",
      '반드시 아래 JSON 형식만 반환하세요: {"name": "음식 또는 제품명", "kcal": 숫자, "carb": 숫자, "protein": 숫자, "fat": 숫자, "note": "1문장 설명"}'
    ]
      .filter(Boolean)
      .join("\n");

    const parsed = await callGemini([
      {
        inlineData: {
          mimeType,
          data: imageBase64
        }
      },
      { text: prompt }
    ]);

    const resolvedName = String(parsed.name || hintName || "사진 인식 식사").trim().slice(0, 80);
    const baseResult = {
      name: resolvedName,
      kcal: Number(parsed.kcal) || 0,
      carb: Number(parsed.carb) || 0,
      protein: Number(parsed.protein) || 0,
      fat: Number(parsed.fat) || 0,
      note: String(parsed.note || "사진 기준 1인분 영양성분입니다.").slice(0, 160)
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

app.listen(PORT, () => {
  console.log(`단식·식단 코치 서버 실행 중: http://localhost:${PORT}`);
});
