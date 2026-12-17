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
