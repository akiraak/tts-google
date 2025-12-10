require("dotenv").config();
const { TextToSpeechClient } = require("@google-cloud/text-to-speech");

async function listVoices() {
  const client = new TextToSpeechClient();
  
  const [result] = await client.listVoices({ languageCode: "ja-JP" });
  
  console.log("=== 日本語 (ja-JP) で利用可能なボイス一覧 ===");
  const voices = result.voices;
  
  // 見やすく整形して表示
  voices.forEach(voice => {
    console.log(`名前: ${voice.name}`);
    console.log(`  性別: ${voice.ssmlGender}`);
    console.log(`  レート: ${voice.naturalSampleRateHertz}Hz`);
    console.log("-------------------------");
  });

  // Journey音声があるかチェック
  const journeyVoices = voices.filter(v => v.name.includes("Journey") || v.name.includes("Gemini"));
  
  if (journeyVoices.length > 0) {
    console.log("\n🚀 速報: Gemini (Journey) 音声が利用可能です！");
    console.log(journeyVoices.map(v => v.name));
  } else {
    console.log("\nℹ️ 現在、日本語では 'Neural2' が最上位のようです（Journey/Geminiは見つかりませんでした）。");
  }
}

listVoices().catch(console.error);

