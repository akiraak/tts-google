#!/usr/bin/env node

require("dotenv").config();
const fs = require("fs/promises");
const path = require("path");
const os = require("os");
const { GoogleGenAI } = require("@google/genai");
const { RecursiveCharacterTextSplitter } = require("@langchain/textsplitters");
const ffmpeg = require("fluent-ffmpeg");
const { program } = require("commander");
const { Readable } = require("stream");

// ==========================================
// ★ 設定: 並列処理数 (ここで変更可能)
// ==========================================
const CONCURRENCY_LIMIT = 3;

// ==========================================
//  Logger Utility
// ==========================================
const Logger = {
  info: (msg) => console.log(msg),
  progress: (char = ".") => process.stdout.write(char),
  warn: (msg, err) => console.warn(`\x1b[33m[WARN]\x1b[0m ${msg}`, err || ""),
  error: (msg, err) => console.error(`\x1b[31m[ERROR]\x1b[0m ${msg}`, err || ""),
};

// ==========================================
//  Configuration Management
// ==========================================
const DEFAULT_CONFIG = {
  tts: {
    voice: "zephyr",
    model: "gemini-2.5-pro-preview-tts",
    systemInstruction: "Please speak energetically in a slightly higher pitch.",
  },
  text: {
    chunkSize: 500,
    separators: ["\n\n", "\n", "。", "、", " ", ""],
  },
  audio: {
    normalization: { targetI: -16, targetTP: -1.5, targetLRA: 11 },
    paddingDuration: 1.0,
  },
  processing: {
    concurrency: CONCURRENCY_LIMIT, // 定数を適用
  },
};

function loadConfig() {
  try {
    program
      .name("tts-google-25pro")
      .description("Google Gemini APIを使用したTTSツール")
      .version("1.0.0")
      .requiredOption("-o, --output <path>", "出力ファイルパス (必須)")
      .option("--voice <string>", "音声名 (例: zephyr)", DEFAULT_CONFIG.tts.voice)
      .option("--model <string>", "モデル名", DEFAULT_CONFIG.tts.model)
      .option("--chunk <number>", "テキスト分割サイズ", (val) => parseInt(val, 10))
      .option("--debug-dir <path>", "デバッグ用ディレクトリパス")
      .option("--concurrency <number>", "並列処理数", (val) => parseInt(val, 10)); // CLIでも上書きできるように追加

    program.parse(process.argv);
    const options = program.opts();

    const config = JSON.parse(JSON.stringify(DEFAULT_CONFIG));
    
    if (options.voice) config.tts.voice = options.voice;
    if (options.model) config.tts.model = options.model;
    if (options.chunk) config.text.chunkSize = options.chunk;
    if (options.concurrency) config.processing.concurrency = options.concurrency;

    return {
      config,
      args: {
        output: options.output,
        debugDir: options.debugDir,
      },
    };
  } catch (e) {
    Logger.error(e.message);
    process.exit(1);
  }
}

// ==========================================
//  Services
// ==========================================

async function readStdin() {
  if (process.stdin.isTTY) {
    Logger.warn("入力テキストがありません。標準入力でテキストを待機中... (終了: Ctrl+D)");
  }
  const chunks = [];
  for await (const chunk of process.stdin) {
    chunks.push(chunk);
  }
  return Buffer.concat(chunks).toString("utf8");
}

class FileManager {
  constructor() {
    this.workDir = path.join(os.tmpdir(), `tts-work-${Date.now()}`);
  }

  async prepareWorkspace() {
    await fs.mkdir(this.workDir, { recursive: true });
    return this.workDir;
  }

  getFilePath(fileName) {
    return path.join(this.workDir, fileName);
  }

  async saveTextFile(fileName, data) {
    await fs.writeFile(this.getFilePath(fileName), data);
    return this.getFilePath(fileName);
  }

  savePcmAsMp3(fileName, pcmData) {
    return new Promise((resolve, reject) => {
      const outputPath = this.getFilePath(fileName);
      const bufferStream = Readable.from(pcmData);
      
      ffmpeg(bufferStream)
        .inputFormat('s16le')
        .inputOptions(['-ar 24000', '-ac 1'])
        .audioBitrate('128k')
        .save(outputPath)
        .on('end', () => resolve(outputPath))
        .on('error', reject);
    });
  }

  async saveDebug(debugOutputDir) {
    if (!debugOutputDir) return;
    try {
      await fs.mkdir(debugOutputDir, { recursive: true });
      await fs.cp(this.workDir, debugOutputDir, { recursive: true });
      Logger.info(`\n[DEBUG] 作業ファイルを保存しました: ${debugOutputDir}`);
    } catch (e) {
      Logger.warn(`[DEBUG] 保存失敗: ${e.message}`);
    }
  }

  async cleanup() {
    try {
      await fs.rm(this.workDir, { recursive: true, force: true });
    } catch (e) {
      Logger.warn("一時ディレクトリ削除失敗", e);
    }
  }
}

const TextProcessor = {
  sanitize(text) {
    let processed = text.normalize('NFKC');
    processed = processed.replace(/[\x00-\x09\x0b\x0c\x0e-\x1f]/g, '');
    processed = processed.replace(/\s+/g, ' '); 
    processed = processed.replace(/([。！？])\s*/g, '$1\n');
    return processed;
  },

  async splitText(text, config) {
    const cleanText = this.sanitize(text);
    const splitter = new RecursiveCharacterTextSplitter({
      chunkSize: config.chunkSize,
      chunkOverlap: 0,
      separators: config.separators,
    });
    
    const docs = await splitter.createDocuments([cleanText]);
    return docs
      .map(d => {
        let content = d.pageContent.trim();
        content = content.replace(/^[。、\.,\s]+/, '');
        return content;
      })
      .filter(t => t.length > 0);
  }
};

const AudioGenerator = {
  client: new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY }),

  async generateWithRetry(text, config, depth = 0) {
    try {
      return await this.generate(text, config);
    } catch (e) {
      if (depth < 5) { // 並列化に伴いリトライ回数を少し増やした
        const waitTime = 2000 * (depth + 1) + Math.random() * 1000; // ジッター（ゆらぎ）を追加
        Logger.warn(`\n[Retry] エラー発生のため再試行します (Depth: ${depth + 1}, Wait: ${Math.floor(waitTime)}ms) - ${e.message}`);
        
        await new Promise(r => setTimeout(r, waitTime));
        return await this.generateWithRetry(text, config, depth + 1);
      }
      throw e;
    }
  },

  async generate(text, config) {
    const combinedText = `${config.systemInstruction}\n\n${text}`;

    const response = await this.client.models.generateContent({
      model: config.model,
      config: {
        responseModalities: ['AUDIO'],
        speechConfig: {
          voiceConfig: {
            prebuiltVoiceConfig: { voiceName: config.voice },
          },
        },
      },
      contents: [{ parts: [{ text: combinedText }] }],
    });

    const data = response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
    if (!data) throw new Error("音声データを受信できませんでした。");
    return Buffer.from(data, 'base64');
  }
};

const AudioProcessor = {
  createSilence(referenceFile, outputFile, duration) {
    return new Promise((resolve, reject) => {
      ffmpeg(referenceFile)
        .audioFilters('volume=0')
        .duration(duration)
        .save(outputFile)
        .on('end', resolve)
        .on('error', reject);
    });
  },

  async mergeAndNormalize(inputFiles, outputPath, config) {
    const silencePath = path.join(path.dirname(outputPath), "silence_padding.mp3");
    
    try {
      Logger.info(`\nフォーマット調整用の無音ファイルを生成中...`);
      await this.createSilence(inputFiles[0], silencePath, config.paddingDuration);

      const filesToConcat = [silencePath, ...inputFiles, silencePath];
      const count = filesToConcat.length;
      Logger.info(`結合・ノーマライズ中... (全${count}ファイル)`);

      await new Promise((resolve, reject) => {
        const command = ffmpeg();
        filesToConcat.forEach(file => command.input(file));

        const filterInput = filesToConcat.map((_, i) => `[${i}:0]`).join('');
        const { targetI, targetTP, targetLRA } = config.normalization;
        const complexFilter = `${filterInput}concat=n=${count}:v=0:a=1[cat];[cat]loudnorm=I=${targetI}:TP=${targetTP}:LRA=${targetLRA}[out]`;

        command
          .complexFilter(complexFilter)
          .map('[out]')
          .audioCodec('libmp3lame')
          .save(outputPath)
          .on('end', resolve)
          .on('error', reject);
      });
    } finally {
      await fs.unlink(silencePath).catch(() => {});
    }
  }
};

// ==========================================
//  Concurrency Helper
// ==========================================
// 外部ライブラリ(p-limit等)を使わない簡易的な並列実行ヘルパー
async function mapWithConcurrency(items, limit, asyncFn) {
  const results = new Array(items.length);
  const queue = items.map((item, index) => ({ item, index }));
  
  // ワーカーを作成
  const workers = new Array(Math.min(limit, items.length)).fill(0).map(async () => {
    while (queue.length > 0) {
      const { item, index } = queue.shift();
      try {
        results[index] = await asyncFn(item, index);
      } catch (error) {
        // 個別のエラーは呼び出し元でキャッチされることを想定しているが、
        // ここでは結果配列にエラーを残すか、全体を失敗させるか選べる。
        // 今回は例外を投げて全体を止める。
        throw error;
      }
    }
  });

  await Promise.all(workers);
  return results;
}

// ==========================================
//  Main Flow
// ==========================================
async function main() {
  const { config, args } = loadConfig();
  const fileManager = new FileManager();

  try {
    await fileManager.prepareWorkspace();
    
    Logger.info(`=== 音声生成開始 (Gemini TTS) ===`);
    Logger.info(`Model: ${config.tts.model}`);
    Logger.info(`Voice: ${config.tts.voice}`);
    Logger.info(`Concurrency: ${config.processing.concurrency}`); // 並列数を表示

    // 1. テキスト取得
    const rawText = await readStdin();
    if (!rawText.trim()) throw new Error("テキストが空です。");

    // 2. 分割
    const textChunks = await TextProcessor.splitText(rawText, config.text);
    Logger.info(`テキストを ${textChunks.length} チャンクに分割しました。`);

    // 3. 音声生成 (並列処理)
    Logger.info(`生成中 (並列数: ${config.processing.concurrency})...`);

    // 1つのチャンクを処理する関数
    const processChunk = async (chunkText, index) => {
      const seqNum = String(index + 1).padStart(3, '0');
      const txtFileName = `part_${seqNum}.txt`;
      
      try {
        // 並列実行時はログが混ざるため、開始と完了を明確に出力
        // Logger.progress(); // プログレスバー風はやめる
        
        await fileManager.saveTextFile(txtFileName, chunkText);
        
        // 生成 (PCM Buffer取得)
        const pcmBuffer = await AudioGenerator.generateWithRetry(chunkText, config.tts);
        
        // PCM -> MP3 変換保存
        const mp3Path = await fileManager.savePcmAsMp3(`part_${seqNum}.mp3`, pcmBuffer);
        
        // 完了ログ
        process.stdout.write(`\r[完了: ${index + 1}/${textChunks.length}] `);
        
        return mp3Path;

      } catch (e) {
        Logger.error(`\n[ファイル: ${txtFileName}] 失敗`);
        Logger.error(`テキスト内容: "${chunkText.substring(0, 50)}..."`);
        throw new Error(`Item ${index} failed: ${e.message}`);
      }
    };

    // 並列実行ヘルパー経由で実行
    const audioFiles = await mapWithConcurrency(
      textChunks, 
      config.processing.concurrency, 
      processChunk
    );

    Logger.info("\n全チャンク生成完了。");

    // 4. 結合
    if (audioFiles.length > 0) {
      const tempFinalName = "combined_temp.mp3";
      const tempFinalPath = fileManager.getFilePath(tempFinalName);

      await AudioProcessor.mergeAndNormalize(audioFiles, tempFinalPath, config.audio);
      
      await fs.mkdir(path.dirname(args.output), { recursive: true });
      await fs.copyFile(tempFinalPath, args.output);
      
      if (args.debugDir) await fileManager.saveDebug(args.debugDir);
      
      Logger.info(`=== 完了: ${args.output} ===`);
    }

    await fileManager.cleanup();

  } catch (error) {
    Logger.error("致命的なエラー", error.message);
    if (args.debugDir) await fileManager.saveDebug(args.debugDir);
    await fileManager.cleanup();
    process.exit(1);
  }
}

main();