#!/usr/bin/env node

require("dotenv").config();
const fs = require("fs/promises");
const path = require("path");
const os = require("os");
const { TextToSpeechClient } = require("@google-cloud/text-to-speech");
const { RecursiveCharacterTextSplitter } = require("@langchain/textsplitters");
const ffmpeg = require("fluent-ffmpeg");
const { parseArgs } = require("node:util");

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
    voice: "ja-JP-Chirp3-HD-Aoede", // デフォルト音声
    speed: 1.2,
    languageCode: "ja-JP",
  },
  text: {
    chunkSize: 160, 
    separators: ["\n\n", "\n", "。", "、", " ", ""],
  },
  audio: {
    normalization: { targetI: -16, targetTP: -1.5, targetLRA: 11 },
    paddingDuration: 1.0,
  },
  processing: {},
};

function loadConfig() {
  try {
    const { values } = parseArgs({
      options: {
        voice: { type: "string" },
        model: { type: "string" }, // --model に対応
        speed: { type: "string" },
        chunk: { type: "string" },
        output: { type: "string", short: "o" },
        "debug-dir": { type: "string" },
      },
      allowPositionals: false,
    });

    if (!values.output) {
      throw new Error("出力ファイルパス (--output / -o) は必須です。");
    }

    const config = JSON.parse(JSON.stringify(DEFAULT_CONFIG));
    
    // 引数による上書き (model も voice として扱う)
    if (values.voice) config.tts.voice = values.voice;
    if (values.model) config.tts.voice = values.model;
    
    if (values.speed) config.tts.speed = parseFloat(values.speed);
    if (values.chunk) config.text.chunkSize = parseInt(values.chunk, 10);

    return {
      config,
      args: {
        output: values.output,
        debugDir: values["debug-dir"],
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

  async saveFile(fileName, data) {
    await fs.writeFile(this.getFilePath(fileName), data);
    return this.getFilePath(fileName);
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
    // 1. NFKC正規化
    let processed = text.normalize('NFKC');

    // 2. 引用符の標準化 (Chirpモデルの誤作動防止)
    processed = processed.replace(/[「『【《〈]/g, ' (').replace(/[」』】》〉]/g, ') ');

    // 3. 文字コードフィルタリング
    let cleanText = "";
    let deletedChars = [];

    for (const char of processed) {
      const code = char.charCodeAt(0);

      // --- 許可リスト ---
      // 改行・タブ
      if (code === 10 || code === 13 || code === 9) { cleanText += char; continue; }
      // 半角英数字・基本記号 (0x20 - 0x7E)
      if (code >= 0x20 && code <= 0x7E) { cleanText += char; continue; }
      // ひらがな
      if (code >= 0x3040 && code <= 0x309F) { cleanText += char; continue; }
      // カタカナ
      if (code >= 0x30A0 && code <= 0x30FF) { cleanText += char; continue; }
      // 漢字
      if (code >= 0x4E00 && code <= 0x9FAF) { cleanText += char; continue; }
      // 日本語記号 (。、・)
      if (code >= 0x3000 && code <= 0x303F) { cleanText += char; continue; }
      
      // 全角英数字
      if (code >= 0xFF10 && code <= 0xFF19) { cleanText += char; continue; }
      if (code >= 0xFF21 && code <= 0xFF3A) { cleanText += char; continue; }
      if (code >= 0xFF41 && code <= 0xFF5A) { cleanText += char; continue; }

      // 安全な全角記号
      const safeSymbols = [0xFF01, 0xFF1F, 0xFF08, 0xFF09, 0xFF0D];
      if (safeSymbols.includes(code)) { cleanText += char; continue; }

      // 許可リストにない文字はスキップ
      if (deletedChars.length < 5) deletedChars.push(`'${char}'(${code})`);
    }

    if (deletedChars.length > 0) {
      console.log(`[Sanitize] 削除された文字: ${deletedChars.join(', ')}`);
    }

    cleanText = cleanText.replace(/\s+/g, ' '); 
    cleanText = cleanText.replace(/([。！？])\s*/g, '$1\n');

    return cleanText;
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
  client: new TextToSpeechClient(),

  // 再帰的なリトライ機能
  async generateWithRetry(text, config, depth = 0) {
    try {
      return await this.generate(text, config);
    } catch (e) {
      // エラーが「長すぎる」または「引数エラー」で、まだ分割余地がある場合
      if (depth < 3 && (e.message.includes("too long") || e.message.includes("INVALID_ARGUMENT")) && text.length > 10) {
        Logger.warn(`\n[Retry] エラー発生のため、テキストを分割して再試行します (Depth: ${depth + 1})`);
        Logger.warn(`対象テキスト: "${text.substring(0, 20)}..."`);
        
        // 半分に分割
        const mid = Math.floor(text.length / 2);
        const firstHalf = text.substring(0, mid);
        const secondHalf = text.substring(mid);

        const buf1 = await this.generateWithRetry(firstHalf, config, depth + 1);
        const buf2 = await this.generateWithRetry(secondHalf, config, depth + 1);

        return Buffer.concat([buf1, buf2]);
      }
      // 回復不能ならエラーを投げる
      throw e;
    }
  },

  async generate(text, config) {
    const request = {
      input: { text: text },
      voice: { 
        languageCode: config.languageCode, 
        name: config.voice 
      },
      audioConfig: { 
        audioEncoding: "MP3", 
        speakingRate: config.speed 
      },
    };

    const [response] = await this.client.synthesizeSpeech(request);
    
    if (!response.audioContent) {
        throw new Error("音声コンテンツが空でした。");
    }

    return response.audioContent;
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
//  Main Flow
// ==========================================
async function main() {
  console.log("=== 修正版 v7: --model対応 & Aoedeデフォルト ===");
  
  const { config, args } = loadConfig();
  const fileManager = new FileManager();

  try {
    await fileManager.prepareWorkspace();
    
    Logger.info(`=== 音声生成開始 (Google TTS) ===`);
    Logger.info(`Model/Voice: ${config.tts.voice}`); // 選択されたモデルを表示

    // 1. テキスト取得
    const rawText = await readStdin();
    if (!rawText.trim()) throw new Error("テキストが空です。");

    // 2. 分割
    const textChunks = await TextProcessor.splitText(rawText, config.text);
    Logger.info(`テキストを ${textChunks.length} チャンクに分割しました。`);

    // 3. 音声生成 (順次処理)
    Logger.info(`生成中 (順次処理)...`);
    
    const audioFiles = [];

    for (const [index, chunkText] of textChunks.entries()) {
      const seqNum = String(index + 1).padStart(3, '0');
      const txtFileName = `part_${seqNum}.txt`;
      
      try {
        process.stdout.write(`\r[${index + 1}/${textChunks.length}] 処理中... `);

        await fileManager.saveFile(txtFileName, chunkText);
        
        // ★ リトライ機能付きの生成呼び出し
        const audioBuffer = await AudioGenerator.generateWithRetry(chunkText, config.tts);
        const filePath = await fileManager.saveFile(`part_${seqNum}.mp3`, audioBuffer);
        
        audioFiles.push(filePath);
        
      } catch (e) {
        Logger.error(`\n[ファイル: ${txtFileName}] 失敗`);
        
        // ★ エラー時の詳細Hexダンプ (犯人特定用)
        const hex = Buffer.from(chunkText).toString('hex').match(/../g).join(' ');
        Logger.error(`テキスト内容: "${chunkText}"`);
        Logger.error(`HEX DUMP: ${hex.substring(0, 100)}...`); 
        
        throw new Error(`Item ${index} failed: ${e.message}`);
      }
    }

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