# aibyss-lab-lounge (L2)

A.I.byss Suite の **会話ランタイム**（港の現場を回す心臓部）。マイク音声やテキストを受け取り、
**STT → キャラクター・ルーティング → LLM → TTS** のパイプラインを実行し、その過程を
Event Bus (Redis Streams) に Event Envelope として publish する。複数キャラクターの協調、
挙手制の自発介入、MCP ツール、立ち絵連携 (OBS) までを束ねる。

> 深海×AI をテーマにした AITuber 配信を「反応するだけ」から「待ち感のない対話」へ。
> L2 は *崩れない配信体験* を支える低レイテンシ＆フォールバック重視のランタイム。

> **いま動くもの**:
> - **声の入り口から出口まで** — マイクの聞き取り、書き起こし、キャラの振り分け、LLM の応答、キャラの声の再生、Redis へのイベント発行
> - **協働** — キャラがほかのキャラに聞いたり（`ask_character`）、Web を検索したりして答える（設定で有効にする）
> - **挙手** — 呼ばれていないキャラが手を挙げ、承認されたら話す（`bg-continuous` の聞き方）
> - **記憶の検索** — 同梱の資料と、C2 に残る会話の履歴を引く（設定で有効にする）
> - **声の不調の知らせ** — 声が作れないときは、別のキャラが声で知らせる
> - **OBS** — 立ち絵の切り替え
> - **配信前の点検** — `preflight` で、設定と経路を確かめる

関連リポジトリ: [C2 = aibyss-coral-chronicle](https://github.com/think-ai-lab/aibyss-coral-chronicle)（歴史書 / RAG）・[V2 = aibyss-nautilus-v2](https://github.com/think-ai-lab/aibyss-nautilus-v2)（HUD）・[aibyss-workspace](https://github.com/think-ai-lab/aibyss-workspace)（港 / 共通スキーマ）。

---

## アーキテクチャ

```mermaid
flowchart TD
    subgraph LOOP["run_loop（連続ループ）"]
        direction TB
        WK["Wake backend<br/>porcupine / speech / sherpa / continuous / bg-continuous / keyboard"]
        REC["マイク録音 + VAD（webrtc / rms）"]
        STT["書き起こし（OpenAI / faster-whisper。sherpa の聞き方は sherpa-onnx）"]
        RTR["router（wake hint → 名前の文字列一致 →（複数の名前なら）LLM router → default）"]
        DSP["Dispatcher（応答可否・挙手・承認判定）"]
        PIP["run_pipeline() 実行"]
        PLY["音声の再生 + OBS 立ち絵同期"]
        WK --> REC --> STT --> RTR --> DSP --> PIP --> PLY
        PLY -->|次ターンへ| WK
    end
    subgraph PIPE["run_pipeline() / LangGraph StateGraph"]
        direction TB
        UF["utterance.final（発行）"]
        GEN["generation<br/>LLM を 1 回呼ぶ ｜ Agent（道具: ask_character / web_search / retrieve_memory）"]
        LF["llm.final（発行）"]
        TTS["声の合成（irodori / VOICEVOX / VOICEPEAK / Edge TTS、区切って再生）"]
        TD["tts.done（発行）"]
        UF --> GEN --> LF --> TTS --> TD
    end
    RET["記憶の検索（retrieve_memory を呼んだときだけ）<br/>LocalRetriever（seed） + C2Retriever（HTTP /retrieve）を RRF merge"]
    GEN -.->|道具として呼ぶ| RET
    PIP -.->|run_pipeline| UF
    GEN -.->|処理中に逐次発行| BUB["bubble.update / character.status.update"]
    
```

編集可能な詳細図（run_loop ループ・pipeline ノード・Dispatcher / CharacterStatusManager 状態機械）:
[`../aibyss-workspace/docs/diagrams/lab-lounge-internals.drawio`](../aibyss-workspace/docs/diagrams/lab-lounge-internals.drawio)
（draw.io / diagrams.net・VS Code draw.io 拡張で開ける）

---

## セットアップ

### 前提

- Python 3.12 以上、3.15 未満（ふだんのテストは 3.12。入っていなくても、下の uv が `.python-version` の版を用意する）
- [uv](https://github.com/astral-sh/uv) がインストール済み
- Event Envelope のスキーマ（イベントの形の決まり）が読めること。次のどちらか: `aibyss-workspace` を隣に clone する（自動で探す）か、`AIBYSS_SCHEMA_PATH` でスキーマのファイルを指す。どちらも無いと、イベントを作る所でエラーになり、ダミーの応答でも全ターンが失敗する（テストも多数が失敗し、`preflight --static` は `schema` が FAIL になる）
- `aibyss-workspace` で Redis が起動済み（`docker compose up -d`、本番実行時）
- Windows のスクリプト（`aibyss.ps1`, `run_dev.ps1`, `run_irodori_sidecar.ps1` など）は PowerShell 7（`pwsh`）で動かす。`run_dev.ps1` と `run_prod.ps1` は先頭の `#Requires` で 7.5 以上を求め、古い版なら版の違いを伝えて止まる（7.4 以前は空の値の環境変数を作れず、`REDIS_STREAM_KEY=` の検査が効かないため）。ほかのスクリプトは、5.1 が BOM のない UTF-8 を ANSI として読むので、日本語の Windows では構文エラーで止まる

```
repos/
  aibyss-workspace/          <- specs/event-envelope-0.1.schema.json, docker-compose.yml
  aibyss-lab-lounge/         <- このリポジトリ
  aibyss-coral-chronicle/    <- C2（購読・タイムライン API・RAG）
```

### インストール

```bash
cd aibyss-lab-lounge
uv sync                # 基本依存（.venv 自動作成）
uv sync --extra dev    # 開発用ツール（pytest 等）を含める
```

### optional extras

機能ごとに extra を追加する（複数同時指定可）。

| extra | 含まれるパッケージ | 機能 |
|-------|-------------------|------|
| `dev` | pytest, pytest-asyncio | テスト実行 |
| `llm` | langgraph, langchain, langchain-core, langchain-openai, openai, pydantic | real LLM（OpenAI）+ LangGraph |
| `llm-google` | langchain-google-genai, google-genai | real LLM（Google Gemini） |
| `llm-anthropic` | langchain-anthropic, anthropic | real LLM（Anthropic Claude） |
| `tts` | edge-tts, mutagen | real TTS（Edge TTS） |
| `stt` | openai | real STT（OpenAI の書き起こし API） |
| `stt-local` | faster-whisper | ローカル STT（faster-whisper, GPU 推奨） |
| `stt-sherpa` | sherpa-onnx | ローカルの連続認識（`--wake-backend sherpa`） |
| `mic` | sounddevice, soundfile, numpy | マイク録音・スピーカー再生 |
| `rag` | openai, numpy, httpx | RAG（埋め込み生成 + ローカル検索 + C2 の検索） |
| `wake` | pvporcupine | Porcupine ウェイクワード検知 |
| `vad-webrtc` | webrtcvad-wheels | WebRTC VAD（発話検知） |
| `tools` | langchain-tavily | Agent モードのツール（Web 検索） |
| `mcp-debug` | fastmcp | ツールを MCP サーバーとして単独で起動して試す（会話では使わない） |
| `obsws` | obsws-python | OBS WebSocket（立ち絵 pose/emotion 切替） |
| `obs` | langsmith, httpx | LangSmith トレーシング。`aibyss-workspace` の振り返りの道具（`observe`）もこの環境を借りる |

```powershell
# 配信フル構成（マルチキャラ + 挙手 + OBS + ツール）の一例
uv sync --extra llm --extra llm-google --extra llm-anthropic `
        --extra stt-local --extra mic --extra wake --extra vad-webrtc `
        --extra rag --extra tools --extra obsws
```

`uv sync` は指定しなかった extra を消すので、足すときは必要な extra をまとめて指定する。この節と各エントリポイントの `uv sync` は、その機能を動かすための組。[`preflight`](#4-preflight--配信前の点検) を流す環境は、全 extra を見るので `uv sync --frozen --all-extras` で入れる。

> **TTS の VOICEPEAK / VOICEVOX について**: VOICEPEAK は別途インストールし PATH を通すか
> `L2_TTS_VOICEPEAK_PATH` で指定する。VOICEVOX は Engine をローカル起動する
> （`docker run -d --name aibyss-voicevox -p 127.0.0.1:15021:50021 voicevox/voicevox_engine:cpu-0.26.0`）。
> ホスト側を 15021 にするのは、既定の 50021 が Windows の永続除外レンジに入り bind できないため。
>
> **irodori-TTS（ニューラル音声クローン）について**: torch + CUDA を使うため
> 別プロセスの HTTP サイドカーとして動かす（[`sidecar/README.md`](sidecar/README.md)）。起動は
> `aibyss-workspace/scripts/aibyss.ps1 start -Irodori` か `scripts/run_irodori_sidecar.ps1`（weights が未取得なら初回だけ `-AllowDownload` を付けて後者を流す）。
> 版は 2 つあり、既定は新しいほう（`v5`）。声をひとつ前の版（`vd`）へ戻すときは、サイドカーを止めて `-Models vd` で起動し直す。
> provider の名前は、どちらの版でも `irodori_vd`。
> どのキャラがどの provider を使うかは `characters.py` で定義する（irodori は ミミ/ちさめ/さくら/アルカ）。

### 環境変数

```bash
cp .env.example .env   # 雛形のままなら、emitter はダミーの応答で動く。秘匿値（API キー）は .env にのみ書き、コミット禁止
```

主要変数（全項目と詳細コメントは [`.env.example`](.env.example) を参照）。「既定値」は、`.env` に何も書かなかったときにコードが使う値。雛形を写したときの値が違うものは、「雛形は …」と添える。

| 変数 | 既定値 | 説明 |
|------|--------|------|
| `REDIS_URL` | `redis://127.0.0.1:6379` | Redis 接続 URL |
| `REDIS_STREAM_KEY` | `aibyss:events` | publish 先の Redis Stream キー（`run_dev.ps1` は未設定と空を拒否し、`run_prod.ps1` は空を拒否する。起動前の確認では、V2 と、検索に使う C2 のストリームと違えば止まる（検索に使わない C2 は黄色で知らせて続行）） |
| `L2_BUS_CONNECT_TIMEOUT_SEC` / `L2_BUS_SOCKET_TIMEOUT_SEC` | `0.5` / `1.0` | Redis への接続と XADD の応答を待つ上限（秒）。再試行はしない |
| `L2_BUS_RETRY_AFTER_SEC` | `5` | Redis に届かなかった後、接続を試さずにすぐ諦める時間（秒）。`0` で毎回試す |
| `L2_BUS_FAIL_OPEN` | `true` | `utterance.final` / `llm.final` / `tts.done` の publish が Redis の障害で失敗しても、ERROR ログを残して声を続ける。諦めた event は再送しないので、C2 の正史と V2 の HUD に穴が開く。`false` でそのターンを止める |
| `AIBYSS_SCHEMA_PATH` | *(自動探索)* | スキーマ絶対パス（省略で兄弟 workspace を探索） |
| `L2_USE_REAL_LLM` | `false` | `true` で real LLM を呼ぶ（ダミー応答を無効化） |
| `L2_LLM_PROVIDER` / `L2_LLM_MODEL` | `openai` / `gpt-5.4-mini` | 既定プロバイダ・モデル（**フォールバック**。キャラ別の指定が `characters.py` にあればそちらが優先） |
| `OPENAI_API_KEY` / `GOOGLE_API_KEY` / `ANTHROPIC_API_KEY` | *(real mode 時)* | 各 LLM プロバイダの API キー |
| `L2_AZURE_MODELS` | *(空)* | Azure から呼ぶ GPT の名前（カンマ区切り。例: `gpt-6.2-sol`）。空なら、すべて OpenAI へ直接つなぐ（[使い方](#gpt-を-azure-から呼ぶ)） |
| `AZURE_FOUNDRY_OPENAI_ENDPOINT` / `AZURE_FOUNDRY_API_KEY` | *(任意)* | Azure の宛先と鍵。`L2_AZURE_MODELS` に書いたモデルだけが使う。この 2 つを書いただけでは切り替わらない |
| `L2_USE_REAL_TTS` | `false` | `true` で real TTS を呼ぶ |
| `L2_TTS_PROVIDER` | `voicevox` | 既定 TTS プロバイダ（`edge_tts` / `voicevox` / `voicepeak` / `irodori_vd`）。キャラ単位は `characters.py` で定義 |
| `L2_TTS_IRODORI_URL` | `http://127.0.0.1:18080` | irodori サイドカーの URL（[`sidecar/`](sidecar/README.md)） |
| `L2_VOICE_HEALTH_INTERVAL_SEC` | `5` | 声の道（irodori サイドカーと VOICEVOX）が応答しているかを見る間隔（秒）。`L2_USE_REAL_TTS=true` のときだけ動く |
| `L2_VOICE_RELAPSE_WINDOW_SEC` | `180` | 声の道が直ってから、この秒数以内にまた壊れたら「同じ不調の続き」とみなす。`0` で、毎回新しい不調とみなす |
| `L2_VOICE_NOTICE_TIMEOUT_SEC` | `8` | 声の不調の知らせを LLM で作るときの時間切れ（秒）。再試行はしない |
| `L2_VOICE_STUDIO_REPEAT_NOTICE` | `true` | スタジオのマイクの不調を一度知らせた後も、話し手の声が届かないたびに、オクタメイドが「まだ届いていません」と話の要点を伝える。`false` なら、続きは帯とカードだけで見せる |
| `L2_PREFLIGHT_SYNTH_TIMEOUT_SEC` | `180` | `preflight --static` が、1 人の声を作るのを待つ上限（秒）。点検の間だけ、irodori と VOICEVOX の時間切れをこの値にする（起動直後の最初の合成は長くかかりうるため） |
| `L2_IRODORI_VOICES_JSON` | 作者の環境の `reference_voices/voices.json` | irodori の声の設定（ひとつ前の版 `vd` の分） |
| `L2_IRODORI_VOICES_V5_JSON` | `voices.json` と同じフォルダの `voices-v5.json` | irodori の声の設定（新しい版 `v5` の分。形は「[キャラクター](#キャラクター)」） |
| `L2_IRODORI_READINGS_JSON` | 作者の環境の `reference_voices/readings.json` | irodori の読み辞書（無くても動く） |
| `L2_USE_REAL_STT` | `false` | `true` で real STT を呼ぶ |
| `L2_STT_PROVIDER` | `openai`（雛形は `faster-whisper`） | STT プロバイダ（`openai` / `faster-whisper`） |
| `L2_DEFAULT_SPEAKER` | `octamaid` | 既定キャラ slug（wake hint / 文字列一致なし時） |
| `L2_USE_LLM_ROUTER` / `L2_LLM_ROUTER_MODEL` | `false` / `claude-haiku-4-5`（雛形は `true`） | LLM によるキャラ・ルーティング（考えてから答えるモデルは使わない。出力の上限 20 tokens を考える分が使い切り、答えが出ないおそれがある。例: `claude-sonnet-5-6`、`gpt-6.2-sol`、`gemini-4-neon`） |
| `L2_USE_INTENT_GATE` / `L2_INTENT_GATE_MODEL` | `false` / `claude-haiku-4-5`（雛形は `true`） | 名前のある文が、呼びかけか、話に出ただけかを見分ける（軽量分類 LLM）。同じモデルで、挙手と承認も判定する（そちらの on/off は `L2_USE_HANDRAISE`） |
| `L2_ENABLE_RAG` / `L2_USE_C2_RETRIEVER` | `false` / `false` | seed corpus RAG / C2 会話メモリ RAG（どちらも `retrieve_memory` ツールからしか呼ばれないので、`L2_ENABLE_TOOLS` が前提） |
| `L2_C2_URL` | `http://127.0.0.1:8100` | C2 のベース URL（RAG 参照先。`run_dev.ps1` / `run_prod.ps1` が起動前に `/health` を確かめる先でもある） |
| `L2_V2_URL` | `http://127.0.0.1:3200` | V2 のベース URL（`run_dev.ps1` / `run_prod.ps1` が起動前に `/health` を確かめる先。L2 本体は接続しない） |
| `L2_USE_HANDRAISE` | `true` | 挙手制自発介入の有効化（`bg-continuous` 上で動作） |
| `L2_ENABLE_TOOLS` | `false` | MCP ツール（Agent モード）の有効化 |
| `L2_PROMPT_CACHE_TTL` | `1h` | Anthropic の話し手（さくら、アルカ）の前置きを、提供元に覚えさせる長さ（`1h` / `5m` / `off`）。覚えている間は、前置きの単価が入力の 1/10 以下になる（書くときは割り増し）。Agent モードの本応答だけに効く |
| `L2_VAD_BACKEND` / `L2_VAD_AGGRESSIVENESS` | `rms` / `2`（雛形は `webrtc` / `3`） | VAD バックエンドと感度 |
| `L2_OBS_WS_URL` / `L2_OBS_WS_PASSWORD` | *(任意)* | OBS WebSocket 接続情報（立ち絵切替）。host が loopback でなければ OBS は別の PC とみなし、起動前の確認で HUD への `ws_clients.lan` を見る |
| `LANGSMITH_TRACING` | `false` | `true` で LangChain/LangGraph 実行を LangSmith に送信 |

#### GPT を Azure から呼ぶ

GPT を、OpenAI へ直接つなぐ代わりに、自分の Azure（Microsoft Foundry）に置いたモデルから呼べる。キャラの設定は変えずに、モデルを 1 つずつ切り替えられる。変わるのは宛先と鍵だけで、送る中身、考える量、時間切れは直接のときと同じ。

1. Azure で、使うモデルをデプロイする。デプロイの名前は、モデルの名前と同じにする（例: `gpt-6.2-sol`）
2. `.env` に書く

   ```dotenv
   AZURE_FOUNDRY_OPENAI_ENDPOINT=https://<リソースの名前>.openai.azure.com/openai/v1
   AZURE_FOUNDRY_API_KEY=<Azure の鍵>
   L2_AZURE_MODELS=gpt-6.2-sol
   ```

3. [`preflight --static`](#4-preflight--配信前の点検) の `model/<キャラ>` の行に `azure:` が付くことを見てから、`--paid`（少額の課金）で答えが返ることを確かめる

- 戻すときは、`L2_AZURE_MODELS` の行を消して起動し直す
- Foundry のプロジェクトを替えたら、宛先と鍵の両方を新しいものにする。モデルのデプロイと内容の検査（ガードレール）の設定は、宛先のリソースごとに別なので、古い宛先のままだと、新しいほうで変えた設定が効かない
- プロジェクトの宛先（`https://….services.ai.azure.com/api/projects/…`）は書かなくてよい。L2 が呼ぶのは、OpenAI と同じ形の口だけ
- 一覧に書いていない GPT と、音声の書き起こし（`L2_STT_PROVIDER=openai`）、記憶の検索の埋め込みは、OpenAI へ直接つなぐ。`OPENAI_API_KEY` は残しておく
- キャラのモデルを替えたら、一覧も書き替える。忘れると、そのモデルは OpenAI への直接の接続に戻る（声は出るが、請求先が変わる）
- Azure が止まっても、OpenAI へ自動では切り替えない。ほかの LLM の失敗と同じに、定型句で会話を続ける
- Azure は、送る文と答えに内容の検査（コンテンツ フィルター）をかける。直接のときには通る文が、HTTP 400（`content_filter`）で断られることがある。断られた要求にも、送った文を読む分の料金がかかる（[公式の FAQ](https://learn.microsoft.com/en-us/azure/foundry-classic/openai/faq)）

### 何がどこへ送られるか

| 送り先 | 送るもの | 送るとき |
|---|---|---|
| LLM の提供元（OpenAI / Anthropic / Google。Azure から呼ぶ GPT は自分の Azure） | 発話の文、キャラの設定、配信の前提（`current.md` など）、検索や記憶の結果 | 本応答は `L2_USE_REAL_LLM=true`。呼びかけや挙手の判定、つなぎの言葉は、この値によらず呼ぶ（それぞれの設定で切る）。計測と点検の道具（`preflight --paid`、`probe`、`replay`）も、この値によらず送る（`replay` は、ログに残った実際の発話を送る） |
| OpenAI の書き起こし | 声そのもの | `L2_STT_PROVIDER` が `openai` か、書いていないとき（雛形は、手元で動く `faster-whisper`） |
| OpenAI の埋め込み | 記憶の検索の言葉。索引を作るときは資料の文 | 記憶の検索を使うときと、`scripts/build_index.py` |
| Voyage AI（C2 が送る） | 会話の文（呼びかけと答え）と、記憶の検索の言葉 | C2 をつなぎ、C2 に `VOYAGE_API_KEY` を書いたとき |
| Tavily | 検索の言葉 | Agent が `web_search` を呼んだとき |
| LangSmith | やりとりの中身 | `LANGSMITH_TRACING=true` |
| Microsoft（Edge TTS） | 読み上げる文 | TTS に `edge_tts` を選んだとき |
| 手元だけに残る | `logs/`（発話を含むログ）、`data/`（音声や計測の結果） | ふだんから |

提供元がデータをどう扱い、何日残すかは、各社の規約を確かめてください。

---

## キャラクター

`characters.py` で一元管理（環境変数の爆発を避け、キャラ固有設定はコードで定義）。
既定キャラは `L2_DEFAULT_SPEAKER`（既定 `octamaid`）。

| slug | 表示名 | ウェイクワード | LLM | つなぎの言葉のモデル | TTS（ボイス） |
|------|--------|--------------|-----|--------------------|--------------|
| `mimi` | ミミ・オクタヴィア | ミミ様 | OpenAI `gpt-6.2-sol` | `gpt-5.4-mini` | irodori（mimi） |
| `chisame` | 波心ちさめ | ちさめさん | Google `gemini-helium` | `gemini-3.5-flash-lite` | irodori（chisame） |
| `sakura` | 八重笠さくら | さくらさん | Anthropic `claude-sonnet-5-6` | `claude-haiku-4-5` | irodori（sakura） |
| `octamaid` | オクタメイド | オクタメイド | OpenAI `gpt-6-luna` | `gpt-6-luna` | VOICEVOX（89 / Voidoll） |
| `ruka` | 坂東ルカ | *(なし)* | 既定（`L2_LLM_PROVIDER` / `L2_LLM_MODEL`） | 既定（`L2_LLM_FILLER_MODEL`） | irodori（ruka。声はまだ無い） |
| `aruka` | アルカ（AIホスト） | アルカさん | Anthropic `claude-sonnet-5-6` | `claude-sonnet-5-6` | irodori（aruka） |

`ruka` は配信者本人のキャラで、声で話す経路を持たない（`characters.py` の `speaks=False`）。呼びかけと挙手の振り分け、協働の相手（`ask_character`）、`preflight` の既定の点検、定型句の WAV づくりから外れている。機械的に話す必要が出たら、本人の声をサンプルに irodori で声を作り、声の設定（`voices-v5.json` と `voices.json`）に `ruka` を足してから `speaks` を `True` にする。

VOICEPEAK に戻すには `characters.py` の該当キャラの `tts_provider="voicepeak"` ＋ `tts_voice`（Asumi Ririse / Miyamai Moca / Haruno Sora）を編集する。

各キャラのシステムプロンプトは `src/lab_lounge/system_prompts/` に配置。
ファイルが無いキャラは、同じ場所の `samples/` にある見本で動く。自分のキャラクターを作るときは、見本を写して書き替えるとよい。
立ち絵の名前を足すときは、設定文の一覧と、`obs.py` の `VALID_POSES` の両方に書く（`VALID_POSES` に無い名前は、`neutral` に替えて送る）。
ちさめのプロンプトの終わり近くには「答え方のお手本」（問いと答えの組）がある。`gemini-helium` の答えの長さと話の広げ方を、
前のモデル（`gemini-3.1-pro-preview`）に寄せるためのもので、モデルを替えるときは一緒に見直す。
お手本を直すときは、問いも答えも本番で送る形（答えは次の JSON を 1 行で）のまま書く（`tests/test_characters.py` が形を見る）。

irodori_vd キャラ（ミミ/ちさめ/さくら/アルカ）は **pose-only**：LLM 出力は `{speed, pose, response}` で、
pose が話し方に、speed が長さの倍率（duration_scale）に変換される（声の質は、見本の声と seed で固定。emotion は使わない）。
設定文に `"changes"` の書き方があるキャラ（4 人とも。見本にもある）は、答えの途中で速さ・話し方・立ち絵を 2 か所まで替えられる。どこで替えるかは、LLM が話に合わせて決める:
`"changes": [{"start": "替わる文の始めの言葉", "speed": 100, "pose": "neutral"}]`。`start` は文の頭と照らし合わせ、見つからなければ
替えない。`special_` の立ち絵から戻るときは、立ち絵を先に替えて 0.8 秒の間を置く。
将来 VOICEPEAK を採用するキャラは `voicepeak_emotion_keys` を持ち emotion を出力する（機構は温存）。

声の設定は、サイドカーの版ごとに 1 ファイルで、`reference_voices/` に見本の声と一緒に置く（公開はしていない）。
L2 は、ある設定をすべて 1 つの依頼に入れて送り、動いているサイドカーが自分の版の分だけを使う。
声をひとつ前へ戻すときは、サイドカーを `-Models vd` で起動し直す（L2 は触らない）。作り置きの声（つなぎ、挙手の一声、
失敗のときの定型句）は WAV のまま残るので、版を替えたら `uv run --frozen --all-extras --no-sync python scripts/generate_filler_cache.py --force`
で作り直す（作り直すまでは、作り置きの声だけが前の版のまま鳴る）。

| ファイル | 版 | pose の表し方 | 長さの倍率の下限 |
|---|---|---|---|
| `voices-v5.json` | `v5` | 話し方の説明（日本語）の続き ＋ 台詞の前のタグ（英語） | 0.95 |
| `voices.json` | `vd`（ひとつ前） | 声と話し方の説明の続き ＋ 台詞の後ろの絵文字 | 0.85 |

`voices-v5.json` の形:

```json
{
  "common": { "num_steps": 24, "t_schedule_mode": "nonuniform" },
  "voices": {
    "mimi": {
      "ref_wav": "mimi_ref.wav",
      "seed": 3,
      "style": "落ち着いた知性と余裕がにじむ、上品で優雅な話し方。",
      "tags": "[refined, composed, warm]{}",
      "pose_map": {
        "happy": { "tags": "[warm, warmly amused]{}ふふふ。" },
        "special_sulky": { "style": "拗ねてみせる演技で、本気の不機嫌ではない。", "tags": "[playfully sulky]{}" }
      }
    }
  }
}
```

- `ref_wav`: 見本の声。相対パスは、この JSON のあるフォルダから探す。声の質（高さや年齢の感じ）は、ここから取る。
  `pose_map` の中に書くと、その pose だけ、いつもの見本の代わりに使う
- `style`: 話し方の説明。声の質は書かない。`pose_map` の `style` は、いつもの説明の後ろに続ける
- `tags`: 話し方のタグ。`{}` の所に台詞が入る。省くと、タグなし。`pose_map` の `tags` は、いつものタグの代わりになる。
  言葉は irodori-TTS の [`docs/tags.csv`](https://github.com/Aratako/Irodori-TTS/blob/main/docs/tags.csv) から選ぶ
- 書かれていない pose は、いつもの話し方で話す
- `base_style`（`pose_map` の中だけ）: `false` にすると、いつもの説明を前に付けず、その pose の `style` だけを使う。ふだんと大きく
  ちがう話し方は、いつもの説明と打ち消し合って変わらないことがあるため。声の土台になる言葉（「やわらかな声のまま」など）は、
  その pose の `style` にも残す。まるごと外すと、短い文で別の人の声になることがある
- `lift_db`（`pose_map` の中だけ）: その pose の声の小さい所を、書いた分だけ大きくする（dB、0〜20）。もともと大きい所は、割れない
  ように抑える。ささやきのような小さい声が、配信の音に埋もれないようにするときに使う
- ささやきやぼそぼそのように、ふだんと大きくちがう話し方は、`style` や `tags` の言葉だけだと、あまり変わらなかったり、声が
  こもったり途切れたりすることがある。この版は見本の声の話し方まで写すので、同じ人がその話し方で話した短い声（20 秒ほど）を
  用意して、`pose_map` の `ref_wav` に書く。見本の「サ」「シ」の強さと、大きさのむらも写るので、先に整えておく。例:
  `"special_whisper": { "ref_wav": "sakura_whisper_ref.wav", "style": "やわらかな声のまま、耳元で、息まじりにそっと話す。声は消さず、小さく、ゆっくりと。", "base_style": false, "lift_db": 6, "tags": "<soft>[soothing half-whisper]{}</soft>" }`
- 笑い声を足すとき: `{}` の後ろに「ふふふ。」と文字で書く（画面の文字は変わらない）。笑いのタグ（`[soft chuckle]` など）を台詞の
  後ろに置くと、途中で切れたり、笑いではない声になったりすることがある
- 避ける書き方: `<fast>` で台詞を囲み、早口の説明と短い倍率も重ねると、声がつぶれることがある

### 読み辞書（readings）

irodori はエンジン側に読み上げ辞書 / g2p を**持たない**ため、英単語・略語・固有名詞を誤読する
（例: `JSON`→ジュウソン、`波心`→なみごころ）。そこで L2 が **「喋るテキスト」にだけ** 読み置換を
適用する（**HUD/字幕は元のまま** — 画面は「RAG」、音声は「ラグ」）。VOICEPEAK/VOICEVOX の
エンジン内辞書に相当する機能を L2 側で一元化したもの。

- **辞書本体**: `reference_voices/readings.json`（`L2_IRODORI_READINGS_JSON`）。voices.json と同居。
  - `global`: 表層 → カタカナ読み（全キャラ共通）。`characters.<slug>` で個別上書き可。
  - 置換は **longest-match-first**（`Think-AI Lab` を `Lab` より先に）。
  - **欠損しても動く**（補正なしで素通り）→ 削除すればロールバック。
- **編集**: `readings.json` の `global` に `"表層": "カタカナ読み"` を足すだけ。L2 再起動で反映。
- **文脈依存の多音字は対象外**（`方`=かた/ほう、`十分`=じゅうぶん/じっぷん 等）。素朴な置換では
  一方の読みを強制して他方を壊すため `_excluded_review` に隔離し**適用しない**（irodori に任せる）。
- **アクセント**: irodori はアクセント制御の入力を持たない（モデルが自動決定）。実測では
  通常文のアクセントは妥当（最小対 箸/橋 を区別）。`.vdc2` の accent は `_accent_meta` として
  inert 保持（VOICEPEAK 復帰 / 将来の対応モデル用）。
- **VOICEPEAK 辞書からの生成**: VOICEPEAK でエクスポートした `.vdc2`（JSON）から初期辞書を作れる:
  ```powershell
  uv run python scripts/import_vdc2_readings.py --vdc2 <export>.vdc2 --out reference_voices/readings.json
  ```

> **小数点を含む数字**: irodori は小数点 `.` を読めない（`GPT-5.5` / `Gemini Pro 3.1` 等が誤読）。
> 喋るテキストの小数を自動正規化する（`5.5`→「ごてんご」、`3.14`→「さんてんいちよん」。
> 整数部は数字のまま・小数点は「てん」・小数部は桁読み）。HUD は `5.5` のまま、辞書編集は不要（常時自動）。

> **数字の後ろの単位**: `30m` のような長さと速さの単位は、声では「30メートル」と読む（そのままだと、VOICEVOX は
> 「エム」と読み、irodori も `5 cm` や `1 m/s` を読みまちがえるため）。HUD は `30m` のまま。対象の単位は `tts.py` の
> `_UNIT_READINGS`。

> **5 桁以上の数**: irodori は、数字だけで書いた 5 桁以上の数を読みまちがえる（`20,500` →「にまんせんごひゃく」）。
> 喋るテキストだけ漢数字に直す（`10,935` →「一万九百三十五」）。4 桁までと、`3万8000` のような書き方は、そのままで読める。

> **短文の末尾幻聴（`vd` だけ）**: ひとつ前の版は短文の尺を過剰予測し、余尺を「それっぽい発話」で埋めることがある
> （「○○ですわ」のような語尾の反復）。L2 は短文（既定 ≤12 字）に **manual duration** を与えて
> 尺予測器をバイパスし抑制する。`L2_TTS_IRODORI_SHORT_CHARS` / `_SEC_PER_CHAR` / `_MIN_SEC` で調整可。
> `v5` では、作った文で試した範囲で余分な声が出なかったので、長さは版に任せる。

---

## 実行方法

L2 には配信を動かす 3 つのエントリポイントと、配信前の点検ツールがある。

### 1. `emitter` — 開発用エミッタ（テキスト / 音声ファイル）

テキスト or `--audio-file` を入力に 1 パスを流す。CI/手動検証向け。

```powershell
# ダミーモード（LLM/TTS/STT を呼ばず Redis に 3 イベントを publish）
uv run python -m lab_lounge.emitter "今日の天気を教えて"

# stream_id を固定したい場合
uv run python -m lab_lounge.emitter "テスト発話" --stream-id my-stream-002
```

real STT + real LLM + real TTS の最短手順（Redis + VOICEVOX 起動済み・`OPENAI_API_KEY` 設定済み）:

```powershell
uv sync --extra stt --extra llm --extra tts

$env:L2_USE_REAL_STT = "true"; $env:L2_USE_REAL_LLM = "true"; $env:L2_USE_REAL_TTS = "true"
$env:L2_TTS_PROVIDER = "voicevox"; $env:L2_TTS_VOICE = "89"; $env:L2_TTS_SPEAKER = "Voidoll"
uv run python -m lab_lounge.emitter --audio-file samples/q1.wav
Remove-Item Env:\L2_USE_REAL_STT, Env:\L2_USE_REAL_LLM, Env:\L2_USE_REAL_TTS, `
  Env:\L2_TTS_PROVIDER, Env:\L2_TTS_VOICE, Env:\L2_TTS_SPEAKER
```

出力に `utterance.final` / `llm.final` / `tts.done` の 3 イベントの `event_id` と `stream_id` が表示される。

### 2. `run_once` — 1 往復会話

1 回録音 → STT → LLM → TTS → デバイス再生までを 1 往復で実行する最小ランタイム（固定秒数録音）。

```powershell
uv sync --extra mic --extra stt --extra llm --extra tts
uv run python -m lab_lounge.run_once                    # 既定 5 秒録音
uv run python -m lab_lounge.run_once --record-seconds 10
uv run python -m lab_lounge.run_once --no-play          # 再生をスキップ
```

### 3. `run_loop` — ウェイクワード連続ループ（本番向け）

ウェイクワード検知 → 録音 → STT → ルーティング → Pipeline → TTS → 再生 を繰り返す。

```powershell
uv sync --extra wake --extra mic --extra stt --extra llm --extra tts --extra vad-webrtc

uv run python -m lab_lounge.run_loop                        # wake backend 自動選択
uv run python -m lab_lounge.run_loop --wake-backend porcupine   # 選択肢: porcupine / speech / sherpa / continuous / bg-continuous / keyboard
uv run python -m lab_lounge.run_loop --max-turns 1          # 1 ターンで停止（検証用）
uv run python -m lab_lounge.run_loop --no-play
```

> **キャラの声はヘッドホン（イヤホン）で聞く**: スピーカーで鳴らすと、マイクがキャラの声を拾い、呼んでいないキャラが手を挙げる。

手元の文字起こし（`faster-whisper`）を使うときは、最初の発話を待たせないように、起動のときにモデルを読むので、起動が 5 秒ほど長くなる。

> **wake backend**（`--wake-backend`）: `porcupine`（ウェイクワード、要 `L2_PORCUPINE_ACCESS_KEY` + `porcupine/*.ppn`）/ `speech`（発話で起動）/ `sherpa`（sherpa-onnx 連続認識）/ `continuous`（常時文字起こし + バッファ）/ `bg-continuous`（常時録音 + Dispatcher、応答中も録音継続。**挙手制介入はこのモードのみ**）/ `keyboard`（Enter 手動トリガー）。省略時は `L2_WAKE_BACKEND`、それも無ければ自動選択（`porcupine` を試し、使えなければ（キー未設定など）`speech`、それも使えなければ `keyboard`）。

> **ゲームの後ろでも遅くしない**: Windows は、後ろに回った窓のプログラムを、省電力のコアで控えめに動かすことがある。`run_loop` と irodori のサイドカーは、起動のときに「遅くしなくてよい」と Windows へ伝える（優先度は変えない。測った数字は [`qos.py`](src/lab_lounge/qos.py) の頭にある）

#### dev プロファイルで起動する（`scripts/run_dev.ps1`）

本番履歴（`c2.db`）を汚さずに会話ループを試すための開発モード起動スクリプト。内部的には上記の `run_loop` を呼ぶだけだが、環境変数の読み込みと dev/prod 分離を自動で行う。

```powershell
.\scripts\run_dev.ps1                              # 既定: -WakeBackend continuous -MaxTurns 3
.\scripts\run_dev.ps1 -MaxTurns 0                  # 無制限（Ctrl+C で停止、prod と同仕様）
.\scripts\run_dev.ps1 -WakeBackend bg-continuous -MaxTurns 5
.\scripts\run_dev.ps1 -SkipHealthCheck             # C2 も V2 も置かない構成
```

実行の流れ:

1. **継承した接続先を外す** — 親プロセスから `ANTHROPIC_BASE_URL` などの LLM の接続先を継承していたら、名前を表示して外す（Claude Code などのツールから起動すると継承する）。`preflight` は自分の中でしか外さないので、残すと点検が緑でも `run_loop` は別の相手へ繋がる。
2. **環境変数の読み込み（ファイルが source of truth）** — `.env`（本番と共通の設定 = `OPENAI_API_KEY` / `L2_USE_REAL_LLM` 等を継承）→ `.env.dev`（dev 固有の上書き = ストリーム名・C2 URL）の順に読み込み、いずれも既存のプロセス環境変数を上書きする（過去実行の残値による事故を防ぐ）。
3. **分離値の確認表示** — `REDIS_STREAM_KEY` / `L2_C2_URL`（主）/ `L2_C2_URL_READONLY`（副）/ VAD 設定 / `OPENAI_API_KEY`（`set` / `unset` だけ）を出力。URL は `host:port` で表示し、loopback 以外の host は `[HOST]` に伏せる（起動の出力は貼られることがあるため）。
4. **分離違反の安全チェック** — `REDIS_STREAM_KEY` が本番 `aibyss:events`、未設定、空のどれか、または `L2_C2_URL` が本番ポート `8100` を指していたら **起動を中断**（`bus` は未設定を本番と読むので、行を書き忘れただけで dev 発話が本番 C2 に混入する。空の値は C2 にも HUD にも届かない）。`L2_USE_C2_RETRIEVER` が `true` でない場合は警告のみ。
5. **起動前の確認** — `preflight --static --profile dev` を流し（本物の TTS なら、声も 1 人 1 回ずつ作る。数秒から十数秒の見込み）、C2 と V2 の `GET /health` を確かめる。失敗はまとめて赤く出し、`exit 1` で止まる。
   - **読んでいるストリームの照合**: `/health` の `stream` を実効の `REDIS_STREAM_KEY`（未設定は `aibyss:events`）と比べ、違えば止まる。V2 のポートは dev と prod で同じなので、別のモードの V2 が残っていても 200 を返し、確認が緑のまま字幕と bubble が出なくなるため。`status` が `ok` なのに `stream` がないのは古いプロセスなので、これも止まる。`disabled` はバスを読んでいないので比べず、黄色で知らせて続ける。
   - **C2**: 検索の設定によらず読む（C2 は検索のフラグと無関係に全発話を記録するので）。`L2_ENABLE_TOOLS` と `L2_ENABLE_RAG` と `L2_USE_C2_RETRIEVER` がすべて有効（記憶の検索に使う）なら、問題があれば赤で止まる。検索に使わない設定なら、接続できない、503、`stream` が違うときも止めず、黄色で知らせる（発話は Redis に残り、C2 を戻せば追いつく。`reason=append_failing` でも、C2 は書けなかった発話を ack せずに読み直すので、DB を直せば追いつく）。L2 と V2 だけの構成もこの形で起動できる。
   - **V2 の画面の数**: V2 の行の `ws_clients` で OBS の画面が繋がっているかを読める。足りなければ黄色で知らせるが、OBS を後から起動することもあるので止めない。`L2_OBS_WS_URL` が別の PC を指すなら `lan` が 0 のとき（同じ機械で `/status` を開いていると `total` は 0 にならないため）、loopback か未設定なら `total` が 0 のときに知らせる。
6. **`run_loop` 起動** — `uv run --frozen --all-extras python -m lab_lounge.run_loop --wake-backend <WakeBackend> [--max-turns <MaxTurns>]` を実行（`--frozen` は配信の直前に解決器を走らせないため、`--all-extras` は lock の更新後に extra が古いまま残らないようにするため）。ループ本体（Wake → 録音 → STT → ルーティング → Pipeline → TTS → 再生）は冒頭の[アーキテクチャ](#アーキテクチャ)図のとおり。

| パラメータ | 既定 | 説明 |
|-----------|------|------|
| `-WakeBackend` | `continuous` | run_loop の `--wake-backend` に渡す（上記 6 種から選択） |
| `-MaxTurns` | `3` | 暴走防止のターン上限。`0` 以下なら `--max-turns` を渡さず **無制限** にする |
| `-SkipHealthCheck` | なし | C2 と V2 の `/health` の確認を省く（どちらも置かない構成のため）。`preflight --static` は省かない。C2 だけを置かない構成には要らない（上の黄色の知らせで起動する） |

本番は `scripts/run_prod.ps1`。値は `.env` だけを読み、同じ確認を `--profile prod` で流す（`-MaxTurns` の既定は `0`）。同じシェルで流した `run_dev.ps1` の残りが本番へ渡らないように、`.env.dev` にあって `.env` にない名前は `.env` を読む前に環境から外し、外した名前を灰色で表示する（`.env.dev` の値は読まない）。`REDIS_STREAM_KEY` は未設定なら既定の本番 `aibyss:events` へ向くので通し、`aibyss:events-dev` と空の値は拒否する。dev と prod を切り替えるとき、L2 は `aibyss stop`（`aibyss-workspace/scripts/aibyss.ps1 stop`）では止まらない。先に L2 の窓を Ctrl+C で止める。動いている V2 も止めてから起動する（ポートが同じなので、残っているとストリームの照合で止まる）。Stream Deck などから起動するときは `scripts/l2-start-dev.bat` / `scripts/l2-start-prod.bat` を使う（新しい窓を開き、エラーで終わっても窓が残る）。

**分離の保証**: このスクリプトで起動した L2 は `aibyss:events-dev` のみに XADD し、主 C2 = `http://127.0.0.1:8101`（dev・書き込み先）、副 C2 = `http://127.0.0.1:8100`（prod・read-only 参照）を使う。発話データは本番 `c2.db` に混入せず、過去の本番履歴は参照できる。`REDIS_STREAM_KEY` が本番の値、未設定、空のどれかなら起動しない。

**前提**:
- Redis 起動済み（`aibyss-workspace` で `docker compose up -d`）
- `L2_USE_REAL_TTS=true` なら、irodori サイドカーと VOICEVOX を **`run_dev.ps1` / `run_prod.ps1` より先に**起動しておく。起動前の確認で全員の声を 1 回ずつ作るので、立っていないと `tts-synth/<キャラ>` が FAIL になり、起動が止まる
- 開発 C2（port 8101 / `c2-dev.db` / `aibyss:events-dev`、`aibyss-coral-chronicle/scripts/run_dev.ps1`。検索に使わない設定なら、止まっていても黄色で知らせて起動する）と V2（port 3200、`aibyss-nautilus-v2/scripts/run_dev.ps1`。別の URL なら `L2_V2_URL` で指す）が稼働
- 本番 C2（port 8100 / `c2.db`）は過去の本番履歴を読むための副 C2 で、止まっていても起動できる。止まっている間は、検索のたびに副 C2 の分が `L2_C2_RETRIEVER_BUDGET_MS`（既定 800 ms）で打ち切りになり、本番の履歴なしで続く（`preflight --paid` の `c2/readonly` と `memory` は WARN）。本番 C2 を動かさない期間は `.env.dev` の `L2_C2_URL_READONLY` を空にすれば待たずに済む
- `.env.dev` を作成済み（`cp .env.dev.example .env.dev`）

#### 故障注入（`--inject-invalid-key`、配信前の確かめ）

API キーが無効になった（課金切れ、失効）ときに、配信で API のエラー文を読み上げず、無音にもならず、キャラの定型句で会話が続くことを、dev で実際に流して確かめる。

```powershell
# dev の分離値を環境変数へ入れる（.env を読む前に入れる。load_dotenv は既存の値を上書きしない）
$env:REDIS_STREAM_KEY = "aibyss:events-dev"; $env:L2_C2_URL = "http://127.0.0.1:8101"
uv run --frozen --all-extras --no-sync python -m lab_lounge.run_loop --wake-backend keyboard --inject-invalid-key openai   # openai / anthropic / google
# 終わったら窓を閉じるか、Remove-Item Env:REDIS_STREAM_KEY, Env:L2_C2_URL で戻す
```

- **dev のときだけ受け付ける**: `REDIS_STREAM_KEY` が `aibyss:events-dev` で、かつ `L2_C2_URL` が dev の C2（ポート 8101）を指すときだけ。未設定、空、本番の値のどれかがあれば、何も差し替えずに終了コード 2 で止まる（`run_dev.ps1` は `run_loop` へ追加の引数を渡さないので、上のように直接起動する）。
- **差し替えるのは、このプロセスの中の環境変数だけ**: `.env` などのファイルは読まず、書かない。プロセスを終えれば元に戻る。値は鍵の形ではない固定の文字列で、差し替えたときは WARNING をログに残す。
- **提供元の鍵が丸ごと無効になる**: `openai` は本応答に加えて filler、導入セリフ、埋め込み（記憶の検索）も失敗する（STT が openai なら文字起こしも）。GPT を Azure から呼ぶ設定でも同じになるように、`AZURE_FOUNDRY_API_KEY` も一緒に差し替える。`google` は `GOOGLE_API_KEY` と `GEMINI_API_KEY` の両方を差し替える。
- 見るもの: 定型句が鳴る、V2 の `/status` に赤い帯が出て回復で消える、ログに「エラー:」の読み上げと「Pipeline 失敗」がない。`preflight` には載せない（故障を入れた実行を、配信前の合格に使わないため）。

### 4. `preflight` — 配信前の点検

L2 は配信を止めないために LLM の失敗を握りつぶして別の経路へ落とすので、SDK やモデルが壊れても声は出続け、挙手や協働だけが無音で消える。`preflight` は本番と同じ関数をフォールバックの内側で直接呼び、`None` や例外をそのまま FAIL にする。

使うモデルの終了日が 90 日以内に迫っていれば `model/retiring/<モデル名>`、価格表（`spend.py`）にないモデル名（打ち間違いなど）は `model/unknown/<モデル名>` を WARN で知らせる。知らせるだけで、終了コードは変えない。

```powershell
# 課金なし。実効モデル、キーが通るか、uv.lock との版の一致、SDK の import、配信文脈の鮮度、OBS などを確かめる。
# 本物の TTS なら、手元のエンジンで 1 人 1 回ずつ声も作る（数秒から十数秒の見込み。音は鳴らさない）
uv run --frozen --all-extras --no-sync python -m lab_lounge.preflight --static --profile dev

# 少額の課金あり。本応答、router、filler、Tavily、埋め込み、C2 の検索、記憶の検索、協働を実際に 1 回ずつ流す
uv run --frozen --all-extras --no-sync python -m lab_lounge.preflight --paid --profile dev
```

**前提**:
- `uv sync --frozen --all-extras` で全 extra を入れておく。版の検査（`deps/uv.lock`）は全 extra を見るので、[`optional extras`](#optional-extras) や `run_loop` の節のように extra を選んで `uv sync` した環境では FAIL になる（`uv sync` は選ばなかった extra を消す）。`uv.lock` の `onnxruntime`（`stt-local`）には Intel Mac の wheel がないので、Intel Mac では全 extra を入れられず、この検査は通らない
- `--profile dev` は `.env.dev` でストリームを dev へ向ける（`cp .env.dev.example .env.dev`）。無いと `aibyss:events` へ向くので `--paid` は終了コード 2 で止まる

| 引数 | 説明 |
|------|------|
| `--profile dev\|prod` | 必須。読む env ファイル。`dev` は `.env` + `.env.dev`、`prod` は `.env` のみ。本番の起動前に dev を測る事故を防ぐため既定を持たない。`prod` は `--static` でも `L2_USE_REAL_LLM` と `L2_USE_REAL_TTS` が真でないと FAIL |
| `--allow-prod` | `--paid` で `aibyss:events` への書き込みを許可する（既定は拒否） |
| `--characters mimi,sakura` | 点検するキャラを絞る（既定は全キャラ。必須は mimi / chisame / sakura / octamaid で、残りは別枠）。`--paid` で必須キャラを外すと WARN を出し、配信前の合格には使えない |
| `--collab one\|all\|none` | `--paid` で流す協働の組。`one`（既定）は sakura から chisame への 1 組、`all` はプロバイダを一巡する 3 組。`none` は協働を流さない（配信前の合格には使えない） |
| `--no-pipeline` | `--paid` で Redis と TTS まで通す 1 ターンと協働を省く（配信前の合格には使えない） |
| `--trace` | `--paid` で LangSmith への送信を止めない |

| 終了コード | 意味 |
|-----------|------|
| `0` | 必須の経路がすべて PASS（WARN は含んでよい） |
| `1` | 必須の経路に FAIL がある。想定外のエラーで止まったときも 1（要約の代わりに `想定外のエラー` の行が出る） |
| `2` | 実行を拒否した（本番ストリームへの書き込み、`.env` による LLM 接続先の上書き） |
| `3` | 前提サービスがないので、課金する前に止めた |
| `64` | コマンドラインの誤り |
| `130` | Ctrl+C で止めた |

最後の行の `判定:` は同じ結果を言葉で示す（例: `判定: 合格 (exit 0)`）。課金の前に止まったときも、引数の誤りで止まったときも出る。流していない経路があると `判定: 合格 (exit 0)。ただし配信前の合格には使えません: characters` のように添える。

引数の省略形（`--all` や `--pa`）は受け付けない。`--all` が `--allow-prod` として通ると、本番ストリームの拒否が外れてしまうため。

**`--static` がキーとモデルを確かめる行（`access/<提供元>`）**: `L2_USE_REAL_LLM` が真なら、使う提供元（Anthropic、Google、OpenAI、Azure）に、使うモデルの情報を 1 つずつ聞く（Tavily にはモデルがないので、使った量を聞く）。文は送らないので料金はかからず、ふだんは 1〜2 秒で済む。期限の切れたキーと、提供の終わったモデルを、配信の最初の一声の前に見つけるため。

| 行 | 意味 | 直し方 |
|---|---|---|
| `[PASS ] access/google` | キーが通り、使うモデルがある | — |
| `[FAIL ] access/google` | キーが断られた（書き間違い、期限切れ、提供元に止められたキー） | 行に出ている名前のキーを、`.env` に入れ直す |
| `[FAIL ] access/google/<モデル名>` | その名前のモデルがない | 行の「使う所」を見て、`characters.py` か `.env` のモデル名を直す（記憶の検索は `retriever.py`、文字起こしは `stt.py` の定数） |
| `[WARN ] access/google…` | 断られたが、つなぎや導入セリフだけで使っている（答えは出る）。または、つながらないなどで確かめられない | 前の場合は、配信の後で直してもよい。後の場合は、ネットワークと、キーの権限を見る |

必須でないキャラだけが使うものは `[FAIL*]` になり、合否に数えない。確かめられないだけなら、起動は止めない。Azure が答えるのは「もとのモデルがあるか」までなので、デプロイの有無は `--paid` で確かめる。前払いの残高が切れていることも、ここでは分からない。

**`--static` が作る声（`tts-synth/<キャラ>`）**: `L2_USE_REAL_TTS` が真なら、irodori と VOICEVOX を使うキャラの声を、本番と同じ関数で短い決まった文から 1 回ずつ作る。手元のエンジンなので課金はなく、音声は一時フォルダに作って捨てる。行は `[PASS ] tts-synth/mimi: 2.1 秒` のように出る。irodori は、動いている版も `[INFO ] tts-engine/irodori: v5` のように知らせ、その版の設定がない声は、作らずに FAIL にする。設定の形が正しいこと（`tts-config/<キャラ>`）と、声が実際に出ることは別なので、行も別にしている。起動直後の遅い 1 回目を点検が引き受けるので、配信の最初の発話も待たされにくい。`run_dev.ps1` と `run_prod.ps1` もこの点検を流すので、irodori サイドカーと VOICEVOX は先に起動しておく。`--paid` では流さない（1 ターンを通しで流すときに声を作るため）。

**`--paid` の前提**: Redis、`L2_ENABLE_TOOLS` と `L2_ENABLE_RAG` と `L2_USE_C2_RETRIEVER` がすべて有効なら C2（`GET /health` が 200 を返すこと。ポートが開いているだけでは足りない）、必須キャラの TTS エンジン（irodori を使うキャラがいれば `aibyss.ps1 start -Irodori`、VOICEVOX）。`L2_USE_REAL_LLM` と `L2_USE_REAL_TTS` が真でないと、課金する前に止まる。`--no-pipeline` は Redis と TTS を前提にしないので、`L2_USE_REAL_TTS` を問わず、`tts/*` と `tts-config/*` の行は記録だけで合否に数えない。

**初回の少額の流し方**: 全キャラへ流す前に、1 キャラだけで LLM の経路を確かめられる。

```powershell
uv run --frozen --all-extras --no-sync python -m lab_lounge.preflight --paid --profile dev --characters octamaid --no-pipeline --collab none
```

Redis と TTS エンジンは要らない（`tts/octamaid` はエンジンがなければ `[FAIL*]` になるが、合否に数えない）。既定の設定なら、router、意図判定、filler、本応答を 1 回ずつ呼ぶだけで済む（`L2_ENABLE_TOOLS` や `L2_ENABLE_RAG` を有効にしていれば Tavily や埋め込みも 1 回ずつ流れる）。`.env` で `L2_USE_REAL_LLM=true` にし、`OPENAI_API_KEY`（本応答と filler）と `ANTHROPIC_API_KEY`（router と意図判定）を入れる。`L2_USE_LLM_ROUTER`、`L2_USE_INTENT_GATE`、`L2_USE_HANDRAISE` をすべて `false` にすれば、OpenAI のキーだけで流せる。`L2_ENABLE_TOOLS` も有効にして C2 を求める設定なら、上の前提のとおり C2 も要る（なければ `.env.dev` の `L2_USE_C2_RETRIEVER` を `false` にする）。必須キャラを外し、TTS も通さないので、配信前の合格には使えない。

TTS まで通すときは `--no-pipeline` を外す。irodori の声（`voices-v5.json` と `voices.json`、見本の声）は公開していないので、第三者は VOICEVOX を使う `octamaid` で試せる（本応答と filler は OpenAI、TTS は VOICEVOX。router と意図判定の既定は Anthropic）。

**`--paid` が流さない経路**: 本応答が FAIL のキャラは `pipeline` を `SKIP` にします。同じ Agent を通すので情報が増えず、壊れた応答が続くと待ち時間と課金だけが増えるためです。呼び出し側の本応答が FAIL なら、その組の協働も同じ理由で `SKIP` にします。`L2_ENABLE_TOOLS` が無効なら本番は `ask_character` を使わないので、協働も `SKIP` にし、`tools` の WARN で配信前の合格に使えないと知らせます。同じく本番は `retrieve_memory` も使わないので、`embeddings`、`c2`、`memory` も `SKIP` にして課金しません（`L2_ENABLE_RAG` だけが真なら `--static` が「RAG は効きません」と `WARN` で知らせます）。ほかに、名前を指定して流した `pipeline/ruka`（ルーティングの対象外）は常に `SKIP`、別枠のキャラの TTS エンジンが落ちていれば `pipeline` を `SKIP`、無効なフラグの経路（router、filler、Tavily、埋め込み、C2）も `SKIP` です。

**`memory` の行**: 本番の `retrieve_memory` を、本番の組み立てと予算（`L2_C2_RETRIEVER_BUDGET_MS`、既定 800 ms）で 1 回流します。埋め込み 1 回分（C2 が有効なら C2 側の埋め込みも 1 回分）の課金が増えます。エラー文が返るか seed の検索が例外になると `FAIL`、C2 の打ち切りや HTTP エラーは `WARN` です（理由と ms を出します。1 回の遅さでは止めません）。戻り値は実発話を含むので、ms と件数と出どころの内訳だけを表示します。`c2` の行は 5 秒待って `search_mode` を見るだけなので、予算切れは `memory` でしか見えません。seed の索引（`L2_KB_PATH`、既定 `./data/index`）を読めないことは `--static` の `rag/index` で課金の前に分かります（未構築なら `scripts/build_index.py`）。埋め込みは OpenAI 固定なので、`--characters` で OpenAI のキャラを外しても `OPENAI_API_KEY` を確かめます。

**`--paid` の副作用**: dev ストリームへ `preflight-<時刻>` の `stream_id` で publish するので、dev の C2 と V2 の HUD に点検の発話が入り、以後の dev の記憶にも混ざりうる。`data/audio/` に WAV が残る（gitignore 済み）。音は鳴らさず、OBS の立ち絵も切り替えない。`--allow-prod` を付けると、これらが本番の正史に恒久的に残る。`L2_DEBUG_ARTIFACTS` と LangSmith への送信は止めて流し、本番で有効なら `flag/*` の行に「この実行では止めています」と出す。

**期待される出力（抜粋。秒数と tokens は一例）**:

```text
[PASS ] deps/uv.lock: 147 件が lock と一致
[INFO ] model/mimi: main=openai:gpt-6.2-sol filler=gpt-5.4-mini
[PASS ] key/openai: set
[INFO ] url/REDIS_URL: loopback:6379
[WARN ] stream_context: data/stream_context/current.md は 2026-05-24 更新（160 日前）。今日の話として全キャラの prompt に入ります
[FAIL*] filler/aruka: claude-sonnet-5-6: None が返りました (空応答)
[PASS ] memory: 412ms docs=5 c2=2 c2-recent=1 seed=2
[PASS ] main/mimi: gpt-6.2-sol 7.9s api=responses source=structured_response in=13980 out=210 steps=1 called=-
[PASS ] collab/sakura->chisame: claude-sonnet-5-6 21.4s steps=2 called=ask_character_tool chunks=2

PASS 36 / FAIL 1 / WARN 2 / SKIP 1 / 本応答の tokens in=52310 out=840
  FAIL（別枠） filler/aruka
判定: 合格 (exit 0)
```

`api=` は応答が通った API（OpenAI は `chat` か `responses`、他はプロバイダの名前）。`called=` はモデルが呼んだツールで、渡したツールではない（構造化出力の受け取りに使うものは除く）。

`[FAIL*]` の行と要約の「（別枠）」は、終了コードに影響しない FAIL の印で、必須でないキャラ（aruka）などに付く。声で話さないキャラ（ruka、`speaks=False`）は、`--characters ruka` と名前を指定しない限り流さない。要約の下に並ぶ `FAIL` が、印のないものを含めて今回の失敗の一覧。

出力は配信中のコンソールや記録に貼られることがあるので、API キーは `set` / `unset` だけで、値、発話本文、接続先の host は表示しない（loopback の `127.0.0.1` などは調査の手がかりなので残す）。API の応答やモデルの出力に由来するエラーも、画面には型と status、短い `type` / `code` / `param` だけを出し、全文は `logs/preflight/`（gitignore 済み）に残す。手元の例外も、文言に載った相手の応答は切り、URL は `<URL>`、設定された接続先の host は `[HOST]`、ホームのパスは `~` と表示する。

**トラブルシュート**:
- `deps/uv.lock` が FAIL: extra を選んだ `uv sync` や素の `uv sync` で、残りの extras が消えている。`uv sync --frozen --all-extras` で直る
- `tts-config/<キャラ>` が FAIL: 声の設定（`voices-v5.json` か `voices.json`）がないか、voice が未登録か、参照音声がないか、JSON やタグの型の形が違う。既定の場所と `.env.example` の値は作者の環境のものなので、`L2_IRODORI_VOICES_JSON` で自分の `voices.json` を指す（`voices-v5.json` は同じフォルダから探す。別の場所なら `L2_IRODORI_VOICES_V5_JSON`）。全文は `logs/preflight/` に残る。LLM の経路だけ確かめるなら `--no-pipeline` で流せる
- `tts-synth/<キャラ>` が FAIL: 声を実際に作れなかった。「つながりません」なら、エンジンを先に起動する（irodori は `aibyss-workspace/scripts/aibyss.ps1 start -Irodori`、VOICEVOX は `docker start aibyss-voicevox`）。同じエンジンを使う残りの人は、試さずに FAIL になる（時間切れのときも同じ）。「HTTP 500」のように 1 人だけが落ちるなら、その声の参照音声や設定の中身を疑う。「動いている irodori サイドカーは v5 ですが」と出たら、その版の設定に、そのキャラを足す（急ぐときは、設定のある版でサイドカーを起動し直す）。「秒以内に声を作れませんでした」なら、エンジンが固まっていないかを見て、重いだけなら `L2_PREFLIGHT_SYNTH_TIMEOUT_SEC` を延ばす。全文は `logs/preflight/` に残る。アルカだけは `[FAIL*]` で合否に数えないが、オクタメイドの送り出しが不調になったときに、声で知らせる役が欠ける
- 終了コード 2 で `aibyss:events へ書き込むので止めました`: `--profile dev` なら `.env.dev` がないか `REDIS_STREAM_KEY` の誤り。`--allow-prod` は本番の正史へ書くので、dev の点検で付けない
- `stream_context` が FAIL: `current.md` が UTF-8 以外で書かれている（PowerShell 5 の `>` など）。本番も起動時に同じ理由で落ちるので、UTF-8 で書き直す
- `obs` が WARN で「形が不正です」: `L2_OBS_WS_URL` の形が不正（port が数字でないなど）。本番は OBS 連携を無効にして起動を続ける（立ち絵が動かず、V2 の `/status` に「OBS 未接続」の帯が出る）。`ws://host:port` の形に直す
- `flag/<設定名>` や `url/<設定名>` の値が読めない: 今の設定で本番が読むものは FAIL、読まないものは WARN（値は表示しない）。`flag/L2_VOICEPEAK_*` のように配信に出ないキャラだけが使うものは `[FAIL*]`
- `env/quoting` が WARN: ダブルクォートの中の `\r` や `\v` が制御文字に変わっている。`python-dotenv` と `run_*.ps1` で読み方が違うので、パスは引用符を外して書く
- `run-script/*` が WARN: `run_dev.ps1` / `run_prod.ps1` が起動を拒否する組（dev で `.env.dev` がない、dev で `L2_C2_URL` が `:8100`、prod で `:8101`）
- `env/proxy` が WARN: `HTTP_PROXY` か `ALL_PROXY` があり、`NO_PROXY` に `127.0.0.1` がない。`HTTP_PROXY` なら C2 の検索と TTS の接続がプロキシを通る。`ALL_PROXY` だけなら C2 の検索の接続だけが通る（TTS の `urllib` は `ALL_PROXY` を読まない）。`run_dev.ps1` / `run_prod.ps1` の `/health` の確認はプロキシを通らないので、確認だけが緑で本番が繋がらないことがある。`NO_PROXY=127.0.0.1` を足す
- `obs` が WARN で「立ち絵（`<slug>_neutral`）がありません」: グループがあっても、中のソース名が `<slug>_<pose>` でないと立ち絵は切り替わらない。接続の失敗の理由は `logs/preflight/` に残る
- `schema` が FAIL: Event Envelope のスキーマが見つからない。`aibyss-workspace` を兄弟に clone するか、`AIBYSS_SCHEMA_PATH` でスキーマのファイルを指す。本番はダミー起動でも全ターンが落ちる
- `persona/<slug>` が FAIL: 人格のファイルが空か UTF-8 以外。空なら人格なしで応答し、UTF-8 以外ならそのキャラのターンがすべて落ちる
- `tts-config/readings`: FAIL は `L2_IRODORI_READINGS_JSON` の辞書が壊れている（JSON の誤り、UTF-8 以外、読みが文字列でない）状態で、irodori の発話が落ちる。WARN は辞書がないか空の状態で、声は出るが英単語や固有名詞を誤読する
- `voice-notice` が WARN: アルカとオクタメイドの LLM が同じ提供元になっている。声が届かないときは 2 人が互いの不調を知らせるので、そこが止まると知らせる役も一緒に止まる。どちらかの `llm_provider`（オクタメイドは `L2_LLM_PROVIDER`）を別の提供元にする
- `filler-cache` が WARN: opener の言葉はあるのに WAV がなく、応答を待つ間が無音になる。WAV は git に入らないので、新しい環境では TTS エンジンを起動して `uv run --frozen --all-extras --no-sync python scripts/generate_filler_cache.py` を一度流す
- `mode/L2_NO_PLAY`: 真だと音声を一切再生しない。`--profile prod` では FAIL、`dev` では WARN
- `url/L2_TTS_VOICEVOX_URL` が WARN: 末尾の `/` は外す（本番は `//audio_query` へ送る）。`50021` の警告は Windows だけで、macOS / Linux では VOICEVOX の既定のまま使える
- `pipeline` が WARN: 1 ターンの中で本番が握りつぶした警告があった（記憶の検索や bubble の発行など）。ERROR のログがあれば FAIL になる。行には件数だけを出すので、全文は `logs/preflight/` で読む
- `pipeline/<キャラ>` や `collab/<組>` が FAIL で「劣化が記録されました（本番なら /status に帯が出ます）: <種類>」: 1 ターンの中で、本番なら V2 の `/status` に赤い帯が出る失敗（Agent のフォールバック、定型句、TTS の失敗、協働先の失敗など。種類は `degradation.py` の `KINDS`）が起きた。声が出ていても FAIL にする。配信前の確かめでは、この種類が 0 であることを見る。理由の全文は `logs/preflight/` のログで読む
- `pipeline` が FAIL で「音声の長さが 0 です」: TTS エンジンが空の音声を返している。本番の合成は例外にならないので、声が出ないまま 1 ターンが終わる
- `tavily`、`embeddings`、`memory`、`pipeline` の `TimeoutError: <秒>s を超過`: 相手が応答を止めている。timeout のない経路なので、点検の壁時計で打ち切る（Tavily は本番の `web_search` と同じ 8 秒、埋め込みは 30 秒、1 ターンは 420 秒）
- `model/collab-override` が WARN: `L2_ASK_CHARACTER_MODEL_OVERRIDE` があると、キャラの設定によらず協働先は全員 `L2_LLM_PROVIDER` のこのモデルを使う。意図した設定でなければ消す
- `model/retiring/<モデル名>` が WARN: 提供元が発表した終了日まで 90 日以内か、もう過ぎている。終わったモデルは呼べず、つなぎや挙手は無音で消える。行の「使う所」のモデルを替える（本応答とつなぎは `characters.py`。空のキャラは `L2_LLM_MODEL` と `L2_LLM_FILLER_MODEL`。導入セリフは `characters.py` のつなぎのモデルで作り、空なら `gpt-5.4-mini` で固定。router と意図判定は `L2_LLM_ROUTER_MODEL` と `L2_INTENT_GATE_MODEL`）。提供元が案内している後継は、`spend.py` の価格表の `note` にある
- `model/unknown/<モデル名>` が WARN: 価格表（`spend.py` の `PRICES`）にない名前。打ち間違いなら直し、新しいモデルなら表に足す
- `url/azure` が FAIL: `AZURE_FOUNDRY_OPENAI_ENDPOINT` がないか、Azure の宛先（`https://<リソースの名前>.openai.azure.com/` など）の形ではない。鍵を知らない相手へ送らないよう、ほかの宛先では呼ばない
- `flag/L2_AZURE_MODELS` が WARN: 一覧に知らない名前（打ち間違いなど）があるか、一覧のモデルをどこも使っていない。声は出るが、GPT は OpenAI へ直接つないでいる
- Azure から呼ぶキャラの `main/<キャラ>` が 404 で FAIL: 一覧のモデルと同じ名前のデプロイが、Azure にない
- `uv run` の `--no-sync` を外すと、実行前の同期で壊れた環境が黙って直り、版の検査が意味を失う
- `import/anthropic` が FAIL で版は一致している: Windows のパス長の上限。anthropic は名前の長いファイルを含むので、`LongPathsEnabled` が無効なら venv のパスは約 110 文字以内に収める（今の lock の anthropic 2.23.0 で確かめた上限は 117 文字。版が上がると短くなることがある）
- 終了コード 3 で `C2`: C2 の `/health` が 200 を返していない。起動していないか、Redis を読めていないか（consumer が止まると listen したまま 503 を返す）、DB に書けていない（`reason=append_failing`）。C2 の README の `/health` の節で理由を読める
- 終了コード 3 で `irodori`: `aibyss-workspace/scripts/aibyss.ps1 start -Irodori` で起動する（weights が未取得なら先に `scripts/run_irodori_sidecar.ps1 -AllowDownload` を 1 度流す）
- ツールから起動すると `ANTHROPIC_BASE_URL` などを継承するが、点検は外してから流し、`env/inherited` の WARN で外した変数名を知らせる。同じシェルから `python -m lab_lounge.run_loop` を直接起動すると継承したまま動くので、接続先や認証が変わる（`run_dev.ps1` / `run_prod.ps1` は外してから起動する）
- `.env` がそれらの接続先を指定していると終了コード 2 で止まる（本番と別の相手を測らないため）

**確かめないもの**: マイク、音声の再生、OBS の表示は人の確認が要る。STT（`L2_USE_REAL_STT` の経路とモデルの読み込み）、ウェイクワード、VAD、挙手の状態機械は流さない。C2 への書き込みと V2 の受信も確かめない（publish までを見る）。協働は既定で 1 組だけで、2 人目への連続した振りは通らない。

### 5. 計測の道具 — リプレイ、probe、c2_probe、spend

モデルや SDK、設定を変えたときに、「判定が変わったか」「速さと費用が変わったか」を数字で言うための道具です。
どれも配信の本流から呼ばれず（消しても配信の挙動は変わらない）、`python -m lab_lounge.<名前>` で流します。
**有料の道具（LLM を呼ぶもの）は、`--max-usd` で上限を渡し、送る前の見積もりが上限を超えるなら 1 件も送らずに止まります。**
見積もりは多め（入力は本文の bytes / 2 tokens、出力は最大出力まで出たとみなす）なので、`--max-usd` は「予約が 1 回分は入る余裕」を持たせて決めます
（足りないと、実際には余っていても次の 1 回を送る前に止まります）。1 回分の目安は、`probe agent` が始めに画面へ出す「予約の目安」（キャラごとのモデルの
最大出力 × 出力単価）。Agent は 1 回の呼び出しで複数の step を送るので、全体の見込みは「予約の目安 × step 数 × 呼び出し数」より低く収まります。
止まった回（上限、Ctrl+C など）も、`meta.json` に状態（`status`）と、そこまでの集計が残ります。同じ名前では流し直せないので、別の `--label` で流します。

| 道具 | 測るもの | 課金 |
|---|---|---|
| `spend` | 価格表と、支出の記録（`data/probe/spent.json`）の要約 | なし |
| `replay_set` / `replay` | 判定（挙手の候補、承認、呼びかけと言及、複数名の振り分け）の答えの変化 | あり |
| `probe raw` | 判定と filler の LLM 呼び出しの時間（p50 / p90 / 最大）、失敗、tokens、費用 | あり |
| `probe agent` | 本番と同じ Agent の全体の時間、step ごとの時間と tokens（キャッシュの読み書きを含む）、道具の発火、費用 | あり |
| `probe history` | 過去の実走ログの、キャラごと・月ごとの Agent の時間（数字だけ） | なし |
| `c2_probe latency` | C2 の検索の時間の分布（cold / warm）としきい値を超えた割合、予算の目安 | C2 側の埋め込みのみ |
| `c2_probe timeouts` | 過去の実走ログの C2 のタイムアウトを、月ごと・日付の前後ごとに数える | なし |

**出力の約束**: 画面と、`data/probe/` `data/replay/` の数字のファイルには、発話の本文も、モデルの答えも出しません（件数、率、時間、tokens、費用、決まった形の判定の答えだけ）。
本文やモデルの出力を含みうるファイルは、それぞれの `private/` に分けて置きます（`data/replay/private/`: リプレイのセット、確認のファイル、生の答え、WARNING のログ。`data/probe/private/`: Agent の返答の本文、WARNING のログ、配信文脈の写し）。
`private/` は人だけが開くフォルダです。Claude などの自動化には、`private/` を開かせず、直下の数字のファイルだけを読ませてください。
モデルの返答の本文は、聴き比べ用に `probe agent` の `data/probe/private/agent_<名前>.jsonl` だけに書きます（直下の `agent_<名前>.metrics.jsonl` は同じ行から本文を除いたもの）。`data/` は gitignore 済みで、実の配信ログから作ったものを含むので、そのまま共有しないでください。
実走ログ（`logs/runs/`）には発話が入っているので、集計の道具は先頭の形だけを読み、本文は読みません。

**流す前に**: `src/lab_lounge/measure_sets/` の合成の行（リプレイの期待値つきの行、計測の発話、C2 の問い合わせ）を、自分の公開してよい文面で用意します（`probe` と `c2_probe` は、無ければ何も送らずに断ります。`replay` は、無ければ合成の行なしで流します）。

```bash
# 価格表（出典の URL と確認日つき）と、支出の記録
uv run --frozen --all-extras python -m lab_lounge.spend prices
uv run --frozen --all-extras python -m lab_lounge.spend show
```

**判定のリプレイ**（モデルや判定の変更の前後で、答えが変わった行を数える）:

```bash
# 1) 実走ログから、過去の発話の固定のセットを組む（画面は件数だけ。--dry-run で数えるだけ）
uv run --frozen --all-extras python -m lab_lounge.replay_set build
#    data/replay/private/review.md の、外したい行の行頭を [x] にしてから
uv run --frozen --all-extras python -m lab_lounge.replay_set exclude

# 2) 少数で単価を確かめてから、基準の回を 2 回流す
uv run --frozen --all-extras python -m lab_lounge.replay run --profile dev --label canary --canary 5 --reps 1 --max-usd 0.05
uv run --frozen --all-extras python -m lab_lounge.replay run --profile dev --label base --reps 2 --max-usd 1.0

# 3) 変更の後に同じセットを流し、基準と比べる。違う行だけを確認のファイルへ書き、印を付けて採点する
uv run --frozen --all-extras python -m lab_lounge.replay run --profile dev --label after --reps 1 --max-usd 1.0
uv run --frozen --all-extras python -m lab_lounge.replay compare --base base --run after   # 承認の反転があれば終了コード 1
uv run --frozen --all-extras python -m lab_lounge.replay review  --base base --run after
uv run --frozen --all-extras python -m lab_lounge.replay score   --base base --run after
```

**速さと費用**（`probe`。LLM の呼び出しは `--max-usd` の上限つき）:

```bash
# まず 1 キャラ 1 本で、道具の欄、モデル、費用を確かめる
uv run --frozen --all-extras python -m lab_lounge.probe agent --profile dev --label canary --characters mimi --limit 1 --max-usd 0.2

# 判定と filler（6 グループ × n=30）、Agent（4 キャラ × 計測の発話、呼び出しの間 2 秒。アルカは --characters aruka と書いたときだけ）
uv run --frozen --all-extras python -m lab_lounge.probe raw   --profile dev --label baseline --max-usd 1.0
uv run --frozen --all-extras python -m lab_lounge.probe agent --profile dev --label baseline --max-usd 3.0

# 過去の実走ログの月ごとの時間（課金なし。数字は data/probe/history_<名前>.json にも書く）
uv run --frozen --all-extras python -m lab_lounge.probe history --label past
```

- `probe agent` は、本番の組み立て（人格、配信文脈、日時の system prompt、道具のスキーマ）のまま、道具だけを長さを固定した定型の応答に差し替えます（外の検索や記憶、他キャラの発話を呼ばないので、本応答の LLM の時間だけが測れます）。
  配信文脈は最初の回の写し（`data/probe/private/stream_context_snapshot.md`）を、後の回も使います。取り直すなら `--refresh-snapshot`。`L2_ENABLE_TOOLS` が無効だと、本番は Agent を通らないので断ります。
- 時間切れ（`L2_AGENT_INVOKE_TIMEOUT_SEC`）に当たったら、記録してからプロセスごと終えます（取り残したスレッドの課金を止めるため）。`agent.invoke` の中（SDK など）が自分で投げたタイムアウトは、普通の失敗として記録して続けます。
- 全体で 30 分ほどかかるので、キャラ（と `raw` のグループ）は、発話の番号ごとに交互に流します（API の混み具合の変化が後のキャラに偏らないように）。`cold` はキャラごとの 1 本目で、DNS や TLS を払うプロセスの最初の呼び出し、提供元ごとの最初の呼び出しには、別に `first_in_process` / `first_for_provider` の印が付きます。
- tokens の入力は 2 つの名前で区別します: `in_total`（キャッシュの読み書きを含む合計。LangChain の `input_tokens` と同じ意味）と `in_uncached`（キャッシュに当たらなかった入力。Anthropic の `input_tokens` と同じ意味）。`cache_read` / `cache_creation` と並べて、キャッシュの効果を比べます。usage を拾えない提供元が 1 社でもあれば、止まります（提供元ごとに確かめています）。
- 道具の欄は、成功の回で定型の応答を返した道具の数です。失敗の回でも、失敗の前に返した道具は「（失敗の回 …）」として分けて出します（「道具の結果を受けた次の step で止まる」といった失敗の形を、集計から落とさないため）。
- 時間は `time.perf_counter()` で測ります（`spend.stopwatch()`）。Windows の Python 3.12 の `time.monotonic()` は約 15.6 ms ごとにしか進まず、数百 ms の判定や C2 の検索の時間では誤差が目立つためです。

**食べ比べ**（後継のモデルを、同じ発話で比べる流れ）:

1. 基準の回を流しておく（上の `baseline`）。
2. 新しいモデルを 1 行で足して、同じ発話で `agent` を流す。`--llm provider:model` で、4 キャラ全員をそのモデルに差し替えられます。モデルが価格表（`spend prices`）に無ければ、送らずに止まるので、先に価格を確かめて表へ足します（一時的な上書きは `--price model=入力,出力[,キャッシュ読み[,キャッシュ書き]]`、使ったことは記録に残ります）。
   Anthropic の新しい世代のモデルは、考えない設定と、道具の強制を受け付けるかがモデルごとに違い、合わないと 400 で拒まれます（temperature は、どのモデルも既定以外の値を断るので、L2 は送りません）。GPT-6 の世代は、道具を Responses API でしか受け付けないモデルがあり、答えの型を道具として渡して道具を強制すると、答えを終えられないことがあります（L2 は API の構造化出力で渡します）。GPT-6 も Gemini 4 の世代も、考える量を書かないと長く考えます。送り方は `src/lab_lounge/llm.py` の表（`get_model_settings`）で決めているので、行が無ければ先に足します。
   ```bash
   uv run --frozen --all-extras python -m lab_lounge.probe agent --profile dev --label try_new --llm anthropic:<新しいモデル> --max-usd 3.0
   ```
3. `data/probe/agent_baseline.metrics.jsonl` と `agent_try_new.metrics.jsonl`（数字だけ）で、step ごとの時間、tokens、`cache_read` / `cache_creation`、費用を比べる。画面にもキャラごとの cold / warm の p50 / p90 と費用が出ます。
4. 声の聴き比べは、`private/agent_<名前>.jsonl` の返答の本文を、同じ発話 id で並べて読む（本文はここにだけあります）。
5. 判定（挙手の候補と承認）のモデルを変えるときは、`replay` の基準と比べて反転が 0 であることも見る。

**C2 の検索の時間**:

```bash
# 前提: C2 を起動しておく（この道具は起動しない）。最初に /health を見て、届かなければ何も送らず終了コード 3
uv run --frozen --all-extras python -m lab_lounge.c2_probe latency --profile dev --label first
# 過去の実走ログのタイムアウト。2026-10-31（接続先を 127.0.0.1 に直した日）の前後も分ける
uv run --frozen --all-extras python -m lab_lounge.c2_probe timeouts --label past
```

- `latency` は、本番の retriever と同じ形の要求（`GET /retrieve?q=..&k=..`、`GET /retrieve/recent?k=..`、リクエストごとに新しい接続）を、`L2_C2_URL`（と、あれば `L2_C2_URL_READONLY`）へ送ります。読むだけです。時間切れは 10 秒と長めにして分布を見ます。1 周目を cold、2 周目以降を warm とし、warm の p99 を収める最小の値（100 ms 刻み）を予算の目安として出します（失敗は時間切れまで待った 1 件として数え、warm の失敗が 1% を超えるときは目安を出さずに理由を出します）。`localhost` と `127.0.0.1` の比べは別の問いなので `host_compare` と呼びます。送り先が loopback でなければ、ホスト名は画面にも meta にも出さず `remote` とポートだけにします。本番の設定に合わせて、`L2_USE_C2_RECENT` が true でない、または `L2_C2_RECENT_SCOPE=session` のときは `/retrieve/recent` を測らず（理由を出します）、`L2_USE_C2_RETRIEVER` が true でなければ、本番は C2 を使わないと警告します。
- `timeouts` の分母は検索の呼び出し数、分子は retriever ごとのタイムアウトの行数なので、比は確率ではありません（出力の注記にも書いてあります）。Agent が 1 度も答えなかった回（最も悪い回）も含め、含めた本数を注記に出します（`probe history` も同じ）。

**終了コード**（`probe` / `c2_probe` / `replay`）: 0 正常、1 失敗（呼び出しの失敗、時間切れ、承認の反転）、2 断った（同じ名前の回がある、入力が無い、ツールが無効）、3 前提サービスなし（`c2_probe latency` の /health）、4 上限・価格表にないモデル・usage の拾い損ねで止めた、64 コマンドラインの誤り。

**補助の道具**: `tests/bench_ttft.py` は、モデルを切り替えるときの TTFT の目安を見る道具で、採否の根拠にしません（Agent を通さない短いプロンプトだけを測ります）。Claude のモデルには temperature を送らず、`[skip]` を含む失敗が 1 つでもあれば終了コード 1 で終わります。

### 新しいモデルを試す手順

キャラのモデルは `characters.py` で決まる。新しいモデルは次の順で試す。有料の道具は `--max-usd` で上限を決め、小さい回数から流す。

1. モデルごとの設定の表（`src/lab_lounge/llm.py` の `_MODEL_SETTINGS`）と価格表（`src/lab_lounge/spend.py` の `PRICES`）に 1 行ずつ足す。特別な設定が要らないモデルは、価格の行だけでよい
2. 契約テスト（偽のサーバで、送る中身を確かめるテスト。課金はない）の一覧にモデル名を足して流す。一覧は `tests/contract/test_contract_model_settings.py`（Anthropic）か `test_contract_openai_google_settings.py`（OpenAI と Google）。コマンドは `uv run --frozen --all-extras pytest tests/contract -q`
3. いまのモデルと比べる。判定は `replay`、待ち時間と費用は `probe`（上の「[計測の道具](#5-計測の道具--リプレイprobec2_probespend)」の例）
4. 声にして、人が聴き比べる
5. `characters.py` の 1 行（`llm_model`。つなぎは `filler_model`、提供元が変わるなら `llm_provider` も）を替える。テストには今のモデルを書き写した所（`_CURRENT_IN_TABLE` と `tests/contract/goldens/`）があるので、契約テストを流し直して、赤くなった所を直す

- 戻すときは、`characters.py` の行を戻す
- 判定役のモデルは、`.env` の `L2_LLM_ROUTER_MODEL` と `L2_INTENT_GATE_MODEL` で替える
- 終了日の決まったモデルは、`PRICES` の `retires_on` に日付があれば、`preflight` が 90 日前から `model/retiring/<モデル名>` で知らせる
- ちさめさんは、設定文の「答え方のお手本」とモデルを組で選んでいる。替えるときは一緒に見直す
- GPT を Azure から呼んでいるなら、`L2_AZURE_MODELS` も書き替える

### 6. `stream_record` — 配信 1 回の記録を 1 枚にまとめる

配信のあとに、配信者の発話（L2 の実行ログ）と、キャラが実際に鳴らした返事（C2）を、時刻順に並べた Markdown を 1 枚作る。
「さっきの数字」や「前回はどこまで」を、あとから引くための元の記録になる。ログも C2 も読むだけで、LLM は呼ばない（課金なし）。

```powershell
# 配信のあと、C2 を止める前に。いちばん新しいログの日の分を全部（途中で L2 を起動し直していても、つながる）
uv run --frozen --all-extras python -m lab_lounge.stream_record

# 日付を選ぶ（1 日は、朝 5 時で区切る）
uv run --frozen --all-extras python -m lab_lounge.stream_record --day 2027-01-05
```

- 出力は `logs/records/stream_YYYYMMDD.md`（gitignore 済み）。**L2 が聞き取った発話の全文が入る**（配信の前後の、配信の外の話も）。公開の場所や、ほかの人が見る場所へ置かない。画面には、件数と時刻だけを出す
- 名前を呼ばなかった発話も入る。抜けなく残るのは、聞き方が `bg-continuous` のとき（`scripts/l2-start-prod.bat` と `l2-start-dev.bat` は、この形で始める）。`continuous` では、キャラが考えている間と話している間の発話が入らず、ほかの聞き方では、発話そのものが入らない
- つなぎの言葉と、挙手の一声は入らない。抜けがあると分かったとき（上の聞き方、C2 に届かなかった返事）は、画面と 1 枚の両方に書く
- 同じ日の記録がもうあるときは、書かずに止まる（作り直すのは `--force`）。C2 が答えないときも、何も書かずに止まる（終了コード 3）

**次の回へ引き継ぐ**: 何回かに分けて配信するシリーズは、この記録から引き継ぎノートを書く。書き方と欄は [`handover.example.md`](data/stream_context/handover.example.md)。要点を次の配信の `current.md` の「前回からの引き継ぎ」に写すと、話すキャラ全員が、前回の終わりを知った状態で始まる。

---

## 主要サブシステム

- **キャラクター・ルーティング** (`router.py`) — wake hint → 文字列一致 → LLM router（`L2_USE_LLM_ROUTER`）→ default の優先順で担当キャラを決定。「桜が咲いた」や「ミミズ」のように、名前と同じ文字が入ったふだんの言葉は、文字列一致で数えない（言葉の一覧は `characters.py` の `not_calls`）。
- **挙手制自発介入 / Dispatcher** (`dispatcher.py`) — `bg-continuous` 上で「呼ばれていないが自分の関心領域に触れた」発話に対しキャラが自発的に挙手し、ルカが承認/却下する。発話ごとに「挙がっている手への返事か（「さくらさん、どうぞ」）→ 名前を呼んだ文か → 新しく手を挙げるキャラがいるか」の順に見るので、名前を呼べば本人が答え、ほかのキャラの挙手には変わらない（だれかの応答中に見るのは、手への返事と挙手だけ）。名前が話に出ただけの文では、手を挙げるキャラがいるかも見る（`L2_USE_INTENT_GATE` がオフのときは見分けず、名前があれば呼びかけとする）。状態機械は IDLE / RESPONDING / HANDRAISING。承認/却下/lapse（既定 300 秒）で解消し、`bubble.update`（raisehand 系）と `dispatcher.*` イベントで HUD に可視化。`L2_USE_HANDRAISE` で on/off。
- **CharacterStatusManager** (`character_status.py`) — 全キャラの内部状態を 7 値（READY / THINKING / TOOL_CALLING / RAISEHAND / RAISEHAND_PROGRESSING / RAISEHAND_READY / TALKING）で一元管理。変化時に `character.status.update` を発行し、V2 の `/status` dashboard が可視化する。
- **Agent モード / MCP ツール** (`graph.py`, `mcp_servers/`) — `L2_ENABLE_TOOLS=true` で LangGraph の ReAct エージェントが `ask_character`（他キャラへ質問。1 ターンに 2 回まで。3 回目からは相手を呼ばずに返す。LLM が 2 人へ同時に聞こうとしても、声が重ならないように 1 人ずつ動かす）/ `web_search`（Tavily。ニュースのように新しさが大事なときは、LLM が `time_range` で直近の 1 日・1 週間・1 か月・1 年に絞れる）/ `retrieve_memory`（C2 会話メモリ）を呼ぶ。検索は補助なので、`web_search` は 8 秒（`L2_WEB_SEARCH_TIMEOUT_SEC`）で打ち切り、時間切れや API のエラーでは、エラーの本文を渡さずに「検索できませんでした。もう一度は探さずに…」という固定の文を返して会話を続ける（`retrieve_memory` の失敗も同じ形）。道具を動かすのは 1 回の返事で 3 回まで（聞かれた側のキャラも同じ）。4 回めは動かさずに断りの文を返し、それを読んだ後もまだ呼ぶときは、道具なしのフォールバックが答える。
- **Retriever** (`retriever.py`) — `LocalRetriever`（seed corpus を numpy コサイン類似度で検索）/ `C2Retriever`（C2 の `/retrieve` を HTTP で叩く）/ `CompositeRetriever`（両者を RRF でマージ）。`L2_ENABLE_RAG` / `L2_USE_C2_RETRIEVER` で構成。
- **フィラー** (`filler.py`) — 「えーっと」等のつなぎ発話を事前生成・キャッシュし、LLM 応答までの沈黙を埋める。VOICEPEAK キャラは emotion 付き。
- **失敗のときの定型句と劣化の帯** (`filler.py`, `graph.py`, `degradation.py`) — LLM や TTS が失敗しても（課金切れ、429、拒否、出力の打ち切りなど）、API のエラー文や `None` を読み上げず、無音でターンを消さない。提供元が混雑を理由に長く待つよう求めても、60 秒を超える待ちには従わない。代わりにキャラの定型句（`data/filler_phrases/<slug>.txt` の `[degraded]` の節）を話す。定型句は前もって WAV を作っておけば合成せずに鳴る（`scripts/generate_filler_cache.py`）。ただし、話し手の声（irodori と VOICEVOX）だけが作れなかったときは、定型句を鳴らさず、決まった役が知らせる（下の「声が地上に届かないとき」）。失敗の連続は `system.degraded` として V2 の `/status` に赤い帯で出す。
- **声の道の見張りと、不調の知らせ** (`voice_paths.py`, `voice_notices.py`) — irodori と VOICEVOX の声が届かないときに、決まった役が声で知らせ、画面にも残す（下の「声が地上に届かないとき」）。
- **OBS 立ち絵連携** (`obs.py`) — OBS WebSocket でキャラの pose/emotion ソースを切り替え、発話タイミングと同期。OBS で複製したグループ（`aruka 2` など）も一緒に替えるので、どの場面を映していてもよい。途中で切れても声は待たせず、裏でつなぎ直す（「[OBS との接続が切れたとき](#obs-との接続が切れたとき)」）。
- **VAD（発話検知）** (`audio_io.py`) — WebRTC VAD（推奨、`aggressiveness` 0–3）または RMS 閾値方式。
- **配信文脈** (`stream_context.py`) — 「今日の配信内容」を全キャラのシステムプロンプトに重ねる（下記参照）。協働の相手として答えるときも、同じ配信文脈と今日の日付が入る。

### 声が地上に届かないとき

声を作る道は 2 つある。スタジオのマイク（irodori。ミミ、ちさめ、さくら、アルカの声）と、オクタメイドの送り出し（VOICEVOX）。この 2 つは道ごとに見張り、声が届かなければ、本人の定型句を鳴らす代わりに、もう片方の道にいる決まった役が短く知らせる。判定と帯は `voice_paths.py`、知らせの声は `voice_notices.py`、鳴らす時を決めるのは `graph.py`（話し手）、`mcp_servers/ask_character.py`（協働）、`run_loop.py`（ターンの頭）。帯が出ている間は、当たるキャラの OBS の状態の吹き出しも赤くなる（吹き出しを持たないアルカは、`/status` だけ）。

| 起きたこと | 画面（V2 の `/status` の帯とカード） | 声で知らせる人 | 続いている間 | 直ったとき |
|---|---|---|---|---|
| **スタジオのマイク（irodori）の不調** | 帯 `voice_studio_down`。カードに届かなかった文と「届いていません」 | オクタメイド。答えを待つ間に気づけば、先に「マイクが不調です」と一言。答えができたら、続けて話の要点 | 毎回オクタメイドが「まだ届いていません」と一言。続けて話の要点（`L2_VOICE_STUDIO_REPEAT_NOTICE=false` で、帯とカードだけ） | 帯が消える。オクタメイドが「スタジオのマイクが戻りました」と一度だけ言う（不調と言ったターンのうちに直れば、スタジオの人の声より先。ほかは、次にスタジオの人の声が届いたターンの最後） |
| **オクタメイドの送り出し（VOICEVOX）の不調** | 帯 `voice_sender_down`。カードは同じ | アルカ（オクタメイドの答えも伝える） | 毎回アルカが、「まだ届いていない」という言い方で答えを伝える | 帯が消える。次のターンで、オクタメイド本人が「送り出しが戻りました」と一度だけ言う（呼ばれたのが本人なら最初、協働で聞かれたら答える直前、ほかは最後） |
| **一人の声だけ拾えない**（irodori は動いている） | 帯 `voice_studio_missed`（`model` がその人）。カードは同じ | オクタメイド（話の要点も伝える） | 毎回オクタメイドが、「まだ届いていない」という言い方で伝える | 帯が消える（声では言わない） |
| **協働（`ask_character`）の相手の声だけ届かない** | 帯は上の 3 つのどれか。相手のカードに、届かなかった答えと「届いていません」 | 相手がスタジオの人ならオクタメイド、オクタメイドならアルカ。続けて話し手が、代わりに答えを伝える（下記） | 知らせず、話し手が「まだ届いていない」と一言添えて答えを伝える | 上の 3 つと同じ |
| **声が途中で切れた** | 帯は上の 3 つのどれか。カードに「途中で切れました」 | だれも知らせない（声は届き始めているため） | 同じ | 帯が消える |
| **両方の道が不調** | 帯が 2 つ。カードは同じ | だれも話さない（知らせる人の声も出ないため） | 同じ | それぞれの帯が消える。「戻りました」は、声で知らせてあった不調だけ |
| **見張らない声**（VOICEPEAK、Edge TTS） | 帯 `tts_error` | 知らせる役は無い。話し手なら本人の定型句を鳴らす。協働の相手なら、話し手に「届いていない」と答えの中身を返す | 同じ | 帯が消える |

表に入らない決まり:

- **「道ごと」か「一人だけ」か**: サーバに届かない失敗は 1 回で道の不調とみなす。そうでない失敗（HTTP 500 など）は、別の人も失敗したか、だれの声も作れないまま同じ人が次のターンでも失敗したときに、道の不調とみなす。片方の道の声が作れても、もう片方の帯は消えない。
- **見守りと、直ったかの確かめ**: サーバの応答は 5 秒ごとに見る（`L2_VOICE_HEALTH_INTERVAL_SEC`）。2 回続けて応答がなければ、合成を試さずにすぐ失敗にして、会話を止めない。応答はあるのに不調の間は、15 秒ごとに短い文を試しに作り（音は鳴らさない）、作れたら帯を消す。
- **スタジオのマイクの不調の 1 回目**は、答えを待たずに言う。待つのは、鳴っているつなぎの言葉が終わるまでと、下の 3 秒の間だけ。言う直前に直っていれば言わない。そのターンの声がもう鳴り始めていれば（協働の途中など）、話し手の声が作れなかった時に言う。一人の声だけの不調では、先には言わない。
- **知らせの前の間**は、最後の音が鳴り終わってから 3 秒。声が聞こえたすぐ後に「届いていません」と言うと、いま聞こえた声のことに聞こえるため。知らせに続く話の要点と、同じターンのうちに言う「戻りました」の前だけは、1 秒。
- **不調について話している間の帯**は、途中で直っても消さない。知らせを言い終わるまで、協働では話し手が代わりに伝え終わるまで残す。「届いていません」と聞こえている時に、画面だけ直っている食い違いを防ぐため。逆に、当人（道の不調なら、その道のだれか）の新しい声が鳴る時には、先に消す。だれも話さずに終わったターンでは、終わった所で消える。変わるのは画面だけで、直ったかどうかの判定は変えない。
- **作り置きの声**（つなぎの言葉、協働の相手のつなぎ、挙手の一声、失敗のときの定型句）は、その人の声が届いていない間（道の不調か、その人だけの不調の帯が出ている間。上の、残している間も含む）は鳴らさない。サーバが止まっていても鳴る音なので、画面が「不調」なのに本人の声が聞こえる、という矛盾を防ぐ。決めるのは鳴らす直前で、代わりの音は入れず、直れば次の一声からまた鳴る。挙手の吹き出しと合図の音は変わらない。その場で作れた声は、いつも鳴らす。話す本文が無くて定型句を使うターンだけは、スタジオのマイクの不調なら、代わりにオクタメイドが一言だけ言う。
- **カードの文**は、その人が次に考え始めるまで残る。ルカが読み上げて代わりに伝えられる。
- **協働の相手の声**は、最初の一切れを最大 30 秒待つ。一切れも作れなければ、話し手（caller）に「届いていない」と中身を返し、相手が話した前提で呼応させない。話し手がオクタメイドのとき（と、オクタメイドに聞いたアルカ）は、本人が知らせも兼ねる。知らせる人の声も出せなければ、話し手が自分で断ってから伝える。話し手自身の声の道も不調なら、協働の中では知らせず、話し手の番に任せる。
- **「戻りました」**は、声で知らせていた不調だけに言う。呼ばれた人の答えに割り込まないように、そのターンの声が全部鳴り終わってから言う（オクタメイド本人が答えるときと、下の「不調と言ったターンのうちに直った」ときは、答えの前に言う）。言うかどうかは、前の声が鳴り終わった時に決めるので、その間にまた壊れていれば言わない。3 秒で声ができないときと、例外で終わったターンでは、次のターンへ持ち越す。直ってから 180 秒（`L2_VOICE_RELAPSE_WINDOW_SEC`）以内の再発は、同じ不調の続きとみなす。
- **不調と言ったターンのうちに直ったとき**（答えを待つ間に「スタジオのマイクが不調です」と言ったターン）は、スタジオの人の声より先に「スタジオのマイクが戻りました」と言う。続けて本人が話すと、知らせのほうが間違いだったように聞こえるため。直ったと分かれば、答えを待たずに言う。まだ分かっていなくても、答えの最初の一切れができれば、直った印とみて、その前に言う。オクタメイドの答えが先に並んでいれば、その切れ目には挟まず、次のスタジオの人の声の前まで待つ。3 秒で声ができなければ、答えを先に鳴らし、ターンの最後に言う。答えが届かず、話の要点へ進んだ後に直った分は、このターンでは言わない。
- **知らせの文**は、話し手の声が届かないときと、協働の相手がオクタメイドのときは、知らせる人の LLM が作る（時間切れは `L2_VOICE_NOTICE_TIMEOUT_SEC`）。スタジオのマイクの不調を知らせる一言（1 回目も 2 回目からも）、協働の相手がスタジオの人のときの知らせ、「戻りました」は、決まった言い方をそのまま読む。「戻りました」と言った後にまた壊れたときは、「まだ」でなく「また届いていません」と言う。一言に続く話の要点は、オクタメイドの LLM が作る。1 回目と「また」では、ルカに対応も求める。「まだ」では、くどくならないように要点だけにする。アルカとオクタメイドの LLM は、別の提供元にしておく（同じだと、そこが止まったときに両方の知らせが消える。[`preflight`](#4-preflight--配信前の点検) の `voice-notice` が見る）。
- **再生しない呼び方**（`run_once`、点検、`--no-play`）では知らせを作らず、本人の定型句の道のまま進む。

配信の前には、`preflight --static` が全員の声を 1 回ずつ実際に作って確かめる（`tts-synth/<キャラ>`）。

---

## 発行イベント

L2 はすべて Event Envelope (v0.1) でラップし、publish 前にスキーマ検証する（`stream_idx` は付与しない = Guardrail G-1）。

| type | 用途 | 主な consumer |
|------|------|--------------|
| `utterance.final` | STT 確定テキスト（lang / confidence / words） | C2（正史保存） |
| `llm.final` | LLM 応答（model / token / latency / RAG メタ / character） | C2 |
| `tts.done` | 音声合成完了（audio_url / duration / voice / character） | C2・V2（→ hud.caption） |
| `bubble.update` | 進捗・挙手の吹き出し（category: speech_status / speech_content / raisehand） | V2（OBS 吹き出し） |
| `character.status.update` | キャラ内部状態（7 状態 + metadata） | V2（`/status` dashboard） |
| `dispatcher.queue.update` | wake_event キュー状態（運用デバッグ用） | V2（デバッグ HUD） |
| `dispatcher.handraise.update` | 挙手中キャラ + 連続却下 cooldown（運用デバッグ用） | V2（デバッグ HUD） |
| `system.degraded` | 劣化の帯。payload は `kind` / `count` / `model` / `status` の 4 項目だけ（例外の本文は入れない。`count` 0 は回復） | V2（`/status` の赤い帯）・C2 |

links による因果: `llm.final.links = [utterance.final.event_id]`、`tts.done.links = [llm.final.event_id]`。

`system.degraded` の `kind` は 13 種（`router_none`、`filler_none`、`agent_fallback`、`collab_error`、`empty_response`、`refusal`、`tts_error`、`pipeline_error`、`publish_fail`、`obs_disconnected`、`voice_studio_down`、`voice_sender_down`、`voice_studio_missed`）。失敗が始まったときと回復はすぐ、続く間は 30 秒に 1 回まで送り、続いている帯は 60 秒ごとに送り直す（V2 は 180 秒更新の無い帯を消す）。L2 の起動のときは、続いていない種類の `count` 0 を 1 回ずつ送り、前の L2 が残した帯を消す。`router_none` と `filler_none` は 2 回続いてから送る。`publish_fail` は Redis が戻った後に、失った件数を 1 回だけ送る。定型句を話したターンの `llm.final` は `answer_mode` が `degraded` になる。最後の 3 種は声の道の帯で、`voice_paths.py` だけが出し入れする: `voice_studio_down`（スタジオのマイクの不調。`model` は `irodori_vd`）、`voice_sender_down`（オクタメイドの送り出しの不調。`model` は `voicevox`）、`voice_studio_missed`（一人の声だけ拾えない。`model` はキャラの slug）。`tts_error` は、見張らない声（VOICEPEAK など）だけの帯。協働（`ask_character`）の声の失敗（導入の一言と、協働先の応答）も、同じ分け方で数える。V2 が知らない種類は捨てられるので、V2 も 13 種を受け取る版にそろえる。声の道の 3 種は、V2 が当たるキャラの状態の吹き出し（OBS に映る）にも出す。残りの種類は `/status` だけに出る。どの帯のときにだれが知らせるかは「[声が地上に届かないとき](#声が地上に届かないとき)」の表。

---

## 配信文脈のカスタマイズ

「今日の配信内容」を別ファイルで管理し、全キャラのシステムプロンプトに `## 本日の配信` として
重ねる仕組み。起動時（`run_loop` / `run_once` / `emitter`）に 1 度だけ読み込む。

最終的に LLM へ渡るシステムメッセージは 3 層構造:

```
<キャラ素体 system_prompt>     ← 不変・人格基盤
## 本日の配信                  ← 配信単位の前提（stream_context）
## 参照情報                    ← ターン毎に変わる動的情報（RAG）
```

`data/stream_context/` 配下の実ファイルはすべて gitignore 対象（個人メモや配信外情報を含みうるため）。
構造を伝える `*.example.md` のみ commit する。

| ファイル | git 管理 | 用途 |
|---------|---------|------|
| `current.example.md` | commit | 構造を伝えるテンプレ |
| `current.md` | gitignore | 「起動時に読まれるファイル」を指す一時参照 |
| `yyyymmdd_NN.md` | gitignore | 配信単位の本体（予定/archive） |
| `handover.example.md` | commit | シリーズの引き継ぎノートのテンプレ（キャラは読まない。要点を `current.md` へ写す） |

```bash
# 日付ベースのファイルを直接参照（current.md コピー不要・推奨）
echo "L2_STREAM_CONTEXT_FILE=./data/stream_context/20260506_01.md" >> .env
```

> 配信中の編集は反映されない（再起動が必要）。未存在/空ファイル時は配信文脈なしで動作（後方互換）。

---

## トラブルシューティング

- **TTS プロバイダ選択**: 標準は `voicevox`（WAV 出力で `soundfile` 再生可）。`edge_tts` は MP3 出力で `soundfile` が非対応のため、再生を伴わないバッチ生成向け。再生したい場合は `voicevox` か `voicepeak`。
- **無音検知で中断する**: `L2_SILENCE_THRESHOLD` を下げる（静かな環境 0.001–0.003 / 騒がしい環境 0.005 以上）。`scripts/calibrate_silence.py` で計測可。この値で判定するのは、VAD が `rms` のとき、`sherpa`、秒数を決めて録音するとき（`keyboard` / `porcupine` / `run_once`）。WebRTC VAD（雛形の値）の聞きっぱなし（`speech` / `continuous` / `bg-continuous`）は、調整が要らない。
- **別のマイク/スピーカーを使う**: `uv run python -c "import sounddevice; print(sounddevice.query_devices())"` で番号を確認し `--device N` または `L2_AUDIO_DEVICE` を指定。
- **呼んでいないキャラが手を挙げる**: スピーカーから出たキャラの声を、マイクが拾っている。キャラの声はヘッドホン（イヤホン）で聞く。
- **VOICEPEAK が並列実行エラー/クラッシュ**: 1 プロセス制限のためフィラーと本応答が衝突しうる。`L2_VOICEPEAK_RETRY_WAIT_SEC` / `L2_VOICEPEAK_MAX_RETRIES`（既定 1.0s × 8 回）で自動リトライ。
- **LangSmith 401 警告**: `.env` に `LANGSMITH_TRACING=false` を明示する（`langsmith` は `langgraph` の依存として入る）。
- **V2 の `/status` に赤い帯が出る / キャラが定型句しか話さない**: LLM や TTS の失敗が続いている印。帯の `kind` と HTTP の `status` で見当を付け（401 / 403 は鍵、429 / 529 は混雑や上限、`refusal` は拒否、`voice_studio_down` は irodori サイドカー、`voice_sender_down` は VOICEVOX、`voice_studio_missed` は `model` に出ているキャラの声の設定、`tts_error` はそのほかの TTS エンジン）、L2 のログの `Agent 実行失敗`、`TTS 合成失敗`、`LLM ルーター: 本文の無い応答です` などの行で理由を読む。声の失敗は、ログの `VOICE SYNTH`（合成 1 回ごとの、だれの声・かかった秒数・結果）、`VOICE HEALTH`（サーバの応答の有無が変わった時）、`VOICE STATE`（不調と回復）の行で、いつ、どの声で、どこで止まったかを追える（話した本文は、この 3 つの行には残さない）。原因が消えて成功すれば、帯は回復の知らせで消える（L2 が止まっていても 180 秒で消える）。L2 を起こし直したときも消えるが、直ったとは限らない。続いている不調は、次に失敗したときにまた出る。irodori と VOICEVOX の声だけが作れないときは、定型句ではなく、オクタメイドかアルカが知らせる（だれも話さなければ、知らせる人の声も出せないか、もう知らせた後）。そのときは `VOICE NOTICE` の行で、だれが話したか、話さなかった理由を読む。定型句の WAV が無いキャラは、失敗のときにその場で合成し、TTS も止まっていれば音なしになるので、新しい環境では `scripts/generate_filler_cache.py` を一度流しておく。`[degraded]` の節が無いキャラは音なしで続ける（ログと帯だけ）。
- **`run_dev.ps1` / `run_prod.ps1` が起動前の確認で止まる**: `接続できません` はサービスが起動していない。`HTTP 503` は起動しているが Redis を読めていない（C2 は `reason=consumer_stale` など、V2 は `redis.sub` と `consumer` に理由が出る）。C2 の `reason=append_failing` は、Redis は読めているが DB に書けていない印。原因（DB の読み取り専用、ディスク不足、ロックなど）を取り除く。C2 は書けなかった発話を ack せずに待って読み直しているので、原因が消えれば再起動しなくても続きから追いつき、503 も消える（C2 の README の `/health` の節を参照）。`'aibyss:events-dev' を読んでいます` は別のモードのサービスが動いているので、止めて起動し直す（V2 のポートは dev と prod で同じ）。`/health が stream を返しません` は古いプロセスなので、同じく起動し直す。`HTTP 200。status が ok でも disabled でもなく` と `JSON でない応答` は、ポートに別のサービスがいる印。`aibyss-workspace/scripts/aibyss.ps1 status` で全体を確かめる。C2 も V2 も置かない構成なら `-SkipHealthCheck`。
- **`REDIS_STREAM_KEY が未設定か空です` で `run_dev.ps1` が止まる**: `.env.dev` に `REDIS_STREAM_KEY=aibyss:events-dev` を書く（`.env.dev.example` を参照）。止めるのは、未設定だと `bus` が本番の `aibyss:events` へ publish するため。

### OBS を別の PC で動かす

V2 の HUD を `V2_HUD_HOST` で LAN へ出し、別の PC の OBS のブラウザソースで開く構成の確認手順。OBS に何も映らないときは上から順に確かめる。`192.0.2.10` は HUD を動かす PC、`192.0.2.20` は OBS の PC のアドレスに読み替える（どちらも文書用の例）。

1. **HUD の PC で、OBS が繋がっているかを見る。** `run_dev.ps1` / `run_prod.ps1` の起動時の `V2` の行と同じものを読める。`ws_clients.lan` が 0 なら、OBS の PC は繋がっていない。`L2_OBS_WS_URL` が別の PC を指していれば、起動時に `別の PC の OBS が HUD に繋がっていません` と黄色で知らせる。

   ```powershell
   curl.exe -s http://127.0.0.1:3200/health
   ```

2. **OBS の PC から HUD へ届くかを確かめる。** 届かないなら、HUD の PC の Firewall かネットワークで止まっている。

   ```powershell
   # OBS の PC が Windows のとき（TcpTestSucceeded を見る）
   Test-NetConnection 192.0.2.10 -Port 3200
   ```

   ```bash
   # OBS の PC が macOS のとき（JSON が返れば届いている）
   curl -s --max-time 3 http://192.0.2.10:3200/health
   ```

3. **OBS の PC の送信元のアドレスが、Firewall の許可先と同じかを確かめる。** NIC が複数ある PC（Wi-Fi と有線など）では、HUD へ向かう通信が思っていたのと別のアドレスから出ることがある。許可していないアドレスから出ると、2 が届かない。

   ```powershell
   # OBS の PC が Windows のとき（上の Test-NetConnection の SourceAddress と InterfaceAlias を見る）
   Test-NetConnection 192.0.2.10 -Port 3200 -InformationLevel Detailed
   ```

   ```bash
   # OBS の PC が macOS のとき
   route -n get 192.0.2.10 | grep interface   # HUD へ向かう通信が出ていく NIC（例: en0）
   ipconfig getifaddr en0                     # その NIC のアドレス。HUD の PC の Firewall ではこれを許可する
   ```

   違っていたら、HUD の PC の Firewall の許可先をそのアドレスへ合わせるか、OBS の PC の NIC の優先順位を変える（macOS は「ネットワーク」の「サービスの順序を設定」）。

   > macOS で出ていく NIC を変えようとして `route add -host 192.0.2.10 -interface en0` を使わない。相手の MAC アドレスの代わりに自分の MAC アドレスを持つ固定エントリになり、かえって届かなくなる。

4. **立ち絵の切り替えは逆向きなので、別に確かめる。** L2 は HUD の PC から OBS の PC の WebSocket（`L2_OBS_WS_URL`、既定のポート 4455）へ接続する。`preflight --static` の `obs` の行でも読める。

   ```powershell
   # L2 を動かす PC から
   Test-NetConnection 192.0.2.20 -Port 4455
   ```

### OBS との接続が切れたとき

立ち絵の切り替え（L2 → OBS の WebSocket）は、配信の途中で切れても、L2 を起動し直さなくてよい。

- 声は止まらない。立ち絵が替わるのを待つのは、声 1 つにつき最大 0.2 秒まで
- 切れたことには、次の立ち絵の切り替えか、10 秒ごとの確かめで気づく。V2 の `/status` に「OBS 未接続」の帯が出て、L2 のログに「OBS との接続が切れました」と残る
- L2 は、1〜30 秒の間をあけながら、自分でつなぎ直す。つながると帯が消え、話した全員の立ち絵が、最後に頼まれたものへ直る。切れている間は、立ち絵が替わらない
- L2 を先に起動して、OBS を後から起動しても、同じようにつながる。OBS の起動が終わるまでは、待ってからつなぐ
- つなぎ直さないのは、`L2_OBS_WS_URL` の形が不正なときと、`obsws` の extra が入っていないとき。直してから L2 を起動し直す
- パスワードが違うときは、つなぎ直しをくり返しても、帯が消えない。`preflight --static` の `obs` の行で、起動の前に確かめる

---

## テスト

```bash
uv run --frozen --all-extras pytest -q
uv run --frozen --all-extras pytest -v     # 詳細表示
```

主なテスト領域: イベント/スキーマ (`test_events`)・パイプライン (`test_3stage_pipeline`, `test_pipeline`)・
ルーティング (`test_router`)・挙手 (`test_dispatcher`, `test_character_status*`)・グラフ/Agent (`test_graph`, `test_graph_agent`)・
Retriever/RAG (`test_retriever`, `test_rag_pipeline`)・STT/TTS (`test_stt`, `test_tts`, `test_voicepeak_tts`, `test_sherpa_streaming`)・
ウェイクワード/VAD (`test_wake_word`, `test_speech_activated`)・MCP ツール (`test_ask_character`, `test_web_search`, `test_retrieve_memory`)・
OBS (`test_obs`)・フィラー (`test_filler`)・配信文脈 (`test_stream_context`)・声の道と知らせ (`test_voice_paths*`, `test_voice_notices`, `test_lost_voice`, `test_lost_target_voice`, `test_sender_recovery`, `test_ready_made_voice`)・配信前の点検 (`test_preflight`)・起動スクリプト (`test_run_scripts`、`pwsh` がなければ skip)。LLM/STT/TTS 等の外部呼び出しはすべて mock。

**テストは手元の環境に触れない**（`tests/conftest.py`、隔離そのものは `test_isolation` で確かめる）。サービスが起動中でも、`.env` に本物のキーがあっても、新しい clone と同じ結果になる。

- `.env` を読まない（`PYTHON_DOTENV_DISABLED=1`）。API キー、LLM や LangSmith の接続先、`L2_*`、プロキシの変数は環境から外す
- Redis は閉じたポート（`redis://127.0.0.1:6`）を指し、ストリームは `aibyss:events-test`。本番の `aibyss:events` へは書かない。本流の publish の失敗も握らない（`L2_BUS_FAIL_OPEN=false`。publish のモックの漏れを赤くするため）
- loopback の外への接続は遮断し、試みたテストを失敗にする（本番のコードが例外を握りつぶしても赤くなる）。loopback でも、実サービスのいる範囲のポートは閉じたポートと同じ扱いにする
- ログ、作業ディレクトリ、配信文脈、`voices.json`、`readings.json`、フィラーのキャッシュと音声は、テストのプロセスの一時ディレクトリへ向ける

**GitHub で流れるテスト**: `develop` と `ci/` で始まる枝への push、pull request で、`.github/workflows/ci.yml` が Windows で `uv lock --check` と pytest を流す（`aibyss-workspace` は既定の枝を隣に置く）。`main` への push では流れない。API キーは使わない。

**依存を足すときは 7 日待つ**: `pyproject.toml` の `[tool.uv]` の `exclude-newer` で、公開から 7 日たっていない版は lock に入れない（乗っ取られた版は、多くが数日のうちに取り下げられるため）。急ぎで要るときは、同じ欄に `exclude-newer-package = { <名前> = false }` を理由のコメントつきで足し、7 日たったら外す。

**直接 import する部品は、使う extra に必ず書く**: ほかの部品が連れてくるものも省かない。書き忘れると、extra を選んで入れた環境で、動かしている途中に初めて止まる（`test_declared_dependencies` が、import の行と `pyproject.toml` を突き合わせて見つける）。

---

## ディレクトリ構成

```
aibyss-lab-lounge/
  .env.example / .env.dev.example / pyproject.toml / uv.lock
  README.md / CHARACTERS.md / LICENSE
  .github/            # CI
  porcupine/          # Porcupine .ppn / .pv モデル（git に無い。自分で置く）
  sherpa-models/      # sherpa-onnx STT モデル（git に無い。自分で置く）
  samples/            # 検証用 WAV（git に無い。自分で置くか作る）
  logs/               # 実行ログなど（git に無い。実発話を含む）
  data/               # index / filler_phrases / stream_context の見本 / bubble_messages.json。audio、filler_cache、計測の結果は git に無い
  scripts/            # run_dev / run_prod / l2-start-*（起動）, build_index / generate_smoke_wav / calibrate_silence / generate_filler_cache 等
  sidecar/            # irodori の声を作る別プロセス（HTTP サーバ）
  src/lab_lounge/
    events.py             # Event Envelope ビルダー + スキーマ検証
    bus.py                # Redis Streams publisher (XADD)
    degradation.py        # 劣化（LLM / TTS / Redis などの失敗の連続）を数え、system.degraded で V2 の /status に知らせる
    voice_paths.py        # 声の道（irodori と VOICEVOX）の状態。不調と回復の判定、見守り、直ったかを試す合成、声の帯
    voice_notices.py      # 声の不調の知らせ。文、呼び方の入れ方、LLM で作った文の確かめ、声にするまで、復旧の声
    pipeline.py           # utterance/llm/tts を順に発行
    graph.py              # LangGraph（simple node ｜ ReAct agent）
    agent_middleware.py   # Agent の道具の動かし方の決まり（ほかのキャラに聞くのは 1 人ずつ、道具は 1 回の返事で 3 回まで）
    llm.py / stt.py / tts.py    # LLM / STT / TTS アダプタ（複数プロバイダ）
    llm_routes.py         # GPT を、OpenAI へ直接つなぐか、Azure から呼ぶかを決める
    audio_io.py           # 録音・再生・VAD
    router.py             # キャラクター・ルーティング
    characters.py         # キャラクターレジストリ
    persona_hash.py       # 人格（設定文と Skills）のハッシュ。run_loop の起動時に、どの版で話すかを実行ログへ 1 行出す（probe も使う）
    wake_word.py          # Porcupine / speech / continuous バックエンド
    dispatcher.py         # 挙手・承認の状態機械
    character_status.py   # CharacterStatusManager（7 状態）
    filler.py             # フィラーフレーズ管理
    retriever.py          # Local / C2 / Composite (RRF) retriever
    kb_loader.py          # seed corpus → index
    stream_context.py     # 配信文脈の合成
    transcript_buffer.py  # 常時文字起こしバッファ
    skill_loader.py       # Skills（skills/ の Markdown。道具の使いどころの指示）の読み込み
    obs.py                # OBS WebSocket 立ち絵切替
    qos.py                # 窓がゲームの後ろに回っても、このプロセスを遅くしないように Windows へ伝える（声のサーバーも使う）
    observability.py / log_setup.py / debug.py / decision_log.py
    emitter.py / run_once.py / run_loop.py   # 3 つのエントリポイント
    preflight.py          # 配信前の点検（本番経路からは呼ばれない）
    fault_injection.py    # 故障注入（run_loop --inject-invalid-key。dev のときだけ、API キーをこのプロセスの中で無効な値にする）
    spend.py              # 有料の計測の価格表・支出の記録・上限（本番経路からは呼ばれない）
    replay_set.py         # 判定のリプレイのセット（実走ログから組み直し、確認のファイル）
    replay.py             # 判定のリプレイ（本物の判定の関数をセットにかけ、集計して基準の回と比べる）
    probe.py              # 判定・filler・Agent の時間と費用の物差し、実走ログの月ごとの時間（本番経路からは呼ばれない）
    c2_probe.py           # C2（記憶検索）の時間の分布と、実走ログのタイムアウトの数え上げ（本番経路からは呼ばれない）
    stream_record.py      # 配信 1 回の記録（発話と返事）を、時刻順の 1 枚にまとめる（本番経路からは呼ばれない）
    mcp_servers/          # ask_character / web_search / retrieve_memory
    system_prompts/       # キャラ別システムプロンプト（samples/ は代わりの見本）
    character_detail/     # キャラの詳しい設定
    skills/               # 全キャラ共通とキャラ別の Skills
  tests/              # テスト（contract/ は LLM へ送る中身のテスト）
```

---

## 設計ドキュメント・Guardrails

| ドキュメント | 場所 |
|------------|------|
| システム連携全体図 / イベントライフサイクル | [`../aibyss-workspace/docs/diagrams/`](../aibyss-workspace/docs/diagrams/) |
| システム全体設計 | [`../aibyss-workspace/docs/architecture.md`](../aibyss-workspace/docs/architecture.md) |
| L2 詳細設計 | `../aibyss-workspace/docs/design/lab-lounge.md` |
| L2 retriever 設計 (RRF) | `../aibyss-workspace/docs/design/lab-lounge-retriever.md` |
| Event Envelope スキーマ | [`../aibyss-workspace/specs/event-envelope-0.1.schema.json`](../aibyss-workspace/specs/event-envelope-0.1.schema.json) |

**設計契約上の重要事項**:
- `stream_idx` を Event Envelope に含めない（G-1。全体順序は C2 の専権）。
- `POST /events` に直接送信しない（G-2）。正規経路は Redis Streams (XADD) のみ。
- `seq` を全体ソートキーに使わない（G-3）。全体順序は C2 の `stream_idx` による。
- フォールバック優先: C2 検索が遅い/失敗しても検索なしで結論を返す（ライブ耐性）。

---

## ライセンス

- 本リポジトリのコードは [Apache License 2.0](./LICENSE) の下で公開しています。
- `src/lab_lounge/system_prompts/samples/` のサンプルキャラクターも Apache-2.0 です。
  自由に改変してご利用ください。
- 上記を除く Think-AI Lab. のキャラクター資産（`system_prompts` / `character_detail` の実プロンプト・
  詳細設定、および名称・人格設定・画像・音声設定）は、参考情報としてリポジトリ内に公開しますが、
  すべての権利を留保します（再利用のライセンスは付与しません）。詳細は [CHARACTERS.md](./CHARACTERS.md) と
  各ディレクトリの LICENSE を参照してください。
