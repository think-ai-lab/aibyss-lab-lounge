# Irodori-TTS サイドカー

L2 (lab-lounge) から **irodori-tts**（Flow Matching ニューラル TTS）を使うための HTTP サイドカーサーバです。

動かせる版は 2 つあり、起動するときに 1 つ選びます。

| `-Models` | 重み | 話し方の伝え方 | いつ使うか |
|---|---|---|---|
| `v5`（既定） | `Irodori-TTS-v5-Small` | 日本語の説明 ＋ 本文の中の英語のタグ（`[warm]`） | ふだん |
| `vd` | `Irodori-TTS-600M-v3-VoiceDesign` | 声と話し方の説明 ＋ 本文末の絵文字 | 声をひとつ前へ戻すとき |

L2 は、両方の版の頼み方を 1 つの依頼に入れて送ります。サイドカーは自分の版の分だけを使うので、**どちらの版で話すかは、
どちらで起動したかだけで決まります**。声を戻すときは、サイドカーを止めて `-Models vd` で起動し直します
（L2 の設定も再起動も要りません）。つなぎの言葉などの作り置きの声は WAV のまま残るので、版を替えたら
`scripts/generate_filler_cache.py --force` で作り直します。

## なぜサイドカーなのか

irodori は `torch` + CUDA + git 依存（`dacvae` / `silentcipher`）の重いスタックで、独自の uv venv を
持ちます。これを軽量な L2（Python 3.12／stdlib 中心）に取り込むと依存解決が脆くなり、GPU メモリも
常時占有してしまいます。そこで **VOICEVOX が Docker＋HTTP で分離されているのと同じ発想**で、irodori も
別プロセス＋HTTP で疎結合にします。

- モデルは起動時に 1 回だけロードしてウォーム保持（実測は 1 回の合成に 0.6〜0.8 秒。平均 11 秒ほどの声、RTX 5090、どちらの版も）。
- サーバはキャラクター／感情ロジックを持たない **generic な合成エンドポイント**。声の同一性（見本の声 `ref_wav` ＋ `seed`）も
  話し方（説明の文、タグ、絵文字）も、呼出側（L2 の `tts._call_irodori`）が組み立てて送ります。
- 声づくりは決まった 1 本のスレッドで 1 つずつ行い、その間も `GET /health` には答えます。

## 前提

- `run_irodori_sidecar.ps1` は PowerShell 7（`pwsh`）で動かす（Windows PowerShell 5.1 は BOM のない UTF-8 を ANSI として読むので、日本語の Windows では構文エラーで止まる）
- 使う版の `irodori-tts` を、版ごとに別のフォルダへ用意する（要る Python も部品も版でちがう）。既定の場所は作者の環境のものなので、別の場所なら環境変数で指す

  | 版 | 既定の場所 | 別の場所を指す変数 | 本体の commit |
  |---|---|---|---|
  | `v5` | `T:\irodori-tts\Irodori-TTS-v5` | `L2_IRODORI_V5_REPO` | `039f695e2b05b9fa907e082eaf636ab9039635da` |
  | `vd` | `T:\irodori-tts\Irodori-TTS` | `L2_IRODORI_REPO` | `eaf74d6a19138f743acb5b71a445fd25a57db987` |

  ```powershell
  # v5 の例。--extra cu128 は CUDA のバックエンド
  git clone https://github.com/Aratako/Irodori-TTS "T:\irodori-tts\Irodori-TTS-v5"
  git -C "T:\irodori-tts\Irodori-TTS-v5" checkout 039f695e2b05b9fa907e082eaf636ab9039635da
  uv sync --directory "T:\irodori-tts\Irodori-TTS-v5" --frozen --extra cu128
  ```

  上の commit で、4 人の声を聴いて決めた。本体が変わると、同じ設定でも声が変わることがある（v5 は、ちがう commit だと起動時に警告を出す）
- L2 の `.env.example` に出てくる `<IRODORI_ROOT>` は、irodori の本体や声の設定（`reference_voices/`）を置く、自分で決めたフォルダ（変数ではない）。上の表の場所は作者の環境のものなので、自分のフォルダに置いたら、本体は上の表の変数で、声の設定は L2 の `.env` の `L2_IRODORI_VOICES_V5_JSON`（vd は `L2_IRODORI_VOICES_JSON`）で指す
- weights を `HF_HOME` に取得する。スクリプトは `L2_IRODORI_HF_HOME`（既定 `T:\irodori-tts\hf-cache`）を `HF_HOME` へ入れるので、別の場所なら `L2_IRODORI_HF_HOME` で指す
  （どちらの版も同じ場所でよい。v5 の重みは約 4.7 GB で、版はコードの中で固定してある）
  `run_irodori_sidecar.ps1` は取得済みの weights だけを使う（`HF_HUB_OFFLINE=1`。上流の更新を無言で取り込むと調整済みの声が変わるため）。初回や更新するときは `-AllowDownload` を付ける
- CUDA GPU が利用可能（作者の環境での使用量は、声を作っている間で v5 がおよそ 7 GB、vd がおよそ 6 GB。作り終えるたびに返すので、声と声の間は 2〜5 GB で、長く使っても増えない。ほかに、GPU を使う準備の分が数百 MB）
- 声の設定（L2 が読む。サイドカーは読まない）: v5 は `voices-v5.json`、vd は `voices.json`。書き方は L2 の [README](../README.md) の「キャラクター」

## 起動

通常は workspace のコントロール卓から:

```powershell
# aibyss-workspace
.\scripts\aibyss.ps1 start dev -Irodori     # Redis / VOICEVOX / irodori / C2 / V2
```

単体起動:

```powershell
# aibyss-lab-lounge
.\scripts\run_irodori_sidecar.ps1                      # v5 を 18080 で起動
.\scripts\run_irodori_sidecar.ps1 -Models vd           # ひとつ前の版で起動（声を戻すとき）
```

モデルロードに数十秒かかります。「起動完了」ログが出れば準備完了です。

## API

### `GET /health`

```json
{
  "status": "ok",
  "models": ["v5"],
  "version": { "code": "<本体の commit>", "weights": "<重みの revision>" },
  "gpu_memory": { "now_gb": 3.2, "max_gb": 6.9 },
  "full_speed": true
}
```

答えが返れば、モデルの読み込みは終わっています。`models` は、いま動いている版です。`gpu_memory` は、いま持っている GPU メモリと、起動してからの最大です。配信のあとに見ると、ゲームと同じ GPU で足りていたかの目安になります。`full_speed` は、窓がゲームの後ろに回っても遅くしない設定（L2 の `src/lab_lounge/qos.py`）が効いているかです。Windows でなければ `null` です。

### `POST /synthesize` → `audio/wav`（PCM16、`X-Sample-Rate: 48000`）

v5 への依頼:

```json
{
  "mode": "v5",
  "text": "[refined, composed, warm]ごきげんよう、アビスメイトの皆さま。",
  "style": "落ち着いた知性と余裕がにじむ、上品で優雅な話し方。",
  "ref_wav": "<見本の声の絶対パス>",
  "seed": 3,
  "duration_scale": 1.0
}
```

| フィールド | 必須 | 説明 |
|-----------|------|------|
| `mode` | ✓ | `"v5"` |
| `text` | ✓ | 読む文。`[…]` と `<…>` は読まずに「話し方の指示」として扱われる（全角の `［］＜＞` も同じ） |
| `style` | | 話し方の説明（日本語の文）。声の高さや年齢ではなく、話し方だけを書く。声の質は `ref_wav` から取る |
| `ref_wav` | | 見本の声の絶対パス。省くと、声の質は `seed` しだいになる |
| `seed` | | 省くと、頼むたびにちがう声になる（L2 はキャラ毎の固定値を送る） |
| `duration_scale` | | 長さの倍率。`>1` で長く、`<1` で短く。0.95 より小さくすると、早口の話し方で言葉が抜けることがある |
| `num_steps` | | サンプリングステップ（既定 24） |
| `t_schedule_mode` | | 既定 `nonuniform` |
| `lift_db` | | 声の小さい所を、この分だけ大きくする（dB）。大きい所は、割れないように抑える。省くと、そのまま。ささやきのような、とても小さい話し方に使う |

vd への依頼:

```json
{
  "mode": "vd",
  "text": "ごきげんよう、アビスメイトの皆さま。🤭",
  "caption": "理知的で聡明な、気品のある若い女性の声。…（＋感情サフィックス）",
  "ref_wav": "<reference_voices の絶対パス>\\mimi_ref.wav",
  "duration_scale": 1.0,
  "num_steps": 24,
  "t_schedule_mode": "sway",
  "cfg_scale_speaker": 5.0,
  "seed": 3
}
```

| フィールド | 必須 | 説明 |
|-----------|------|------|
| `mode` | ✓ | `"vd"` |
| `text` | ✓ | 合成テキスト。本文末に正規絵文字が付くことがある |
| `caption` | ✓ | 声質＋話し方を指示する自然文（＋感情サフィックス） |
| `ref_wav` | | 見本の声の絶対パス（省くと、台詞ごとに声が変わる。L2 は必ず送る） |
| `duration_scale` | | `max(0.85, 100/speed)`。`>1` で長く、`<1` で短く |
| `num_steps` | | サンプリングステップ（既定 24＝実走の床） |
| `t_schedule_mode` | | `sway`（既定）/ `linear` |
| `cfg_scale_speaker` | | 話者条件付け強度（既定 5.0） |
| `seed` | | 省略でランダム（L2 はキャラ毎の固定値を送る） |
| `seconds` | | 長さの指定（秒）。短い文の終わりの余分な声を抑える |

両方の版に通じる依頼（L2 が送る形）は、vd の項目に、v5 の項目を `"v5"` として足したものです。

```json
{ "mode": "vd", "text": "…🤭", "caption": "…", "v5": { "text": "[warm]…", "style": "…" } }
```

動いている版の頼み方が入っていない依頼は、400 で断ります（`error` に、いま動いている版と直し方が入ります）。

```powershell
# 動作確認の例
curl -X POST http://127.0.0.1:18080/synthesize `
  -H "Content-Type: application/json" `
  -d '{"mode":"v5","text":"テストです。","style":"落ち着いて、優雅に話す。","seed":3}' `
  --output test.wav
```

### `POST /synthesize_batch` → `application/json`

`{"mode": "v5", "requests": [ …上と同じ項目… ]}` を送ると、まとめて声にして、依頼の順で返します
（`{"sample_rate": 48000, "wavs": ["<base64 の WAV>", …]}`）。フィラーの声など、たくさん作るときのための口です。
vd は、声（`caption`、`ref_wav`、`seed` など）が同じ依頼だけをまとめられます。

## トラブルシュート

| 症状 | 原因 / 対処 |
|------|------------|
| 起動時 `CUDA ... is False` | GPU/ドライバ未認識。`nvidia-smi` を確認。irodori を `--extra cu128` で sync したか |
| 起動時に「ポート … で待ち受けられません」と出る | 前のサイドカーが、まだ動いている。その窓を閉じるか、`aibyss-workspace/scripts/aibyss.ps1 stop` で止めてから起動し直す |
| `irodori_tts` が import できない | `L2_IRODORI_V5_REPO`（v5）か `L2_IRODORI_REPO`（vd）が irodori リポを指しているか確認 |
| 400 が返る（`この依頼には … の頼み方がありません`） | 動いている版の設定が、L2 に無い。`voices-v5.json`（v5）か `voices.json`（vd）を用意するか、設定のある版で起動し直す。`preflight --static` は、どの声の設定が足りないかを `tts-synth/<キャラ>` に出す |
| 起動時に「声を確かめた版とちがいます」と出る | v5 の本体が、上の commit ではない。声が変わっていないか聴くか、上の commit に合わせる |
| 起動時に weights が見つからない（`LocalEntryNotFoundError` など） | まず起動時に表示される `HF_HOME` が取得済みのキャッシュを指しているか確かめる（違えば `L2_IRODORI_HF_HOME` で指す）。未取得なら `run_irodori_sidecar.ps1 -AllowDownload` で取得する |
| L2 から繋がらない | `L2_TTS_IRODORI_URL`（既定 `http://127.0.0.1:18080`）とポートが一致しているか |

設定の全体像は L2 の `.env.example` の irodori セクションを参照してください。
