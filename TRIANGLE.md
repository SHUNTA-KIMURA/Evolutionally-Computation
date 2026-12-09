# 課題6：三角近似、IEC、オフライン型RLHF

課題5のコードとは独立した `src/triangle/` のCPU試行版。IECは自分が探索中に評価し、RLHFは友達から先に集めた比較回答を使って自動で最適化する。まだ人の回答を集めておらず、性能の結論はない。

## まず使う

既存の `.venv` で動く。新しい環境では `requirements-lock.txt` をインストールする。

```sh
# 3画像×IECと比較回答収集を準備。既存の出力は上書きしない
.venv/bin/python scripts/prepare_triangle.py

# 自分のIEC：起動後、http://127.0.0.1:8766 を開く
.venv/bin/python -m src.triangle serve --session results/triangle_ready/geometry/iec
```

元画像と候補A/Bを見て「元画像の特徴を残しつつ見た目が好ましい方」を選ぶ。左右キーも使える。「同程度」は同点として扱い、IECで次に残す候補はランダムに決める。「判断できない」は選好データに使わず、IECでは現在の勝ち残りを維持する。

IECは1画像33問、12個体の勝ち抜き比較を3回行う設定。各比較の勝者が次の候補と比較され、一巡後は勝者を必ず残して交叉・突然変異する。比較は提示する左右をランダム化する。回答は毎問 `session.json` に保存され、同じコマンドで再開できる。Ctrl-Cで停止できる。サーバーは同一セッションにつき一つだけ起動する。

次の画像はコマンド末尾の `geometry` を `cat`、`wave` に変えて起動する。最終的に選ばれた候補は各IECセッションの `iec/best.png` と `iec/best.json`。途中の候補と回答した当時の遺伝子も保存する。

## 友達にはHTMLを渡す

生成される `results/triangle_ready/surveys/` の `geometry.html`、`cat.html`、`wave.html` を渡す。各8問、合計24問の操作確認用。Python、サーバー、ログイン、インターネット接続は不要。PCのブラウザでHTMLを開き、最後に **「回答ファイルを保存」** を押して、ダウンロードされたJSONを返してもらう。画像の出典表示もHTMLに含む。スマホの添付HTMLの開き方はアプリに依存するため、まずPCで試す。

保存する回答ファイル名は `cat_answers_<調査ID>_<匿名回答者ID>.json` など。画像名は `geometry`・`cat`・`hokusai`。匿名回答者IDはブラウザでランダムなUUIDを発行し、同じブラウザでは3画像に共通して使用する。調査ID（survey_id）は同じ問題セットなら全員共通、respondent_idはブラウザごとに異なる。氏名・メールアドレスは収集しない。既存の回答進捗は引き継ぎ、再ダウンロード時に匿名回答者IDを付ける。ブラウザや端末を変えると別IDになる。

途中経過はブラウザのlocalStorageに保存する。ファイルURLでの保存はブラウザ設定に依存するため、保存できない場合は画面に注意を表示する。プライベートブラウズでは永続保存を期待しない。回答JSONは送信やアップロードされず、本人がファイルとして返す。

完了ページには「回答ファイルを保存」と、その画像専用のGoogle Drive提出先リンクを表示する。JSONを保存してから、リンク先のフォルダに本人がアップロードする。提出先はGit管理外の `configs/triangle_uploads.local.json` に画像IDをキー、HTTPS URLを値として設定する（`geometry`、`cat`、`wave`）。表示名は `configs/triangle_pilot.json` の各画像の `label`。ローカル設定がなければ提出先リンクなしで生成できる。既存の配布HTMLは `export --session ... --output ... --upload-url https://... --label 猫 --overwrite` で画像・問題・survey IDを変えずに更新できる。新しい提出先はGit管理外の実験フォルダ内の `survey.json` に保存され、次回のexportにも引き継がれる。配布HTMLには提出先URLが含まれるので、回答を依頼する人に渡す。

```sh
# geometryに対応する回答を取り込む（他画像の回答や重複取り込みは拒否）
.venv/bin/python -m src.triangle import \
  --session results/triangle_ready/geometry/collect \
  --answers /path/to/triangle-answers-xxxxxxxx.json

# 報酬モデル学習 → 固定した報酬で方策を自動更新
.venv/bin/python -m src.triangle train \
  --session results/triangle_ready/geometry/collect/respondents/回答者ID \
  --output results/triangle_ready/geometry/rlhf
```

友達が同じPCで回答するなら、`serve --session .../collect` でもよい。配布HTMLとローカル画面で同じセッションに二重回答しない。公開URLは複数の友達に同じものを配布できる。respondent_id付きのJSONをimportすると、元の調査セッションには書き込まず `collect/respondents/<匿名回答者ID>/` に回答者別の学習可能なセッションを作る。取り込み先はコマンドの出力で確認できる。同じIDの再取り込みは拒否し、既存回答は上書きしない。旧形式のrespondent_idなしJSONにも対応するが、元セッションへの1回限りの取り込みになる。学習は回答者・画像ごとで、複数参加者のデータをプールする機能は含まない。

## 手法と保存物

| 部分 | 実装 |
|---|---|
| 表現 | 固定個数の三角形。1枚につき頂点6変数＋RGB3変数＋透明度1変数。潜在変数をsigmoidで範囲に変換し、順番にアルファ合成 |
| 基準GA | 元画像の色境界付近に頂点を重点配置するDelaunay三角分割で初期化（8枚以上の偶数枚。小規模・奇数枚は格子分割）。各領域の平均色を設定。画素の絶対値誤差（MAE）、上位親の三角形単位の一様交叉、突然変異、1個体のエリート保存 |
| IEC | 人の勝ち抜き比較を使った親選択。各世代で勝ち残りを保存。MAEは事前のウォームアップだけに使用 |
| 収集用候補 | GAの最後の20%区間の最大5時点から候補を固定。最終最良MAE＋0.025以内に絞り、描画が完全一致する候補を除去。異なるペアを無作為抽出 |
| 報酬モデル | 8×8のRGB配置＋MAE・MSE・エッジ誤差の特徴量。Bradley–Terry型の正則化付きロジスティック学習。同点は目標0.5、判断不能は除外 |
| RLHF | 完全な三角形遺伝子を1回の行動として生成するGaussian方策。1ステップのREINFORCE（contextual bandit）。分散固定（既定の標準偏差0.06）、leave-one-out baseline、初期方策へのKLペナルティ |

RLHFの報酬は学習モデルのスコアをtanhで制限する。方策は収集候補中でMAEが最良の遺伝子を中心に初期化する。出力 `best.png` は初期中心・サンプル・更新した中心のうち学習報酬が最高だったもの。`policy.json` には最終方策と初期方策、`reward.json` に報酬モデル、`history.json` に報酬とKL、`provenance.json` に学習時の回答スナップショットとソースハッシュを保存する。

これはPPOや逐次的な描画エージェントではなく、小規模に仕組みを確認するRLHF。GAに予測報酬を入れただけの方式とは区別する。報酬モデルの表現力は限定的で、8問/画像で十分に好みを学習できる保証はない。人の評価に使う前に、自分の回答で試して質問数・候補の品質・所要時間を調整する。

## 最終評価を分ける

学習用の比較回答を最終評価として使わない。IECとRLHFの出力が揃ったら別の `evaluate` セッションを作る。画面と配布HTMLには手法名を表示しない。対応表は実験者用の `session.json` にのみ保存する。

```sh
.venv/bin/python -m src.triangle init \
  --mode evaluate --size 96 --target data/triangle/targets/geometry.png \
  --output results/triangle_ready/geometry/final_evaluation \
  --candidates results/triangle_ready/geometry/iec/baseline/best.json \
               results/triangle_ready/geometry/iec/iec/best.json \
               results/triangle_ready/geometry/rlhf/best.json

.venv/bin/python -m src.triangle export \
  --session results/triangle_ready/geometry/final_evaluation \
  --output results/triangle_ready/surveys/geometry_final.html
```

3手法なら全3ペアを一度ずつ比較する。評価データは `train` に渡しても拒否する。学習用画像に対する別回答での評価であり、未見画像への汎化評価ではない。自分の好みを学んだIECと友達の好みを学んだRLHFの差には、評価者の違いも含まれる。計算予算や人の回答数も同じではないので、現状の出力だけで手法の優劣は主張しない。

## 画像とパラメータ

`configs/triangle_pilot.json` に3画像、seed、三角形数、画像サイズ、人口数、ウォームアップ世代数、質問数をまとめた。現在の試行設定は三角形256枚、人口12、GAウォームアップ160世代。以前の32枚・64pxの試行結果は `results/triangle_pilot/` に残し、新版は `results/triangle_ready/` に生成する。変更した実験には新しい出力先を使う。前処理はEXIF向き補正、透過は白に合成、アスペクト比を保って長辺96pxへ縮小。トリミングはしない。

- `geometry.png`：このプロジェクトで生成した幾何学画像。モンドリアンの複製ではない。先に挙げたNGAの作品画像は、[作品ページ](https://www.nga.gov/artworks/52614-tableau-no-iv-lozenge-composition-red-gray-blue-yellow-and-black)にダウンロード不可とあるため取得していない。
- `cat.jpg`：Wikipedbeing, [Tabby cat portrait](https://commons.wikimedia.org/wiki/File:Tabby_cat_portrait.jpg), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。縮小・三角近似することを画面にも記載する。
- `wave.jpg`：葛飾北斎、[神奈川沖浪裏、Met JP2972](https://www.metmuseum.org/art/collection/search/56353)、public domain / Open Access。前に挙げたNGVとは別所蔵版。

元画像は `data/triangle/targets/`、出典・帰属・原寸・SHA-256は隣のJSON。独自の画像では `init --target path/to/image.jpg --credit '出典情報'` を使う。画像ごとに独立した実験とし、異なるターゲットの最終候補を混ぜることは拒否する。

```sh
.venv/bin/python -m unittest tests.test_triangle -v
```

描画、回答保存・再開の一致、二重回答拒否、報酬の学習、REINFORCEの更新方向、収集→学習→ブラインド評価、配布回答取り込み、ローカルHTTPの統合を検査する。

## 複数回答をまとめた実験

`src.triangle.batch` は画像ごとの回答フォルダを検査し、調査ID・回答件数・選択肢・順序を照合する。回答内容と回答時刻が一致する重複ファイルだけを除外する。同じ選択でも時刻が異なる回答は残す。旧形式で匿名回答者IDがない場合は、回答列のハッシュを使ってファイルを区別する。人物が同一かどうかを推測して結合しない。

```sh
.venv/bin/python -m src.triangle.batch \
  --input /path/to/RLHF \
  --output results/triangle_experiment_NAME \
  --seeds 6 7 8 --steps 80 --batch 24 --sigma .06
```

入力フォルダ内の `幾何学模様`・`猫`・`北斎` のJSONを使う。各画像の回答を集約して報酬モデルを学び、同じGA候補を出発点としてRLHFと画素誤差GAの継続を比較する。画素誤差GAの初期集団は出発候補の複製から作り、交叉・突然変異で探索する。既定では各手法の探索時の画像採点を2,001回に揃える（RLHFは初期1回＋80更新×サンプル24枚と平均方策1枚）。共有のウォームアップと報酬モデルの学習はこの採点予算に含めず、実行時間は別に記録する。

回答ファイル単位のleave-one-outで好み予測の一致率と多数決の基準値も計算する。ただし回答者が変わっても同じ8ペアなので、未見ペア・未見画像への汎化性能ではない。モデルの学習報酬が上昇しても、人が完成画像を好むことを示すものではない。最終的な人による評価とIECの実験は別途必要。

出力には入力監査、原回答のスナップショット、集約セッション、各seedの方策・報酬モデル・GA出力、`summary.csv`、`summary.json`、`comparison.png`、完了時の `completion.json` を保存する。入力のファイル名や回答内容を含むため、実験フォルダはGit管理外に保つ。出力先が空でない場合は上書きを拒否する。

## 手法名を伏せた最終評価（メッセージ返信）

公開ページは `/final/`。元画像と3候補を同時に表示し、「一番元画像の特徴を残しつつ、見た目が好ましいものを選んでください。」と明記する。各画像1問、計3問。対象は画素誤差GA・IEC・RLHFの完成画像で、GAとRLHFは全画像でseed 6に固定する。候補A/B/Cの並び順と画像の出題順はブラウザで無作為化し、途中保存・再開時には保持する。

回答後は選択一覧を含む返信文をコピーし、依頼者へのメッセージに貼り付けて返す。最終評価はJSON保存やDrive提出を必要としない。候補の並び順が異なるので、返信文の回答コードも含めて返してもらう。

```sh
.venv/bin/python -m src.triangle.final_survey build

# 受け取った返信文を1人分ずつテキストファイルに保存して照合する
.venv/bin/python -m src.triangle.final_survey decode \
  --manifest results/triangle_final_evaluation_20261210/manifest.json \
  --reply results/triangle_final_evaluation_20261210/reply_01.txt \
  --output results/triangle_final_evaluation_20261210/decoded_01.json
```

手法との対応表はローカルの `results/triangle_final_evaluation_20261210/manifest.json` だけに保存し、公開HTMLには画像・無意味な回答コード・元画像の出典だけを含める。再生成では既存対応表を再利用し、候補画像の変更は拒否する。受け取った返信文と照合後の回答もGit管理外に置く。この評価は今回の3画像に対する評価であり、未見画像への汎化や、人数・予算が揃った手法間比較を保証するものではない。
