# 研究計画書

## OMAD: Occupancy-Matched Agent Distillation
### Multi-turn エージェント蒸留における複合誤差の再発診断と目的関数レベルの修正

**ステータス**: フェーズ1(診断実験)開始前
**最終更新**: 2026-06-11

---

## 1. 一行要約

Multi-turn エージェントの on-policy distillation (OPD) で報告されている不安定性(TCOD の trajectory-level KL instability)は新現象ではなく、**「OPD が消したはずの古典的複合誤差が、support 限界のある teacher の下で再発したもの」**であるという仮説を立て、それを診断実験で検証した上で、depth schedule や信号の重み付けでは原理的に治せない原因を**目的関数の取り替え(占有分布マッチングの注入)**によって除去する。

---

## 2. 背景

### 2.1 設定

- **On-Policy Distillation (OPD)**: student が自己生成した系列の上で teacher の token-level 分布(logits)を監督信号として使う蒸留方式(GKD 系)。off-policy KD の train-test mismatch / exposure bias を解消する手法として確立されている。
- **Multi-turn エージェント設定**: student が環境(ALFWorld / WebShop / ScienceWorld 等)と複数ターン相互作用しながら学習する。履歴 `h_t` は action / observation 列と student 自身の CoT の混合物。

### 2.2 既知の問題

TCOD (arXiv:2604.24005) は multi-turn OPD において **Trajectory-Level KL Instability** を報告した: ターンが深くなるにつれ per-turn KL が増大し、success rate の崩壊と結びつく。TCOD の診断は「ターン間の誤り蓄積により student が teacher の有効 support 外に押し出され、監督信号が信頼できなくなる」であり、対策として軌跡深さの curriculum(F2B / B2F)を提案している。

### 2.3 既存対策の分類と共通の限界

| 系統 | 代表 | 操作対象 |
|---|---|---|
| 深さ制御 | TCOD | student の曝露分布(スケジュール) |
| 信号の重み付け / gating | ATESD, EGRSD 等 | 損失の重み |
| teacher の条件付け操作 | OPSD, RAFT, CaOPD 等 | teacher への入力文脈 |
| 軌跡介入 | SCoRe, B2F | student の軌跡 |

いずれも「壊れた監督信号への曝露をどう調整するか」を制御しており、**監督信号が壊れる原因そのもの(目的関数の構造)には触れていない**。

---

## 3. 中心的主張(主仮説)

### 3.1 理論的主張

OPD の存在理由は、模倣学習における DAgger の論理――訪問状態上で expert に問い合わせることで、behavior cloning の後悔 O(εH²) を O(εH) に改善する――と同型である。しかし **DAgger の保証は「expert が訪問された全状態で有効なラベルを返せる」ことを前提とする**。Multi-turn 設定で student が teacher の support 外に出るとこの前提が崩れ、二次の複合誤差が戻ってくる。

> **主張**: TCOD の trajectory-level KL instability は、support 限界のある teacher の下で DAgger の前提が破れ、古典的複合誤差が OPD の内部に再発している経験的シグネチャである。複合誤差は目的関数の性質なので、depth schedule(TCOD)も信号の重み付け(gating 系)も発現を遅らせる・薄めることはできても消去はできない。

形式化目標(Theorem 1, 否定的定理): support 限界 teacher の下で、任意の depth curriculum に対して残存する後悔の下界を示す。

### 3.2 主張の強度に関する方針(査読対応)

- TCOD を「棄却」するとは主張しない。**「depth は occupancy drift の粗い proxy であり、drift がより直接的な説明変数である」という refine(精緻化・包摂)**として主張する。TCOD の観測は本理論の予言の既存証拠として引用できる(混雑した分野をむしろ利用する位置取り)。
- 最終論文は**一つの主仮説に収束**させる。診断実験(§5)の他の分岐の結果は、捨てるのではなく alternative explanations セクションの排除実験として再利用する。

---

## 4. 提案手法: OMAD (Occupancy-Matched Agent Distillation)

### 4.1 鍵となる構造的観察

占有分布マッチング(GAIL / IQ-Learn 系)は expert の**軌跡サンプルしか要求せず、student 訪問状態での expert への問い合わせを必要としない**。teacher が OOD 状態でラベルを出せないという問題そのものが、目的関数の選択によって消滅する。一方、蒸留設定には模倣学習にはない資産――**in-support での高密度な teacher logits**――がある。この2つを regime に応じて切り替える hybrid が提案の核である。

### 4.2 目的関数

```
L = E_{d_θ}[ w_ψ(x_t) · D_KL( p_φ(·|h_t) || p_θ(·|h_t) ) ]      … in-support: 密な logits 蒸留
  + β · E_{d_θ}[ Σ_t ∇_θ log π_θ(a_t|h_t) · R_t^occ ]            … 占有比を報酬とする PG 項

R_t^occ = log( d_φ(x_t) / d_θ(x_t) ),   x_t = (c(h_t), ā_t)  または transition (c(h_t), ā_t, c(h_{t+1}))
```

- `c(h)`: act/obs 抽象(履歴から CoT を除いた環境接地部分)。rendering(student の文体)不変性をここで担保する。
- `ā_t`: **正規化(canonical 化)された行動**。環境パーサ通過後の action id / verb-object id / admissible action index / invalid action flag 等。生の行動テキストを使うと student の言い回しの癖(policy style drift)が漏れ込み、判別器が表層特徴で分離してしまうため必須。
- `w_ψ`, `d_φ/d_θ`: teacher 軌跡(オフラインで一度収集)と student ロールアウトを判別する軽量判別器(凍結エンコーダ埋め込み+小ヘッド)から導出。同一の判別器から support 重み `w` と密度比報酬の両方が出る。
- **gating は本枠組みの特殊ケース(w のみ使用、第2項なし)として導出され、TCOD の curriculum は第2項の粗い分散制御として再解釈される**(統一枠組みとしての主張)。

### 4.3 信号の意味づけ(回避 + 復帰の二段フレーミング)

占有比報酬は「support へ戻る方向」を常に保証するわけではない(特に不可逆環境)。主張は次の二段に分けて行う:

1. **回避**: 不可逆な離脱に対しては、PG の信用割当により「support を離れる原因になった分岐行動」に負の advantage が流れる。これが主たる学習信号。
2. **復帰**: 復帰経路が存在する場合に限り、密度比の勾配が復帰方向を与える。

(注: 報酬入力を state-action / transition レベルにするのは信用割当のためではなく分散低減と局所性のため。PG は state-only 報酬でも軌跡リターン経由で行動に信用を割り当てる。)

### 4.4 既存研究との差分

| 近傍研究 | 内容 | 本研究との差分 |
|---|---|---|
| SequenceMatch (ICLR 2024) | 自己回帰生成を模倣学習として定式化、占有分布ダイバージェンスを非敵対的に最小化 | 静的データセット・単一系列設定。環境・多ターン・対話的ダイナミクスなし。**問い合わせ可能だが support 限界のある teacher の logits を併用する hybrid 構造がない** |
| GAIL / IQ-Learn | expert 軌跡からの占有分布マッチング | 密な teacher logits なし。LLM エージェント蒸留への適用なし |
| TCOD | depth curriculum | 症状への対症療法(スケジュール)。本研究は目的関数レベルの原因除去。**直交・合成可能** |
| gating / ATESD 系 | 信号の信頼度調整 | off-support 状態は無監督のまま残る。本枠組みでは特殊ケースとして包摂 |
| OPSD / RAFT / CaOPD | teacher の条件付け文脈操作 | パラメータ・目的関数は不変。直交 |
| Minitron teacher correction | 蒸留データセットへの teacher 軽量 FT | 静的ドメイン適応。対話環境・student 訪問分布の追跡・成功フィルタなし |

**最大の防衛線**: 「SequenceMatch/GAIL を multi-turn LLM agent に当てただけ」批判に対しては、(a) 否定的定理(手法と独立した理論貢献)、(b) hybrid 構造は蒸留設定固有の資産(teacher logits)が強制するものでありボルトオンではない、(c) 既存ヒューリスティクス群の統一、の3点で応戦する。ただし **hybrid の必要性が ablation で示せない場合、この防衛線は崩壊する**(§7 の Kill 条件)。

---

## 5. フェーズ1: 診断実験(約2日、ログ済みデータのみで実施可能)

### 5.1 目的

主仮説(occupancy drift)と競合仮説(rendering drift / 最適化病理)を**同一の装置で同時に裁く**。本実験は単一仮説の Go/Kill 判定ではなく、研究方針を選ぶための**分岐実験**である。

### 5.2 装置: 抽象化梯子上の判別器プローブ

vanilla OPD / TCOD のログ済み軌跡から、teacher 状態 vs student 状態の判別器を以下の **5段の抽象化レベル**それぞれで訓練する:

| レベル | 入力 | 何を検出するか |
|---|---|---|
| L1 | raw history `h`(CoT 込み) | あらゆるドリフト(rendering 含む) |
| L2 | `c(h)`(act/obs のみ) | 状態レベルのドリフト(行動テキストの文体は残留) |
| L3 | canonical `(c(h), ā)` | 状態×正規化行動の占有ドリフト |
| L4 | canonical transition `(c(h), ā, c(h'))` | 遷移レベルの占有ドリフト |
| L5 | シミュレータ内部の記号状態(gold) | 真の semantic drift の上界。**診断専用**(手法は L2–L4 のみ使用。汎用性批判への防火壁) |

### 5.3 実験項目

- **実験1(分離可能性)**: 各レベルで判別器が高精度に分離できるか。どのレベルで分離が現れ・消えるかが、semantic / syntactic(rendering)分解の直接測定になる。
- **実験2(先行性)**: 判別器スコアが per-turn KL の爆発に対して数ターン先行するか。先行すれば「occupancy drift → KL escalation → success collapse」という因果順序の証拠。先行性がない場合は Kill ではなく**診断論文から手法論文への格下げ**(判別器は teacher forward 不要・rendering 不変・行動可能な信号として依然有用)。
- **実験3(depth vs drift)**: 素朴な予測力比較は depth と drift が構成上相関するため決着しない。(i) **深さで層化した条件付き分析**(同一 depth 内で drift スコアが failure を予測するか、およびその逆)、(ii) **TCOD-B2F を自然実験として利用**: B2F は teacher 生成 prefix で student を深いターンに置くため「深いが drift が小さい」セルを人工的に作る。そこで failure が depth でなく drift に追随すれば、「depth は粗い proxy」という refine 主張の最強の証拠になる。

### 5.4 判別器の妥当性チェック

- 行動の canonical 化(§4.2)を必ず行い、L2 と L3 の差分で文体リークを推定する。
- L5(gold state)での分離は semantic drift の動かぬ証拠、L5 で分離せず L1 のみで分離する場合は rendering drift の証拠と解釈する。

---

## 6. 分岐表(フェーズ1の結果による意思決定)

| 枝 | 結果 | 解釈 | 次の一手 | 到達確率(主観) | その先の初回投稿採択確率(主観) |
|---|---|---|---|---|---|
| A | L3/L5 で分離 + 先行性あり + B2F で drift > depth | occupancy drift 実在、因果順序も支持 | OMAD 本実装(フェーズ2)へ。診断 refine + 統一枠組み + 手法のフルプロファイル | 25–30% | 50–60% |
| B | 分離あり、先行性なし | drift は実在するが因果主張は弱い | OMAD 本実装へ。手法論文として構成 | 15–20% | 30–40% |
| C | (フェーズ2で)hybrid ≈ occupancy-only | SequenceMatch/GAIL との差分が崩壊 | **真の Kill 条件**。top venue への投稿見送り | 10–15% | 15–25%(投稿非推奨) |
| D | L1(raw h)でのみ分離 | rendering drift が支配的 | 本計画の論文は消滅。**Shadow-Context 案(teacher の文脈再レンダリング)が初の直接証拠つきで復活**。別論文として再設計 | 15–20% | (追加検証後)35–50% |
| E | どのレベルでも分離しない | 不安定性は分布ドリフトではない(最適化病理: teacher entropy / KL 推定分散等の可能性) | 本計画は撤退。情報価値は最大級だが、論文化には重い追加診断が必要 | 20–25% | 本計画としては ≈0% |

**畳み込んだ無条件採択確率**: 初回投稿ベースで約 20–25%、改訂再投稿1サイクル込みで 30–40%(top-3 venue の基底採択率 ≈25% と同水準)。実験前の計画が基底採択率前後にあるのは正常であり、本計画の価値は確率の高さではなく**2日・低コストで確率を 50–60%(枝A)か撤退(枝C/E)へ鋭く更新できる構造**にある。意思決定はフェーズ1完了後の分岐点で行う。

---

## 7. フェーズ2: 本実装と評価(枝 A/B の場合のみ)

### 7.1 Ablation(7腕、必須)

| 腕 | 構成 | 何との差分を示すか |
|---|---|---|
| 1 | logits-only | vanilla OPD ベースライン |
| 2 | logits + gate | gating 系(SCOPE/SOD 等)との差分 |
| 3 | occupancy-only | SequenceMatch/GAIL との差分 |
| 4 | occupancy + gate | reward だけで十分かの検証 |
| 5 | **hybrid(提案)** | — |
| 6 | hybrid + wrong abstraction | `c(h)` の意味的内容が必要かの対照 |
| 7 | hybrid + shuffled expert occupancy | expert 占有分布が本当に効いているか(判別器報酬が単なる正則化として効いている可能性の排除) |

**Kill 条件**: 腕3 ≈ 腕5 の場合(hybrid の必要性が示せない場合)、本研究の差分は守れない。

### 7.2 評価設定

- ベンチマーク: ALFWorld / WebShop / ScienceWorld(TCOD との直接比較のため)+ 長ホライズン設定を最低1つ追加(tau-bench 等。仮説上、ホライズンが長いほど効くため検証としても自然)。
- 比較手法: vanilla OPD、TCOD-F2B/B2F、gating 系、(可能なら)conditioning 系。**compute-matched 比較必須**(TCOD は訓練時間 約32% 削減を報告しており、コスト方向で不利になり得る)。

### 7.3 反証可能な予言(論文に明記する)

1. vanilla OPD の per-turn KL 成長は超線形(二次的シグネチャ)を示す。
2. 判別器スコアは KL 爆発の数ターン前に立ち上がる(枝Aの場合)。
3. 第2項(占有補正)を入れると curriculum なしで KL-vs-turn 曲線が平坦化する。
4. 利得はホライズン長に対して拡大する。
5. **TCOD との合成利得はほぼ消える**(包摂しているなら加算的でないはず。通常と逆向きの予言であり、当たれば包摂主張の強い証拠)。

---

## 8. リスクと緩和策

| リスク | 緩和策 |
|---|---|
| PG 項 + 判別器の GAN 的不安定性 | 非敵対的な DICE 系定式化への切り替え経路を確保。判別器は低頻度更新・小容量に制限 |
| 判別器の表層特徴リーク | 行動 canonical 化、L2/L3 差分による文体リーク推定、L5 gold state による検証 |
| 不可逆環境で「復帰」信号が無意味 | 主張を「回避 + 可能な場合の復帰」の二段に分離(§4.3) |
| 「GAIL を当てただけ」批判 | 否定的定理 + hybrid 必要性の ablation + 統一枠組みの3点防衛。hybrid が効かなければ投稿撤退(§7.1) |
| gold state への依存と汎用性批判 | gold state は診断専用に隔離。手法は text-observable 抽象のみで動作することを明示 |
| 計算コスト批判 | compute-matched 比較。判別器は teacher forward 不要である点を強調 |
| 「複数の説明の間で hedge している」批判 | 最終論文は単一主仮説に収束。他の枝の結果は alternative explanations の排除実験として提示 |

---

## 9. 工程の目安

1. **フェーズ1(約2日 + 解析)**: ログ収集 → 5段プローブ → 先行性・層化・B2F 分析 → 分岐判定
2. **フェーズ2(枝 A/B のみ)**: Theorem 1 の形式化(最初の急所。どの仮定で下界が立つかを先に詰める)→ OMAD 実装 → 7腕 ablation → 本実験 → 執筆

---

## 付録: 本計画に至る検討の経緯(要約)

1. **第1案(Shadow-Context)**: KL 上昇を semantic / syntactic(rendering)に分解し、teacher に自分の言葉で履歴を再レンダリングさせる案。teacher が自分の選んでいない行動を後付け合理化する不整合(hindsight rationalization)と、「CoT 単純削除との差分が出るか」という賭けが致命的リスクとして棄却。ただし分解仮説自体は本計画の枝Dとして生存。
2. **第2案(STOD: teacher の support を student 訪問分布に追従させる)**: 「support は両側問題」という診断は有効だが、Minitron teacher correction との距離と計算コストが課題。本計画と直交するため、将来の合成候補として保留。
3. **第3案(本計画 OMAD)**: 現象(TCOD が既報)でも信号調整(混雑)でもなく、目的関数レベルに新規性を置く。診断実験が第1案の検証を兼ねる構造を持つため、探索効率の観点からも本案を採用。
