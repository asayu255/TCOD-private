# OMAD フェーズ1 引き継ぎ文書(HANDOFF)

**作成日**: 2026-06-11
**前セッションの成果**: フェーズ1診断実験の実装完了(ブランチ `claude/wonderful-bardeen-c57ow0`、TCOD_private に push 済み)
**現在地**: 実装完了・**GPU での収集は未実施**。次の作業は収集 → 解析 → 分岐判定。

---

## 1. 研究の文脈(1段落)

研究計画書 `research_plan_OMAD.md` のフェーズ1。仮説: TCOD が報告した multi-turn OPD の
trajectory-level KL instability は、student が teacher の support 外に出る
**occupancy drift** による古典的複合誤差の再発である。これを 5 段抽象化レベル
(L1 raw history / L2 act-obs / L3 canonical action / L4 transition / L5 gold facts)の
teacher-vs-student 判別器プローブで、競合仮説(rendering drift / 最適化病理)と同時に裁く。
結果は分岐表(枝 A〜E)で次の方針を決める。

## 2. 確定済みのユーザー決定事項

- 対象環境: **ALFWorld のみ**(コードは他環境へ拡張可能な構造)
- ログ済みデータなし → **ロギング拡張 + 収集から実施**(GPU はユーザーのクラスタ)
- teacher 側占有分布 d_φ: **teacher LLM 自身のロールアウト**から収集
  (expert replay ではない。`mode: explore` で rollout model を teacher に向ける方式)

## 3. 実装の構成(全て実装・テスト済み)

### オンライン(訓練スタック計装)
- `trinity/diagnostics/{schema,canonicalize,logger}.py` — stdlib のみの per-turn JSONL ロギング。
  行動正規化は「admissible 文字列そのまま or INVALID_ACTION」を保証(文体リーク防止)
- `trinity/common/workflows/envs/TCOD/alfworld/OPD_workflow.py` / `TCOD_b2f_workflow.py` —
  計装済み。per-turn KL を metrics(`turn_kl_sum`)と診断ログ両方に記録。B2F は
  `checkpoint_step` + expert replay 列も記録。`workflow_args.diag_log_dir` 未設定なら完全無効
- `trinity/common/workflows/envs/TCOD/alfworld/diag_rollout_workflow.py` —
  `Diag_rollout_alfworld_workflow`(teacher / student_init 収集用。auxiliary なしでも
  `teacher_logprobs = logprobs` 代入で explore モードの advantage_fn パイプラインが落ちない)
- `utils.py` — `request_facts`(textworld facts/won/lost)、`replay_records`、`serialize_facts` 追加

### オフライン(CPU/1GPU 解析チェーン)
- `trinity/diagnostics/levels.py` + `build_dataset.py` — ログ → L1〜L5 テキスト + parquet。
  game_file ハッシュでタスク単位 train/test 分割。teacher の step_bucket は "ref"
- `embed.py`(Qwen3-Embedding-0.6B、`--model fake` で selftest)/ `probe.py`(torch ロジスティック、
  Mann-Whitney AUC、run_uid クラスタブートストラップ CI、長さコントロール、L5 bag-of-facts)
- `analysis/exp1_separability.py`(分離可能性梯子 + rendering/stylistic/semantic 分解)
- `analysis/exp2_leadtime.py`(drift onset の KL 爆発への先行性、符号検定、ラグ Spearman)
- `analysis/exp3_depth_drift.py`(深さ層化 + B2F 自然実験 + manipulation check)
- `analysis/report.py` → `analysis/report.md` 自動生成

### 設定・テスト
- `TCOD_examples/alfworld/diag/` — 4 YAML(opd_diag / tcod_b2f_diag / collect_teacher /
  collect_student_init)+ README(実行手順の正)
- `tests/diagnostics/` — 51 テスト(CPU のみ、alfworld/GPU 不要)
- セルフテスト: `python -m trinity.diagnostics.build_dataset --selftest`(オフライン全チェーン検証)

## 4. 次のステップ(順番)

1. **GPU スモークテスト**(未実施・最重要):
   - `collect_teacher.yaml` を `buffer.total_steps: 1` で実行し、
     (a) textworld `facts=True` が `.tw-pddl` で facts を返すか(返らなくても null で安全に劣化、
     L5 は proxy にフォールバック)、(b) explore モードのパイプラインが落ちないか確認
   - `trinity debug workflow --config TCOD_examples/alfworld/diag/opd_diag.yaml` でも可
2. 各 YAML の `model_path`(student/teacher)、taskset `path`、`diag_log_dir` を実環境に合わせ編集
   (**diag_log_dir は共有 FS 上の絶対パス。/dev/shm 不可**)
3. 収集 4 本実行(teacher → student_init(任意)→ opd_diag → tcod_b2f_diag)
4. オフライン解析: build_dataset → embed → probe → exp1〜3 → report(コマンドは diag/README.md)
5. **分岐判定**: report.md の結果を研究計画書 §6 の分岐表(枝 A〜E)に当てる
   - 枝 A(L3/L5 分離 + 先行性 + B2F で drift > depth)→ OMAD 本実装(フェーズ2)へ
   - 枝 D(L1 のみ分離)→ rendering drift 支配 → Shadow-Context 案へ転換
   - 枝 E(どこでも分離なし)→ 最適化病理 → 撤退検討

## 5. 注意点・既知のリスク

- 判別器の交絡対策は組み込み済み: 温度一致(teacher 収集も 1.0)、長さコントロールプローブ
  (AUC > 0.6 で警告)、L2−L3 差分で文体リーク推定、policy 別 invalid 率レポート
- exp2 の KL 閾値は「最初の step_bucket の 95%ile」基準。student_init に KL を付けたい場合は
  collect_student_init.yaml に auxiliary(teacher)を足せば diag_rollout が KL も記録する
- fixture は `tests/diagnostics/make_fixtures.py` で再生成可能

## 6. 新セッションの始め方

1. GitHub App(Claude)に TCOD_private へのアクセス権を付与(Contents: Read and write)
2. TCOD_private をソースに新セッションを開始し、最初のプロンプトで本ファイルと
   `research_plan_OMAD.md` を読ませる。例:
   > docs/HANDOFF_phase1.md と研究計画書を読んで現状を把握してください。
   > フェーズ1の収集結果(diag_logs/...)の解析と分岐判定を進めます。
