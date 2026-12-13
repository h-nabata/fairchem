# XeUMA 試験版と測定記録

[SO(2) の FP32 行列積と重みの事前配置](PHASE5.md)　B70 の 8 系でオンとオフを交互に測定した。通常実行の推論速度は 1.003 倍、コンパイル時は 0.992 倍。変位系列を含めて短縮が安定しないため、明示選択とした。

[SO(2) 行列積間のバイアス・ゲート融合と B70 実測](PHASE4.md)　FP32 の行列積を保ち、順伝播・逆伝播の起動回数を削減した。通常実行と `torch.compile` の系別の結果を掲載。

[Xe 専用 Wigner 逆伝播と SO(2) 行列積の B70 検証結果](PHASE3.md)　既存の Python・ASE インターフェースから FP32 経路を選択できる。

[Phase 1A・1B・2 の B70 検証結果](PHASE12.md)　FP32、36〜288 原子の分子・結晶 8 系で通常実行とコンパイル実行を個別に比較した。

**性能と精度は [30〜300 原子の標準検証](MEDIUM.md) で評価する。** 分子と周期系を含め、系別の速度低下も確認する。[従来の 10 系比較](FP32.md) には小分子、CPP と 1,000 原子の Si も含めた。以下は初期試験の記録で、その後 CPU の自動分割、近接探索の検査統合、Wigner のコピー削減を追加した。

2026-12-12 JST、`intel-xpu-fp32` の `28537a92` から開発。対象は UMA-S-1.2.1 の推論。既存の重み変換、MoLE 統合、微分、ASE 互換性を利用し、[XeUMACalculator](../../src/xeuma/__init__.py) から候補を切り替える。標準の FAIRChemCalculator に混合精度や時間予測を自動適用しない。

**現時点で確認した効果は CPU での辺分割による時間短縮と、再計算によるメモリ削減。** 両者の最良値は設定が異なる。B70 は並行する LLM 実験が排他ロックを保持していたため、新しいコードによる GPU 計測を保留した。B70 向けには既存トレース解析、オフラインでの最終命令確認、ESIMD 単体の事前コンパイルまで実施した。48 ms、35 ms、同条件の RTX 5070 Ti Nitro 超えはいずれも未確認。

## ASE から実行する

このフォークの fairchem-core または XPU 用 wheel で利用できる。チェックポイント名は通常の fairchem 配布元へのアクセスが必要。取得済みの信頼できるローカルファイルも `model` に渡せる。XPU の専用演算では起動前に `TRITON_INTEL_FAST_MATH=0` を設定する。

```python
from ase.build import molecule
from xeuma import XeUMACalculator

atoms = molecule("C60")
atoms.info.update(charge=0, spin=1)
atoms.calc = XeUMACalculator(
    model="uma-s-1p2p1", task_name="omol", device="xpu:0",
    precision="fp32", backend="auto",
)
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
print(energy, forces, atoms.calc.last_validation)
```

- 既定ではエネルギーを先に要求しても力まで一度に計算する。同じ構造の二度目の要求では ASE の結果を使う。エネルギーのみの場合は `joint_forces=False` を指定する。
- FP32 の `auto` は CPU で `portable`、XPU で `shared` を選ぶ。XPU の `checked` は各演算で検査する対照群。`portable` は微分可能な PyTorch 版、`general` は汎用実装。`compile=True` はモデルのコンパイルを指定する。専用 Wigner は `compile=False` でも使用可能。
- `xe_kernels="auto"` は B70 の FP32・`shared`・Wigner FMA 無効・3M 無効のときに専用 Wigner 逆伝播を選び、通常実行では SO(2) のゲートも融合する。`"off"` で従来の演算に戻る。`"wigner"`、`"so2"`、`"all"` は個別に検証するための指定。専用 SO(2) 行列積は実験用。`atoms.calc.xe_kernels` は選択結果、`atoms.calc.last_xe_calls` は直近の実計算での呼び出し回数を示す。
- `so2_fusion=False` はゲート融合だけを無効にする。`compile=True` は従来の処理が既定で、`so2_fusion=True` で融合を選択できる。従来どおり `xe_kernels="wigner"` を明示した場合もゲート融合は無効で、併用するには `so2_fusion=True` を指定する。融合時の `last_xe_calls` の `gate` と `gate_dx` はそれぞれ順伝播・逆伝播の実行回数。
- `so2_prepack=True` で、Xe Wigner を使う推論での SO(2) 重みの事前配置を選べる。m=1 の順伝播と入力勾配でそれぞれ連続配列を使い、コンパイル時には m=1,2 の重みブロックも再利用する。通常実行、コンパイル実行ともに既定はオフ。計測 CLI は `--so2-prepack` と `--no-so2-prepack` に対応する。
- `backend="graph"` は XPU の既存の数値ブロック再生を選ぶ。捕捉に対応した PyTorch 経路を使い、辺分割との併用は無効。`graph_counts()` で呼び出し、捕捉、失敗、再生を確認できる。近接探索から力の出力までの全体の捕捉は未実装。
- `edge_chunk_size` は辺数のパディング単位。`edge_tile` は各層で一度に扱う辺の上限。`recompute="none"` は逆伝播用の中間値を保存、`"alternate"` は第 0、2、… 層で再計算、`"all"` は全層で再計算する。CPU の通常の FP32 eager 推論は auto で 2,048 辺を超える場合に分割する。XPU は既定では分割しない。
- `neighbor_skin` は既存の候補近接リスト用の余裕幅（Å）。距離や特徴量の再計算は継続する。`hessian=True` はタスクの Hessian を有効にし、高階微分の要求時は PyTorch の Wigner 演算を使う。
- `three_m=True`、`fma="on"`、`fma="explicit"` は個別の実験。FMA は専用 XPU 経路に限る。FP32 でも縮約順序の違いや atomic 加算によりビット一致は保証しない。
- B 系列は `precision="bf16"`、`"bf16_3prod"`、`"bf16_split2"` で明示する。汎用実装でコンパイルと Hessian を無効にして使う。C 系列の [armijo_step](../../src/xeuma/search.py) は独立した関数として呼び出す。

## 学習済みモデルによる CPU 実測

Core i7-14700KF、Python 3.12、PyTorch 2.15.0+xpu、FP32、2 スレッド、モデルのコンパイルなし。測定は他ジョブと共用中のホストで実施した。入力と重みの SHA-256、各測定値、ウォームアップ、許容差判定は [cpu.json](results/cpu.json) に記録した。

CPP 712 原子、OMol、電荷 0、スピン多重度 1。辺パディング単位 1,056。ASE のキャッシュを各回リセットし、力に続いて同じ構造のエネルギーを取得した。各プロセスで 1 回暖機後、seed 7104–7106 で 3 回測定。分割なしと保存方式は順序を入れ替えて再測定し、表には各 6 回の値をまとめた。p95 は少数標本の記述統計。RSS はモデル読み込みも含むプロセスのピークである。

| 辺の処理 | 回数 | E/F 中央値 ms | p95 ms | ピーク RSS GiB |
| --- | ---: | ---: | ---: | ---: |
| 分割なし | 6 | 9,986.59 | 10,569.25 | 6.19–6.20 |
| 2,048 辺ずつ保存 | 6 | 6,987.50 | 8,735.65 | 6.25–6.26 |
| 2,048 辺ずつ交互に再計算 | 3 | 8,999.91 | 9,326.99 | 4.01 |
| 2,048 辺ずつ全層再計算 | 3 | 9,730.81 | 10,022.95 | 3.13 |

保存方式は時間を約 30% 短縮（1.43 倍）。各試行の中央値は 9,556.79 → 6,698.53 ms と 10,453.59 → 7,902.58 ms。全層再計算は RSS を約 50% 削減した。GPU では追加の起動回数と部分和が不利になる可能性がある。CPU の分割幅を XPU の既定値には採用していない。

| 比較（最大絶対差） | E eV/atom | F eV/Å | 応力 eV/Å³ | Hessian eV/Å² |
| --- | ---: | ---: | ---: | ---: |
| A 系列の暫定許容差 | 1e-5 | 1e-4 | 1e-5 | 1e-3 |
| CPP 分割 3 方式 vs 分割なし | 2.15e-9 以下 | 2.87e-6 以下 | — | — |
| CPP 全試行 vs 本家 CPU 保存値 | 1.16e-8 以下 | 4.77e-6 以下 | — | — |
| Si 64 原子、OMat、512 辺 vs 分割なし | 2.94e-8 以下 | 3.50e-7 以下 | 1.47e-9 以下 | — |
| H₂O、4 辺、全層再計算と 3M vs 分割なし | — | — | — | 7.63e-6 以下 |

本家の参照は `ee066522` の別測定（8 スレッド、パディングなし）から同じモデル・構造・seed の値を照合した。所要時間の比較には使っていない。Si の E/F/応力は保存方式で 789.16 → 645.37 ms（各 3 回）。CPP での 3M 単独試験は 4 回暖機後 5 回の中央値が 9,928.85 → 10,324.19 ms。乗算削減の利点を確認できず、既定のブロック行列積を維持した。

### 物理量の検証

[参照値](results/physics-cpu-reference.json) と [512 辺分割＋3M の値](results/physics-cpu-candidate.json) は両方とも skin 0.4 Å。H₂O の剛体変換に伴うエネルギー差は 6.17e-8 eV/atom、回転後の力の最大差は 4.51e-6 eV/Å 以下。Si の 1 セル分の折り返しで力の最大差は 1.14e-6 eV/Å、skin を超えて動かしてから元に戻すと 6.61e-7 eV/Å 以下だった。

H₂O の解析微分と数値微分の最大差は次の通り。上表の実装間の差と区別して評価する。

| 差分の計算 | 参照の力 eV/Å | 候補の力 eV/Å | 参照の Hessian eV/Å² | 候補の Hessian eV/Å² |
| --- | ---: | ---: | ---: | ---: |
| 中心差分、0.002 Å | 1.33e-4 | 1.08e-4 | 1.02e-3 | 1.08e-3 |
| 5 点差分、0.008 Å | 1.14e-5 | 1.16e-5 | 3.81e-4 | 3.48e-4 |

中心差分では両実装とも暫定許容差を超えた。5 点差分では収まったが、差分幅と公式の両方を変えているため原因を一意には特定できない。H₂O の NVE は 0.25 fs × 20 ステップで初期全エネルギーからの最大変化 1.16e-5 eV。長時間のドリフト、反応障壁、遷移状態の虚振動と固有ベクトルは未検証。

## B70 向けの判断材料

### CPU 同期とグラフの境界

[PR #15](https://github.com/h-nabata/fairchem/pull/15) の候補 `581424d8`、記録 `20261201T153933Z-cpp-xpu-1152465` の [保存トレースの再集計](results/pr15-trace-summary.json) では、E/F 3 回に対して GPU カーネル 2,709 件、CPU の `aten::_local_scalar_dense` 204 件。このうち GPU → ホストのスカラー転送を 87 件確認し、Wigner scatter の順伝播と随伴で各 12 件が対応した。両スコープのスカラー処理に費やしたホスト時間の合計はそれぞれ 67.85、38.86 ms。未完了の GPU 処理待ちも含み、その全てが削減できるとは限らない。コード上の `.item()` や `bool()` などの出現数だけでは同期の有無は判定できない。

[専用の近接リスト管理](../../src/fairchem/core/models/uma/nn/wigner_topology.py) は評価 1 回に限定する。内部で生成したインデックスを複製し、範囲を検査した非公開のコピーを順伝播と随伴が読む。呼び出し側から見える別のコピーの記憶領域、バージョン、形状、ストライド、オフセット、ノード数を照合する。外部入力、対応外のビュー、通常の破壊的変更では再検査する。独立した別名からの更新でバージョンが変わらなくても、カーネルが参照する非公開コピーには反映されない。複数ランク、学習、捕捉中などの対象外の経路に検査省略を広げない。

4 層の CPU 代替演算で実際の演算登録と自動微分を通し、検査 16 回から検査 1 回＋再利用 16 回に変化し、出力と勾配が一致した。これは制御経路の試験。XPU では複製 2 回の費用、実際の再利用回数、転送数、待ち時間を `checked` と `shared` の対で比べる。

### 辺演算と命令列

同じトレースのイベント合計を 3 で割ると GEMM が 42.20 ms、Wigner の 3 種のカーネルが合計 31.57 ms。非同期実行のため単純な足し算はできない。97.03 ms を起点に Wigner の全時間を直列と仮定して除いても 65.46 ms が残る。35 ms には GEMM や動径関数を含む改善が必要となる。

- 辺分割では回転、動径係数の乗算、SO(2)、活性化、逆回転、集約をタイルごとに実行する。C=128、2,048 辺の場合、producer 出力 18EC の 1 タイルは 18 MiB。保存モードは全タイルの微分用中間値を保持し得る。動径係数の生成や全辺の幾何量も残る。単一カーネルへの融合と専用の E/F 随伴は今後の課題。
- 3M は凍結した FP32 重みに限り eager で A+B をキャッシュする。コンパイル時は加算をグラフに含める。訓練、autocast、対象外の重みには適用しない。
- [BMG-G31 の逆アセンブル 72 条件](results/isa.csv) では C=128、ℓ=2 の producer 随伴、1 warp、128 GRF の FP32 MAD 命令数は FMA off / on / explicit の順で 0 / 496 / 16。コンパイラが報告した退避量は 13,504 / 13,696 / 13,824 バイト毎ハードウェアスレッド。2 warp、256 GRF では全て 0。強い再結合は有効化していない。`FAIRCHEM_XPU_WIGNER_GRFS=256` でこの随伴だけを変更可能。占有率が下がり得るため既定では無効。静的な命令数から実効速度は決められない。
- [Xenithium の実行方式](https://github.com/Niluthon/Xenithium) を参考に [C++20 と ESIMD の順伝播](native/README.md) を単体実装した。CPU スカラー版は 25,344 要素で最大差 2.39e-7 以下。BMG-G31 向けバイナリの埋め込みまで確認した。ドライバーへの投入、随伴、Python 統合、Level Zero の実行制御は未完了。

## B 系列と C 系列の試験

変位を与えた H₂O を CPU 1 スレッドで評価した。汎用 FP32 に対する力の最大成分差は BF16 単独 8.62e-3、上位同士と交差 2 項の 3 積補正 2.40e-5、下位同士も含む 4 積 2.70e-5 eV/Å。CPU 上で丸めを模擬した結果であり、XMX の命令選択、精度、速度は未確認。微分には近似線形層の既存の勾配規則を使う。BF16 単独はこの例で A の範囲を超えた。

[一括 Armijo 探索](results/armijo-cpu.json) は初期 E/F を再利用した 1 回分の測定。拘束なし、保存力、候補間で独立な MoLE を対象とする。H₂O の CPU 1 スレッド、10 回の中央値は K=1, 2, 4, 5 で 28.03, 29.84, 32.10, 32.75 ms。K=5 では全試行で α=1.5 を選び、個別評価した力との最大差は 1.57e-7 eV/Å 以下。逐次法が 1 候補で済む場合には追加費用になる。全最適化時間や MD の高速化率はまだ算定できない。

```python
from xeuma.search import armijo_step

# direction は Å 単位の (N, 3) 降下方向。入力の atoms は変更されない。
step = armijo_step(atoms.calc, atoms, direction)
if step.accepted:
    atoms.set_positions(step.atoms.positions)
```

## 初期試験の再現手順

フォークのルートで実行する。依存パッケージを用意し、`MODEL` と `CPP` にそれぞれ取得済みの UMA-S-1.2.1 チェックポイントと `cpp_4.xyz` の絶対パスを設定する。ベンチマークは出力先の上書きを拒否する。参照ファイルとの照合にはモデル、入力、タスク、原子数、物理量、seed の一致が必要。

```bash
export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TRITON_INTEL_FAST_MATH=0
bench=(python -m benchmarks.xeuma.bench --model "$MODEL" --structure "$CPP" --edge-chunk-size 1056)
cpu=("${bench[@]}" --seed 7103 --warmup 1 --repeats 3 --device cpu)
"${cpu[@]}" --out base
"${cpu[@]}" --edge-tile 2048 --out saved --reference base/values.npz
"${cpu[@]}" --edge-tile 2048 --recompute all --out small --reference base/values.npz
python -m benchmarks.xeuma.physics --model "$MODEL" --structure water --edge-tile 512 --three-m
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m benchmarks.xeuma.armijo --model "$MODEL" --structure water
python -m benchmarks.xeuma.sync_audit > inventory.json
python -m benchmarks.xeuma.wigner_isa --sweep > isa.csv
```

最後の命令解析には Intel Triton と PATH 上の ocloc が必要。実機では、**対象の B70 を排他確保して 1 枚だけがプロセスに見える状態にした後**、上記の `bench` 配列を使う。下の汎用 CLI はデバイス数のみ検査し、他プロセスとの排他は行わない。共用機では管理側のロックを経由すること。

```bash
gpu=("${bench[@]}" --device xpu:0 --compile --profile --warmup 4 --repeats 30)
"${gpu[@]}" --backend checked --out checked
"${gpu[@]}" --backend shared --reference checked/values.npz --out shared
FAIRCHEM_XPU_WIGNER_GRFS=256 "${gpu[@]}" --backend shared --reference checked/values.npz --out grf
python -m benchmarks.xeuma.sync_audit --trace shared/trace.json.gz
```

`bench.json` はモデル準備時間、初回を含む暖機時間、同期を含むサンプル、中央値と p95、検査回数、グラフ再生回数、XPU メモリを記録する。コンパイル時間の一部は初回評価に含まれる。`--profile` は計時後に別の 1 回を記録する。生の出力は `values.npz` に保存する。許容差超過、`shared` の再利用なし、`graph` の再生なしは終了コードで検出できる。`--properties e`、`--structure si64 --task omat --properties efs`、`--structure water --properties hessian` で対象を変更できる。

## 実装の次の判断点

| 優先対象 | 採否を決める実験 |
| --- | --- |
| A01・A07・A08 | 同じ入力で `checked`、`shared`、256 GRF、FMA、数値ブロック再生を 1 条件ずつ比較。転送・待ち・再生失敗を確認し、PTI unitrace と VTune は計時から分離する。電力・帯域の実測も必要。 |
| A02・A03・A05 | Wigner 出力を SO(2) の入力タイルに直結する試作を優先。GEMM の効率、随伴時の再計算、全体時間と VRAM を同時に比較する。Hessian と HVP は微分可能な経路を残す。 |
| A04・A06 | 周期像を含む (i,j,s) と (j,i,−s) が揃う辺だけ距離と距離依存の基底を共有する。元素順、局所フレーム、片方向の近接打ち切りを区別する。既存 CSR と atomic の比較には順・逆索引の構築費を含める。 |
| X01・X02・X04 | ESIMD、Triton、oneDNN の実測から GPU、ドライバー、コンパイラ、モデル、辺数分布、微分次数別に選ぶ。Vulkan は相互運用の費用も含める。静的な退避を最小例で再現してからコンパイラ改良を判断する。 |
| ネイティブ化と独自案 | AOT カーネルを随伴まで検証した後に C++20 でバッファと Level Zero の再生を管理する。低次 Wigner 多項式は座標系と特異点、五次 Hermite の値・導関数の同時縮約は区間境界と微分を照合する。汎用同変演算をモデルの重み変換から分離する。 |
| B・C と複数 GPU | XMX 補正は障壁・振動解析で別途判定。[DFlash](https://arxiv.org/abs/2602.06036) 型の将来予測は逐次積分とのずれ、棄却・再計算込みで測る。局所差分は全層と逆伝播、大域量、経路選択の依存を検査する。まず独立構造・NEB 像を分配し、AFIR、LBFGS、NEB、IRC の更新を GPU 内に移す効果を全行程で比較する。 |

当面の判定は B70 単体、CPP の FP32 E/F で 48 ms 以下。35 ms 以下と Nitro 超えは別々に判定し、CUDA 側も同じ入力と精度条件・暖機・同期手順で再測定する。2 枚でのスループットや MD の採用ステップ数は単点推論と分けて記録する。
