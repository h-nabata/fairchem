# XeUMA の標準検証（30〜300 原子）

速度の比較には系ごとの中央値と p95 を使う。各系の倍率は参照版の中央値を候補版の中央値で割った値。繰り返し回数による偏りを避けるため、各系を等しく重み付けした幾何平均を求め、最低倍率と 1 倍未満の系も併記する。集計は同じ構造の組み合わせで比較する。小分子での微分の切り分けと CPP などの大規模測定は [従来の比較](FP32.md) で別に扱う。

## 検証の範囲

- [CPU 回帰テスト](../../tests/core/models/uma/test_xeuma_medium.py) はローカル生成のランダム重みを使う。Si 32 原子、C₆₀、水 48 分子のクラスター 144 原子、Si 216 原子で汎用経路と FP32 自動分割経路を照合する。変位を与え、メッセージ伝播の 2 層とも 2,048 辺での分割と端数を調べる。チェックポイントのダウンロードは不要。
- [学習済みモデルの比較](sweep.py) は標準でベンゼン三量体、C₆₀、Si 64 原子、C₆₀ 二量体、Si 216 原子、NaCl 288 原子を生成する。二量体は共有結合を設けず、分子をずらして重ねたもの。ルブレンとバリノマイシンの XYZ を指定すると計 8 系。分子は OMol のエネルギーと力、結晶は OMat のエネルギー・力・応力を測る。
- [物理量の確認](physics.py) はベンゼン三量体の全 108 座標と Si 64 原子を使う。[Armijo 探索の検証](armijo.py) もベンゼン三量体を使う。水単体に戻すにはそれぞれ `--structure water` を指定する。[単点測定](bench.py) の既定入力は C₆₀。

## 再現手順

リポジトリのルートで実行する。取得済みの UMA-S-1.2.1 のパスを `MODEL` に指定する。下の例では `RUBRENE` と `VALINOMYCIN` を非周期の XYZ ファイルに設定する。これらの引数を省くと内蔵の 6 系で実行できる。

```bash
base=$(mktemp -d)
git archive 28537a92 src | tar -x -C "$base"
export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TRITON_INTEL_FAST_MATH=0
python -m pytest -q tests/core/models/uma/test_xeuma_medium.py tests/core/calculate/test_xeuma.py
python -m benchmarks.xeuma.sweep --suite medium --device cpu --baseline-src "$base/src" \
    --model "$MODEL" --rubrene "$RUBRENE" --valinomycin "$VALINOMYCIN" --out medium-cpu
python -m benchmarks.xeuma.physics --model "$MODEL"
python -m benchmarks.xeuma.armijo --model "$MODEL" --repeats 1
```

`summary.json` は各比較の完了時に更新し、全系が精度基準内で完了した場合に `medium.json` を出力する。参照側と候補側のモデル・構造のハッシュ、タスク、物理量、シードなどを照合する。`--cpp` を単独で指定した既存のコマンドは従来の比較を実行する。

B70 は排他確保後に 1 枚だけが見える環境で `--baseline-src` を省き `--device xpu:0` に変更する。XPU では同じコードの毎回検査と検査結果の再利用を比較し、各版 4 回暖機後 30 回測定する。CLI 自体は GPU を予約しない。

## 2026-12-12 の CPU 実測

学習済み UMA-S-1.2.1 で旧 XPU フォーク `28537a92` と PR #19 の `545ae2b5` を比較した。今回の変更は検証方法と入力の追加で、推論コードは PR #19 と同一。Core i7-14700KF の論理 CPU 12、14 で 2 スレッド、PyTorch 2.15.0+xpu、FP32、コンパイル無効。各版を別プロセスで 2 回暖機し、ASE のキャッシュを毎回リセットして各 7 回測定した。共有ホストで他の CPU 検証と LLM 実験が並行していた。B70 は使用していない。[生の標本・p95・各種誤差](results/medium-cpu.json) も保存した。

| 系 | 原子数 | 旧版の中央値 ms | PR #19 の中央値 ms | 倍率 | 力の最大成分差 eV/Å |
| --- | ---: | ---: | ---: | ---: | ---: |
| ベンゼン三量体 | 36 | 211.51 | 188.16 | 1.124 | 0 |
| C₆₀ | 60 | 589.56 | 625.66 | 0.942 | 7.75e-7 |
| Si | 64 | 874.73 | 791.00 | 1.106 | 3.03e-7 |
| ルブレン | 70 | 675.80 | 611.02 | 1.106 | 7.15e-7 |
| C₆₀ 二量体 | 120 | 1,608.58 | 1,343.18 | 1.198 | 7.15e-7 |
| バリノマイシン | 168 | 2,013.34 | 1,680.50 | 1.198 | 1.43e-6 |
| Si | 216 | 2,804.53 | 2,572.79 | 1.090 | 3.72e-7 |
| NaCl | 288 | 2,960.92 | 1,859.82 | 1.592 | 9.63e-8 |

8 系の幾何平均は 1.158 倍。最低は C₆₀ の 0.942 倍で、この 1 系で中央値が悪化した。最大絶対差はエネルギー 2.80e-8 eV/atom、力 1.44e-6 eV/Å、応力 4.99e-9 eV/Å³ 以下。8 系とも暫定許容差を満たした。

C₆₀ は他の XeUMA 試験の終了後、CPU の割り当てを維持して各 3 回暖機後 21 回ずつ再測定した。中央値は 601.98 → 525.60 ms（1.145 倍）、p95 は 621.12 → 530.53 ms。初回の低下は再現しなかった。原因は確定できず、この追加測定は上の集計に含めていない。

### 微分と物理量

ベンゼン三量体の並進・回転後の力の最大成分差は 1.77e-5 eV/Å 以下。解析微分と 0.002 Å の中心差分との最大差は力 2.83e-4 eV/Å、Hessian 2.56e-3 eV/Å² で暫定値を超えた。0.008 Å の 5 点差分ではそれぞれ 5.24e-5、7.28e-4 となり暫定値内だった。比較する差分幅と方式を記録する。

20 ステップの NVE（時間刻み 0.25 fs）で初期エネルギーからの最大差は 5.28e-5 eV。長時間の安定性は未評価。Si 64 原子の 1 セル移動と近接候補の再構築後の力の最大成分差はいずれも 1e-6 eV/Å 未満。ベンゼン三量体の Armijo 探索は候補数 1、2、4、5 を各 1 回測定し、個別評価とのエネルギー差と採用点の力の差を確認した。速度の判断には使用していない。

解析 Hessian の直接比較はベンゼン三量体で 1 回暖機後、seed 7104 の 108 × 108 要素の FP32 配列が両版でビット単位で一致した。再現には、上の環境と参照版を使って次を実行する。

```bash
h=(python -m benchmarks.xeuma.bench --model "$MODEL" --device cpu --structure benzene36
    --properties hessian --seed 7103 --warmup 1 --repeats 1)
PYTHONPATH="$base/src:$PYTHONPATH" XEUMA_EXPECT_SOURCE="$base/src" \
    "${h[@]}" --backend fork --out reference-hessian
"${h[@]}" --backend auto --reference reference-hessian/values.npz --out candidate-hessian
```
