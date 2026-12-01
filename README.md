# AI価格協調シミュレーション (Replication of Calvano et al., 2020)

[![Smoke Test](https://github.com/Yusei406/calvano2020-replication/actions/workflows/smoke-test.yml/badge.svg)](https://github.com/Yusei406/calvano2020-replication/actions/workflows/smoke-test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/downloads/)
[![Original paper DOI](https://img.shields.io/badge/Original_paper_DOI-10.1257%2Faer.20190623-blue)](https://doi.org/10.1257/aer.20190623)
[![Last Commit](https://img.shields.io/github/last-commit/Yusei406/calvano2020-replication)](https://github.com/Yusei406/calvano2020-replication/commits/main)

本リポジトリは、**利益を最大化するAI同士が、明示的なコミュニケーションなしに競争的な水準を上回る価格を維持するか**を検証した卒業研究のコードです。Calvano et al. (2020) の枠組みに基づき、2社の価格競争とQ学習をPythonで実装し、卒論用の設定で100セッションの結果と逸脱後の応答を分析しています。

Calvano, E., Calzolari, G., Denicolò, V., & Pastorello, S. (2020). "Artificial Intelligence, Algorithmic Pricing, and Collusion." *American Economic Review*, 110(10): 3267-3297.

> **English Summary**
>
> Python implementation of the Q-learning pricing model from Calvano et al. (*AER*, 2020), using thesis-specific parameters.
> Archived results from 100 sessions show mean prices above the Nash benchmark; a selected session illustrates a price-cutting response to deviation and a return to higher prices.
> Built with NumPy and Numba. This project does not reproduce every experiment or parameter setting in the original paper.

## 📊 主な結果

以下は、卒論第6章に対応する[保存済み集計値](results/20251218_172404/summary.json)です。

| 指標 | 実験結果 | 比較基準・補足 |
| --- | --- | --- |
| 収束セッション数 | 100 / 100（100%） | 本実験の収束判定基準を満たした割合 |
| 平均収束期数 | 約1,160,242期 | 収束判定用の窓を差し引いて記録した期数 |
| 平均価格 | 1.767 | ナッシュ均衡：1.473、共同利潤最大化：1.925 |
| 平均利潤 | 0.312 | ナッシュ均衡：0.223、共同利潤最大化：0.337 |
| 平均協力指数（Δ） | 0.779 | 0＝ナッシュ利潤、1＝共同利潤最大化利潤 |

価格・利潤は、各収束セッションの末尾100期・両企業の平均を求め、さらにセッション間で平均した値です。Δは利潤をナッシュ均衡と共同利潤最大化の間で規格化した指標です。数値は表示用に丸めており、元の精度は`summary.json`に保存されています。

![全100セッションの収束価格の分布と理論値の比較](results/20251218_172404/histogram_price.png)

卒論の図1に対応する価格分布です。ナッシュ均衡を上回る価格・利潤は、本設定における共謀的な市場成果を示唆します。

![選定した1セッションにおける逸脱後の価格推移](results/20251218_172404/irf_price.png)

卒論の図2に対応する応答分析です。高い協力指数と価格の安定性を基準に選んだ**1セッションの例**であり、100セッションの平均的な応答ではありません。学習・探索を止め、`t = 0`に企業1だけが単期利潤を最大化する逸脱を行うと、その後に価格が低下し、元の高い価格へ復帰する挙動が見られます。[利潤の応答図（卒論の図3）](results/20251218_172404/irf_profit.png)も保存しています。

結果ファイルと卒論の対応、公開データから確認できる範囲は[results/README.md](results/README.md)を参照してください。

## 🧪 研究の範囲と実装

| 項目 | 設定・方法 |
| --- | --- |
| 経済環境 | 品質・限界費用を共通にした2社、ロジット需要、15点の価格グリッド |
| 学習 | Q学習、学習率0.15、割引因子0.95、指数減衰するε-greedy探索 |
| 状態 | 前期の両社の価格の組（記憶長1、225状態） |
| 試行 | 異なる乱数シードによる100セッション、各最大1,000万期 |
| 収束判定 | 訪問した状態における両社の最適行動が10,000期連続で変化しなければ早期終了 |

コードでは、次のようにモデルの実装と結果の検証を分けています。

- **経済モデルの実装**：[environment.py](AER_python/environment.py)で需要・利潤・状態遷移を定義し、全価格ペアの利潤を事前計算。
- **学習の実行**：[agent.py](AER_python/agent.py)でQ行列の初期化等を定義し、[train.py](AER_python/train.py)のNumbaによる学習ループで事前計算した利潤を参照。各セッションのシードを管理。
- **理論値との比較**：[evaluation.py](AER_python/evaluation.py)で収束したセッションの価格・利潤・協力指数とそのばらつきを集計し、ナッシュ均衡・共同利潤最大化の値と比較。
- **逸脱後の応答分析**：[impulse_response.py](AER_python/impulse_response.py)で学習済みQ行列を固定し、一方の企業の逸脱に対する価格・利潤の推移を可視化。

本研究は、計算規模を考慮して[卒論用に設定したパラメータ](AER_python/config.py)での検証です。原論文の全条件・全実験の完全再現ではありません。企業数、需要・費用、学習パラメータを固定しており、他の条件での頑健性や実市場全般への一般化は検証していません。また、上記の収束判定は実装上の基準であり、理論的な均衡への収束を保証するものではありません。

## 📁 ディレクトリ構成

```text
.
├── AER_python/             # ソースコード
│   ├── __init__.py         # パッケージ定義
│   ├── config.py           # 実験パラメータ設定（ステップ数、学習率など）
│   ├── environment.py      # 経済環境（Logit需要モデル：消費者の選択確率に基づく需要関数）
│   ├── agent.py            # Q行列の初期化、行動選択、更新則
│   ├── train.py            # 学習ループ（Numbaによる高速化実装）
│   ├── evaluation.py       # 結果の集計・統計分析
│   ├── impulse_response.py # インパルス応答分析（談合メカニズムの検証）
│   ├── main.py             # 実験の実行エントリーポイント
│   └── test_components.py  # 各モジュールの単体・統合テスト
├── results/                # 保存済みの代表結果と、新規実行結果の出力先
│   ├── 20251218_172404/    # 設定・集計値・図の保存済みサンプル
│   └── README.md           # 卒論との対応と結果ファイルの追跡方針
├── requirements.txt        # 依存ライブラリ一覧
├── CITATION.cff            # GitHub citation metadata
├── LICENSE                 # MITライセンス
└── README.md               # 本ファイル
```

## ⚙️ 環境構築

### 動作確認環境

*   Python 3.11
*   macOS（既存の動作確認記録：Darwin 21.6.0）、Linux（GitHub Actionsのスモークテスト）

macOS / Linuxで、GitとPython 3.11を用意したうえで次を実行してください。依存ライブラリは`requirements.txt`でバージョンを固定しています。

```bash
git clone https://github.com/Yusei406/calvano2020-replication.git
cd calvano2020-replication
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

既に取得済みの場合は、そのリポジトリのルートディレクトリから環境作成を進めてください。まず動作だけを確認する場合は、[軽量テスト](#テストの実行)を使用します。

## 🚀 実行方法

以下は、設定ファイルに従って100セッションを実行するコマンドです。仮想環境を有効にし、プロジェクトのルートディレクトリで実行します。

```bash
python -m AER_python.main
```

### 実行の流れ

1.  **初期化**: 設定に基づき、環境とエージェントを初期化します。
2.  **シミュレーション**: 100セッション（各**最大**1,000万ステップ）の学習を逐次実行し、収束条件を満たすと早期終了します。所要時間は実行環境やJITコンパイルの有無に依存します。
3.  **集計**: 収束率、平均価格、平均利潤、協力指数（Delta）を計算します。
4.  **保存**: `results/YYYYMMDD_HHMMSS/` フォルダに結果を出力します。

## 📊 出力ファイルの説明

実験が完了すると `results/` フォルダ内にタイムスタンプ付きのディレクトリが作成され、以下が保存されます。

*   **`config.json`**:
    *   実験に使用したパラメータ設定（再現性確保のため）。
*   **`summary.json`**:
    *   全セッションの収束率と、収束したセッションを対象とする価格・利潤等の集計値。
    *   `*_std`はセッション間の標準偏差（`ddof=0`）で、標準誤差や信頼区間ではありません。
*   **`results.pkl`**:
    *   実行時に生成される全セッションの詳細データ（学習済みQ行列を含むPythonオブジェクト）。公開リポジトリには含めていません。
    *   `pickle` モジュールで読み込むことで、事後分析が可能です。
*   **`histogram_price.png`**:
    *   各セッションが収束した平均価格の分布ヒストグラム。
    *   Nash均衡価格と独占価格のラインも描画されます。
*   **`irf_price.png` / `irf_profit.png`**:
    *   インパルス応答分析の結果グラフ。
    *   選定した1セッションで、一方の企業が逸脱した際の価格と利潤の推移。収束セッションがない場合は生成されません。

## 🔧 設定の変更

実験設定を変更したい場合は、`AER_python/config.py` を編集してください。

```python
class Config:
    # --- 実験規模 ---
    n_sessions = 100        # セッション数（試行回数）
    max_steps = 10_000_000  # 1セッションあたりの最大ステップ数
    
    # --- Q学習パラメータ ---
    alpha = 0.15            # 学習率
    beta_decay = 0.1        # 探索率の減衰パラメータ
    
    # ... 他
```

## テストの実行

コードの動作確認を行いたい場合は、まず軽量なスモークテストを実行してください。

```bash
python -m AER_python.test_components
```

拡張テスト（ベンチマーク寄りの確認やメモリ計測を含む）を行う場合は、以下を使います。

```bash
python -m AER_python.test_components --full
```

どちらも動作確認用の規模・設定で実行し、卒論の100セッションの再現実験とは区別します。`--full`には収束状況の観察や速度・メモリの計測も含まれ、これらはすべてに合否の閾値を設けた検査ではありません。

## 📝 備考

*   **再現性について**: 学習ではセッションID（標準実行時は0〜99）を乱数シードに用います。テストでは同一環境・同一シードの短い実行結果を比較しますが、保存済みの全実験や図の厳密な再生成まで検証するものではありません。公開データの範囲は[results/README.md](results/README.md)を参照してください。
*   **CIについて**: GitHub Actions では軽量スモークテストを自動実行する設定にしています。

## 📦 リポジトリ運用方針（results）

*   `results/` は生成物ディレクトリです。新規実行結果は原則Git追跡しません。
*   再現性の参照用として、`results/20251218_172404/` のみ代表サンプルを追跡しています。
*   大容量バイナリ（`results.pkl`）は追跡対象外です。

## 📖 引用 / Citation

本コードを利用する場合は、元論文およびオリジナルのAERリポジトリへの引用をお願いします。

GitHub 上では `CITATION.cff` により `Cite this repository` ボタンが有効になります。

```bibtex
@article{calvano2020artificial,
  title   = {Artificial Intelligence, Algorithmic Pricing, and Collusion},
  author  = {Calvano, Emilio and Calzolari, Giacomo and Denicol{\`o}, Vincenzo and Pastorello, Sergio},
  journal = {American Economic Review},
  volume  = {110},
  number  = {10},
  pages   = {3267--3297},
  year    = {2020},
  doi     = {10.1257/aer.20190623}
}
```

---
Created for Graduation Thesis, 2025.

