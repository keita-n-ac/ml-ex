# 混同行列，主成分分析

## 混同行列
- 分類モデルによって予測された結果と実際の正解を比較し，分類結果を表形式でまとめたもの
- これまで分類モデルの性能を評価するために，正答率（Accuracy）を使用してきた
- 正答率を求めることで，データ全体のうち，どの程度のデータを正しく分類することができたかを確認することができる
- 混同行列を使用することで，以下の情報を確認することができる
  - それぞれのクラスにおいて，正しく分類されたデータ数
  - それぞれのクラスにおいて，誤って分類されたデータ数
  - どのクラスのデータをどのクラスに誤って分類したか
- 決定木，サポートベクターマシン，k近傍法など，様々な分類モデルの評価に使用することができる
正答率によるモデル評価の問題点
- 例えば，100件の電子メールを「通常メール」と「迷惑メール」の2種類に分類する場合を考える
- 100件の電子メールの内訳が以下のようになっているとする
  - 通常メールが90件
  - 迷惑メールが10件
- このとき，すべての電子メールを通常メールと予測する機械学習モデルを作成したとする
- 予測結果は以下のようになる

| 実際のメールの種類 | データ数 | 正しく分類されたデータ数 | 誤って分類されたデータ数 |
|---|---|---|---|
| 通常メール | 90 | 90 | 0 |
| 迷惑メール | 10 | 0 | 10 |
| 合計 | 100 | 90 | 10 |

- この場合の正答率は以下のようになる
  - $`正答率=\frac{90}{100}=0.9`$

- 正答率は90%となるが，迷惑メールを1件も検出することができていない
- このように，各クラスのデータ数に大きな偏りがある場合，正答率だけではモデルの性能を適切に評価することが難しい場合がある
- そこで，混同行列を使用して，それぞれのクラスの分類結果を確認する

### 混同行列の見方
- 次に，通常メール50件，迷惑メール50件の合計100件の電子メールを分類した結果，以下の混同行列が得られたとする．
  - 通常メールをクラス0とする
  - 迷惑メールをクラス1とする

| 実際のクラス＼予測クラス | 通常メール（0） | 迷惑メール（1） |
|---|---:|---:|
| 通常メール（0） | 45 | 5 |
| 迷惑メール（1） | 10 | 40 |

- scikit-learnで作成される混同行列の場合
  - 行方向（縦方向）は実際のクラスを表す
  - 列方向（横方向）は予測されたクラスを表す
- 上記の混同行列から，以下の情報を確認することができる
  - 45件の通常メールを通常メールと正しく分類した
  - 5件の通常メールを迷惑メールと誤って分類した
  - 10件の迷惑メールを通常メールと誤って分類した
  - 40件の迷惑メールを迷惑メールと正しく分類した
- 混同行列の左上から右下に向かう対角線上の値は，正しく分類されたデータ数を表す
  - この対角線上以外の値は，誤って分類されたデータ数を表す

混同行列における4つの分類結果
- 2つのクラスに分類する場合，一方のクラスを**陽性（Positive）**，もう一方のクラスを**陰性（Negative）**とよぶ
- 今回の場合，以下のように設定する
  - **陰性（Negative）は通常メール（クラス0）**
  - **陽性（Positive）は迷惑メール（クラス1）**

| 実際のクラス＼予測クラス | 陰性（Negative） | 陽性（Positive） |
|---|---|---|
| 陰性（Negative） | 真陰性（TN） | 偽陽性（FP） |
| 陽性（Positive） | 偽陰性（FN） | 真陽性（TP） |

- 真陰性（True Negative，TN）
  - 実際に陰性であるデータを陰性と正しく予測したデータ数
  - 通常メールを通常メールと予測した場合
  - 今回の場合は45件
- 偽陽性（False Positive，FP）
  - 実際に陰性であるデータを陽性と誤って予測したデータ数
  - 通常メールを迷惑メールと予測した場合
  - 今回の場合は5件
- 偽陰性（False Negative，FN）
  - 実際に陽性であるデータを陰性と誤って予測したデータ数
  - 迷惑メールを通常メールと予測した場合
  - 今回の場合は10件
- 真陽性（True Positive，TP）
  - 実際に陽性であるデータを陽性と正しく予測したデータ数
  - 迷惑メールを迷惑メールと予測した場合
  - 今回の場合は40件

### 混同行列の作成
- scikit-learnを使用して混同行列を作成する場合，``confusion_matrix`` を使用する

```python
from sklearn.metrics import confusion_matrix
```

- 以下のように記述することで，混同行列を作成することができる
```python
変数 = confusion_matrix(実際の正解, モデルによる予測結果)
```

- これまでに使用した正答率を求める ``accuracy_score`` と同様に，テストデータの目的変数とモデルによる予測結果を使用する

```python
cm = confusion_matrix(y_test, y_pred)
```
- ``y_test`` はテストデータの目的変数（実際の正解）
- ``y_pred`` は学習後のモデルによる予測結果
- ``cm`` には混同行列が表データとして代入される

### ここまでのまとめ
```python
# サンプル9: 混同行列の作成

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix

# 三日月分布の自作データの作成
X, y = make_moons(
    random_state=3,  # シードを3
    noise=0.25,      # ノイズの度合いを0.25
    n_samples=400,   # データ数を400
)

# テストデータが25%になるように分割する
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0
)

# 決定木モデルの作成
model = DecisionTreeClassifier(
    max_depth=3,     # 決定木の最大の深さを3
    random_state=0,  # シードを0
)

# 訓練データを使用して学習する
model.fit(X_train, y_train)

# テストデータを使用して予測する
y_pred = model.predict(X_test)

# 正答率の出力
print(accuracy_score(y_test, y_pred))

# 混同行列の作成
cm = confusion_matrix(y_test, y_pred)

# 混同行列の出力
print(cm)
```

### 混同行列から各データ数を取得する方法
- 混同行列は表データとして格納されているため，行番号と列番号を指定することで，それぞれのデータ数を取得することができる
- 例えば，以下の混同行列が得られた場合
```python
[[45  5]
 [10 40]]
```

- 行番号および列番号は0から始まるため，以下のように指定する
| 分類結果 | 記述方法 | 取得される値 |
|---|---|---|
| 真陰性（TN） | ``cm[0, 0]`` | 45 |
| 偽陽性（FP） | ``cm[0, 1]`` | 5 |
| 偽陰性（FN） | ``cm[1, 0]`` | 10 |
| 真陽性（TP） | ``cm[1, 1]`` | 40 |

```python
# 真陰性のデータ数
TN = cm[0, 0]

# 偽陽性のデータ数
FP = cm[0, 1]

# 偽陰性のデータ数
FN = cm[1, 0]

# 真陽性のデータ数
TP = cm[1, 1]
```

### 混同行列の可視化
- ``ConfusionMatrixDisplay`` を使用することで，混同行列を可視化することができる
```python
from sklearn.metrics import ConfusionMatrixDisplay
```

- 以下のように記述することで，混同行列を可視化するためのオブジェクトを作成することができる
```python
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["0", "1"],
)
```

- ``confusion_matrix`` は作成した混同行列を指定する
- ``display_labels`` はそれぞれのクラスの名称を指定する
- 以下のように記述することで，混同行列を可視化することができる

```python
disp.plot(cmap="Blues")
plt.show()
```

- ``cmap`` はデータ数に応じて使用する色の種類を指定する
  - ``"Blues"`` の場合，青色の濃淡で表示する
  - ``"Reds"`` の場合，赤色の濃淡で表示する
  - ``"Greens"`` の場合，緑色の濃淡で表示する
- ``"Blues"`` などを使用した場合，データ数が多いほど色が濃くなる

### ここまでのまとめ
```python
# サンプル10: 混同行列の可視化

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# 三日月分布の自作データの作成
X, y = make_moons(
    random_state=3,
    noise=0.25,
    n_samples=400,
)

# テストデータが25%になるように分割する
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0
)

# 決定木モデルの作成
model = DecisionTreeClassifier(
    max_depth=3,
    random_state=0,
)

# 訓練データを使用して学習する
model.fit(X_train, y_train)

# テストデータを使用して予測する
y_pred = model.predict(X_test)

# 混同行列の作成
cm = confusion_matrix(y_test, y_pred)

# 混同行列を可視化するためのオブジェクトの作成
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["0", "1"],
)

# 混同行列の可視化
disp.plot(cmap="Blues")

plt.show()
```

- 可視化された混同行列において，以下の英語が表示される
  - True label は実際のクラス（縦軸）
  - Predicted label は予測されたクラス（横軸）

### 混同行列を使用した分類モデルの評価方法
- 混同行列から得られる4つの値（TP，TN，FP，FN）を使用することで，様々な評価指標を求めることができる
- 今回は以下の4つの評価指標について説明する
  - 正答率（Accuracy）
  - 適合率（Precision）
  - 再現率（Recall）
  - F値（F1-score）
- 以下の混同行列を使用して，それぞれの評価指標を求める

| 実際のクラス＼予測クラス | 通常メール（0） | 迷惑メール（1） |
|---|---|---|
| 通常メール（0） | TN = 45 | FP = 5 |
| 迷惑メール（1） | FN = 10 | TP = 40 |

- 正答率（Accuracy）
  - 全データのうち，正しく分類することができたデータの割合
  - 0以上1以下の値をとり，1に近いほど正しく分類できたデータの割合が大きい
  - $`Accuracy=\frac{TP+TN}{TP+TN+FP+FN}`$
  - 今回の場合: $`Accuracy=\frac{40+45}{40+45+5+10} =\frac{85}{100}=0.85`$
    - 100件の電子メールのうち，85件を正しく分類することができたため，正答率は85%となる

```python
from sklearn.metrics import accuracy_score
print(accuracy_score(y_test, y_pred))
```

- 適合率（Precision）
  - 陽性と予測したデータのうち，実際に陽性であったデータの割合
  - 今回の場合，迷惑メールと予測した電子メールのうち，実際に迷惑メールであった割合を表す
  - $`Precision=\frac{TP}{TP+FP}`$
  - 今回の場合: $`Precision=\frac{40}{40+5} =\frac{40}{45}\fallingdotseq0.889`$
    - 迷惑メールと予測した45件のうち，40件が実際に迷惑メールであったため，適合率は約88.9%となる
    - 適合率が高いほど，迷惑メールと予測した電子メールの中に，通常メールが含まれる割合が小さくなる

```python
from sklearn.metrics import precision_score
print(precision_score(y_test, y_pred))
```

- 再現率（Recall）
  - 実際に陽性であるデータのうち，陽性と正しく予測することができたデータの割合
  - 今回の場合，実際に存在する迷惑メールのうち，迷惑メールとして検出することができた割合を表す
  - $`Recall=\frac{TP}{TP+FN}`$
  - 今回の場合: $`Recall=\frac{40}{40+10}=\frac{40}{50}=0.8`$
    - 実際に存在する50件の迷惑メールのうち，40件を検出することができたため，再現率は80%となる
    - 再現率が高いほど，迷惑メールを見逃す割合が小さくなる
```python
from sklearn.metrics import recall_score
print(recall_score(y_test, y_pred))
```

- F値（F1-score）
  - 適合率と再現率の調和平均を求めた評価指標
  - 適合率と再現率の両方を考慮して，分類モデルの性能を評価する場合に使用する
  - 適合率と再現率の両方が高い場合，F値も高くなる
  - 適合率と再現率のいずれか一方が極端に低い場合，F値も低くなる
  - $` F1=\frac{2\times Precision\times Recall}{Precision+Recall}`$
  - TP，FP，FNを使用して，以下のように求めることもできる
    - $`F1=\frac{2TP}{2TP+FP+FN}`$
  - 今回の場合: $`F1=\frac{2\times40}{2\times40+5+10} =\frac{80}{95}\fallingdotseq0.842`$
  - 今回の分類モデルのF値は約0.842となる

```python
from sklearn.metrics import f1_score
print(f1_score(y_test, y_pred))
```

### scikit-learnを使用した各評価指標の算出
```python
# ここまでのまとめ（決定木＋混同行列）

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score

# 三日月分布の自作データの作成
X, y = make_moons(
    random_state=3,
    noise=0.25,
    n_samples=400,
)

# テストデータが25%になるように分割する
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0
)

# 決定木モデルの作成
model = DecisionTreeClassifier(
    max_depth=3,
    random_state=0,
)

# 訓練データを使用して学習する
model.fit(X_train, y_train)

# テストデータを使用して予測する
y_pred = model.predict(X_test)

# 混同行列の出力
print(confusion_matrix(y_test, y_pred))

# 正答率の出力
print(accuracy_score(y_test, y_pred))

# 適合率の出力
print(precision_score(y_test, y_pred))

# 再現率の出力
print(recall_score(y_test, y_pred))

# F値の出力
print(f1_score(y_test, y_pred))
```

### 各評価指標のまとめ

| 評価指標 | 評価する内容 | 使用する関数 |
|---|---|---|
| 正答率（Accuracy） | 全体のうち，どの程度正しく分類できたか | ``accuracy_score()`` |
| 適合率（Precision） | 陽性と予測したデータのうち，どの程度正しかったか | ``precision_score()`` |
| 再現率（Recall） | 実際に陽性であるデータを，どの程度検出できたか | ``recall_score()`` |
| F値（F1-score） | 適合率と再現率の両方がどの程度高いか | ``f1_score()`` |

- 3クラス以上の場合の混同行列
  - 混同行列は3クラス以上の分類問題に対しても使用することができる
  - 分類するクラスの数を $`N`$ とした場合，混同行列は $`N`$ 行 $`N`$ 列となる
    - 2クラスの場合，2行2列
    - 3クラスの場合，3行3列
    - 4クラスの場合，4行4列
- 例えば，犬，猫，鳥の3種類の画像を分類した場合，以下のような混同行列が考えられる

| 実際のクラス＼予測クラス | 犬 | 猫 | 鳥 |
|---|---|---|---|
| 犬 | 40 | 8 | 2 |
| 猫 | 5 | 44 | 1 |
| 鳥 | 2 | 3 | 45 |

- 犬の画像50枚のうち，40枚を犬，8枚を猫，2枚を鳥と予測した
- 猫の画像50枚のうち，5枚を犬，44枚を猫，1枚を鳥と予測した
- 鳥の画像50枚のうち，2枚を犬，3枚を猫，45枚を鳥と予測した
- 3クラス以上の場合も，対角線上の値が正しく分類されたデータ数となる
  - $`正答率=\frac{40+44+45}{150}=\frac{129}{150}=0.86`$

```python
# 3クラスの分類結果に対する混同行列の可視化
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# 塊分布の自作データの作成
X, y = make_blobs(
    random_state=3,  # シードを3
    n_features=2,    # 特徴量を2次元
    centers=3,       # 塊を3つ
    cluster_std=3.0, # 標準偏差を3.0
    n_samples=600,   # データ数を600
)

# テストデータが25%になるように分割する
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0
)

# 決定木モデルの作成
model = DecisionTreeClassifier(
    max_depth=3,
    random_state=0,
)

# 訓練データを使用して学習する
model.fit(X_train, y_train)

# テストデータを使用して予測する
y_pred = model.predict(X_test)

# 正答率の出力
print(accuracy_score(y_test, y_pred))

# 混同行列の作成
cm = confusion_matrix(y_test, y_pred)

# 混同行列の出力
print(cm)

# 混同行列の可視化
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["0", "1", "2"],
)

disp.plot(cmap="Blues")

plt.show()
```

## 主成分分析
- 複数の特徴量を組み合わせて新しい特徴量を作成し，データの次元を削減することができる教師なし学習の方法
- Principal Component Analysisの頭文字を取って，PCAとよばれる
- データのばらつきが大きくなる方向を求めることで，元のデータの特徴をできるだけ残しながら，特徴量の数を減らすことができる
- 多くの特徴量を持つデータの可視化や，機械学習を行う前のデータ処理などに使用される

### データの次元
- 機械学習において，1つのデータを表現するために使用する特徴量の数を「次元」とよぶことがある
- 例えば，学生の試験の点数をデータとして扱う場合
| 学生 | 国語 | 数学 | 英語 | 理科 | 社会 |
|---|---|---|---|---|---|
| A | 80 | 90 | 70 | 85 | 75 |
| B | 60 | 50 | 65 | 55 | 70 |
| C | 90 | 40 | 85 | 45 | 95 |
| D | 50 | 95 | 60 | 90 | 55 |
| E | 70 | 75 | 80 | 70 | 65 |

- 国語の点数のみを使用する場合，1次元データとなる
- 国語と数学の点数を使用する場合，2次元データとなる
- 国語，数学，英語の点数を使用する場合，3次元データとなる
- 5科目すべての点数を使用する場合，5次元データとなる

### 次元削減
- 2次元データの場合，横軸と縦軸を使用して散布図を作成することができる
- 3次元データの場合， x軸，y軸，z軸を使用して3次元の散布図を作成することができる
- 4次元以上のデータの場合，すべての特徴量をそれぞれ独立した座標軸として，1枚の散布図に表示することが難しくなる
- そこで，複数の特徴量を組み合わせて，より少ない数の特徴量でデータを表現する
  - このような処理を「次元削減」とよぶ
- 例えば，5科目の試験の点数から2つの新しい特徴量を作成することで，5次元データを2次元データに変換することができる

### 主成分
- 主成分分析によって求められた新しい軸を「主成分」とよぶ
  - 第1主成分
    - データのばらつき（分散）が最も大きくなる方向に設定された軸
  - 第2主成分
    - 第1主成分と直角に交わる方向のうち，データのばらつきが最も大きくなる方向に設定された軸
  - 第3主成分
    - 第1主成分および第2主成分の両方と直角に交わる方向のうち，データのばらつきが最も大きくなる方向に設定された軸
  - 第1主成分と第2主成分を使用することで，多次元データを2次元の散布図で可視化することができる

### 主成分分析用の自作データの作成
- 今回は，``make_blobs`` を使用して，特徴量が3つある塊分布の自作データを作成する
- ``n_features``の値を3に設定することで，3次元の自作データを作成することができる

```python
# サンプル9: 3次元の自作データの作成

from sklearn.datasets import make_blobs
import pandas as pd

# 塊分布の自作データの作成
X, y = make_blobs(
    random_state=3,  # シードを3
    n_features=3,    # 特徴量を3次元
    centers=3,       # 塊を3つ
    cluster_std=1.5, # 標準偏差を1.5
    n_samples=150,   # データ数を150
)

# 特徴量をデータフレームに格納する
data = pd.DataFrame(X)

# データの表示
print(data)

# データの行数と列数の表示
print(X.shape)
```

### データの行数と列数の確認
- ``shape`` を使用することで，表データの行数と列数を確認することができる
```python
print(X.shape)
```
- 今回の場合，以下のように出力される
```python
(150, 3)
```
- 150 はデータ数（行数）を表す
- 3 は特徴量の数（列数）を表す
- したがって，3次元のデータが150個存在することが確認できる

### 主成分分析の実行
- 主成分分析を行う場合，``PCA``を使用する
```python
from sklearn.decomposition import PCA
```
- 以下のように記述することで，主成分分析を行うためのモデルを作成することができる
```python
model = PCA(n_components=2)
```
- ``n_components`` は変換後の主成分の数を指定する
  - ``n_components=1`` の場合，1次元データに変換する
  - ``n_components=2`` の場合，2次元データに変換する
  - ``n_components=3`` の場合，3次元データに変換する
- 以下のように記述することで，主成分分析を実行し，変換後のデータを取得することができる

```python
X_pca = model.fit_transform(X)
```
- ``fit_transform()`` は，主成分を求める処理と，求められた主成分を使用してデータを変換する処理をまとめて行う
- 主成分分析は教師なし学習であるため，目的変数 ``y`` を使用せずに実行することができる
  - 今回の場合，目的変数 y は散布図の色分けにのみ使用しており，主成分分析の実行時には使用していない．

```python
# サンプル10: 主成分分析による次元削減

from sklearn.datasets import make_blobs
from sklearn.decomposition import PCA
import pandas as pd

# 塊分布の自作データの作成
X, y = make_blobs(
    random_state=3,
    n_features=3,
    centers=3,
    cluster_std=1.5,
    n_samples=150,
)

# 主成分分析モデルの作成
model = PCA(n_components=2)

# 主成分分析の実行
X_pca = model.fit_transform(X)

# 主成分分析前のデータの行数と列数
print(X.shape)

# 主成分分析後のデータの行数と列数
print(X_pca.shape)

# 主成分分析後のデータを表示する
data = pd.DataFrame(X_pca)
print(data)
```

- 先ほどの主成分分析の実行前後で，以下のようにデータの形が変化する
| | データ数 | 特徴量の数 |
|---|---|---|
| 主成分分析前 | 150 | 3 |
| 主成分分析後 | 150 | 2 |
- 150個のデータを維持したまま，それぞれのデータを表現する特徴量の数が3つから2つに削減されていることが分かる

### 主成分分析によるデータの可視化
- 主成分分析によって2次元データに変換することで，これまで使用してきた ``plt.scatter()`` を使用して散布図を作成することができる
- ``X_pca[:, 0]`` は第1主成分の値を表す
- ``X_pca[:, 1]`` は第2主成分の値を表す

```python
# サンプル11: 主成分分析によるデータの可視化

from sklearn.datasets import make_blobs
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# 塊分布の自作データの作成
X, y = make_blobs(
    random_state=3,
    n_features=3,
    centers=3,
    cluster_std=1.5,
    n_samples=150,
)

# 主成分分析モデルの作成
model = PCA(n_components=2)

# 3次元データを2次元データに変換する
X_pca = model.fit_transform(X)

# 第1主成分と第2主成分を使用して散布図を作成する
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y)

# 横軸と縦軸の名称を設定する
plt.xlabel("PC1")
plt.ylabel("PC2")

plt.show()
```
- ``c=y`` を指定することで，目的変数 ``y``の値に応じて，散布図の各点の色を変更することができる
  - 同じクラスに属するデータは同じ色で表示される

### 寄与率
- 主成分分析によって次元削減を行うと，元のデータが持っていた情報の一部が失われる場合がある
- それぞれの主成分が，元のデータ全体のばらつきの何割を表現しているかを示す値を「寄与率」とよぶ
- 以下のように記述することで，各主成分の寄与率を取得することができる
```python
print(model.explained_variance_ratio_)
```

- 例えば，以下のような結果が得られた場合
```python
[0.70 0.25]
```

- 第1主成分の寄与率は70%
- 第2主成分の寄与率は25%
- 第1主成分と第2主成分を合わせることで，元のデータ全体のばらつきの95%を表現していることになる
- 第1主成分から指定した主成分までの寄与率の合計を「累積寄与率」とよぶ

```python
# 各主成分の寄与率を出力する
print(model.explained_variance_ratio_)
# 使用した主成分の寄与率の合計を出力する
print(model.explained_variance_ratio_.sum())
```

- 今回学習した機械学習方法のまとめ
| 機械学習方法 | 学習方法 | 主な目的 | 使用するクラス |
|---|---|---|---|
| 単回帰 | 教師あり学習 | 1つの特徴量から数値を予測する | `LinearRegression` |
| 重回帰 | 教師あり学習 | 複数の特徴量から数値を予測する | `LinearRegression` |
| 多項式回帰 | 教師あり学習 | 多項式を使用して数値を予測する | `PolynomialFeatures`，`LinearRegression` |
| k近傍法（k-NN） | 教師あり学習 | 近くに存在するk個のデータの多数決によって分類する | `KNeighborsClassifier` |
| サポートベクターマシン（SVM） | 教師あり学習 | クラスを分ける境界とデータとの間隔（マージン）を最大化するように分類する | `SVC` |
| 決定木 | 教師あり学習 | 条件分岐を繰り返すことでデータを分類する | `DecisionTreeClassifier` |
| k平均法（k-means） | 教師なし学習 | データの類似性に基づいて，指定した個数のグループに分割する | `KMeans` |
| 主成分分析（PCA） | 教師なし学習 | データのばらつきをできるだけ残しながら次元を削減する | `PCA` |

# 演習問題
## 問1
『https://github.com/keita-n-ac/ml-ex/blob/main/lec13.md』の問3のプログラムを利用して，
以下の題意を満たすプログラムを作成しなさい．

1. 決定木の最大の深さ（``max_depth``）を1とした場合について，学習後のモデルに対して，テストデータの特徴量を入力し，予測結果を求めよ．

2. 1で求めた予測結果とテストデータの目的変数を使用して，混同行列を作成し，出力せよ．

3. 2で作成した混同行列を，``ConfusionMatrixDisplay`` を使用して，以下の条件で可視化せよ．
- クラスの名称を 0，1 とする
- カラーマップ（``cmap``）を ``Blues`` とする

4. 以下の4つの評価指標の値をそれぞれ求め，出力せよ．
- 正答率（Accuracy）
- 適合率（Precision）
- 再現率（Recall）
- F値（F1-score）

## 問2
以下の題意を満たすプログラムおよび散布図を作成しなさい．

1. 以下のパラメータを使用して，塊分布の自作データを作成する．
- シードを12
- 特徴量を3次元
- 塊の数を3つ
- データの標準偏差を1.5
- データ数を300

2. 1で作成した特徴量データに対して，``shape`` を使用して，行数と列数を出力せよ．

3. 主成分分析（``PCA``）を使用して，3次元の特徴量データを2次元の特徴量データに変換せよ．
- 主成分の数（``n_components``）を2とする

4. 主成分分析によって変換されたデータに対して，``shape`` を使用して，行数と列数を出力せよ．

5. 主成分分析によって変換されたデータを使用して，以下の条件を満たす散布図を作成せよ．
- 横軸を第1主成分とする
- 縦軸を第2主成分とする
- 自作データの作成時に得られた目的変数を使用して，塊ごとに異なる色で表示する
