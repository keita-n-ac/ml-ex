# 混同行列，主成分分析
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
- 例えば，100件の電子メールを通常メールと迷惑メールに分類した結果，以下の混同行列が得られたとする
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
