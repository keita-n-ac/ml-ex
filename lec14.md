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
  - 今回の場合: F1=\frac{2\times40}{2\times40+5+10} =\frac{80}{95}\fallingdotseq0.842`$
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
