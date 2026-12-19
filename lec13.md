# 重回帰・多項式回帰・決定木
1. 重回帰分析
- 複数の特徴量を使用して，1つの目的変数の値を予測する教師あり学習の方法
- これまでに学習した線形回帰では，1つの特徴量を使用して，1つの目的変数の値を予測していた
  - 1つの特徴量を使用する場合を**単回帰**とよぶ
  - 複数の特徴量を使用する場合を**重回帰**とよぶ
- 例えば，マンションの家賃を予測する場合
  - 単回帰の場合，部屋の面積だけから家賃を予測する
  - 重回帰の場合，部屋の面積，築年数，最寄り駅までの距離などから家賃を予測する
- 単回帰と重回帰の違い
  - 単回帰の場合，以下の1次式を求める
    - $`y = ax + b`$（$`a`$と$`b`$をデータ（$`x, y`$）から求める．）
  - 重回帰の場合，特徴量が2つであれば，以下の式を求める
    - $`y=ax_1+bx_2+c`$（$`a`$と$`b`$と$`c`$をデータ（$`x_1, x_2, y`$）から求める．
  - 特徴量が3つであれば，以下の式を求める
    - $`y=ax_1+bx_2+cx_3+d`$（$`a`$と$`b`$と$`c`$と$`d`$をデータ（$`x_1, x_2, x_3, y`$）から求める．
- 訓練データを使用して，実際の値と予測値の差の2乗の合計が最小になるように，各係数および切片を求める

### 重回帰用の自作データの作成
- 単回帰用の自作データを作成したときと同様に，``make_regression`` を使用する
- ``n_features`` の値を2以上に設定することで，複数の特徴量を持つ自作データを作成することができる

```python
from sklearn.datasets import make_regression

X, y = make_regression(
    random_state=3,
    n_features=2,
    noise=10,
    n_samples=100,
)
```

- ``random_state`` は乱数のシードを指定する
- ``n_features`` は特徴量の数を指定する
- ``noise`` はノイズの度合いを指定する
- ``n_samples`` はデータ数を指定する
- 今回の場合，変数 X には100行2列の特徴量データが代入され，変数 y には100個の目的変数の値が代入される

```python
from sklearn.datasets import make_regression
import pandas as pd

# 重回帰用の自作データの作成
X, y = make_regression(
    random_state=3,  # シードを3
    n_features=2,    # 特徴量を2つ
    noise=10,        # ノイズの度合いを10
    n_samples=100,   # データ数を100
)

# 特徴量をデータフレームに格納する
data = pd.DataFrame(X)

# 目的変数を追加する
data["y"] = y

# データの表示
print(data)
```

### 重回帰モデルの学習
- 重回帰を行う場合，単回帰と同様に``LinearRegression``を使用する

```python
from sklearn.linear_model import LinearRegression
```

- 以下のように記述することで，線形回帰モデルを作成することができる
```python
model = LinearRegression()
```

- 作成したモデルに対して，訓練データを使用して学習を行う
```python
model.fit(X_train, y_train)
```

- 特徴量が複数あるため，それぞれの特徴量に対応する係数が求められる
- 学習後のモデルから，以下のように係数および切片を取得することができる

```python
model.coef_
model.intercept_
```
- ``model.coef_`` は各特徴量に対応する係数
  - ``model.coef_[0]`` は1つ目の特徴量に対応する係数
  - ``model.coef_[1]`` は2つ目の特徴量に対応する係数
- ``model.intercept_`` は切片

## 重回帰まとめ
```python
# サンプル2: 重回帰モデルの学習および予測

from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# 重回帰用の自作データの作成
X, y = make_regression(
    random_state=3,  # シードを3
    n_features=2,    # 特徴量を2つ
    noise=10,        # ノイズの度合いを10
    n_samples=100,   # データ数を100
)

# テストデータが25%になるように分割する
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0
)

# 線形回帰モデルの作成
model = LinearRegression()

# 訓練データを使用して学習する
model.fit(X_train, y_train)

# 係数および切片の出力
print(model.coef_[0])
print(model.coef_[1])
print(model.intercept_)

# テストデータを使用して予測する
y_pred = model.predict(X_test)

# 平均二乗誤差の出力
print(mean_squared_error(y_test, y_pred))
```

2. 多項式回帰
- 特徴量の2乗や3乗などを使用して，データの傾向を多項式で表現する教師あり学習の方法
- これまでに学習した単回帰では，データの傾向を直線で表現していた
- データによっては，直線でデータの傾向を表現することが難しい場合がある
- 多項式回帰を使用することで，データの傾向を曲線で表現することができる
- 例えば，気温とアイスクリームの販売数の関係や，商品の販売価格と売上金額の関係などを分析する場合に使用することができる
- 1次式の場合: $`y = ax + b`$
- 2次式の場合: $`y = ax^2 + bx + c`$
- 3次式の場合: $`y = ax^3 + bx^2 + cx + d`$
- 4次式の場合: $`y = ax^4 + bx^3 + cx^2 + dx + e`$
- 多項式に含まれる $`x`$の指数のうち，最も大きいものを「次数」とよぶ（係数が0の項を除く）
- 次数を大きくすることで，より複雑な曲線を表現することができる
- 次数を大きくしすぎると，訓練データに含まれるノイズまで学習してしまい，未知のデータに対する予測精度が低下する場合がある
  - このような現象を「過学習」とよぶ
## 多項式回帰用の自作データの作成
- 今回は ``numpy`` を使用して，2次式に基づいた自作データを作成する
- ``np.linspace()`` を使用することで，指定した範囲内に等間隔に並んだ数値を作成することができる
```python
import numpy as np
変数 = np.linspace(開始値, 終了値, データ数)
```
- 例えば，以下のように記述する
```
import numpy as np
x = np.linspace(0, 10, 6)
```
- 変数``x`` には以下の6個の数値が代入される
```python
[0. 2. 4. 6. 8. 10.]
```

### ノイズの作成
- 実際に取得したデータには，測定誤差や個人差などによるばらつきが含まれることが多い
- 今回は乱数を使用して，データにばらつきを加える
- 以下のように記述することで，乱数のシードを固定することができる
```python
rng = np.random.default_rng(シード)
```
- 以下のように記述することで，正規分布に従う乱数を作成することができる
```python
変数 = rng.normal(平均, 標準偏差, データ数)
```

- 例えば，平均を0，標準偏差を1，データ数を100とする場合
```python
noise = rng.normal(0, 1, 100)
```

- 以下の式に基づいて，目的変数の値を作成する
  - $`y=x^2+ノイズ`$

```python
y = x**2 + noise
```

### ここまでのまとめ
```python
# サンプル3: 多項式回帰用の自作データの作成

import numpy as np
import matplotlib.pyplot as plt

# 乱数のシードを3に固定する
rng = np.random.default_rng(3)

# -3から3までの範囲で100個の数値を作成する
x = np.linspace(-3, 3, 100)

# 平均0，標準偏差1のノイズを100個作成する
noise = rng.normal(0, 1, 100)

# 目的変数の作成
y = x**2 + noise

# 自作データの可視化
plt.scatter(x, y)
plt.show()
```

### 特徴量データの変換
- ``scikit-learn``で学習を行う場合，特徴量データを基本的に表形式データで用意する必要がある
- ``np.linspace()`` で作成したデータはリスト構造であるため，``reshape()`` を使用して表形式データに変換する

```python
X = x.reshape(-1, 1)
```

- ``-1`` はデータ数に応じて行数を自動的に決定することを意味する
- ``1`` は列数を1にすることを意味する
- 今回の場合，100個の数値を持つ1次元配列を100行1列の表形式データに変換する

### 多項式回帰に使用する特徴量の作成
- ``PolynomialFeatures`` を使用することで，元の特徴量から2乗や3乗などの特徴量を作成することができる
```python
from sklearn.preprocessing import PolynomialFeatures
```

- 以下のように記述することで，多項式の次数を指定することができる
```python
poly = PolynomialFeatures(degree=2, include_bias=False)
```
- ``degree`` は多項式の次数の上限を指定する
- ``include_bias=False`` は，すべての値が1となる定数項用の列を追加しないことを意味する
  - 今回は ``LinearRegression`` で切片を求めるため，``False`` とする

- ``fit_transform()``を使用することで，指定した次数に対応する特徴量データを作成することができる
```python
X_poly = poly.fit_transform(X)
```

- 例えば，元の特徴量が以下のような場合

| $`x`$ |
| ---- |
| 1 |
| 2 |
| 3 |
| 4 |
| 5 |

- ``degree=2`` とした場合

| $`x`$ | $`x^2`$ |
|---|---|
| 1 | 1 |
| 2 | 4 |
| 3 | 9 |
| 4 | 16 |
| 5 | 25 |

- ``degree=3`` とした場合

| $`x`$ | $`x^2`$ | $`x^3`$ |
|---|---|---|
| 1 | 1 | 1 |
| 2 | 4 | 8 |
| 3 | 9 | 27 |
| 4 | 16 | 64 |
| 5 | 25 | 125 |

- 作成した複数の特徴量を使用して，重回帰と同様の方法で学習を行うことで，多項式回帰を実行することができる

```python
# サンプル4: 多項式回帰モデルの学習および可視化

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# 多項式回帰用の自作データの作成
rng = np.random.default_rng(3)
x = np.linspace(-3, 3, 100)
noise = rng.normal(0, 1, 100)
y = x**2 + noise

# 1次元配列を2次元配列に変換する
X = x.reshape(-1, 1)

# 2次式に対応する特徴量の作成
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X)

# 線形回帰モデルの作成
model = LinearRegression()

# 変換した特徴量を使用して学習する
model.fit(X_poly, y)

# 予測値を求める
y_pred = model.predict(X_poly)

# 自作データの可視化
plt.scatter(x, y)

# 多項式回帰によって求めた曲線の可視化
plt.plot(x, y_pred, color="red")

plt.show()
```

### 訓練データとテストデータを分割する場合
- 訓練データとテストデータを分割する場合，それぞれに対して特徴量の変換を行う必要がある
  - 訓練データの場合，``fit_transform()`` を使用する
  - テストデータの場合，``transform()`` を使用する

```python
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)
```

#### まとめ
```python
# サンプル5: 多項式回帰モデルの学習および評価

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# 多項式回帰用の自作データの作成
rng = np.random.default_rng(3)
x = np.linspace(-3, 3, 100)
noise = rng.normal(0, 1, 100)
y = x**2 + noise

# 1次元配列を2次元配列に変換する
X = x.reshape(-1, 1)

# テストデータが25%になるように分割する
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0
)

# 2次式に対応する特徴量の作成
poly = PolynomialFeatures(degree=2, include_bias=False)

# 訓練データとテストデータの変換
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# 線形回帰モデルの作成および学習
model = LinearRegression()
model.fit(X_train_poly, y_train)

# テストデータを使用して予測する
y_pred = model.predict(X_test_poly)

# 平均二乗誤差の出力
print(mean_squared_error(y_test, y_pred))
```

3. 決定木
- 与えられたデータに基づいて，「はい（Yes）」，「いいえ（No）」で答えることができる条件を自動的に求め，条件分岐を繰り返すことで分類や回帰を行う教師あり学習の方法
- 条件分岐を繰り返す様子が木の枝分かれに似ていることから，決定木とよばれる
- Pythonの if 文による条件分岐と似た考え方である
  - if 文の場合，プログラムの作成者が条件を決定する
  - 決定木の場合，訓練データに基づいてコンピュータが条件を決定する
- 学習後のモデルを可視化することで，どのような条件に基づいて分類されたかを確認することができる

- 例えば，気温と降水確率から，アイスクリームが売れるかどうかを予測する場合，以下のような条件分岐が考えられる
    
<img src="tree-ex.png" alt="決定木の例" width="600">

- 気温が20℃の場合，「売れにくい」と予測する
- 気温が30℃，降水確率が20%の場合，「売れやすい」と予測する
- 気温が30℃，降水確率が80%の場合，「売れにくい」と予測する
- 決定木では，どの特徴量を使用するか，どの値を条件分岐の基準とするかを訓練データから自動的に求める

- 決定木の深さ
  - 決定木において，最初の条件分岐から予測結果に到達するまでに通る枝の数を「深さ」とよぶ
  - 決定木の最大の深さを指定することで，条件分岐の回数を制限することができる

| 最大の深さ | 条件分岐の最大回数 | 末端の最大個数 |
|---|---|---|
| 1 | 1回 | 2個 |
| 2 | 2回 | 4個 |
| 3 | 3回 | 8個 |
| 4 | 4回 | 16個 |
| 5 | 5回 | 32個 |

- 決定木を深くすることで，より複雑な条件分岐を作成することができる
- 決定木を深くしすぎると，過学習が発生する場合がある

### 決定木用の自作データの作成
- 今回は，これまでに使用した三日月分布の自作データを使用する

```python
# サンプル6: 三日月分布の自作データの作成

from sklearn.datasets import make_moons
import matplotlib.pyplot as plt

# 三日月分布の自作データの作成
X, y = make_moons(
    random_state=3,  # シードを3
    noise=0.15,      # ノイズの度合いを0.15
    n_samples=200,   # データ数を200
)

# 自作データの可視化（yに応じて色を変えている）
plt.scatter(X[:, 0], X[:, 1], c=y)
plt.show()
```
- ``c=y`` を指定することで，目的変数 ``y``の値に応じて，散布図の各点の色を変更することができる
  - 同じクラスに属するデータは同じ色で表示される
  

### 決定木モデルの作成
- 決定木を使用して分類を行う場合，``DecisionTreeClassifier`` を使用する
```python
from sklearn.tree import DecisionTreeClassifier
```

- 以下のように記述することで，決定木モデルを作成することができる
```python
model = DecisionTreeClassifier(
    max_depth=3,
    random_state=0,
)
```

- ``max_depth`` は決定木の最大の深さを指定する
  - ``max_depth=1`` の場合，最大1回の条件分岐を行う
  - ``max_depth=3`` の場合，最大3回の条件分岐を行う
  - ``max_depth=None`` の場合，深さの上限を指定しない
- ``random_state`` は乱数のシードを指定する

### まとめ
```python
# サンプル7: 決定木モデルの学習および予測

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# 三日月分布の自作データの作成
X, y = make_moons(
    random_state=3,
    noise=0.15,
    n_samples=200,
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
```

### 決定木の可視化
- ``plot_tree`` を使用することで，学習後の決定木モデルを可視化することができる

```python
from sklearn.tree import plot_tree
```

- 以下のように記述することで，決定木を可視化することができる
```python
plot_tree(
    model,
    feature_names=["x1", "x2"],
    class_names=["0", "1"],
    filled=True,
    impurity=False,
)
```
- ``model`` は学習後の決定木モデルを指定する
- ``feature_names`` は特徴量の名称を指定する
- ``class_names`` は分類するクラスの名称を指定する
- ``filled`` は決定木に色を付けるかどうかを指定する
  - ``True`` の場合，色を付ける
  - ``False`` の場合，色を付けない
- ``impurity`` はデータの混ざり具合を表す指標（不純度）を表示するかどうかを指定する
  - ``True`` の場合，表示する
  - ``False`` の場合，表示しない

```python
# サンプル8: 決定木の可視化

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

# 三日月分布の自作データの作成
X, y = make_moons(
    random_state=3,
    noise=0.15,
    n_samples=200,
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

# 図の大きさを指定する
plt.figure(figsize=(15, 8))

# 決定木の可視化
plot_tree(
    model,
    feature_names=["x1", "x2"],
    class_names=["0", "1"],
    filled=True,
    impurity=False,
)

plt.show()
```

### 可視化された決定木の見方
- 決定木の一番上から順番に条件を確認する
  - 条件を満たす場合，左側の枝に進む
  - 条件を満たさない場合，右側の枝に進む
- 例えば，以下のような情報が表示された場合

```python
x1 <= 0.5
samples = 100
value = [70, 30]
class = 0
```
- この例の場合
  - ``x1 <= 0.5`` は1つ目の特徴量が0.5以下であるかどうかを判定する条件
  - ``samples = 100`` は，この位置まで到達した訓練データの数が100個であることを意味する
  - ``value = [70, 30]`` は，この位置における各クラスの内訳を表す
    - データ数で表示される場合，クラス0が70個，クラス1が30個
    - 割合で表示される場合，``[0.7, 0.3]`` となる
  - ``class = 0`` は，この位置で最も多いデータがクラス0であることを意味する
- 条件分岐がなくなるまで枝をたどることで，最終的な予測結果を確認することができる

# 演習問題
## 問1 以下の題意を満たすプログラムを作成しなさい．
1. 以下のパラメータを使用して，重回帰用の自作データを作成する．
- シードを3
- 特徴量を2つ
- ノイズの度合いを10
- データ数を400

2. 1で作成したデータを，テストデータが30%になるように分割する（シードを15，訓練データを70%とする）．

3. 線形回帰モデルを作成し，訓練データの2つの特徴量を使用して，モデルの学習を行う．

4. 学習後のモデルから，以下の重回帰式における係数 $`a`$，$`b`$ および切片 $`c`$ の値を出力せよ．

- $`y=ax_1+bx_2+c`$
  - $`x_1`$ は1つ目の特徴量
  - $`x_2`$ は2つ目の特徴量
  - $`y`$ は目的変数の予測値

5. 学習後のモデルに対して，テストデータの特徴量を入力し，平均二乗誤差の値を出力せよ．


## 問2 以下の題意を満たすプログラムを作成しなさい．
1. 以下の条件を満たす多項式回帰用の自作データを作成する．
- シードを5
- 特徴量を1つ
- 特徴量の値を−3以上3以下の範囲で等間隔に設定する
- ノイズの平均を0，標準偏差を1
- データ数を100
- 目的変数を以下の式に基づいて作成する

- $`y=x^2 + ノイズ`$

2. 1で作成したデータを，テストデータが20%になるように分割する（シードを2，訓練データを80%とする）．

3. 線形回帰モデルを作成し，訓練データを使用して，以下の1次式によるモデルの学習を行う．

- $`y=ax+b`$

4. 学習後のモデルに対して，テストデータの特徴量を入力し，平均二乗誤差の値を出力せよ．

5. ``PolynomialFeatures`` を使用して，以下の2次式による多項式回帰モデルの学習を行う．

- $` y=ax^2+bx+c `$

6. 学習後のモデルに対して，2次式に対応するように変換したテストデータの特徴量を入力し，平均二乗誤差の値を出力せよ．

7. 4と6で求めた平均二乗誤差の値を比較し，今回作成した自作データに対して，1次式と2次式のどちらが適しているかを答えよ．

※ 1次式と2次式の学習および予測には，2で分割した同じ訓練データとテストデータを使用すること．

## 問3 以下の題意を満たすプログラムを作成しなさい．
1. 以下のパラメータを使用して，三日月分布の自作データを作成する．
- シードを10
- ノイズの度合いを0.1
- データ数を500

2. 1で作成したデータを，テストデータが20%になるように分割する（シードを4，訓練データを80%とする）．

3. 以下のパラメータを使用して，決定木モデルを作成し，訓練データを使用して，モデルの学習を行う．
- 決定木の最大の深さ（``max_depth``）を1
- シードを0
  
4. 学習後のモデルに対して，テストデータの特徴量を入力し，正答率を出力せよ．

5. 決定木の最大の深さを3に変更し，再度モデルの学習を行い，テストデータに対する正答率を出力せよ．

6. ``plot_tree`` を使用して，最大の深さを3とした場合の学習後の決定木モデルを可視化せよ．
- 1つ目の特徴量の名称を ``x1`` とする
- 2つ目の特徴量の名称を ``x2`` とする
- 条件分岐によって分類されるクラスに応じて色を付ける

7. 6で作成した決定木を確認し，最初の条件分岐に使用されている特徴量と，条件分岐の基準となる値を答えよ．
