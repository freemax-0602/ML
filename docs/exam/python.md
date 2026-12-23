# Python для задач курса

[На главную](README.md) · [Поиск по условию](find-by-question.md) · [Формулы](formulas.md)

Каждый блок запускается самостоятельно. В примерах ниже числа подобраны для быстрой проверки вручную.

## Выбрать строку, столбец или координату

Один индекс выбирает строку. Срез сохраняет ось, целое число удаляет её. Это важно для `sklearn`, где матрица признаков должна иметь две оси. [Индексация матрицы](topics/arrays/wb02-e1-2-1-index.md)

```python
import numpy as np

a = np.arange(12).reshape(3, 4)
assert a[1].shape == (4,)
assert a[:, 1].tolist() == [1, 5, 9]
assert a[:, 1:2].shape == (3, 1)
assert a[2, 1] == 9
```

## Выбрать ось для суммы и условия

`axis=0` сворачивает направление строк и оставляет ответ для каждого столбца. `axis=1` сворачивает столбцы внутри каждой строки. При маске длины 2 здесь выбираются строки. Маска по всем элементам формы (2, 3) вернула бы одномерный список значений. [Нормы](topics/distances/wb03-e1-2-6-norm.md) · [Размерность массива](topics/arrays/wb02-t1-3-6-shape.md)

```python
import numpy as np

x = np.array([[1, 2, 3], [10, 20, 30]])
assert x.sum(axis=0).tolist() == [11, 22, 33]
assert x.sum(axis=1).tolist() == [6, 60]
assert x[x[:, 0] > 5].shape == (1, 3)
assert x[x > 5].shape == (3,)
```

## Получить одинаковые строки и сохранить форму

`arange(5)` даёт числа 0–4. При broadcasting ось длины 1 растягивается до нужного размера. Для изменяемого независимого массива можно использовать `tile`. Присваивание в представление `broadcast_to` без копии вызовет ошибку. [Матрица 5 × 5](topics/arrays/wb02-t1-3-2-repeat-row.md)

```python
import numpy as np

row = np.arange(5)
m = np.tile(row, (5, 1))
assert m.shape == (5, 5) and m.sum() == 50
assert np.array_equal(m, np.broadcast_to(row, (5, 5)))
```

## Сопоставить индексы pandas и фильтровать по типу столбца

`iloc` принимает позиции с нуля, `loc` — метки или именованную булеву маску. `df["Age"]` возвращает Series формы (n,), двойные скобки сохраняют таблицу (n, 1). При сравнении с числом используйте числовой тип. [Строки по позиции](topics/data/wb02-e2-2-6-iloc.md) · [Фильтр пассажиров](topics/data/wb02-e2-2-7-filter.md)

```python
import pandas as pd

df = pd.DataFrame({"Pclass": [1, 2, 2], "Age": [40, 20, 30]}, index=[9, 7, 6])
assert df.iloc[1, 1] == df.loc[7, "Age"] == 20
assert df["Age"].shape == (3,) and df[["Age"]].shape == (3, 1)
ages = df.loc[df["Pclass"].eq(2), "Age"]
assert ages.tolist() == [20, 30] and ages.median() == 25
```

## Превратить категорию в столбцы

`get_dummies` создаёт индикатор для каждого значения. Одинаковый порядок колонок нужен и при прогнозе. `reindex` ниже восстанавливает схему обучения. Для категории, которой на обучении не было, здесь явно выбрана строка из нулей. [Индикаторы](topics/data/wb03-t3-3-2-one-hot.md) · [Упорядоченные категории](topics/data/wb03-e3-2-1-ordinal.md)

```python
import pandas as pd

train = pd.Series(["A", "B", "A"])
test = pd.Series(["B", "C"])
x = pd.get_dummies(train, dtype=int)
xt = pd.get_dummies(test, dtype=int).reindex(columns=x.columns, fill_value=0)
assert x.shape == (3, 2) and xt.shape == (2, 2)
assert xt.to_numpy().tolist() == [[0, 1], [0, 0]]
```

## Разделить наблюдения и обучить преобразование

`fit` запоминает свойства обучающих объектов. `transform` использует уже найденные свойства. `fit_transform` последовательно выполняет оба действия. Повторный `fit` на тесте изменил бы смысл масштаба и сообщил бы модели свойства тестовых данных. [Масштабирование](topics/data/wb02-e3-2-1-minmax.md) · [Соседи на отложенной части](topics/classification/wb03-t2-3-1-compare-k.md)

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

X = np.array([[10], [20], [30], [50]])
y = np.array([0, 0, 1, 1])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=1, shuffle=False)
scaler = MinMaxScaler()
scaled_train = scaler.fit_transform(X_train)
scaled_test = scaler.transform(X_test)
assert scaled_train.shape == (3, 1) and y_train.shape == (3,)
assert np.allclose(scaled_train[:, 0], [0, .5, 1])
assert scaled_test.shape == (1, 1) and np.isclose(scaled_test[0, 0], 2)
```

## Подготовить X и y, предсказать один объект

При двух признаках у таблицы признаков форма (n, 2), у вектора числовых ответов — (n,). Строка `[[2, 1]]` — один объект. Одномерный список `[2, 1]` потерял бы ось наблюдений. Проверить прогноз можно скалярным произведением с вектором весов. [Множественная регрессия](topics/regression/wb04-e1-3-2-multi-linear.md)

```python
import numpy as np
from sklearn.linear_model import LinearRegression

X = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
y = np.array([1, 3, 4, 6])
model = LinearRegression().fit(X, y)
query = np.array([[2, 1]])
guess = model.predict(query)
assert guess.shape == (1,) and np.allclose(guess, [8])
assert np.allclose(guess, query @ model.coef_ + model.intercept_)
```

## Проверить градиент по форме матриц

Умножение `A * B` работает поэлементно. Оператор `@` выполняет матричное умножение. Если у X форма (n, d), а ошибка скрытого слоя имеет форму (n, h), сумма вкладов по объектам есть `X.T @ delta` формы (d, h). Деление на n требуется, если функция потерь усредняет эти вклады. [Обратное распространение](topics/neural/wb07-1-e04-backprop.md)

```python
import numpy as np

X = np.array([[1, 0], [0, 1], [1, 1]])
delta = np.array([[1], [2], [3]])
grad_sum = X.T @ delta
assert grad_sum.shape == (2, 1) and grad_sum[:, 0].tolist() == [4, 5]
```

## Превратить вероятности в классы и выбрать эпоху

В массиве формы (объекты, классы) `argmax(axis=1)` выбирает класс каждого объекта. Один `argmax()` по всему массиву вернул бы позицию глобального максимума. `argmin` возвращает индекс с нуля, поэтому при переводе в номер эпохи прибавьте единицу. [Accuracy и loss](topics/keras/wb07-2-t02-accuracy-loss.md) · [Выбор эпохи](topics/keras/wb07-2-t03-cifar10-select-epoch.md)

```python
import numpy as np

p = np.array([[.2, .8], [.55, .45], [.9, .1]])
y = np.array([1, 1, 0])
pred = p.argmax(axis=1)
assert pred.tolist() == [1, 0, 0] and np.isclose(np.mean(pred == y), 2/3)
true_prob = p[np.arange(len(y)), y]
assert np.allclose(true_prob, [.8, .45, .9])
assert np.argmin([.8, .6, .7]) + 1 == 2
```
