# Спрогнозировать зарплату деревом

[К поиску](../../find-by-question.md) · [К теме](README.md) · [К тетради](../../by-workbook.md#wb-5)

**Как узнать задачу** — ступенчатая зависимость; зарплата по опыту.

**Дано / найти** — [Salary CSV](https://raw.githubusercontent.com/AnnaShestova/salary-years-simple-linear-regression/master/Salary_Data.csv): YearsExperience — годы, Salary — зарплата. Результат: спрогнозировать зарплату деревом.

**Быстрое решение** — Отделите числовую цель. Дерево делит обучающие строки по порогам и выдаёт среднее y в листе.

**Что заменить в билете** — Подставьте X, y и test_size из условия; для ограничения глубины задайте max_depth.

## Условие и источник

`WB05-E1-4-1` · № 5, пример 1.4.1. Методичка: с. 19–23. IPYNB: яч. 36-45; ячейка → In: 38→58, 39→60, 40→—, 41→63, 42→64, 43→—, 44→66, 45→68.

[Salary CSV](https://raw.githubusercontent.com/AnnaShestova/salary-years-simple-linear-regression/master/Salary_Data.csv): YearsExperience — годы, Salary — зарплата. Для полного расчёта сохраните CSV как salary.csv рядом с программой. Встроенный авторский пример служит для работы без файла.

## Пошаговое решение

В классификации лист голосует за класс, в регрессии предсказывает число.

Отделите числовую цель. Дерево делит обучающие строки по порогам и выдаёт среднее y в листе.

Независимая проверка в коде пересчитывает среднее y тренировочных объектов, попавших в лист первого тестового примера.

## Полный код Python

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor,plot_tree
from sklearn.metrics import accuracy_score,confusion_matrix,mean_squared_error,mean_absolute_error
from sklearn.model_selection import train_test_split
from pathlib import Path
from io import StringIO
import pandas as pd
path = Path("salary.csv")
sample = """YearsExperience,Salary
1,32
2,37
3,44
4,50
5,57
6,62
7,68
8,75
9,81
10,88"""
df = pd.read_csv(path if path.is_file() else StringIO(sample))
print("Полный CSV" if path.is_file() else "Авторский учебный вход")
y = df.pop("Salary")
X = df
xt,xv,yt,yv = train_test_split(X,y,test_size=.2,random_state=0)
model = DecisionTreeRegressor(max_depth=None,random_state=0).fit(xt,yt)
pred = model.predict(xv)
print("MAE",round(mean_absolute_error(yv,pred),2),"MSE",round(mean_squared_error(yv,pred),2))
leaf = model.apply(xv)[0]
assert np.isclose(pred[0],yt.to_numpy()[model.apply(xt)==leaf].mean())
plt.figure(figsize=(13,6))
plot_tree(model,feature_names=X.columns.tolist(),filled=True,fontsize=7)
plt.title("Среднее значение цели в листьях")
plt.show()
```

## Результат и независимая проверка

Независимая проверка в коде пересчитывает среднее y тренировочных объектов, попавших в лист первого тестового примера.

Вывод контрольного запуска:

```text
Авторский учебный вход
MAE 6.5 MSE 42.5
Полный CSV
MAE 4120.67 MSE 25498988.42
```

Способ проверки: **Выполнено заново**.

## Если в билете изменят условие

**Авторский вариант.** Что выдаст лист с целями 5, 7, 12?

<details><summary>Проверить ответ</summary>

Среднее (5+7+12)/3=8.

</details>

## Что сказать преподавателю

Отделите числовую цель. Независимая проверка в коде пересчитывает среднее y тренировочных объектов, попавших в лист первого тестового примера.

## Типичные ошибки

MAE измеряется в единицах цели, MSE — в их квадрате. Ошибка, поделённая на среднюю цель, отличается от MAPE.

## Похожие задачи

[Обучить дерево на шести размеченных точках](../../topics/trees/wb05-t04-tree-six.md) · [Спрогнозировать расход бензина деревом](../../topics/trees/wb05-t05-tree-fuel.md)
