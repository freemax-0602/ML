# Спрогнозировать расход бензина деревом

[К поиску](../../find-by-question.md) · [К теме](README.md) · [К тетради](../../by-workbook.md#wb-5)

**Как узнать задачу** — четыре показателя штата; прогноз в листе.

**Дано / найти** — [Petrol CSV](https://raw.githubusercontent.com/likarajo/petrol_consumption/master/data/petrol_consumption.csv): 48 строк. Четыре признака — налог, средний доход, длина дорог и доля водителей с правами. Цель — Petrol_Consumption. Результат: спрогнозировать расход бензина деревом.

**Быстрое решение** — Отделите числовую цель. Дерево делит обучающие строки по порогам и выдаёт среднее y в листе.

**Что заменить в билете** — Подставьте X, y и test_size из условия; для ограничения глубины задайте max_depth.

## Условие и источник

`WB05-T05-TREE-FUEL` · № 5, задание дерево регрессии. Методичка: с. 23. IPYNB: яч. 46-47; ячейка → In: 47→—. Отчёт: № 5, с. 13–16.

[Petrol CSV](https://raw.githubusercontent.com/likarajo/petrol_consumption/master/data/petrol_consumption.csv): 48 строк. Четыре признака — налог, средний доход, длина дорог и доля водителей с правами. Цель — Petrol_Consumption. Для полного расчёта нужен petrol.csv. Встроенные строки учебные.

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
path = Path("petrol.csv")
sample = """Petrol_tax,Average_income,Paved_Highways,Population_Driver_licence(%),Petrol_Consumption
8,4000,3000,.50,400
9,4500,4200,.55,445
8,3800,5200,.60,520
7,3100,1300,.51,460
8,5000,9500,.62,495
9,4200,1500,.54,430
10,5100,5100,.66,515
7,3300,2900,.65,570
6,3900,6000,.57,540
8,4100,3100,.53,478
9,3500,2500,.56,485
7,4800,7000,.61,525"""
df = pd.read_csv(path if path.is_file() else StringIO(sample))
print("Полный CSV" if path.is_file() else "Авторский учебный вход")
y = df.pop("Petrol_Consumption")
X = df
xt,xv,yt,yv = train_test_split(X,y,test_size=.2,random_state=42)
model = DecisionTreeRegressor(max_depth=3,random_state=42).fit(xt,yt)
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
MAE 39.33 MSE 1841.33
Полный CSV
MAE 80.63 MSE 14718.4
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

[Спрогнозировать зарплату деревом](../../topics/trees/wb05-e1-4-1-tree-salary.md) · [Обучить дерево на шести размеченных точках](../../topics/trees/wb05-t04-tree-six.md)
