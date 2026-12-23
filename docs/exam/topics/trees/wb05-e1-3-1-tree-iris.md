# Определить вид Iris деревом решений

[К поиску](../../find-by-question.md) · [К теме](README.md) · [К тетради](../../by-workbook.md#wb-5)

**Как узнать задачу** — пороги признаков; матрица ошибок дерева.

**Дано / найти** — Iris, 150 цветков, 4 признака, 3 класса; разбиение 80:20. Результат: определить вид Iris деревом решений.

**Быстрое решение** — Каждый внутренний узел сравнивает один признак с порогом. Метка берётся из листа. Проверьте predict только для строк X_test.

**Что заменить в билете** — Подставьте X, y и test_size из условия; для ограничения глубины задайте max_depth.

## Условие и источник

`WB05-E1-3-1` · № 5, пример 1.3.1. Методичка: с. 15–18. IPYNB: яч. 24-33; ячейка → In: 25→19, 27→26, 29→31, 31→—, 33→37.

Iris, 150 цветков, 4 признака, 3 класса; разбиение 80:20.

## Пошаговое решение

В классификации лист голосует за класс, в регрессии предсказывает число.

Каждый внутренний узел сравнивает один признак с порогом. Метка берётся из листа. Проверьте predict только для строк X_test.

Строки матрицы ошибок — истинные виды; доля объектов на диагонали равна accuracy.

## Полный код Python

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor,plot_tree
from sklearn.metrics import accuracy_score,confusion_matrix,mean_squared_error,mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
X,y = load_iris(return_X_y=True)
xt,xv,yt,yv = train_test_split(X,y,test_size=0.2,random_state=0)
model = DecisionTreeClassifier(random_state=0).fit(xt,yt)
pred = model.predict(xv)
cm = confusion_matrix(yv,pred,labels=np.unique(y))
print(cm,"accuracy",accuracy_score(yv,pred))
assert np.isclose(np.trace(cm)/cm.sum(),accuracy_score(yv,pred))
plt.figure(figsize=(12,6))
plot_tree(model,filled=True,feature_names=[f"x{i}" for i in range(X.shape[1])])
plt.title("Пороги и классы в листьях")
plt.show()
```

## Результат и независимая проверка

Строки матрицы ошибок — истинные виды; доля объектов на диагонали равна accuracy.

Вывод контрольного запуска:

```text
[[11  0  0]
 [ 0 13  0]
 [ 0  0  6]] accuracy 1.0
```

Способ проверки: **Выполнено заново**.

## Если в билете изменят условие

**Авторский вариант.** Как выглядит дерево при max_depth=1?

<details><summary>Проверить ответ</summary>

Один порог у корня и не более двух листьев.

</details>

## Что сказать преподавателю

Каждый внутренний узел сравнивает один признак с порогом. Строки матрицы ошибок — истинные виды; доля объектов на диагонали равна accuracy.

## Типичные ошибки

Обучающие ответы дают завышенное впечатление о точности глубокого дерева.

## Похожие задачи

[Обучить дерево на шести размеченных точках](../../topics/trees/wb05-t04-tree-six.md) · [Спрогнозировать зарплату деревом](../../topics/trees/wb05-e1-4-1-tree-salary.md)
