# Обучить дерево на шести размеченных точках

[К поиску](../../find-by-question.md) · [К теме](README.md) · [К тетради](../../by-workbook.md#wb-5)

**Как узнать задачу** — две группы по знаку координат; дерево решений на шести объектах.

**Дано / найти** — Три отрицательные и три положительные точки в 2D; две метки. Результат: обучить дерево на шести размеченных точках.

**Быстрое решение** — Каждый внутренний узел сравнивает один признак с порогом. Метка берётся из листа. Проверьте predict только для строк X_test.

**Что заменить в билете** — Подставьте X, y и test_size из условия; для ограничения глубины задайте max_depth.

## Условие и источник

`WB05-T04-TREE-SIX` · № 5, задание классификатор. Методичка: с. 18–19. IPYNB: яч. 34-35; ячейка → In: 35→54. Отчёт: № 5, с. 11–12.

Три отрицательные и три положительные точки в 2D; две метки.

## Пошаговое решение

В классификации лист голосует за класс, в регрессии предсказывает число.

Каждый внутренний узел сравнивает один признак с порогом. Метка берётся из листа. Проверьте predict только для строк X_test.

В тесте только два объекта.

## Полный код Python

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor,plot_tree
from sklearn.metrics import accuracy_score,confusion_matrix,mean_squared_error,mean_absolute_error
from sklearn.model_selection import train_test_split
X = np.array([[-1,-1],[-2,-1],[-3,-2],[1,1],[2,1],[3,2]])
y = np.array([0,0,0,1,1,1])
xt,xv,yt,yv = train_test_split(X,y,test_size=0.33,random_state=42)
model = DecisionTreeClassifier(random_state=42).fit(xt,yt)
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

В тесте только два объекта. Вручную пройдите пороги нарисованного дерева и проверьте класс в каждом листе.

Вывод контрольного запуска:

```text
[[2 0]
 [0 0]] accuracy 1.0
```

Способ проверки: **Выполнено заново**.

## Если в билете изменят условие

**Авторский вариант.** Как выглядит дерево при max_depth=1?

<details><summary>Проверить ответ</summary>

Один порог у корня и не более двух листьев.

</details>

## Что сказать преподавателю

Каждый внутренний узел сравнивает один признак с порогом. В тесте только два объекта.

## Типичные ошибки

Обучающие ответы дают завышенное впечатление о точности глубокого дерева.

## Похожие задачи

[Определить вид Iris деревом решений](../../topics/trees/wb05-e1-3-1-tree-iris.md) · [Спрогнозировать зарплату деревом](../../topics/trees/wb05-e1-4-1-tree-salary.md)
