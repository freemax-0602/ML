# Оценить MLP-регрессию относительно среднего

[К поиску](../../find-by-question.md) · [К теме](README.md) · [К тетради](../../by-workbook.md#wb-7-1)

**Как узнать задачу** — показатель R²; непрерывный ответ; Boston или Diabetes.

**Дано / найти** — Методичка использует Boston Housing. В исполненной тетради выбран доступный Diabetes, 442 объекта с 10 признаками. Разбиение 80:20 с seed 123; max_iter=5000. Результат: оценить MLP-регрессию относительно среднего.

**Быстрое решение** — Обучите регрессор на train. Для test вычислите RSS и сравните с суммой квадратов отклонений истинных целей от их тестового среднего.

**Что заменить в билете** — Замените X,y и размеры скрытых слоёв. Сохраните схему разделения из билета.

## Условие и источник

`WB07-1-E06-DIABETES` · № 7-1, пример MLPRegressor. Методичка: с. 11, 14–15. IPYNB: яч. 50-57; ячейка → In: 51→31, 52→38, 54→39, 55→40, 56→41, 57→42. Отчёт: № 7-1, с. 20–21.

Методичка использует Boston Housing. В исполненной тетради выбран доступный Diabetes, 442 объекта с 10 признаками. Разбиение 80:20 с seed 123; max_iter=5000.

## Пошаговое решение

У классификатора выход обозначает класс, у регрессора — числовую цель.

Обучите регрессор на train. Для test вычислите RSS и сравните с суммой квадратов отклонений истинных целей от их тестового среднего.

В сохранённом решении R² теста 0,567.

## Полный код Python

```python
import numpy as np
from sklearn.datasets import load_iris,load_digits,load_diabetes
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, r2_score,mean_absolute_error
X,y = load_diabetes(return_X_y=True)
xt,xv,yt,yv = train_test_split(X,y,test_size=.2,random_state=123)
m = MLPRegressor(max_iter=5000,random_state=123).fit(xt,yt)
pred = m.predict(xv)
rss = np.sum((yv-pred)**2)
r2 = 1-rss/np.sum((yv-yv.mean())**2)
print(r2,[w.shape for w in m.coefs_],m.out_activation_)
assert np.isclose(r2,m.score(xv,yv))
```

## Результат и независимая проверка

В сохранённом решении R² теста 0,567. Это относительное снижение суммы квадратов против постоянного среднего тестовой цели. Сравнивать число с метрикой Boston нельзя.

Вывод контрольного запуска:

```text
0.5669364046561765 [(10, 100), (100, 1)] identity
```

Способ проверки: **Выполнено заново**.

## Если в билете изменят условие

**Авторский вариант.** Что означает R²=−0,1?

<details><summary>Проверить ответ</summary>

RSS равна 1,1 от суммы квадратов вокруг среднего теста.

</details>

## Что сказать преподавателю

Обучите регрессор на train. В сохранённом решении R² теста 0,567.

## Типичные ошибки

В ячейке загрузки набор ошибочно подписан California, фактически вызывается load_diabetes.

## Похожие задачи

[Распознать цифру по 64 признакам](../../topics/mlp/wb07-1-e05-digits.md) · [Выбрать MLP для класса и для числовой цели](../../topics/mlp/wb07-1-t03-mlp-tasks.md)
