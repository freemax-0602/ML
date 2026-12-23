# Применить два разных масштаба к Iris

[К поиску](../../find-by-question.md) · [К теме](README.md) · [К тетради](../../by-workbook.md#wb-2)

**Как узнать задачу** — длина чашелистика от нуля до одного; ширина со средним ноль.

**Дано / найти** — В [CSV Iris](https://raw.githubusercontent.com/akmand/datasets/master/iris.csv) нужны sepal_length_cm и sepal_width_cm. Положите iris.csv рядом с программой. При отсутствии файла используются две колонки встроенного Iris (150 строк). Результат: применить два разных масштаба к Iris.

**Быстрое решение** — Выделите каждый столбец как двумерный срез. Первый преобразуйте MinMaxScaler, второй — StandardScaler.

**Что заменить в билете** — Замените названия числовых колонок или их позиции, каждому назначьте требуемое преобразование.

## Условие и источник

`WB02-T3-3-2` · № 2, задание 3.3.2. Методичка: с. 15. IPYNB: яч. 51-52; ячейка → In: 52→100. Отчёт: № 2, с. 6.

В [CSV Iris](https://raw.githubusercontent.com/akmand/datasets/master/iris.csv) нужны sepal_length_cm и sepal_width_cm. Положите iris.csv рядом с программой. При отсутствии файла используются две колонки встроенного Iris (150 строк).

## Пошаговое решение

У Series одна ось; у DataFrame две. Проверьте метки и типы столбцов.

Выделите каждый столбец как двумерный срез. Первый преобразуйте MinMaxScaler, второй — StandardScaler.

Оба результата формы (150, 1).

<a id="part-1"></a>

### Длина чашелистика

MinMaxScaler отдельно обучается на столбце длины: его диапазон становится [0,1].

<a id="part-2"></a>

### Ширина чашелистика

StandardScaler отдельно вычитает среднее ширины и делит на стандартное отклонение ширины.

## Полный код Python

```python
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from pathlib import Path
import pandas as pd
from sklearn.datasets import load_iris
path = Path("iris.csv")
if path.is_file():
    x = pd.read_csv(path)[["sepal_length_cm","sepal_width_cm"]].to_numpy()
else:
    x = load_iris().data[:,:2]
print("Исходный CSV" if path.is_file() else "Встроенный Iris")
length = MinMaxScaler().fit_transform(x[:,0:1])
width = StandardScaler().fit_transform(x[:,1:2])
print(x.shape, length[:3].ravel(), width[:3].ravel())
assert np.isclose(length.max(),1) and np.isclose(width.mean(),0) and np.isclose(width.std(),1)
```

## Результат и независимая проверка

Оба результата формы (150, 1). В sklearn первая длина 5,1 см переходит в (5,1−4,3)/(7,9−4,3)=0,2222. Числа относятся к встроенной версии.

Вывод контрольного запуска:

```text
Встроенный Iris
(150, 2) [0.22222222 0.16666667 0.11111111] [ 1.01900435 -0.13197948  0.32841405]
Исходный CSV
(150, 2) [0.22222222 0.16666667 0.11111111] [ 1.03205722 -0.1249576   0.33784833]
```

Способ проверки: **Выполнено заново**.

## Если в билете изменят условие

**Авторский вариант.** Как преобразовать новую ширину?

<details><summary>Проверить ответ</summary>

Сохранить обученный StandardScaler и вызвать его transform([[новая_ширина]]).

</details>

## Что сказать преподавателю

Выделите каждый столбец как двумерный срез. Оба результата формы (150, 1).

## Типичные ошибки

Одинарный индекс x[:,0] убирает ось признаков.

## Похожие задачи

[Масштабировать только числовые столбцы](../../topics/data/wb02-e3-2-3-numeric-columns.md) · [Привести среднее к нулю, разброс к единице](../../topics/data/wb02-e3-2-2-standardize.md)
