# Превратить внешний CSV в DataFrame

[К поиску](../../find-by-question.md) · [К теме](README.md) · [К тетради](../../by-workbook.md#wb-2)

**Как узнать задачу** — найти CSV; сформировать таблицу и проверить чтение.

**Дано / найти** — В условии упомянут chrisalbon/simulated_datasets/titanic.csv, в решении используется [CSV Titanic](https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv). В этой версии Pclass — номер класса, Age — годы, Fare — тариф, Survived — метка 0/1. Код ниже исполняется на пяти учебных строках. Результат: превратить внешний CSV в DataFrame.

**Быстрое решение** — Проверьте названия столбцов и их типы сразу после чтения.

**Что заменить в билете** — Подставьте путь к CSV и проверьте колонки и разделитель.

## Условие и источник

`WB02-T2-3-2` · № 2, задание 2.3.2. Методичка: с. 11. IPYNB: яч. 41-42; ячейка → In: 42→70. Отчёт: № 2, с. 4–5.

В условии упомянут chrisalbon/simulated_datasets/titanic.csv, в решении используется [CSV Titanic](https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv). В этой версии Pclass — номер класса, Age — годы, Fare — тариф, Survived — метка 0/1. Код ниже исполняется на пяти учебных строках. Для полного CSV положите titanic.csv рядом с программой.

## Пошаговое решение

У Series одна ось; у DataFrame две. Проверьте метки и типы столбцов.

Проверьте названия столбцов и их типы сразу после чтения.

Учебный CSV дал четыре столбца.

## Полный код Python

```python
from pathlib import Path
from io import StringIO
import pandas as pd

# Учебные строки с той же схемой используемых столбцов.
csv = "Pclass,Age,Fare,Survived\n3,22,7.25,0\n1,38,71.28,1\n3,26,7.93,1\n1,35,53.10,1\n2,28,13.0,0"
path = Path("titanic.csv")
df = pd.read_csv(path if path.is_file() else StringIO(csv), usecols=["Pclass","Age","Fare","Survived"])
print("Полный CSV" if path.is_file() else "Учебные строки")
print(df.columns.tolist(), df.dtypes, df.head(), sep="\n")
```

## Результат и независимая проверка

Учебный CSV дал четыре столбца. В исходной таблице Titanic есть дополнительные поля.

Вывод контрольного запуска:

```text
Учебные строки
['Pclass', 'Age', 'Fare', 'Survived']
Pclass        int64
Age           int64
Fare        float64
Survived      int64
dtype: object
   Pclass  Age   Fare  Survived
0       3   22   7.25         0
1       1   38  71.28         1
2       3   26   7.93         1
3       1   35  53.10         1
4       2   28  13.00         0
Полный CSV
['Survived', 'Pclass', 'Age', 'Fare']
Survived      int64
Pclass        int64
Age         float64
Fare        float64
dtype: object
   Survived  Pclass   Age     Fare
0         0       3  22.0   7.2500
1         1       1  38.0  71.2833
2         1       3  26.0   7.9250
3         1       1  35.0  53.1000
4         0       3  35.0   8.0500
```

Способ проверки: **Выполнено заново**.

## Если в билете изменят условие

**Авторский вариант.** Как заметить неверный разделитель?

<details><summary>Проверить ответ</summary>

Вместо четырёх имён в df.columns окажется одно длинное имя.

</details>

## Что сказать преподавателю

Проверьте названия столбцов и их типы сразу после чтения. Учебный CSV дал четыре столбца.

## Типичные ошибки

HTML-страница просмотра файла не является CSV.

## Похожие задачи

[Вычислить расстояние без готовой нормы](../../topics/data/wb02-t2-3-1-series-distance.md) · [Исследовать таблицу, вырезать строки и отобрать класс](../../topics/data/wb02-t2-3-3-inspect-filter.md)
