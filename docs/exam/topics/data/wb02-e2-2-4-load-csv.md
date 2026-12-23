# Загрузить CSV и прочитать начало таблицы

[К поиску](../../find-by-question.md) · [К теме](README.md) · [К тетради](../../by-workbook.md#wb-2)

**Как узнать задачу** — прочитать разделённые запятыми данные; первые пять записей.

**Дано / найти** — В условии упомянут chrisalbon/simulated_datasets/titanic.csv, в решении используется [CSV Titanic](https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv). В этой версии Pclass — номер класса, Age — годы, Fare — тариф, Survived — метка 0/1. Код ниже исполняется на пяти учебных строках. Результат: загрузить CSV и прочитать начало таблицы.

**Быстрое решение** — read_csv читает заголовок, вывод head(5) сохраняет исходный порядок.

**Что заменить в билете** — Укажите другой CSV (или свой фрагмент), разделитель и число строк для head.

## Условие и источник

`WB02-E2-2-4` · № 2, пример 2.2.4. Методичка: с. 9. IPYNB: яч. 31-32; ячейка → In: 32→54.

В условии упомянут chrisalbon/simulated_datasets/titanic.csv, в решении используется [CSV Titanic](https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv). В этой версии Pclass — номер класса, Age — годы, Fare — тариф, Survived — метка 0/1. Код ниже исполняется на пяти учебных строках. Для полного CSV положите titanic.csv рядом с программой.

## Пошаговое решение

У Series одна ось; у DataFrame две. Проверьте метки и типы столбцов.

read_csv читает заголовок, вывод head(5) сохраняет исходный порядок.

На учебном входе вывод содержит все 5 строк.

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
print(df.head(5))
```

## Результат и независимая проверка

На учебном входе вывод содержит все 5 строк.

Вывод контрольного запуска:

```text
Учебные строки
   Pclass  Age   Fare  Survived
0       3   22   7.25         0
1       1   38  71.28         1
2       3   26   7.93         1
3       1   35  53.10         1
4       2   28  13.00         0
Полный CSV
   Survived  Pclass   Age     Fare
0         0       3  22.0   7.2500
1         1       1  38.0  71.2833
2         1       3  26.0   7.9250
3         1       1  35.0  53.1000
4         0       3  35.0   8.0500
```

Способ проверки: **Выполнено заново**.

## Если в билете изменят условие

**Авторский вариант.** Как прочесть CSV с точкой с запятой?

<details><summary>Проверить ответ</summary>

Передать sep=";" в read_csv.

</details>

## Что сказать преподавателю

read_csv читает заголовок, вывод head(5) сохраняет исходный порядок. На учебном входе вывод содержит все 5 строк.

## Типичные ошибки

Не смешивайте колонки из разных версий Titanic.

## Похожие задачи

[Собрать таблицу по столбцам](../../topics/data/wb02-e2-2-3-frame.md) · [Описать числовые столбцы DataFrame](../../topics/data/wb02-e2-2-5-describe.md)
