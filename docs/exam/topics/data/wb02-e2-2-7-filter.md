# Отобрать пассажиров первого класса

[К поиску](../../find-by-question.md) · [К теме](README.md) · [К тетради](../../by-workbook.md#wb-2)

**Как узнать задачу** — строки по условию; первый класс Titanic.

**Дано / найти** — В условии упомянут chrisalbon/simulated_datasets/titanic.csv, в решении используется [CSV Titanic](https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv). В этой версии Pclass — номер класса, Age — годы, Fare — тариф, Survived — метка 0/1. Код ниже исполняется на пяти учебных строках. Результат: отобрать пассажиров первого класса.

**Быстрое решение** — Постройте булеву маску для числового класса 1 и примените её через loc.

**Что заменить в билете** — Замените имя столбца, значение класса и его тип в eq.

## Условие и источник

`WB02-E2-2-7` · № 2, пример 2.2.7. Методичка: с. 11. IPYNB: яч. 37-38; ячейка → In: 38→65.

В условии упомянут chrisalbon/simulated_datasets/titanic.csv, в решении используется [CSV Titanic](https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv). В этой версии Pclass — номер класса, Age — годы, Fare — тариф, Survived — метка 0/1. Код ниже исполняется на пяти учебных строках. Для полного CSV положите titanic.csv рядом с программой.

## Пошаговое решение

У Series одна ось; у DataFrame две. Проверьте метки и типы столбцов.

Постройте булеву маску для числового класса 1 и примените её через loc.

В учебной таблице подходят строки с возрастами 38 и 35.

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
selected = df.loc[df["Pclass"].eq(1)]
print(selected.head(2))
assert selected.Pclass.eq(1).all()
```

## Результат и независимая проверка

В учебной таблице подходят строки с возрастами 38 и 35.

Вывод контрольного запуска:

```text
Учебные строки
   Pclass  Age   Fare  Survived
1       1   38  71.28         1
3       1   35  53.10         1
Полный CSV
   Survived  Pclass   Age     Fare
1         1       1  38.0  71.2833
3         1       1  35.0  53.1000
```

Способ проверки: **Выполнено заново**.

## Если в билете изменят условие

**Авторский вариант.** Сколько в учебной таблице пассажиров третьего класса?

<details><summary>Проверить ответ</summary>

Два: возраст 22 и 26.

</details>

## Что сказать преподавателю

Постройте булеву маску для числового класса 1 и примените её через loc. В учебной таблице подходят строки с возрастами 38 и 35.

## Типичные ошибки

В IPYNB использована строка «2» при числовом Pclass и условии о первом классе.

## Похожие задачи

[Получить диапазон строк таблицы](../../topics/data/wb02-e2-2-6-iloc.md) · [Вычислить расстояние без готовой нормы](../../topics/data/wb02-t2-3-1-series-distance.md)
