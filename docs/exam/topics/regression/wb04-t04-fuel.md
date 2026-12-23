# Оценить потребление бензина по четырём факторам

[К поиску](../../find-by-question.md) · [К теме](README.md) · [К тетради](../../by-workbook.md#wb-4)

**Как узнать задачу** — прогноз потребления в штатах; несколько столбцов и числовой ответ.

**Дано / найти** — [Petrol CSV](https://raw.githubusercontent.com/likarajo/petrol_consumption/master/data/petrol_consumption.csv): 48 строк. Четыре признака — налог, средний доход, длина дорог и доля водителей с правами. Цель — Petrol_Consumption. Результат: оценить потребление бензина по четырём факторам.

**Быстрое решение** — Извлеките столбец потребления в y. Уберите его из X перед обучением. Выведите коэффициенты по именам колонок.

**Что заменить в билете** — Замените входные x (или X), наблюдения y и параметры модели, перечисленные в условии.

## Условие и источник

`WB04-T04-FUEL` · № 4, задание после 1.3.2. Методичка: с. 18–19. IPYNB: яч. 39-40; ячейка → In: 40→52. Отчёт: № 4, с. 16–17.

[Petrol CSV](https://raw.githubusercontent.com/likarajo/petrol_consumption/master/data/petrol_consumption.csv): 48 строк. Четыре признака — налог, средний доход, длина дорог и доля водителей с правами. Цель — Petrol_Consumption. Для полного расчёта нужен petrol.csv. Встроенные строки учебные.

## Пошаговое решение

Цель принимает числовое значение. Сравнивайте ошибки в единицах задачи.

Извлеките столбец потребления в y. Уберите его из X перед обучением. Выведите коэффициенты по именам колонок.

Прогноз имеет столько значений, сколько строк в тесте.

## Полный код Python

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error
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
xt,xv,yt,yv = train_test_split(X,y,test_size=.2,random_state=0)
model = LinearRegression().fit(xt,yt)
pred = model.predict(xv)
print(dict(zip(X.columns,model.coef_)),model.intercept_)
print("Прогнозы",pred.round(2),"MSE",round(mean_squared_error(yv,pred),2))
assert np.allclose(pred,xv.to_numpy()@model.coef_+model.intercept_)
```

## Результат и независимая проверка

Прогноз имеет столько значений, сколько строк в тесте. На полном CSV тест содержит 10 штатов.

Вывод контрольного запуска:

```text
Авторский учебный вход
{'Petrol_tax': np.float64(-13.051705451263315), 'Average_income': np.float64(-0.02573001274054186), 'Paved_Highways': np.float64(0.006781226006624195), 'Population_Driver_licence(%)': np.float64(796.482731992674)} 216.4447361815889
Прогнозы [514.97 534.9  541.62] MSE 757.22
Полный CSV
{'Petrol_tax': np.float64(-40.01666015650612), 'Average_income': np.float64(-0.06541266744162773), 'Paved_Highways': np.float64(-0.004740733797987999), 'Population_Driver_licence(%)': np.float64(1341.8621207718377)} 425.59933220324183
Прогнозы [469.39 545.65 589.67 569.73 649.77 646.63 511.61 672.48 502.07 501.27] MSE 4666.34
```

Способ проверки: **Выполнено заново**.

## Если в билете изменят условие

**Авторский вариант.** Что означает положительный коэффициент при длине дорог?

<details><summary>Проверить ответ</summary>

При прочих равных прогноз потребления растёт с длиной дорог; это свойство модели.

</details>

## Что сказать преподавателю

Извлеките столбец потребления в y. Прогноз имеет столько значений, сколько строк в тесте.

## Типичные ошибки

В IPYNB прогнозируется Petrol_tax, а Petrol_Consumption включён в признаки. Условие о потреблении требует обратного выбора.

## Похожие задачи

[Спрогнозировать число по нескольким признакам](../../topics/regression/wb04-e1-3-2-multi-linear.md) · [Сравнить линейный и квадратичный МНК по таблице](../../topics/regression/wb04-t05-poly-variants.md)
