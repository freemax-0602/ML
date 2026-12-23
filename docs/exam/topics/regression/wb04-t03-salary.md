# Спрогнозировать зарплату по опыту

[К поиску](../../find-by-question.md) · [К теме](README.md) · [К тетради](../../by-workbook.md#wb-4)

**Как узнать задачу** — заработная плата и стаж; найти линию регрессии.

**Дано / найти** — [Salary CSV](https://raw.githubusercontent.com/AnnaShestova/salary-years-simple-linear-regression/master/Salary_Data.csv): YearsExperience — годы, Salary — зарплата. Результат: спрогнозировать зарплату по опыту.

**Быстрое решение** — Выберите один столбец X и одномерную цель. Коэффициенты и прогнозы берите у одной и той же обученной модели.

**Что заменить в билете** — Замените входные x (или X), наблюдения y и параметры модели, перечисленные в условии.

## Условие и источник

`WB04-T03-SALARY` · № 4, задание после 1.2.1. Методичка: с. 15. IPYNB: яч. 31-34; ячейка → In: 32→49, 34→50. Отчёт: № 4, с. 12–15.

[Salary CSV](https://raw.githubusercontent.com/AnnaShestova/salary-years-simple-linear-regression/master/Salary_Data.csv): YearsExperience — годы, Salary — зарплата. Для полного расчёта сохраните CSV как salary.csv рядом с программой. Встроенный авторский пример служит для работы без файла.

## Пошаговое решение

Цель принимает числовое значение. Сравнивайте ошибки в единицах задачи.

Выберите один столбец X и одномерную цель. Коэффициенты и прогнозы берите у одной и той же обученной модели.

По полному файлу 30 наблюдений, тест содержит 6.

## Полный код Python

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error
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
X = df[["YearsExperience"]].to_numpy()
y = df.Salary.to_numpy()
xlabel,ylabel = "Опыт, годы","Зарплата"
xt,xv,yt,yv = train_test_split(X,y,test_size=.2,random_state=0)
model = LinearRegression().fit(xt,yt)
pred = model.predict(xv)
print("Наклон и сдвиг",model.coef_,model.intercept_)
print("Факт / прогноз",np.column_stack([yv,pred]).round(2))
print("MAE",round(mean_absolute_error(yv,pred),3))
assert np.allclose(pred,xv@model.coef_+model.intercept_)
plt.scatter(X[:,0],y)
order = np.argsort(xv[:,0])
plt.plot(xv[order,0],pred[order])
plt.xlabel(xlabel)
plt.ylabel(ylabel)
plt.show()
```

## Результат и независимая проверка

По полному файлу 30 наблюдений, тест содержит 6. Ручная подстановка coef_ и intercept_ проверяет каждый predict.

Вывод контрольного запуска:

```text
Авторский учебный вход
Наклон и сдвиг [6.23287671] 25.123287671232873
Факт / прогноз [[44.   43.82]
 [81.   81.22]]
MAE 0.199
Полный CSV
Наклон и сдвиг [9312.57512673] 26780.099150628186
Факт / прогноз [[ 37731.    40748.96]
 [122391.   122699.62]
 [ 57081.    64961.66]
 [ 63218.    63099.14]
 [116969.   115249.56]
 [109431.   107799.5 ]]
MAE 2446.172
```

Способ проверки: **Выполнено заново**.

## Если в билете изменят условие

**Авторский вариант.** Чему равен прогноз при x=0?

<details><summary>Проверить ответ</summary>

Свободному члену модели. Нулевой опыт может быть вне наблюдавшегося диапазона.

</details>

## Что сказать преподавателю

Выберите один столбец X и одномерную цель. По полному файлу 30 наблюдений, тест содержит 6.

## Типичные ошибки

В ячейке 34 вызывается regressor от задачи о часах, хотя зарплату обучали через regressor_salary.

## Похожие задачи

[Спрогнозировать оценку по учебному времени](../../topics/regression/wb04-e1-2-1-hours.md) · [Найти три коэффициента и свободный член](../../topics/regression/wb04-e1-3-1-multi-lstsq.md)
