# Выбрать MLP для класса и для числовой цели

[К поиску](../../find-by-question.md) · [К теме](README.md) · [К тетради](../../by-workbook.md#wb-7-1)

**Как узнать задачу** — вид ириса и зарплата; классификация и регрессия; проанализировать атрибуты.

**Дано / найти** — Iris: четыре длины/ширины в сантиметрах, цель — вид. Salary: один признак опыта и числовая зарплата. [Salary CSV](https://raw.githubusercontent.com/AnnaShestova/salary-years-simple-linear-regression/master/Salary_Data.csv): YearsExperience — годы, Salary — зарплата. Результат: выбрать MLP для класса и для числовой цели.

**Быстрое решение** — Стандартизируйте X по train; для зарплаты отдельно масштабируйте y_train и верните прогноз к исходным единицам. Сопоставьте размер каждой матрицы coefs_ с числом нейронов соседних слоёв.

**Что заменить в билете** — Замените признаки, y и hidden_layer_sizes отдельно в блоках классификации и регрессии.

## Условие и источник

`WB07-1-T03-MLP-TASKS` · № 7-1, задание 3. Методичка: с. 15. IPYNB: яч. 58-74; ячейка → In: 61→47, 64→48, 66→49, 69→51, 71→53, 73→54. Отчёт: № 7-1, с. 22–32.

Iris: четыре длины/ширины в сантиметрах, цель — вид. Salary: один признак опыта и числовая зарплата. [Salary CSV](https://raw.githubusercontent.com/AnnaShestova/salary-years-simple-linear-regression/master/Salary_Data.csv): YearsExperience — годы, Salary — зарплата. Для полного расчёта сохраните CSV как salary.csv рядом с программой. Встроенный авторский пример служит для работы без файла. Оригинальный источник Iris использует столбцы измерений и строковый вид variety. Для офлайн-запуска карточки берутся четыре измерения и метки видов встроенного Iris.

## Пошаговое решение

У классификатора выход обозначает класс, у регрессора — числовую цель.

Стандартизируйте X по train; для зарплаты отдельно масштабируйте y_train и верните прогноз к исходным единицам. Сопоставьте размер каждой матрицы coefs_ с числом нейронов соседних слоёв.

В тетради для Iris 29 верных из 30.

<a id="part-1"></a>

### Классификация Iris

После stratify в тесте по 10 объектов каждого класса; диагональ confusion_matrix даёт число верных ответов.

<a id="part-2"></a>

### Регрессия Salary

После inverse_transform ошибка MAE измеряется в единицах зарплаты.

<a id="part-3"></a>

### Атрибуты моделей

coefs_ содержит по одной матрице на переход между слоями; n_iter_ показывает число итераций.

## Полный код Python

```python
import numpy as np
from sklearn.datasets import load_iris,load_digits,load_diabetes
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, r2_score,mean_absolute_error
X,y = load_iris(return_X_y=True)
xt,xv,yt,yv = train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
sx = StandardScaler().fit(xt)
m = MLPClassifier(hidden_layer_sizes=(100,),max_iter=1000,random_state=42).fit(sx.transform(xt),yt)
pred = m.predict(sx.transform(xv))
print("Iris: accuracy",np.mean(pred==yv),confusion_matrix(yv,pred),sep="\n")
print("Веса", [a.shape for a in m.coefs_], "выход",m.out_activation_, "итерации",m.n_iter_)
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
from sklearn.linear_model import LinearRegression
X,y = df[["YearsExperience"]].to_numpy(),df.Salary.to_numpy()
xt,xv,yt,yv = train_test_split(X,y,test_size=.2,random_state=42)
sx,sy = StandardScaler().fit(xt),StandardScaler().fit(yt.reshape(-1,1))
m = MLPRegressor(hidden_layer_sizes=(64,32),max_iter=5000,random_state=42)
m.fit(sx.transform(xt),sy.transform(yt[:,None]).ravel())
pred = sy.inverse_transform(m.predict(sx.transform(xv))[:,None]).ravel()
baseline = LinearRegression().fit(xt,yt)
print("Salary: R², MAE",round(r2_score(yv,pred),3),round(mean_absolute_error(yv,pred),1))
print("Линейная модель",baseline.score(xv,yv))
print("Веса",[a.shape for a in m.coefs_],"итерации",m.n_iter_,m.out_activation_)
```

## Результат и независимая проверка

В тетради для Iris 29 верных из 30. На полном Salary исходный R² MLP=0,862, линейной модели 0,902. Проверяйте размерности (4,100),(100,3) и (1,64),(64,32),(32,1).

Вывод контрольного запуска:

```text
Iris: accuracy
0.9666666666666667
[[10  0  0]
 [ 0  9  1]
 [ 0  0 10]]
Веса [(4, 100), (100, 3)] выход softmax итерации 497
Авторский учебный вход
Salary: R², MAE 0.999 0.6
Линейная модель 0.9992499275262625
Веса [(1, 64), (64, 32), (32, 1)] итерации 69 identity
Iris: accuracy
0.9666666666666667
[[10  0  0]
 [ 0  9  1]
 [ 0  0 10]]
Веса [(4, 100), (100, 3)] выход softmax итерации 497
Полный CSV
Salary: R², MAE 0.862 7244.8
Линейная модель 0.9024461774180497
Веса [(1, 64), (64, 32), (32, 1)] итерации 43 identity
```

Способ проверки: **Выполнено заново**.

## Если в билете изменят условие

**Авторский вариант.** Сколько смещений в выходном слое регрессора?

<details><summary>Проверить ответ</summary>

Одно, поскольку прогнозируется одна числовая цель.

</details>

## Что сказать преподавателю

Стандартизируйте X по train; для зарплаты отдельно масштабируйте y_train и верните прогноз к исходным единицам. В тетради для Iris 29 верных из 30.

## Типичные ошибки

fit_transform на тестовых данных использует информацию теста; для уже обученного scaler вызывайте transform.

## Похожие задачи

[Оценить MLP-регрессию относительно среднего](../../topics/mlp/wb07-1-e06-diabetes.md) · [Распознать цифру по 64 признакам](../../topics/mlp/wb07-1-e05-digits.md)
