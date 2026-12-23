# Распознать цифру по 64 признакам

[К поиску](../../find-by-question.md) · [К теме](README.md) · [К тетради](../../by-workbook.md#wb-7-1)

**Как узнать задачу** — матрица ошибок на Digits; сеть с одним скрытым слоем.

**Дано / найти** — Digits: 1797 изображений 8 × 8 в X формы (1797,64), y — цифра. 80:20, стратификация, seed 123. Результат: распознать цифру по 64 признакам.

**Быстрое решение** — Обучите MLPClassifier на выделенной обучающей части. Посчитайте confusion_matrix и сравните долю диагонали с score.

**Что заменить в билете** — Замените X,y, размер теста и архитектуру MLPClassifier.

## Условие и источник

`WB07-1-E05-DIGITS` · № 7-1, пример MLPClassifier. Методичка: с. 11–14. IPYNB: яч. 36-49; ячейка → In: 37→22, 40→23, 42→24, 44→25, 45→26, 47→27, 49→28. Отчёт: № 7-1, с. 16–19.

Digits: 1797 изображений 8 × 8 в X формы (1797,64), y — цифра. 80:20, стратификация, seed 123.

## Пошаговое решение

У классификатора выход обозначает класс, у регрессора — числовую цель.

Обучите MLPClassifier на выделенной обучающей части. Посчитайте confusion_matrix и сравните долю диагонали с score.

В исходном запуске test accuracy 0,983, train 1,000.

## Полный код Python

```python
import numpy as np
from sklearn.datasets import load_iris,load_digits,load_diabetes
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, r2_score,mean_absolute_error
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
X,y = load_digits(return_X_y=True)
xt,xv,yt,yv = train_test_split(X,y,test_size=.2,stratify=y,random_state=123)
model = MLPClassifier(random_state=123).fit(xt,yt)
pred = model.predict(xv)
cm = confusion_matrix(yv,pred)
print(model.score(xt,yt),model.score(xv,yv),[w.shape for w in model.coefs_])
assert np.isclose(cm.trace()/cm.sum(),model.score(xv,yv))
ConfusionMatrixDisplay(cm).plot()
plt.xlabel("Прогноз")
plt.ylabel("Истинная цифра")
plt.show()
```

## Результат и независимая проверка

В исходном запуске test accuracy 0,983, train 1,000. Объём теста 360; один промах изменяет точность на 1/360.

Вывод контрольного запуска:

```text
1.0 0.9833333333333333 [(64, 100), (100, 10)]
```

Способ проверки: **Выполнено заново**.

## Если в билете изменят условие

**Авторский вариант.** Сколько весов в первом слое при 100 нейронах, без смещений?

<details><summary>Проверить ответ</summary>

64×100=6400.

</details>

## Что сказать преподавателю

Обучите MLPClassifier на выделенной обучающей части. В исходном запуске test accuracy 0,983, train 1,000.

## Типичные ошибки

Digits с 64 признаками отличается от MNIST с 784.

## Похожие задачи

[Оценить MLP-регрессию относительно среднего](../../topics/mlp/wb07-1-e06-diabetes.md) · [Выбрать MLP для класса и для числовой цели](../../topics/mlp/wb07-1-t03-mlp-tasks.md)
