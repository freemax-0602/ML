# Обучить бинарную сеть на случайных метках

[К поиску](../../find-by-question.md) · [К теме](README.md) · [К тетради](../../by-workbook.md#wb-7-2)

**Как узнать задачу** — 1000 объектов и 20 признаков; оценка на обучающих данных.

**Дано / найти** — X (1000,20), y (1000,1). Dense(64,ReLU) → Dense(1,sigmoid), Adam, BCE, 10 эпох, batch 32. Результат: обучить бинарную сеть на случайных метках.

**Быстрое решение** — Зафиксируйте seed, сгенерируйте независимые X,y, обучите модель. Порог 0,5 переводит вероятность в метку.

**Что заменить в билете** — Замените входную форму, размеры слоёв, число эпох и пакет согласно условию. Согласуйте тип меток с функцией потерь.

## Условие и источник

`WB07-2-E01` · № 7-2, пример 1. Методичка: с. 3–4. IPYNB: яч. 5-6; ячейка → In: 6→3.

X (1000,20), y (1000,1). Dense(64,ReLU) → Dense(1,sigmoid), Adam, BCE, 10 эпох, batch 32.

## Пошаговое решение

Отделите обучение весов, выбор конфигурации по валидации и окончательную оценку на тесте.

Зафиксируйте seed, сгенерируйте независимые X,y, обучите модель. Порог 0,5 переводит вероятность в метку.

Сохранённые результаты: train loss 0,67650, accuracy 59,40 %.

## Полный код Python

```python
import gc
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
keras = tf.keras
layers = keras.layers
SEED = 42
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu,True)
keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()
def prepare_model():
    keras.backend.clear_session()
    gc.collect()
    keras.utils.set_random_seed(SEED)
def release_model():
    keras.backend.clear_session()
    gc.collect()
def table(headers,rows):
    print(" | ".join(headers))
    for row in rows:
        print(" | ".join(map(str,row)))
rng = np.random.default_rng(SEED)
X = rng.random((1000, 20), dtype=np.float32)
y = rng.integers(0, 2, size=(1000, 1)).astype("float32")

def run_experiment(units=64, hidden="relu", output="sigmoid", optimizer="adam"):
    prepare_model()
    model = keras.Sequential([
        keras.Input(shape=(X.shape[1],)),
        layers.Dense(units, activation=hidden),
        layers.Dense(1, activation=output),
    ])
    model.compile(optimizer=optimizer, loss="binary_crossentropy", metrics=["accuracy"], jit_compile=False)
    model.fit(X, y, epochs=10, batch_size=32, verbose=0)
    scores = model.evaluate(X, y, batch_size=32, verbose=0, return_dict=True)
    probabilities = model(X, training=False)
    p = probabilities.numpy()
    explicit_accuracy = np.mean((p > 0.5) == y)
    assert np.isclose(explicit_accuracy, scores["accuracy"])
    scores.update(low=float(p.min()), high=float(p.max()), explicit=explicit_accuracy)
    del model
    release_model()
    return scores

binary_base = run_experiment()
print(f"База: loss = {binary_base['loss']:.5f}, accuracy = {binary_base['accuracy']:.2%}")
```

## Результат и независимая проверка

Сохранённые результаты: train loss 0,67650, accuracy 59,40 %. Это 594 верных ответа из 1000 при оценке на тех же строках.

Способ проверки: **Сверено с сохранённым выводом**.

## Если в билете изменят условие

**Авторский вариант.** Сколько неверных ответов при accuracy 59,4 % на 1000 объектах?

<details><summary>Проверить ответ</summary>

406.

</details>

## Что сказать преподавателю

Зафиксируйте seed, сгенерируйте независимые X,y, обучите модель. Сохранённые результаты: train loss 0,67650, accuracy 59,40 %.

## Типичные ошибки

Случайные метки не задают закономерность для новых объектов.

## Похожие задачи

[Объяснить, почему на выходе сети всегда единица](../../topics/keras/wb07-2-t01-single-softmax.md) · [Распознать цифры MNIST полносвязной сетью](../../topics/keras/wb07-2-e02-mnist-dense.md)
