# Объяснить, почему на выходе сети всегда единица

[К поиску](../../find-by-question.md) · [К теме](README.md) · [К тетради](../../by-workbook.md#wb-7-2)

**Как узнать задачу** — почему на выходе сети всегда единица; один выход softmax; loss около 0,68.

**Дано / найти** — Те же 1000 строк. Обязательная замена: Dense(128,tanh), Dense(1,softmax), RMSprop. Контроль: та же сеть с sigmoid. Результат: объяснить, почему на выходе сети всегда единица.

**Быстрое решение** — При одном классе $e^z/e^z=1$. Сверьте долю метки 1 с accuracy, затем независимо посчитайте BCE по вероятностям и по предактивациям.

**Что заменить в билете** — Замените число единиц в y, активацию и число выходов, затем проверьте смысл метрики.

## Условие и источник

`WB07-2-T01` · № 7-2, задание 1. Методичка: с. 4. IPYNB: яч. 7-10; ячейка → In: 8→4, 10→5.

Те же 1000 строк. Обязательная замена: Dense(128,tanh), Dense(1,softmax), RMSprop. Контроль: та же сеть с sigmoid.

## Пошаговое решение

Отделите обучение весов, выбор конфигурации по валидации и окончательную оценку на тесте.

При одном классе $e^z/e^z=1$. Сверьте долю метки 1 с accuracy, затем независимо посчитайте BCE по вероятностям и по предактивациям.

494 единицы из 1000 дают 49,40 %.

<a id="part-1"></a>

### Воспроизвести пример 1

Базовая сеть 64/ReLU/sigmoid оценивается на тех же 1000 обучающих объектах.

<a id="part-2"></a>

### Заменить скрытый слой, выход и оптимизатор

128/tanh, один softmax и RMSprop дают константу 1, доля единиц 49,40 %. Отдельный sigmoid-контроль оставляет скрытый слой и оптимизатор прежними.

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
    if output == "softmax":
        # Вычислим предактивацию независимо от выходной функции.
        last = model.layers[-1]
        z = tf.matmul(model.layers[0](X), last.kernel) + last.bias
        cached = getattr(probabilities, "_keras_logits", None)
        cached_matches = cached is not None and np.allclose(cached.numpy(), z.numpy(), atol=1e-5)
        from_logits = float(tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=z)))
        eps = keras.backend.epsilon()
        clipped = np.clip(p, eps, 1 - eps)
        from_prob = float(-np.mean(y * np.log(clipped) + (1-y) * np.log1p(-clipped)))
        print(f"BCE по вероятностям с clipping: {from_prob:.6f}; по логитам: {from_logits:.6f}")
        print(f"model.evaluate: {scores['loss']:.6f}; выход хранит исходные логиты: {cached_matches}")
        if cached_matches and np.isclose(scores["loss"], from_logits, atol=1e-5):
            print("Keras использует сохранённые логиты перед softmax: loss совпадает с BCE по логитам.")
        elif np.isclose(scores["loss"], from_prob, atol=1e-5):
            print("Измеренный loss совпадает с BCE по ограниченным вероятностям.")
        else:
            raise ValueError("Требуется проверить входы функции потерь в этой версии Keras")
    del model
    release_model()
    return scores

binary_base = run_experiment()
print(f"База: loss = {binary_base['loss']:.5f}, accuracy = {binary_base['accuracy']:.2%}")
binary_required = run_experiment(128, "tanh", "softmax", "rmsprop")
assert np.allclose([binary_required["low"], binary_required["high"]], 1)
assert np.isclose(binary_required["explicit"], y.mean())
print(f"Доля единиц: {y.mean():.2%}. Точность по предсказаниям: {binary_required['explicit']:.2%}.")
binary_control = run_experiment(128, "tanh", "sigmoid", "rmsprop")
variants = [("64 / ReLU / sigmoid / Adam", binary_base),
            ("128 / tanh / softmax / RMSprop", binary_required),
            ("128 / tanh / sigmoid / RMSprop", binary_control)]
table(["Конфигурация", "Train loss", "Train accuracy", "Диапазон p(1)"],
      [[name, f"{r['loss']:.5f}", f"{r['accuracy']:.2%}", f"{r['low']:.4f} … {r['high']:.4f}"]
       for name, r in variants])
print(f"У sigmoid диапазон прогнозов расширился до [{binary_control['low']:.3f}, "
      f"{binary_control['high']:.3f}]. Метки случайны: оценка на обучающих объектах "
      "показывает подгонку выборки и не измеряет обобщение.")
del X, y
```

## Результат и независимая проверка

494 единицы из 1000 дают 49,40 %. BCE Keras 0,684623 совпала с BCE по сохранённым логитам. После clipping видимых вероятностей BCE равна 8,066847. Контроль sigmoid дал 55,40 %.

Способ проверки: **Сверено с сохранённым выводом**.

## Если в билете изменят условие

**Авторский вариант.** Если доля единиц 30 %, какой будет accuracy при том же выходе?

<details><summary>Проверить ответ</summary>

30 %, модель всегда выбирает класс 1.

</details>

## Что сказать преподавателю

При одном классе $e^z/e^z=1$. 494 единицы из 1000 дают 49,40 %.

## Типичные ошибки

Значение loss нельзя объяснять только видимыми вероятностями, пока не проверен фактический вход функции в этой версии Keras.

## Похожие задачи

[Обучить бинарную сеть на случайных метках](../../topics/keras/wb07-2-e01-random-labels.md) · [Распознать цифры MNIST полносвязной сетью](../../topics/keras/wb07-2-e02-mnist-dense.md)
