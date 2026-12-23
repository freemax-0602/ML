# Выбрать лучшую эпоху и обучить сеть на всех данных

[К поиску](../../find-by-question.md) · [К теме](README.md) · [К тетради](../../by-workbook.md#wb-7-2)

**Как узнать задачу** — выбрать лучшую эпоху и обучить сеть на всех данных; три режима CIFAR-10; валидационный минимум.

**Дано / найти** — Dense 512: 25/32; Dense 256: 20/32; Dense 256+128: 30/64. Одни и те же 5000 валидационных изображений. Результат: выбрать лучшую эпоху и обучить сеть на всех данных.

**Быстрое решение** — Для каждой модели найдите минимум val_loss, при равенстве сравните val_accuracy и номер эпохи. Инициализируйте победителя заново и обучите ровно выбранное число эпох на всех 50 000.

**Что заменить в билете** — Замените configs и сохраните одинаковое validation_split; длительность берите из best_epochs.

## Условие и источник

`WB07-2-T03-CIFAR10` · № 7-2, задание 3 — CIFAR-10. Методичка: с. 19. IPYNB: яч. 27-31; ячейка → In: 28→14, 29→15, 31→16.

Dense 512: 25/32; Dense 256: 20/32; Dense 256+128: 30/64. Одни и те же 5000 валидационных изображений. Источник изображений — [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), загрузчик tf.keras.datasets.cifar10.

## Пошаговое решение

Отделите обучение весов, выбор конфигурации по валидации и окончательную оценку на тесте.

Для каждой модели найдите минимум val_loss, при равенстве сравните val_accuracy и номер эпохи. Инициализируйте победителя заново и обучите ровно выбранное число эпох на всех 50 000.

Минимумы базы, узкой и двухслойной моделей: 0,68239 (14-я), 0,69385 (13-я), 0,65264 (12-я).

<a id="part-1"></a>

### Выполнить базовый пример

База обучается на 45 000 изображений, её accuracy на тесте после 25 эпох равна 76,68 %.

<a id="part-2"></a>

### Сравнить конфигурации

Для трёх конфигураций сравните минимум val_loss и val_accuracy той же эпохи. Победитель (256,128), эпоха 12.

<a id="part-3"></a>

### Обучить на всех 50 000

Новая модель проходит 12 эпох при batch_size=64, после чего оценивается на 10 000 тестовых изображениях.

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
def show_examples(images, labels, names, rows, cols):
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.2, rows * 1.35), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i], cmap="gray" if images[i].ndim == 2 else None)
        ax.set_title(names[int(labels.reshape(-1)[i])], fontsize=9)
        ax.set_axis_off()
    fig.tight_layout(pad=0.4)
    plt.show()
    plt.close(fig)

def normalize(images):
    result = images.astype(np.float32, order="C")
    result /= 255
    assert result.min() >= 0 and result.max() <= 1
    return result


(cifar_train, cifar_y), (cifar_test, cifar_test_y) = keras.datasets.cifar10.load_data()
names = ["самолёт", "автомобиль", "птица", "кошка", "олень", "собака", "лягушка", "лошадь",
         "корабль", "грузовик"]
for images, labels, count in [(cifar_train, cifar_y, 50000), (cifar_test, cifar_test_y, 10000)]:
    assert images.shape == (count, 32, 32, 3) and labels.shape == (count, 1)
    assert np.array_equal(np.unique(labels), np.arange(10))
    print(images.shape, labels.shape, "· объектов по классам:", np.bincount(labels.ravel()))
del images, labels
show_examples(cifar_train, cifar_y, names, 8, 8)
cifar_train = normalize(cifar_train)
cifar_test = normalize(cifar_test)
cifar_y = keras.utils.to_categorical(cifar_y, 10).astype(np.float32, copy=False)
cifar_test_y = keras.utils.to_categorical(cifar_test_y, 10).astype(np.float32, copy=False)
assert np.all(cifar_y.sum(axis=1) == 1) and np.all(cifar_test_y.sum(axis=1) == 1)
print("Нормализованные train и one-hot:", cifar_train.shape, cifar_train.dtype, cifar_y.shape)
print("Первая метка:", cifar_y[0])
def cifar_model(hidden):
    model = keras.Sequential([keras.Input(shape=(32, 32, 3))])
    for first, second_padding in [(32, "same"), (64, "valid")]:
        model.add(layers.Conv2D(first, 3, padding="same", activation="relu"))
        model.add(layers.Conv2D(first, 3, padding=second_padding, activation="relu"))
        model.add(layers.MaxPooling2D(2))
        model.add(layers.Dropout(0.25))
    model.add(layers.Flatten())
    for units in hidden:
        model.add(layers.Dense(units, activation="relu"))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(10, activation="softmax"))
    schedule = keras.optimizers.schedules.InverseTimeDecay(0.01, decay_steps=1, decay_rate=1e-6)
    optimizer = keras.optimizers.SGD(learning_rate=schedule, momentum=0.9, nesterov=True)
    model.compile(optimizer=optimizer, loss="categorical_crossentropy", metrics=["accuracy"], jit_compile=False)
    return model

def train_cifar(hidden, epochs, batch_size, validation_split=0.1, evaluate_test=False):
    prepare_model()
    model = cifar_model(hidden)
    if hidden == (512,) and validation_split:
        model.summary()
    history = model.fit(cifar_train, cifar_y, epochs=epochs, batch_size=batch_size, shuffle=True,
                        validation_split=validation_split, verbose=2)
    curves = {key: list(map(float, values)) for key, values in history.history.items()}
    scores = None
    if evaluate_test:
        scores = model.evaluate(cifar_test, cifar_test_y, batch_size=batch_size, verbose=0,
                                return_dict=True)
        scores["params"] = model.count_params()
        print(f"Тест: loss = {scores['loss']:.5f}, accuracy = {scores['accuracy']:.2%}")
    del history, model
    release_model()
    return curves, scores

def plot_curves(history, title):
    epochs = np.arange(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.1), layout="constrained")
    for ax, metric, label in zip(axes, ["accuracy", "loss"], ["Доля верных ответов", "Кросс-энтропия"]):
        ax.plot(epochs, history[metric], label="Обучение")
        ax.plot(epochs, history["val_" + metric], label="Валидация")
        ax.set(xlabel="Эпоха", ylabel=label, xlim=(1, len(epochs)))
        ax.legend()
    fig.suptitle(title)
    plt.show()
    plt.close(fig)

configs = {"База": ((512,), 25, 32), "Узкий слой": ((256,), 20, 32),
           "Два слоя": ((256, 128), 30, 64)}
histories = {}
histories["База"], cifar_base = train_cifar(*configs["База"], evaluate_test=True)
plot_curves(histories["База"], "CIFAR-10 · Dense(512)")
for name in ["Узкий слой", "Два слоя"]:
    print(name, configs[name])
    histories[name], _ = train_cifar(*configs[name])
    plot_curves(histories[name], "CIFAR-10 · " + name)
def epoch_key(history, i):
    return (history["val_loss"][i], -history["val_accuracy"][i], i)

best_epochs = {}
rows = []
for name, h in histories.items():
    best = min(range(len(h["loss"])), key=lambda i: epoch_key(h, i))
    best_epochs[name] = best
    hidden, epochs, batch = configs[name]
    rows.append([name, " + ".join(map(str, hidden)), f"{epochs} / {batch}", best + 1,
                 f"{h['val_loss'][best]:.5f}", f"{h['val_accuracy'][best]:.2%}"])
table(["Конфигурация", "Dense", "Эпохи / пакет", "Лучшая эпоха", "Val loss", "Val accuracy"], rows)

for name, h in histories.items():
    i = best_epochs[name]
    train_delta = h["loss"][-1] - h["loss"][i]
    val_delta = h["val_loss"][-1] - h["val_loss"][i]
    signal = ("Расхождение совместимо с переобучением." if train_delta < 0 and val_delta > 0
              else "На этом интервале расхождения такого типа не видно.")
    print(f"{name}, от эпохи {i+1} до {len(h['loss'])}: Δtrain_loss = {train_delta:+.4f}, "
          f"Δval_loss = {val_delta:+.4f}. {signal}")

winner = min(histories, key=lambda name: epoch_key(histories[name], best_epochs[name]))
chosen_epochs = best_epochs[winner] + 1
print(f"Выбор по валидации: {winner}, эпоха {chosen_epochs}.")
def compare_tests(first_name, first, second_name, second):
    table(["Модель", "Параметры", "Test loss", "Test accuracy"],
          [[name, f"{result['params']:,}", f"{result['loss']:.5f}", f"{result['accuracy']:.2%}"]
           for name, result in [(first_name, first), (second_name, second)]])
    print(f"Изменение точности: {100 * (second['accuracy'] - first['accuracy']):+.2f} п.п.; "
          f"изменение test loss: {second['loss'] - first['loss']:+.5f}.")

hidden, _, batch = configs[winner]
_, cifar_final = train_cifar(hidden, chosen_epochs, batch, validation_split=0.0, evaluate_test=True)
compare_tests("База, 45 000 train", cifar_base, f"{winner}, 50 000 train", cifar_final)
difference = cifar_final["accuracy"] - cifar_base["accuracy"]
result_text = "выше" if difference > 0 else "ниже" if difference < 0 else "такая же"
print(f"Итоговая тестовая точность {result_text}, чем у базы (Δ = {difference * 100:+.2f} п.п.). "
      "Сравниваются два полных режима обучения, в том числе с разным числом обучающих объектов.")
del cifar_train, cifar_test, cifar_y, cifar_test_y
release_model()
```

## Результат и независимая проверка

Минимумы базы, узкой и двухслойной моделей: 0,68239 (14-я), 0,69385 (13-я), 0,65264 (12-я). У победителя val_accuracy 78,30 %. Финальный тест 77,14 % против 76,68 %, +0,46 п.п., loss 0,70915 против 0,71687.

Способ проверки: **Сверено с сохранённым выводом**.

## Если в билете изменят условие

**Авторский вариант.** Если минимальный val_loss приходится на индекс 11 в history, сколько эпох обучать?

<details><summary>Проверить ответ</summary>

12: индексация Python начинается с нуля.

</details>

## Что сказать преподавателю

Для каждой модели найдите минимум val_loss, при равенстве сравните val_accuracy и номер эпохи. Минимумы базы, узкой и двухслойной моделей: 0,68239 (14-я), 0,69385 (13-я), 0,65264 (12-я).

## Типичные ошибки

Сравнивать кандидатов по тесту нельзя. В финальном обучении отсутствует val_loss; длительность берётся из валидационного этапа.

## Похожие задачи

[Обучить базовую CNN на цветных изображениях CIFAR-10](../../topics/keras/wb07-2-e04-cifar-base.md) · [Построить пять свёрток и четыре слоя пулинга](../../topics/keras/wb07-2-t03-mnist-five-convs.md)
