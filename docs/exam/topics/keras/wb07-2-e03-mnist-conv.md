# Вычислить размеры карт и параметры базовой CNN

[К поиску](../../find-by-question.md) · [К теме](README.md) · [К тетради](../../by-workbook.md#wb-7-2)

**Как узнать задачу** — три свёртки valid; откуда 104202 параметра.

**Дано / найти** — MNIST, вход (28,28,1). Conv 32/64/128 с ядрами 3, между ними два max pooling 2. Flatten и Dense(10), 5 эпох, batch 64. Результат: вычислить размеры карт и параметры базовой CNN.

**Быстрое решение** — При valid и шаге 1 вычтите 2 из стороны; после pooling с шагом 2 возьмите целую часть половины. Для Conv2D число параметров (9·Cin+1)·Cout.

**Что заменить в билете** — Замените входную форму, размеры слоёв, число эпох и пакет согласно условию. Согласуйте тип меток с функцией потерь.

## Условие и источник

`WB07-2-E03` · № 7-2, пример 3. Методичка: с. 9–11. IPYNB: яч. 19-20; ячейка → In: 20→10.

MNIST, вход (28,28,1). Conv 32/64/128 с ядрами 3, между ними два max pooling 2. Flatten и Dense(10), 5 эпох, batch 64. Источник — [MNIST в Keras](https://keras.io/api/datasets/mnist/), поля изображений и целочисленных меток.

## Пошаговое решение

Отделите обучение весов, выбор конфигурации по валидации и окончательную оценку на тесте.

При valid и шаге 1 вычтите 2 из стороны; после pooling с шагом 2 возьмите целую часть половины. Для Conv2D число параметров (9·Cin+1)·Cout.

Стороны 28→26→13→11→5→3; Flatten даёт 1152 признака.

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
(train_images, train_labels), (test_images, test_labels) = keras.datasets.mnist.load_data()
for images, labels, count in [(train_images, train_labels, 60000), (test_images, test_labels, 10000)]:
    assert images.shape == (count, 28, 28) and labels.shape == (count,)
    assert np.array_equal(np.unique(labels), np.arange(10))
    print(images.shape, labels.shape, images.dtype, "· первые 10 меток:", labels[:10])
del images, labels

def show_examples(images, labels, names, rows, cols):
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.2, rows * 1.35), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i], cmap="gray" if images[i].ndim == 2 else None)
        ax.set_title(names[int(labels.reshape(-1)[i])], fontsize=9)
        ax.set_axis_off()
    fig.tight_layout(pad=0.4)
    plt.show()
    plt.close(fig)

show_examples(train_images, train_labels, list(map(str, range(10))), 1, 10)
def normalize(images):
    result = images.astype(np.float32, order="C")
    result /= 255
    assert result.min() >= 0 and result.max() <= 1
    return result

x_train = normalize(train_images).reshape(-1, 784)
x_test = normalize(test_images).reshape(-1, 784)
del train_images, test_images
print("Вход Dense:", x_train.shape, x_test.shape, x_train.dtype)
print("Диапазон train:", x_train.min(), x_train.max())
def train_mnist(builder, train, test, epochs, batch_size, predict_first=False):
    prepare_model()
    model = builder()
    params = model.count_params()
    model.compile(optimizer="rmsprop", loss="sparse_categorical_crossentropy", metrics=["accuracy"], jit_compile=False)
    model.fit(train, train_labels, epochs=epochs, batch_size=batch_size, verbose=2)
    scores = model.evaluate(test, test_labels, batch_size=batch_size, verbose=0, return_dict=True)
    if predict_first:
        predictions = model.predict(test[:10], verbose=0)
        digit = int(predictions[0].argmax())
        assert np.allclose(predictions.sum(axis=1), 1)
        print("Первые 10 прогнозов:", predictions.argmax(axis=1), "· метки:", test_labels[:10])
        print("Вероятности первой цифры:", np.array2string(predictions[0], precision=7))
        print(f"argmax = {digit}, p = {predictions[0, digit]:.7f}, метка = {test_labels[0]}")
    print(f"Тест, все {len(test_labels)} изображений: loss = {scores['loss']:.5f}, "
          f"accuracy = {scores['accuracy']:.2%}")
    del model
    release_model()
    return dict(scores, params=params)

x_train_cnn = x_train.reshape(-1, 28, 28, 1)
x_test_cnn = x_test.reshape(-1, 28, 28, 1)
assert np.shares_memory(x_train, x_train_cnn) and np.shares_memory(x_test, x_test_cnn)

def mnist_cnn(filters, padding):
    inputs = keras.Input(shape=(28, 28, 1))
    x = inputs
    for i, width in enumerate(filters):
        x = layers.Conv2D(width, 3, activation="relu", padding=padding)(x)
        if i < len(filters) - 1:
            x = layers.MaxPooling2D(2)(x)
    outputs = layers.Dense(10, activation="softmax")(layers.Flatten()(x))
    return keras.Model(inputs, outputs)

def base_cnn():
    model = mnist_cnn((32, 64, 128), "valid")
    model.summary()
    assert model.count_params() == 104_202
    return model

cnn_base = train_mnist(base_cnn, x_train_cnn, x_test_cnn, 5, 64)
```

## Результат и независимая проверка

Стороны 28→26→13→11→5→3; Flatten даёт 1152 признака. Числа параметров 320+18496+73856+11530=104202. Записано test loss 0,03150, accuracy 99,22 %.

Способ проверки: **Сверено с сохранённым выводом**.

## Если в билете изменят условие

**Авторский вариант.** Сколько чисел в карте 5 × 5 × 64?

<details><summary>Проверить ответ</summary>

1600.

</details>

## Что сказать преподавателю

При valid и шаге 1 вычтите 2 из стороны; после pooling с шагом 2 возьмите целую часть половины. Стороны 28→26→13→11→5→3; Flatten даёт 1152 признака.

## Типичные ошибки

Пулинг не имеет обучаемых весов; его выход сохраняет число каналов.

## Похожие задачи

[Объяснить, почему после обучения выросли и точность, и ошибка](../../topics/keras/wb07-2-t02-accuracy-loss.md) · [Построить пять свёрток и четыре слоя пулинга](../../topics/keras/wb07-2-t03-mnist-five-convs.md)
