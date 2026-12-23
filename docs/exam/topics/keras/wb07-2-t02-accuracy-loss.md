# Объяснить, почему после обучения выросли и точность, и ошибка

[К поиску](../../find-by-question.md) · [К теме](README.md) · [К тетради](../../by-workbook.md#wb-7-2)

**Как узнать задачу** — после обучения выросли и точность, и ошибка; больше эпох и меньше пакет.

**Дано / найти** — Сравните 5/128 с 20/64 на одной архитектуре и тех же 10 000 тестовых изображениях. Результат: объяснить, почему после обучения выросли и точность, и ошибка.

**Быстрое решение** — Accuracy учитывает только выбранную метку. Кросс-энтропия использует −ln вероятности истинного класса, поэтому несколько уверенных ошибок могут поднять средний loss.

**Что заменить в билете** — Замените число эпох и batch_size в вызовах train_mnist. Сравнивайте модели на одном тесте.

## Условие и источник

`WB07-2-T02` · № 7-2, задание 2. Методичка: с. 8. IPYNB: яч. 17-18; ячейка → In: 18→9.

Сравните 5/128 с 20/64 на одной архитектуре и тех же 10 000 тестовых изображениях. Источник — [MNIST в Keras](https://keras.io/api/datasets/mnist/), поля изображений и целочисленных меток.

## Пошаговое решение

Отделите обучение весов, выбор конфигурации по валидации и окончательную оценку на тесте.

Accuracy учитывает только выбранную метку. Кросс-энтропия использует −ln вероятности истинного класса, поэтому несколько уверенных ошибок могут поднять средний loss.

97,81 % → 98,29 %, разница +0,48 п.п.

<a id="part-1"></a>

### Базовая оценка

Для режима 5/128 сохранены 97,81 % и loss 0,06961.

<a id="part-2"></a>

### Изменить пакет и число эпох

Свежая модель в режиме 20/64 дала 98,29 % и loss 0,08068.

<a id="part-3"></a>

### Сравнить с примером

Разность 0,9829−0,9781=0,0048, или +0,48 п.п.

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
def dense_mnist():
    return keras.Sequential([keras.Input(shape=(784,)), layers.Dense(512, activation="relu"),
                             layers.Dense(10, activation="softmax")])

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

dense_base = train_mnist(dense_mnist, x_train, x_test, 5, 128, predict_first=True)
dense_long = train_mnist(dense_mnist, x_train, x_test, 20, 64)

def compare_tests(first_name, first, second_name, second):
    table(["Модель", "Параметры", "Test loss", "Test accuracy"],
          [[name, f"{result['params']:,}", f"{result['loss']:.5f}", f"{result['accuracy']:.2%}"]
           for name, result in [(first_name, first), (second_name, second)]])
    print(f"Изменение точности: {100 * (second['accuracy'] - first['accuracy']):+.2f} п.п.; "
          f"изменение test loss: {second['loss'] - first['loss']:+.5f}.")

compare_tests("5 эпох, пакет 128", dense_base, "20 эпох, пакет 64", dense_long)
print("Изменились и число проходов по данным, и число обновлений за проход. "
      "Сравнение измеряет их совместный эффект.")
```

## Результат и независимая проверка

97,81 % → 98,29 %, разница +0,48 п.п. Ошибок 219 → 171; loss 0,06961 → 0,08068. Эти агрегаты совместимы с ростом уверенности в части ошибок, но не устанавливают причину без индивидуальных вероятностей.

Способ проверки: **Сверено с сохранённым выводом**.

## Если в билете изменят условие

**Авторский вариант.** Сколько loss даёт объект с p истинного класса 0,01?

<details><summary>Проверить ответ</summary>

−ln(0,01)≈4,605; при p=0,1 было бы около 2,303.

</details>

## Что сказать преподавателю

Accuracy учитывает только выбранную метку. 97,81 % → 98,29 %, разница +0,48 п.п.

## Типичные ошибки

Одновременно изменились epochs и batch_size. Отдельный вклад каждого не измерен.

## Похожие задачи

[Распознать цифры MNIST полносвязной сетью](../../topics/keras/wb07-2-e02-mnist-dense.md) · [Вычислить размеры карт и параметры базовой CNN](../../topics/keras/wb07-2-e03-mnist-conv.md)
